"""Whole LeRobot 0.7.1 Diffusion Policies with the sampler unrolled.

The file maps RGB frames in [0, 1] and physical states over the checkpoint's
observation steps, plus the sampler noise, to a chunk of physical actions. DDPM
takes noise (1, R, horizon, A): row 0 starts the sample and each later row is
the variance noise of the next step with t > 0. DDIM takes (1, horizon, A).
"""

import copy
from unittest.mock import patch

import numpy as np
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import (
    DiffusionPolicy,
    DiffusionRgbEncoder,
    SpatialSoftmax,
)
from torch import nn
from torch.nn import functional as F

from . import _processors as lerobot_utils


class Conv1d(nn.Module):
    """Run a Conv1d as a (1, k) Conv2d on (1, C, 1, T). Built once, shared by every call."""

    def __init__(self, conv):
        super().__init__()
        if (
            conv.padding_mode != "zeros"
            or type(conv.padding) is not tuple
            or conv.dilation != (1,)
        ):
            raise ValueError("Conv1d needs integer zero padding and dilation 1")
        self.conv = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            (1, conv.kernel_size[0]),
            (1, conv.stride[0]),
            (0, conv.padding[0]),
            groups=conv.groups,
            bias=conv.bias is not None,
        )
        self.conv.weight = nn.Parameter(conv.weight.detach()[:, :, None])
        if conv.bias is not None:
            self.conv.bias = nn.Parameter(conv.bias.detach())

    def forward(self, x):
        y = self.conv(x.reshape(1, self.conv.in_channels, 1, -1))
        return y.reshape(1, self.conv.out_channels, -1)


class Upsample1d(nn.Module):
    """ConvTranspose1d(C, C, 4, 2, 1) as one Conv1d(C, 2C, 3, padding=1) per phase.

    Output 2m takes x[m - 1]·w3 + x[m]·w1 and output 2m + 1 takes x[m]·w2 + x[m + 1]·w0.
    """

    def __init__(self, up):
        super().__init__()
        if (
            (up.kernel_size, up.stride, up.padding) != ((4,), (2,), (1,))
            or up.output_padding != (0,)
            or (up.groups, up.dilation) != (1, (1,))
        ):
            raise ValueError("Expected ConvTranspose1d(C, C, 4, 2, 1)")
        w = up.weight.detach().transpose(0, 1)  # (out, in, 4)
        zero = torch.zeros_like(w[..., 0])
        even = torch.stack((w[..., 3], w[..., 1], zero), dim=-1)
        odd = torch.stack((zero, w[..., 2], w[..., 0]), dim=-1)
        conv = nn.Conv1d(up.in_channels, 2 * up.out_channels, 3, padding=1)
        conv.weight = nn.Parameter(torch.cat((even, odd)))
        conv.bias = nn.Parameter(up.bias.detach().repeat(2))
        self.conv, self.channels = Conv1d(conv), up.out_channels

    def forward(self, x):
        y = self.conv(x).reshape(1, 2, self.channels, -1).permute(0, 2, 3, 1)
        return y.reshape(1, self.channels, -1)


class GroupNorm(nn.Module):
    """GroupNorm(G, C) as LayerNorm over each group of a fixed (1, C, ...) shape."""

    def __init__(self, norm, shape):
        super().__init__()
        self.groups, self.shape = norm.num_groups, shape
        width = shape[1] // norm.num_groups * int(np.prod(shape[2:]))
        self.norm = nn.LayerNorm(width, norm.eps, elementwise_affine=False)
        view = (1, shape[1]) + (1,) * (len(shape) - 2)
        for name in ("weight", "bias"):
            value = getattr(norm, name)
            value = None if value is None else value.detach().reshape(view).clone()
            self.register_buffer(name, value)

    def forward(self, x):
        y = self.norm(x.reshape(1, self.groups, -1)).reshape(self.shape)
        if self.weight is not None:
            y = y * self.weight
        return y if self.bias is None else y + self.bias


class Keypoints(nn.Module):
    """SpatialSoftmax as attention with D = 1: each keypoint's single query sees
    the H·W features as keys and weighs the coordinate grid as values."""

    def __init__(self, pool):
        super().__init__()
        self.nets, count = pool.nets, pool._out_c
        self.size = pool._in_h * pool._in_w
        self.register_buffer("query", torch.ones(1, count, 1, 1))
        grid = pool.pos_grid.expand(1, count, self.size, 2).contiguous()
        self.register_buffer("grid", grid)

    def forward(self, features):
        if self.nets is not None:
            features = self.nets(features)
        keys = features.reshape(1, -1, self.size, 1)
        points = F.scaled_dot_product_attention(self.query, keys, self.grid)
        return points.reshape(1, -1)


def lower(root, run):
    """Swap the modules Velta lacks for equivalents built from Velta operations.

    `run()` calls `root` once so each GroupNorm records its fixed input shape.
    """
    shapes = {}

    def record(module, args):
        shapes.setdefault(module, set()).add(tuple(args[0].shape))

    norms = [m for m in root.modules() if isinstance(m, nn.GroupNorm)]
    hooks = [m.register_forward_pre_hook(record) for m in norms]
    try:
        with torch.no_grad():
            run()
    finally:
        for hook in hooks:
            hook.remove()
    for name, module in list(root.named_modules()):
        if isinstance(module, nn.ConvTranspose1d):
            new = Upsample1d(module)
        elif isinstance(module, nn.Conv1d):
            new = Conv1d(module)
        elif isinstance(module, SpatialSoftmax):
            new = Keypoints(module)
        elif isinstance(module, nn.GroupNorm) and module in shapes:
            if len(shapes[module]) != 1:
                raise ValueError(f"GroupNorm {name} sees several shapes")
            (shape,) = shapes[module]
            new = GroupNorm(module, shape)
        else:
            continue
        parent, _, child = name.rpartition(".")
        setattr(root.get_submodule(parent), child, new)


def _resize_matrix(size, target):
    """(target, size) weights of torchvision.transforms.Resize (bilinear, antialias)."""
    import torchvision.transforms as T

    eye = torch.eye(size).reshape(1, size, 1, size)
    return T.Resize((1, target))(eye).reshape(size, target).T


class Encoder(nn.Module):
    """LeRobot's RGB encoder in evaluation mode: resize, center crop, ResNet, keypoints."""

    def __init__(self, encoder, resize, crop, shape):
        super().__init__()
        self.backbone, self.pool = encoder.backbone, encoder.pool
        self.out, self.relu = encoder.out, encoder.relu
        self.rows = self.cols = self.crop = None
        if resize is not None and tuple(resize) != tuple(shape):
            rows_w = _resize_matrix(shape[0], resize[0])
            cols_w = _resize_matrix(shape[1], resize[1])
            if crop is not None and tuple(crop) != tuple(resize):
                # Fold center crop directly into the separable resize weights.
                top, left = (round((s - c) / 2) for s, c in zip(resize, crop))
                rows_w = rows_w[top : top + crop[0]].contiguous()
                cols_w = cols_w[left : left + crop[1]].contiguous()
            self.rows = nn.Linear(shape[0], rows_w.shape[0], bias=False)
            self.cols = nn.Linear(shape[1], cols_w.shape[0], bias=False)
            self.rows.weight = nn.Parameter(rows_w, requires_grad=False)
            self.cols.weight = nn.Parameter(cols_w, requires_grad=False)
        elif crop is not None and tuple(crop) != tuple(shape):
            # torchvision's center crop rounds each offset half to even.
            top, left = (round((s - c) / 2) for s, c in zip(shape, crop))
            self.crop = top, top + crop[0], left, left + crop[1]

    def forward(self, x):
        if self.cols is not None:
            x = self.rows(self.cols(x).transpose(2, 3)).transpose(2, 3)
        elif self.crop is not None:
            top, bottom, left, right = self.crop
            x = x[:, :, top:bottom, left:right]
        return self.relu(self.out(self.pool(self.backbone(x))))


class Unet(nn.Module):
    """LeRobot's conditional 1D U-Net on (1, horizon, A) without einops."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet
        self.time = unet.diffusion_step_encoder[1:]  # Linear, Mish, Linear

    def forward(self, x, time, cond):
        u = self.unet
        cond = torch.cat((self.time(time), cond), dim=1)
        x = x.transpose(1, 2)
        skips = []
        for resnet, resnet2, down in u.down_modules:
            x = resnet2(resnet(x, cond), cond)
            skips.append(x)
            x = down(x)
        for mid in u.mid_modules:
            x = mid(x, cond)
        for resnet, resnet2, up in u.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = up(resnet2(resnet(x, cond), cond))
        return u.final_conv(x).transpose(1, 2)


def schedule(model, steps=None):
    """Per-step constants of LeRobot's scheduler, computed as diffusers computes them."""
    config = model.config
    scheduler = copy.deepcopy(model.noise_scheduler)
    ddpm = config.noise_scheduler_type == "DDPM"
    if config.prediction_type not in ("epsilon", "sample"):
        raise ValueError(f"Unsupported prediction_type {config.prediction_type!r}")
    if getattr(scheduler.config, "thresholding", False):
        raise ValueError("Unsupported thresholding")
    if ddpm and scheduler.config.variance_type != "fixed_small":
        raise ValueError(f"Unsupported variance_type {scheduler.config.variance_type}")
    if config.clip_sample and not 0 < config.clip_sample_range <= 6:
        raise ValueError("clip_sample_range must be in (0, 6]")
    scheduler.set_timesteps(steps or model.num_inference_steps)
    encode = model.unet.diffusion_step_encoder[0]
    result = []
    for t in scheduler.timesteps:
        a = scheduler.alphas_cumprod[t]
        if ddpm:
            prev = scheduler.previous_timestep(t)
            a_prev = scheduler.alphas_cumprod[prev] if prev >= 0 else scheduler.one
            alpha = a / a_prev
            coef = (
                a_prev**0.5 * (1 - alpha) / (1 - a),
                alpha**0.5 * (1 - a_prev) / (1 - a),
            )
            sigma = scheduler._get_variance(t) ** 0.5 if t > 0 else None
        else:
            prev = (
                t
                - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
            )
            final = scheduler.final_alpha_cumprod
            a_prev = scheduler.alphas_cumprod[prev] if prev >= 0 else final
            coef, sigma = (a_prev**0.5, (1 - a_prev) ** 0.5), None
        result.append(
            dict(
                time=encode(t.reshape(1)).float(),
                root=a**0.5,
                rest=(1 - a) ** 0.5,
                coef=coef,
                sigma=sigma,
            )
        )
    return result


class WholePolicy(nn.Module):
    """Map frames, states and noise to physical actions with an unrolled sampler."""

    NAMES = ("time", "inv", "rest", "inv_rest", "root", "c", "d", "sigma")

    def __init__(self, policy, normalize, action, *, steps=None, seed=None):
        super().__init__()
        config = policy.config
        model = policy.diffusion
        self.keys = input_keys(config)
        self.cameras = len(config.image_features)
        self.normalize = nn.ModuleList(normalize)
        self.action = action
        camera = next(iter(config.image_features.values()), None)
        horizon, dim = config.horizon, config.action_feature.shape[0]
        self.obs = config.n_obs_steps
        self.start = self.obs - 1
        self.stop = self.start + config.n_action_steps
        self.ddpm = config.noise_scheduler_type == "DDPM"
        self.epsilon = config.prediction_type == "epsilon"
        self.clipped = config.clip_sample
        self.steps = schedule(model, steps)
        rows = 1 + sum(s["sigma"] is not None for s in self.steps)
        self.noise_shape = (1, rows, horizon, dim) if self.ddpm else (1, horizon, dim)
        noise = None
        if seed is None:
            self.keys.append("noise")
        else:
            generator = torch.Generator().manual_seed(seed)
            noise = torch.randn(self.noise_shape, generator=generator)
        self.register_buffer("noise", noise)

        encoders = getattr(model, "rgb_encoder", [])
        if isinstance(encoders, DiffusionRgbEncoder):
            encoders = [encoders]
        cond = model.unet.mid_modules[0].cond_encoder[1].in_features
        cond -= config.diffusion_step_embed_dim

        def run():
            for encoder in encoders:
                encoder(torch.zeros(1, *camera.shape))
            model.unet(
                torch.zeros(1, horizon, dim), torch.zeros(1), torch.zeros(1, cond)
            )

        lower(model, run)
        size = camera and camera.shape[1:]
        self.encoders = nn.ModuleList(
            Encoder(e, config.resize_shape, config.crop_shape, size) for e in encoders
        )
        self.unet = Unet(model.unet)
        # Unused constants never enter the traced graph or the file.
        bound = -config.clip_sample_range
        constants = {"bound": torch.tensor(bound)}
        for k, step in enumerate(self.steps):
            constants[f"time{k}"] = step["time"]
            constants[f"inv{k}"] = 1 / step["root"]
            constants[f"rest{k}"] = -step["rest"]
            constants[f"inv_rest{k}"] = 1 / step["rest"]
            constants[f"root{k}"] = -step["root"]
            constants[f"c{k}"], constants[f"d{k}"] = step["coef"]
            constants[f"sigma{k}"] = step["sigma"]
        for name, value in constants.items():
            if value is not None:
                value = value.reshape(1, -1).float().clone()
            self.register_buffer(name, value)

    def clamp(self, x):
        # relu6 saturates exactly. Then x - relu(x - r) + relu(-x - r) is exact
        # because every term stays small enough for BF16 (|x| < 256).
        x = F.relu6(x) + -F.relu6(-x)
        return x + -F.relu(x + self.bound) + F.relu(-x + self.bound)

    def forward(self, *inputs):
        xs = [inputs[i] for i in range(len(self.keys))]
        cameras = self.cameras
        obs = [f(x) for f, x in zip(self.normalize, xs)]
        noise = xs[-1] if self.noise is None else self.noise
        parts = []
        for s in range(self.obs):
            parts.append(obs[cameras][:, s])
            for n in range(cameras):
                encoder = self.encoders[n if len(self.encoders) > 1 else 0]
                parts.append(encoder(obs[n][:, s]))
            if len(obs) > cameras + 1:
                parts.append(obs[cameras + 1][:, s])
        cond = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        x, row = (noise[:, 0], 1) if self.ddpm else (noise, 0)
        for k in range(len(self.steps)):
            c = {n: getattr(self, f"{n}{k}") for n in self.NAMES}
            out = self.unet(x, c["time"], cond)
            # As diffusers: predicted x0 and noise, then clip x0 only.
            if self.epsilon:
                x0, eps = (x + out * c["rest"]) * c["inv"], out
            else:
                x0, eps = out, (x + out * c["root"]) * c["inv_rest"]
            if self.clipped:
                x0 = self.clamp(x0)
            if not self.ddpm:
                x = x0 * c["c"] + eps * c["d"]
                continue
            x = x0 * c["c"] + x * c["d"]
            if c["sigma"] is not None:
                x = x + noise[:, row] * c["sigma"]
                row += 1
        return self.action(x[:, self.start : self.stop])


input_keys = lerobot_utils.input_keys


def load_config(checkpoint):
    """A checkpoint's DiffusionConfig on the CPU without pretrained backbone weights."""
    config = DiffusionConfig.from_pretrained(checkpoint, cli_overrides=["--device=cpu"])
    config.pretrained_backbone_weights = None
    return config


def load(checkpoint):
    """Load a local Diffusion Policy checkpoint without fetching backbone weights."""
    config = load_config(checkpoint)
    return DiffusionPolicy.from_pretrained(checkpoint, config=config, strict=True)


def whole_policy(checkpoint, *, steps=None, fixed_noise_seed=None):
    """Return (policy, example inputs) with frozen LeRobot processors from a checkpoint.

    `steps` overrides the checkpoint's number of sampler steps.
    """
    policy = load(checkpoint)
    config = policy.config
    pre = lerobot_utils.processor_step(
        checkpoint, "policy_preprocessor", "normalizer_processor"
    )
    post = lerobot_utils.processor_step(
        checkpoint, "policy_postprocessor", "unnormalizer_processor"
    )
    keys = input_keys(config)
    model = WholePolicy(
        policy,
        [lerobot_utils.affine(pre, k) for k in keys],
        lerobot_utils.affine(post, "action", inverse=True),
        steps=steps,
        seed=fixed_noise_seed,
    )
    features, obs = config.input_features, config.n_obs_steps
    inputs = [torch.zeros(1, obs, *features[k].shape) for k in keys]
    if model.noise is None:
        inputs.append(torch.zeros(model.noise_shape))
    return model.eval(), tuple(inputs)


def predict(policy, pre, post, batch, noise):
    """LeRobot's action chunk with explicit noise, rows paired as in WholePolicy."""
    if noise.ndim == 3:
        return post(policy.predict_action_chunk(pre(batch), noise=noise))
    rows = iter(noise.unbind(1))
    start = next(rows)

    def variance_noise(shape, **_):
        return next(rows).reshape(shape)

    target = "diffusers.schedulers.scheduling_ddpm.randn_tensor"
    with patch(target, variance_noise):
        actions = post(policy.predict_action_chunk(pre(batch), noise=start))
    if next(rows, None) is not None:
        raise ValueError("Unused noise rows")
    return actions


def reference(policy, checkpoint, keys, *inputs, noise=None):
    """Run LeRobot's own preprocessor, policy and postprocessor in float32."""
    from lerobot.policies.factory import make_pre_post_processors

    pre, post = make_pre_post_processors(policy.config, checkpoint)
    named = dict(zip(keys, inputs))
    noise = named.pop("noise", noise)
    return predict(policy, pre, post, named, noise)


def sample(**options):
    """A small random Diffusion Policy: GroupNorm ResNet-18, one 3x48x48 camera."""
    settings = dict(
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        crop_shape=(40, 40),
        use_group_norm=True,
        spatial_softmax_num_keypoints=8,
        down_dims=(16, 32),
        kernel_size=3,
        diffusion_step_embed_dim=16,
        num_inference_steps=10,
    )
    settings.update(options)
    config = DiffusionConfig(
        device="cpu",
        pretrained_backbone_weights=None,
        input_features={
            "observation.images.top": PolicyFeature(FeatureType.VISUAL, (3, 48, 48)),
            "observation.state": PolicyFeature(FeatureType.STATE, (2,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        **settings,
    )
    return DiffusionPolicy(config).eval()


def save_sample(policy, directory):
    """Save a policy with random dataset statistics as a LeRobot checkpoint."""
    from lerobot.policies.diffusion.processor_diffusion import (
        make_diffusion_pre_post_processors,
    )

    config, generator = policy.config, torch.Generator().manual_seed(0)
    stats = {}
    for key, feature in {**config.input_features, **config.output_features}.items():
        shape = feature.shape
        if feature.type is FeatureType.VISUAL:
            shape = (shape[0], 1, 1)
        mean, std, low = (torch.rand(shape, generator=generator) for _ in range(3))
        stats[key] = dict(mean=mean, std=std + 0.5, min=low - 1, max=low + 1)
    policy.save_pretrained(directory)
    for processor in make_diffusion_pre_post_processors(config, stats):
        processor.save_pretrained(directory)


def random_inputs(model, inputs, generator=None):
    """Frames in [0, 1], states and noise from a standard normal."""
    return lerobot_utils.random_inputs(model.keys, inputs, generator)


def export_spec(checkpoint, options):
    """The common export contract (see _adapters.ExportSpec) for Diffusion Policy."""
    from . import _adapters

    _adapters.reject_language("diffusion", options)
    model, inputs = whole_policy(checkpoint.path, fixed_noise_seed=options.fixed_noise)
    config = load_config(checkpoint.path)
    names = tuple(model.keys)
    fixed = model.noise

    def run(policy, pre, post, batch):
        return predict(policy, pre, post, batch, batch.pop(_adapters.NOISE, fixed))

    reference = _adapters.Reference(
        checkpoint, names, lambda: load(checkpoint.path), run
    )
    # The file emits the n_action_steps window of the sampled horizon.
    meta = _adapters.metadata(
        checkpoint,
        names,
        chunk_size=config.n_action_steps,
        n_action_steps=config.n_action_steps,
        n_obs_steps=config.n_obs_steps,
        fixed_noise=options.fixed_noise,
        horizon=config.horizon,
        num_inference_steps=len(model.steps),
    )
    return _adapters.ExportSpec(model, inputs, names, reference, meta)
