"""Whole SmolVLA policies for LeRobot 0.7.1."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import _processors as lerobot_utils
from ._processors import heads, merge, read_tensor, rotate

EMPTY = "observation.images.empty_camera_"


class VisionBlock(nn.Module):
    def __init__(self, width, *, heads=12, mlp=None):
        super().__init__()
        mlp = 4 * width if mlp is None else mlp
        self.heads = heads
        self.layer_norm1 = nn.LayerNorm(width, eps=1e-6)
        self.layer_norm2 = nn.LayerNorm(width, eps=1e-6)
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(self.self_attn, name, nn.Linear(width, width))
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(width, mlp)
        self.mlp.fc2 = nn.Linear(mlp, width)

    def forward(self, x):
        a = self.self_attn
        y = self.layer_norm1(x)
        q, k, v = (
            heads(proj(y), self.heads) for proj in (a.q_proj, a.k_proj, a.v_proj)
        )
        x = x + a.out_proj(merge(F.scaled_dot_product_attention(q, k, v)))
        y = self.mlp.fc1(self.layer_norm2(x))
        return x + self.mlp.fc2(F.gelu(y, approximate="tanh"))


class Vision(nn.Module):
    def __init__(
        self,
        dim=64,
        grid=32,
        depth=12,
        *,
        patch_size=16,
        scale_factor=4,
        heads=12,
        mlp=None,
        vlm_width=None,
    ):
        super().__init__()
        width = heads * dim
        vlm_width = 15 * dim if vlm_width is None else vlm_width
        self.grid, self.width = grid, width
        self.patch_size, self.scale_factor = patch_size, scale_factor
        self.patch = nn.Conv2d(3, width, patch_size, stride=patch_size)
        self.position = nn.Embedding(grid**2, width)
        self.layers = nn.ModuleList(
            VisionBlock(width, heads=heads, mlp=mlp) for _ in range(depth)
        )
        self.post = nn.LayerNorm(width, eps=1e-6)
        self.proj = nn.Linear(scale_factor**2 * width, vlm_width, bias=False)
        self.scale = nn.Buffer(torch.tensor([math.sqrt(vlm_width)]))

    def forward(self, image):
        x = self.patch(image).reshape(1, self.width, -1).transpose(1, 2)
        x = x + self.position.weight
        for layer in self.layers:
            x = layer(x)
        # The connector packs each scale_factor x scale_factor patch neighborhood.
        s = self.scale_factor
        g, w = self.grid // s, self.width
        x = self.post(x).reshape(1, s * g, g, s * w).transpose(1, 2)
        x = x.reshape(1, g, g, s * s * w).transpose(1, 2).reshape(1, g * g, s * s * w)
        return self.proj(x) * self.scale


def _resize_pad_matrix(size, resized, target):
    """(target, size) weights of LeRobot's bilinear resize with top/left zero padding."""
    eye = torch.eye(size).reshape(1, size, 1, size)
    weights = F.interpolate(
        eye, size=(1, resized), mode="bilinear", align_corners=False
    )
    pad = max(0, target - resized)
    return F.pad(weights.reshape(size, resized).T, (0, 0, pad, 0))


class ResizeWithPad(nn.Module):
    """Match LeRobot's SmolVLA resize_with_pad(img, height, width, pad_value=0)."""

    def __init__(self, shape, target):
        super().__init__()
        (h, w), (height, width) = shape, target
        ratio = max(w / width, h / height)
        for name, n, size in (("rows", h, height), ("cols", w, width)):
            layer = nn.Linear(n, size, bias=False)
            layer.weight = nn.Parameter(
                _resize_pad_matrix(n, int(n / ratio), size), False
            )
            setattr(self, name, layer)

    def forward(self, x):
        return self.rows(self.cols(x).transpose(2, 3)).transpose(2, 3)


def make_resizer(shape, target):
    """Select an exact resizer: identity, parameter-free 2x upsample, or general pad."""
    (h, w), (height, width) = tuple(shape), tuple(target)
    if (h, w) == (height, width):
        return nn.Identity()
    if (height, width) == (2 * h, 2 * w):
        return lerobot_utils.Upsample2x()
    return ResizeWithPad((h, w), (height, width))


def rope(start, length, dim):
    periods = 10000 ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
    angles = np.arange(start, start + length, dtype=np.float32)[:, None] / periods
    return tuple(
        nn.Buffer(torch.from_numpy(fn(angles, dtype=np.float64)).float().repeat(1, 2))
        for fn in (np.cos, np.sin)
    )


class Block(nn.Module):
    """The language model and the narrower expert share the same head dimensions."""

    def __init__(self, dim, width, cross=False, *, hidden=None, heads=15, kv_heads=5):
        super().__init__()
        self.heads, self.kv_heads = heads, kv_heads
        self.input_layernorm = nn.RMSNorm(width, eps=1e-5)
        self.post_attention_layernorm = nn.RMSNorm(width, eps=1e-5)
        a = self.self_attn = nn.Module()
        a.q_proj = nn.Linear(width, heads * dim, bias=False)
        a.k_proj = nn.Linear(
            kv_heads * dim if cross else width, kv_heads * dim, bias=False
        )
        a.v_proj = nn.Linear(
            kv_heads * dim if cross else width, kv_heads * dim, bias=False
        )
        a.o_proj = nn.Linear(heads * dim, width, bias=False)
        m = self.mlp = nn.Module()
        hidden = width * 8 // 3 if hidden is None else hidden
        m.gate_proj = nn.Linear(width, hidden, bias=False)
        m.up_proj = nn.Linear(width, hidden, bias=False)
        m.down_proj = nn.Linear(hidden, width, bias=False)

    def kv(self, y, cos, sin):
        a = self.self_attn
        return rotate(heads(a.k_proj(y), self.kv_heads), cos, sin), heads(
            a.v_proj(y), self.kv_heads
        )

    def forward(self, x, y, cos, sin, k, v, mask):
        a, m = self.self_attn, self.mlp
        q = rotate(heads(a.q_proj(y), self.heads), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        x = x + a.o_proj(merge(y))
        y = self.post_attention_layernorm(x)
        return x + m.down_proj(F.silu(m.gate_proj(y)) * m.up_proj(y))


class Prefix(nn.Module):
    def __init__(
        self,
        length,
        expert,
        dim=64,
        *,
        width=None,
        hidden=None,
        heads=15,
        kv_heads=5,
        max_state_dim=32,
        cross_layers=None,
        cameras=2,
    ):
        super().__init__()
        width = heads * dim if width is None else width
        self.kv_heads = kv_heads
        self.cameras = cameras
        self.cross_flags = (
            [bool(i % 2) for i in range(len(expert))]
            if cross_layers is None
            else [bool(c) for c in cross_layers]
        )
        self.layers = nn.ModuleList(
            Block(dim, width, hidden=hidden, heads=heads, kv_heads=kv_heads)
            for _ in expert
        )
        self.cross = nn.ModuleList(
            layer.self_attn
            for layer, is_cross in zip(expert, self.cross_flags, strict=True)
            if is_cross
        )
        self.state_proj = nn.Linear(max_state_dim, width)
        self.scale = nn.Buffer(torch.tensor([math.sqrt(width)]))
        self.cos, self.sin = rope(0, length, dim)
        # Only the state token can see the state.
        mask = torch.ones(length, length, dtype=torch.bool)
        mask[:-1, -1] = False
        self.mask = nn.Buffer(mask)

    def forward(self, *args):
        xs = [args[i] for i in range(self.cameras + 2)]
        images, lang, state = xs[: self.cameras], xs[self.cameras], xs[self.cameras + 1]
        state = self.state_proj(state).unsqueeze(1)
        x = torch.cat((*images, lang * self.scale, state), dim=1)
        cache = []
        cross_idx = 0
        for i, layer in enumerate(self.layers):
            y = layer.input_layernorm(x)
            k, v = layer.kv(y, self.cos, self.sin)
            if self.cross_flags[i]:
                # Project cross-attention K/V once for all Euler steps.
                a = self.cross[cross_idx]
                cross_idx += 1
                cache.extend(
                    (
                        heads(a.k_proj(merge(k)), self.kv_heads),
                        heads(a.v_proj(merge(v)), self.kv_heads),
                    )
                )
            else:
                cache.extend((k, v))
            if i + 1 < len(self.layers):
                x = layer(x, y, self.cos, self.sin, k, v, self.mask)
        return tuple(cache)


class Step(nn.Module):
    def __init__(
        self,
        length,
        dim=64,
        depth=32,
        chunk=50,
        *,
        width=None,
        hidden=None,
        heads=15,
        kv_heads=5,
        max_action_dim=32,
        cross_layers=None,
    ):
        super().__init__()
        width = heads * dim // 2 if width is None else width
        self.cross_flags = (
            [bool(i % 2) for i in range(depth)]
            if cross_layers is None
            else [bool(c) for c in cross_layers]
        )
        self.action_in_proj = nn.Linear(max_action_dim, width)
        self.action_time_mlp_in = nn.Linear(2 * width, width)
        self.action_time_mlp_out = nn.Linear(width, width)
        self.action_out_proj = nn.Linear(width, max_action_dim)
        self.layers = nn.ModuleList(
            Block(
                dim,
                width,
                self.cross_flags[i],
                hidden=hidden,
                heads=heads,
                kv_heads=kv_heads,
            )
            for i in range(depth)
        )
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.cos, self.sin = rope(length, chunk, dim)
        self.cross_cos, self.cross_sin = rope(0, chunk, dim)
        self.mask = nn.Buffer(
            torch.ones(chunk, length + chunk, dtype=torch.bool).tril(length)
        )

    def forward(self, x, time, *cache):
        x = torch.cat((self.action_in_proj(x), time), dim=2)
        x = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(x)))
        for i, layer in enumerate(self.layers):
            y = layer.input_layernorm(x)
            k, v = cache[2 * i], cache[2 * i + 1]
            if self.cross_flags[i]:
                x = layer(x, y, self.cross_cos, self.cross_sin, k, v, None)
            else:
                ks, vs = layer.kv(y, self.cos, self.sin)
                k, v = torch.cat((k, ks), dim=2), torch.cat((v, vs), dim=2)
                x = layer(x, y, self.cos, self.sin, k, v, self.mask)
        return self.action_out_proj(self.norm(x))


def tensors(file):
    size = int.from_bytes(file.read(8), "little")
    header = json.loads(file.read(size))

    def read(name):
        return torch.from_numpy(read_tensor(file, 8 + size, header[name]))

    return read


def _inspect_header(header, config):
    """Infer vision, VLM and action-expert dimensions from safetensors + config."""
    vlm = "model.vlm_with_expert.vlm.model."
    expert = "model.vlm_with_expert.lm_expert."
    vis = vlm + "vision_model."
    shapes = {k: v["shape"] for k, v in header.items() if isinstance(v, dict)}

    vis_width, _, patch_size, _ = shapes[vis + "embeddings.patch_embedding.weight"]
    grid = math.isqrt(shapes[vis + "embeddings.position_embedding.weight"][0])
    vis_depth = sum(
        f"{vis}encoder.layers.{i}.mlp.fc1.weight" in shapes for i in range(128)
    )
    vis_mlp = shapes[vis + "encoder.layers.0.mlp.fc1.weight"][0]
    vlm_width, proj_in = shapes[vlm + "connector.modality_projection.proj.weight"]
    scale_factor = math.isqrt(proj_in // vis_width)

    vlm_depth = sum(
        f"{vlm}text_model.layers.{i}.self_attn.q_proj.weight" in shapes
        for i in range(128)
    )
    vlm_mlp = shapes[vlm + "text_model.layers.0.mlp.gate_proj.weight"][0]
    vlm_q_out = shapes[vlm + "text_model.layers.0.self_attn.q_proj.weight"][0]
    vlm_kv_out = shapes[vlm + "text_model.layers.0.self_attn.k_proj.weight"][0]

    expert_depth = sum(
        f"{expert}layers.{i}.self_attn.q_proj.weight" in shapes for i in range(128)
    )
    if expert_depth != vlm_depth:
        raise ValueError(
            f"Unsupported num_expert_layers ({expert_depth}) != num_vlm_layers ({vlm_depth})"
        )
    expert_width = shapes[expert + "layers.0.input_layernorm.weight"][0]
    expert_mlp = shapes[expert + "layers.0.mlp.gate_proj.weight"][0]
    max_state_dim = shapes["model.state_proj.weight"][1]
    max_action_dim = shapes["model.action_in_proj.weight"][1]

    # Standard SmolVLM2 uses 64-dim heads; gcd(vis, q, kv) recovers head_dim cleanly.
    head_dim = (
        64
        if vis_width % 64 == 0 and vlm_q_out % 64 == 0 and vlm_kv_out % 64 == 0
        else math.gcd(vis_width, vlm_q_out, vlm_kv_out)
    )
    vlm_heads = vlm_q_out // head_dim
    vlm_kv_heads = vlm_kv_out // head_dim
    vis_heads = vis_width // head_dim

    mode = config.get("attention_mode", "cross_attn")
    every = config.get("self_attn_every_n_layers", 2)
    cross_layers = [
        ("cross" in mode) and not (every > 0 and i % every == 0)
        for i in range(expert_depth)
    ]
    return dict(
        head_dim=head_dim,
        vis_heads=vis_heads,
        vis_grid=grid,
        vis_depth=vis_depth,
        vis_mlp=vis_mlp,
        patch_size=patch_size,
        scale_factor=scale_factor,
        vlm_width=vlm_width,
        vlm_depth=vlm_depth,
        vlm_mlp=vlm_mlp,
        vlm_heads=vlm_heads,
        vlm_kv_heads=vlm_kv_heads,
        expert_width=expert_width,
        expert_depth=expert_depth,
        expert_mlp=expert_mlp,
        max_state_dim=max_state_dim,
        max_action_dim=max_action_dim,
        cross_layers=cross_layers,
    )


def load(directory, tokens, *, cameras=2, chunk_size=50):
    """Build for one instruction length, optionally loading a trusted checkpoint."""
    if directory is None:
        length = cameras * 64 + tokens + 1
        vision, step = Vision(), Step(length, chunk=chunk_size)
        prefix = Prefix(length, step.layers)
        return vision.eval(), prefix.eval(), step.eval(), None
    directory = Path(directory)
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    vlm = "model.vlm_with_expert.vlm.model."
    expert = "model.vlm_with_expert.lm_expert."
    with (directory / "model.safetensors").open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(size))
        spec = _inspect_header(header, config)
        image_tokens = (spec["vis_grid"] // spec["scale_factor"]) ** 2
        length = cameras * image_tokens + tokens + 1
        vision = Vision(
            dim=spec["head_dim"],
            grid=spec["vis_grid"],
            depth=spec["vis_depth"],
            patch_size=spec["patch_size"],
            scale_factor=spec["scale_factor"],
            heads=spec["vis_heads"],
            mlp=spec["vis_mlp"],
            vlm_width=spec["vlm_width"],
        )
        step = Step(
            length,
            dim=spec["head_dim"],
            depth=spec["expert_depth"],
            chunk=chunk_size,
            width=spec["expert_width"],
            hidden=spec["expert_mlp"],
            heads=spec["vlm_heads"],
            kv_heads=spec["vlm_kv_heads"],
            max_action_dim=spec["max_action_dim"],
            cross_layers=spec["cross_layers"],
        )
        prefix = Prefix(
            length,
            step.layers,
            dim=spec["head_dim"],
            width=spec["vlm_width"],
            hidden=spec["vlm_mlp"],
            heads=spec["vlm_heads"],
            kv_heads=spec["vlm_kv_heads"],
            max_state_dim=spec["max_state_dim"],
            cross_layers=spec["cross_layers"],
            cameras=cameras,
        )

        def read(name):
            return torch.from_numpy(read_tensor(file, 8 + size, header[name]))

        def fill(module, path):
            weights = {k: read(path + k) for k in module.state_dict()}
            module.load_state_dict(weights, assign=True)

        v = vlm + "vision_model."
        fill(vision.patch, v + "embeddings.patch_embedding.")
        fill(vision.position, v + "embeddings.position_embedding.")
        fill(vision.layers, v + "encoder.layers.")
        fill(vision.post, v + "post_layernorm.")
        fill(vision.proj, vlm + "connector.modality_projection.proj.")
        fill(prefix.layers, vlm + "text_model.layers.")
        fill(prefix.state_proj, "model.state_proj.")
        for name, module in step.named_children():
            path = expert if name in ("layers", "norm") else "model."
            fill(module, path + name + ".")
        embedding = read(vlm + "text_model.embed_tokens.weight")
    return vision.eval(), prefix.eval(), step.eval(), embedding


def time_features(num_steps, width, *, min_period=0.004, max_period=4.0):
    """Yield the sinusoidal (width,) time embedding of each Euler step."""
    periods = min_period * (max_period / min_period) ** torch.linspace(
        0, 1, width // 2, dtype=torch.float64
    )
    for i in range(num_steps):
        angles = np.float32(1 - i / num_steps) * (2 * math.pi / periods)
        yield torch.cat((angles.sin(), angles.cos())).float()


class WholePolicy(nn.Module):
    """Map RGB frames in [0, 1], physical state and noise to physical actions.

    Pass `language` as frozen (1, L, E) task embeddings, or as an nn.Embedding to
    take (1, L) int32 token ids after the noise. Frozen `noise` drops that input.
    One Vision and one Step instance keep each weight stored once.
    """

    def __init__(self, vision, prefix, step, state, action, language, **options):
        super().__init__()
        self.vision, self.prefix, self.step = vision, prefix, step
        self.state, self.action = state, action
        self.cameras = options.get("cameras", 2)
        resizers = options.get("resizers")
        if resizers is None:
            resizers = [lerobot_utils.Upsample2x() for _ in range(self.cameras)]
        self.resizers = nn.ModuleList(resizers)
        self.num_steps = options.get("num_steps", 10)
        self.action_dim = options.get("action_dim", 7)
        self.embed = language if isinstance(language, nn.Embedding) else None
        self.register_buffer("lang", None if self.embed is not None else language)
        self.register_buffer("noise", options.get("noise"))
        self.num_inputs = (
            self.cameras + 1 + (self.noise is None) + (self.embed is not None)
        )
        pad = prefix.state_proj.in_features - options.get("state_dim", 8)
        self.register_buffer("pad", torch.zeros(1, pad) if pad else None)
        self.register_buffer("two", torch.tensor([2.0]))
        self.register_buffer("one", torch.tensor([-1.0]))
        self.register_buffer("dt", torch.tensor([-1 / self.num_steps]))
        # Broadcast each small time embedding over the chunk at run time. Tracing
        # keeps parameters symbolic, whereas buffer products would be precomputed.
        self.register_buffer("ones", torch.ones(1, step.mask.shape[0], 1))
        width = step.action_in_proj.out_features
        min_period = options.get("min_period", 0.004)
        max_period = options.get("max_period", 4.0)
        for i, time in enumerate(
            time_features(
                self.num_steps, width, min_period=min_period, max_period=max_period
            )
        ):
            time = nn.Parameter(time.reshape(1, 1, -1), requires_grad=False)
            self.register_parameter(f"time{i}", time)

    def forward(self, *inputs):
        xs = [inputs[i] for i in range(self.num_inputs)]
        frames = xs[: self.cameras]
        state = xs[self.cameras]
        rest = xs[self.cameras + 1 :]
        noise = rest[0] if self.noise is None else self.noise
        lang = self.lang
        if self.embed is not None:
            lang = self.embed(rest[int(self.noise is None)])
        images = [
            resizer(x) * self.two + self.one
            for resizer, x in zip(self.resizers, frames, strict=True)
        ]
        state = self.state(state)
        if self.pad is not None:
            state = torch.cat((state, self.pad), dim=1)
        cache = self.prefix(*(self.vision(img) for img in images), lang, state)
        x = noise
        for i in range(self.num_steps):
            time = getattr(self, f"time{i}") * self.ones
            x = x + self.step(x, time, *cache) * self.dt
        return self.action(x[..., : self.action_dim])


tokenize = lerobot_utils.tokenize


def cameras(config):
    """Physical camera keys in checkpoint order, excluding empty_camera slots."""
    features = (
        config["input_features"] if isinstance(config, dict) else config.input_features
    )
    result = []
    for key, feature in features.items():
        ftype = feature["type"] if isinstance(feature, dict) else feature.type.value
        if ftype == "VISUAL" and not key.startswith(EMPTY):
            result.append(key)
    return result


def predict(policy, pre, post, batch, *, task=None, tokens=None, noise=None):
    """LeRobot's action chunk. Token IDs replace the prompt and are all attended."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    batch = pre(dict(batch, task=task or ""))
    if tokens is not None:
        batch[OBS_LANGUAGE_TOKENS] = tokens.long()
        batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones_like(tokens, dtype=torch.bool)
    return post(policy.predict_action_chunk(batch, noise=noise))


def whole_policy(checkpoint, task=None, *, token_length=None, fixed_noise_seed=None):
    """Return (policy, example inputs) for a local SmolVLA checkpoint.

    A task string (or its token ids) freezes the language embeddings. Otherwise
    the policy takes token_length int32 ids. A noise seed freezes the noise.
    """
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    if config.get("type") != "smolvla":
        raise ValueError(f"Expected a smolvla checkpoint, got {config.get('type')!r}")
    if config.get("n_obs_steps", 1) != 1:
        raise ValueError(f"Unsupported n_obs_steps={config.get('n_obs_steps')!r}")
    if config.get("adapt_to_pi_aloha") or config.get("use_delta_joint_actions_aloha"):
        raise ValueError("Unsupported ALOHA joint adaptation in SmolVLA config")
    if config.get("add_image_special_tokens"):
        raise ValueError("Unsupported add_image_special_tokens=True in SmolVLA config")
    rtc = config.get("rtc_config")
    if isinstance(rtc, dict) and rtc.get("enabled"):
        raise ValueError("Unsupported real-time chunking in SmolVLA config")
    features = config["input_features"]
    cam_keys = cameras(config)
    if not cam_keys:
        raise ValueError(
            "Expected at least one VISUAL camera feature in SmolVLA config"
        )
    for key in cam_keys:
        shape = features[key]["shape"]
        if len(shape) != 3 or shape[0] != 3:
            raise ValueError(f"Expected 3-channel RGB camera {key!r}, got {shape!r}")
    state_feature = features.get("observation.state")
    if state_feature is None or len(state_feature["shape"]) != 1:
        raise ValueError("SmolVLA export needs a 1D observation.state feature")
    extra = [
        k
        for k in features
        if k != "observation.state" and k not in cam_keys and not k.startswith(EMPTY)
    ]
    if extra:
        raise ValueError(f"Unsupported SmolVLA input features: {', '.join(extra)}")
    action_shape = config["output_features"]["action"]["shape"]
    if len(action_shape) != 1:
        raise ValueError(f"Expected 1D action feature, got {action_shape!r}")
    state_dim = state_feature["shape"][0]
    action_dim = action_shape[0]
    chunk_size = config["chunk_size"]
    max_state_dim = config["max_state_dim"]
    max_action_dim = config["max_action_dim"]
    if not 1 <= state_dim <= max_state_dim:
        raise ValueError(f"state_dim {state_dim} exceeds max_state_dim {max_state_dim}")
    if not 1 <= action_dim <= max_action_dim:
        raise ValueError(
            f"action_dim {action_dim} exceeds max_action_dim {max_action_dim}"
        )

    pre = lerobot_utils.processor_step(
        checkpoint, "policy_preprocessor", "normalizer_processor"
    )
    if pre[0]["norm_map"].get("VISUAL", "IDENTITY") != "IDENTITY":
        raise ValueError("Expected IDENTITY normalization for SmolVLA images")
    post = lerobot_utils.processor_step(
        checkpoint, "policy_postprocessor", "unnormalizer_processor"
    )
    ids = tokenize(checkpoint, task) if isinstance(task, str) else task
    if (ids is None) == (token_length is None):
        raise ValueError("Pass either a task or token_length")
    length = token_length if ids is None else len(ids)
    if (len(cam_keys), chunk_size) == (2, 50):
        vision, prefix, step, embedding = load(checkpoint, length)
    else:
        vision, prefix, step, embedding = load(
            checkpoint, length, cameras=len(cam_keys), chunk_size=chunk_size
        )
    vision_size = vision.grid * vision.patch_size
    resize_cfg = config.get("resize_imgs_with_padding")
    if resize_cfg is not None:
        # SmolVLA config stores (width, height); tensors are (C, height, width).
        target = (resize_cfg[1], resize_cfg[0])
    else:
        target = (vision_size, vision_size)
    if target != (vision_size, vision_size):
        raise ValueError(
            f"SmolVLA vision grid expects {vision_size}x{vision_size}, "
            f"got resize_imgs_with_padding={resize_cfg!r}"
        )
    resizers = []
    for key in cam_keys:
        cam_hw = tuple(features[key]["shape"][1:])
        if resize_cfg is None and cam_hw != target:
            raise ValueError(
                f"Camera {key!r} has shape {cam_hw}, expected {target} without resizing"
            )
        resizers.append(make_resizer(cam_hw, target))

    if ids is None:
        language = nn.Embedding.from_pretrained(embedding)
    else:
        language = embedding[torch.tensor([list(ids)])]
    noise = None
    if fixed_noise_seed is not None:
        generator = torch.Generator().manual_seed(fixed_noise_seed)
        noise = torch.randn(1, chunk_size, max_action_dim, generator=generator)
    model = WholePolicy(
        vision,
        prefix,
        step,
        lerobot_utils.affine(pre, "observation.state"),
        lerobot_utils.affine(post, "action", inverse=True),
        language,
        cameras=len(cam_keys),
        resizers=resizers,
        state_dim=state_dim,
        action_dim=action_dim,
        noise=noise,
        num_steps=config["num_steps"],
        min_period=config.get("min_period", 0.004),
        max_period=config.get("max_period", 4.0),
    )
    inputs = [torch.zeros(1, *features[k]["shape"]) for k in cam_keys]
    inputs.append(torch.zeros(1, state_dim))
    if noise is None:
        inputs.append(torch.zeros(1, chunk_size, max_action_dim))
    if ids is None:
        inputs.append(torch.zeros(1, length, dtype=torch.int32))
    return model.eval(), tuple(inputs)


def export_spec(checkpoint, options):
    """The common export contract (see _adapters.ExportSpec) for SmolVLA."""
    from huggingface_hub import hf_hub_download
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAConfig, SmolVLAPolicy

    from . import _adapters

    _adapters.require_language("smolvla", options)
    path, local = checkpoint.path, checkpoint.local
    ids = None
    if options.task is not None:
        ids = tokenize(path, options.task, local_files_only=local)
    model, inputs = whole_policy(
        path, ids, token_length=options.tokens, fixed_noise_seed=options.fixed_noise
    )
    config = SmolVLAConfig.from_pretrained(path, cli_overrides=["--device=cpu"])
    # The checkpoint already contains all VLM weights. LeRobot still needs its
    # architecture and processor. Resolve only cached assets for a local export.
    config.load_vlm_weights = False
    if local and not Path(config.vlm_model_name).is_dir():
        asset = hf_hub_download(
            config.vlm_model_name, "config.json", local_files_only=True
        )
        config.vlm_model_name = str(Path(asset).parent)
    names = [*cameras(config), "observation.state"]
    names += [_adapters.NOISE] * (model.noise is None)
    names += [_adapters.TOKENS] * (ids is None)
    names = tuple(names)
    fixed = model.noise

    def run(policy, pre, post, batch):
        noise = batch.pop(_adapters.NOISE, fixed)
        tokens = batch.pop(_adapters.TOKENS, None)
        return predict(
            policy, pre, post, batch, task=options.task, tokens=tokens, noise=noise
        )

    reference = _adapters.Reference(
        checkpoint,
        names,
        lambda: SmolVLAPolicy.from_pretrained(path, config=config, strict=True),
        run,
        lambda policy: {
            "tokenizer_processor": {"tokenizer_name": policy.config.vlm_model_name}
        },
    )
    meta = _adapters.metadata(
        checkpoint,
        names,
        chunk_size=model.ones.shape[1],
        n_action_steps=config.n_action_steps,
        task=options.task,
        fixed_noise=options.fixed_noise,
        num_inference_steps=model.num_steps,
    )
    return _adapters.ExportSpec(model, inputs, names, reference, meta)
