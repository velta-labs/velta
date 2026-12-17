"""Whole SmolVLA policies (HuggingFaceVLA/smolvla_libero layout) for LeRobot 0.7.1."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import _processors as lerobot_utils
from ._processors import heads, merge, read_tensor, rotate


class VisionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(width, eps=1e-6)
        self.layer_norm2 = nn.LayerNorm(width, eps=1e-6)
        self.self_attn = nn.Module()
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(self.self_attn, name, nn.Linear(width, width))
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(width, 4 * width)
        self.mlp.fc2 = nn.Linear(4 * width, width)

    def forward(self, x):
        a = self.self_attn
        y = self.layer_norm1(x)
        q, k, v = (heads(proj(y), 12) for proj in (a.q_proj, a.k_proj, a.v_proj))
        x = x + a.out_proj(merge(F.scaled_dot_product_attention(q, k, v)))
        y = self.mlp.fc1(self.layer_norm2(x))
        return x + self.mlp.fc2(F.gelu(y, approximate="tanh"))


class Vision(nn.Module):
    def __init__(self, dim=64, grid=32, depth=12):
        super().__init__()
        width = 12 * dim
        self.grid, self.width = grid, width
        self.patch = nn.Conv2d(3, width, 16, stride=16)
        self.position = nn.Embedding(grid**2, width)
        self.layers = nn.ModuleList(VisionBlock(width) for _ in range(depth))
        self.post = nn.LayerNorm(width, eps=1e-6)
        self.proj = nn.Linear(16 * width, 15 * dim, bias=False)
        self.scale = nn.Buffer(torch.tensor([math.sqrt(15 * dim)]))

    def forward(self, image):
        x = self.patch(image).reshape(1, self.width, -1).transpose(1, 2)
        x = x + self.position.weight
        for layer in self.layers:
            x = layer(x)
        # The connector packs each 4x4 patch neighborhood into one token.
        g, w = self.grid // 4, self.width
        x = self.post(x).reshape(1, 4 * g, g, 4 * w).transpose(1, 2)
        x = x.reshape(1, g, g, 16 * w).transpose(1, 2).reshape(1, g * g, 16 * w)
        return self.proj(x) * self.scale


def rope(start, length, dim):
    periods = 10000 ** (np.arange(0, dim, 2, dtype=np.float32) / dim)
    angles = np.arange(start, start + length, dtype=np.float32)[:, None] / periods
    return tuple(
        nn.Buffer(torch.from_numpy(fn(angles, dtype=np.float64)).float().repeat(1, 2))
        for fn in (np.cos, np.sin)
    )


class Block(nn.Module):
    """The language model and the narrower expert share the same head dimensions."""

    def __init__(self, dim, width, cross=False):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(width, eps=1e-5)
        self.post_attention_layernorm = nn.RMSNorm(width, eps=1e-5)
        a = self.self_attn = nn.Module()
        a.q_proj = nn.Linear(width, 15 * dim, bias=False)
        a.k_proj = nn.Linear(5 * dim if cross else width, 5 * dim, bias=False)
        a.v_proj = nn.Linear(5 * dim if cross else width, 5 * dim, bias=False)
        a.o_proj = nn.Linear(15 * dim, width, bias=False)
        m = self.mlp = nn.Module()
        hidden = width * 8 // 3
        m.gate_proj = nn.Linear(width, hidden, bias=False)
        m.up_proj = nn.Linear(width, hidden, bias=False)
        m.down_proj = nn.Linear(hidden, width, bias=False)

    def kv(self, y, cos, sin):
        a = self.self_attn
        return rotate(heads(a.k_proj(y), 5), cos, sin), heads(a.v_proj(y), 5)

    def forward(self, x, y, cos, sin, k, v, mask):
        a, m = self.self_attn, self.mlp
        q = rotate(heads(a.q_proj(y), 15), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        x = x + a.o_proj(merge(y))
        y = self.post_attention_layernorm(x)
        return x + m.down_proj(F.silu(m.gate_proj(y)) * m.up_proj(y))


class Prefix(nn.Module):
    def __init__(self, length, expert, dim=64):
        super().__init__()
        width = 15 * dim
        self.layers = nn.ModuleList(Block(dim, width) for _ in expert)
        self.cross = nn.ModuleList(layer.self_attn for layer in expert[1::2])
        self.state_proj = nn.Linear(32, width)
        self.scale = nn.Buffer(torch.tensor([math.sqrt(width)]))
        self.cos, self.sin = rope(0, length, dim)
        # Only the state token can see the state.
        mask = torch.ones(length, length, dtype=torch.bool)
        mask[:-1, -1] = False
        self.mask = nn.Buffer(mask)

    def forward(self, image, wrist, lang, state):
        state = self.state_proj(state).unsqueeze(1)
        x = torch.cat((image, wrist, lang * self.scale, state), dim=1)
        cache = []
        for i, layer in enumerate(self.layers):
            y = layer.input_layernorm(x)
            k, v = layer.kv(y, self.cos, self.sin)
            if i % 2:
                # Project cross-attention K/V once for all ten Euler steps.
                a = self.cross[i // 2]
                cache.extend(
                    (heads(a.k_proj(merge(k)), 5), heads(a.v_proj(merge(v)), 5))
                )
            else:
                cache.extend((k, v))
            if i + 1 < len(self.layers):
                x = layer(x, y, self.cos, self.sin, k, v, self.mask)
        return tuple(cache)


class Step(nn.Module):
    def __init__(self, length, dim=64, depth=32, chunk=50):
        super().__init__()
        width = 15 * dim // 2
        self.action_in_proj = nn.Linear(32, width)
        self.action_time_mlp_in = nn.Linear(2 * width, width)
        self.action_time_mlp_out = nn.Linear(width, width)
        self.action_out_proj = nn.Linear(width, 32)
        self.layers = nn.ModuleList(Block(dim, width, i % 2) for i in range(depth))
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
            if i % 2:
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


def load(directory, tokens):
    """Build for one instruction length, optionally loading a trusted checkpoint."""
    length = 2 * 64 + tokens + 1
    vision, step = Vision(), Step(length)
    prefix = Prefix(length, step.layers)
    if directory is None:
        return vision.eval(), prefix.eval(), step.eval(), None
    vlm = "model.vlm_with_expert.vlm.model."
    expert = "model.vlm_with_expert.lm_expert."
    with (Path(directory) / "model.safetensors").open("rb") as file:
        tensor = tensors(file)

        def fill(module, path):
            weights = {k: tensor(path + k) for k in module.state_dict()}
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
        embedding = tensor(vlm + "text_model.embed_tokens.weight")
    return vision.eval(), prefix.eval(), step.eval(), embedding


def time_features(num_steps, width):
    """Yield the sinusoidal (width,) time embedding of each Euler step."""
    periods = 0.004 * 1000 ** torch.linspace(0, 1, width // 2, dtype=torch.float64)
    for i in range(num_steps):
        angles = np.float32(1 - i / num_steps) * (2 * math.pi / periods)
        yield torch.cat((angles.sin(), angles.cos())).float()


class WholePolicy(nn.Module):
    """Map two RGB frames in [0, 1], physical state and noise to physical actions.

    Pass `language` as frozen (1, L, E) task embeddings, or as an nn.Embedding to
    take (1, L) int32 token ids after the noise. Frozen `noise` drops that input.
    One Vision and one Step instance keep each weight stored once.
    """

    def __init__(self, vision, prefix, step, state, action, language, **options):
        super().__init__()
        self.vision, self.prefix, self.step = vision, prefix, step
        self.state, self.action = state, action
        self.resize = lerobot_utils.Upsample2x()
        self.num_steps = options.get("num_steps", 10)
        self.action_dim = options.get("action_dim", 7)
        self.embed = language if isinstance(language, nn.Embedding) else None
        self.register_buffer("lang", None if self.embed is not None else language)
        self.register_buffer("noise", options.get("noise"))
        pad = prefix.state_proj.in_features - options.get("state_dim", 8)
        self.register_buffer("pad", torch.zeros(1, pad))
        self.register_buffer("two", torch.tensor([2.0]))
        self.register_buffer("one", torch.tensor([-1.0]))
        self.register_buffer("dt", torch.tensor([-1 / self.num_steps]))
        # Broadcast each small time embedding over the chunk at run time. Tracing
        # keeps parameters symbolic, whereas buffer products would be precomputed.
        self.register_buffer("ones", torch.ones(1, step.mask.shape[0], 1))
        width = step.action_in_proj.out_features
        for i, time in enumerate(time_features(self.num_steps, width)):
            time = nn.Parameter(time.reshape(1, 1, -1), requires_grad=False)
            self.register_parameter(f"time{i}", time)

    def forward(self, front, wrist, state, *inputs):
        noise = inputs[0] if self.noise is None else self.noise
        lang = self.lang
        if self.embed is not None:
            lang = self.embed(inputs[int(self.noise is None)])
        images = [self.resize(x) * self.two + self.one for x in (front, wrist)]
        state = torch.cat((self.state(state), self.pad), dim=1)
        cache = self.prefix(*map(self.vision, images), lang, state)
        x = noise
        for i in range(self.num_steps):
            time = getattr(self, f"time{i}") * self.ones
            x = x + self.step(x, time, *cache) * self.dt
        return self.action(x[..., : self.action_dim])


tokenize = lerobot_utils.tokenize


def predict(policy, pre, post, batch, *, task=None, tokens=None, noise=None):
    """LeRobot's action chunk. Token IDs replace the prompt and are all attended."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    batch = pre(dict(batch, task=task or ""))
    if tokens is not None:
        batch[OBS_LANGUAGE_TOKENS] = tokens.long()
        batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.ones_like(tokens, dtype=torch.bool)
    return post(policy.predict_action_chunk(batch, noise=noise))


def whole_policy(checkpoint, task=None, *, token_length=None, fixed_noise_seed=None):
    """Return (policy, example inputs) for a local smolvla_libero-style checkpoint.

    A task string (or its token ids) freezes the language embeddings. Otherwise
    the policy takes token_length int32 ids. A noise seed freezes the noise.
    """
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / "config.json").read_text())
    features = config["input_features"]
    cameras = [k for k, f in features.items() if f["type"] == "VISUAL"]
    action = config["output_features"]["action"]["shape"]
    if (
        config["type"] != "smolvla"
        or [features[k]["shape"] for k in cameras] != [[3, 256, 256]] * 2
        or features.get("observation.state", {}).get("shape") != [8]
        or len(features) != 3
        or action != [7]
        or config["resize_imgs_with_padding"] != [512, 512]
        or (config["chunk_size"], config["max_state_dim"]) != (50, 32)
        or (config["max_action_dim"], config["empty_cameras"]) != (32, 0)
    ):
        raise ValueError(
            "Expected a SmolVLA checkpoint with two 3x256x256 cameras, 8 state "
            "and 7 action dimensions, a 50-step chunk and 512x512 resizing"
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
    vision, prefix, step, embedding = load(checkpoint, length)
    if ids is None:
        language = nn.Embedding.from_pretrained(embedding)
    else:
        language = embedding[torch.tensor([list(ids)])]
    noise = None
    if fixed_noise_seed is not None:
        generator = torch.Generator().manual_seed(fixed_noise_seed)
        noise = torch.randn(1, 50, 32, generator=generator)
    model = WholePolicy(
        vision,
        prefix,
        step,
        lerobot_utils.affine(pre, "observation.state"),
        lerobot_utils.affine(post, "action", inverse=True),
        language,
        noise=noise,
        num_steps=config["num_steps"],
    )
    inputs = [torch.zeros(1, 3, 256, 256), torch.zeros(1, 3, 256, 256)]
    inputs.append(torch.zeros(1, 8))
    if noise is None:
        inputs.append(torch.zeros(1, 50, 32))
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
    names = [*config.image_features, "observation.state"]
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
        task=options.task,
        fixed_noise=options.fixed_noise,
        num_inference_steps=model.num_steps,
    )
    return _adapters.ExportSpec(model, inputs, names, reference, meta)
