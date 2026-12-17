"""Whole LeRobot 0.7.1 PI0 and PI0.5 policies with the Euler steps unrolled.

The file maps one RGB frame in [0, 1] per camera, the physical state (PI0 only),
flow-matching noise and optional token IDs to a chunk of physical actions. SigLIP,
PaliGemma and the action expert follow LeRobot, and every Euler step shares one
stored expert.
"""

import io
import json
import logging
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding
from lerobot.policies.pi0 import modeling_pi0
from lerobot.policies.pi05 import modeling_pi05
from lerobot.utils.constants import (
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OBS_STATE,
)
from torch import nn
from torch.nn import functional as F

from . import _processors as lerobot_utils
from ._processors import heads, merge, rotate

MODULES = {"pi0": modeling_pi0, "pi05": modeling_pi05}
POLICIES = {"pi0": "PI0Policy", "pi05": "PI05Policy"}
HEADS, VISION_HEADS = 8, 16  # Every Gemma variant and SigLIP So400m.
EMPTY = "observation.images.empty_camera_"
# Reduced sample: Gemma (width, depth, mlp, heads, kv heads, head dim), SigLIP, vocab.
SAMPLE = (
    (64, 2, 128, HEADS, 1, 8),
    (32, 2, 64, HEADS, 1, 8),
    dict(hidden_size=32, num_hidden_layers=2, intermediate_size=64, patch_size=4),
    128,
)


def inspect(checkpoint):
    """Read the model sizes from the safetensors header of a checkpoint."""
    with (Path(checkpoint) / "model.safetensors").open("rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    shapes = {k.removeprefix("model."): v.get("shape") for k, v in header.items()}
    pali = "paligemma_with_expert.paligemma."

    def gemma(prefix):
        depth = sum(
            f"{prefix}layers.{i}.mlp.gate_proj.weight" in shapes for i in range(99)
        )
        mlp, width = shapes[prefix + "layers.0.mlp.gate_proj.weight"]
        head_dim = shapes[prefix + "layers.0.self_attn.q_proj.weight"][0] // HEADS
        kv = shapes[prefix + "layers.0.self_attn.k_proj.weight"][0] // head_dim
        return width, depth, mlp, HEADS, kv, head_dim

    tower = pali + "model.vision_tower."
    hidden, _, patch_size, _ = shapes[tower + "embeddings.patch_embedding.weight"]
    vision = dict(
        hidden_size=hidden,
        num_hidden_layers=sum(
            f"{tower}encoder.layers.{i}.mlp.fc1.weight" in shapes for i in range(99)
        ),
        intermediate_size=shapes[tower + "encoder.layers.0.mlp.fc1.weight"][0],
        patch_size=patch_size,
    )
    table = shapes.get(pali + "model.language_model.embed_tokens.weight")
    vocab = (table or shapes[pali + "lm_head.weight"])[0]
    return (
        gemma(pali + "model.language_model."),
        gemma("paligemma_with_expert.gemma_expert.model."),
        vision,
        vocab,
    )


@contextmanager
def sized(kind, dims):
    """Build LeRobot's own classes with these sizes (LeRobot fixes two variants)."""
    module = MODULES[kind]
    vlm, expert, vision, vocab = dims
    pali, gemma = (
        module.PaliGemmaForConditionalGenerationWithPiGemma,
        module.PiGemmaForCausalLM,
    )

    def paligemma(config):
        config.vision_config.update(dict(vision, num_attention_heads=VISION_HEADS))
        config.vision_config.projection_dim = vlm[0]
        config.text_config.vocab_size = vocab
        return pali(config=config)

    def action_expert(config):
        config.vocab_size = vocab
        return gemma(config=config)

    variants = [module.GemmaConfig(*vlm), module.GemmaConfig(*expert)]
    with (
        patch.object(module, "get_gemma_config", side_effect=variants),
        patch.object(module, "PaliGemmaForConditionalGenerationWithPiGemma", paligemma),
        patch.object(module, "PiGemmaForCausalLM", action_expert),
    ):
        yield


def load(checkpoint):
    """Load a trusted local PI0 or PI0.5 checkpoint in float32 on the CPU."""
    kind = json.loads((Path(checkpoint) / "config.json").read_text())["type"]
    cls = getattr(MODULES[kind], POLICIES[kind])
    config = cls.config_class.from_pretrained(
        checkpoint, cli_overrides=["--device=cpu"]
    )
    config.dtype = torch.float32
    log = io.StringIO()
    logging.disable(logging.WARNING)  # LeRobot warns about every patch embedding.
    try:
        with sized(kind, inspect(checkpoint)), redirect_stdout(log):
            policy = cls.from_pretrained(checkpoint, config=config, strict=True)
    finally:
        logging.disable(logging.NOTSET)
    if "Could not load" in log.getvalue():  # LeRobot falls back to random weights.
        raise ValueError(f"Could not load {checkpoint}: {log.getvalue()}")
    return policy.eval()


def rope(rotary, positions):
    """Rotary cos and sin exactly as transformers computes them for int positions."""
    freqs = positions[..., None].float() * rotary.inv_freq.float()
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos() * rotary.attention_scaling, emb.sin() * rotary.attention_scaling


def residual(x, y, gate):
    return x + y if gate is None else x + y * gate


class Norm(nn.Module):
    """Gemma's RMSNorm scales by (1 + weight). Fold it into nn.RMSNorm."""

    def __init__(self, norm):
        super().__init__()
        self.norm = nn.RMSNorm(norm.dim, eps=norm.eps)
        self.norm.weight = nn.Parameter(1.0 + norm.weight.detach().float(), False)

    def forward(self, x, cond=None):
        return self.norm(x), None


class AdaNorm(nn.Module):
    """PI0.5's adaptive RMSNorm: scale, shift and a residual gate from the time."""

    def __init__(self, norm):
        super().__init__()
        self.norm = nn.RMSNorm(norm.dim, eps=norm.eps, elementwise_affine=False)
        self.dense, self.width = norm.dense, norm.dim
        self.register_buffer("one", torch.ones(1))

    def forward(self, x, cond):
        m, w = self.dense(cond), self.width
        return self.norm(x) * (m[..., :w] + self.one) + m[..., w : 2 * w], m[
            ..., 2 * w :
        ]


class Layer(nn.Module):
    """One Gemma decoder layer of PaliGemma or the action expert."""

    def __init__(self, layer, adaptive=False):
        super().__init__()
        norm = AdaNorm if adaptive else Norm
        self.norm1 = norm(layer.input_layernorm)
        self.norm2 = norm(layer.post_attention_layernorm)
        a, self.mlp = layer.self_attn, layer.mlp
        self.q, self.k, self.v, self.o = a.q_proj, a.k_proj, a.v_proj, a.o_proj
        self.heads, self.kv_heads = (
            a.config.num_attention_heads,
            a.config.num_key_value_heads,
        )

    def kv(self, y, cos, sin):
        k = rotate(heads(self.k(y), self.kv_heads), cos, sin)
        return k, heads(self.v(y), self.kv_heads)

    def forward(self, x, y, gate, cos, sin, k, v, mask, cond=None):
        q = rotate(heads(self.q(y), self.heads), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        x = residual(x, self.o(merge(y)), gate)
        y, gate = self.norm2(x, cond)
        m = self.mlp
        y = m.down_proj(F.gelu(m.gate_proj(y), approximate="tanh") * m.up_proj(y))
        return residual(x, y, gate)


class Vision(nn.Module):
    """SigLIP and the PaliGemma projector, stored once for every camera."""

    def __init__(self, paligemma):
        super().__init__()
        tower = paligemma.model.vision_tower
        self.patch = tower.embeddings.patch_embedding
        self.position = tower.embeddings.position_embedding
        self.layers, self.post = tower.encoder.layers, tower.post_layernorm
        self.proj = paligemma.model.multi_modal_projector.linear
        self.heads = tower.config.num_attention_heads

    def forward(self, x):
        x = self.patch(x)
        x = x.reshape(1, x.shape[1], -1).transpose(1, 2) + self.position.weight
        for layer in self.layers:
            a, y = layer.self_attn, layer.layer_norm1(x)
            q, k, v = (heads(f(y), self.heads) for f in (a.q_proj, a.k_proj, a.v_proj))
            x = x + a.out_proj(merge(F.scaled_dot_product_attention(q, k, v)))
            y = layer.mlp.fc1(layer.layer_norm2(x))
            x = x + layer.mlp.fc2(F.gelu(y, approximate="tanh"))
        return self.proj(self.post(x))


def resize_matrix(size, resized, target):
    """(target, size) weights of LeRobot's bilinear resize with centered zero padding."""
    eye = torch.eye(size).reshape(1, size, 1, size)
    weights = F.interpolate(
        eye, size=(1, resized), mode="bilinear", align_corners=False
    )
    before = (target - resized) // 2
    return F.pad(
        weights.reshape(size, resized).T, (0, 0, before, target - resized - before)
    )


class Resize(nn.Module):
    """resize_with_pad_torch as two Linear maps, then a clamp to [0, 1]."""

    def __init__(self, shape, resolution):
        super().__init__()
        (h, w), (height, width) = shape, resolution
        self.exact = (h, w) == (height, width)
        ratio = max(w / width, h / height)
        for name, n, size in (("rows", h, height), ("cols", w, width)):
            layer = nn.Linear(n, size, bias=False)
            layer.weight = nn.Parameter(resize_matrix(n, int(n / ratio), size), False)
            setattr(self, name, layer)
        self.register_buffer("minus_one", torch.tensor([-1.0]))

    def forward(self, x):
        if self.exact:
            return x
        x = self.rows(self.cols(x).transpose(2, 3)).transpose(2, 3)
        return F.relu(x) + -F.relu(x + self.minus_one)


class Prefix(nn.Module):
    """PaliGemma over images and language. Returns each layer's keys and values."""

    def __init__(self, layers, cos, sin):
        super().__init__()
        self.layers = nn.ModuleList(Layer(layer) for layer in layers)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x, mask):
        cache = []
        for i, layer in enumerate(self.layers):
            y, _ = layer.norm1(x)
            k, v = layer.kv(y, self.cos, self.sin)
            cache += [k, v]
            if i + 1 < len(
                self.layers
            ):  # The last layer only supplies keys and values.
                x = layer(x, y, None, self.cos, self.sin, k, v, mask)
        return cache


class Step(nn.Module):
    """One velocity evaluation of the action expert on the cached prefix."""

    def __init__(self, model, adaptive):
        super().__init__()
        expert = model.paligemma_with_expert.gemma_expert.model
        self.adaptive = adaptive
        self.layers = nn.ModuleList(Layer(layer, adaptive) for layer in expert.layers)
        self.norm = (AdaNorm if adaptive else Norm)(expert.norm)
        names = ["action_in_proj", "action_out_proj"]
        names += ["time_mlp_in", "time_mlp_out"] if adaptive else []
        names += [] if adaptive else ["action_time_mlp_in", "action_time_mlp_out"]
        for name in names:
            setattr(self, name, getattr(model, name))

    def forward(self, x, time, state, cos, sin, mask, cache):
        x, cond = self.action_in_proj(x), None
        if self.adaptive:
            cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time))))
        else:
            x = self.action_time_mlp_in(torch.cat((x, time), dim=2))
            x = torch.cat((state, self.action_time_mlp_out(F.silu(x))), dim=1)
        for i, layer in enumerate(self.layers):
            y, gate = layer.norm1(x, cond)
            k, v = layer.kv(y, cos, sin)
            k, v = (
                torch.cat((c, s), dim=2)
                for c, s in zip(cache[2 * i : 2 * i + 2], (k, v))
            )
            x = layer(x, y, gate, cos, sin, k, v, mask, cond)
        y, _ = self.norm(x, cond)
        return self.action_out_proj(y if self.adaptive else y[:, 1:])


class Task(nn.Module):
    """A frozen instruction: embeddings, static masks and suffix rotary tables."""

    def __init__(self, lang, mask, cos, sin):
        super().__init__()
        self.length = lang.shape[1]
        for name, value in (("lang", lang), ("mask", mask), ("cos", cos), ("sin", sin)):
            self.register_buffer(name, value)

    def forward(self):
        return self.lang, None, self.mask, self.cos, self.sin


class Tokens(nn.Module):
    """Right-padded (1, L) token IDs with pad ID 0, as LeRobot's tokenizer gives them.

    Attention masks exclude padding. The suffix starts after the valid tokens, so an
    attention with one-dimensional heads picks the rotary rows of that position: its
    scores 1024 * j select the last valid j exactly (softmax underflows the rest).
    """

    def __init__(self, embed, scale, images, length, suffix, block, rotary):
        super().__init__()
        if not 0 < length < 256:
            raise ValueError("--tokens L needs 0 < L < 256")
        self.length = length
        self.embed = nn.Embedding.from_pretrained(embed.detach(), freeze=True)
        positions = images + torch.arange(length + 1)[:, None] + torch.arange(suffix)
        cos, sin = rope(rotary, positions)  # Rows for 0..L valid tokens.
        self.size = cos[0].numel()
        self.shape = (1, 1, suffix, cos.shape[-1])
        buffers = dict(
            scale=scale.reshape(1).float(),
            lo=torch.tensor([-(2**31), 1], dtype=torch.int32).reshape(1, 1, 1, 2),
            q0=torch.zeros(1, 1, length, 1),
            k0=torch.zeros(1, 1, 2, 1),
            v0=torch.tensor([-1.0, 1.0]).reshape(1, 1, 2, 1),
            images=torch.zeros(1, images),
            zero=torch.zeros(1, 1),
            beta=torch.full((1, 1, 1, 1), 1024.0),
            keys=torch.arange(length + 1.0).reshape(1, 1, -1, 1),
            table=torch.cat((cos.flatten(1), sin.flatten(1)), 1)[None, None],
            rows=None if block is None else torch.zeros(1, 1, suffix, 1),
            block=block,
            tail=torch.zeros(1, suffix) if block is None else None,
        )
        for name, value in buffers.items():
            self.register_buffer(name, value)

    def forward(self, ids):
        lang = self.embed(ids) * self.scale
        # Mean over keys -1 (always included) and 1 (real tokens): 0 if valid, -1 if pad.
        both = self.lo <= ids.reshape(1, 1, -1, 1)
        valid = F.scaled_dot_product_attention(
            self.q0, self.k0, self.v0, attn_mask=both
        )
        valid = valid.reshape(1, -1)
        prefix = torch.cat((self.images, valid), dim=1)
        last = self.zero <= torch.cat((self.zero, valid), dim=1)
        rows = F.scaled_dot_product_attention(
            self.beta, self.keys, self.table, attn_mask=last, scale=1.0
        )
        cos = rows[..., : self.size].reshape(self.shape)
        sin = rows[..., self.size :].reshape(self.shape)
        if self.block is None:
            bias = torch.cat((prefix, self.tail), dim=1)
        else:
            bias = prefix.reshape(1, 1, 1, -1) + self.rows
            bias = torch.cat((bias, self.block), dim=3)
        return lang, self.zero <= prefix, self.zero <= bias, cos, sin


class WholePolicy(nn.Module):
    """Map frames, state (PI0), noise and optional token IDs to physical actions."""

    def __init__(
        self, model, config, state, action, language, *, noise=None, steps=None
    ):
        super().__init__()
        self.adaptive = config.type == "pi05"
        self.keys = cameras(config)
        self.cameras = len(self.keys)
        self.keys += [] if self.adaptive else [OBS_STATE]
        self.keys += ["noise"] * (noise is None)
        self.keys += ["tokens"] * isinstance(language, Tokens)
        pali = model.paligemma_with_expert.paligemma
        self.vision = Vision(pali)
        shapes = [config.input_features[k].shape[1:] for k in self.keys[: self.cameras]]
        self.resize = nn.ModuleList(Resize(s, config.image_resolution) for s in shapes)
        self.language, self.state, self.action = language, state, action
        if not self.adaptive:
            self.state_proj = model.state_proj
            pad = config.max_state_dim - config.input_features[OBS_STATE].shape[0]
            self.register_buffer("pad", torch.zeros(1, pad) if pad else None)
        self.action_dim = config.output_features["action"].shape[0]
        images = (
            self.cameras
            * (config.image_resolution[0] // self.vision.patch.stride[0]) ** 2
        )
        length = images + language.length
        lm = pali.model.language_model
        self.prefix = Prefix(lm.layers, *rope(lm.rotary_emb, torch.arange(length)))
        self.step = Step(model, self.adaptive)
        self.register_buffer("noise", noise)
        self.register_buffer("two", torch.tensor([2.0]))
        self.register_buffer("minus_one", torch.tensor([-1.0]))
        self.num_steps = steps or config.num_inference_steps
        self.register_buffer("dt", torch.tensor([-1.0 / self.num_steps]))
        self.register_buffer("ones", torch.ones(1, config.chunk_size, 1))
        width = model.action_in_proj.out_features
        for i in range(self.num_steps):
            # As euler_integrate: float32 times, float64 sinusoids, then float32.
            t = torch.full((1,), 1.0 + i * (-1.0 / self.num_steps), dtype=torch.float32)
            emb = create_sinusoidal_pos_embedding(
                t, width, config.min_period, config.max_period, device=t.device
            )
            # Parameters stay symbolic while tracing, so the expert runs per step.
            self.register_parameter(f"time{i}", nn.Parameter(emb.float()[None], False))

    def forward(self, *inputs):
        xs = [inputs[i] for i in range(len(self.keys))]
        named = dict(zip(self.keys, xs))
        images = [
            self.vision(r(x) * self.two + self.minus_one)
            for r, x in zip(self.resize, xs[: self.cameras])
        ]
        tokens = (named["tokens"],) if "tokens" in named else ()
        lang, prefix_mask, mask, cos, sin = self.language(*tokens)
        cache = self.prefix(torch.cat((*images, lang), dim=1), prefix_mask)
        state = None
        if not self.adaptive:
            state = self.state(named[OBS_STATE])
            state = state if self.pad is None else torch.cat((state, self.pad), dim=1)
            state = self.state_proj(state).unsqueeze(1)
        x = named.get("noise", self.noise)
        for i in range(self.num_steps):
            time = getattr(self, f"time{i}")
            time = time if self.adaptive else time * self.ones
            x = x + self.step(x, time, state, cos, sin, mask, cache) * self.dt
        return self.action(x[..., : self.action_dim])


def cameras(config):
    return [k for k in config.image_features if not k.startswith(EMPTY)]


def language(model, config, images, ids=None, length=None):
    """Task (frozen ids) or Tokens (runtime ids) with masks and suffix rotary tables."""
    lm = model.paligemma_with_expert.paligemma.model.language_model
    rotary = model.paligemma_with_expert.gemma_expert.model.rotary_emb
    adaptive = config.type == "pi05"
    suffix = config.chunk_size + (not adaptive)
    block = None
    if not adaptive:  # The state token cannot see the actions.
        block = torch.zeros(1, 1, suffix, suffix)
        block[..., 0, 1:] = -1
    if ids is None:
        table = lm.embed_tokens.weight
        return Tokens(
            table, lm.embed_tokens.embed_scale, images, length, suffix, block, rotary
        )
    prefix = images + len(ids)
    mask = torch.ones(suffix, prefix + suffix, dtype=torch.bool)
    mask[:, prefix:] = block[0, 0] == 0
    cos, sin = rope(rotary, prefix + torch.arange(suffix))
    device = lm.embed_tokens.weight.device
    return Task(
        lm.embed_tokens(torch.tensor([list(ids)], device=device)), mask, cos, sin
    )


def check(config):
    if config.type not in MODULES:
        raise ValueError(f"Expected a pi0 or pi05 checkpoint, got {config.type!r}")
    if config.n_obs_steps != 1 or config.use_relative_actions:
        raise ValueError("Unsupported n_obs_steps > 1 or relative actions")
    if config.rtc_config is not None and config.rtc_config.enabled:
        raise ValueError("Unsupported real-time chunking")
    if config.type == "pi05" and (
        config.use_visual_memory or config.use_proprioceptive_memory
    ):
        raise ValueError("Unsupported PI0.5 visual or proprioceptive memory")
    if not cameras(config):
        raise ValueError("Expected at least one camera")


tokenize = lerobot_utils.tokenize


def whole_policy(
    checkpoint,
    task=None,
    *,
    token_length=None,
    fixed_noise_seed=None,
    steps=None,
    local_files_only=False,
):
    """Return (policy, example inputs) with frozen LeRobot processors from a checkpoint.

    A task string or token ID list freezes a PI0 instruction. token_length instead
    adds right-padded int32 token IDs (pad 0) as the last input. A noise seed
    freezes the noise. `steps` overrides the number of Euler steps.
    """
    policy = load(checkpoint)
    config = policy.config
    check(config)
    pre = lerobot_utils.processor_step(
        checkpoint, "policy_preprocessor", "normalizer_processor"
    )
    if pre[0]["norm_map"].get("VISUAL", "IDENTITY") != "IDENTITY":
        raise ValueError("Expected IDENTITY normalization for images")
    post = lerobot_utils.processor_step(
        checkpoint, "policy_postprocessor", "unnormalizer_processor"
    )
    if (task is None) == (token_length is None):
        raise ValueError("Pass either a task or token_length")
    if config.type == "pi05" and task is not None:
        raise ValueError(
            "PI0.5 writes the discretized state into its prompt. "
            "Pass token_length (--tokens L) for runtime token IDs"
        )
    ids = task
    if isinstance(task, str):
        ids = tokenize(checkpoint, task, local_files_only=local_files_only)
    noise = None
    if fixed_noise_seed is not None:
        generator = torch.Generator().manual_seed(fixed_noise_seed)
        shape = (1, config.chunk_size, config.max_action_dim)
        noise = torch.randn(shape, generator=generator)
    model = build(
        policy.model,
        config,
        None if config.type == "pi05" else lerobot_utils.affine(pre, OBS_STATE),
        lerobot_utils.affine(post, "action", inverse=True),
        ids=ids,
        length=token_length,
        noise=noise,
        steps=steps,
    )
    return model.eval(), example_inputs(model, config, token_length)


def build(
    model, config, state, action, *, ids=None, length=None, noise=None, steps=None
):
    patch_size = model.paligemma_with_expert.paligemma.model.vision_tower.embeddings
    patch_size = patch_size.patch_embedding.stride[0]
    images = len(cameras(config)) * (config.image_resolution[0] // patch_size) ** 2
    lang = language(model, config, images, ids, length)
    return WholePolicy(model, config, state, action, lang, noise=noise, steps=steps)


def example_inputs(model, config, length):
    shapes = {k: config.input_features[k].shape for k in model.keys[: model.cameras]}
    shapes[OBS_STATE] = config.input_features[OBS_STATE].shape
    shapes["noise"] = (config.chunk_size, config.max_action_dim)
    inputs = [torch.zeros(1, *shapes[k]) for k in model.keys if k != "tokens"]
    if "tokens" in model.keys:
        inputs.append(torch.zeros(1, length, dtype=torch.int32))
    return tuple(inputs)


def predict(policy, pre, post, batch, *, task=None, tokens=None, noise=None):
    """LeRobot's action chunk. Token IDs replace the prompt (mask: ID != 0)."""
    config = policy.config
    batch = dict(batch, task=task or "")
    if OBS_STATE not in batch:  # PI0.5 needs a state to build the replaced prompt.
        batch[OBS_STATE] = torch.zeros(1, *config.input_features[OBS_STATE].shape)
    batch = pre(batch)
    if tokens is not None:
        batch[OBS_LANGUAGE_TOKENS] = tokens.long()
        batch[OBS_LANGUAGE_ATTENTION_MASK] = tokens != 0
    return post(policy.predict_action_chunk(batch, noise=noise))


def reference(policy, checkpoint, keys, *inputs, task=None, noise=None):
    """Run LeRobot's own preprocessor, policy and postprocessor in float32."""
    from lerobot.policies.factory import make_pre_post_processors

    overrides = {"device_processor": {"device": "cpu"}}
    pre, post = make_pre_post_processors(
        policy.config, checkpoint, preprocessor_overrides=overrides
    )
    batch = dict(zip(keys, inputs))
    noise = batch.pop("noise", noise)
    tokens = batch.pop("tokens", None)
    return predict(policy, pre, post, batch, task=task, tokens=tokens, noise=noise)


def sample(kind="pi0", **options):
    """A reduced random policy of LeRobot's classes: two cameras (one resized)."""
    cls = getattr(MODULES[kind], POLICIES[kind])
    settings = dict(
        image_resolution=(16, 16),
        chunk_size=4,
        n_action_steps=4,
        max_state_dim=8,
        max_action_dim=8,
        tokenizer_max_length=48,
    )
    settings.update(options)
    visual = FeatureType.VISUAL
    config = cls.config_class(
        device="cpu",
        input_features={
            "observation.images.top": PolicyFeature(visual, (3, 16, 16)),
            "observation.images.wrist": PolicyFeature(visual, (3, 12, 20)),
            OBS_STATE: PolicyFeature(FeatureType.STATE, (3,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (2,))},
        **settings,
    )
    with sized(kind, SAMPLE):
        policy = cls(config)
    with torch.no_grad():
        for p in policy.parameters():  # Make zero-initialized norms and gates matter.
            p.add_(torch.randn_like(p) * 0.05)
    return policy.eval()


def save_tokenizer(directory):
    """A character-level stand-in for the PaliGemma tokenizer (pad 0, BOS 2)."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    special = ["<pad>", "<eos>", "<bos>", "<unk>"]
    chars = [chr(i) for i in range(32, 127)] + ["\n"]
    tokenizer = Tokenizer(
        models.WordLevel(
            {t: i for i, t in enumerate(special + chars)}, unk_token="<unk>"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", 2)]
    )
    names = dict(zip(("pad_token", "eos_token", "bos_token", "unk_token"), special))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, **names).save_pretrained(
        directory
    )


def save_sample(policy, directory):
    """Save a policy, a local tokenizer and random statistics as a LeRobot checkpoint."""
    from lerobot.policies.pi0.processor_pi0 import make_pi0_pre_post_processors
    from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors

    directory = Path(directory)
    config, generator = policy.config, torch.Generator().manual_seed(0)
    save_tokenizer(directory / "tokenizer")
    config.text_tokenizer_name = str(directory / "tokenizer")
    stats = {}
    for key, feature in {**config.input_features, **config.output_features}.items():
        shape = (3, 1, 1) if feature.type is FeatureType.VISUAL else feature.shape
        mean, std, low = (torch.rand(shape, generator=generator) for _ in range(3))
        stats[key] = dict(mean=mean, std=std + 0.5, min=low - 1, max=low + 1)
        stats[key].update(q01=low - 1, q99=low + 1, q10=low - 0.5, q90=low + 0.5)
    policy.save_pretrained(directory)
    make = (
        make_pi05_pre_post_processors
        if config.type == "pi05"
        else make_pi0_pre_post_processors
    )
    for processor in make(config, stats):
        processor.save_pretrained(directory)


def random_inputs(model, inputs, generator=None, tokens=None):
    """Frames in [0, 1], states and noise from a standard normal, given token IDs."""
    return lerobot_utils.random_inputs(model.keys, inputs, generator, tokens)


def export_spec(checkpoint, options):
    """The common export contract (see _adapters.ExportSpec) for PI0 and PI0.5."""
    from . import _adapters

    family = checkpoint.family
    _adapters.require_language(family, options)
    task = options.task
    if task is not None and family == "pi0":
        task = tokenize(checkpoint.path, task, local_files_only=checkpoint.local)
    model, inputs = whole_policy(
        checkpoint.path,
        task,
        token_length=options.tokens,
        fixed_noise_seed=options.fixed_noise,
    )
    names = tuple(model.keys)
    fixed = model.noise

    def run(policy, pre, post, batch):
        noise = batch.pop(_adapters.NOISE, fixed)
        tokens = batch.pop(_adapters.TOKENS, None)
        return predict(
            policy, pre, post, batch, task=options.task, tokens=tokens, noise=noise
        )

    reference = _adapters.Reference(
        checkpoint, names, lambda: load(checkpoint.path), run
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
