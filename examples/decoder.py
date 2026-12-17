"""Run prefill or greedy generation on a local Hugging Face checkpoint.

python -m examples.decoder smollm2-135m 1 2 3 --generate 8
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import velta

# Shared transformer and safetensors helpers.
from velta.lerobot._processors import heads, read_tensor, rotate


def attend(q, k, v, cache, index, mask, *, gqa=False):
    updated = ()
    if cache is not None:
        k = cache[0].index_copy(2, index, k)
        v = cache[1].index_copy(2, index, v)
        updated = (k, v)
    options = {"is_causal": True} if cache is None else {"attn_mask": mask}
    y = F.scaled_dot_product_attention(q, k, v, enable_gqa=gqa, **options)
    return y, updated


class Decoder(nn.Module):
    def __init__(self, capacity, layers, kv, dim, last_only):
        super().__init__()
        self.capacity = capacity
        self.last_only = last_only
        self.register_buffer("inv_scale", None)
        self.register_buffer("center", None)
        self.cache_count = 0
        if capacity is not None:
            if capacity < 1:
                raise ValueError("Cache capacity must be positive")
            self.cache_shape = (1, kv, capacity, dim)
            self.cache_count = 2 * layers
            self.register_buffer("slots", torch.arange(capacity), persistent=False)

    def empty_cache(self):
        return tuple(torch.zeros(self.cache_shape) for _ in range(self.cache_count))

    @torch.no_grad()
    def condition_head(self, tokens, norm, positions=None):
        if self.lm_head.weight is not tokens.weight:
            return
        # Preserve small word differences under row-wise INT8. The extra row
        # restores the common logit offset removed by centering the table.
        w = tokens.weight
        center = torch.from_numpy(w.numpy().mean(0, dtype=np.float64)).to(w.dtype)
        std = w.numpy().std(0, dtype=np.float64)
        ratio = np.divide(np.median(std), std, out=np.ones_like(std), where=std > 0)
        scale = torch.from_numpy(np.exp2(np.rint(np.log2(ratio.clip(1))))).to(w.dtype)
        self.inv_scale = scale.reciprocal()
        tokens.weight = self.lm_head.weight = nn.Parameter(
            torch.cat((w - center, center[None])).mul_(scale)
        )
        tokens.num_embeddings += 1
        self.lm_head.out_features += 1
        for param in norm.parameters():
            param.div_(scale)
        if positions is None:
            self.center = center
        else:
            positions.weight.add_(center)

    def lookup(self, tokens, ids):
        x = tokens(ids)
        if self.inv_scale is not None:
            x = x * self.inv_scale
        return x if self.center is None else x + self.center


def run_blocks(model, x, positions, cache, blocks, norm, *args):
    index = mask = None
    if model.capacity is not None:
        index = positions.reshape(-1)
        mask = model.slots <= positions.reshape(-1, 1)
    updated = []
    for i, block in enumerate(blocks):
        pair = (cache[2 * i], cache[2 * i + 1]) if model.capacity is not None else None
        x, new = block(x, pair, index, mask, *args)
        updated.extend(new)
    if model.last_only:
        x = x[:, -1:]
    logits = model.lm_head(norm(x))
    if getattr(model, "inv_scale", None) is not None:
        logits = logits[..., :-1] + logits[..., -1:]
    return (logits, *updated) if model.capacity is not None else logits


class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, hidden = config["hidden_size"], config["intermediate_size"]
        self.heads = config["num_attention_heads"]
        self.kv = config["num_key_value_heads"]
        kv_width = self.kv * (width // self.heads)
        bias = config["model_type"] == "qwen2" or config.get("attention_bias", False)
        eps = config["rms_norm_eps"]
        self.input_layernorm = nn.RMSNorm(width, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(width, eps=eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(width, width, bias=bias)
        self.self_attn.k_proj = nn.Linear(width, kv_width, bias=bias)
        self.self_attn.v_proj = nn.Linear(width, kv_width, bias=bias)
        self.self_attn.o_proj = nn.Linear(width, width, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(width, hidden, bias=False)
        self.mlp.up_proj = nn.Linear(width, hidden, bias=False)
        self.mlp.down_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x, cache, index, mask, cos, sin):
        a = self.self_attn
        y = self.input_layernorm(x)
        q = rotate(heads(a.q_proj(y), self.heads), cos, sin)
        k = rotate(heads(a.k_proj(y), self.kv), cos, sin)
        v = heads(a.v_proj(y), self.kv)
        y, new = attend(q, k, v, cache, index, mask, gqa=True)
        x = x + a.o_proj(y.transpose(1, 2).reshape(1, -1, x.shape[-1]))
        m = self.mlp
        y = self.post_attention_layernorm(x)
        return x + m.down_proj(F.silu(m.gate_proj(y)) * m.up_proj(y)), new


class Llama(Decoder):
    """Default half-split RoPE and SwiGLU, with optional Qwen2 QKV biases."""

    def __init__(self, config, capacity=None, *, last_only=False):
        width, vocab = config["hidden_size"], config["vocab_size"]
        dim = width // config["num_attention_heads"]
        super().__init__(
            capacity,
            config["num_hidden_layers"],
            config["num_key_value_heads"],
            dim,
            last_only,
        )
        self.embed_tokens = nn.Embedding(vocab, width)
        self.layers = nn.ModuleList(
            LlamaBlock(config) for _ in range(config["num_hidden_layers"])
        )
        self.norm = nn.RMSNorm(width, eps=config["rms_norm_eps"])
        self.lm_head = nn.Linear(width, vocab, bias=False)
        if config.get("tie_word_embeddings"):
            self.lm_head.weight = self.embed_tokens.weight

        # Keep the reference float32 angles. CPU float32 trig can vary by one
        # ULP between loads, and the entire table goes into the saved program.
        frequencies = config["rope_theta"] ** (np.arange(0, dim, 2) / dim)
        positions = np.arange(config["max_position_embeddings"], dtype=np.float32)
        angles = np.outer(positions, 1.0 / frequencies.astype(np.float32))
        for name, fn in (("cos", np.cos), ("sin", np.sin)):
            table = fn(angles, dtype=np.float64).astype(np.float32)
            self.register_buffer(
                name, torch.from_numpy(table).repeat(1, 2), persistent=False
            )

    def forward(self, ids, positions, *cache):
        x = self.lookup(self.embed_tokens, ids)
        cos = F.embedding(positions, self.cos).reshape(1, 1, -1, self.cos.shape[-1])
        sin = F.embedding(positions, self.sin).reshape(1, 1, -1, self.sin.shape[-1])
        return run_blocks(self, x, positions, cache, self.layers, self.norm, cos, sin)


class GPT2Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, eps = config["n_embd"], config["layer_norm_epsilon"]
        self.heads = config["n_head"]
        self.ln_1 = nn.LayerNorm(width, eps=eps)
        self.ln_2 = nn.LayerNorm(width, eps=eps)
        self.attn = nn.Module()
        self.attn.c_attn = nn.Linear(width, 3 * width)
        self.attn.c_proj = nn.Linear(width, width)
        self.mlp = nn.Module()
        self.mlp.c_fc = nn.Linear(width, 4 * width)
        self.mlp.c_proj = nn.Linear(4 * width, width)

    def forward(self, x, cache, index, mask):
        width = x.shape[-1]
        qkv = self.attn.c_attn(self.ln_1(x))
        q, k, v = (
            heads(qkv[..., i * width : (i + 1) * width], self.heads) for i in range(3)
        )
        y, new = attend(q, k, v, cache, index, mask)
        x = x + self.attn.c_proj(y.transpose(1, 2).reshape(1, -1, width))
        y = F.gelu(self.mlp.c_fc(self.ln_2(x)), approximate="tanh")
        return x + self.mlp.c_proj(y), new


class GPT2(Decoder):
    def __init__(self, config, capacity=None, *, last_only=False):
        width, vocab = config["n_embd"], config["vocab_size"]
        heads = config["n_head"]
        super().__init__(capacity, config["n_layer"], heads, width // heads, last_only)
        self.wte = nn.Embedding(vocab, width)
        self.wpe = nn.Embedding(config["n_positions"], width)
        self.h = nn.ModuleList(GPT2Block(config) for _ in range(config["n_layer"]))
        self.ln_f = nn.LayerNorm(width, eps=config["layer_norm_epsilon"])
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, ids, positions, *cache):
        x = self.lookup(self.wte, ids) + self.wpe(positions)
        return run_blocks(self, x, positions, cache, self.h, self.ln_f)


class OPTBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, hidden = config["hidden_size"], config["ffn_dim"]
        self.heads = config["num_attention_heads"]
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(width, width)
        self.self_attn.k_proj = nn.Linear(width, width)
        self.self_attn.v_proj = nn.Linear(width, width)
        self.self_attn.out_proj = nn.Linear(width, width)
        self.final_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x, cache, index, mask):
        a = self.self_attn
        y = self.self_attn_layer_norm(x)
        q, k, v = (heads(p(y), self.heads) for p in (a.q_proj, a.k_proj, a.v_proj))
        y, new = attend(q, k, v, cache, index, mask)
        x = x + a.out_proj(y.transpose(1, 2).reshape(1, -1, x.shape[-1]))
        return x + self.fc2(F.relu(self.fc1(self.final_layer_norm(x)))), new


class OPT(Decoder):
    """Pre-LN OPT with ReLU and no embedding projection, as in OPT-125m."""

    def __init__(self, config, capacity=None, *, last_only=False):
        width, vocab = config["hidden_size"], config["vocab_size"]
        layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
        super().__init__(capacity, layers, heads, width // heads, last_only)
        self.embed_tokens = nn.Embedding(vocab, width)
        self.embed_positions = nn.Embedding(config["max_position_embeddings"], width)
        self.layers = nn.ModuleList(OPTBlock(config) for _ in range(layers))
        self.final_layer_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, ids, positions, *cache):
        x = self.lookup(self.embed_tokens, ids) + self.embed_positions(positions)
        return run_blocks(self, x, positions, cache, self.layers, self.final_layer_norm)


@torch.no_grad()
def load(directory, capacity=None, *, last_only=False, arithmetic="float32"):
    """Load a local SmolLM2, Qwen2.5, GPT-2 or OPT-125m for the given arithmetic."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    models = {"llama": Llama, "qwen2": Llama, "gpt2": GPT2, "opt": OPT}
    model = models[config["model_type"]](config, capacity, last_only=last_only)
    with (directory / "model.safetensors").open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(size))
        tensors = {
            k.removeprefix("model.")
            .removeprefix("decoder.")
            .removeprefix("transformer."): v
            for k, v in header.items()
        }
        # named_parameters visits tied weights once, at the token embedding.
        for name, weight in model.named_parameters():
            array = read_tensor(file, 8 + size, tensors[name])
            if isinstance(model, GPT2) and name.startswith("h.") and array.ndim == 2:
                array = array.T  # HF Conv1D stores (in, out).
            if isinstance(model, OPT) and name == "embed_positions.weight":
                array = array[2:]  # OPT numbers positions from 2.
            if array.shape != weight.shape:
                raise ValueError(f"{name} expects {weight.shape}, got {array.shape}")
            weight.copy_(torch.from_numpy(array))
    if arithmetic == "bf16-int8":
        if isinstance(model, GPT2):
            model.condition_head(model.wte, model.ln_f, model.wpe)
        elif isinstance(model, OPT):
            model.condition_head(
                model.embed_tokens, model.final_layer_norm, model.embed_positions
            )
        else:
            model.condition_head(model.embed_tokens, model.norm)
    return model.eval()


def generate(model, ids, steps, *, tensor=torch.tensor):
    """Generate exactly steps greedy tokens with one prompt and one decode plan."""
    length = ids.shape[1]
    if steps < 1 or model.capacity is None or length + steps - 1 > model.capacity:
        raise ValueError(
            "Need positive steps and space for the prompt and steps - 1 tokens"
        )
    positions = tensor([list(range(length))])
    cache = model.empty_cache()
    prefill = velta.compile(model, (ids, positions, *cache))
    decode = prefill.with_shape((1, 1), (1, 1), *prefill.input_shapes[2:])
    logits, *cache = prefill(ids, positions, *cache)
    for step in range(steps):
        token = logits[0, -1].argmax().reshape(1, 1)
        yield token.item()
        if step + 1 < steps:
            logits, *cache = decode(token, tensor([[length + step]]), *cache)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument(
        "--generate", type=int, metavar="N", help="generate N greedy tokens"
    )
    args = parser.parse_args()
    ids = torch.tensor([args.ids])
    if args.generate is not None:
        model = load(
            args.checkpoint, capacity=len(args.ids) + args.generate, last_only=True
        )
        print(*generate(model, ids, args.generate))
        return
    model = load(args.checkpoint)
    positions = torch.arange(ids.shape[1]).unsqueeze(0)
    program = velta.compile(model, (ids, positions))
    actual, expected = program(ids, positions), model(ids, positions)
    print(f"{program.macs:,} MACs, {program.parameter_bytes:,} parameter bytes")
    print(f"Maximum logit error {(actual - expected).abs().max().item():.6g}")
    print(
        f"Next token {actual[0, -1].argmax().item()} (PyTorch {expected[0, -1].argmax().item()})"
    )
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=0)
    torch.testing.assert_close(actual.argmax(-1), expected.argmax(-1))


if __name__ == "__main__":
    main()
