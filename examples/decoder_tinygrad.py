"""Run the plain decoders with tinygrad, using the PyTorch example's loader.

DEV=CPU python -m examples.decoder_tinygrad smollm2-135m 1 2 3 --generate 8
"""

import argparse

from tinygrad import Tensor, nn

import velta
from examples import decoder


def tensor(x):
    return Tensor(x.detach().numpy(), device="CPU")


def linear(layer, *, tied=None):
    result = nn.Linear(layer.in_features, layer.out_features, bias=False)
    result.weight = tensor(layer.weight) if tied is None else tied
    if layer.bias is not None:
        result.bias = tensor(layer.bias)
    return result


def embedding(layer):
    result = nn.Embedding(*layer.weight.shape)
    result.weight = tensor(layer.weight)
    return result


def norm(layer):
    if hasattr(layer, "bias"):
        result = nn.LayerNorm(layer.normalized_shape, eps=layer.eps)
        result.bias = tensor(layer.bias)
    else:
        result = nn.RMSNorm(layer.weight.shape[0], eps=layer.eps)
    result.weight = tensor(layer.weight)
    return result


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + (-x[..., half:]).cat(x[..., :half], dim=-1) * sin


def attend(q, k, v, cache, index, mask, *, gqa=False):
    updated = ()
    if cache is not None:
        rows = index.reshape(1, 1, -1, 1).expand(k.shape)
        k = cache[0].scatter(2, rows, k)
        v = cache[1].scatter(2, rows, v)
        updated = (k, v)
    y = q.scaled_dot_product_attention(
        k, v, attn_mask=mask, is_causal=cache is None, enable_gqa=gqa
    )
    return y, updated


class LlamaBlock:
    def __init__(self, block):
        a, m = block.self_attn, block.mlp
        self.heads, self.kv = block.heads, block.kv
        self.input_norm = norm(block.input_layernorm)
        self.post_norm = norm(block.post_attention_layernorm)
        self.q, self.k, self.v = linear(a.q_proj), linear(a.k_proj), linear(a.v_proj)
        self.out = linear(a.o_proj)
        self.gate, self.up, self.down = (
            linear(m.gate_proj),
            linear(m.up_proj),
            linear(m.down_proj),
        )

    def __call__(self, x, cache, index, mask, cos, sin):
        y = self.input_norm(x)
        q = rotate(decoder.heads(self.q(y), self.heads), cos, sin)
        k = rotate(decoder.heads(self.k(y), self.kv), cos, sin)
        v = decoder.heads(self.v(y), self.kv)
        y, new = attend(q, k, v, cache, index, mask, gqa=True)
        x = x + self.out(y.transpose(1, 2).reshape(1, -1, x.shape[-1]))
        y = self.post_norm(x)
        return x + self.down(self.gate(y).silu() * self.up(y)), new


class GPT2Block:
    def __init__(self, block):
        self.heads = block.heads
        self.ln_1, self.ln_2 = norm(block.ln_1), norm(block.ln_2)
        self.qkv, self.out = linear(block.attn.c_attn), linear(block.attn.c_proj)
        self.fc, self.proj = linear(block.mlp.c_fc), linear(block.mlp.c_proj)

    def __call__(self, x, cache, index, mask):
        width = x.shape[-1]
        qkv = self.qkv(self.ln_1(x))
        q, k, v = (
            decoder.heads(qkv[..., i * width : (i + 1) * width], self.heads)
            for i in range(3)
        )
        y, new = attend(q, k, v, cache, index, mask)
        x = x + self.out(y.transpose(1, 2).reshape(1, -1, width))
        return x + self.proj(self.fc(self.ln_2(x)).gelu()), new


class Decoder:
    """Copy the mapped weights and RoPE tables once. All forward ops use tinygrad."""

    def __init__(self, model):
        self.capacity = model.capacity
        self.last_only = model.last_only
        if self.capacity is not None:
            self.cache_shape = model.cache_shape
            self.slots = tensor(model.slots.int())
        self.rotary = isinstance(model, decoder.Llama)
        if self.rotary:
            self.cos, self.sin = tensor(model.cos), tensor(model.sin)
            self.blocks = [LlamaBlock(b) for b in model.layers]
            self.norm = norm(model.norm)
            tokens = model.embed_tokens
        else:
            self.wpe = embedding(model.wpe)
            self.blocks = [GPT2Block(b) for b in model.h]
            self.norm = norm(model.ln_f)
            tokens = model.wte
        self.tokens = embedding(tokens)
        tied = self.tokens.weight if model.lm_head.weight is tokens.weight else None
        self.lm_head = linear(model.lm_head, tied=tied)

    def empty_cache(self):
        if self.capacity is None:
            return ()
        return tuple(
            Tensor.zeros(self.cache_shape) for _ in range(2 * len(self.blocks))
        )

    def __call__(self, ids, positions, *cache):
        x = self.tokens(ids)
        args = ()
        if self.rotary:
            cos = self.cos[positions].reshape(1, 1, -1, self.cos.shape[-1])
            sin = self.sin[positions].reshape(1, 1, -1, self.sin.shape[-1])
            args = (cos, sin)
        else:
            x = x + self.wpe(positions)
        return decoder.run_blocks(
            self, x, positions, cache, self.blocks, self.norm, *args
        )


def load(directory, capacity=None):
    return Decoder(decoder.load(directory, capacity))


def main():
    parser = argparse.ArgumentParser(description=__doc__.rsplit("\n\n", 1)[0])
    parser.add_argument("checkpoint")
    parser.add_argument("ids", type=int, nargs="+")
    parser.add_argument("--generate", type=int, default=1, metavar="N")
    args = parser.parse_args()
    if args.generate < 1:
        parser.error("--generate needs a positive token count")
    length = len(args.ids)
    model = load(args.checkpoint, length + args.generate if args.generate > 1 else None)
    ids = Tensor([args.ids])
    if model.capacity is not None:
        print(*decoder.generate(model, ids, args.generate, tensor=Tensor))
        return
    positions = Tensor.arange(length).unsqueeze(0)
    prefill = velta.compile(model, (ids, positions))
    print(prefill(ids, positions)[0, -1].argmax().item())


if __name__ == "__main__":
    main()
