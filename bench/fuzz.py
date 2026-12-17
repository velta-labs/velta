"""Check randomized programs against NumPy. Each trial covers all arithmetics."""

import argparse

import numpy as np

from velta import _layers as ops

from ._gate import backend, build, check, check_outputs, vnni_active

# Set words directly so even signaling NaNs reach the input unchanged.
EDGES = np.array(
    [
        0x80000000,
        0,
        0x7F800000,
        0xFF800000,
        0x7FC12345,
        0xFFC00001,
        0x7F800001,
        0xFF812345,
        0x00010000,
        0x80010000,
        0x3F807FFF,
        0x3F808000,
        0x3F818000,
        0xBF818000,
        0x7F7FFFFF,
    ],
    np.uint32,
)


def cases(rng, arithmetic):
    def rand(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    def size(lo, hi):
        return int(rng.integers(lo, hi))

    def single(op, *xs):
        return build(arithmetic, xs, [(op, tuple(range(len(xs))))]), xs

    width = size(3, 20) * 2 + 1
    rows = size(3, 10)
    x = rand(1, rows, width)
    x.view(np.uint32).flat[: len(EDGES)] = EDGES
    for op in ("relu", "relu6", "silu", "mish", "tanh", "gelu", "gelu_tanh", "neg"):
        yield single(op, x)
    for op in ("add", "mul", "le"):
        yield single(op, x, rand(1, 1, width))
    for dtype in (np.int32, np.bool_):
        a = rng.integers(0, 2, (1, rows), dtype=dtype)
        yield single("le", a, a[:, :1])

    for kind in ("layernorm", "rmsnorm"):
        for affine in (False, True):
            weight = rand(width) if affine else None
            bias = rand(width) if affine and kind == "layernorm" else None
            eps = 10.0 ** size(-8, -2)
            yield single(ops.Norm(kind, eps, weight, bias), x)

    # Cross a 128-wide accumulation block, including a partial last tile.
    for m, k, n in ((1, 129, width), (rows, width, 33)):
        for bias in (None, rand(n)):
            yield single(ops.Projection(rand(n, k), bias), rand(1, m, k))
    if arithmetic == "bf16-int4":
        k = size(64, 260)
        a = rand(1, size(1, 80), k)
        a.view(np.uint32)[0, 0, : len(EDGES)] = EDGES
        n = size(64, 132)
        yield single(ops.Projection(rand(n, k), rand(n)), a)
    table = rand(17, width)
    if arithmetic != "float32":
        codes = rng.integers(-128, 128, table.shape, dtype=np.int8)
        codes[0, :3] = -128, 127, 0
        table = ops.QInt8(codes, rng.random(17, dtype=np.float32))
    ids = rng.integers(0, 17, (1, rows), dtype=np.int32)
    ids[0, 0] = 0
    tied = [
        (ops.Param(table), ()),
        ("gather", (1, 0)),
        (ops.Projection(table, None), (2,)),
        (ops.Reshape((1, -1)), (0,)),
    ]
    yield build(arithmetic, (ids,), tied, (2, 3, 4), frozen=True), (ids,)

    h, w = size(5, 13), size(6, 16)
    for kernel, groups, stride in ((1, 1, 1), (3, 1, 2), (3, 2, 1), (3, 6, 2)):
        weight = rand(6, 6 // groups, kernel, kernel)
        conv = ops.Projection(
            weight, rand(6), (stride, stride), (kernel // 2,) * 4, groups
        )
        image = rand(1, 6, h, w)
        image.view(np.uint32)[0, 0, 0, 0] = rng.choice(EDGES)
        yield single(conv, image)
    image = rand(1, 3, h, w)
    image[0, :2, :2, :2] = 0
    image[0, 0, 0, 0] = image[0, 1, 0, 1] = -0.0
    image[0, 2, 1, 1] = np.nan
    pool = ops.Pool((3, 3), (2, 2), (1,) * 4)
    yield single(pool, image)
    yield single("global_avg", image)

    dim = size(3, 16)
    q = rand(1, 2, rows, dim)
    yield single(ops.Attention(causal=True), q, q.copy(), q.copy())
    t, s = size(129, 157), size(5, 23)
    q, k, v = rand(1, 4, t, dim), rand(1, 2, s, dim), rand(1, 2, s, 7)
    mask = rng.random((t, s)) > 0.3
    mask[0] = mask[:, -1] = False
    cross = ops.Attention(scale=0.25, gqa=True)
    yield single(cross, q, k, v, mask)
    k, v = k.copy(), v.copy()
    k[0, 0, -1, 0] = v[0, 1, -1, 0] = np.nan
    yield single(cross, q, k, v, mask)

    # Vary the internal writes between projections and a residual add.
    activation = rng.choice(["silu", "mish", "relu", "gelu", "gelu_tanh"]).item()
    features = size(64, 132) if arithmetic == "bf16-int4" else width
    hidden = size(64, 140) if arithmetic == "bf16-int4" else size(4, 49)
    block = [
        (ops.Projection(rand(hidden, features), None), (0,)),
        (activation, (1,)),
        (ops.Projection(rand(features, hidden), rand(features)), (2,)),
        ("add", (0, 3)),
        (ops.Norm("rmsnorm", 1e-5, rand(features), None), (4,)),
    ]
    inputs = (rand(1, rows, features),)
    yield build(arithmetic, inputs, block), inputs

    # Return a computed value and also read it internally after BF16 rounding.
    nodes = [
        (ops.Param(rand(1, width)), ()),
        ("add", (0, 1)),
        (ops.Reshape((1, rows, width)), (2,)),
        (ops.Permute((0, 2, 1)), (3,)),
        (ops.Slice(1, slice(1, -1)), (4,)),
        (ops.Slice(1, -1), (4,)),
        (ops.Concat(1), (5, 5)),
        ("mul", (7, 6)),
        ("relu", (8,)),
    ]
    yield build(arithmetic, (x,), nodes, (2, 6, 9)), (x,)
    index = rng.choice(rows, 2, replace=False).astype(np.int32)
    xs = x, index, rand(1, 2, width)
    # Keeping the original cache live forces an out-of-place update.
    for output in (3, (3, 0)):
        yield build(arithmetic, xs, [(ops.Update(1), (0, 1, 2))], output), xs


def run(seed, trials, mode, target):
    rng = np.random.default_rng(seed)
    # Preserve the original INT8/float32 cases for each seed.
    streams = {
        "bf16-int8": rng,
        "float32": rng,
        "bf16-int4": np.random.default_rng(seed),
    }
    names = ("run_numpy", "simulate") if target == "both" else (target,)
    runners = {name: backend(name) for name in names}
    vnni_fast = {name: mode == "fast" and vnni_active(name) for name in names}
    count = 0
    with np.errstate(all="ignore"):
        for trial in range(trials):
            for arithmetic, stream in streams.items():
                programs = [
                    (program, xs, program.run_numpy(*xs))
                    for program, xs in cases(stream, arithmetic)
                ]
                for program, xs, expected in programs:
                    path = "/".join(step.path for step in program._plan)
                    label = f"seed={seed} trial={trial} {arithmetic} {path} {program.input_shapes}"
                    for name, execute in runners.items():
                        inputs = tuple(x.copy() for x in xs)
                        actual = execute(program, *inputs)
                        # Exact BF16 is bit-exact; float32 and fast use tolerance.
                        # Fast bf16-int8 outputs depending on VNNI steps use G=64 dynamic u8.
                        check_mode = "fast" if arithmetic == "float32" else mode
                        check_outputs(
                            program,
                            expected,
                            actual,
                            f"{label} {name}",
                            check_mode,
                            vnni=vnni_fast[name],
                        )
                        check(xs, inputs, f"{label} {name} changed input")
                        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--quick", action="store_true", help="run one full trial")
    parser.add_argument(
        "--mode",
        choices=("exact", "fast"),
        default="exact",
        help="fast allows float32 rtol=1e-4, atol=1e-5",
    )
    parser.add_argument(
        "--backend",
        default="both",
        help="both, run_numpy, simulate or module:callable(program, *inputs)",
    )
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("expected positive trials and a nonnegative seed")
    trials = 1 if args.quick else args.trials
    count = run(args.seed, trials, args.mode, args.backend)
    print(
        f"PASS {count} checks, seed={args.seed} trials={trials} mode={args.mode} backend={args.backend}"
    )


if __name__ == "__main__":
    main()
