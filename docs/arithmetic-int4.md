# Arithmetic for `bf16-int4` (draft)

**Draft (not yet sealed).** This mode inherits [BF16/INT8 Rules 1–11](arithmetic.md), modifying only Rule 4 for projections stored as `q4s64`. Entry rounding, ordered fp32 sums, norms, pooling, transcendentals, attention, elementwise ops, gathers, movement, and cache updates are unchanged. Biases and norm parameters stay fp32; other frozen floats stay BF16. Rule 1's fp32 output rule still applies to every output step.

## Weight selection and quantization

At compile time, a `linear` weight matrix of shape `(N, K)` uses `q4s64` when both `N >= 64` and `K >= 64` and the weight is not tied to a gathered embedding table. `conv2d`, gathered tables, tied heads, and narrower `linear` layers retain INT8 storage with per-row fp32 scales (Rule 12). Existing `.velta` files keep whichever weight type they store.

Each output channel stores one BF16 scale per consecutive group of 64 input features (the final group may have fewer than 64 elements). For each group of finite float32 weights:

1. Compute `hi = max(w)` and `lo = -min(w)`.
2. Compute `s = bf16(max(fp32(hi / 7), fp32(lo / 8)))`.
3. Quantize using the decoded scale: `q = clip(rint_even(fp32(w / decode(s))), -8, 7)` (if `s == 0`, all codes in the group are `0`).

Non-finite source weights are rejected. Optional GPTQ calibration updates projection codes only, indexing each column's original group even when columns are processed in activation order, clamping to `[−8, 7]`, and compensating error with the decoded BF16 scale. Gathered tables and tied heads keep nearest rounding.

## Exact `linear` with `q4s64`

For row `m` and output channel `n`, using decoded BF16 inputs and signed 4-bit codes with separate fp32 rounding (no FMA or reassociation):

```text
total = +0.0f
for g = 0 .. ceil(K / 64) - 1:
    partial = +0.0f
    for k = 64*g .. min(64*g + 64, K) - 1:
        partial = fp32(partial + fp32(x[m,k] * q[n,k]))
    total = fp32(total + fp32(partial * decode(scale[n,g])))
if bias is present:
    total = fp32(total + bias[n])
```

Never skip zero codes or zero scales (`0 × inf = NaN`). Internal writes store `bf16(total)`; program outputs return `total` in fp32 with canonical quiet NaN (`0x7FC00000`), while internal readers still round to BF16.

## Format v1

A 4-bit `linear` step such as `{"op":"linear","in":[0],"weight":0,"bias":1}` references entries in `tensors`. For 3 rows of 65 features:

```json
[
  {"dtype":"q4s64","shape":[3,65],"offset":0,"nbytes":99,"scale_offset":128,"scale_nbytes":12},
  {"dtype":"f4","shape":[3],"offset":192,"nbytes":12}
]
```

A `q4s64` descriptor locates two little-endian, row-major, 64-byte-aligned arrays:

1. **`codes`**: `uint8` of shape `(N, ceil(K / 2))`. Even `k` occupies the low nibble (`byte & 0x0F`), odd `k` the high nibble (`byte >> 4`), decoded as two's-complement signed 4-bit integers in `[−8, 7]`. For odd `K`, the unused high nibble of each row's last byte must be zero.
2. **`scale`**: `uint16` of shape `(N, ceil(K / 64))` holding finite BF16 bit patterns.

Multiple steps can reference the same tensor index to share codes and scales. See [The `.velta` file](architecture.md#the-velta-file) for prefix, padding, and checksum rules.
