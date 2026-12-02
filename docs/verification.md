# Verification

**English** | [العربية](ar/verification.md)

Correctness here means one thing: an accelerated implementation produces the
same values as a readable reference, within a stated bound, on every shape and
dtype the test suite covers. Speed without that is not a result.

## The reference

- `darkmatter.kernels.rmsnorm.rmsnorm` computes the mean square in float32,
  applies `rsqrt(mean_square + eps)`, multiplies by the float32 weight and casts
  back to the input dtype. `tests/test_rmsnorm.py` checks it against the formula
  written out by hand, so the reference is pinned to the definition, not to
  itself.
- `darkmatter.kernels.attention.attention_reference` materialises the float32
  score matrix with an einsum, masks it with a lower-triangular mask when causal,
  runs a float32 softmax and mixes `V` with a second einsum.
  `tests/test_attention_cpu.py` checks it against an explicit softmax, checks
  that attending to a constant `V` returns that constant, and checks that
  changing a later key and value cannot change an earlier query only in causal
  mode.

Both references are deliberately naive. They are slow enough to be obviously
correct, and they run in float32 regardless of the input dtype, so the
comparison isolates the kernel rather than the reference.

## The bound

Every comparison uses `torch.testing.assert_close` on the float32 view of both
outputs, which is the elementwise condition

```
|out - expected| <= atol + rtol * |expected|
```

| Path | vs | dtype | rtol | atol |
|---|---|---|---:|---:|
| `rmsnorm` reference | manual formula | float32 | 1e-5 | 1e-6 |
| Triton RMSNorm | `rmsnorm` | float32 | 1e-5 | 1e-5 |
| Triton RMSNorm | `rmsnorm` | float16, bfloat16 | 2e-2 | 2e-2 |
| Triton RMSNorm (single spot check) | `rmsnorm` | float16 | 2e-3 | 2e-3 |
| `torch.compile` RMSNorm | `rmsnorm` | float32 / 16-bit | 1e-5 / 2e-2 | 1e-5 / 2e-2 |
| JAX RMSNorm, plain and jitted | `rmsnorm` | float32 / 16-bit | 1e-5 / 2e-2 | 1e-5 / 2e-2 |
| Triton attention | naive reference | float32 | 1e-5 | 1e-5 |
| Triton attention | naive reference | float16, bfloat16 | 2e-2 | 2e-2 |
| Triton attention | SDPA | float32 / 16-bit | 1e-5 / 2e-2 | 1e-5 / 2e-2 |
| SDPA on CPU | naive reference | float32 | 1e-4 | 1e-5 |

The float16 and bfloat16 bounds are not loose enough to hide a real mistake.
A wrong causal mask, a dropped rescale in the online softmax, or a float16
accumulator instead of a float32 one changes outputs by O(1), not by one unit in
the last place. The measured differences sit far below the bound: across the
whole benchmark matrix every backend reports zero elements outside it, with
maximum absolute errors between 1.2e-4 and 3.9e-3 for 16-bit attention, 9.5e-7
for float32 RMSNorm and 1.95e-3 for float16 RMSNorm. The largest bfloat16
RMSNorm difference, 0.0156, is one representable bfloat16 step for values
between 4 and 8, which is what a different summation order produces at that
magnitude.

## Why the float32 attention path uses IEEE dots

Triton's `tl.dot` uses TF32 tensor cores by default on this hardware when the
inputs are float32. TF32 keeps 10 explicit mantissa bits, so a float32 kernel
built on it cannot meet a `1e-5` relative bound. The kernel passes
`input_precision="ieee"` when the inputs are float32, which costs speed and
makes the float32 contract in the table above attainable. Float16 and bfloat16
inputs take the default tensor-core path, because their inputs are already
rounded to fewer bits than TF32 carries.

## How the benchmark checks its own output

`darkmatter.bench.error_metrics` performs the same bound check on the output of
the timed call, casts both tensors to float32 on the host in bounded chunks,
and reports the maximum absolute error, the mean absolute error, the maximum
excess over the bound, the number of elements outside the bound and the element
count. It raises `AssertionError` when any element is outside the bound, so a
benchmark run cannot publish a timing for a wrong result. `tests/test_bench.py`
covers the metrics themselves, including the chunked path, the empty tensor case
and the failure case.

## What each suite holds down

| File | Tests | What it proves |
|---|---:|---|
| `tests/test_rmsnorm.py` | 5 | reference equals the manual formula; weight validation; dtype and shape preservation; finiteness at magnitude 1e4; Triton matches the reference in float16 |
| `tests/test_rmsnorm_parity.py` | 13 | Triton, `torch.compile`, JAX plain and JAX jitted each match the reference in float32, float16 and bfloat16; Triton and JAX agree with each other on float16 |
| `tests/test_attention_parity.py` | 21 | Triton matches the reference and SDPA in three dtypes, causal and non-causal; sequence 256 and 1024 at head-dim 64 and 128; head-dim 16 and 32; mismatched shapes and partial query tiles are rejected; SDPA matches the reference |
| `tests/test_attention_cpu.py` | 10 | the reference softmax, the constant-`V` identity, causal isolation, dtype and shape preservation, shape validation, and SDPA against the reference on CPU |
| `tests/test_bench.py` | 8 | timing dispersion and quantiles, error-metric arithmetic and failure, chunked host comparison, complete JSON output |

The GPU tests are marked `gpu` and skip when no CUDA device is present. JAX
tests additionally skip when the optional JAX group is not installed.

## Measured counts

Run on the GPU and stack named in `docs/benchmarks.md`:

```
.venv-jax/bin/python -m pytest -q
57 passed, 1 warning in 11.20s
```

The same suite in the default environment, which has no JAX group:

```
.venv/bin/python -m pytest -q
50 passed, 7 skipped, 1 warning in 7.95s
```

The CPU-only environment, installed from the CPU wheel:

```
.venv-cpu/bin/python -m pytest -q -m "not gpu"
22 passed, 35 deselected in 2.12s

.venv-cpu/bin/python .github/scripts/check-cpu-coverage.py
22 CPU-selected tests cover 3 kernel modules
```

Of the 57 tests, 35 require CUDA, 7 of those additionally require JAX, and 22
run anywhere. A skipped GPU test is not evidence of GPU correctness; the GPU
count is the one that matters for the kernels.

## What this does not prove

- No backward pass, no gradients and no gradient check. Both kernels are forward
  only.
- No comparison against a float64 or exact reference. The float32 naive
  implementation is the truth here; disagreement between two float32 paths
  would be invisible to this suite.
- No stress testing with infinities, NaNs, denormals, or input magnitudes far
  outside `randn`. One test covers a constant magnitude of 1e4 in RMSNorm.
- No coverage of sequence lengths that are not multiples of the query block, of
  head dimensions outside 16, 32, 64 and 128, or of RMSNorm rows wider than the
  tested 1024 and 4096 columns. These are rejected or unsupported, not verified.
- One GPU architecture. The suite is evidence for the RTX 4060 class device it
  ran on, and for any device where it is re-run.

`docs/limits.md` carries the full statement of scope.
