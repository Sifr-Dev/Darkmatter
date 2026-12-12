<p align="center"><img src="assets/brand/product.svg" alt="Darkmatter" width="64" height="64"></p>

# Darkmatter

<p>
  <a href="https://github.com/Sifr-Dev/Darkmatter/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Sifr-Dev/Darkmatter/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/PYTHON-3.12-3776ab?logo=python&logoColor=white">
  <img alt="PyTorch 2.15" src="https://img.shields.io/badge/PYTORCH-2.15-ee4c2c?logo=pytorch&logoColor=white">
  <img alt="Triton 3.9" src="https://img.shields.io/badge/TRITON-3.9-6ba539">
  <img alt="Tests: 57" src="https://img.shields.io/badge/TESTS-57-39c5cf">
  <img alt="License: MIT" src="https://img.shields.io/badge/LICENSE-MIT-2ea043">
</p>

**English** | [العربية](README.ar.md)

Two fused GPU kernels in Triton: RMSNorm and a FlashAttention-2 style attention.
They ship with the readable reference each one is checked against, a parity
suite that holds every fused path to a stated numerical bound, and a benchmark
harness that measures the kernels against PyTorch, `torch.compile`, JAX and
PyTorch SDPA on the same inputs and the same GPU.

It is for engineers who want the kernel and the evidence in one place: people
writing Triton or CUDA kernels, people deciding where a transformer's time
actually goes, and anyone who wants to see a fused kernel verified rather than
asserted. It is not a training framework, a model runtime or an inference
engine, and [docs/limits.md](docs/limits.md) states exactly how far it goes.

## Quick start

From a checkout, with [uv](https://docs.astral.sh/uv/):

```sh
uv sync --python 3.12 --frozen --extra bench --group dev --no-group jax
.venv/bin/python -m pytest -q
```

That run reports 50 passed and 7 skipped. The skips are the JAX parity tests,
because the default environment does not include the optional JAX group. For the
full suite and the benchmark matrix, sync that group into its own environment so
the default one stays lean:

```sh
UV_PROJECT_ENVIRONMENT=.venv-jax uv sync --python 3.12 --frozen --extra bench --group dev --group jax
.venv-jax/bin/python -m pytest -q
```

That run reports 57 passed. The measured table is reproduced by:

```sh
.venv-jax/bin/python -m bench.matrix --repetitions 5 --output .benchmarks
```

A CUDA GPU is required for the Triton tests and for every benchmark. The CPU
tests run anywhere. A CPU-only environment from the CPU wheel, which is also
what CI installs:

```sh
uv venv --python 3.12 .venv-cpu
uv pip install --python .venv-cpu/bin/python torch==2.15.0 \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-cpu/bin/python -e . --group dev
.venv-cpu/bin/python -m pytest -q -m "not gpu"
```

That run reports 22 passed and 35 deselected.

## The two kernels

**RMSNorm** (`src/darkmatter/kernels/rmsnorm_triton.py`). One Triton program per
row. The row is loaded once into registers as float32, squared and reduced with
`tl.sum`, scaled by `rsqrt(mean_square + eps)` and by the weight, then written
back in the input dtype. The unfused reference materialises `x.float()`, `x*x`,
the row mean, the normalised tensor and the product; the kernel reads the row
once and writes it once, so it is memory-bound by construction.

**Attention** (`src/darkmatter/kernels/attention_triton.py`). One program per
query block and batch-head pair, 64 queries per block at `head_dim <= 64` and 32
above it, 32 keys per iteration. Keys and values stream through in tiles while a
running maximum, a running denominator and a float32 accumulator carry the
online softmax, so the `seq x seq` score matrix is never written to memory.
Causal masking is applied inside each key block, and the accumulator is divided
by the denominator once, at the end.

## The numerical check

Each kernel is compared with a readable float32 reference, not with another
optimised kernel. `rmsnorm()` computes the mean square in float32, applies
`rsqrt(mean_square + eps)`, multiplies by the weight and casts back.
`attention_reference()` materialises `QK^T` in float32, applies the causal mask,
runs a float32 softmax and mixes `V`. Both references are checked against their
own definition (`tests/test_rmsnorm.py`, `tests/test_attention_cpu.py`), and
every fused path is checked against them with `torch.testing.assert_close` on the
elementwise bound `atol + rtol * |expected|`:

| Path | float32 | float16 | bfloat16 |
|---|---:|---:|---:|
| Triton RMSNorm vs reference | 1e-5 | 2e-2 | 2e-2 |
| `torch.compile` and JAX RMSNorm vs reference | 1e-5 | 2e-2 | 2e-2 |
| Triton attention vs reference and vs SDPA | 1e-5 | 2e-2 | 2e-2 |

The attention kernel uses IEEE tensor-core precision for float32 inputs, so the
`1e-5` bound is meaningful there rather than being met by a TF32 approximation.
The same check runs inside the benchmark harness: every timed call's output is
compared with a fresh reference in the same process, and a run that broke the
bound would raise instead of reporting a time. Across the measured matrix every
backend reported zero elements outside its bound.

The suite is 57 tests: 35 require CUDA, 7 of those additionally require JAX, and
22 run on CPU alone. Run on the GPU named below, `pytest -q` reports 57 passed;
without the JAX group it reports 50 passed and 7 skipped; the CPU-only job
reports 22 passed, 35 deselected, and the coverage check confirms that those 22
still import all three CPU-capable kernel modules. [docs/verification.md](docs/verification.md)
carries the full tolerance table, the per-file breakdown and what the suite does
not prove.

## Measured comparison

One GPU: NVIDIA GeForce RTX 4060 Laptop, 8 GiB, capability 8.9, driver 620.73.04,
torch 2.15.0+cu132, Triton 3.9.0, CUDA 13.2, JAX 0.12.1. Ten warm-up iterations,
one second of load to settle the GPU clock, then 100 timed iterations for
RMSNorm and 50 for attention, one CUDA event pair per iteration, seed 0, five
repetitions per configuration in fresh processes. The number quoted is the
median of the five per-run medians. Spread is the range of those five medians as
a percentage of the median.

RMSNorm, median kernel time in milliseconds:

| Shape | dtype | PyTorch reference | Triton | `torch.compile` | JAX `jit` |
|---|---|---:|---:|---:|---:|
| 4096 x 4096 | float16 | 3.596 | 0.322 | 0.332 | 0.504 |
| 4096 x 4096 | bfloat16 | 3.583 | 0.320 | 0.334 | 0.490 |
| 8192 x 4096 | float32 | 4.365 | 1.218 | 1.236 | 1.516 |

| Shape | dtype | causal | PyTorch reference | SDPA | Triton |
|---|---|---|---:|---:|---:|
| 4 x 16 x 1024 x 64 | float16 | no | 9.230 | 0.623 | 0.623 |
| 4 x 16 x 1024 x 64 | float16 | yes | 15.169 | 0.379 | 0.638 |
| 4 x 16 x 1024 x 64 | bfloat16 | no | 9.194 | 0.622 | 0.629 |
| 2 x 8 x 2048 x 128 | float16 | no | 10.299 | 1.238 | 1.544 |
| 2 x 8 x 2048 x 128 | float16 | yes | 15.812 | 0.668 | 1.539 |

The result is specific and worth stating plainly. Triton matches PyTorch SDPA within 1 percent on
the non-causal `head_dim = 64` case, in both float16 and bfloat16, and is 11x
faster than the unfused PyTorch RMSNorm. `torch.compile` produces a fused
RMSNorm within 8 percent of the hand-written kernel, which is the honest
comparison for a normalisation at these sizes. JAX/XLA is 25 to 57 percent slower
on the same shapes. Triton trails SDPA by 1.7x on causal `head_dim = 64` and by
25 percent on non-causal `head_dim = 128`, because the kernel masks inside every
key block instead of skipping the blocks above the diagonal and because it runs
with default launch parameters. It is correct everywhere; it is not
vendor-tuned. Across the five repetitions, run-to-run spread is 0.3 to 23.3
percent, and 21 of the 27 rows are under 3 percent. The SM clock was between 2580
and 2610 MHz during timing and is recorded with every measurement, so
differences smaller than the spread are not a ranking.
[docs/benchmarks.md](docs/benchmarks.md) holds the full table with every
configuration, the run-to-run spread and the environment block.

## Limits

- **Shapes.** RMSNorm over the last axis, held in one block, measured at 4096
  columns. Attention at `head_dim` 16, 32, 64 or 128, `seq` a multiple of 64
  (or 32 at `head_dim = 128`), measured at `4 x 16 x 1024 x 64` and
  `2 x 8 x 2048 x 128`. Anything else raises `ValueError`.
- **Dtypes.** float16, bfloat16 and float32. No float8, no integer, no
  quantisation.
- **Forward only.** No backward pass, no gradients, no autograd function.
- **One GPU.** Everything was measured on the RTX 4060 Laptop named above. The
  tests are evidence for that device class, not for every CUDA GPU.
- **Kernel time, not model time.** CUDA events bracket one kernel call. There is
  no transformer block, no tokens per second and no serving path.
- **Not an inference engine.** No KV cache, no decode kernel, no grouped-query
  attention, no batching or scheduler, no fused GEMMs. [docs/limits.md](docs/limits.md)
  states what would be needed to get from these two kernels to an inference
  engine, as scope, not as a plan.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | kernel structure, block sizes, the online softmax, what fusion removes, the measurement layer |
| [docs/verification.md](docs/verification.md) | reference semantics, tolerances per dtype, the 57-test breakdown, measured counts, what is not proven |
| [docs/benchmarks.md](docs/benchmarks.md) | the measured matrix, method, environment, run-to-run spread, reproduction commands |
| [docs/limits.md](docs/limits.md) | shape and dtype contracts, untested surface, benchmark limits, the distance to an inference engine |
| [docs/ar/](docs/ar/) | Arabic editions of all four documents, same headings, facts and figures |

Source layout:

```
src/darkmatter/kernels/    reference implementations and Triton kernels
src/darkmatter/bench.py    timing, error metrics, environment capture
bench/                     comparator CLIs and the benchmark matrix
tests/                     CPU contract tests and CUDA parity tests
```

<p align="center"><picture><source media="(prefers-color-scheme: light)" srcset="assets/brand/lockup-horizontal-light.svg"><img src="assets/brand/lockup-horizontal-dark.svg" alt="Sifr" width="240"></picture><br><sub><a href="https://sifr.is-a.dev/p/darkmatter/">Darkmatter</a> · part of <a href="https://sifr.is-a.dev">Sifr</a> · <a href="assets/brand/README.md">Brand assets</a></sub></p>

## Licence

MIT. Copyright (c) 2026 Mohamed Salahy.
