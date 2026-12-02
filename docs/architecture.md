# Architecture

**English** | [العربية](ar/architecture.md)

Darkmatter is two fused forward kernels and the machinery that holds them to a
numerical contract. Nothing in the package trains, schedules or serves a model.
The value of the repository is the pair of kernels, the reference semantics they
are measured against, and the harness that produces the comparison.

```
src/darkmatter/kernels/rmsnorm.py            reference RMSNorm and an nn.Module
src/darkmatter/kernels/rmsnorm_triton.py     fused RMSNorm in Triton
src/darkmatter/kernels/rmsnorm_torch.py      torch.compile baseline, same math
src/darkmatter/kernels/rmsnorm_jax.py        JAX baseline, plain and jitted
src/darkmatter/kernels/attention.py          naive fp32 attention and SDPA wrapper
src/darkmatter/kernels/attention_triton.py   fused attention in Triton
src/darkmatter/bench.py                      timing, error metrics, environment capture
bench/compare_rmsnorm.py                     per-shape RMSNorm comparison, JSON output
bench/compare_attention.py                   per-shape attention comparison, JSON output
bench/matrix.py                              the published matrix, repeated, with spread
tests/                                       CPU contract tests and CUDA parity tests
```

## The reference is the specification

Each kernel has a readable implementation that defines what the operation means,
and the fused kernel is a second implementation of the same contract.
`rmsnorm()` computes the mean square in float32, takes `rsqrt(mean_square + eps)`,
multiplies by the float32 weight and casts back to the input dtype.
`attention_reference()` forms `QK^T` in float32 with an einsum, applies an
optional lower-triangular mask, runs a float32 softmax and mixes `V` with a
second einsum. Both references are deliberately unfused and slow; they are the
thing a GPU kernel is checked against.

This ordering matters. A fused kernel that is only compared to another fused
kernel proves nothing about the math. Every parity test in this repository
bounds the fused output against the reference output, and the ones that compare
against SDPA bound SDPA against the same reference as well.

## RMSNorm: one program per row, one pass over memory

The kernel is `src/darkmatter/kernels/rmsnorm_triton.py`. The launch grid is one
program per row, `(rows,)`. Each program:

1. builds a column index of `BLOCK = next_power_of_2(n_cols)` lanes and a mask
   for the tail,
2. loads the whole row once and converts it to float32 in registers,
3. sums the squares across the row, divides by `n_cols`, adds `eps` and takes
   `rsqrt`,
4. loads the weight vector, multiplies, casts to the output dtype and stores.

The row never leaves registers, and the input is read once and written once.
That is the fusion: the unfused PyTorch composition materialises the square, the
mean, the reciprocal square root and the scaled product as separate tensors, so
it moves several times the data. For a 4096-wide row the kernel reads and writes
one 4096-element vector of the input dtype and reads 4096 weight elements, which
makes it memory-bound by construction.

`eps` and `BLOCK` are `tl.constexpr`, so they specialise the compiled kernel.
The kernel supports the dtypes Triton supports for these loads; the repository
tests float32, float16 and bfloat16.

## Attention: online softmax over key blocks

The kernel is `src/darkmatter/kernels/attention_triton.py`, written in the
FlashAttention-2 shape. The launch grid is
`(cdiv(seq_len, BLOCK_M), batch * heads)`; each program owns one query block of
one batch-head pair.

`BLOCK_M` is 64 when `head_dim <= 64` and 32 when `head_dim` is 128, so the
query tile and the float32 accumulator stay within the register budget on a
consumer GPU. `BLOCK_N` is 32 keys. The program:

1. loads its query tile once, in the input dtype,
2. iterates over key blocks from 0 to `seq_len`,
3. computes `S = Q K^T / sqrt(head_dim)` with `tl.dot` on tensor cores, in
   float32 accumulation,
4. applies the causal mask as an elementwise `offs_m >= offs_n` where,
5. updates the running maximum `m`, rescales the accumulator by
   `exp(m_old - m_new)`, adds `exp(S - m_new)` to the running denominator `l`
   and accumulates `P V`,
6. divides the accumulator by `l` once, at the end, and stores in the output
   dtype.

The softmax state (`m`, `l`, the accumulator) is float32. The probabilities are
cast to the input dtype before the second `tl.dot`, which is what the
FlashAttention-2 formulation does and what keeps the second matmul on tensor
cores. The `QK^T` matrix is never written to global memory: that is the fusion
that makes attention sub-quadratic in memory, and it is why the kernel runs at
all on an 8 GiB card at sequence length 2048.

Two details are load-bearing:

- **Causal masking before the max.** The mask is applied to scores, so masked
  entries are `-inf` and contribute zero to `exp`. A fully masked first block
  would leave `m` at `-inf` and produce `nan`; the kernel replaces a `-inf`
  running maximum with 0 for that block. The output for those rows is still
  correct because the denominator is guarded the same way.
- **IEEE precision for float32 inputs.** With float32 inputs `tl.dot` would
  default to TF32 tensor cores on this hardware, which has a 10-bit mantissa.
  The kernel passes `input_precision="ieee"` for float32 inputs so the float32
  contract of the test suite (`1e-5`) is meaningful. Float16 and bfloat16 inputs
  take the default tensor-core path.

## What is fused, and what that buys

| Operation | Unfused reference | Fused kernel |
|---|---|---|
| RMSNorm | materialises `x.float()`, `x*x`, the row mean, the normalised tensor and the product | 1 read, 1 write, row in registers |
| Attention | materialises `seq x seq` scores and weights | keeps a query tile and a float32 accumulator, streams K and V |

The attention kernel is not a kernel-fusion trick on top of a memory-bound
operation; it changes the asymptotic memory footprint of attention from
`O(seq^2)` per head to `O(seq * head_dim)`. The RMSNorm kernel removes
intermediate traffic, which is the whole cost of a normalisation at these sizes.

## Measurement layer

`src/darkmatter/bench.py` holds the three primitives every number in
`docs/benchmarks.md` passes through:

- `cuda_time` runs warm-up iterations, then holds the device under load for one
  second of wall time so the GPU leaves its idle clock state, then records one
  CUDA event pair per timed iteration, synchronises, and keeps every sample. It
  returns min, median, mean, max, standard deviation, p05, p95, allocator peaks
  and the SM clock read after the loop. One event pair per iteration means the
  timing excludes host launch gaps and captures steady-state kernel time.
- `error_metrics` compares the measured output with the reference in float32 on
  the host, in bounded chunks, and returns the maximum absolute error, the mean
  absolute error, the maximum bound excess and the number of elements outside
  `atol + rtol * |expected|`. The comparison raises if the bound is exceeded, so
  a benchmark run cannot report a number for a wrong result.
- `environment_info` records the Python, torch, CUDA, Triton, JAX and NumPy
  versions, the device name, capability, memory, multiprocessor count and the
  driver version read from `nvidia-smi`.

`bench/matrix.py` runs the published configurations, each in a fresh
interpreter, and aggregates the repetitions into the table in
`docs/benchmarks.md`.

## Test and CI structure

`tests/` splits into tests that run anywhere and tests that require a CUDA
device. The CPU set covers the reference semantics, the benchmark primitives and
the SDPA wrapper; the CUDA set is marked `gpu` and covers Triton parity and JAX
parity. `.github/scripts/check-cpu-coverage.py` fails when a CPU-capable kernel
module loses its last test that runs without CUDA, so the CPU job cannot quietly
decay into covering nothing.

CI has a hosted, CPU-only job that installs the CPU wheel, asserts CUDA is
absent, runs `pytest -m "not gpu"` and runs the coverage check. The GPU job is
opt-in through `workflow_dispatch` and runs on a self-hosted RTX 4060 runner; it
requires `torch.cuda.is_available()` and runs `pytest -m gpu`.
