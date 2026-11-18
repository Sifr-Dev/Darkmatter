# Limits

**English** | [العربية](ar/limits.md)

## What was measured

The GPU work in this repository was measured on one device:

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, capability 8.9, 8 GiB |
| Driver | 620.73.04 |
| CUDA runtime reported by torch | 13.2 |
| Python | 3.12.16 |
| torch | 2.15.0+cu132 |
| Triton | 3.9.0 |
| JAX | 0.12.1 (optional group) |
| NumPy | 2.5.5 |

The exact tables, protocol and spread are in `docs/benchmarks.md`. Nothing here
is a claim about another GPU. Ada and Ampere laptop parts differ in cache,
clocks and memory bandwidth, and tensor-core choices that win on this card can
lose on another.

The measured shapes are fixed and few:

- RMSNorm: `4096 x 4096` in float16 and bfloat16, `8192 x 4096` in float32.
- Attention: `4 x 16 x 1024 x 64` in float16 (causal and non-causal) and in
  bfloat16 (non-causal), `2 x 8 x 2048 x 128` in float16 (causal and
  non-causal).

Everything outside those rows is untested at the benchmark level. The parity
tests add float32 attention and head-dim 64/128 at sequence 128, 256 and 1024,
which proves correctness for those shapes, not speed.

## Shape and dtype contracts

The kernels are strict about input shape, and the strictness is part of the
contract rather than a missing feature.

- **RMSNorm** normalises over the last axis. That axis must fit in one Triton
  block after rounding up to a power of two: the whole row is held in registers.
  The parity tests cover 1024 columns and the benchmarks cover 4096; wider rows
  spill registers or fail to compile and are not covered. Leading dimensions are
  flattened. The weight must be one-dimensional with the same length as the
  last axis. Inputs that are not contiguous are copied first, and that copy is
  inside the timed call.
- **Attention** requires `q`, `k` and `v` to have identical
  `(batch, heads, seq, head_dim)` shapes, `head_dim` to be 16, 32, 64 or 128,
  and `seq` to be a multiple of the query block (`64` for `head_dim <= 64`,
  `32` for `head_dim = 128`). It raises `ValueError` otherwise. Masked-out key
  positions beyond the sequence are not handled by padding, they are excluded by
  the alignment rule.
- **dtypes**: float16, bfloat16 and float32 through the Triton path. Float32
  inputs take `input_precision="ieee"`, which is slower than TF32 but keeps the
  `1e-5` float32 contract. float8 and integer types are not supported.
- **No backward.** Both kernels are forward only. There is no autograd function,
  no gradient kernel and no gradient check.

## What the kernels do not implement

- Attention variants: dropout, grouped-query or multi-query attention (K and V
  must have the same head count as Q), multi-query latent attention, sliding
  window, ALiBi, arbitrary additive masks, varlen or ragged batches.
- A KV cache. The kernel recomputes attention over a full sequence on every
  call. It is a prefill kernel; there is no single-query decode path.
- Norm variants: LayerNorm, GroupNorm, RMSNorm without a weight, fused residual
  add plus norm, or a norm epilogue fused into a linear layer.
- Quantisation: no int8, fp8 or weight-only paths.
- CUDA graphs, multi-stream execution, or overlap with a dataloader.
- Portability: no AMD, Intel or Apple GPU path, and no CPU kernel.
- Tooling: no profiler trace is recorded, no roofline analysis is produced, and
  no occupancy or register count is reported. The numbers are wall-clock kernel
  time and nothing more.

## Limits of the benchmark itself

- **Kernel time, not model time.** CUDA events bracket the kernel launch. The
  measured value excludes attention in a full forward pass, the backward pass,
  the optimizer, host launch overhead across a layer stack, and everything a
  training step does between kernels.
- **One device, one session.** The measurements were taken on a laptop running a
  desktop compositor and a wallpaper renderer on the same GPU. That load is part
  of why run-to-run spread is reported next to every median and why medians, not
  minima, are quoted.
- **Allocator peaks are process-relative.** `torch.cuda.max_memory_allocated`
  reports what torch allocated in that process, not total device memory use.
- **No end-to-end comparison.** No transformer block, no model, no tokens per
  second. The SDPA comparison is the closest thing to a vendor baseline, and it
  is one call against one call.
- **JAX is one norm only.** The JAX comparison covers RMSNorm. There is no JAX
  attention kernel in this repository, so the attention table has no JAX row.

## Scope: from two kernels to an inference engine

This repository is two kernels and the evidence that they are correct and how
fast they run. It is not an inference engine, and the distance between the two
is not a matter of more benchmarking.

An inference engine that served a transformer would need, at minimum:

- **The rest of the block.** A fused attention kernel covers one of the roughly
  eight operations in a transformer layer. The layer also needs a fused QKV
  projection and output projection (GEMM), a gated MLP (GEMM, SiLU or GeGLU,
  elementwise multiply), residual adds, an embedding lookup and a final
  `lm_head` GEMM with sampling. None of those exist here.
- **A KV cache and a decode kernel.** Serving is dominated by single-token
  decode, where attention has query length 1 and reads a growing cache. That is
  a different kernel shape from the prefill kernel in this repository: it is
  memory-bound on the cache, needs a cache layout (paged blocks or a contiguous
  arena), and needs the cache to be written during prefill.
- **Grouped-query attention.** Current open models share K and V heads across
  query heads. The kernel here requires identical head counts, so it cannot run
  a GQA model without a materialised expansion.
- **Quantised weights and activations.** An engine at these sizes runs int4 or
  int8 weights and often fp8 or int8 activations. That changes the GEMM kernels,
  the dequantisation placement and the memory budget; none of it is present.
- **Batching and scheduling.** Continuous batching, admission control, per
  request sequence state, a paged allocator and preemption are engine
  components, not kernels. This repository has no scheduler and no request
  object.
- **Execution plumbing.** CUDA graph capture, multi-stream overlap, a memory
  pool sized to the device, and a serving front end. The benchmark harness here
  launches one call at a time and synchronises every iteration, which is exactly
  what a serving path must not do.
- **Correctness at scale.** The parity suite covers three dtypes and a handful
  of shapes against a float32 reference. An engine needs logit-level agreement
  with a reference implementation across a full model, long contexts, sampling
  and quantisation, which is a different and much larger verification effort.

The honest statement of scope: this is a study of two GPU kernels, their
numerics, and their measured cost. It produces reusable kernels and a
reproducible way to measure them. It is not a step toward serving a model in
this repository, and the tables in `docs/benchmarks.md` should not be read as an
inference throughput claim.
