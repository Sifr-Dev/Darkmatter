# Benchmarks

**English** | [العربية](ar/benchmarks.md)

Every number on this page was produced on the GPU named below by the command in
[Reproduce](#reproduce). The matrix is eight configurations across two kernels,
each repeated five times. The tables are generated from the same run by
`bench/matrix.py`; none of the figures are transcribed from another machine.

## Method

- **What is timed.** One CUDA event pair around one call of the measured
  function, synchronised after the pair. That isolates kernel time and excludes
  host launch gaps. It is not a training step, a forward pass of a model or a
  tokens-per-second figure.
- **Protocol.** 10 warm-up iterations, then one second of unsynchronised calls
  to hold the GPU out of its idle clock, then 100 timed iterations for RMSNorm
  and 50 for attention. Every call runs on the same fixed input tensors,
  allocated once with `torch.manual_seed(0)`. A run's result is the median of
  its retained samples; the harness also keeps min, mean, max, p05 and p95, the
  allocator peaks and the SM clock read immediately after the timed loop.
- **Why the clock warm-up.** The GPU is a laptop part governed by DVFS. The same
  causal attention configuration measured 0.85 ms when the timed loop started
  from an idle clock and 0.634 to 0.636 ms once the clock settled near
  2.6 GHz. A benchmark that times a 0.6 ms kernel from cold reports the idle
  clock state, not the card. The one-second load before timing, and the SM clock
  recorded with each result, make the state visible and the number repeatable.
  The clocks in this run are in the results below.
- **Repetition and spread.** Each configuration is measured in five separate
  interpreter processes. The quoted median is the median of the five per-run
  medians. The spread column is the minimum and maximum per-run median and the
  distance between them as a percentage of the median. The GPU was shared with a
  desktop session, which is why the spread is reported rather than hidden behind
  a single figure.
- **Correctness of every timed run.** Before reporting a time, the harness
  recomputes the float32 reference in the same process and compares the
  measured output against it with `atol + rtol * |expected|`, where
  `rtol = atol = 1e-5` for float32 and `2e-2` for float16 and bfloat16. A run
  that exceeded the bound raises instead of producing a row. Every row below
  passed with zero elements outside the bound; the maximum absolute error of
  each backend is in the last column.
- **Baselines.** `PyTorch reference` is the unfused implementation in
  `src/darkmatter/kernels/`, the same code the correctness tests use as the
  specification. `torch.compile` and `JAX jit` compile the same RMSNorm
  semantics. `PyTorch SDPA` is `torch.nn.functional.scaled_dot_product_attention`
  on the fused CUDA path. The speedup column is always against the PyTorch
  reference, and a large SDPA number says more about how slow the naive reference
  is than about SDPA.
- **Compiler defaults.** Triton 3.9 warns at import that
  `TRITON_DEFAULT_FP_FUSION` is unset and floating-point fusion is enabled; the
  environment does not set the variable, so every kernel here uses the default.
  The attention launch sets neither `num_warps` nor `num_stages`, and
  `torch.compile` and JAX run with their defaults.

## Environment

| Field | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, capability 8.9, 24 SMs, 8 GiB |
| Driver | 620.73.04 |
| OS | Linux 7.3.6-zen1, glibc 2.44 |
| Python | 3.12.16 |
| torch | 2.15.0+cu132 (CUDA runtime 13.2) |
| Triton | 3.9.0 |
| JAX | 0.12.1, CUDA backend |
| NumPy | 2.5.5 |

`bench/matrix.py` records this block from `environment_info()` for every run;
the values above were read from the JSON of the run that produced the tables.
The SM clock read after every timed loop in that run was between 2580 and
2610 MHz; each row carries its own reading.

## RMSNorm

#### `4096 x 4096`, float16

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 3.596 | 3.580 to 3.642 | 1.7% | 2595 to 2610 | 1.00x | 0 (reference) |
| Triton fused | 0.322 | 0.318 to 0.330 | 3.8% | 2595 to 2610 | 11.18x | 0.00195 |
| `torch.compile` | 0.332 | 0.327 to 0.366 | 11.9% | 2595 to 2610 | 10.84x | 0.00195 |
| JAX `jit` | 0.504 | 0.486 to 0.527 | 8.1% | 2595 to 2610 | 7.14x | 0.00195 |

#### `4096 x 4096`, bfloat16

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 3.583 | 3.548 to 3.647 | 2.8% | 2595 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 0.320 | 0.318 to 0.321 | 0.6% | 2595 to 2595 | 11.20x | 0.0156 |
| `torch.compile` | 0.334 | 0.324 to 0.340 | 4.9% | 2595 to 2595 | 10.74x | 0.0156 |
| JAX `jit` | 0.490 | 0.481 to 0.595 | 23.3% | 2595 to 2595 | 7.32x | 0.0156 |

#### `8192 x 4096`, float32

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 4.365 | 4.319 to 4.386 | 1.5% | 2595 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 1.218 | 1.214 to 1.219 | 0.4% | 2595 to 2595 | 3.58x | 9.54e-07 |
| `torch.compile` | 1.236 | 1.227 to 1.243 | 1.3% | 2595 to 2595 | 3.53x | 9.54e-07 |
| JAX `jit` | 1.516 | 1.495 to 1.602 | 7.0% | 2595 to 2595 | 2.88x | 9.54e-07 |

## Attention

#### `4 x 16 x 1024 x 64`, float16, non-causal

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 9.230 | 9.147 to 9.333 | 2.0% | 2595 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 0.623 | 0.622 to 0.631 | 1.4% | 2580 to 2595 | 14.80x | 0.000244 |
| PyTorch SDPA | 0.623 | 0.620 to 0.626 | 1.0% | 2595 to 2595 | 14.83x | 0.000244 |

#### `4 x 16 x 1024 x 64`, float16, causal

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 15.169 | 15.071 to 15.276 | 1.4% | 2595 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 0.638 | 0.634 to 0.640 | 0.9% | 2595 to 2595 | 23.78x | 0.00195 |
| PyTorch SDPA | 0.379 | 0.377 to 0.380 | 0.8% | 2595 to 2595 | 40.06x | 0.00195 |

#### `4 x 16 x 1024 x 64`, bfloat16, non-causal

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 9.194 | 9.160 to 9.244 | 0.9% | 2595 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 0.629 | 0.626 to 0.630 | 0.8% | 2580 to 2595 | 14.62x | 0.00195 |
| PyTorch SDPA | 0.622 | 0.621 to 0.624 | 0.6% | 2595 to 2595 | 14.79x | 0.00391 |

#### `2 x 8 x 2048 x 128`, float16, non-causal

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 10.299 | 10.235 to 10.439 | 2.0% | 2580 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 1.544 | 1.541 to 1.553 | 0.8% | 2580 to 2595 | 6.67x | 0.000122 |
| PyTorch SDPA | 1.238 | 1.236 to 1.240 | 0.3% | 2595 to 2595 | 8.32x | 0.000122 |

#### `2 x 8 x 2048 x 128`, float16, causal

| Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup | Max abs error |
|---|---:|---|---:|---:|---:|---:|
| PyTorch reference (unfused) | 15.812 | 15.788 to 15.921 | 0.8% | 2595 to 2595 | 1.00x | 0 (reference) |
| Triton fused | 1.539 | 1.537 to 1.543 | 0.4% | 2580 to 2595 | 10.27x | 0.000977 |
| PyTorch SDPA | 0.668 | 0.663 to 0.675 | 1.8% | 2595 to 2595 | 23.67x | 0.000977 |

## Reading the numbers

**RMSNorm.** At `4096 x 4096` the fused Triton kernel runs at 0.322 ms in
float16 and 0.320 ms in bfloat16 against 3.596 ms and 3.583 ms for the unfused
PyTorch composition, an 11.2x speedup in both dtypes. The fp32 case is wider
(`8192 x 4096`) and moves 128 MiB of activations in and 128 MiB out; the kernel
takes 1.218 ms against 4.365 ms for the reference, 3.6x. The gain is the removal
of intermediate tensors: the reference materialises `x.float()`, `x*x`, the row
mean, the normalised tensor and the product, while the kernel reads the row once
and writes it once.

`torch.compile` lands at 0.332 ms, 0.334 ms and 1.236 ms on the same three
configurations, 3.1, 4.3 and 1.5 percent slower than the hand-written kernel.
The compiled path's own run-to-run spread is 11.9, 4.9 and 1.3 percent, so the
three implementations cost the same within the noise at these sizes. The honest
reading is that Inductor already produces a fused normalisation of this cost.
The hand-written kernel earns its place through the explicit numerical contract
and the measurement around it, not through a speed edge over `torch.compile`.

JAX with `jit` takes 0.504 ms, 0.490 ms and 1.516 ms, 57, 53 and 25 percent
slower than the Triton kernel. The JAX path consumes zero-copy DLPack views of
the same torch tensors, so the comparison is of the generated XLA kernel, not of
a copy. Its input and output layouts follow XLA's choice, and on this device
that choice is worse than the Triton kernel's contiguous row read. Earlier
records in this repository reported JAX as the fastest backend on these shapes;
that is not reproducible, and the numbers above are what the same shapes measure
now.

**Attention.** At `4 x 16 x 1024 x 64` in float16 the Triton kernel and SDPA
both round to 0.623 ms, a tie inside the spread of either. In bfloat16 at the
same shape Triton takes 0.629 ms against SDPA's 0.622 ms, 1 percent slower.

Causal masking changes the picture. SDPA drops from 0.623 ms to 0.379 ms
because it skips the key blocks that lie entirely above the diagonal. The Triton
kernel stays at 0.638 ms: it applies the mask elementwise inside every key
block, so a causal launch does the same arithmetic as a non-causal one and only
the masked scores are excluded from the softmax. The same gap appears at
`2 x 8 x 2048 x 128`, where SDPA takes 0.668 ms causal and Triton takes
1.539 ms. On the non-causal `2048 x 128` shape Triton is at 1.544 ms against
SDPA's 1.238 ms, 25 percent behind.

The measured position is therefore: equal to SDPA on the non-causal
`head_dim = 64` case, behind on causal and on `head_dim = 128`. The kernel sets
neither `num_warps` nor `num_stages`, has no block skipping for causal masking,
and uses a 32-key block for the second matmul. Those are the concrete
differences from a vendor kernel, and the table is the cost of them. No timed
call in the matrix produced an output outside its bound.

**Spread.** Within the matrix, the five per-run medians of a configuration span
from 0.3 percent (SDPA at `2048 x 128` non-causal) to 23.3 percent (JAX
bfloat16 RMSNorm). Twenty-one of the 27 rows are under 3 percent. The two rows
outside single digits are JAX bfloat16 at 23.3 percent and `torch.compile`
float16 at 11.9 percent, both on RMSNorm and both short kernels in a compiled
runtime. The table quotes medians over five runs for that reason, and a
difference smaller than the spread of the two rows being compared is not a
ranking.

## Reproduce

From a checkout, with [uv](https://docs.astral.sh/uv/):

```sh
UV_PROJECT_ENVIRONMENT=.venv-jax uv sync --python 3.12 --frozen --extra bench --group dev --group jax
.venv-jax/bin/python -m bench.matrix --repetitions 5 --output .benchmarks
```

The command writes `.benchmarks/matrix.json` with every summary and the
environment block, and `.benchmarks/matrix.md` with the generated table, then
prints the table. A single configuration can be measured on its own through the
comparator CLIs:

```sh
.venv/bin/python -m bench.compare_rmsnorm --rows 4096 --cols 4096 --dtype float16 --backend all
.venv/bin/python -m bench.compare_attention --batch 4 --heads 16 --seq 1024 --head-dim 64 --dtype float16 --causal
```

Each CLI invocation measures one configuration once. The matrix repeats it
five times in fresh processes, and the table above quotes those repetitions.

The default environment has no JAX group, so the JAX row reports `not_run` with
the reason instead of silently disappearing. This is the intended behaviour: the
matrix says which backends it could not measure.

## Scope

These are kernel timings for the shapes listed, on one laptop GPU, in a desktop
session. They are not a model throughput claim and they do not transfer to other
cards. `docs/limits.md` states what the kernels do not cover and what would be
needed to go from two kernels to an inference engine.
