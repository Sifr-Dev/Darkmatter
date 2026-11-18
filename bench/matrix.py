"""The benchmark matrix behind `docs/benchmarks.md`.

Every configuration is measured in a fresh interpreter through the same
comparator CLI the docs quote, so no backend inherits another backend's
allocator state, and one unsupported backend cannot take the matrix down.
Each configuration is repeated `--repetitions` times. The summary reports the
median of the per-run medians and the minimum and maximum of those medians:
that range is the run-to-run spread on this machine.

    python -m bench.matrix --repetitions 5 --output /tmp/darkmatter-matrix

The protocol is fixed: 10 warm-up iterations, one second of unsynchronised calls
to settle the GPU clock, 100 timed iterations for RMSNorm, 50 for attention,
CUDA events, median of every retained sample, seed 0. The comparator CLIs print
and write the complete raw JSON; this runner keeps the summaries and writes
`matrix.json` plus `matrix.md` into the output directory.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

WARMUP = 10
RMSNORM_ITERATIONS = 100
ATTENTION_ITERATIONS = 50

RMSNORM_BACKENDS = ("reference", "triton_fused", "torch_compile", "jax_jit")
ATTENTION_BACKENDS = ("reference", "sdpa", "triton_fused")


@dataclass(frozen=True)
class Configuration:
    name: str
    kind: str
    cli: tuple[str, ...]
    backends: tuple[str, ...]
    shape: str
    dtype: str
    note: str


CONFIGURATIONS: tuple[Configuration, ...] = (
    Configuration(
        name="rmsnorm-4096x4096-float16",
        kind="rmsnorm",
        cli=("--rows", "4096", "--cols", "4096", "--dtype", "float16"),
        backends=RMSNORM_BACKENDS,
        shape="4096 x 4096",
        dtype="float16",
        note="32 MiB of activations, the shape a 4096-hidden model produces per token batch",
    ),
    Configuration(
        name="rmsnorm-4096x4096-bfloat16",
        kind="rmsnorm",
        cli=("--rows", "4096", "--cols", "4096", "--dtype", "bfloat16"),
        backends=RMSNORM_BACKENDS,
        shape="4096 x 4096",
        dtype="bfloat16",
        note="same shape in bfloat16",
    ),
    Configuration(
        name="rmsnorm-8192x4096-float32",
        kind="rmsnorm",
        cli=("--rows", "8192", "--cols", "4096", "--dtype", "float32"),
        backends=RMSNORM_BACKENDS,
        shape="8192 x 4096",
        dtype="float32",
        note="64 MiB of activations, memory-bound at the widest dtype",
    ),
    Configuration(
        name="attention-4x16x1024x64-fp16",
        kind="attention",
        cli=("--batch", "4", "--heads", "16", "--seq", "1024", "--head-dim", "64", "--dtype", "float16"),
        backends=ATTENTION_BACKENDS,
        shape="4 x 16 x 1024 x 64",
        dtype="float16",
        note="non-causal, 16 independent batch-head pairs per query block",
    ),
    Configuration(
        name="attention-4x16x1024x64-fp16-causal",
        kind="attention",
        cli=(
            "--batch",
            "4",
            "--heads",
            "16",
            "--seq",
            "1024",
            "--head-dim",
            "64",
            "--dtype",
            "float16",
            "--causal",
        ),
        backends=ATTENTION_BACKENDS,
        shape="4 x 16 x 1024 x 64",
        dtype="float16",
        note="causal, roughly half the key blocks of the non-causal case",
    ),
    Configuration(
        name="attention-4x16x1024x64-bf16",
        kind="attention",
        cli=("--batch", "4", "--heads", "16", "--seq", "1024", "--head-dim", "64", "--dtype", "bfloat16"),
        backends=ATTENTION_BACKENDS,
        shape="4 x 16 x 1024 x 64",
        dtype="bfloat16",
        note="non-causal, same shape in bfloat16",
    ),
    Configuration(
        name="attention-2x8x2048x128-fp16",
        kind="attention",
        cli=("--batch", "2", "--heads", "8", "--seq", "2048", "--head-dim", "128", "--dtype", "float16"),
        backends=ATTENTION_BACKENDS,
        shape="2 x 8 x 2048 x 128",
        dtype="float16",
        note="non-causal, head-dim 128 and twice the sequence length",
    ),
    Configuration(
        name="attention-2x8x2048x128-fp16-causal",
        kind="attention",
        cli=(
            "--batch",
            "2",
            "--heads",
            "8",
            "--seq",
            "2048",
            "--head-dim",
            "128",
            "--dtype",
            "float16",
            "--causal",
        ),
        backends=ATTENTION_BACKENDS,
        shape="2 x 8 x 2048 x 128",
        dtype="float16",
        note="causal, the largest measured working set",
    ),
)


def run_configuration(config: Configuration, repetitions: int, output_dir: Path) -> dict[str, Any]:
    """Run one configuration `repetitions` times, one child process per run."""
    module = "bench.compare_rmsnorm" if config.kind == "rmsnorm" else "bench.compare_attention"
    iterations = RMSNORM_ITERATIONS if config.kind == "rmsnorm" else ATTENTION_ITERATIONS
    runs: list[dict[str, Any]] = []
    failures: list[str] = []
    with tempfile.TemporaryDirectory(dir=output_dir) as scratch:
        for repetition in range(repetitions):
            raw_path = Path(scratch) / f"{config.name}-{repetition}.json"
            command = [
                sys.executable,
                "-m",
                module,
                *config.cli,
                "--backend",
                "all",
                "--warmup",
                str(WARMUP),
                "--iterations",
                str(iterations),
                "--output",
                str(raw_path),
            ]
            completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
            if completed.returncode != 0:
                failures.append(completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "no stderr")
                continue
            runs.append(json.loads(raw_path.read_text(encoding="utf-8")))

    backends: dict[str, Any] = {}
    for backend in config.backends:
        measured = [run[backend] for run in runs if backend in run and "median_ms" in run[backend]]
        if not measured:
            reason = "no timed run"
            for run in runs:
                entry = run.get(backend)
                if isinstance(entry, dict) and "reason" in entry:
                    reason = str(entry["reason"])
                    break
            if failures:
                reason = failures[-1]
            backends[backend] = {"status": "not_run", "reason": reason}
            continue
        medians = [entry["median_ms"] for entry in measured]
        clocks = [entry["sm_clock_mhz"] for entry in measured if entry.get("sm_clock_mhz")]
        backends[backend] = {
            "status": "measured",
            "repetitions": len(measured),
            "median_ms": statistics.median(medians),
            "spread_min_ms": min(medians),
            "spread_max_ms": max(medians),
            "spread_percent": (max(medians) - min(medians)) / statistics.median(medians) * 100.0,
            "run_medians_ms": medians,
            "run_min_ms": min(entry["min_ms"] for entry in measured),
            "run_max_ms": max(entry["max_ms"] for entry in measured),
            "sm_clock_mhz": {"min": min(clocks), "max": max(clocks)} if clocks else None,
            "parity": {
                "rtol": measured[-1]["parity_vs_reference"]["rtol"],
                "atol": measured[-1]["parity_vs_reference"]["atol"],
                "max_absolute_error": max(
                    entry["parity_vs_reference"]["max_absolute_error"] for entry in measured
                ),
                "mismatched_elements": sum(
                    entry["parity_vs_reference"]["mismatched_elements"] for entry in measured
                ),
                "num_elements": measured[-1]["parity_vs_reference"]["num_elements"],
            },
        }

    reference = backends.get("reference", {})
    if reference.get("status") == "measured":
        for backend in config.backends:
            entry = backends[backend]
            if entry.get("status") == "measured":
                entry["speedup_vs_reference"] = reference["median_ms"] / entry["median_ms"]

    environment = runs[0].get("environment") if runs else None
    return {
        "name": config.name,
        "kind": config.kind,
        "shape": config.shape,
        "dtype": config.dtype,
        "note": config.note,
        "causal": bool(len(config.cli) and "--causal" in config.cli),
        "protocol": {"warmup": WARMUP, "iterations": iterations, "repetitions": repetitions},
        "environment": environment,
        "backends": backends,
        "failures": failures,
    }


def to_markdown(results: list[dict[str, Any]]) -> str:
    lines = [
        "| Configuration | Backend | Median (ms) | Run medians (ms) | Spread | SM clock (MHz) | Speedup vs reference | Max abs error |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for result in results:
        for backend, entry in result["backends"].items():
            if entry["status"] != "measured":
                lines.append(f"| `{result['name']}` | {backend} | not run | | | | | {entry['reason']} |")
                continue
            error = "0 (reference)" if backend == "reference" else f"{entry['parity']['max_absolute_error']:.3g}"
            speedup = f"{entry['speedup_vs_reference']:.2f}x"
            clock = entry.get("sm_clock_mhz")
            clock_text = f"{clock['min']} to {clock['max']}" if clock else "not read"
            lines.append(
                f"| `{result['name']}` | {backend} | {entry['median_ms']:.3f} | "
                f"{entry['spread_min_ms']:.3f} to {entry['spread_max_ms']:.3f} | "
                f"{entry['spread_percent']:.1f}% | {clock_text} | {speedup} | {error} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", default=".benchmarks", help="Directory for matrix.json and matrix.md.")
    parser.add_argument("--only", help="Run only configurations whose name contains this substring.")
    args = parser.parse_args()
    if args.repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    selected = [c for c in CONFIGURATIONS if args.only is None or args.only in c.name]
    if not selected:
        raise ValueError(f"no configuration matches {args.only!r}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for config in selected:
        print(f"bench.matrix: {config.name} x{args.repetitions}", file=sys.stderr, flush=True)
        results.append(run_configuration(config, args.repetitions, output_dir))

    document = {
        "schema_version": 1,
        "protocol": {
            "warmup": WARMUP,
            "clock_warmup_ms": 1000.0,
            "rmsnorm_iterations": RMSNORM_ITERATIONS,
            "attention_iterations": ATTENTION_ITERATIONS,
            "repetitions": args.repetitions,
            "seed": 0,
        },
        "environment": results[0]["environment"] if results else None,
        "results": results,
    }
    (output_dir / "matrix.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    markdown = to_markdown(results)
    (output_dir / "matrix.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
