"""Benchmark inference latency across Modal GPUs.

Usage:
    modal run -m src.modal_benchmark --gpu T4
    modal run -m src.modal_benchmark --gpu A100 --precisions "fp32,fp16"
    modal run -m src.modal_benchmark --gpu all
    modal run --detach -m src.modal_benchmark --gpu A100
"""

import json
from pathlib import Path

import modal

app = modal.App("prompt-injection-benchmark")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.1",
        "transformers>=4.40",
        "datasets>=2.18",
        "scikit-learn>=1.4",
        "numpy",
        "sentencepiece>=0.1.99",
        "tiktoken>=0.5",
    )
    .add_local_dir("src", "/root/src")
)

data_volume = modal.Volume.from_name("prompt-injection-data", create_if_missing=True)
output_volume = modal.Volume.from_name("prompt-injection-outputs", create_if_missing=True)

REMOTE_DATA_DIR = "/data/processed/combined"
REMOTE_OUTPUT_DIR = "/outputs"
VOLUMES = {"/data": data_volume, "/outputs": output_volume}

# Pricing as of April 2026 ($/hr)
GPU_COST = {
    "T4": 0.59,
    "L4": 0.80,
    "A10": 1.10,
    "L40S": 1.95,
    "A100": 2.10,
    "H100": 3.95,
}

ALL_GPUS = ["T4", "L4", "A10", "L40S", "A100"]


def _run_benchmark(gpu_name, precisions, seq_lengths, n_iterations, skip_accuracy):
    import sys
    sys.path.insert(0, "/root")

    from src.benchmark import run_benchmarks, print_summary

    checkpoint = f"{REMOTE_OUTPUT_DIR}/best"
    test_data = REMOTE_DATA_DIR if not skip_accuracy else None

    results = run_benchmarks(
        checkpoint=checkpoint,
        precisions=precisions.split(","),
        seq_lengths=[int(s) for s in seq_lengths.split(",")],
        n_warmup=20,
        n_iterations=n_iterations,
        test_data_dir=test_data,
        gpu_name=gpu_name,
    )

    # Add cost info
    cost_per_hr = GPU_COST.get(gpu_name, 0)
    results["cost_per_hr"] = cost_per_hr
    if results["latency"]:
        key_2k = f"{precisions.split(',')[-1]}_seq2048_bs1"
        if key_2k in results["latency"]:
            mean_s = results["latency"][key_2k]["mean_ms"] / 1000
            hrs_per_1m = (1_000_000 * mean_s) / 3600
            results["cost_per_1m_requests"] = round(hrs_per_1m * cost_per_hr, 2)

    print_summary(results)

    out_path = Path(REMOTE_OUTPUT_DIR) / "best" / f"benchmark_{gpu_name}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")
    output_volume.commit()

    return results


# One function per GPU so Modal can schedule them independently
@app.function(image=image, gpu="T4", volumes=VOLUMES, timeout=3600)
def bench_t4(precisions="fp32,fp16", seq_lengths="512,1024,2048", n_iterations=200, skip_accuracy=False):
    return _run_benchmark("T4", precisions, seq_lengths, n_iterations, skip_accuracy)

@app.function(image=image, gpu="L4", volumes=VOLUMES, timeout=3600)
def bench_l4(precisions="fp32,fp16", seq_lengths="512,1024,2048", n_iterations=200, skip_accuracy=False):
    return _run_benchmark("L4", precisions, seq_lengths, n_iterations, skip_accuracy)

@app.function(image=image, gpu="A10G", volumes=VOLUMES, timeout=3600)
def bench_a10(precisions="fp32,fp16", seq_lengths="512,1024,2048", n_iterations=200, skip_accuracy=False):
    return _run_benchmark("A10", precisions, seq_lengths, n_iterations, skip_accuracy)

@app.function(image=image, gpu="L40S", volumes=VOLUMES, timeout=3600)
def bench_l40s(precisions="fp32,fp16", seq_lengths="512,1024,2048", n_iterations=200, skip_accuracy=False):
    return _run_benchmark("L40S", precisions, seq_lengths, n_iterations, skip_accuracy)

@app.function(image=image, gpu="A100", volumes=VOLUMES, timeout=3600)
def bench_a100(precisions="fp32,fp16", seq_lengths="512,1024,2048", n_iterations=200, skip_accuracy=False):
    return _run_benchmark("A100", precisions, seq_lengths, n_iterations, skip_accuracy)

GPU_FUNCTIONS = {
    "T4": bench_t4,
    "L4": bench_l4,
    "A10": bench_a10,
    "L40S": bench_l40s,
    "A100": bench_a100,
}


@app.local_entrypoint()
def main(
    gpu: str = "all",
    precisions: str = "fp32,fp16",
    seq_lengths: str = "512,1024,2048",
    n_iterations: int = 200,
    skip_accuracy: bool = False,
    download: bool = False,
):
    gpu_list = ALL_GPUS if gpu == "all" else [g.strip() for g in gpu.split(",")]

    if download:
        download_results(gpu_list)
        return

    all_results = {}
    kwargs = dict(precisions=precisions, seq_lengths=seq_lengths,
                  n_iterations=n_iterations, skip_accuracy=skip_accuracy)

    for gpu_name in gpu_list:
        print(f"\n{'#'*60}")
        print(f"  Benchmarking on {gpu_name}")
        print(f"{'#'*60}")

        fn = GPU_FUNCTIONS[gpu_name]
        results = fn.remote(**kwargs)
        all_results[gpu_name] = results

    print_comparison(all_results, precisions.split(","))


def download_results(gpu_list: list[str]):
    """Download benchmark JSON files from the output volume."""
    vol = modal.Volume.from_name("prompt-injection-outputs")
    local_dir = Path("outputs/best")
    local_dir.mkdir(parents=True, exist_ok=True)

    for gpu_name in gpu_list:
        filename = f"benchmark_{gpu_name}.json"
        try:
            with open(local_dir / filename, "wb") as f:
                for chunk in vol.read_file(f"/best/{filename}"):
                    f.write(chunk)
            print(f"  Downloaded {filename}")
        except Exception:
            print(f"  {filename} not found")


def print_comparison(all_results: dict, precisions: list[str]):
    """Print cross-GPU comparison table."""
    print(f"\n{'='*90}")
    print(f"  CROSS-GPU COMPARISON (seq_length=2048, batch_size=1)")
    print(f"{'='*90}")

    header = f"  {'GPU':<10s} {'Precision':<8s} {'Mean':>8s} {'P95':>8s} {'P99':>8s} {'RPS':>8s} {'$/hr':>6s} {'$/1M req':>9s}"
    print(header)
    print(f"  {'-'*85}")

    for gpu_name, results in all_results.items():
        cost_hr = results.get("cost_per_hr", 0)
        for prec in precisions:
            key = f"{prec}_seq2048_bs1"
            if key not in results["latency"]:
                continue
            stats = results["latency"][key]
            mean_s = stats["mean_ms"] / 1000
            cost_1m = (1_000_000 * mean_s / 3600) * cost_hr

            print(f"  {gpu_name:<10s} {prec:<8s} {stats['mean_ms']:>7.1f}ms {stats['p95_ms']:>7.1f}ms {stats['p99_ms']:>7.1f}ms {stats['throughput_rps']:>7.1f} {cost_hr:>6.2f} {cost_1m:>9.2f}")

    has_accuracy = any(r.get("accuracy") for r in all_results.values())
    if has_accuracy:
        print(f"\n  Accuracy by precision (should be identical across GPUs):")
        first_result = next(r for r in all_results.values() if r.get("accuracy"))
        for prec, acc in first_result["accuracy"].items():
            print(f"    {prec}: accuracy={acc['accuracy']:.4f}  f1={acc['f1']:.4f}")
