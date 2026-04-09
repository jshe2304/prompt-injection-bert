"""Benchmark inference latency across precisions and sequence lengths."""

import json
import time
from pathlib import Path

import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def load_model(checkpoint_dir: str, precision: str = "fp32"):
    """Load model at specified precision. Returns (model, tokenizer)."""
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    dtype = torch.float32
    if precision == "fp16":
        dtype = torch.float16
    elif precision == "bf16":
        dtype = torch.bfloat16

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint_dir, dtype=dtype,
    )
    model.eval()
    return model, tokenizer


def make_input(tokenizer, seq_length: int, device: str):
    """Create a synthetic input of approximately seq_length tokens."""
    # Repeat a realistic-looking sentence to fill the sequence
    filler = "The quick brown fox jumps over the lazy dog. "
    text = filler * (seq_length // 8)
    inputs = tokenizer(
        text, truncation=True, max_length=seq_length,
        padding="max_length", return_tensors="pt",
    )
    return {k: v.to(device) for k, v in inputs.items()}


def benchmark_latency(
    model, tokenizer, device,
    seq_length: int = 2048,
    n_warmup: int = 20,
    n_iterations: int = 200,
    batch_size: int = 1,
):
    """Measure single-request inference latency. Returns dict of stats."""
    inputs = make_input(tokenizer, seq_length, device)
    # Duplicate for batch
    if batch_size > 1:
        inputs = {k: v.repeat(batch_size, 1) for k, v in inputs.items()}

    # Warmup
    for _ in range(n_warmup):
        with torch.no_grad():
            model(**inputs)
    if device == "cuda":
        torch.cuda.synchronize()

    # Timed runs
    latencies = []
    for _ in range(n_iterations):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(**inputs)
        if device == "cuda":
            torch.cuda.synchronize()
        latencies.append(time.perf_counter() - t0)

    latencies_ms = np.array(latencies) * 1000
    return {
        "mean_ms": float(np.mean(latencies_ms)),
        "median_ms": float(np.median(latencies_ms)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
        "std_ms": float(np.std(latencies_ms)),
        "throughput_rps": float(batch_size / np.mean(latencies)),
        "n_iterations": n_iterations,
        "seq_length": seq_length,
        "batch_size": batch_size,
    }


def benchmark_accuracy(model, tokenizer, texts, labels, max_length, batch_size, device):
    """Quick accuracy check at given precision. Returns accuracy and F1."""
    from sklearn.metrics import accuracy_score, f1_score

    all_preds = []
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts, padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits
        all_preds.extend(logits.argmax(dim=-1).cpu().tolist())

    return {
        "accuracy": accuracy_score(labels, all_preds),
        "f1": f1_score(labels, all_preds, zero_division=0),
        "n": len(labels),
    }


def run_benchmarks(
    checkpoint: str,
    precisions: list[str] = None,
    seq_lengths: list[int] = None,
    batch_sizes: list[int] = None,
    n_warmup: int = 20,
    n_iterations: int = 200,
    test_data_dir: str = None,
    max_length: int = 2048,
    gpu_name: str = "unknown",
):
    """Run full benchmark suite. Returns results dict."""
    precisions = precisions or ["fp32", "fp16"]
    seq_lengths = seq_lengths or [512, 1024, 2048]
    batch_sizes = batch_sizes or [1]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_info = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    else:
        gpu_info = "CPU"
        gpu_mem = 0

    print(f"Device: {gpu_info} ({gpu_mem:.1f} GB)")
    print(f"Precisions: {precisions}")
    print(f"Sequence lengths: {seq_lengths}")
    print(f"Iterations: {n_iterations} (warmup: {n_warmup})")

    # Load test data for accuracy check (subsample for speed)
    test_texts, test_labels = None, None
    if test_data_dir:
        from datasets import load_from_disk
        ds = load_from_disk(test_data_dir)
        test_ds = ds["test"]
        if len(test_ds) > 2000:
            test_ds = test_ds.shuffle(seed=42).select(range(2000))
        test_texts = test_ds["text"]
        test_labels = test_ds["label"]
        print(f"Test data: {len(test_texts)} samples")

    results = {
        "gpu_name": gpu_name,
        "gpu_device": gpu_info,
        "gpu_memory_gb": round(gpu_mem, 1),
        "checkpoint": str(checkpoint),
        "latency": {},
        "accuracy": {},
    }

    for precision in precisions:
        print(f"\n{'='*60}")
        print(f"  Precision: {precision}")
        print(f"{'='*60}")

        model, tokenizer = load_model(checkpoint, precision)
        model.to(device)

        # Latency benchmarks
        for seq_len in seq_lengths:
            for bs in batch_sizes:
                key = f"{precision}_seq{seq_len}_bs{bs}"
                print(f"\n  {key}...")
                stats = benchmark_latency(
                    model, tokenizer, device,
                    seq_length=seq_len, batch_size=bs,
                    n_warmup=n_warmup, n_iterations=n_iterations,
                )
                stats["precision"] = precision
                results["latency"][key] = stats
                print(f"    mean={stats['mean_ms']:.1f}ms  p95={stats['p95_ms']:.1f}ms  p99={stats['p99_ms']:.1f}ms  throughput={stats['throughput_rps']:.1f} rps")

        # Accuracy at this precision
        if test_texts:
            print(f"\n  Accuracy check ({precision})...")
            acc = benchmark_accuracy(
                model, tokenizer, test_texts, test_labels,
                max_length, batch_size=64, device=device,
            )
            results["accuracy"][precision] = acc
            print(f"    accuracy={acc['accuracy']:.4f}  f1={acc['f1']:.4f}")

        del model
        torch.cuda.empty_cache()

    return results


def print_summary(results: dict):
    """Print a formatted summary table."""
    print(f"\n{'='*80}")
    print(f"  BENCHMARK SUMMARY: {results['gpu_name']} ({results['gpu_device']})")
    print(f"{'='*80}")

    print(f"\n  {'Config':<30s} {'Mean':>8s} {'P95':>8s} {'P99':>8s} {'RPS':>8s}")
    print(f"  {'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for key, stats in results["latency"].items():
        print(f"  {key:<30s} {stats['mean_ms']:>7.1f}ms {stats['p95_ms']:>7.1f}ms {stats['p99_ms']:>7.1f}ms {stats['throughput_rps']:>7.1f}")

    if results["accuracy"]:
        print(f"\n  {'Precision':<12s} {'Accuracy':>10s} {'F1':>10s}")
        print(f"  {'-'*12} {'-'*10} {'-'*10}")
        for prec, acc in results["accuracy"].items():
            print(f"  {prec:<12s} {acc['accuracy']:>10.4f} {acc['f1']:>10.4f}")
