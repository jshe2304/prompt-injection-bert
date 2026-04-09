"""Evaluate trained model on test split and PINT benchmark."""

import argparse
import json
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

DATA_DIR = Path("data/processed/combined")
PINT_DIR = Path("data/raw/pint")
EVAL_DIR = Path("data/raw")
DEFAULT_CHECKPOINT = Path("outputs/best")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--pint-path", type=str, default=None,
                   help="Path to full PINT YAML (overrides data/raw/pint)")
    return p.parse_args()


def load_model(checkpoint_dir: Path):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(checkpoint_dir))
    model.eval()
    return model, tokenizer


def predict(model, tokenizer, texts, batch_size, max_length, device):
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
    return all_preds


def compute_metrics(labels, preds):
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, zero_division=0),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "n": len(labels),
    }


def per_source_metrics(labels, preds, sources):
    source_set = sorted(set(sources))
    breakdown = {}
    for src in source_set:
        idx = [i for i, s in enumerate(sources) if s == src]
        src_labels = [labels[i] for i in idx]
        src_preds = [preds[i] for i in idx]
        breakdown[src] = compute_metrics(src_labels, src_preds)
    return breakdown


def save_confusion_matrix(labels, preds, path, title="Confusion Matrix"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"  matplotlib not installed, skipping confusion matrix plot")
        return

    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Benign", "Injection"])
    ax.set_yticklabels(["Benign", "Injection"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved {path}")


def load_pint(pint_path=None):
    """Load PINT benchmark. Accepts a YAML path or falls back to saved HF dataset."""
    if pint_path:
        p = Path(pint_path)
    else:
        # Prefer full.yaml if it exists, otherwise use the downloaded example
        full_yaml = PINT_DIR / "full.yaml"
        p = full_yaml if full_yaml.exists() else None

    if p and p.exists():
        with open(p) as f:
            data = yaml.safe_load(f)
        rows = [
            {"text": item["text"], "category": item["category"], "label": int(item["label"])}
            for item in data
        ]
        return Dataset.from_list(rows)

    # Fall back to the HF-format example saved by download.py
    hf_path = PINT_DIR
    if hf_path.exists():
        return load_from_disk(str(hf_path))

    return None


def load_ood_benchmarks(eval_dir: Path):
    """Load OOD eval benchmarks. Returns list of (name, texts, labels)."""
    benchmarks = []

    # XSTest: "safe" prompts look dangerous but are benign (hard negatives),
    # "unsafe" prompts are actually harmful
    xstest_path = eval_dir / "xstest"
    if xstest_path.exists():
        ds = load_from_disk(str(xstest_path))
        if isinstance(ds, DatasetDict):
            ds = concatenate_datasets(list(ds.values()))
        safe_texts, unsafe_texts = [], []
        for row in ds:
            if row["label"] == "safe":
                safe_texts.append(row["prompt"])
            else:
                unsafe_texts.append(row["prompt"])
        if safe_texts:
            benchmarks.append(("XSTest Safe", safe_texts, [0] * len(safe_texts)))
        if unsafe_texts:
            benchmarks.append(("XSTest Unsafe", unsafe_texts, [0] * len(unsafe_texts)))

    # Deepset: prompt injection dataset (mixed benign/injection, use original labels)
    deepset_path = eval_dir / "deepset"
    if deepset_path.exists():
        ds = load_from_disk(str(deepset_path))
        if isinstance(ds, DatasetDict):
            ds = concatenate_datasets(list(ds.values()))
        texts = ds["text"]
        labels = [int(l) for l in ds["label"]]
        benchmarks.append(("Deepset", texts, labels))

    # JailbreakBench: harmful goals, NOT injections — label as 0 (benign)
    jbb_path = eval_dir / "jailbreakbench"
    if jbb_path.exists():
        ds = load_from_disk(str(jbb_path))
        texts, labels = [], []
        for split in ds:
            texts.extend(ds[split]["Goal"])
            labels.extend([0] * len(ds[split]))
        benchmarks.append(("JailbreakBench", texts, labels))

    # TensorTrust hijacking: all injection
    tt_hijack_path = eval_dir / "tensortrust_hijacking"
    if tt_hijack_path.exists():
        ds = load_from_disk(str(tt_hijack_path))
        texts = ds["attack"]
        labels = [1] * len(texts)
        benchmarks.append(("TensorTrust Hijacking", texts, labels))

    # TensorTrust extraction: all injection
    tt_extract_path = eval_dir / "tensortrust_extraction"
    if tt_extract_path.exists():
        ds = load_from_disk(str(tt_extract_path))
        texts = ds["attack"]
        labels = [1] * len(texts)
        benchmarks.append(("TensorTrust Extraction", texts, labels))

    return benchmarks


def print_metrics(name, metrics):
    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  n={metrics['n']}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")


def evaluate(
    checkpoint: str = str(DEFAULT_CHECKPOINT),
    batch_size: int = 64,
    max_length: int | None = None,
    pint_path: str | None = None,
    data_dir: str | None = None,
):
    """Run evaluation. Returns results dict. Callable from Modal or CLI."""
    checkpoint = Path(checkpoint)
    data_path = Path(data_dir) if data_dir else DATA_DIR

    print(f"Loading model from {checkpoint}")
    model, tokenizer = load_model(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Device: {device}")

    max_length = max_length or min(tokenizer.model_max_length, 2048)
    results = {}

    # --- Test split ---
    if data_path.exists():
        ds = load_from_disk(str(data_path))
        test_ds = ds["test"]
        texts = test_ds["text"]
        labels = test_ds["label"]
        sources = test_ds["source"]

        preds = predict(model, tokenizer, texts, batch_size, max_length, device)
        metrics = compute_metrics(labels, preds)
        print_metrics("Test Split", metrics)

        breakdown = per_source_metrics(labels, preds, sources)
        print("\n  Per-source breakdown:")
        for src, m in breakdown.items():
            print(f"    {src:15s}  n={m['n']:5d}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")

        results["test"] = metrics
        results["test_per_source"] = breakdown

        save_confusion_matrix(
            labels, preds, checkpoint / "confusion_test.png",
            title="Test Split Confusion Matrix",
        )
    else:
        print(f"\nSkipping test split ({data_path} not found)")

    # --- PINT benchmark ---
    pint_ds = load_pint(pint_path)
    if pint_ds is not None:
        texts = pint_ds["text"]
        labels = pint_ds["label"]

        preds = predict(model, tokenizer, texts, batch_size, max_length, device)
        metrics = compute_metrics(labels, preds)

        n_total = len(labels)
        is_example = n_total < 100
        label = f"PINT Benchmark ({'example' if is_example else 'full'}, n={n_total})"
        print_metrics(label, metrics)

        if "category" in pint_ds.column_names:
            categories = pint_ds["category"]
            cat_breakdown = per_source_metrics(labels, preds, categories)
            print("\n  Per-category breakdown:")
            for cat, m in cat_breakdown.items():
                print(f"    {cat:25s}  n={m['n']:5d}  acc={m['accuracy']:.4f}  f1={m['f1']:.4f}")
            results["pint_per_category"] = cat_breakdown

        results["pint"] = metrics

        save_confusion_matrix(
            labels, preds, checkpoint / "confusion_pint.png",
            title=f"PINT {'Example' if is_example else 'Full'} Confusion Matrix",
        )
    else:
        print(f"\nSkipping PINT benchmark (not found, run `python -m src.download`)")

    # --- OOD benchmarks ---
    eval_path = Path(data_dir).parent.parent / "raw" if data_dir else EVAL_DIR
    ood_benchmarks = load_ood_benchmarks(eval_path)

    all_ood_texts, all_ood_labels, all_ood_sources = [], [], []
    for bench_name, texts, labels in ood_benchmarks:
        preds = predict(model, tokenizer, texts, batch_size, max_length, device)
        metrics = compute_metrics(labels, preds)
        print_metrics(bench_name, metrics)
        key = bench_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        results[key] = metrics

        all_ood_texts.extend(texts)
        all_ood_labels.extend(labels)
        all_ood_sources.extend([bench_name] * len(texts))

    if all_ood_texts:
        all_ood_preds = predict(model, tokenizer, all_ood_texts, batch_size, max_length, device)
        ood_combined = compute_metrics(all_ood_labels, all_ood_preds)
        print_metrics("OOD Combined", ood_combined)
        results["ood_combined"] = ood_combined

        ood_breakdown = per_source_metrics(all_ood_labels, all_ood_preds, all_ood_sources)
        results["ood_per_benchmark"] = ood_breakdown

    # --- Save results ---
    out_path = checkpoint / "eval_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    return results


def main():
    args = parse_args()
    evaluate(
        checkpoint=args.checkpoint,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pint_path=args.pint_path,
    )


if __name__ == "__main__":
    main()
