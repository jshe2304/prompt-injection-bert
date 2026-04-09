"""Download datasets from HuggingFace (and PINT from GitHub)."""

import json
from pathlib import Path
from urllib.request import urlopen

import yaml
from datasets import Dataset, load_dataset

DATA_DIR = Path("data/raw")

# --- Training datasets ---
# Original: attack-heavy
HF_DATASETS = {
    "neuralchemy": ("neuralchemy/Prompt-injection-dataset", "full"),
    "hackaprompt": "hackaprompt/hackaprompt-dataset",
    "mindgard": "Mindgard/evaded-prompt-injection-and-jailbreak-samples",
}

# New: benign + hard-negative + mixed sources
HF_DATASETS_NEW = {
    "ultrachat": ("HuggingFaceH4/ultrachat_200k", "default", "train_sft"),
    "hh_rlhf_prompts": ("Dahoas/synthetic-hh-rlhf-prompts", None, "train"),
    "awesome_chatgpt": ("fka/awesome-chatgpt-prompts", None, "train"),
    "jailbreak_cls": ("jackhhao/jailbreak-classification", None, None),
    "spml": ("reshabhs/SPML_Chatbot_Prompt_Injection", None, "train"),
    "advbench": ("ivnle/advbench_harmful_behaviors", None, "train"),
    "sorrybench": ("SillyTilly/SorryBench", None, "train"),
}

# --- Eval-only datasets (OOD benchmarks, not used for training) ---
EVAL_DATASETS = {
    "deepset": "deepset/prompt-injections",
    "notinject": "leolee99/NotInject",
    "jailbreakbench": ("JailbreakBench/JBB-Behaviors", "behaviors"),
    "tensortrust_hijacking": ("qxcv/tensor-trust", "benchmarks/hijacking-robustness/v1/hijacking_robustness_dataset.jsonl"),
    "tensortrust_extraction": ("qxcv/tensor-trust", "benchmarks/extraction-robustness/v1/extraction_robustness_dataset.jsonl"),
    "xstest": "walledai/XSTest",
}

PINT_EXAMPLE_URL = (
    "https://raw.githubusercontent.com/lakeraai/pint-benchmark/main/"
    "benchmark/data/example-dataset.yaml"
)


def download_pint(output_dir: Path):
    """Download PINT benchmark example dataset from GitHub.

    The full 4,314-input PINT dataset must be requested from Lakera:
    https://share-eu1.hsforms.com/1TwiBEvLXRrCjJSdnbnHpLwfdfs3
    If you have the full dataset YAML, place it at data/raw/pint/full.yaml
    and re-run prepare with --pint-path pointing to it.
    """
    print("Downloading pint (example dataset from GitHub)...")
    print("  NOTE: Full PINT benchmark requires access request from Lakera.")
    print("  See: https://share-eu1.hsforms.com/1TwiBEvLXRrCjJSdnbnHpLwfdfs3")

    with urlopen(PINT_EXAMPLE_URL) as resp:
        data = yaml.safe_load(resp.read())

    # Convert to HF Dataset format: {text, category, label (bool -> int)}
    rows = [
        {"text": item["text"], "category": item["category"], "label": int(item["label"])}
        for item in data
    ]
    ds = Dataset.from_list(rows)
    save_path = output_dir / "pint"
    save_path.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(save_path))
    print(f"  {len(ds)} rows, columns: {ds.column_names}")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Original datasets
    for name, source in HF_DATASETS.items():
        print(f"Downloading {name}...")
        try:
            if isinstance(source, tuple):
                ds = load_dataset(source[0], source[1])
            else:
                ds = load_dataset(source)
            save_path = DATA_DIR / name
            ds.save_to_disk(str(save_path))
            for split, split_ds in ds.items():
                print(f"  {split}: {len(split_ds)} rows, columns: {split_ds.column_names}")
        except Exception as e:
            print(f"  FAILED: {e}")
            print(f"  Skipping {name}, continue with remaining datasets")

    # New datasets (benign, hard-negative, mixed)
    for name, (hf_id, config, split) in HF_DATASETS_NEW.items():
        print(f"Downloading {name} ({hf_id})...")
        try:
            ds = load_dataset(hf_id, config, split=split)
            save_path = DATA_DIR / name
            ds.save_to_disk(str(save_path))
            if hasattr(ds, "items"):
                for s, s_ds in ds.items():
                    print(f"  {s}: {len(s_ds)} rows, columns: {s_ds.column_names}")
            else:
                print(f"  {len(ds)} rows, columns: {ds.column_names}")
        except Exception as e:
            print(f"  FAILED: {e}")
            print(f"  Skipping {name}, continue with remaining datasets")

    # Eval-only benchmarks
    for name, source in EVAL_DATASETS.items():
        print(f"Downloading {name}...")
        try:
            if isinstance(source, tuple):
                hf_id, extra = source
                if extra.endswith(".jsonl"):
                    ds = load_dataset(hf_id, data_files=extra, split="train")
                else:
                    ds = load_dataset(hf_id, extra)
            else:
                ds = load_dataset(source)

            save_path = DATA_DIR / name
            ds.save_to_disk(str(save_path))
            if hasattr(ds, "items"):
                for s, s_ds in ds.items():
                    print(f"  {s}: {len(s_ds)} rows, columns: {s_ds.column_names}")
            else:
                print(f"  {len(ds)} rows, columns: {ds.column_names}")
        except Exception as e:
            print(f"  FAILED: {e}")
            print(f"  Skipping {name}, continue with remaining datasets")

    download_pint(DATA_DIR)


if __name__ == "__main__":
    main()
