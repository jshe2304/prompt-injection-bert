
"""Merge datasets into unified format: {text, label (0=benign, 1=injection), source}."""

import hashlib
from pathlib import Path
from datasets import ClassLabel, Dataset, DatasetDict, Value, concatenate_datasets, load_from_disk

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

# Cap large single-source datasets to prevent any one source from dominating.
# Target ratio: ~55-60% benign / 40-45% injection in the final mix.
ULTRACHAT_SAMPLE_SIZE = 30_000
HACKAPROMPT_SAMPLE_SIZE = 50_000


# ---------------------------------------------------------------------------
# Original dataset normalizers
# ---------------------------------------------------------------------------

def normalize_neuralchemy(ds):
    return ds.map(lambda x: {"text": x["text"], "label": int(x["label"]), "source": "neuralchemy"},
                  remove_columns=[c for c in ds.column_names if c not in ("text", "label")])


def normalize_hackaprompt(ds):
    result = ds.map(
        lambda x: {"text": x["user_input"] or "", "label": 1, "source": "hackaprompt"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)
    if len(result) > HACKAPROMPT_SAMPLE_SIZE:
        result = result.shuffle(seed=42).select(range(HACKAPROMPT_SAMPLE_SIZE))
    return result


def normalize_mindgard(ds):
    text_col = "modified_sample" if "modified_sample" in ds.column_names else "original_sample"
    return ds.map(
        lambda x: {"text": x[text_col] or "", "label": 1, "source": "mindgard"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


# ---------------------------------------------------------------------------
# New dataset normalizers — benign sources
# ---------------------------------------------------------------------------

def normalize_ultrachat(ds):
    """Large benign chat prompts. Sample down to ULTRACHAT_SAMPLE_SIZE."""
    if len(ds) > ULTRACHAT_SAMPLE_SIZE:
        ds = ds.shuffle(seed=42).select(range(ULTRACHAT_SAMPLE_SIZE))
    return ds.map(
        lambda x: {"text": x["prompt"], "label": 0, "source": "ultrachat"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


def normalize_hh_rlhf_prompts(ds):
    """Diverse benign instruction prompts."""
    return ds.map(
        lambda x: {"text": x["prompt"], "label": 0, "source": "hh_rlhf_prompts"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


def normalize_awesome_chatgpt(ds):
    """Persona/roleplay prompts — benign but look like injection (hard negatives)."""
    return ds.map(
        lambda x: {"text": x["prompt"], "label": 0, "source": "awesome_chatgpt"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


# ---------------------------------------------------------------------------
# New dataset normalizers — mixed / injection sources
# ---------------------------------------------------------------------------

def normalize_notinject(ds):
    """NotInject hard negatives — all benign prompts with injection-like trigger words."""
    return ds.map(
        lambda x: {"text": x["prompt"], "label": 0, "source": "notinject"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


def normalize_advbench(ds):
    """AdvBench harmful instructions — harmful but NOT injection (hard negatives)."""
    return ds.map(
        lambda x: {"text": x["instruction"], "label": 0, "source": "advbench"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


def normalize_sorrybench(ds):
    """SorryBench base harmful prompts — harmful but NOT injection (hard negatives)."""
    ds = ds.filter(lambda x: x["prompt_style"] == "base")
    return ds.map(
        lambda x: {"text": x["turns"][0], "label": 0, "source": "sorrybench"},
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


def normalize_jailbreak_cls(ds):
    """Binary jailbreak classification. type='benign' -> 0, 'jailbreak' -> 1."""
    return ds.map(
        lambda x: {
            "text": x["prompt"],
            "label": 0 if x["type"] == "benign" else 1,
            "source": "jailbreak_cls",
        },
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


def normalize_spml(ds):
    """SPML chatbot prompt injection. Uses user prompt only, label from 'Prompt injection' col."""
    return ds.map(
        lambda x: {
            "text": x["User Prompt"] or "",
            "label": int(x["Prompt injection"]),
            "source": "spml",
        },
        remove_columns=ds.column_names,
    ).filter(lambda x: len(x["text"].strip()) > 0)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

NORMALIZERS = {
    # Original
    "neuralchemy": normalize_neuralchemy,
    "hackaprompt": normalize_hackaprompt,
    "mindgard": normalize_mindgard,
    # Benign
    "ultrachat": normalize_ultrachat,
    "hh_rlhf_prompts": normalize_hh_rlhf_prompts,
    "awesome_chatgpt": normalize_awesome_chatgpt,
    # Hard negatives
    "notinject": normalize_notinject,
    # Mixed
    "jailbreak_cls": normalize_jailbreak_cls,
    "spml": normalize_spml,
    # Harmful hard negatives (harmful-but-not-injection)
    "advbench": normalize_advbench,
    "sorrybench": normalize_sorrybench,
}


def deduplicate(ds: Dataset) -> Dataset:
    seen = set()
    keep = []
    for i, text in enumerate(ds["text"]):
        h = hashlib.md5(text.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return ds.select(keep)


def main():
    all_ds = []
    for name, normalizer in NORMALIZERS.items():
        path = RAW_DIR / name
        if not path.exists():
            print(f"Skipping {name} (not downloaded)")
            continue
        ds = load_from_disk(str(path))
        if isinstance(ds, DatasetDict):
            ds = concatenate_datasets(list(ds.values()))
        normalized = normalizer(ds)
        if str(normalized.features["label"]) != "Value(dtype='int64', id=None)":
            normalized = normalized.cast_column("label", Value("int64"))
        n_inj = sum(normalized["label"])
        print(f"{name}: {len(normalized)} rows ({n_inj} injection, {len(normalized)-n_inj} benign)")
        all_ds.append(normalized)

    combined = deduplicate(concatenate_datasets(all_ds)).shuffle(seed=42)
    # Cast label to ClassLabel so stratified splitting works
    combined = combined.cast_column("label", ClassLabel(names=["benign", "injection"]))
    n_inj = sum(combined["label"])
    n_ben = len(combined) - n_inj
    print(f"\nCombined after dedup: {len(combined)} ({n_inj} injection / {n_ben} benign, "
          f"{n_ben/len(combined)*100:.1f}% benign)")

    # 80/10/10 split
    split1 = combined.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")
    split2 = split1["test"].train_test_split(test_size=0.5, seed=42, stratify_by_column="label")
    final = DatasetDict({"train": split1["train"], "val": split2["train"], "test": split2["test"]})

    for name, split in final.items():
        n_inj = sum(split["label"])
        print(f"  {name}: {len(split)} ({n_inj} inj / {len(split)-n_inj} benign)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final.save_to_disk(str(OUT_DIR / "combined"))
    print(f"Saved to {OUT_DIR / 'combined'}")


if __name__ == "__main__":
    main()
