"""Run training on Modal (A100 or L40S).

Usage:
    modal run src.modal_train                                    # default: deberta_base on A100
    modal run src.modal_train --config configs/deberta_xsmall.yaml --gpu L40S
    modal run src.modal_train --upload-data                      # upload local data first
"""

import argparse
import shutil
from pathlib import Path

import modal

app = modal.App("prompt-injection-trainer")

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.1",
        "transformers>=4.40",
        "datasets>=2.18",
        "accelerate>=0.28",
        "scikit-learn>=1.4",
        "pyyaml>=6.0",
        "sentencepiece>=0.1.99",
        "tiktoken>=0.5",
        "matplotlib>=3.8",
    )
    .add_local_dir("src", "/root/src")
    .add_local_dir("configs", "/root/configs")
)

data_volume = modal.Volume.from_name("prompt-injection-data", create_if_missing=True)
output_volume = modal.Volume.from_name("prompt-injection-outputs", create_if_missing=True)

REMOTE_DATA_DIR = "/data/processed/combined"
REMOTE_OUTPUT_DIR = "/outputs"


@app.function(
    image=image,
    gpu="A100",
    volumes={"/data": data_volume, "/outputs": output_volume},
    timeout=10800,
)
def run_training(config_path: str = "configs/deberta_base.yaml", skip_eval: bool = False):
    import sys
    sys.path.insert(0, "/root")

    import yaml
    from src.train import train

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Point training at the volume paths
    import src.train as train_module
    train_module.DATA_DIR = Path(REMOTE_DATA_DIR)
    cfg["output_dir"] = REMOTE_OUTPUT_DIR

    train(cfg)

    if not skip_eval:
        print("\n--- Running evaluation on GPU ---")
        from src.evaluate import evaluate
        evaluate(
            checkpoint=f"{REMOTE_OUTPUT_DIR}/best",
            data_dir=REMOTE_DATA_DIR,
            max_length=cfg["max_length"],
        )

    output_volume.commit()


def upload_data():
    """Upload local data to the data volume (training + eval datasets)."""
    vol = modal.Volume.from_name("prompt-injection-data", create_if_missing=True)

    local_combined = Path("data/processed/combined")
    if not local_combined.exists():
        raise FileNotFoundError(f"{local_combined} not found. Run `python -m src.prepare` first.")

    print(f"Uploading data to volume...")
    with vol.batch_upload(force=True) as batch:
        batch.put_directory(str(local_combined), "/processed/combined")

        # Upload eval datasets if they exist
        raw_dir = Path("data/raw")
        for name in ["deepset", "xstest", "jailbreakbench", "tensortrust_hijacking", "tensortrust_extraction", "pint"]:
            local_path = raw_dir / name
            if local_path.exists():
                batch.put_directory(str(local_path), f"/raw/{name}")
                print(f"  Uploading {name}")

    print("Upload complete.")


@app.function(
    image=image,
    gpu="A100",
    volumes={"/data": data_volume, "/outputs": output_volume},
    timeout=3600,
)
def run_eval(max_length: int = 2048):
    import sys
    sys.path.insert(0, "/root")

    from src.evaluate import evaluate
    evaluate(
        checkpoint=f"{REMOTE_OUTPUT_DIR}/best",
        data_dir=REMOTE_DATA_DIR,
        max_length=max_length,
    )
    output_volume.commit()


def download_model(local_dir: str = "outputs"):
    """Download best model from output volume to local disk."""
    local_path = Path(local_dir) / "best"
    local_path.mkdir(parents=True, exist_ok=True)

    vol = modal.Volume.from_name("prompt-injection-outputs")
    # entry.path includes "best/" prefix, e.g. "best/config.json"
    for entry in vol.listdir("/best"):
        filename = Path(entry.path).name
        remote_path = f"/{entry.path}"
        with open(local_path / filename, "wb") as f:
            for chunk in vol.read_file(remote_path):
                f.write(chunk)
        print(f"  Downloaded {filename}")

    print(f"Model saved to {local_path}")


def download_metrics(local_dir: str = "outputs"):
    """Download just the eval results JSON and plots from the output volume."""
    local_path = Path(local_dir) / "best"
    local_path.mkdir(parents=True, exist_ok=True)

    vol = modal.Volume.from_name("prompt-injection-outputs")
    metric_files = ["eval_results.json", "confusion_test.png", "confusion_pint.png"]

    for filename in metric_files:
        remote_path = f"/best/{filename}"
        try:
            with open(local_path / filename, "wb") as f:
                for chunk in vol.read_file(remote_path):
                    f.write(chunk)
            print(f"  Downloaded {filename}")
        except Exception:
            print(f"  {filename} not found on volume, skipping")


@app.local_entrypoint()
def main(
    config: str = "configs/modernbert_base.yaml",
    upload_data_flag: bool = False,
    metrics_only: bool = False,
    fire_and_forget: bool = False,
    eval_only: bool = False,
    max_length: int = 2048,
):
    if metrics_only:
        print("Downloading eval metrics...")
        download_metrics()
        return

    if upload_data_flag:
        upload_data()

    if eval_only:
        print(f"Running evaluation on Modal (max_length={max_length})...")
        run_eval.remote(max_length)
        print("\nDownloading metrics...")
        download_metrics()
        return

    if fire_and_forget:
        call = run_training.spawn(config)
        print(f"Job spawned: {call.object_id}")
        print("Check Modal dashboard for progress. Run with --metrics-only to download results.")
        return

    print(f"Starting training with config: {config}")
    run_training.remote(config)

    print("\nDownloading model...")
    download_model()
