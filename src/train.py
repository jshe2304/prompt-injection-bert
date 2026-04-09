"""Train prompt injection classifier."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

DATA_DIR = Path("data/processed/combined")
DEFAULT_OUTPUT_DIR = Path("outputs")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=None)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def build_config(args) -> dict:
    if args.config:
        cfg = load_config(args.config)
    else:
        cfg = load_config("configs/deberta_base.yaml")

    # CLI overrides
    if args.model:
        cfg["model_name"] = args.model
    if args.lr:
        cfg["learning_rate"] = args.lr
    if args.epochs:
        cfg["num_epochs"] = args.epochs
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    if args.max_length:
        cfg["max_length"] = args.max_length
    cfg["output_dir"] = args.output_dir or str(DEFAULT_OUTPUT_DIR)
    return cfg


def tokenize_dataset(ds, tokenizer, max_length):
    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    remove_cols = [c for c in ds.column_names if c not in ("input_ids", "attention_mask", "label", "token_type_ids")]
    ds = ds.map(tok, batched=True, remove_columns=remove_cols)
    return ds


def evaluate(model, dataloader, device, loss_fn):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids=input_ids, attention_mask=attention_mask)
            total_loss += loss_fn(out.logits, labels).item() * len(labels)
            preds = out.logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    n = len(all_labels)
    return {
        "loss": total_loss / n,
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1": f1_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds),
        "recall": recall_score(all_labels, all_preds),
    }


def train(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Config: {json.dumps(cfg, indent=2)}")

    model_name = cfg["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, torch_dtype=torch.float32)
    model.to(device)

    ds = load_from_disk(str(DATA_DIR))
    train_ds = tokenize_dataset(ds["train"], tokenizer, cfg["max_length"])
    val_ds = tokenize_dataset(ds["val"], tokenizer, cfg["max_length"])

    # Class-weighted loss
    if cfg.get("class_weight") == "balanced":
        counts = Counter(ds["train"]["label"])
        total = sum(counts.values())
        weights = torch.tensor(
            [total / (len(counts) * counts[i]) for i in range(len(counts))],
            dtype=torch.float,
        ).to(device)
        print(f"Class weights (balanced): benign={weights[0]:.3f}, injection={weights[1]:.3f}")
    else:
        weights = None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    collator = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    grad_accum_steps = cfg.get("grad_accum_steps", 1)
    total_steps = (len(train_loader) // grad_accum_steps) * cfg["num_epochs"]
    warmup_steps = int(total_steps * cfg["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    max_grad_norm = cfg.get("max_grad_norm", None)

    use_fp16 = cfg.get("fp16", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_fp16 else None

    output_dir = Path(cfg["output_dir"])
    best_dir = output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = 0.0

    for epoch in range(cfg["num_epochs"]):
        model.train()
        total_loss = 0.0
        t0 = time.time()

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if use_fp16:
                with torch.amp.autocast("cuda"):
                    out = model(input_ids=input_ids, attention_mask=attention_mask)
                    batch_loss = loss_fn(out.logits, labels)
                loss = batch_loss / grad_accum_steps
                scaler.scale(loss).backward()
            else:
                out = model(input_ids=input_ids, attention_mask=attention_mask)
                batch_loss = loss_fn(out.logits, labels)
                loss = batch_loss / grad_accum_steps
                loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                if use_fp16:
                    if max_grad_norm:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    if max_grad_norm:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            total_loss += batch_loss.item()

            if (step + 1) % 50 == 0:
                avg = total_loss / (step + 1)
                print(f"  Epoch {epoch+1} step {step+1}/{len(train_loader)} — loss: {avg:.4f}")

        train_loss = total_loss / len(train_loader)
        elapsed = time.time() - t0

        val_metrics = evaluate(model, val_loader, device, loss_fn)
        print(
            f"Epoch {epoch+1}/{cfg['num_epochs']} — "
            f"train_loss: {train_loss:.4f}, "
            f"val_loss: {val_metrics['loss']:.4f}, "
            f"val_f1: {val_metrics['f1']:.4f}, "
            f"val_acc: {val_metrics['accuracy']:.4f} "
            f"({elapsed:.1f}s)"
        )

        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            with open(best_dir / "metrics.json", "w") as f:
                json.dump({"epoch": epoch + 1, **val_metrics}, f, indent=2)
            print(f"  Saved new best model (F1={best_f1:.4f})")

    print(f"\nTraining complete. Best val F1: {best_f1:.4f}")
    print(f"Model saved to {best_dir}")


def main():
    args = parse_args()
    cfg = build_config(args)
    train(cfg)


if __name__ == "__main__":
    main()
