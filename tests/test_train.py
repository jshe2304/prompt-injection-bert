"""Tests for src.train — config, tokenization, eval, and full training loop.

Uses a tiny random transformer so no real model downloads are needed.
"""

import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from datasets import Dataset, DatasetDict
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from src.train import build_config, evaluate, tokenize_dataset, train


# ---------------------------------------------------------------------------
# Tiny model fixture — random weights, ~1K params, no download
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory):
    """Create a tiny BERT-like model + tokenizer on disk."""
    d = tmp_path_factory.mktemp("tiny_model")

    # Load tokenizer first so we can match vocab_size
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")

    config = AutoConfig.for_model(
        "bert",
        vocab_size=tok.vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=2,
    )
    model = AutoModelForSequenceClassification.from_config(config)
    model.save_pretrained(str(d))
    tok.save_pretrained(str(d))
    return str(d)


@pytest.fixture
def fake_dataset():
    """Minimal dataset matching prepare.py output schema."""
    texts = [f"text number {i}" for i in range(40)]
    labels = [i % 2 for i in range(40)]
    sources = ["test"] * 40
    ds = Dataset.from_dict({"text": texts, "label": labels, "source": sources})
    return DatasetDict({
        "train": ds.select(range(30)),
        "val": ds.select(range(30, 40)),
        "test": ds.select(range(30, 40)),
    })


@pytest.fixture
def saved_dataset(tmp_path, fake_dataset):
    """Save fake dataset to disk, return path."""
    path = tmp_path / "combined"
    fake_dataset.save_to_disk(str(path))
    return path


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------

class TestBuildConfig:
    def test_loads_yaml(self, tmp_path):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text("model_name: test-model\nmax_length: 128\n")
        args = Namespace(config=str(cfg_path), model=None, lr=None, epochs=None,
                         batch_size=None, max_length=None, output_dir=None)
        cfg = build_config(args)
        assert cfg["model_name"] == "test-model"
        assert cfg["max_length"] == 128

    def test_cli_overrides(self, tmp_path):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text("model_name: base\nmax_length: 512\nlearning_rate: 2e-5\n")
        args = Namespace(config=str(cfg_path), model="override-model", lr=1e-4,
                         epochs=3, batch_size=8, max_length=256, output_dir="/tmp/out")
        cfg = build_config(args)
        assert cfg["model_name"] == "override-model"
        assert cfg["learning_rate"] == 1e-4
        assert cfg["num_epochs"] == 3
        assert cfg["batch_size"] == 8
        assert cfg["max_length"] == 256
        assert cfg["output_dir"] == "/tmp/out"

    def test_default_output_dir(self, tmp_path):
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text("model_name: x\n")
        args = Namespace(config=str(cfg_path), model=None, lr=None, epochs=None,
                         batch_size=None, max_length=None, output_dir=None)
        cfg = build_config(args)
        assert cfg["output_dir"] == "outputs"


# ---------------------------------------------------------------------------
# Tokenization tests
# ---------------------------------------------------------------------------

class TestTokenizeDataset:
    def test_output_columns(self, tiny_model_dir):
        tok = AutoTokenizer.from_pretrained(tiny_model_dir)
        ds = Dataset.from_dict({"text": ["hello world"], "label": [1], "source": ["test"]})
        result = tokenize_dataset(ds, tok, max_length=32)
        assert "input_ids" in result.column_names
        assert "attention_mask" in result.column_names
        assert "label" in result.column_names
        assert "text" not in result.column_names
        assert "source" not in result.column_names

    def test_no_padding_applied(self, tiny_model_dir):
        tok = AutoTokenizer.from_pretrained(tiny_model_dir)
        ds = Dataset.from_dict({"text": ["hello", "hello world foo bar"], "label": [0, 1], "source": ["test"] * 2})
        result = tokenize_dataset(ds, tok, max_length=32)
        # Dynamic padding: sequences should have different lengths
        assert len(result[0]["input_ids"]) != len(result[1]["input_ids"])

    def test_max_length_respected(self, tiny_model_dir):
        tok = AutoTokenizer.from_pretrained(tiny_model_dir)
        ds = Dataset.from_dict({"text": ["a " * 100], "label": [0], "source": ["test"]})
        result = tokenize_dataset(ds, tok, max_length=16)
        assert len(result[0]["input_ids"]) == 16


# ---------------------------------------------------------------------------
# Evaluate tests
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_returns_all_metrics(self, tiny_model_dir):
        model = AutoModelForSequenceClassification.from_pretrained(tiny_model_dir)
        tok = AutoTokenizer.from_pretrained(tiny_model_dir)
        loss_fn = torch.nn.CrossEntropyLoss()
        collator = DataCollatorWithPadding(tok)
        ds = Dataset.from_dict({"text": ["hello", "world", "foo", "bar"],
                                "label": [0, 1, 0, 1], "source": ["t"] * 4})
        ds = tokenize_dataset(ds, tok, max_length=32)
        loader = DataLoader(ds, batch_size=2, collate_fn=collator)

        metrics = evaluate(model, loader, torch.device("cpu"), loss_fn)
        for key in ("loss", "accuracy", "f1", "precision", "recall"):
            assert key in metrics
            assert isinstance(metrics[key], float)

    def test_perfect_predictions(self, tiny_model_dir):
        """With a rigged model that always predicts class 1, all-1 labels should give perfect F1."""
        model = AutoModelForSequenceClassification.from_pretrained(tiny_model_dir)
        loss_fn = torch.nn.CrossEntropyLoss()

        # Rig the classifier to always output class 1
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.bias[1] = 10.0

        tok = AutoTokenizer.from_pretrained(tiny_model_dir)
        collator = DataCollatorWithPadding(tok)
        ds = Dataset.from_dict({"text": ["a", "b", "c", "d"],
                                "label": [1, 1, 1, 1], "source": ["t"] * 4})
        ds = tokenize_dataset(ds, tok, max_length=32)
        loader = DataLoader(ds, batch_size=4, collate_fn=collator)

        metrics = evaluate(model, loader, torch.device("cpu"), loss_fn)
        assert metrics["f1"] == 1.0
        assert metrics["accuracy"] == 1.0


# ---------------------------------------------------------------------------
# Full training loop (tiny model, 1 epoch, CPU)
# ---------------------------------------------------------------------------

class TestTrainLoop:
    def test_runs_and_saves_checkpoint(self, tiny_model_dir, saved_dataset, tmp_path):
        output_dir = tmp_path / "train_out"
        cfg = {
            "model_name": tiny_model_dir,
            "max_length": 32,
            "learning_rate": 1e-3,
            "batch_size": 8,
            "num_epochs": 2,
            "warmup_ratio": 0.1,
            "weight_decay": 0.01,
            "fp16": False,
            "output_dir": str(output_dir),
        }

        import src.train as train_module
        original_data_dir = train_module.DATA_DIR
        train_module.DATA_DIR = saved_dataset
        try:
            train(cfg)
        finally:
            train_module.DATA_DIR = original_data_dir

        best_dir = output_dir / "best"
        assert best_dir.exists()
        assert (best_dir / "config.json").exists()
        assert (best_dir / "metrics.json").exists()

        with open(best_dir / "metrics.json") as f:
            metrics = json.load(f)
        assert "f1" in metrics
        assert "epoch" in metrics
        assert 1 <= metrics["epoch"] <= 2

    def test_best_model_is_loadable(self, tiny_model_dir, saved_dataset, tmp_path):
        output_dir = tmp_path / "train_out2"
        cfg = {
            "model_name": tiny_model_dir,
            "max_length": 32,
            "learning_rate": 1e-3,
            "batch_size": 8,
            "num_epochs": 1,
            "warmup_ratio": 0.0,
            "weight_decay": 0.0,
            "fp16": False,
            "output_dir": str(output_dir),
        }

        import src.train as train_module
        original_data_dir = train_module.DATA_DIR
        train_module.DATA_DIR = saved_dataset
        try:
            train(cfg)
        finally:
            train_module.DATA_DIR = original_data_dir

        best_dir = output_dir / "best"
        loaded_model = AutoModelForSequenceClassification.from_pretrained(str(best_dir))
        loaded_tok = AutoTokenizer.from_pretrained(str(best_dir))
        assert loaded_model.config.num_labels == 2
        assert loaded_tok is not None
