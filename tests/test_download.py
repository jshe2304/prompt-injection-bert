"""Tests for src.download — dataset registry and download logic."""

import pytest

from src.download import HF_DATASETS, HF_DATASETS_NEW, main


class TestDatasetRegistry:
    """Verify dataset configs are well-formed before hitting the network."""

    def test_original_datasets_have_string_or_tuple_source(self):
        for name, source in HF_DATASETS.items():
            assert isinstance(source, (str, tuple)), f"{name}: source must be str or tuple"
            if isinstance(source, tuple):
                assert len(source) == 2, f"{name}: tuple source must be (hf_id, config)"
                assert all(isinstance(s, str) for s in source)

    def test_new_datasets_have_triple_tuple(self):
        for name, spec in HF_DATASETS_NEW.items():
            assert isinstance(spec, tuple), f"{name}: spec must be tuple"
            assert len(spec) == 3, f"{name}: spec must be (hf_id, config, split)"
            hf_id, config, split = spec
            assert isinstance(hf_id, str), f"{name}: hf_id must be str"
            assert config is None or isinstance(config, str), f"{name}: config must be str or None"
            assert split is None or isinstance(split, str), f"{name}: split must be str or None"

    def test_no_duplicate_names(self):
        all_names = list(HF_DATASETS.keys()) + list(HF_DATASETS_NEW.keys())
        assert len(all_names) == len(set(all_names)), "Duplicate dataset names found"

    def test_expected_original_datasets_present(self):
        for name in ("neuralchemy", "hackaprompt", "mindgard"):
            assert name in HF_DATASETS

    def test_expected_new_datasets_present(self):
        for name in ("ultrachat", "hh_rlhf_prompts", "awesome_chatgpt", "jailbreak_cls", "spml", "advbench", "sorrybench"):
            assert name in HF_DATASETS_NEW


class TestMainHandlesErrors:
    """Test that main() doesn't crash on missing/broken datasets."""

    def test_creates_data_dir(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "data" / "raw"
        monkeypatch.setattr("src.download.DATA_DIR", data_dir)
        # Replace registries with empty dicts so we don't hit the network
        monkeypatch.setattr("src.download.HF_DATASETS", {})
        monkeypatch.setattr("src.download.HF_DATASETS_NEW", {})
        # Skip PINT download (needs network)
        monkeypatch.setattr("src.download.download_pint", lambda d: None)

        main()
        assert data_dir.exists()

    def test_continues_after_failed_download(self, tmp_path, monkeypatch):
        """A failing dataset should not abort the whole run."""
        data_dir = tmp_path / "data" / "raw"
        monkeypatch.setattr("src.download.DATA_DIR", data_dir)
        # Use a bogus HF ID that will fail
        monkeypatch.setattr("src.download.HF_DATASETS", {"bad": "nonexistent/fake-dataset-xyz"})
        monkeypatch.setattr("src.download.HF_DATASETS_NEW", {})
        monkeypatch.setattr("src.download.download_pint", lambda d: None)

        # Should not raise
        main()
        assert data_dir.exists()
