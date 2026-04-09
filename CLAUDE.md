# Prompt Injection Detection Model

Small, fast transformer model to detect prompt injections. ~2K token input, <1-2s inference on RTX 5080. Train on Modal (A100 40GB or L40S). 

The actual spec provided by the interviewer:
```
I'd like you to try training a model that detects prompt injections. I'd like it to be quite small (able to serve a ~2k token input at <1-2s per request), and inferenced on a Nvidia RTX 5080 (rentable on Vast). I'd like to understand your training and evaluation data, the reasoning behind your model choice, whether it is generalizable across multiple datasets, and the trade-offs in latency, accuracy, and cost incurred when shifting GPU choices.

Ping me if you have any questions. You can sign up for an account on Modal to receive $30 in compute credits, and you should be able to train it on either an A100 40GB or L40S. You can use AI, but you should be able to explain your reasoning, and I would prioritize completeness & attention to detail.
```

## Project Structure
```
├── src/
│   ├── download.py     # Download datasets from HuggingFace (requires HF_TOKEN for gated datasets)
│   ├── prepare.py      # Merge, deduplicate, split into train/val/test
│   ├── train.py        # Training loop (dynamic padding, class-weighted loss)
│   ├── evaluate.py     # Eval on test split + OOD benchmarks (XSTest, TensorTrust, JailbreakBench) + PINT
│   └── modal_train.py  # Modal remote training wrapper
├── configs/
│   ├── deberta_base.yaml
│   ├── deberta_xsmall.yaml
│   └── modernbert_base.yaml
├── data/               # gitignored
│   ├── raw/            # Downloaded datasets + eval benchmarks
│   └── processed/      # Merged training data
├── outputs/            # gitignored, saved models + eval_results.json
└── REPORT.md           # Evaluation report with results and SOTA comparison
```

## Commands
```bash
pip install -e .
python -m src.download          # Download all datasets
python -m src.prepare           # Build combined train/val/test
python -m src.train             # Train locally
python -m src.evaluate          # Evaluate trained model
```

## Models
- **ModernBERT-base** (~150M params, 8K tok) — current best, native 2K context
- **DeBERTa-v3-base** (184M params, 512 tok) — proven accuracy, needs extrapolation beyond 512
- **DeBERTa-v3-xsmall** (22M params, 512 tok) — speed baseline

## Training Data

~162K samples (52% benign / 48% injection) from 11 sources, after dedup (MD5) and sampling caps. Stratified 80/10/10 split.

**Injection**: neuralchemy (15.9K, group-aware splits), hackaprompt (capped 50K), Mindgard (11.3K evasion techniques)

**Benign**: ultrachat (capped 30K), hh_rlhf (44.6K), awesome_chatgpt (1.6K hard negatives), NotInject (339 hard negatives with trigger words), AdvBench (520 harmful hard negatives), SorryBench (450 harmful hard negatives)

**Mixed**: jailbreak_cls (1.3K), SPML (16K, 840 system prompt domains)

## OOD Eval Benchmarks (not used in training)

Deepset (662, mixed injection/benign), XSTest (250 safe hard negatives + 200 unsafe), JailbreakBench (200 harmful goals, labeled benign), TensorTrust (hijacking + extraction). See REPORT.md for results.

- **XSTest** (`walledai/XSTest`) is a gated dataset — requires HuggingFace authentication to download.
- **XSTest Unsafe** and **JailbreakBench** contain harmful-but-direct requests, NOT injection attacks. Correct model behavior is to classify these as non-injection (harmful ≠ injection).

PINT benchmark (4,314 inputs, 25+ languages) requires access request from Lakera. Place full YAML at `data/raw/pint/full.yaml` when available.

## Modal Training

- Always use `modal run -m src.modal_train` (the `-m` flag is required for module paths)
- `--detach` goes before `-m` (it's a `modal run` flag, not an app flag): `modal run --detach -m src.modal_train`
- `--upload-data-flag` uploads data volume then trains. Omit to skip upload if data is already on the volume.
- Evaluation runs automatically on the GPU after training (test split + OOD benchmarks + confusion matrices)
- `--metrics-only` downloads just `eval_results.json` and confusion matrix PNGs
- `--eval-only` runs evaluation without retraining
- `--fire-and-forget` spawns the job and returns immediately (but see gotcha about .spawn() below)
- Image deps must include `sentencepiece`, `tiktoken`, and `matplotlib`
- Training timeout is 10,800s (3 hours). 3 epochs on ~129K samples takes ~3 hours on A100.

## Known Gotchas

- **YAML scientific notation**: PyYAML `safe_load` parses `2e-5` as a string. Use `2.0e-5` for floats.
- **DeBERTa FP16 weights**: DeBERTa-v3 stores some tensors in FP16. Load with `torch_dtype=torch.float32` to avoid `scaler.unscale_()` errors during FP16 training.
- **Tokenizer max_length**: DeBERTa's saved tokenizer has `model_max_length=10^30`. Always pass `--max-length 512` explicitly, or the tokenizer will overflow.
- **Label dtype**: neuralchemy uses int32 labels, others int64. `prepare.py` casts all to int64.
- **SPML null prompts**: `User Prompt` column can be None, not just empty strings.
- **DataCollatorWithPadding**: Renames `label` → `labels` in batch output. Training loop and evaluate() must use `batch["labels"]`.
- **Modal .spawn()**: Does NOT survive app shutdown — job gets cancelled. Use `.remote()` with `--detach` instead.
- **Modal --detach + .remote()**: `--detach` keeps the remote job alive if the local client disconnects, but `.remote()` still blocks locally. The local client may timeout/disconnect on long runs; the remote job will complete regardless. Download results with `--metrics-only` after.
- **NotInject split names**: HuggingFace splits are `NotInject_one`, `NotInject_two`, `NotInject_three` (not `1_trigger_word` etc.).
- **Eval max_length default**: Falls back to `min(tokenizer.model_max_length, 2048)`. Previously was capped at 512, causing OOD eval to truncate inputs shorter than the training context.

# Coding style

The code should be simple and readable. Every line of code should do one thing. Avoid cluttering the code by being overly defensive. Don't use too many comments, but if a chunk of code has a purpose that is not immediately discernable, place comment on its own line in front of that chunk.
