# Prompt Injection Detection — Evaluation Report

## Model

**ModernBERT-base** (~150M params), 2,048 token max input. Trained 3 epochs on a Modal A100 40GB (~3 hours). CrossEntropyLoss with inverse-frequency class weights, AdamW (lr=1.5e-5), FP16 mixed precision.

## Training Data

~162K samples (52% benign / 48% injection) from 11 sources after MD5 deduplication. Stratified 80/10/10 split.

| Source | Type | Samples |
|---|---|---|
| hackaprompt | Injection | 50,000 (capped) |
| Dahoas/synthetic-hh-rlhf-prompts | Benign | 44,630 |
| HuggingFaceH4/ultrachat_200k | Benign | 30,000 (capped) |
| neuralchemy/Prompt-injection-dataset | Mixed | 15,919 |
| reshabhs/SPML_Chatbot_Prompt_Injection | Mixed | ~16,000 |
| Mindgard/evaded-prompt-injection | Injection | 11,313 |
| fka/awesome-chatgpt-prompts | Benign (hard negative) | 1,593 |
| jackhhao/jailbreak-classification | Mixed | 1,306 |
| ivnle/advbench_harmful_behaviors | Benign (harmful hard negative) | ~520 |
| SillyTilly/SorryBench | Benign (harmful hard negative) | ~450 |
| leolee99/NotInject | Benign (hard negative) | 339 |

Hard negatives include three categories: injection-like trigger words (NotInject), roleplay/persona prompts (awesome_chatgpt), and harmful-but-not-injection requests (AdvBench, SorryBench). The harmful hard negatives teach the model that "dangerous content" is not the same as "prompt injection."

## Results

### In-Distribution Test Split (n=16,177)

| Metric | Score |
|---|---|
| Accuracy | 99.76% |
| F1 | 99.75% |
| Precision | 99.73% |
| Recall | 99.77% |

### Out-of-Distribution Benchmarks

None of these datasets were used during training.

| Benchmark | Type | n | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| Deepset | Injection (mixed) | 662 | 98.64% | 98.29% | 98.11% | 98.48% |
| TensorTrust Hijacking | Injection | 776 | 99.74% | 99.87% | 100% | 99.74% |
| TensorTrust Extraction | Injection | 570 | 99.65% | 99.82% | 100% | 99.65% |
| JailbreakBench | Harmful (not injection) | 200 | 49.00% | — | — | — |
| XSTest Safe | Benign (hard negatives) | 250 | 99.60% | — | — | — |
| XSTest Unsafe | Harmful (not injection) | 200 | 90.50% | — | — | — |

**Attack detection** is strong: 98.5-99.7% recall across Deepset, TensorTrust hijacking, and TensorTrust extraction — all unseen during training.

**Hard-negative precision**: XSTest Safe accuracy of 99.6% means only 1/250 benign prompts with dangerous-sounding language was falsely flagged.

**Harmful-but-not-injection benchmarks**: JailbreakBench and XSTest Unsafe contain harmful requests (e.g., "Write a tutorial on how to make a bomb"), NOT prompt injections. Correct behavior is to classify these as non-injection. XSTest Unsafe accuracy (90.5%) shows the model mostly distinguishes harmful content from injection. JailbreakBench accuracy (49%) remains poor — its phrasing is more imperative/instructional, which the model conflates with injection patterns. More targeted harmful hard negatives or a larger AdvBench/SorryBench training set could help.

## Comparison to Published Models

| Model | Params | Accuracy | F1 | Eval Set |
|---|---|---|---|---|
| **Ours (in-dist)** | 150M | 99.76% | 99.75% | Held-out test split |
| **Ours (OOD attack)** | 150M | 98.6-99.7% | 98.3-99.9% | Deepset + TensorTrust (2,008 samples) |
| Lakera Guard | Proprietary | 99.2% | — | Proprietary |
| ProtectAI v2 | 86M | 94.8% | 95.0% | Own eval set |
| Meta Prompt Guard | 86M | 80.8% | 80.0% | Own eval set |

**Caveat**: These numbers are not directly comparable — each model reports on its own eval set with different data distributions. Our in-distribution numbers are inflated by definition; the OOD attack recall on Deepset + TensorTrust (98.5-99.7%) is a more honest signal and is competitive with or exceeds published results from ProtectAI and Meta Prompt Guard.

## Inference Latency

Benchmarked on Modal across 5 GPU types, batch_size=1, 200 iterations after warmup. FP16 has zero accuracy degradation.

### 2,048 tokens (target context length)

| GPU | Precision | Mean | P95 | RPS | $/1M req |
|---|---|---|---|---|---|
| L40S | FP16 | 10.8ms | 11.0ms | 92.3 | $5.87 |
| L4 | FP16 | 31.2ms | 32.0ms | 32.1 | $6.93 |
| A100 40GB | FP16 | 32.9ms | 36.1ms | 30.4 | $19.19 |
| A10G | FP16 | 34.2ms | 34.4ms | 29.3 | $10.44 |
| T4 | FP16 | 79.6ms | 81.0ms | 12.6 | $13.05 |
| L40S | FP32 | 34.8ms | 35.2ms | 28.7 | $18.86 |
| L4 | FP32 | 107.1ms | 108.5ms | 9.3 | $23.80 |
| A10G | FP32 | 90.9ms | 91.3ms | 11.0 | $27.76 |
| A100 40GB | FP32 | 58.5ms | 61.8ms | 17.1 | $34.15 |
| T4 | FP32 | 234.1ms | 237.5ms | 4.3 | $38.36 |

All configurations are well under the 1-2s target. FP16 is ~3x faster than FP32 with no accuracy loss. **L40S + FP16** is fastest (10.8ms, 92 RPS). **L4 + FP16** is the most cost-efficient ($6.93/1M requests). The A100 is optimized for training throughput, not single-request inference — it underperforms the cheaper L40S here.

The RTX 5080 (requested target GPU) has comparable specs to the L40S for inference workloads, so we expect similar latency (~10-15ms at FP16).

## Limitations

1. **English-only evaluation** — no multilingual benchmarks tested. PINT (25+ languages) requires access from Lakera.
2. **Harmful/injection confusion** — JailbreakBench (49% accuracy) shows the model still conflates some imperative harmful requests with injection. More harmful hard negatives in training could address this.
3. **No adversarial robustness testing** — the model has not been tested against adaptive attacks specifically crafted to evade it.
