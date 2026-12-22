# Model Card — `Vyutpatti-Tangut-4B`

## Model Summary
`Vyutpatti-Tangut-4B` is a **100% Open-Safe (Apache-2.0)** Tangut-native language model family built by expanding `Qwen/Qwen3-4B` with **+6,176 atomic Unicode Tangut characters** (`U+17000–U+187FF`, `U+18D00–U+18D7F`, `U+16FE0`) and training across four stages on a single **NVIDIA A100-SXM4-40GB** GPU:
- **`vyutpatti-tangut-4b-base`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base)): Tangut-native continually pretrained base model (Stage 1 + Stage 2 CPT).
- **`vyutpatti-tangut-4b-sft`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft)): 7-task multi-task philological instruction-tuned model (Stage 3 SFT, highest 5-task macro score `43.90%`).
- **`vyutpatti-tangut-4b-rlvr`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr)): Verifiable philological reinforcement learning variant trained with GRPO over 4 deterministic verifiers (Stage 4 RLVR, highest UD syntax `24.43%` and parallel translation `55.68%`).

## Architecture & Training Specifications
| Field | Value |
| --- | --- |
| Base Architecture | `Qwen/Qwen3-4B` (Apache-2.0, tied embeddings) |
| Expanded Vocabulary | `151,669 → 157,845` (`+6,176` atomic Tangut tokens, padded `157,888`) |
| Semantic Embedding Init | `6,073 / 6,176` glyphs initialized from base embeddings of Chinese/English glosses + `GX2024.11` |
| Token Compression | `3.975 → 1.000` tokens per Tangut character (`-74.84%`) |
| Total Parameters (Expanded) | `4.574B` (`4,574,019,072`) |
| Stage 2 CPT | 10,051 open docs (`2,315` blocks × 1,024 × 3 epochs = `7.11M` tokens), `embed_tokens` unfreezed + LoRA `r=64`, `lr=1.5e-4`, BF16, `cpt_train_loss=0.9464` (36.2 min) |
| Stage 3 SFT | 13,756 train / 723 valid across 7 tasks, `embed_tokens` unfreezed + LoRA `r=32`, `lr=8e-5`, BF16, `sft_train_loss=0.2114`, `sft_eval_loss=0.1989` (2h 34m) |
| Stage 4 RLVR / GRPO | 320 balanced verifiable prompts × 4 rollouts, 4 deterministic verifiers, LoRA `r=16`, `lr=1.2e-5`, BF16, `grpo_loss=0.0003` (51.1 min) |
| Compute Hardware | Single `NVIDIA A100-SXM4-40GB` (Google Colab Pro+ / Google AI Ultra) |

## Benchmark Results (`Tangut-Bench`, 150 Held-Out Zero-Leakage Items)
See [`eval_reports/tangut_bench_comparison.json`](eval_reports/tangut_bench_comparison.json) for full machine-readable metrics and [`eval_reports/`](eval_reports/) for per-model sample outputs.

| Task | Stock `Qwen/Qwen3-4B` | `vyutpatti-tangut-4b-sft` | `vyutpatti-tangut-4b-rlvr` |
| --- | ---: | ---: | ---: |
| `phonology_wenhai` (`GX2024.11` & *Wenhai*) | 0.00% | **84.67%** | 82.33% |
| `translation` (Tangut→Zh/En) | 3.92% | 55.38% | **55.68%** |
| `leipzig_gloss` (Zero-Lexicon) | 0.00% | **43.05%** | **43.05%** |
| `ud_parse` (CoNLL-U) | 0.00% | 24.09% | **24.43%** |
| `cloze_restore` (Manuscript `□`) | 6.00% | **12.33%** | **12.33%** |
| **5-Task Macro Average** | **1.98%** | **43.90% (22.2×)** | **43.57% (22.0×)** |
| **Eval Wall-Clock Time (150 items)** | 3,062.7 s | **1,663.6 s (1.84×)** | **1,665.8 s (1.84×)** |

## Ethical & Copyright Hygiene
- **Strictly Open-Safe**: Excludes all copyrighted modern Tangut monographs, textbooks, and commercial dictionaries.
- **Philological Limitations**: Outputs remain scholarly assistance drafts. Rare Buddhist technical terminology, damaged lacunae (`□`), and disputed functional morphemes require expert philological verification.
