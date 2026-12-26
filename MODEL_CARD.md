# Model Card — `Vyutpatti-Tangut-4B`

## Model Summary
`Vyutpatti-Tangut-4B` is a **100% Open-Safe (Apache-2.0)** Tangut-native language model family built by expanding `Qwen/Qwen3-4B` with **+6,176 atomic Unicode Tangut characters** (`U+17000–U+187FF`, `U+18D00–U+18D7F`, `U+16FE0`) and training across four stages on **NVIDIA A100** GPUs. All flagship releases are pinned in the **[Vyutpatti Tangut Philology Suite Collection](https://huggingface.co/collections/XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f)**:

### Flagship Checkpoints
- **`vyutpatti-tangut-4b-base`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base)): Tangut-native continually pretrained base model (Stage 1 + Stage 2 CPT).
- **`vyutpatti-tangut-4b-sft`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft)): 7-task multi-task philological instruction-tuned model (Stage 3 SFT, highest 5-task macro score `43.90%`).
- **`vyutpatti-tangut-4b-rlvr`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr)): Verifiable philological reinforcement learning variant trained with GRPO over 4 deterministic verifiers (Stage 4 RLVR, highest parallel translation `55.68%`).
- **`vyutpatti-tangut-4b-sft-v1.4`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v1.4)): **Latest Modern-Chinese Tangut-Syntax Edition**, retrained cleanly from `v1.2` on **NVIDIA A100-SXM4-80GB (BF16)** (`5,193` train / `206` valid, LoRA `r=32`, 2 epochs; `sft_train_loss = 0.3176`, `sft_eval_loss = 0.3259`, `26.9 min`) to translate Tangut into **clear, fluent, accurate Modern Chinese faithful to Tangut syntax** (preserving Buddhist terminology and proper nouns while eliminating pseudo-classical/archaic prose and legacy `逐字釋讀` boilerplate). Achieves **`0.0%`** boilerplate, **`0.0%`** archaic style, **`100%`** valid gloss format, and **`93.33%`** exact 1:1 alignment on held-out *Leilin* lines, while lifting `Tangut-Bench` Macro Average to **`42.36%`** (`+0.32 pts` over v1.3, Translation **`54.54%`**, Leipzig Glossing **`43.34%`**).
- **`vyutpatti-tangut-vlm-ocr-3b` (v2)** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-vlm-ocr-3b)): Companion 3B Tangut manuscript Tier-2 VLM OCR model (`Qwen2.5-VL-3B-Instruct`, `v1` synthetic pre-adaptation → `v2` real Khara-Khoto `Tang. 2892 / 2546 / 5116` manuscript adaptation on **NVIDIA L4 24 GB BF16**, `LoRA r=32`, 2 epochs, `2,276` samples; [`eval_reports/tangut_vlm_ocr_3b_v2_eval.json`](eval_reports/tangut_vlm_ocr_3b_v2_eval.json)). Cuts overall held-out CER from **`0.9979 → 0.3659` (`-63.20 pts`)**, lifting real Khara-Khoto direct manuscript OCR from **`0.00% → 55.75%`** char accuracy (`CER 1.7534 → 0.4425`) and real manuscript proofreading from **`76.09% → 81.62%`** (`2.0×` exact line match, `6.67% → 13.33%`).
- **`vyutpatti-tangut-ocr` (v3.0)** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr) · [GitHub](https://github.com/LeonieGUO/vyutpatti-tangut-ocr)): Companion clean-room pure-CPU INT8 ONNX OCR suite (`~64.5 MB` total).

### Archival Intermediate SFT Checkpoints (Preserved Publicly for Reproducibility)
- **`vyutpatti-tangut-4b-sft-v1.1-collation`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v1.1-collation)): Continual philological collation update trained on NVIDIA L4 (24 GB, BF16) with the 42-stanza 4-language *Mahāsahasrapramardanī Ratnagāthā* edition (`GX2024.11` + Yue Ji standard), achieving new best **UD CoNLL-U Syntax (`25.64%`, `+1.55 pts`)**.
- **`vyutpatti-tangut-4b-sft-v1.2`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v1.2)): Continual multi-witness Khara-Khoto (`Tang. 2892 / 2546 / 5116`) trilingual collation update trained on NVIDIA A100-SXM4-80GB (BF16) starting from `v1.1-collation`, reaching all-time highs on **Zero-Lexicon Leipzig Glossing (`49.53%`, `+6.48 pts`)** and **Manuscript Cloze Restoration (`18.67%`, `+6.34 pts`)** with `43.14%` 5-task macro average.
- **`vyutpatti-tangut-4b-sft-v1.3`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v1.3)): Continual clean-*Leilin* update trained on NVIDIA L4 (24 GB, BF16) starting from `v1.2` (`2,835` clean *Leilin* + `1,400` open replay; `sft_eval_loss = 0.2518`), driving held-out *Leilin* boilerplate rate from **`84.1% → 0.0%`** and setting a new high on **Manuscript Cloze Restoration (`20.83%`)** (superseded by `v1.4`).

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

| Task | Stock `Qwen/Qwen3-4B` | `vyutpatti-tangut-4b-sft` | `vyutpatti-tangut-4b-rlvr` | `v1.1-collation` | `v1.2` | `v1.3` | **`v1.4` (Modern-ZH)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `phonology_wenhai` (`GX2024.11` & *Wenhai*) | 0.00% | **84.67%** | 82.33% | 75.33% | 70.00% | 72.00% | 72.00% |
| `translation` (Tangut→Zh/En) | 3.92% | 55.38% | **55.68%** | 52.44% | 52.49% | 50.84% | **54.54%** |
| `leipzig_gloss` (Zero-Lexicon) | 0.00% | 43.05% | 43.05% | 47.07% | **49.53%** | 42.70% | 43.34% |
| `ud_parse` (CoNLL-U) | 0.00% | 24.09% | 24.43% | **25.64%** | 25.00% | 23.84% | 23.24% |
| `cloze_restore` (Manuscript `□`) | 6.00% | 12.33% | 12.33% | 10.50% | 18.67% | **20.83%** | 18.67% |
| **5-Task Macro Average** | **1.98%** | **43.90% (22.2×)** | 43.57% (22.0×) | 42.20% (21.3×) | 43.14% (21.8×) | 42.04% (21.2×) | **42.36% (21.4×)** |
| **Held-Out *Leilin* (30 · Boilerplate / Archaic / 1:1 Align)** | — | — | — | — | 84.1% / — / 90.7% | 0.0% / 53.7%* / 93.33% | **0.0% / 0.0% / 93.33%** |

## Ablation Matrix & 14B Teacher Distillation
Full 6-run ablation results without vocabulary expansion (`3B r16` → `7B r64`) and verified 14B teacher distillation summaries (`339 / 800` public-domain sentences accepted at `0.9788` mean verifier score) are archived in [`eval_reports/ablation_matrix.md`](eval_reports/ablation_matrix.md) and [`eval_reports/distill_summary.json`](eval_reports/distill_summary.json):
- **Same-base control (`Qwen/Qwen3-4B`, `r=32`)**: Native `+6,176` vocabulary + CPT (`43.90%`) outperforms non-expanded SFT+distill (`25.50%`) by **`+18.40 pts`**.
- **Cross-scale comparison**: `Vyutpatti-Tangut-4B-SFT` (`43.90%`) outperforms non-expanded `Qwen2.5-7B-Instruct` (`r=64`, `27.44%`) by **`+16.46 pts`**.
- **Distillation gain**: Adding 339 verified 14B-distilled examples improves matched 3B `r=32` `Tangut-Bench` macro average (`22.92% → 23.78%`, `+0.86 pts`) and improves compact 4-bit MLX 3B glosser grammatical tag F1 (`+5.03 pts` in-domain, `+13.28 pts` out-of-domain, `val_loss = 0.654`).

## Ethical & Copyright Hygiene
- **Strictly Open-Safe**: Excludes all copyrighted modern Tangut monographs, textbooks, and commercial dictionaries.
- **Philological Limitations**: Outputs remain scholarly assistance drafts. Rare Buddhist technical terminology, damaged lacunae (`□`), and disputed functional morphemes require expert philological verification.
