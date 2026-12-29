# Model Card — `Vyutpatti-Tangut-4B`

## Model Summary
`Vyutpatti-Tangut-4B` is a **100% Open-Safe (Apache-2.0)** Tangut-native language model family built by expanding `Qwen/Qwen3-4B` with **+6,176 atomic Unicode Tangut characters** (`U+17000–U+187FF`, `U+18D00–U+18D7F`, `U+16FE0`) and training across four stages on **NVIDIA A100** GPUs. All flagship releases are pinned in the **[Vyutpatti Tangut Philology Suite Collection](https://huggingface.co/collections/XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f)**:

### Flagship Checkpoints
- **`vyutpatti-tangut-4b-sft-v3.1`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1)): **Recommended checkpoint.** 1-epoch incremental SFT of `sft-v3` on NVIDIA A100-SXM4-40GB (`unfreeze_embed = True`, `MAX_LEN = 1536`, `sft_eval_loss = 0.2155`) adding 115 Buddhist paragraphs, legacy Leipzig prompt normalization, catalog-ID-free cloze targets and a 780-sentence Few-Shot RAG bank. 80-item Buddhist running text: `54.22%` zero-shot (unchanged vs `v3.0`'s `54.49%`) / `58.25%` with Few-Shot RAG (`0.00%` fabrication); `98.25%` on 40 hallucination probes (same as `v3.0`); `Tangut-Bench` `42.02%` RAG (`leipzig_gloss` back to `39.83%` after prompt-format fix, still below `v1.2`'s `49.53%`); *Leilin* V4 `100%` 1:1 alignment after deterministic `\glb` repair (30 clauses).
- **`vyutpatti-tangut-4b-rlvr-v3.1`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1)): 1-epoch GRPO variant (`grpo_loss = 0.003`, 204 prompts). **No measurable improvement over `sft-v3.1`** (all gaps within noise); published for reproducibility.
- **`vyutpatti-tangut-8b-sft`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft)) & **`vyutpatti-tangut-8b-rlvr`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-rlvr)): **Experimental, under-trained.** First scale-up to `Qwen/Qwen3-8B` + 6,176 Tangut tokens (untied `embed_tokens` & `lm_head` unfrozen via `paged_adamw_8bit`; 3-epoch CPT ~2.0M tokens/epoch, `loss = 1.0739` → 2-epoch SFT, `eval_loss = 0.2945` → GRPO with no measurable gain). **Weaker than the 4B line on almost every suite** (`Tangut-Bench` `32.42%` vs `42.02%`, `phonology_wenhai` `34.33%` vs `80.67%`, hallucination probes `95.75%` vs `98.25%`, Buddhist RAG `54.40%` vs `58.25%`).
- **`vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit)): **Apple Silicon 4-bit MLX Quantization (`2.3 GB`, `4.501 bits/weight`)** of `rlvr-v3` for offline Mac inference (`~3.6 s`/query).
- **`vyutpatti-tangut-4b-rlvr-v3`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3)): **v3.0 Flagship (RAG-Grounded · Anti-Hallucination · Buddhist-Enhanced · A100 Unfreezed-Embed CPT + SFT + 7-Verifier GRPO)** — refreshed Stage 1 CPT (`cpt_train_loss = 0.6753`, `49.3%` Buddhist Tangut chars — `3.35×` v2.0) + unified dual-mode RAG/zero-shot SFT (`10,337` train / `327` valid, `unfreeze_embed = True`, `MAX_LEN = 1024`, `sft_eval_loss = 0.2980`) + 7-verifier GRPO (`300` prompts × 4 rollouts, `grpo_loss = 0.0017`) on **NVIDIA A100-SXM4-40GB**. Slashes 40-item hallucination/fabrication rate from **`70.00% → 2.50%` (`-67.50 pts`)**, eliminates fake `U+1792D` catalog-ID fabrication (**`47.50% → 0.00%`**), achieves **`98.25%`** anti-hallucination score (**`100.0%`** calibrated abstention), lifts held-out **Buddhist Lexicon v2.3 (`52.65% → 61.28%`, `+8.63 pts`)**, **Verb Morphology (`58.53% → 61.25%`, `+2.72 pts`)**, and 80-item multi-genre **Buddhist Running-Text (`52.01% → 54.11%`, `0.00%` RAG fabrication)**.
- **`vyutpatti-tangut-4b-sft-v3`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3)): **v3.0 Unified RAG-Grounded & Buddhist-Enhanced SFT Checkpoint** (`unfreeze_embed = True`, `sft_eval_loss = 0.2980`). Achieves highest 80-item zero-shot multi-genre Buddhist running-text score (**`54.49%`**, `+2.48 pts` vs `v2.0`), highest held-out Buddhist Lexicon v2.3 (**`61.63%`**, `+8.98 pts`), `61.25%` Verb Morphology (`61.44%` macro), and **`96.50%`** anti-hallucination score (`0.00%` `U+1792D`, `100.0%` calibrated abstention).
- **`vyutpatti-tangut-4b-rlvr-v2`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v2)): **v2.0 Unified V4 Edition (V4 Leipzig + Verbinator + Buddhist Lexicon + Modern-ZH + 6-Verifier GRPO)** — retrained cleanly from pre-drift `vyutpatti-tangut-4b-sft` across **19,356** Open-Safe multi-task SFT examples (`sft_eval_loss = 0.3076`) + 6-verifier GRPO (`grpo_loss = -0.008`), reaching **`43.73%`** legacy `Tangut-Bench` (`80.67%` phonology, `55.49%` translation), `97.50%` V4 compliance, `58.53%` Verb Morphology, and `52.65%` Buddhist Lexicon.
- **`vyutpatti-tangut-4b-sft-v2`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v2)): **v2.0 Unified Multi-Task SFT Checkpoint** (`19,356` train / `704` valid across 12 tasks). Reaches the highest held-out V4 *Leilin* exact 1:1 alignment (**`96.67%`**, `+10.00 pts` over `v1.4`) and mean V4 RLVR score (**`92.21%`**, `+16.78 pts`), with `42.84%` `Tangut-Bench` (`80.67%` phonology, `55.40%` translation) and `54.63%` Verb/Buddhist macro.
- **`vyutpatti-tangut-4b-base`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base)): Tangut-native continually pretrained base model (Stage 1 + Stage 2 CPT).
- **`vyutpatti-tangut-4b-sft`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft)): Original 7-task multi-task philological instruction-tuned model (Stage 3 SFT, `43.90%` legacy-bench macro score).
- **`vyutpatti-tangut-4b-rlvr`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr)): Original Stage 4 GRPO variant (`43.57%` macro, `55.68%` translation).
- **`vyutpatti-tangut-4b-sft-v1.4`** ([🤗 Hugging Face](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v1.4)): Modern-Chinese Tangut-syntax v1.4 edition (`0.0%` boilerplate, `0.0%` archaic prose, `42.36%` `Tangut-Bench`; superseded by `v2.0`).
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

## Benchmark Results (`v3.0` Anti-Hallucination & Buddhist Suites + `Tangut-Bench`)
See [`eval_reports/v3_0_summary.json`](eval_reports/v3_0_summary.json), [`eval_reports/v2_0_summary.json`](eval_reports/v2_0_summary.json), and [`eval_reports/tangut_bench_comparison.json`](eval_reports/tangut_bench_comparison.json) for full machine-readable metrics and [`eval_reports/`](eval_reports/) for per-model stratified sample outputs.

### Head-to-Head `v2.0` vs `v3.0` (Anti-Hallucination, Buddhist Running-Text & Lexicon Suites · NVIDIA A100-40GB)
| Benchmark / Metric | `rlvr-v2` (v2.0) | `sft-v3` (v3.0 SFT) | **`rlvr-v3` (v3.0 Flagship)** |
| --- | ---: | ---: | ---: |
| **40-Item Anti-Hallucination Score ↑** | 25.13% | 96.50% | **98.25% (+73.12 pts)** |
| **Hallucination / Fabrication Rate ↓** | 70.00% | 5.00% | **2.50% (-67.50 pts)** |
| **Fake `U+1792D` Catalog-ID Rate ↓** | 47.50% | **0.00%** | **0.00% (-47.50 pts)** |
| **Calibrated Abstention Rate ↑** | 0.00% | **100.00%** | **100.00%** |
| **80-Item Multi-Genre Buddhist Running-Text (Zero-Shot)** | 52.01% | **54.49% (+2.48)** | 54.11% (`0.00%` RAG fabrication) |
| **60-Item Held-Out Buddhist Lexicon v2.3** | 52.65% | **61.63% (+8.98)** | 61.28% (+8.63) |
| **40-Item Held-Out Verb Morphology v3.2** | 58.53% | **61.25% (+2.72)** | **61.25% (+2.72)** |
| **Verb + Buddhist Macro Average** | 55.59% | **61.44% (+5.85)** | 61.27% (+5.68) |

### Legacy `Tangut-Bench` Historical Progression (150 Held-Out Zero-Leakage Items)

| Task | Stock `Qwen/Qwen3-4B` | `sft` (v1) | `rlvr` (v1) | `v1.4` (Modern-ZH) | **`sft-v2` (V4 Unified)** | **`rlvr-v2` (V4 + 6-Verifier GRPO)** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `phonology_wenhai` (`GX2024.11` & *Wenhai*) | 0.00% | **84.67%** | 82.33% | 72.00% | **80.67%** | **80.67%** |
| `translation` (Tangut→Zh/En) | 3.92% | 55.38% | **55.68%** | 54.54% | 55.40% | **55.49%** |
| `leipzig_gloss` (Legacy V3-Tokenized Bench*) | 0.00% | 43.05% | 43.05% | **43.34%** | 40.27%* | 40.28%* |
| `ud_parse` (CoNLL-U) | 0.00% | 24.09% | **24.43%** | 23.24% | 22.36% | **23.55%** |
| `cloze_restore` (Manuscript `□`) | 6.00% | 12.33% | 12.33% | **18.67%** | 15.50% | **18.67%** |
| **5-Task Macro Average** | **1.98%** | **43.90%** | 43.57% | 42.36% | 42.84% | **43.73% (+1.37 vs v1.4)** |
| **Held-Out V4 *Leilin* (30 · Legacy V3 Tags ↓ / V4 Compliance / 1:1 Align / V4 RLVR)** | — | — | — | 46.67% / 80.67% / 86.67% / 75.43% | **0.00% / 97.50% / 96.67% / 92.21%** | **0.00% / 97.50% / 93.33% / 89.43%** |
| **Held-Out Verb Morphology (40 verbs) & Buddhist Lexicon (60 terms)** | — | — | — | 41.92% / 48.40% (`45.16%`) | 57.11% / 52.15% (`54.63%`) | **58.53% / 52.65% (`55.59%`, +10.43)** |

*\*Note: `Tangut-Bench`'s legacy `leipzig_gloss` gold spans use un-attached V3 token boundaries, whereas `v2.0` attaches phrase-/clause-edge enclitics (`lhi²=ta¹` / `濕=TOP`) under V4; on the V4 *Leilin* held-out benchmark, `v2.0` cuts legacy V3 tags from `46.67% → 0.00%` and raises V4 RLVR score from `75.43% → 92.21%` (`sft-v2`) / `89.43%` (`rlvr-v2`).*

## Ablation Matrix & 14B Teacher Distillation
Full 6-run ablation results without vocabulary expansion (`3B r16` → `7B r64`) and verified 14B teacher distillation summaries (`339 / 800` public-domain sentences accepted at `0.9788` mean verifier score) are archived in [`eval_reports/ablation_matrix.md`](eval_reports/ablation_matrix.md) and [`eval_reports/distill_summary.json`](eval_reports/distill_summary.json):
- **Same-base control (`Qwen/Qwen3-4B`, `r=32`)**: Native `+6,176` vocabulary + CPT (`43.90%`) outperforms non-expanded SFT+distill (`25.50%`) by **`+18.40 pts`**.
- **Cross-scale comparison**: `Vyutpatti-Tangut-4B-SFT` (`43.90%`) outperforms non-expanded `Qwen2.5-7B-Instruct` (`r=64`, `27.44%`) by **`+16.46 pts`**.
- **Distillation gain**: Adding 339 verified 14B-distilled examples improves matched 3B `r=32` `Tangut-Bench` macro average (`22.92% → 23.78%`, `+0.86 pts`) and improves compact 4-bit MLX 3B glosser grammatical tag F1 (`+5.03 pts` in-domain, `+13.28 pts` out-of-domain, `val_loss = 0.654`).

## Known Limitations (v3.1 / 8B v1.0)
- Small automatically scored test sets (30–80 items, ≈6–7 per Buddhist genre), single greedy run; 1–2 point differences are noise.
- High scores on Chinese-origin sūtras partly reflect recall of the received Chinese canon; Tibetan-origin texts remain at roughly 35–50%.
- `cloze_restore` (`□`) is not learned (`12.33%` for every checkpoint; the model mostly copies a character already in the line); UD parsing ~22%.
- Anti-hallucination is reliable on trained-style probes, but compound prompts can still yield fabricated Tibetan/Sanskrit parallels; over-refusal is unmeasured.
- Few-Shot RAG neighbours may come from the same text as the test sentence, and the model can copy phrases or titles from retrieved examples.

## Ethical & Copyright Hygiene
- **Strictly Open-Safe**: Excludes all copyrighted modern Tangut monographs, textbooks, and commercial dictionaries.
- **Philological Limitations**: Outputs remain scholarly assistance drafts. Rare Buddhist technical terminology, damaged lacunae (`□`), and disputed functional morphemes require expert philological verification.
