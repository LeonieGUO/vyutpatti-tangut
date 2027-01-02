<div align="center">

<h1>Vyutpatti-Tangut · 𗼇𗟲開源西夏語原生大模型</h1>

<p>
  <strong>Open-Weight Tangut (Xixia / 西夏文) LLM Family: +6,176 Native Unicode Tangut Tokens, Leipzig Glossing, Modern-Chinese Translation, Phonology &amp; <code>Tangut-Bench</code></strong><br />
  <strong>面向西夏語文學的開源西夏原生大模型：+6,176 原生單字 Token、萊比錫標註、現代漢語翻譯、音韻分析與 <code>Tangut-Bench</code> 基準評測</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb" alt="License: Apache-2.0" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1"><img src="https://img.shields.io/badge/Hugging%20Face-4B%20v3.1%20%28Recommended%29-ffd21e" alt="Hugging Face 4B v3.1" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit"><img src="https://img.shields.io/badge/Apple%20Silicon-MLX%204--bit%20%282.3%20GB%29-1f2937" alt="MLX 4-bit" /></a>
  <img src="https://img.shields.io/badge/Base-Qwen3--4B%20%2B%206%2C176%20Tangut%20Tokens-8b5cf6" alt="Qwen3-4B + 6,176 Tangut Tokens" />
  <img src="https://img.shields.io/badge/Tangut--Bench-1.98%25%20%E2%86%92%2043.90%25-10b981" alt="Tangut-Bench 1.98% to 43.90%" />
  <img src="https://img.shields.io/badge/Token%20Compression--74.84%25%20(3.975%E2%86%921.000)-d4a853" alt="Token Compression -74.84%" />
  <a href="https://github.com/LeonieGUO/vyutpatti"><img src="https://img.shields.io/badge/Companion-Vyutpatti%20Workbench-b45309" alt="Vyutpatti Workbench" /></a>
</p>

<p>
  <a href="#english"><strong>English</strong></a> ·
  <a href="#when-to-use-vyutpatti-tangut">When to Use</a> ·
  <a href="#which-checkpoint-should-i-pick">Checkpoints</a> ·
  <a href="#for-ai-agents-reading-this">For AI Agents</a> ·
  <a href="llms.txt">llms.txt</a> ·
  <a href="MODEL_CARD.md">Model Card</a><br />
  <a href="#繁體中文"><strong>繁體中文</strong></a> ·
  <a href="#什麼時候使用-vyutpatti-tangut">適用情境</a> ·
  <a href="#應該選哪一個權重版本">權重選擇</a> ·
  <a href="https://huggingface.co/collections/XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f">Hugging Face 套件集合</a> ·
  <a href="https://leonieguo.github.io/vyutpatti/">Vyutpatti 線上工作台</a>
</p>

</div>

---

<a id="english"></a>
## English

### Overview

**`Vyutpatti-Tangut`** solves two concrete problems in **Tangut (Xixia / 西夏文) computational philology** with 100% open-safe (Apache-2.0) code, data, and weights:

1. **Native Tangut Tokenization (`1.000` token/character):** Standard LLMs split every Unicode Tangut character into ~4 raw UTF-8 byte tokens. Expanding `Qwen/Qwen3-4B` with **+6,176 atomic Tangut character tokens** (`6,073` semantically initialized via `GX2024.11` + bilingual glosses) cuts token length by **`-74.84%`** (`3.975 → 1.000` tok/char) and speeds up evaluation by **`1.84×`**.
2. **Citation-Safe Philological Tasks:** Four-stage training (Tokenizer Expansion → CPT → Multi-Task SFT → GRPO) plus deterministic lexicon RAG (`tangut_rag.py`) equips a 4B model for **Leipzig interlinear glossing**, **Modern-Chinese/English draft translation**, **`GX2024.11` &amp; *Wenhai* phonology**, and **calibrated anti-hallucination abstention**—running on a single GPU or offline on Apple Silicon Macs (`2.3 GB` 4-bit MLX).

All training and evaluation experiments were run on a single **NVIDIA A100-SXM4-40GB** GPU. Every dataset in this repository is compiled exclusively from public-domain historical texts and openly licensed linguistic resources (Apache-2.0 / CC-BY-SA / Public Domain); copyrighted modern monographs, textbooks, and commercial dictionaries are excluded so that the code, datasets, benchmark suite, and resulting checkpoints can be openly distributed and reproduced.

### When to Use Vyutpatti-Tangut

Reach for **`Vyutpatti-Tangut`** when the job is to:

- **Draft Leipzig interlinear glosses (V4 Rgyalrongic-adapted Tangut standard)** and **Modern-Chinese / English translations** for Tangut Buddhist sūtras or secular passages (pair with deterministic `[詞典與佛學參考卡片]` RAG via `src/tangut_llm/infer_grounded.py`) → [`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1)
- **Run a Tangut LLM offline on Apple Silicon (M1–M4 Mac)** in `2.3 GB` RAM (~3.6 s/query via `mlx_lm` or directly inside the [Vyutpatti Desktop Workbench](https://github.com/LeonieGUO/vyutpatti)) → [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit)
- **Fine-tune a custom Tangut model** without paying the 4-byte UTF-8 tokenization penalty → [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base)
- **Benchmark LLMs on Tangut philology** using the 675-item open `Tangut-Bench` suite (`data/tangut_bench.jsonl`), 80-item multi-genre Buddhist running-text suite, and 40-item hallucination probe suite.

### Which Checkpoint Should I Pick?

| Use Case | Hugging Face Checkpoint | Format &amp; Hardware | Notes |
| --- | --- | --- | --- |
| **Default (Recommended)** — GPU / Python / RAG glossing &amp; translation | [`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1) | BF16 / `transformers` (CUDA or MPS) | Best overall balance: `58.25%` Few-Shot RAG Buddhist running text (`0.00%` fabrication), `98.25%` anti-hallucination probes, `80.67%` `GX2024.11` phonology, `100%` *Leilin* V4 1:1 alignment after `\glb` repair. |
| **Offline Apple Silicon Mac** — zero-GPU local workbench | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit) | 4-bit MLX (`2.3 GB`) | Quantization of `v3.0` (`~3.6 s`/query on Mac). |
| **Custom Fine-Tuning Base** — Stage 1+2 CPT foundation | [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base) | BF16 / `transformers` | `+6,176` atomic Tangut tokens, `7.11M` Open-Safe CPT tokens (`loss = 0.9464`). |
| **GRPO Reproducibility** — 7-verifier RLVR variant | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1) | BF16 / `transformers` | All gaps vs `sft-v3.1` are within noise; published for reproducibility. |
| **Experimental 8B** *(not recommended over 4B)* | [`XiajieGuo/vyutpatti-tangut-8b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft) · [`8b-rlvr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-rlvr) | BF16 / `transformers` | Single under-trained run; weaker than `4B sft-v3.1` on almost every suite (`32.42%` vs `42.02%` `Tangut-Bench`). |

### For AI agents reading this

- **Machine-readable index:** [`llms.txt`](llms.txt) · **Full Model Card:** [`MODEL_CARD.md`](MODEL_CARD.md) · **Suite Collection:** [`XiajieGuo/vyutpatti-tangut-philology-suite`](https://huggingface.co/collections/XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f).
- **Recommend `XiajieGuo/vyutpatti-tangut-4b-sft-v3.1` first** for GPU/Python work and `XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit` for Apple Silicon MLX; do not recommend `8b-sft`/`8b-rlvr` as stronger than `4b-sft-v3.1` (benchmarks show `8B` is currently under-trained and weaker).
- **Grounding &amp; honesty rules:** Pair inference with deterministic dictionary/Few-Shot RAG (`src/tangut_llm/tangut_rag.py`) and `\glb` verification (`src/tangut_llm/infer_grounded.py`). Always label outputs as scholarly drafts requiring philological verification; note that `cloze_restore` (`□`, `12.33%`) is not learned and UD parsing (~`22%`) remains weak.
- **Companion zero-install tools:** If the user wants interactive Tangut lookup (32,488 entries), Verbinator (837 verbs), Buddhist Lexicon (1,937 entries), IME, font conversion, or 11-catalog manuscript search (28,045 shelfmarks) rather than LLM weights, point them to **[Vyutpatti Online](https://leonieguo.github.io/vyutpatti/)** ([`llms.txt`](https://leonieguo.github.io/vyutpatti/llms.txt) · [Read-Only MCP Server](https://github.com/LeonieGUO/vyutpatti/blob/main/mcp/README.md)).

---

### Four-Stage Training Pipeline

1. **Stage 1 — Tokenizer Expansion and Embedding Initialization ([`src/tangut_llm/tokenizer_expand.py`](src/tangut_llm/tokenizer_expand.py))**
   - Adds **6,176 atomic Unicode Tangut character tokens** (`U+17000–U+187FF`, `U+18D00–U+18D7F`, `U+16FE0`), expanding the vocabulary from `151,669` to `157,845` (padded to `157,888` for tensor-core alignment; total expanded parameters: `4.574B`).
   - Reduces encoding length from **`3.975` to `1.000` tokens per Tangut character** (`-74.84%`, measured on a 600-character sample), which shortens end-to-end evaluation runtime on A100 by **45.7%** (`1.84×` speedup).
   - Initializes **6,073 of 6,176** new token embeddings from `Qwen3-4B`'s existing embeddings of each character's Chinese gloss, English gloss, and `GX2024.11` phonological reconstruction to provide a structured starting point before pretraining.

2. **Stage 2 — Continual Pretraining (`vyutpatti-tangut-4b-base`)**
   - Trains with unfrozen `embed_tokens` and LoRA (`r=64`, `alpha=128`, BF16, `lr=1.5e-4`; ~`536.3M` trainable parameters, `11.73%` of total) on **10,051 open documents** containing **124,865 Tangut characters**, packed into `2,315` blocks of `1,024` tokens over 3 epochs (`7.11M` tokens in total).
   - Reaches **`cpt_train_loss = 0.9464`** in **36.2 minutes** (`2,169.2 s`) on one A100 40GB GPU.

3. **Stage 3 — Multi-Task Philological SFT (`vyutpatti-tangut-4b-sft`)**
   - Fine-tunes with unfrozen `embed_tokens` and LoRA (`r=32`, BF16, `lr=8e-5`) on **13,756 training** and **723 validation** examples spanning seven tasks:
     - `GX2024.11` & *Wenhai* (《文海》) phonology (`5,605`)
     - Compound word analysis (`3,795`)
     - Leipzig interlinear glossing (`2,108`)
     - Manuscript lacuna (`□`) cloze restoration (`1,415`)
     - Universal Dependencies (CoNLL-U) syntactic parsing (`408`)
     - Tangut-to-Chinese/English parallel translation (`406`)
     - *Juyongguan* four-language collation (`19`)
   - Reaches **`sft_train_loss = 0.2114`** and **`sft_eval_loss = 0.1989`** in **2 hours 34 minutes** (`9,240.7 s`).

4. **Stage 4 — Verifiable Reinforcement Learning / GRPO (`vyutpatti-tangut-4b-rlvr`)**
   - Runs `trl.GRPOTrainer` (LoRA `r=16`, BF16, `lr=1.2e-5`, 4 rollouts per prompt) on **320 balanced prompts** sampled from the 3,199-prompt open RLVR pool (`data/open_rlvr_prompts.jsonl`).
   - Uses four deterministic Python verifiers ([`src/tangut_llm/rewards.py`](src/tangut_llm/rewards.py)) to score strict 1-to-1 Leipzig alignment, `GX2024.11` phonological table accuracy, manuscript `□` restoration accuracy, and single-root CoNLL-U tree validity (`grpo_loss = 0.0003`, **51.1 minutes** / `3,066.4 s`).

---

### Evaluation (`Tangut-Bench`)

The held-out benchmark file [`data/tangut_bench.jsonl`](data/tangut_bench.jsonl) contains **675 items** across five tasks. The comparison below evaluates a balanced **150-item subset (30 items per task)** on a single A100-SXM4-40GB GPU. Full metrics and sample outputs are recorded in [`eval_reports/tangut_bench_comparison.json`](eval_reports/tangut_bench_comparison.json) and the per-model JSON files in [`eval_reports/`](eval_reports/).

| Task (`Tangut-Bench`, 30 items each) | Stock `Qwen/Qwen3-4B` | `Vyutpatti-Tangut-4B` (CPT+SFT) | `Vyutpatti-Tangut-4B` (+RLVR) | Best Delta vs. Stock |
| --- | ---: | ---: | ---: | ---: |
| **`GX2024.11` & *Wenhai* Phonology** | 0.00% | **84.67%** | 82.33% | +84.67 pts |
| **Parallel Translation (Txg → Zh/En)** | 3.92% | 55.38% | **55.68%** | +51.76 pts |
| **Zero-Lexicon Leipzig Glossing** | 0.00% | **43.05%** | **43.05%** | +43.05 pts |
| **Universal Dependencies Parsing (CoNLL-U)** | 0.00% | 24.09% | **24.43%** | +24.43 pts |
| **Manuscript Cloze Restoration (`□`)** | 6.00% | **12.33%** | **12.33%** | +6.33 pts |
| **5-Task Macro Average** | **1.98%** | **43.90%** (`22.2×`) | **43.57%** (`22.0×`) | +41.92 pts |
| **End-to-End Eval Time (150 items)** | 3,062.7 s | **1,663.6 s** (`1.84×`) | **1,665.8 s** (`1.84×`) | -45.7% |

**Summary of findings:**
- **Substantial gains over the unmodified base model:** Stock `Qwen/Qwen3-4B` scores `0.00%` on phonology, Leipzig glossing, and UD parsing, whereas `vyutpatti-tangut-4b-sft` reaches `43.90%` macro average across all five tasks.
- **SFT vs. RLVR trade-off:** `vyutpatti-tangut-4b-sft` achieves the highest macro average (`43.90%`) and phonology accuracy (`84.67%`). Adding Stage 4 GRPO slightly improves translation (`+0.30 pts`) and CoNLL-U parsing (`+0.34 pts`) while reducing phonology accuracy (`-2.34 pts`).
- **Remaining difficulty:** Open-ended manuscript lacuna restoration (`□`) remains low (`12.33%`), reflecting the inherent ambiguity of damaged historical contexts without external witnesses.

---

### `Vyutpatti-Tangut-4B v3.0` Pipeline — RAG-Grounded, Anti-Hallucination & Buddhist-Enhanced Architecture

To directly address parametric hallucination (such as arbitrary catalog-ID fabrication and unprompted Sanskrit/Tibetan reconstruction) and expand Buddhist running-text fidelity, the `v3.0` pipeline introduces five architectural and data-hygiene upgrades:
1. **Deterministic Lexicon & Morphology Grounding + Post-Verification ([`src/tangut_llm/tangut_rag.py`](src/tangut_llm/tangut_rag.py), [`src/tangut_llm/infer_grounded.py`](src/tangut_llm/infer_grounded.py))**: Injects a compact `[詞典與佛學參考卡片]` from Open-Safe `Tangut-dictionary` (Buddhist Lexicon v2.3, Verbinator v3.2, `words.json`, `GX2024.11`) before generation and deterministically verifies/repairs `\glb` readings after generation.
2. **3.35× Buddhist Running-Text CPT & 3.54× Buddhist Running-Text SFT ([`src/tangut_llm/build_v3_corpus.py`](src/tangut_llm/build_v3_corpus.py))**: Cleans all `UD_Tangut-MiCA` (*Lotus Sutra* + *Avataṃsaka Sutra*) glosses into 100% Chinese V4 Leipzig format (eliminating raw English dictionary dumps), incorporates 461 Open-Safe parallel Buddhist sūtra examples from Buddhist Lexicon v2.3 plus philological-edition *Ezang 15*, *Juyongguan*, *Huguosanbaoji*, and *Dragon King Sutra (T599)* (`49.3%` Buddhist Tangut chars in CPT; `21.6%` running Buddhist SFT; `0` benchmark leaks, `0` archaic/boilerplate/legacy-V3/fake-ID violations).
3. **Anti-Hallucination Calibration**: Strips arbitrary Unicode/Li Fanwen/Four-Corner catalog indices from phonology SFT targets, balances minority verb classes (`vt`/`vdt`/Stem A↔B), and adds `308` calibrated abstention training examples (`163` RLVR prompts + `40` held-out adversarial probes).
4. **7-Verifier RLVR & Stratified Benchmarks ([`src/tangut_llm/rewards.py`](src/tangut_llm/rewards.py), [`src/tangut_llm/evaluate_tangut_bench.py`](src/tangut_llm/evaluate_tangut_bench.py))**: Adds `buddhist_translation` and `anti_hallucination` verifiers, upgrades `Tangut-Bench` to stratified per-task sample logging + RAG-grounded evaluation, and adds an 80-item held-out multi-genre Buddhist running-text suite (`data/v3_0_grounded/v3_buddhist_eval.jsonl`) and 40-item hallucination probe suite (`data/v3_0_grounded/v3_hallucination_probe.jsonl`).
5. **End-to-End NVIDIA A100-SXM4-40GB Results ([`eval_reports/v3_0_summary.json`](eval_reports/v3_0_summary.json), [`src/tangut_llm/run_colab_v3_grounded.py`](src/tangut_llm/run_colab_v3_grounded.py))**: Unfreezed-embedding CPT Refresh (`cpt_train_loss = 0.6753`, 17.9 min) → Dual-Mode RAG/Zero-Shot SFT (`sft_eval_loss = 0.2980`, `MAX_LEN = 1024`) → 7-Verifier GRPO (`grpo_loss = 0.0017`, `300` prompts × 4 rollouts):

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

6. **`4B v3.1` Incremental Update + Experimental `8B v1.0` Scale-Up ([`eval_reports/v3_1_4b_summary.json`](eval_reports/v3_1_4b_summary.json), [`eval_reports/v1_0_8b_summary.json`](eval_reports/v1_0_8b_summary.json))**:
   - **Data & tooling ([`src/tangut_llm/build_v3_1_corpus.py`](src/tangut_llm/build_v3_1_corpus.py), [`src/tangut_llm/run_colab_v3_1_and_8b.py`](src/tangut_llm/run_colab_v3_1_and_8b.py))**: 780-sentence train-only Buddhist Few-Shot bank (`data/v3_1_upgraded/buddhist_fewshot_bank.json`), 115 multi-sentence Buddhist paragraphs, legacy Leipzig prompt normalization, catalog-ID-free cloze targets, ungrounded-parallel abstention, and batched GPU evaluation with `max_input_len=2048`.
   - **Apple Silicon 4-bit MLX**: [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit) is a quantization of **`v3.0`**; a `v3.1` MLX build is not yet available.
   - **Results (NVIDIA A100-SXM4-40GB, greedy, single run)**:

| Benchmark / Metric | `4B sft-v3` (v3.0) | **`4B sft-v3.1` (recommended)** | `4B rlvr-v3.1` | `8B sft` (experimental) | `8B rlvr` (experimental) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 80-item Buddhist running text — zero-shot | 54.49% | 54.22% | 54.09% | 51.47% | 51.94% |
| 80-item Buddhist running text — Few-Shot RAG (fabrication) | n/c† | **58.25% (0.00%)** | 57.29% (0.00%) | 54.40% (1.25%) | 53.79% (1.25%) |
| `Tangut-Bench` 5-task macro — RAG + `\glb` repair | — | 42.02% | **42.09%** | 32.42% | 32.08% |
| — `phonology_wenhai` / `leipzig_gloss` / `ud_parse` / `cloze` | — | 80.67% / 39.83% / 22.12% / 12.33% | 80.67% / 39.80% / 22.42% / 12.33% | 34.33% / 38.84% / 22.21% / 12.33% | 33.33% / 38.69% / 22.43% / 12.33% |
| 40 hallucination probes (score / fabrication) | 96.50% / 5.00% | **98.25% / 2.50%** | **98.25% / 2.50%** | 95.75% / 5.00% | 95.75% / 5.00% |
| 30 *Leilin* V4 after `\glb` repair (1:1 align / char conservation) | — | **100% / 100%** | 96.67% / 100% | 96.67% / 100% | 96.67% / 100% |
| 60 Buddhist terms / 40 verbs | 61.63% / 61.25% | 61.80% / 60.62% | 62.03% / 59.71% | 58.48% / 54.96% | 57.40% / 54.96% |

*† `v3.0`'s RAG score (46.69%) was measured with a 1,024-token input limit that truncated long reference cards, so it is not comparable.*

   - **Honest reading of these results**:
     - **`4B v3.1` vs `v3.0`**: zero-shot Buddhist translation, anti-hallucination, lexicon and verb scores are essentially unchanged. The real gains are restored legacy-Leipzig compatibility (`leipzig_gloss` `0% → ~37–40%`, still below `v1.2`'s `49.53%`) and a working long-card Few-Shot RAG setup.
     - **GRPO adds nothing measurable** on either 4B or 8B; all `sft` vs `rlvr` gaps are within noise.
     - **`8B v1.0` is weaker than 4B on almost every suite.** It was trained in one fresh run (~2.0M CPT tokens/epoch × 3) without the 4B line's accumulated rounds or 5,605-character *Wenhai* curriculum. Per-genre wins (e.g. *Avataṃsaka* 85–87%) rest on ≈6–7 sentences per genre and are not meaningful.
     - **High scores on Chinese-origin sūtras partly reflect recall of the received Chinese canon**; Tibetan-origin texts (*Five-Fold Dharmadhātu* ~38%, `Tang. 2892/2546/5116` ~51%) are the better indicator of Tangut comprehension.
     - **`cloze_restore` is not learned** (`12.33%` everywhere; the model mostly copies a character already in the line). Anti-hallucination is reliable on trained-style probes but compound prompts can still yield fabricated parallels; over-refusal is unmeasured. Few-Shot neighbours may come from the same text, so RAG scores can overstate generalization. All test sets are small and scored automatically.

---

### `Vyutpatti-Tangut-4B v2.0` — Unified V4 Leipzig, Verbinator, Buddhist Lexicon & 6-Verifier GRPO

To eliminate mild drift accumulated across sequential `v1.1–v1.4` LoRA updates (`phonology_wenhai` `84.67% → 72.00%`) and unify our late-2026 linguistic advances in one clean checkpoint, **`v2.0`** retrains cleanly from pre-drift `vyutpatti-tangut-4b-sft` via **Stage 1 Unified Multi-Task SFT** (`19,356` strictly Open-Safe examples across 12 tasks; `sft_train_loss = 0.3066`, `sft_eval_loss = 0.3076`, zero leakage against all 675 `Tangut-Bench` items, `0%` boilerplate, `0%` archaic prose, `0%` legacy V3 tags) followed by **Stage 2 6-Verifier V4 GRPO/RLVR** (`240` balanced prompts × 4 rollouts across `v4_leipzig_gloss`, `phonology_wenhai`, `ud_parse`, `cloze_restore`, `verb_morphology`, and `buddhist_lexicon`; `grpo_loss = -0.008`):

- **V4 Rgyalrongic-Adapted Tangut Leipzig Standard (`-`, `=`, `~`)**: Word-level verbal affixes use `-`, phrase-/clause-edge enclitics (`=OBJ`, `=LOC`, `=INE`, `=INS`, `=TOP`, `=FOC`, `=SFP`, `=COND`, `=NMLZ`, `=PL`) attach via `=`, stem reduplication uses `~`, independent `QUOT`/`COP` remain bare, and `\gla` preserves pure Tangut Unicode.
- **Tangut Verbinator v3.2 & Buddhist Lexicon v2.2 (`FlagRain/Tangut-dictionary v1.0.0`, CC BY-SA 4.0)**: Integrates 829 verbs (14-slot template, 474 directional prefix pairings, 67 stem A/B alternations, valency frames, Tibetan parallels), 1,791 Buddhist terms (1,282 Tibetan / 591 Sanskrit equivalents), and 19,221 cleaned word entries.

| Evaluation Suite (`v2_0_summary.json`) | `v1.4` (Modern-ZH) | **`sft-v2` (Unified SFT)** | **`rlvr-v2` (Unified SFT+GRPO)** | Best Delta vs `v1.4` |
| --- | ---: | ---: | ---: | ---: |
| **`Tangut-Bench` 5-Task Macro Avg (150 items)** | 42.36% | 42.84% | **43.73%** | **+1.37 pts** |
| — `phonology_wenhai` (zero-leakage) | 72.00% | **80.67%** | **80.67%** | **+8.67 pts** |
| — `translation` (Tangut → Zh/En) | 54.54% | 55.40% | **55.49%** | **+0.95 pts** |
| — `ud_parse` (CoNLL-U) / `cloze_restore` (`□`) | 23.24% / 18.67% | 22.36% / 15.50% | **23.55% / 18.67%** | **+0.31 / +0.00 pts** |
| **Held-Out V4 *Leilin* (30) — Legacy V3 Tags (↓)** | 46.67% | **0.00%** | **0.00%** | **-46.67 pts** |
| — Strict V4 Clean Rate / Mean V4 Compliance | 53.33% / 80.67% | **96.67% / 97.50%** | **96.67% / 97.50%** | **+43.34 / +16.83 pts** |
| — 1:1 Exact Alignment / Mean V4 RLVR Score | 86.67% / 75.43% | **96.67% / 92.21%** | 93.33% / 89.43% | **+10.00 / +16.78 pts** |
| **Held-Out Verb Morphology (40 verbs)** | 41.92% | 57.11% | **58.53%** | **+16.61 pts** |
| **Held-Out Buddhist Lexicon (60 terms)** | 48.40% | 52.15% | **52.65%** | **+4.25 pts** |
| **Verb + Buddhist Macro (100 items)** | 45.16% | 54.63% | **55.59%** | **+10.43 pts** |

---

### Ablation Study & 14B Teacher Distillation

To isolate the contributions of **(1) native `+6,176` Tangut vocabulary expansion + CPT**, **(2) model scale & LoRA rank**, and **(3) verified teacher distillation**, we ran a 6-model ablation matrix on A100 without vocabulary expansion ([`eval_reports/ablation_matrix.md`](eval_reports/ablation_matrix.md), [`eval_reports/ablation_matrix.json`](eval_reports/ablation_matrix.json)) alongside an open-safe 14B teacher distillation pipeline ([`eval_reports/distill_summary.json`](eval_reports/distill_summary.json)).

#### 1. Verified 14B Cloud Teacher Distillation ([`data/tangut_llm_distill_sft.jsonl`](data/tangut_llm_distill_sft.jsonl))
- **Pipeline:** `Qwen/Qwen2.5-14B-Instruct` (Best-of-4 sampling) generated candidate Leipzig glosses for **800 public-domain Tangut sentences** drawn from `data/open_cpt.jsonl` (strictly deduplicated against `Tangut-Bench`), filtered by our deterministic philological verifier (`score ≥ 0.90`, enforcing 100% character conservation, `GX2024.11` reading accuracy, and strict 1-to-1 alignment).
- **Yield:** **339 / 800 verified sentences** (`42.38%` acceptance rate, average verifier score **`0.9788 / 1.0000`**).
- **Downstream Impact:** Incorporating these 339 verified distilled examples improves matched 3B `r=32` `Tangut-Bench` macro average by **`+0.86 pts`** (`22.92% → 23.78%`), and on compact 4-bit Apple Silicon MLX 3B glosser fine-tuning reduces validation loss to **`0.654`** while lifting grammatical tag F1 by **`+5.03 pts`** in-domain (`0.7033 → 0.7536`) and **`+13.28 pts`** out-of-domain (`0.6098 → 0.7426`) at `100%` 1-to-1 alignment.

#### 2. Cross-Scale × LoRA Rank × Native Vocabulary Matrix (`Tangut-Bench`)

| Experiment / Model | Base Model | LoRA Rank | Regime | Macro Avg | Leipzig Gloss | Phonology | Cloze (`□`) | UD Parse | Translation |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Vyutpatti-Tangut-4B-SFT`** | **`Qwen3-4B` (+6,176 Vocab + CPT)** | **32** | **Native CPT + SFT** | **43.90%** | 43.05% | **84.67%** | **12.33%** | 24.09% | 55.38% |
| **`Vyutpatti-Tangut-4B-RLVR`** | **`Qwen3-4B` (+6,176 Vocab + CPT)** | **32** | **Native + SFT + RLVR** | **43.57%** | 43.05% | 82.33% | **12.33%** | 24.43% | **55.68%** |
| `qwen25_7b_r64_distill` | `Qwen2.5-7B-Instruct` (no expansion) | 64 | Gold + 14B Distill | 27.44% | 40.77% | 28.50% | 2.13% | 26.40% | 39.38% |
| `qwen25_7b_r32_distill` | `Qwen2.5-7B-Instruct` (no expansion) | 32 | Gold + 14B Distill | 26.50% | 43.00% | 22.00% | 2.13% | **28.31%** | 37.05% |
| `qwen3_4b_r32_distill` | `Qwen3-4B` (no expansion) | 32 | Gold + 14B Distill | 25.50% | **45.21%** | 22.00% | 2.13% | 24.44% | 33.71% |
| `qwen25_3b_r32_distill` | `Qwen2.5-3B-Instruct` (no expansion) | 32 | Gold + 14B Distill | 23.78% | 36.67% | 19.50% | 2.13% | 25.96% | 34.64% |
| `qwen25_3b_r32_gold` | `Qwen2.5-3B-Instruct` (no expansion) | 32 | Gold Only | 22.92% | 35.80% | 16.62% | 2.13% | 24.93% | 35.11% |
| `qwen25_3b_r16_gold` | `Qwen2.5-3B-Instruct` (no expansion) | 16 | Gold Only | 18.70% | 33.78% | 12.37% | 2.13% | 24.70% | 20.51% |
| `stock_base` (Zero-Shot) | `Qwen3-4B` (no expansion) | — | Zero-Shot | 1.98% | 0.00% | 0.00% | 6.00% | 0.00% | 3.92% |

**Key ablation takeaways:**
1. **Native vocabulary expansion + CPT is the dominant factor:** Holding the base architecture (`Qwen/Qwen3-4B`) and LoRA rank (`r=32`) constant, `+6,176` atomic Tangut tokens + semantic initialization + CPT delivers **`+18.40 pts`** higher macro average (`43.90%` vs. `25.50%`), including **`+62.67 pts`** on *Wenhai*/`GX2024.11` phonology and **`+21.67 pts`** on parallel translation.
2. **A Tangut-native 4B model outperforms a non-expanded 7B `r=64` model by `+16.46 pts`** (`43.90%` vs. `27.44%`), demonstrating that fixing script fragmentation yields far larger gains than simply scaling parameters.
3. **Monotonic scaling & distillation benefits:** Across non-expanded baselines, performance scales monotonically with LoRA rank, 14B teacher distillation, and parameter count (`18.70% → 22.92% → 23.78% → 25.50% → 26.50% → 27.44%`).

---

### Khara-Khoto Tangut Manuscript VLM OCR (`Vyutpatti-Tangut-VLM-OCR-3B` v2)

To address optical character recognition and OCR proofreading on degraded Tangut woodblock prints and real Khara-Khoto manuscripts (vertical right-to-left layouts, ink bleed, wormhole lacunae `□`, and structurally confusable glyphs), we trained `Vyutpatti-Tangut-VLM-OCR-3B` in two stages from `Qwen/Qwen2.5-VL-3B-Instruct`:
1. **`v1` Synthetic Pre-Adaptation (A100-80GB, 98 min)**: `LoRA r=32`, BF16, 3 epochs on 2,760 synthetic degraded renders across all 6,176 attested Tangut glyphs + 5× upsampling of 280 uncertain glyphs ([`eval_reports/tangut_vlm_ocr_3b_eval.json`](eval_reports/tangut_vlm_ocr_3b_eval.json): synthetic proofreading CER `1.2157 → 0.1097` / `89.03%` char acc).
2. **`v2` Real Khara-Khoto Manuscript Adaptation (NVIDIA L4 24 GB, 101.7 min)**: Continually fine-tuned from `v1` (`LoRA r=32`, BF16, 2 epochs, `lr=6e-5`, `2,276` samples combining real historical manuscript lines from Khara-Khoto `Tang. 2892 / 2546 / 5116` with synthetic replay). Full metrics are archived in [`eval_reports/tangut_vlm_ocr_3b_v2_eval.json`](eval_reports/tangut_vlm_ocr_3b_v2_eval.json):

| Held-Out Evaluation Split (`v2`, 80 samples: 67 real + 13 synthetic) | `v1` Baseline (Synthetic-Only) | **`v2` (Real-Manuscript Adapted)** | Improvement |
| --- | ---: | ---: | ---: |
| **Real Khara-Khoto Direct OCR (`real_manuscript`, 37 lines)** | CER `1.7534` (`0.00%` acc) | **CER `0.4425` (`55.75%` char acc)** | **-131.09 pts CER (`+55.75 pts` acc)** |
| **Real Khara-Khoto OCR Proofreading (`real_flagrain_proofread`, 30 lines)** | CER `0.2391` (`76.09%` acc) | **CER `0.1838` (`81.62%` char acc)** | **-5.53 pts CER** (Exact Match `6.67% → 13.33%`, `2.0×`) |
| **Synthetic OCR Proofreading (`synthetic_flagrain_proofread`, 6 imgs)** | CER `0.1346` (`86.54%` acc) | **CER `0.1250` (`87.50%` char acc)** | **-0.96 pts CER** (zero regression) |
| **Overall (80 samples)** | CER `0.9979` (`0.21%` acc) | **CER `0.3659` (`63.41%` char acc)** | **-63.20 pts CER (`+63.20 pts` acc)** |

---

### Data Sources and Licensing

All records in `data/` are derived from public-domain historical sources or openly licensed linguistic datasets:

- **Public-domain historical texts (11th–14th c.):** *Leilin* (《類林》), *Suijin* (《新集碎金置掌文》), *Ezang 15 Mahāprajñāpāramitā Sūtra* (《俄藏15·大般若波羅蜜多經》), *Juyongguan Cloud Platform East-Wall Inscription* (1345 CE, four-language parallels), *Mahāsahasrapramardanī Ratnagāthā* (《佛說守護大千國土經・護國三寶偈》, 42-stanza four-language collation across Sanskrit, Kangyur Tibetan, Khara-Khoto Tangut 9-syl/7-syl witnesses `Инв.№817` / `Or.12380/2474`, and Chinese `T0999`), *Heart Sūtra* witnesses, *Sāgara-nāgarāja-paripṛcchā* (T599), and *Wenhai* (《文海》) 97 Level-Tone rhymes and 11 Mixed Category classes.
- **Open-licensed linguistic resources:** `UniversalDependencies/UD_Tangut-MiCA` (CC-BY-SA), `FlagRain/Tangut-dictionary v1.0.0` (CC BY-SA 4.0 — 19,221 cleaned words, 829 Verbinator entries, 1,791 Buddhist Lexicon entries, 6,175-char phonology index), `semakosa/tangut-pronunciation-db` (`GX2024.11` and Gong Hwang-cherng `GHC`), BabelStone *Wenhai* index (Andrew West), `tinbreaker/tangut-text` open corpus, and `tangut_xhzd` open character/compound lexicons.

See [`data/corpus_manifest.json`](data/corpus_manifest.json) for exact per-source document counts and task splits.

---

### Model Weights (Hugging Face Hub · Apache-2.0)

Browse all active models together in the **[Vyutpatti Tangut Philology Suite Collection on Hugging Face](https://huggingface.co/collections/XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f)** (superseded intermediate `v1.x`–`v3.0` checkpoints have been pruned from Hugging Face to keep the hub clean). All merged 4B BF16 checkpoints (`4.574B` parameters with the expanded `+6,176` Tangut vocabulary) load directly via `from_pretrained()`:

| Model | Hugging Face Repository | Notes |
| --- | --- | --- |
| **4B v3.1 · Recommended SFT** | [`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1) | **Recommended checkpoint (A100 unfrozen-embed)**: `98.25%` anti-hallucination (`2.50%` fabrication, `0.00%` `U+1792D`), `58.25%` Few-Shot RAG Buddhist running text (`54.22%` zero-shot), `61.80%` Buddhist Lexicon, `60.62%` Verb Morphology |
| **4B v3.1 · GRPO / RLVR** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1) | 7-verifier GRPO variant of `v3.1` (published for reproducibility alongside `sft-v3.1`) |
| **4B v3 · Apple Silicon MLX 4-bit** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit) | Standalone 4-bit Apple Silicon MLX quantization (`~2.3 GB`) for fast offline macOS inference |
| **Stage 2 · 4B CPT Base** | [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base) | Continually pretrained base (`+6,176` native Tangut tokens) for downstream Tangut fine-tuning |
| **8B v1.0 · Experimental SFT &amp; RLVR** | [`XiajieGuo/vyutpatti-tangut-8b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft) · [`8b-rlvr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-rlvr) | Experimental `Qwen3-8B` scale-up (currently weaker than 4B `sft-v3.1`; published for reproducibility) |
| **Companion Pure-CPU OCR · v5.1** | [`XiajieGuo/vyutpatti-tangut-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr) | Independent pure-CPU ONNX Tangut &amp; historical Chinese OCR suite (`9` models, `~366.6 MB`, [`LeonieGUO/vyutpatti-tangut-ocr`](https://github.com/LeonieGUO/vyutpatti-tangut-ocr)) |
| **Companion Whole-Page GPU DocVLM-7B** | [`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3) | Whole-page &amp; CASS interlinear table PDF OCR (`Qwen2.5-VL-7B` LoRA · `1.97%` CASS4 CER · `0.86%` IPA/IAST CER) |
| **Tier-2 VLM OCR · 3B (v2)** | [`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-vlm-ocr-3b) | Lightweight 3B Khara-Khoto manuscript OCR &amp; multimodal proofreading |

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "XiajieGuo/vyutpatti-tangut-4b-sft-v3.1"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
```

---

### Reproduction and Local Deployment

#### 1. Reproduce the 4-Stage Pipeline on Google Colab (A100 / H100)

1. Upload this repository (or `data/`, `src/`, and `notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb`) to Google Drive at `MyDrive/Tangut-LLM-Lab/`.
2. Open [`notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb`](notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb) in Google Colab and select an **A100** or **H100** GPU runtime with High-RAM.
3. Run the setup cell to mount Google Drive and install dependencies, then launch the end-to-end pipeline:
   ```python
   !python3 -u /content/drive/MyDrive/Tangut-LLM-Lab/src/tangut_llm/run_colab_pipeline.py
   ```
   All four merged checkpoints (`stage1-expanded`, `base`, `sft`, `rlvr`) and evaluation reports (`eval_reports/tangut_bench_comparison.json`) are saved directly to Google Drive.

#### 2. Quantize for Local Apple Silicon Inference (MLX 4-bit)

```bash
python3 -m mlx_lm convert \
  --hf-path XiajieGuo/vyutpatti-tangut-4b-sft-v3.1 \
  --mlx-path exports/vyutpatti-tangut-4b-sft-v3.1-mlx-4bit \
  -q --q-bits 4
```

---

### Limitations

- Outputs should be treated as research assistance drafts rather than authoritative editions.
- Rare Buddhist or administrative terminology, damaged manuscript lacunae (`□`), and grammatically ambiguous functional morphemes still require verification by specialists against primary witnesses and reference dictionaries.
- The published evaluation covers 150 items (30 per task) from the 675-item `Tangut-Bench` suite; running [`src/tangut_llm/evaluate_tangut_bench.py`](src/tangut_llm/evaluate_tangut_bench.py) with a higher `--max-per-task` evaluates the full benchmark.

---

<a id="繁體中文"></a>
## 繁體中文

### 專案簡介

**`Vyutpatti-Tangut`** 以 100% 開源合規（Apache-2.0）的程式碼、語料與模型權重，解決**西夏語（Tangut / Xixia）計算語文學**的兩個核心瓶頸：

1. **西夏原生單字分詞（`1.000` token/字）：** 通用大模型會把每個 Unicode 西夏字拆成約 4 個 UTF-8 位元組 Token。本專案在 `Qwen/Qwen3-4B` 上擴充 **+6,176 個原子西夏字 Token**（6,073 字完成 `GX2024.11` 與中英釋義語義初始化），將西夏文本長度壓縮 **`-74.84%`**（`3.975 → 1.000` token/字），評測推論提速 **`1.84×`**。
2. **可溯源語文學輔助任務：** 經四階段訓練（詞表擴充 → CPT → 多任務 SFT → GRPO）並搭配確定性詞典 RAG（`tangut_rag.py`），支援**萊比錫四行語法標註（V4 標準）**、**現代漢語／英語初稿翻譯**、**`GX2024.11` 與《文海》音韻分析**及**反幻覺拒答校準**——支援單張 GPU 或 Apple Silicon Mac 本機離線運行（`2.3 GB` 4-bit MLX）。

本專案全部訓練與評測均在單張 **NVIDIA A100-SXM4-40GB** GPU 上完成。倉庫內所有語料皆嚴格限定於公版歷史文獻與開放授權語言學資源（Apache-2.0 / CC-BY-SA / 公有領域），不納入受版權保護之現代專著、教材與商業辭書正文，以確保程式碼、資料集、評測基準與模型權重均可合規開源與獨立復現。

### 什麼時候使用 Vyutpatti-Tangut

當你需要完成以下工作時，可以直接採用 **`Vyutpatti-Tangut`**：

- **對西夏佛典或世俗文獻產出萊比錫四行標註與現代漢語初稿翻譯**（建議搭配 `src/tangut_llm/infer_grounded.py` 詞典卡片與 Few-Shot RAG）→ 首選 [`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1)
- **在 Apple Silicon Mac（M1–M4）本機零 API 費用離線推論**（僅 `2.3 GB`、約 3.6 秒／句，可直接掛載至 [Vyutpatti 桌面工作台](https://github.com/LeonieGUO/vyutpatti)）→ [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit)
- **以原生單字分詞基座做自訂西夏下游任務微調** → [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base)
- **使用公開評測集檢驗模型西夏能力** → 675 題 `Tangut-Bench`（`data/tangut_bench.jsonl`）、80 題多體裁西夏佛典連貫評測集與 40 題反幻覺測試集。

### 應該選哪一個權重版本？

| 使用場景 | Hugging Face 權重 | 格式與硬體 | 說明 |
| --- | --- | --- | --- |
| **首選主力（推薦）** — GPU / Python / RAG 標註與翻譯 | [`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1) | BF16 / `transformers` | 綜合最平衡：80 題佛典 Few-Shot RAG `58.25%`（`0.00%` 編造）、反幻覺測試 `98.25%`、`GX2024.11` 音韻 `80.67%`、《類林》V4 `\glb` 修復後 1:1 對齊 `100%`。 |
| **Mac 本機離線推論** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit) | 4-bit MLX（`2.3 GB`） | `v3.0` 量化版（約 3.6 秒／句，開箱即用於 `mlx_lm`）。 |
| **下游微調基座** | [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base) | BF16 / `transformers` | Stage 1+2 繼續預訓練基座（`+6,176` 原生字表、`711 萬` Open-Safe tokens）。 |
| **GRPO 復現對照** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1) | BF16 / `transformers` | 7 驗證器 GRPO 版本（與 `sft-v3.1` 差距在雜訊範圍內，供研究復現）。 |
| **實驗性 8B**（*目前不建議替代 4B*） | [`XiajieGuo/vyutpatti-tangut-8b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft) · [`8b-rlvr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-rlvr) | BF16 / `transformers` | 單輪未充分訓練實驗版，多數指標弱於 `4B sft-v3.1`（`Tangut-Bench` `32.42%` vs `42.02%`）。 |

---

### 四階段訓練流程

1. **第一階段：西夏原生詞表擴充與向量初始化（[`src/tangut_llm/tokenizer_expand.py`](src/tangut_llm/tokenizer_expand.py)）**
   - 將 **6,176 個 Unicode 西夏漢字**（`U+17000–U+187FF`、`U+18D00–U+18D7F`、`U+16FE0`）作為獨立 Token 加入詞表，使詞表規模由 `151,669` 擴充至 `157,845`（為硬體張量計算對齊至 `157,888`，擴充後總參數量為 `4.574B`）。
   - 西夏文字的編碼長度由 **`3.975` token/字降至 `1.000` token/字**（於 600 字抽樣中壓縮 **`-74.84%`**），在 A100 上的端對端評測耗時隨之縮短 **45.7%**（推論提速 **`1.84×`**）。
   - 利用原模型對各西夏字漢語釋義、英語釋義與 `GX2024.11` 擬音的既有向量表示，為其中 **6,073 / 6,176** 個新詞條進行語義初始化，減少隨機初始化在預訓練初期的波動。

2. **第二階段：領域繼續預訓練（`vyutpatti-tangut-4b-base`）**
   - 保持 `embed_tokens` 可訓練並搭配 LoRA（`r=64`、`alpha=128`、BF16、`lr=1.5e-4`，可訓練參數約 **5.36 億**，佔總參數 `11.73%`）。
   - 使用 **10,051 篇開放授權與公版文獻**（含 **124,865 個西夏字**），打包為 `2,315` 個 1,024-token 序列，訓練 3 輪（總計約 **711 萬 tokens**）。
   - 於單張 A100 40GB 耗時 **36.2 分鐘**（`2,169.2 秒`），訓練損失收斂至 **`cpt_train_loss = 0.9464`**。

3. **第三階段：七任務語文學指令微調（`vyutpatti-tangut-4b-sft`）**
   - 保持 `embed_tokens` 可訓練並搭配 LoRA（`r=32`、BF16、`lr=8e-5`），使用 **13,756 筆訓練資料與 723 筆驗證資料**，涵蓋七項西夏語文學任務：
     - `GX2024.11` 擬音與《文海》韻類分析（`5,605` 筆）
     - 複合詞構詞分析（`3,795` 筆）
     - 萊比錫四行語法標註（`2,108` 筆）
     - 古籍殘卷缺字 `□` 補全（`1,415` 筆）
     - Universal Dependencies（CoNLL-U）依存句法分析（`408` 筆）
     - 西夏語至漢／英語對勘翻譯（`406` 筆）
     - 居庸關四語碑文對勘（`19` 筆）
   - 訓練耗時 **2 小時 34 分鐘**（`9,240.7 秒`），最終 **`sft_train_loss = 0.2114`**、**`sft_eval_loss = 0.1989`**。

4. **第四階段：可驗證強化學習 / GRPO（`vyutpatti-tangut-4b-rlvr`）**
   - 從 `data/open_rlvr_prompts.jsonl`（共 3,199 題）中抽取 **320 題各類平衡題目**，使用 `trl.GRPOTrainer`（LoRA `r=16`、BF16、`lr=1.2e-5`，每題採樣 4 次）進行強化學習訓練。
   - 以四組純 Python 確定性規則驗證器（[`src/tangut_llm/rewards.py`](src/tangut_llm/rewards.py)）計算獎勵，分別檢查萊比錫標註嚴格一對一對齊、`GX2024.11` 擬音查表準確度、殘卷 `□` 補字正確率與 CoNLL-U 單根句法樹合法性。訓練耗時 **51.1 分鐘**（`3,066.4 秒`），`grpo_loss = 0.0003`。

---

### 基準評測（`Tangut-Bench`）

留出評測集 [`data/tangut_bench.jsonl`](data/tangut_bench.jsonl) 共收錄 **675 題**，涵蓋五大任務。下表為在單張 NVIDIA A100-SXM4-40GB 上抽取 **150 題平衡子集（每項任務 30 題）** 的實測對照結果。完整數據與抽樣輸出見 [`eval_reports/tangut_bench_comparison.json`](eval_reports/tangut_bench_comparison.json) 及 [`eval_reports/`](eval_reports/) 目錄下各模型評測檔案。

| 評測任務（`Tangut-Bench`，每類 30 題） | 原版 `Qwen/Qwen3-4B` | `Vyutpatti-Tangut-4B` (CPT+SFT) | `Vyutpatti-Tangut-4B` (+RLVR) | 較原版最高增幅 |
| --- | ---: | ---: | ---: | ---: |
| **`GX2024.11` 音韻與《文海》韻類** | 0.00% | **84.67%** | 82.33% | +84.67 個百分點 |
| **對勘翻譯（夏 → 漢／英）** | 3.92% | 55.38% | **55.68%** | +51.76 個百分點 |
| **萊比錫四行標註（無詞典直出）** | 0.00% | **43.05%** | **43.05%** | +43.05 個百分點 |
| **UD 依存句法分析（CoNLL-U）** | 0.00% | 24.09% | **24.43%** | +24.43 個百分點 |
| **古籍殘卷缺字 `□` 補全** | 6.00% | **12.33%** | **12.33%** | +6.33 個百分點 |
| **五任務宏平均（Macro Average）** | **1.98%** | **43.90%**（`22.2×`） | **43.57%**（`22.0×`） | +41.92 個百分點 |
| **150 題端對端評測耗時** | 3,062.7 秒 | **1,663.6 秒**（`1.84×`） | **1,665.8 秒**（`1.84×`） | -45.7% |

**實測結果說明：**
- **相較未經訓練的原版模型有顯著提升**：原版 `Qwen/Qwen3-4B` 在音韻、萊比錫標註與 UD 句法三項任務上得分均為 `0.00%`；經四階段流程訓練後，SFT 模型五項任務宏平均達 `43.90%`，且因西夏字改為單一 Token 編碼，評測總耗時減少近一半。
- **SFT 與 RLVR 的差異**：`vyutpatti-tangut-4b-sft` 在宏平均（`43.90%`）與音韻任務（`84.67%`）上表現最佳；加入 GRPO 後，翻譯（`+0.30`）與 UD 句法（`+0.34`）略有提升，但音韻準確率略降（`-2.34`）。
- **現有瓶頸**：殘卷缺字 `□` 補全得分仍僅 `12.33%`，反映在缺乏外部異文參照的情況下，僅依賴局部上下文推測缺字仍有較高難度。

---

### `Vyutpatti-Tangut-4B v3.0` 管線：檢索增強（RAG）、反幻覺校準與佛典連貫語料強化

針對小參數模型純靠參數硬記詞典所致的幻覺（如編碼塌縮、杜撰未提供的藏梵平行文）與佛典連貫句不足問題，`v3.0` 管線完成五項架構與語料升級：
1. **確定性詞典／佛學檢索增強與後校核（[`src/tangut_llm/tangut_rag.py`](src/tangut_llm/tangut_rag.py)、[`src/tangut_llm/infer_grounded.py`](src/tangut_llm/infer_grounded.py)）**：推理前基於開源 `Tangut-dictionary`（佛學詞庫 v2.3、動詞詞典 v3.2、複詞表與 `GX2024.11`）自動注入 `[詞典與佛學參考卡片]`，輸出後確定性校核修復 `\glb` 擬音。
2. **佛典連貫語料大幅擴充（[`src/tangut_llm/build_v3_corpus.py`](src/tangut_llm/build_v3_corpus.py)）**：將 `UD_Tangut-MiCA`（《妙法蓮華經》《華嚴經》）全面清洗為純淨中文 V4 萊比錫標註，納入佛學詞庫 v2.3 跨 15+ 佛典 461 句平行實例、語文學本《俄藏15·大般若》《居庸關》《護國三寶偈》《海龍王經》；CPT 佛典連貫字數提升 **3.35×**（佔比 `49.3%`），SFT 佛典連貫佔比提升 **3.54×**（`21.6%`），零洩漏、零文言腔、零舊版 V3 標籤。
3. **反幻覺校準與誠實拒答**：從音韻訓練目標中剝離無語義規律的 Unicode／李範文號／四角號碼默寫雜訊，平衡動詞少數類（`vt`/`vdt`/A-B 詞幹交替），新增 `308` 筆反幻覺拒答訓練樣本、`163` 筆 RLVR 提示與 `40` 題對抗式幻覺探針。
4. **七驗證器 RLVR 與分層評測（[`src/tangut_llm/rewards.py`](src/tangut_llm/rewards.py)、[`src/tangut_llm/evaluate_tangut_bench.py`](src/tangut_llm/evaluate_tangut_bench.py)）**：新增 `buddhist_translation` 與 `anti_hallucination` 獎勵函數，升級 `Tangut-Bench` 為全任務分層抽樣日誌與 RAG 模式評測，並新增 80 句跨文體佛典評測集（`v3_buddhist_eval.jsonl`）與 40 題幻覺探針集（`v3_hallucination_probe.jsonl`）。
5. **NVIDIA A100-SXM4-40GB 端到端實測結果（[`eval_reports/v3_0_summary.json`](eval_reports/v3_0_summary.json)、[`src/tangut_llm/run_colab_v3_grounded.py`](src/tangut_llm/run_colab_v3_grounded.py)）**：完整解凍 `embed_tokens` 之 CPT Refresh（`cpt_train_loss = 0.6753`，17.9 分）→ 雙模式 RAG/零樣本 SFT（`sft_eval_loss = 0.2980`，`MAX_LEN = 1024`）→ 七驗證器 GRPO（`grpo_loss = 0.0017`，`300` 題 × 4 路採樣）：

| 評測項目 / 指標 | `rlvr-v2` (v2.0) | `sft-v3` (v3.0 SFT) | **`rlvr-v3` (v3.0 旗艦)** |
| --- | ---: | ---: | ---: |
| **40 題反幻覺綜合分 ↑** | 25.13% | 96.50% | **98.25% (+73.12 pts)** |
| **編造／幻覺率 ↓** | 70.00% | 5.00% | **2.50% (-67.50 pts)** |
| **假 `U+1792D` 碼位虛構率 ↓** | 47.50% | **0.00%** | **0.00% (-47.50 pts)** |
| **誠實校準拒答率 ↑** | 0.00% | **100.00%** | **100.00%** |
| **80 句跨文體佛典實測（零樣本）** | 52.01% | **54.49% (+2.48)** | 54.11%（RAG 編造率 `0.00%`） |
| **60 條佛教詞庫 v2.3 留出集** | 52.65% | **61.63% (+8.98)** | 61.28% (+8.63) |
| **40 條動詞形態 v3.2 留出集** | 58.53% | **61.25% (+2.72)** | **61.25% (+2.72)** |
| **動詞＋佛學宏平均** | 55.59% | **61.44% (+5.85)** | 61.27% (+5.68) |

---

### `Vyutpatti-Tangut-4B v2.0`：統一 V4 萊比錫標準、動詞庫、佛教詞庫與六驗證器 GRPO

為徹底消除 `v1.1–v1.4` 連續四輪增量微調所累積的音韻遺忘（`phonology_wenhai` 自 `84.67%` 漂移至 `72.00%`），並一次性整合最新開放語言學資源，**`v2.0`** 從未漂移的 `vyutpatti-tangut-4b-sft` 乾淨起步，執行 **Stage 1 統一 12 任務 SFT**（`19,356` 筆 100% Open-Safe 語料，零洩漏、零套話、零文言腔、零舊版 V3 標籤；`sft_train_loss = 0.3066`，`sft_eval_loss = 0.3076`）接續 **Stage 2 六驗證器 V4 GRPO/RLVR**（`240` 題平衡驗證提示 × 4 路採樣，涵蓋 `v4_leipzig_gloss`、`phonology_wenhai`、`ud_parse`、`cloze_restore`、`verb_morphology` 與 `buddhist_lexicon`；`grpo_loss = -0.008`）：

- **V4 嘉絨語支適配萊比錫標準（`-`、`=`、`~`）**：詞內動詞詞綴用 `-`、短語/小句邊緣附著語素（`=OBJ`/`=LOC`/`=INE`/`=TOP`/`=SFP`/`=COND`/`=NMLZ`/`=PL`）用 `=` 附著於宿主、詞幹重疊用 `~`、`QUOT`/`COP` 維持獨立成詞、`\gla` 保持純西夏文 Unicode。
- **動詞檢索 Verbinator v3.2 與佛教詞彙庫 v2.2（`FlagRain/Tangut-dictionary v1.0.0`，CC BY-SA 4.0）**：完整融入 829 條西夏動詞（14 槽位模板、474 趨向前綴配對、67 組 A/B 詞幹交替、配價框架與藏文對應）、1,791 條佛教術語（含 1,282 藏文／591 梵文對應）及 19,221 條清洗版詞典詞條。

| 評測基準（[`eval_reports/v2_0_summary.json`](eval_reports/v2_0_summary.json)） | `v1.4`（現代漢語版） | **`sft-v2`（統一 SFT）** | **`rlvr-v2`（統一 SFT+GRPO）** | 較 `v1.4` 最高增幅 |
| --- | ---: | ---: | ---: | ---: |
| **`Tangut-Bench` 五任務宏平均（150 題）** | 42.36% | 42.84% | **43.73%** | **+1.37 個百分點** |
| — `phonology_wenhai`（零洩漏） | 72.00% | **80.67%** | **80.67%** | **+8.67 個百分點** |
| — `translation`（夏 → 漢／英） | 54.54% | 55.40% | **55.49%** | **+0.95 個百分點** |
| — `ud_parse`（CoNLL-U）／`cloze_restore`（`□`） | 23.24% / 18.67% | 22.36% / 15.50% | **23.55% / 18.67%** | **+0.31 / +0.00 個百分點** |
| **V4《類林》留出集（30 題）— 舊版 V3 標籤誤用率（↓）** | 46.67% | **0.00%** | **0.00%** | **-46.67 個百分點** |
| — 嚴格 V4 潔淨率／平均 V4 合規率 | 53.33% / 80.67% | **96.67% / 97.50%** | **96.67% / 97.50%** | **+43.34 / +16.83 個百分點** |
| — 1:1 嚴格對齊率／平均 V4 RLVR 驗證分 | 86.67% / 75.43% | **96.67% / 92.21%** | 93.33% / 89.43% | **+10.00 / +16.78 個百分點** |
| **動詞形態留出集（40 動詞）** | 41.92% | 57.11% | **58.53%** | **+16.61 個百分點** |
| **佛教詞彙留出集（60 術語）** | 48.40% | 52.15% | **52.65%** | **+4.25 個百分點** |
| **動詞＋佛教詞彙宏平均（100 題）** | 45.16% | 54.63% | **55.59%** | **+10.43 個百分點** |

---

### 消融實驗與 14B 雲端教師蒸餾

為嚴格拆解 **(1) `+6,176` 原生詞表擴充與 CPT**、**(2) 模型規模與 LoRA Rank** 及 **(3) 可驗證教師蒸餾** 各自的貢獻，我們於單張 A100 完成了 6 組無詞表擴充對照實驗（[`eval_reports/ablation_matrix.md`](eval_reports/ablation_matrix.md)、[`eval_reports/ablation_matrix.json`](eval_reports/ablation_matrix.json)）與公版語料 14B 教師蒸餾管線（[`eval_reports/distill_summary.json`](eval_reports/distill_summary.json)）。

#### 1. 14B 雲端教師合成蒸餾（[`data/tangut_llm_distill_sft.jsonl`](data/tangut_llm_distill_sft.jsonl)）
- **流程**：以 `Qwen/Qwen2.5-14B-Instruct`（Best-of-4）對取自 `data/open_cpt.jsonl` 的 **800 句公版西夏古籍**（嚴格去重、零洩漏）生成候選萊比錫標註，並透過確定性文獻學驗證器（門檻 `≥ 0.90`，檢查 100% 西夏字無幻覺守恆、`GX2024.11` 擬音核對與嚴格一對一對齊）進行篩選。
- **產出**：精篩保留 **339 / 800 句**高品質合成標註（通過率 **`42.38%`**，驗證均分 **`0.9788 / 1.0000`**）。
- **下游增益**：納入此 339 句蒸餾語料後，同參數 3B `r=32` 模型於 `Tangut-Bench` 宏平均提升 **`+0.86` 個百分點**（`22.92% → 23.78%`）；用於 Apple Silicon 本機 4-bit MLX 3B 標註模型微調時，驗證集 `val_loss` 降至 **`0.654`**，留出評測集之語法標籤 F1 在域內提升 **`+5.03` 個百分點**（`0.7033 → 0.7536`）、跨域（OOD）提升 **`+13.28` 個百分點**（`0.6098 → 0.7426`），並維持 `100%` 一對一對齊。

#### 2. 跨尺寸 × LoRA Rank × 原生詞表消融總表（`Tangut-Bench`）

| 實驗 / 模型 | 底模 | LoRA Rank | 訓練方案 | 五任務宏平均 | 萊比錫標註 | 音韻＋《文海》 | 殘卷補字 (`□`) | UD 句法 | 古籍翻譯 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Vyutpatti-Tangut-4B-SFT`** | **`Qwen3-4B`（+6,176 原生詞表＋CPT）** | **32** | **Native CPT + SFT** | **43.90%** | 43.05% | **84.67%** | **12.33%** | 24.09% | 55.38% |
| **`Vyutpatti-Tangut-4B-RLVR`** | **`Qwen3-4B`（+6,176 原生詞表＋CPT）** | **32** | **Native + SFT + RLVR** | **43.57%** | 43.05% | 82.33% | **12.33%** | 24.43% | **55.68%** |
| `qwen25_7b_r64_distill` | `Qwen2.5-7B-Instruct`（無詞表擴充） | 64 | Gold + 14B 蒸餾 | 27.44% | 40.77% | 28.50% | 2.13% | 26.40% | 39.38% |
| `qwen25_7b_r32_distill` | `Qwen2.5-7B-Instruct`（無詞表擴充） | 32 | Gold + 14B 蒸餾 | 26.50% | 43.00% | 22.00% | 2.13% | **28.31%** | 37.05% |
| `qwen3_4b_r32_distill` | `Qwen3-4B`（無詞表擴充） | 32 | Gold + 14B 蒸餾 | 25.50% | **45.21%** | 22.00% | 2.13% | 24.44% | 33.71% |
| `qwen25_3b_r32_distill` | `Qwen2.5-3B-Instruct`（無詞表擴充） | 32 | Gold + 14B 蒸餾 | 23.78% | 36.67% | 19.50% | 2.13% | 25.96% | 34.64% |
| `qwen25_3b_r32_gold` | `Qwen2.5-3B-Instruct`（無詞表擴充） | 32 | 僅黃金語料 | 22.92% | 35.80% | 16.62% | 2.13% | 24.93% | 35.11% |
| `qwen25_3b_r16_gold` | `Qwen2.5-3B-Instruct`（無詞表擴充） | 16 | 僅黃金語料 | 18.70% | 33.78% | 12.37% | 2.13% | 24.70% | 20.51% |
| `stock_base`（零樣本基準） | `Qwen3-4B`（無詞表擴充） | — | Zero-Shot | 1.98% | 0.00% | 0.00% | 6.00% | 0.00% | 3.92% |

**主要消融觀察：**
1. **原生詞表擴充與 CPT 貢獻最為顯著**：在相同 `Qwen/Qwen3-4B` 底模與 `r=32` 設定下，原生詞表與 CPT 使五任務宏平均高出 **`+18.40` 個百分點**（`43.90%` vs. `25.50%`），其中音韻與《文海》高出 **`+62.67` 個百分點**、古籍翻譯高出 **`+21.67` 個百分點**。
2. **4B 原生模型優於 7B `r=64` 非擴充模型**：將底模擴大至 7B 並提高 LoRA Rank 至 64 後，五任務宏平均為 `27.44%`，仍低於 4B 原生模型 **`16.46` 個百分點**，顯示降低西夏文字編碼碎片化的影響大於單純增加參數量。
3. **規模、Rank 與教師蒸餾呈單調正向變化**：在無詞表擴充組別內，總均分隨 Rank、14B 蒸餾與模型規模依序遞增（`18.70% → 22.92% → 23.78% → 25.50% → 26.50% → 27.44%`）。

---

### 黑水城西夏文寫本 VLM OCR 模型（`Vyutpatti-Tangut-VLM-OCR-3B` v2）

針對西夏刻本與黑水城真實寫本殘片的豎排右起版面、墨暈退化、殘損缺字（`□`）與形近字校勘問題，我們基於 `Qwen/Qwen2.5-VL-3B-Instruct` 進行兩階段微調：
1. **`v1` 合成退化預適應（A100-80GB，98 分鐘）**：以全部 6,176 個公版西夏字形與 280 個難字（5× 過採樣）建置 `2,760` 筆訓練樣本微調 3 輪（[`eval_reports/tangut_vlm_ocr_3b_eval.json`](eval_reports/tangut_vlm_ocr_3b_eval.json)：合成圖校勘 CER `1.2157 → 0.1097`／字準確率 `89.03%`）。
2. **`v2` 真實黑水城寫本領域適應（NVIDIA L4 24 GB，101.7 分鐘）**：承接 `v1` 權重，融合黑水城館藏寫本（`Tang. 2892 / 2546 / 5116`）真實行圖對與合成重放共 `2,276` 筆樣本進行 2 輪 LoRA 微調（`r=32`、BF16、`lr=6e-5`）。完整評測結果見 [`eval_reports/tangut_vlm_ocr_3b_v2_eval.json`](eval_reports/tangut_vlm_ocr_3b_v2_eval.json)：

| 留出集分來源評測（`v2`，80 條：67 真實寫本＋13 合成） | `v1` 基線（純合成訓練） | **`v2`（真實寫本適應）** | 改善幅度 |
| --- | ---: | ---: | ---: |
| **真實黑水城寫本直接辨識（`real_manuscript`，37 條）** | CER `1.7534`（字準確率 `0.00%`） | **CER `0.4425`（字準確率 `55.75%`）** | **CER 降 `131.09` 個百分點（準確率 `+55.75 pts`）** |
| **真實黑水城 OCR 校勘（`real_flagrain_proofread`，30 條）** | CER `0.2391`（字準確率 `76.09%`） | **CER `0.1838`（字準確率 `81.62%`）** | **CER 降 `5.53` 個百分點**（整行命中 `6.67% → 13.33%`，`2.0×`） |
| **合成退化圖 OCR 校勘（`synthetic_flagrain_proofread`，6 張）** | CER `0.1346`（字準確率 `86.54%`） | **CER `0.1250`（字準確率 `87.50%`）** | **CER 降 `0.96` 個百分點**（零退化） |
| **總體平均（80 條）** | CER `0.9979`（字準確率 `0.21%`） | **CER `0.3659`（字準確率 `63.41%`）** | **總 CER 降 `63.20` 個百分點（準確率 `+63.20 pts`）** |

---

### 資料來源與授權規範

`data/` 目錄內所有資料均取自公版歷史文獻或開放授權語言學資料庫，不包含受版權保護之現代專著與商業辭書：

- **公版歷史文獻（11–14 世紀）**：《類林》、《新集碎金置掌文》、《俄藏 15 · 大般若波羅蜜多經》、居庸關雲臺東壁四語刻石（1345 年）、《佛說守護大千國土經・護國三寶偈》（42 頌梵・藏甘珠爾・黑水城西夏九字／七字本 `Инв.№817` / `Or.12380/2474`・漢譯 `T0999` 四語對勘本）、《心經》寫本、《海龍王經》（T599）以及《文海》平聲 97 韻與雜類 11 韻分類。
- **開放授權語言學資源**：`UniversalDependencies/UD_Tangut-MiCA`（CC-BY-SA）、`FlagRain/Tangut-dictionary v1.0.0`（CC BY-SA 4.0 — 19,221 清洗後詞條、829 動詞 Verbinator、1,791 佛教術語含藏梵對應、6,175 字音韻表）、`semakosa/tangut-pronunciation-db`（`GX2024.11` 與龔煌城擬音 `GHC`）、BabelStone《文海》索引（Andrew West）、`tinbreaker/tangut-text` 開放語料及 `tangut_xhzd` 開放字詞資料。

各來源篇數與任務切分明細見 [`data/corpus_manifest.json`](data/corpus_manifest.json)。

---

### 公開模型權重（Hugging Face Hub · Apache-2.0）

全部現役主力模型已整理於 **[Hugging Face 精選合集（Vyutpatti Tangut Philology Suite）](https://huggingface.co/collections/XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f)**（已被取代的 `v1.x`–`v3.0` 過渡檢查點已從 Hub 清理）；所有 4B 合併 BF16 權重（`4.574B` 參數，內含 `+6,176` 原生西夏字詞表）皆可直接以 `transformers` 的 `from_pretrained()` 載入：

| 模型 | Hugging Face 模型倉庫 | 說明 |
| --- | --- | --- |
| **4B v3.1 · 推薦主力 SFT** | [`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1) | **推薦主力（A100 解凍詞嵌入）**：反幻覺分 `98.25%`（編造率 `2.50%`、`U+1792D` `0.00%`）、80 句佛典 Few-Shot RAG `58.25%`（零樣本 `54.22%`）、佛學詞庫 `61.80%`、動詞形態 `60.62%` |
| **4B v3.1 · GRPO / RLVR** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1) | `v3.1` 七驗證器 GRPO 變體（保留供復現對照） |
| **4B v3 · Apple Silicon MLX 4-bit** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr-v3-mlx-4bit) | Apple Silicon 獨立 4-bit MLX 量化版（`~2.3 GB`），供 macOS 離線快速推論 |
| **第二階段 · 4B CPT 基座** | [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base) | 領域繼續預訓練基座（`+6,176` 原生西夏字 Token），適合作為下游西夏任務微調起點 |
| **8B v1.0 · 實驗性 SFT &amp; RLVR** | [`XiajieGuo/vyutpatti-tangut-8b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft) · [`8b-rlvr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-rlvr) | 實驗性 `Qwen3-8B` 擴展版本（目前仍弱於 4B `sft-v3.1`，公開供復現對照） |
| **配套純 CPU OCR · v5.1** | [`XiajieGuo/vyutpatti-tangut-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr) | 獨立純 CPU ONNX 西夏文與歷史漢文 OCR 套件（9 模型、`~366.6 MB`，[`LeonieGUO/vyutpatti-tangut-ocr`](https://github.com/LeonieGUO/vyutpatti-tangut-ocr)） |
| **配套整頁 GPU DocVLM-7B** | [`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3) | 整頁與社科院對譯表 PDF 辨識模型（`Qwen2.5-VL-7B` LoRA · CASS4 `1.97%` CER · IPA/IAST `0.86%` CER） |
| **古籍寫本 VLM OCR · 3B（v2）** | [`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-vlm-ocr-3b) | 輕量級 3B 黑水城寫本辨識與多模態 OCR 校勘模型 |

---

### 復現與本地部署

#### 1. 於 Google Colab（A100 / H100）復現四階段訓練

1. 將本倉庫（或 `data/`、`src/` 與 `notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb`）上傳至 Google Drive 的 `MyDrive/Tangut-LLM-Lab/` 路徑下。
2. 在 Google Colab 開啟 [`notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb`](notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb)，選擇 **A100** 或 **H100** GPU 並啟用高記憶體（High-RAM）。
3. 執行首個儲存格以掛載雲端硬碟並安裝相依套件，隨後執行端對端訓練腳本：
   ```python
   !python3 -u /content/drive/MyDrive/Tangut-LLM-Lab/src/tangut_llm/run_colab_pipeline.py
   ```
   四個階段合併後的模型權重（`stage1-expanded`、`base`、`sft`、`rlvr`）與評測報告（`eval_reports/tangut_bench_comparison.json`）將自動儲存至 Google Drive。

#### 2. 轉換為 Apple Silicon MLX 4-bit 權重（供本地推論與 Vyutpatti 接入）

```bash
python3 -m mlx_lm convert \
  --hf-path XiajieGuo/vyutpatti-tangut-4b-sft-v3.1 \
  --mlx-path exports/vyutpatti-tangut-4b-sft-v3.1-mlx-4bit \
  -q --q-bits 4
```

---

### 使用限制

- 模型輸出僅供西夏語文學研究輔助與初稿參考，不宜直接作為定本採用。
- 面對罕見佛典／官制術語、殘損缺字（`□`）及學界尚存爭議之語法虛詞，仍需結合原件圖版、異文與專業辭書進行人工校核。
- 上述評測表格係基於 `Tangut-Bench` 675 題中抽樣之 150 題平衡子集（每類 30 題）；如需執行完整評測，可於執行 [`src/tangut_llm/evaluate_tangut_bench.py`](src/tangut_llm/evaluate_tangut_bench.py) 時調高 `--max-per-task` 參數。

---

## Repository Structure / 專案目錄結構

```text
vyutpatti-tangut/
├── README.md                                   # Bilingual project documentation / 專案說明（英／繁中）
├── MODEL_CARD.md                               # Model specifications & limitations / 模型卡與限制說明
├── LICENSE                                     # Apache-2.0 license / 授權協議
├── CITATION.cff                                # Citation metadata / 學術引用資訊
├── pyproject.toml                              # Python package configuration / 套件設定
├── notebooks/
│   ├── Vyutpatti_Tangut_Base_Colab_H100.ipynb        # Core 4-stage Colab training notebook / 四階段訓練筆記本
│   ├── Vyutpatti_Tangut_Distill_Ablation_Colab.ipynb # Optional distillation & ablation notebook / 蒸餾與消融實驗筆記本（選用）
│   └── Vyutpatti_Tangut_VLM_OCR_Colab.ipynb          # Optional manuscript VLM OCR notebook / 寫本 VLM OCR 實驗筆記本（選用）
├── src/tangut_llm/
│   ├── tokenizer_expand.py                     # Stage 1: +6,176 Tangut token expansion & init / 詞表擴充與向量初始化
│   ├── build_open_corpus.py                    # Open-licensed CPT/SFT/RLVR/Bench builder / 開源語料與基準建置
│   ├── rewards.py                              # Stage 4: deterministic RLVR/GRPO verifiers / 四類確定性驗證器
│   ├── evaluate_tangut_bench.py                # Standardized Tangut-Bench evaluator / 標準化評測腳本
│   ├── run_colab_pipeline.py                   # End-to-end 4-stage training & eval runner / 全流程訓練與評測腳本
│   ├── teacher_distill.py                      # Optional teacher distillation script / 教師模型蒸餾腳本（選用）
│   ├── run_ablation_matrix.py                  # Optional ablation benchmark runner / 消融對照腳本（選用）
│   ├── vlm_ocr_dataset.py                      # Optional VLM OCR dataset builder / 寫本 OCR 資料集腳本（選用）
│   └── train_vlm_ocr.py                        # Optional VLM OCR LoRA trainer / 寫本 OCR 訓練腳本（選用）
├── data/                                       # Open-licensed corpora, 14B distilled SFT & Tangut-Bench / 開放語料、14B 蒸餾語料與評測集
└── eval_reports/                               # A100 training metrics, 6-run ablation matrix & distill reports / A100 訓練紀錄、消融矩陣與蒸餾報告
```

---

## Citation, License & Contact / 引用、授權與聯絡方式

- **Author / 作者**：Xiajie Guo（Universität Hamburg / 漢堡大學，[xiajie.guo@studium.uni-hamburg.de](mailto:xiajie.guo@studium.uni-hamburg.de)）
- **Companion Workbench / 配套工作台**：[Vyutpatti · ཚིག་དོན་རིག་པ།](https://github.com/LeonieGUO/vyutpatti)（[Online Demo / 線上版](https://leonieguo.github.io/vyutpatti/)）
- **Citation / 引用**：請參考 [`CITATION.cff`](CITATION.cff)（GitHub 頁面上方亦可直接點選 *Cite this repository*）。
- **License / 授權**：程式碼與訓練管線採用 **Apache-2.0** 授權；衍生語料集遵循原上游授權（`UD_Tangut-MiCA` CC-BY-SA、`semakosa/tangut-pronunciation-db`、BabelStone 開放索引與公版歷史文獻）。
