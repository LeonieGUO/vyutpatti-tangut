<div align="center">

<h1>Vyutpatti-Tangut · 𗼇𗟲開源西夏語原生大模型</h1>

<p>
  <strong>Open-Source Tangut-Native Base, Multi-Task Philological SFT &amp; Verifiable RLVR LLM Pipeline (<code>Vyutpatti-Tangut-4B</code>)</strong><br />
  <strong>面向西夏語歷史語言學與佛典語文學的開源西夏原生基座與推理大模型管線</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Base-Qwen3--4B%20%2B%206%2C176%20Tangut%20Tokens-8b5cf6" alt="Qwen3-4B + 6,176 Tangut Tokens" />
  <img src="https://img.shields.io/badge/Tangut--Bench-1.98%25%20%E2%86%92%2043.90%25%20(22.2%C3%97)-10b981" alt="Tangut-Bench 22.2x" />
  <img src="https://img.shields.io/badge/Compression--74.84%25%20(3.975%E2%86%921.000)-d4a853" alt="Tokenizer Compression" />
  <a href="https://github.com/LeonieGUO/vyutpatti"><img src="https://img.shields.io/badge/Companion-Vyutpatti%20Workbench-b45309" alt="Vyutpatti Workbench" /></a>
</p>

<p>
  <a href="#english"><strong>English</strong></a> | <a href="#繁體中文"><strong>繁體中文</strong></a> | <a href="MODEL_CARD.md"><strong>Model Card</strong></a> | <a href="https://github.com/LeonieGUO/vyutpatti"><strong>Vyutpatti Workbench</strong></a>
</p>

</div>

---

<a id="english"></a>
## English

### Why `Vyutpatti-Tangut`?

Stock open-source LLMs (`Qwen2.5`, `Qwen3`, `Llama`, `Gemma`) do not include Unicode Tangut ideographs (`U+17000–U+187FF`, `U+18D00–U+18D7F`) in their vocabularies. Every single Tangut character shatters into **3–4 UTF-8 byte-fallback tokens**, causing ~4× sequence inflation and near-zero comprehension (**1.98%** macro score for stock `Qwen/Qwen3-4B` on `Tangut-Bench`).

**`Vyutpatti-Tangut-4B`** solves this from the tokenizer up using a **100% Open-Safe (Apache-2.0 / CC-BY-SA / Public Domain)** 4-stage pipeline trained on a single **NVIDIA A100-SXM4-40GB** GPU—strictly excluding all copyrighted modern monographs so the full pipeline, datasets, benchmarks, and resulting weights can be openly shared and reproduced.

---

### 4-Stage Architecture & Verified Training Metrics

1. **Stage 1 — Tangut-Native Tokenizer Expansion & Semantic/Phonological Guided Init (`src/tangut_llm/tokenizer_expand.py`)**
   - Appends **+6,176 atomic Unicode Tangut tokens** (`151,669 → 157,845`, tensor-core padded to `157,888`), reducing Tangut tokenization from **`3.975 → 1.000` tokens/char (`-74.84%` compression)** and delivering **1.84× faster end-to-end inference** on A100.
   - Semantically initializes **6,073 / 6,176** new embeddings from `Qwen3-4B`'s existing representations of each character's Chinese gloss, English gloss, and `GX2024.11` phonological reading to eliminate cold-start instability.
2. **Stage 2 — Open-Safe Continual Pretraining (`vyutpatti-tangut-4b-base`)**
   - Unfreezes `embed_tokens` alongside high-rank LoRA (`r=64`, `alpha=128`, **536.3M trainable params / 11.73%**, BF16) over **10,051 open documents** (`2,315` packed 1,024-token blocks × 3 epochs = **7.11M tokens**; **124,865 Tangut graphs**).
   - Converges cleanly to **`cpt_train_loss = 0.9464`** in **36.2 minutes** (`2,169.2 s`) on A100 40GB.
3. **Stage 3 — 7-Task Multi-Task Philological SFT (`vyutpatti-tangut-4b-sft`)**
   - Trains on **13,756 train / 723 valid** open examples covering: `GX2024.11` & *Wenhai* (《文海》) phonology, compound decomposition, Leipzig interlinear glossing, manuscript `[□]` cloze restoration, Buddhist parallel translation, *Juyongguan* 4-language collation, and Universal Dependencies (CoNLL-U) parsing.
   - Converges to **`sft_train_loss = 0.2114`** and **`sft_eval_loss = 0.1989`** (validation loss lower than train loss — zero overfitting!).
4. **Stage 4 — Philological RLVR / GRPO (`vyutpatti-tangut-4b-rlvr`)**
   - Runs verifiable reinforcement learning (`trl.GRPOTrainer`) over **320 balanced prompts** using **4 pure-Python deterministic philological verifiers** (`src/tangut_llm/rewards.py`): strict 1-to-1 Leipzig alignment, `GX2024.11` table lookup exactness, cloze `[□]` restoration accuracy, and single-root CoNLL-U tree validity (`grpo_loss = 0.0003`, 51.1 min).

---

### `Tangut-Bench` Standardized Evaluation (150 Strictly Held-Out Items, A100 40GB)

Full JSON reports and sample predictions are committed transparently under [`eval_reports/`](eval_reports/tangut_bench_comparison.json).

| Task (`Tangut-Bench`) | Stock `Qwen/Qwen3-4B` | **`Vyutpatti-Tangut-4B` (CPT+SFT)** | **`Vyutpatti-Tangut-4B` (+RLVR)** | Gain vs. Stock |
| --- | ---: | ---: | ---: | ---: |
| **`GX2024.11` & *Wenhai* Phonology** | 0.00% | **84.67%** | 82.33% | **+84.67%** |
| **Buddhist Parallel Translation (Txg→Zh/En)** | 3.92% | 55.38% | **55.68%** | **+51.76% (14.2×)** |
| **Zero-Lexicon Leipzig Interlinear Gloss** | 0.00% | **43.05%** | **43.05%** | **+43.05%** |
| **Universal Dependencies Syntax (CoNLL-U)** | 0.00% | 24.09% | **24.43%** | **+24.43%** |
| **Classical Manuscript Cloze Restoration (`□`)** | 6.00% | **12.33%** | **12.33%** | **+6.33% (2.06×)** |
| **5-Task Macro Average** | **1.98%** | **43.90% (22.2×)** | **43.57% (22.0×)** | **+41.92%** |
| **End-to-End Inference Runtime (150 items)** | 3,062.7 s | **1,663.6 s (1.84×)** | **1,665.8 s (1.84×)** | **-45.7% latency** |

---

### Open-Safe Data Provenance (Zero Copyrighted Modern Monographs)

Every record in `data/` comes exclusively from public-domain historical witnesses or openly licensed scholarly resources:
- **Public-domain 11th–14th c. Tangut texts**: *Leilin* (《類林》), *Suijin* (《新集碎金置掌文》), *Ezang 15 Mahāprajñāpāramitā Sūtra* (《俄藏15·大般若波羅蜜多經》), *Juyongguan Cloud Platform East-Wall Inscription* (1345 CE, 4-language parallels), *Heart Sūtra* witnesses, *Sāgara-nāgarāja-paripṛcchā* (T599), and *Wenhai* (《文海》) 97 Level-Tone rhymes + 11 Mixed Category classes.
- **Open-licensed linguistic databases**: `UniversalDependencies/UD_Tangut-MiCA` (CC-BY-SA), `semakosa/tangut-pronunciation-db` (`GX2024.11` & `GHC`), BabelStone *Wenhai* index (Andrew West), `tinbreaker/tangut-text` open corpus, and `tangut_xhzd` open character/compound lexicons.

---

### Quick Start: Reproduce on Google Colab (A100 / H100) or Deploy to Apple Silicon MLX

#### 1. 1-Click Training on Google Colab (A100 / H100)
1. Upload this repository folder (or `data/` + `src/` + `notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb`) to your Google Drive at `MyDrive/Tangut-LLM-Lab/`.
2. Open [`notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb`](notebooks/Vyutpatti_Tangut_Base_Colab_H100.ipynb) in Google Colab, select **A100 GPU** or **H100 GPU** + **High-RAM**.
3. Run Cell 1 (mount Drive & install deps), then execute:
   ```python
   !python3 -u /content/drive/MyDrive/Tangut-LLM-Lab/src/tangut_llm/run_colab_pipeline.py
   ```
   All 4 merged checkpoints (`stage1-expanded`, `base`, `sft`, `rlvr`) and `eval_reports/tangut_bench_comparison.json` save automatically to Google Drive.

#### 2. Convert Merged Weights to Apple Silicon MLX 4-bit (for Local Vyutpatti)
```bash
python3 -m mlx_lm convert \
  --hf-path checkpoints/vyutpatti-tangut-4b-sft \
  --mlx-path exports/vyutpatti-tangut-4b-sft-mlx-4bit \
  -q --q-bits 4
```

---

<a id="繁體中文"></a>
## 繁體中文

### 為什麼打造 `Vyutpatti-Tangut`？

現有主流開源大模型（`Qwen2.5`、`Qwen3`、`Llama`、`Gemma`）的詞表中幾乎沒有收錄 Unicode 西夏字（`U+17000–U+187FF`、`U+18D00–U+18D7F`），導致每一個西夏字都被切碎成 **3～4 個 UTF-8 位元組（byte fallback）**——不僅使序列膨脹近 4 倍，也使原版 `Qwen/Qwen3-4B` 在 `Tangut-Bench` 上宏平均僅得 **1.98%**。

**`Vyutpatti-Tangut-4B`** 從 Tokenizer 底層重構，採用 **100% Open-Safe（Apache-2.0 / CC-BY-SA / 公版古籍）** 四階段訓練管線於單張 **NVIDIA A100-SXM4-40GB** 上完成訓練；全程嚴格排除受版權保護之現代學者專著與辭書正文，確保程式碼、資料集、評測基準與訓練後權重皆可合法開源與完全復現。

---

### 四階段架構與實測訓練結果

1. **Stage 1 · 西夏原生詞表擴充與語義引導初始化（[`src/tangut_llm/tokenizer_expand.py`](src/tangut_llm/tokenizer_expand.py)）**
   - 新增 **+6,176 個原生 Unicode 西夏字 Token**（`151,669 → 157,845`，對齊至 `157,888`），將西夏編碼從 **`3.975 → 1.000` token/字（壓縮 `-74.84%`）**，於 A100 實測端對端推論提速 **1.84×**。
   - 以每個西夏字的漢英核心釋義與 `GX2024.11` 擬音對 **6,073 / 6,176** 個新詞向量進行語義引導初始化，避免隨機冷啟動震盪。
2. **Stage 2 · Open-Safe 領域繼續預訓練（`vyutpatti-tangut-4b-base`）**
   - 解凍 `embed_tokens` 並搭配高秩 LoRA（`r=64`、`alpha=128`，可訓練參數 **5.36 億／11.73%**，BF16），訓練於 **10,051 篇開源／公版文獻**（2,315 塊 1,024-token 打包序列 × 3 輪＝**711 萬 tokens**、含 **124,865 個西夏字**）。
   - 於 A100 40GB 耗時 **36.2 分鐘**收斂至 **`cpt_train_loss = 0.9464`**。
3. **Stage 3 · 七任務語文學指令微調（`vyutpatti-tangut-4b-sft`）**
   - 以 **13,756 訓練／723 驗證**覆蓋七大任務：`GX2024.11` 與《文海》音韻、複合詞構詞分析、萊比錫四行標註、古籍殘卷 `□` 補字、佛經夏→漢英對勘翻譯、居庸關四語勘同與 CoNLL-U UD 依存句法。
   - 收斂至 **`sft_train_loss = 0.2114`**、**`sft_eval_loss = 0.1989`**（驗證誤差低於訓練誤差，零過擬合）。
4. **Stage 4 · 語文學可驗證強化學習（`vyutpatti-tangut-4b-rlvr`）**
   - 以 **4 組純 Python 確定性語文學驗證器**（[`src/tangut_llm/rewards.py`](src/tangut_llm/rewards.py)：1-to-1 萊比錫對齊、`GX2024.11` 查表、殘卷 `□` 補字與 CoNLL-U 單根合法樹）對 **320 題平衡題庫**執行 GRPO（`grpo_loss = 0.0003`，耗時 51.1 分鐘）。

---

### `Tangut-Bench` 零洩漏基準實測（5 大任務 150 題，A100 40GB）

完整評測 JSON 與抽樣輸出見 [`eval_reports/tangut_bench_comparison.json`](eval_reports/tangut_bench_comparison.json)。

| 評測任務（`Tangut-Bench`） | 原版 `Qwen/Qwen3-4B` | **`Vyutpatti-Tangut-4B` (CPT+SFT)** | **`Vyutpatti-Tangut-4B` (+RLVR)** | 較原版提升 |
| --- | ---: | ---: | ---: | ---: |
| **`GX2024.11` 音韻與《文海》韻類** | 0.00% | **84.67%** | 82.33% | **+84.67%** |
| **佛經對勘翻譯（夏→漢／英）** | 3.92% | 55.38% | **55.68%** | **+51.76%（14.2×）** |
| **萊比錫四行標註（零詞典直出）** | 0.00% | **43.05%** | **43.05%** | **+43.05%** |
| **UD 依存句法分析（CoNLL-U）** | 0.00% | 24.09% | **24.43%** | **+24.43%** |
| **古籍殘卷 `□` 缺字補全** | 6.00% | **12.33%** | **12.33%** | **+6.33%（2.06×）** |
| **五任務宏平均（Macro Average）** | **1.98%** | **43.90%（22.2×）** | **43.57%（22.0×）** | **+41.92%** |
| **150 題端對端推論總耗時** | 3,062.7 秒 | **1,663.6 秒（1.84×）** | **1,665.8 秒（1.84×）** | **延遲 -45.7%** |

---

### 倉庫結構

```text
vyutpatti-tangut/
├── README.md                                   # 專案說明與基準報告（英／繁中）
├── MODEL_CARD.md                               # 詳細模型卡、資料治理與限制說明
├── LICENSE                                     # Apache-2.0 授權協議
├── CITATION.cff                                # 學術引用格式
├── pyproject.toml                              # Python 套件設定
├── notebooks/
│   └── Vyutpatti_Tangut_Base_Colab_H100.ipynb  # Google Colab A100/H100 一鍵訓練筆記本
├── src/tangut_llm/
│   ├── tokenizer_expand.py                     # +6,176 西夏字詞表擴充與語義初始化
│   ├── build_open_corpus.py                    # 100% Open-Safe CPT/SFT/RLVR/Bench 建置管線
│   ├── rewards.py                              # 四類確定性語文學 RLVR/GRPO 驗證器
│   ├── evaluate_tangut_bench.py                # Tangut-Bench 標準化評測器
│   └── run_colab_pipeline.py                   # 支援 transformers 4.x/5.x 之全自動端對端訓練腳本
├── data/                                       # 100% Open-Safe 語料與 Tangut-Bench 留出集
└── eval_reports/                               # A100 實測評測報告與抽樣生成記錄
```

---

### 聯絡與授權
- **作者**：Xiajie Guo（漢堡大學，[xiajie.guo@studium.uni-hamburg.de](mailto:xiajie.guo@studium.uni-hamburg.de)）
- **配套工作台**：[Vyutpatti · ཚིག་དོན་རིག་པ།](https://github.com/LeonieGUO/vyutpatti)（[線上版](https://leonieguo.github.io/vyutpatti/)）
- **授權**：程式碼與訓練管線採用 **Apache-2.0**；衍生開源資料集遵循原上游授權（`UD_Tangut-MiCA` CC-BY-SA、`semakosa/tangut-pronunciation-db`、BabelStone 開放索引與公版古籍）。
