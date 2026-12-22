<div align="center">

<h1>Vyutpatti-Tangut · 𗼇𗟲開源西夏語原生大模型</h1>

<p>
  <strong>Open-Source Tangut-Native Base and Reasoning LLM Pipeline for Tangut Philology (<code>Vyutpatti-Tangut-4B</code>)</strong><br />
  <strong>面向西夏語文學的開源西夏原生基座與推理大模型管線</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2563eb" alt="License: Apache-2.0" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft"><img src="https://img.shields.io/badge/Hugging%20Face-Model%20Weights-ffd21e" alt="Hugging Face Model Weights" /></a>
  <img src="https://img.shields.io/badge/Base-Qwen3--4B%20%2B%206%2C176%20Tangut%20Tokens-8b5cf6" alt="Qwen3-4B + 6,176 Tangut Tokens" />
  <img src="https://img.shields.io/badge/Tangut--Bench-1.98%25%20%E2%86%92%2043.90%25-10b981" alt="Tangut-Bench 1.98% to 43.90%" />
  <img src="https://img.shields.io/badge/Token%20Compression--74.84%25%20(3.975%E2%86%921.000)-d4a853" alt="Token Compression -74.84%" />
  <a href="https://github.com/LeonieGUO/vyutpatti"><img src="https://img.shields.io/badge/Companion-Vyutpatti%20Workbench-b45309" alt="Vyutpatti Workbench" /></a>
</p>

<p>
  <a href="#english"><strong>English</strong></a> | <a href="#繁體中文"><strong>繁體中文</strong></a> | <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft"><strong>Hugging Face Weights</strong></a> | <a href="MODEL_CARD.md"><strong>Model Card</strong></a> | <a href="https://github.com/LeonieGUO/vyutpatti"><strong>Vyutpatti Workbench</strong></a>
</p>

</div>

---

<a id="english"></a>
## English

### Overview

**`Vyutpatti-Tangut-4B`** is an open-source, four-stage training and evaluation pipeline for Tangut philology built on `Qwen/Qwen3-4B`. Starting from tokenizer expansion, the pipeline equips a general-purpose 4B language model with native single-token representations for Unicode Tangut characters and trains it across continual pretraining, multi-task supervised fine-tuning, and verifiable reinforcement learning.

All training and evaluation experiments were run on a single **NVIDIA A100-SXM4-40GB** GPU. Every dataset in this repository is compiled exclusively from public-domain historical texts and openly licensed linguistic resources (Apache-2.0 / CC-BY-SA / Public Domain); copyrighted modern monographs, textbooks, and commercial dictionaries are excluded so that the code, datasets, benchmark suite, and resulting checkpoints can be openly distributed and reproduced.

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

### Data Sources and Licensing

All records in `data/` are derived from public-domain historical sources or openly licensed linguistic datasets:

- **Public-domain historical texts (11th–14th c.):** *Leilin* (《類林》), *Suijin* (《新集碎金置掌文》), *Ezang 15 Mahāprajñāpāramitā Sūtra* (《俄藏15·大般若波羅蜜多經》), *Juyongguan Cloud Platform East-Wall Inscription* (1345 CE, four-language parallels), *Heart Sūtra* witnesses, *Sāgara-nāgarāja-paripṛcchā* (T599), and *Wenhai* (《文海》) 97 Level-Tone rhymes and 11 Mixed Category classes.
- **Open-licensed linguistic resources:** `UniversalDependencies/UD_Tangut-MiCA` (CC-BY-SA), `semakosa/tangut-pronunciation-db` (`GX2024.11` and Gong Hwang-cherng `GHC`), BabelStone *Wenhai* index (Andrew West), `tinbreaker/tangut-text` open corpus, and `tangut_xhzd` open character/compound lexicons.

See [`data/corpus_manifest.json`](data/corpus_manifest.json) for exact per-source document counts and task splits.

---

### Model Weights (Hugging Face Hub · Apache-2.0)

All three merged BF16 checkpoints (`4.574B` parameters with the expanded `+6,176` Tangut vocabulary) are hosted on Hugging Face Hub for direct `from_pretrained()` loading:

| Stage | Hugging Face Repository | Notes |
| --- | --- | --- |
| **Stage 2 · CPT Base** | [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base) | Continually pretrained base for downstream Tangut fine-tuning |
| **Stage 3 · 7-Task SFT** | [`XiajieGuo/vyutpatti-tangut-4b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft) | Highest 5-task macro average (`43.90%`) and phonology (`84.67%`) |
| **Stage 4 · GRPO / RLVR** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr) | Highest parallel translation (`55.68%`) and CoNLL-U parsing (`24.43%`) |

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "XiajieGuo/vyutpatti-tangut-4b-sft"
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
  --hf-path XiajieGuo/vyutpatti-tangut-4b-sft \
  --mlx-path exports/vyutpatti-tangut-4b-sft-mlx-4bit \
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

**`Vyutpatti-Tangut-4B`** 是一套基於 `Qwen/Qwen3-4B` 的開源西夏語語言模型訓練與評測管線，涵蓋詞表擴充、繼續預訓練、多任務指令微調與可驗證強化學習四個階段，旨在為西夏語文學研究提供可復現的基座模型與自動化評測基準。

本專案全部訓練與評測均在單張 **NVIDIA A100-SXM4-40GB** GPU 上完成。倉庫內所有語料皆嚴格限定於公版歷史文獻與開放授權語言學資源（Apache-2.0 / CC-BY-SA / 公有領域），不納入受版權保護之現代專著、教材與商業辭書正文，以確保程式碼、資料集、評測基準與模型權重均可合規開源與獨立復現。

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

### 資料來源與授權規範

`data/` 目錄內所有資料均取自公版歷史文獻或開放授權語言學資料庫，不包含受版權保護之現代專著與商業辭書：

- **公版歷史文獻（11–14 世紀）**：《類林》、《新集碎金置掌文》、《俄藏 15 · 大般若波羅蜜多經》、居庸關雲臺東壁四語刻石（1345 年）、《心經》寫本、《海龍王經》（T599）以及《文海》平聲 97 韻與雜類 11 韻分類。
- **開放授權語言學資源**：`UniversalDependencies/UD_Tangut-MiCA`（CC-BY-SA）、`semakosa/tangut-pronunciation-db`（`GX2024.11` 與龔煌城擬音 `GHC`）、BabelStone《文海》索引（Andrew West）、`tinbreaker/tangut-text` 開放語料及 `tangut_xhzd` 開放字詞資料。

各來源篇數與任務切分明細見 [`data/corpus_manifest.json`](data/corpus_manifest.json)。

---

### 公開模型權重（Hugging Face Hub · Apache-2.0）

三個階段的完整合併 BF16 權重（`4.574B` 參數，內含 `+6,176` 原生西夏字詞表）皆已公開託管於 Hugging Face Hub，可直接以 `transformers` 的 `from_pretrained()` 載入：

| 訓練階段 | Hugging Face 模型倉庫 | 說明 |
| --- | --- | --- |
| **第二階段 · CPT 基座** | [`XiajieGuo/vyutpatti-tangut-4b-base`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-base) | 領域繼續預訓練基座，適合作為下游西夏任務微調起點 |
| **第三階段 · 七任務 SFT** | [`XiajieGuo/vyutpatti-tangut-4b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft) | 五項任務宏平均最高（`43.90%`）與音韻任務最高（`84.67%`） |
| **第四階段 · GRPO / RLVR** | [`XiajieGuo/vyutpatti-tangut-4b-rlvr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-rlvr) | 對勘翻譯（`55.68%`）與 CoNLL-U 依存句法（`24.43%`）最高 |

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
  --hf-path XiajieGuo/vyutpatti-tangut-4b-sft \
  --mlx-path exports/vyutpatti-tangut-4b-sft-mlx-4bit \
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
├── data/                                       # Open-licensed corpora, manifests & Tangut-Bench / 開放語料與評測集
└── eval_reports/                               # A100 training metrics & benchmark reports / A100 訓練紀錄與評測報告
```

---

## Citation, License & Contact / 引用、授權與聯絡方式

- **Author / 作者**：Xiajie Guo（Universität Hamburg / 漢堡大學，[xiajie.guo@studium.uni-hamburg.de](mailto:xiajie.guo@studium.uni-hamburg.de)）
- **Companion Workbench / 配套工作台**：[Vyutpatti · ཚིག་དོན་རིག་པ།](https://github.com/LeonieGUO/vyutpatti)（[Online Demo / 線上版](https://leonieguo.github.io/vyutpatti/)）
- **Citation / 引用**：請參考 [`CITATION.cff`](CITATION.cff)（GitHub 頁面上方亦可直接點選 *Cite this repository*）。
- **License / 授權**：程式碼與訓練管線採用 **Apache-2.0** 授權；衍生語料集遵循原上游授權（`UD_Tangut-MiCA` CC-BY-SA、`semakosa/tangut-pronunciation-db`、BabelStone 開放索引與公版歷史文獻）。
