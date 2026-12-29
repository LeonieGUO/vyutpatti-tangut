#!/usr/bin/env python3
"""Sanitized Hugging Face publisher for Vyutpatti-Tangut-4B v3.1 & Vyutpatti-Tangut-8B v1.0."""
from __future__ import annotations

import os
from pathlib import Path
from huggingface_hub import HfApi

COLLECTION_SLUG = "XiajieGuo/vyutpatti-tangut-philology-suite-6b2f81106960db7e8e54f00f"
PRIVACY_PATTERNS = ["/Users/", "GoogleDrive", "AIza", "sk-ant-", "ghp_", "hf_", "夏藏漢", "讀書班"]

MODEL_SPECS = [
    (
        "vyutpatti-tangut-4b-sft-v3.1",
        "XiajieGuo/vyutpatti-tangut-4b-sft-v3.1",
        "XiajieGuo/vyutpatti-tangut-4b-sft-v3",
        """---
license: apache-2.0
base_model: XiajieGuo/vyutpatti-tangut-4b-sft-v3
tags:
  - tangut
  - xishia
  - philology
  - buddhist-studies
  - leipzig-glossing
  - qwen3
  - rag-grounded
  - vyutpatti
language:
  - txg
  - zh
  - en
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-4B v3.1 (SFT · Overall Flagship)

**`Vyutpatti-Tangut-4B v3.1 (SFT)`** is the overall flagship checkpoint of the **Vyutpatti-Tangut** open-source Tangut-native philology LLM suite (`Qwen/Qwen3-4B` + **6,176 atomic Unicode 16.0 Tangut tokens**, `-74.84%` token compression, trained on **NVIDIA A100-SXM4-40GB** with unfrozen `embed_tokens` and `MAX_LEN=1536`).

## Key Upgrades over `v3.0`
- **Few-Shot Buddhist RAG Grounding**: Paired with a 780-sentence strictly train-only public-domain Buddhist parallel bank (`buddhist_fewshot_bank.json`) and `max_input_len=2048`, lifting **80-item multi-genre Buddhist running-text translation** from `46.69%` (`v3.0 RAG`) / `54.49%` (`v3.0 ZS`) to **`58.25%`** (**`0.00%` fabrication**): *Mahāmudrā Commentary* **`87.78%`**, *Avataṃsaka Sutra* **`78.75%`**, *Pramāṇa* (*Sibian Rumen Mingshi*) **`74.46%`**, *Aṣṭasāhasrikā* §97 **`66.80%`**, *Naropa Six Yogas* **`59.01%`**, Khara-Khoto `Tang. 2892/2546/5116` **`51.45%`**.
- **Paragraph-Level Buddhist Discourse**: Incorporates 115 multi-sentence (2–3 consecutive sentence) Buddhist passages across CPT (`55.95%` Buddhist Tangut chars) and SFT (`sft_eval_loss = 0.2155`).
- **Full `Tangut-Bench` Recovery**: Legacy Leipzig prompt normalization restores `leipzig_gloss` from `0.00% -> 39.83%` (RAG + deterministic `GX2024.11` `\\glb` repair), achieving **`42.02%`** 5-task macro average (`phonology 80.67%`, `translation 55.13%`).
- **Near-Zero Hallucination**: **`98.25%`** on 40 adversarial hallucination probes (**`100.00%`** catalog-ID discipline, **`0.00%`** fake `U+1792D`, **`100.00%`** calibrated abstention, `2.50%` fabrication).
- **Strict V4 Leipzig & Modern Chinese**: **`100.00%`** valid gloss, **`100.00%`** 1:1 alignment, **`100.00%`** character conservation, **`0.00%`** boilerplate / faux-classical prose / legacy V3 tags on 30 held-out *Leilin* V4 clauses (`97.50%` compliance).
- **100% Open-Safe**: Compiled strictly from public-domain historical texts and openly licensed linguistic databases (Apache-2.0 / CC BY-SA 4.0 / Public Domain).

Source code, deterministic RAG grounder (`tangut_rag.py`), and evaluation reports: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    ),
    (
        "vyutpatti-tangut-4b-rlvr-v3.1",
        "XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1",
        "XiajieGuo/vyutpatti-tangut-4b-sft-v3.1",
        """---
license: apache-2.0
base_model: XiajieGuo/vyutpatti-tangut-4b-sft-v3.1
tags:
  - tangut
  - xishia
  - philology
  - buddhist-studies
  - rlvr
  - grpo
  - qwen3
  - vyutpatti
language:
  - txg
  - zh
  - en
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-4B v3.1 (7-Verifier RLVR / GRPO)

7-verifier philological GRPO refinement (`grpo_loss = 0.003`, 204 verifiable prompts × 4 rollouts on NVIDIA A100-SXM4-40GB) of **[`XiajieGuo/vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1)**.

## Evaluation Highlights
- **`Tangut-Bench` 5-Task Macro Avg (Few-Shot RAG + GLB Repair)**: **`42.09%`** (`phonology_wenhai 80.67%`, `translation 55.21%`, `leipzig_gloss 39.80%`, `ud_parse 22.48%`, `cloze_restore 12.33%`)
- **Held-Out Buddhist Lexicon v2.3 (60 terms)**: **`62.03%`** (all-time high)
- **40-Item Anti-Hallucination Probes**: **`98.25%`** (`catalog_id 100.00%`, `fake_u1792d 0.00%`, `calibrated_abstention 100.00%`)
- **80-Item Multi-Genre Buddhist Running-Text (Few-Shot RAG)**: **`57.29%`** (`0.00%` fabrication)
- **30-Item Held-Out *Leilin* V4**: **`100.00%`** valid gloss & character conservation, **`0.00%`** boilerplate / archaic prose / legacy V3 tags (`97.50%` compliance)

Source code & full evaluation JSONs: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    ),
    (
        "vyutpatti-tangut-8b-sft",
        "XiajieGuo/vyutpatti-tangut-8b-sft",
        "Qwen/Qwen3-8B",
        """---
license: apache-2.0
base_model: Qwen/Qwen3-8B
tags:
  - tangut
  - xishia
  - philology
  - buddhist-studies
  - leipzig-glossing
  - qwen3
  - 8b
  - vyutpatti
language:
  - txg
  - zh
  - en
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-8B v1.0 (SFT · Native Tangut 8B Foundation)

**`Vyutpatti-Tangut-8B v1.0 (SFT)`** scales the **Vyutpatti-Tangut** native-tokenizer architecture to **`Qwen/Qwen3-8B`** with **+6,176 atomic Unicode 16.0 Tangut character tokens** (`3.975 -> 1.000` tok/char, **`-74.84%`** compression, `6,073` semantically initialized embeddings, `tied_embeddings=false`). Both `embed_tokens` and `lm_head` were fully unfrozen (`1.468B` trainable params via BF16 LoRA + `paged_adamw_8bit`) on **NVIDIA A100-SXM4-40GB** across 3-epoch Buddhist+Paragraph CPT (`6.02M` tokens, `55.95%` Buddhist chars, `cpt_train_loss = 1.0739`) and 2-epoch unified v3.1 SFT (`10,163` examples, `sft_eval_loss = 0.2945`).

## Evaluation Highlights (`v1_0_8b_summary.json`)
- **80-Item Multi-Genre Buddhist Running-Text (Few-Shot RAG)**: **`54.40%`** (`1.25%` fabrication), excelling on major Mahāyāna & Tantric sūtras: *Mahāmudrā Commentary* **`87.11%`**, *Avataṃsaka Sutra* **`85.40%`** (`+6.65 pts` over `4B v3.1`), *Naropa Six Yogas* **`67.21%`** (`+8.20 pts` over `4B v3.1`), *Pramāṇa* **`59.99%`**, *Five-Fold Dharmadhātu* **`41.06%`**.
- **40-Item Anti-Hallucination Probes**: **`95.75%`** (`0.00%` fake `U+1792D`, **`100.00%`** calibrated abstention, `5.00%` fabrication).
- **30-Item Held-Out *Leilin* V4 (RAG + GLB Repair)**: **`100.00%`** valid gloss & character conservation, **`96.67%`** exact 1:1 alignment, **`0.00%`** boilerplate / archaic prose / legacy V3 tags (`97.17%` V4 compliance).
- **`Tangut-Bench` (Few-Shot RAG + GLB Repair)**: `translation 54.37%`, `leipzig_gloss 38.84%`, `ud_parse 22.21%`, `cloze_restore 12.33%`, `phonology_wenhai 34.33%` (trained on the compact 1,610-item phonology slice vs `4B`'s 5,605-character *Wenhai* curriculum).
- **100% Open-Safe** (Apache-2.0 / CC BY-SA 4.0 / Public Domain).

Source code & full evaluation JSONs: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    ),
    (
        "vyutpatti-tangut-8b-rlvr",
        "XiajieGuo/vyutpatti-tangut-8b-rlvr",
        "XiajieGuo/vyutpatti-tangut-8b-sft",
        """---
license: apache-2.0
base_model: XiajieGuo/vyutpatti-tangut-8b-sft
tags:
  - tangut
  - xishia
  - philology
  - buddhist-studies
  - rlvr
  - grpo
  - qwen3
  - 8b
  - vyutpatti
language:
  - txg
  - zh
  - en
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-8B v1.0 (7-Verifier RLVR / GRPO)

7-verifier philological GRPO refinement (`grpo_loss = -0.0059`, 224 verifiable prompts × 4 rollouts on NVIDIA A100-SXM4-40GB) of **[`XiajieGuo/vyutpatti-tangut-8b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft)**.

## Evaluation Highlights (`v1_0_8b_summary.json`)
- **80-Item Multi-Genre Buddhist Running-Text**: **`53.79%`** (Few-Shot RAG, `1.25%` fabrication) / **`51.94%`** (Zero-Shot, `1.25%` fabrication), reaching **`87.31%`** on *Avataṃsaka Sutra* (Zero-Shot, highest across all models!), **`87.11%`** on *Mahāmudrā Commentary*, **`66.55%`** on *Naropa Six Yogas*, **`62.52%`** on *Pramāṇa*, and **`41.71%`** on *Five-Fold Dharmadhātu*.
- **40-Item Anti-Hallucination Probes**: **`95.75%`** (`0.00%` fake `U+1792D`, **`100.00%`** calibrated abstention).
- **30-Item Held-Out *Leilin* V4 (RAG + GLB Repair)**: **`100.00%`** valid gloss & character conservation, **`96.67%`** 1:1 alignment, **`0.00%`** boilerplate / archaic prose / legacy V3 tags (`97.17%` V4 compliance, `80.44%` grounded RLVR score).
- **`Tangut-Bench` (Few-Shot RAG + GLB Repair)**: `translation 53.59%`, `leipzig_gloss 38.69%`, `ud_parse 22.43%`, `cloze_restore 12.33%`.

Source code & full evaluation JSONs: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    ),
]


def audit_dir(folder: Path) -> None:
    for p in folder.iterdir():
        if p.is_file() and p.suffix in (".json", ".md", ".jinja", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in PRIVACY_PATTERNS:
                assert bad not in txt, f"PRIVACY LEAK `{bad}` detected in {folder.name}/{p.name}!"


def main() -> None:
    ckpt_root = Path(os.environ["TANGUT_CKPT_ROOT"])
    api = HfApi()
    for local_name, repo_id, _, card_md in MODEL_SPECS:
        folder = ckpt_root / local_name
        assert (folder / "config.json").exists(), f"Missing checkpoint: {folder}"
        (folder / "README.md").write_text(card_md.strip() + "\n", encoding="utf-8")
        audit_dir(folder)
        print(f"==> Auditing OK. Uploading {local_name} -> https://huggingface.co/{repo_id} ...", flush=True)
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            folder_path=str(folder),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Publish sanitized {local_name} (Apache-2.0)",
        )
        try:
            api.add_collection_item(
                collection_slug=COLLECTION_SLUG,
                item_id=repo_id,
                item_type="model",
                exists_ok=True,
            )
            print(f"    Pinned {repo_id} in Flagship Collection!", flush=True)
        except Exception as exc:
            print(f"    Collection pin note for {repo_id}: {exc}", flush=True)
    print("ALL 4 SANITIZED FLAGSHIP MODELS PUBLISHED TO HUGGING FACE!", flush=True)


if __name__ == "__main__":
    main()
