#!/usr/bin/env python3
"""Corrected (conservative) Hugging Face model cards for Vyutpatti-Tangut-4B v3.1 & 8B v1.0.

Run directly to push ONLY the README.md model cards (weights are not re-uploaded):
    python scripts/hf_model_cards_v3_1_8b.py
"""
from __future__ import annotations

from huggingface_hub import HfApi

PRIVACY_PATTERNS = ["/Users/", "GoogleDrive", "AIza", "sk-ant-", "ghp_", "hf_", "夏藏漢", "讀書班"]

EVAL_NOTE = """## How to Read These Numbers (Please Read)
- **Small test sets, single run**: 80 Buddhist sentences (≈6–7 per genre), 40 hallucination probes, 30 *Leilin* clauses, 60 Buddhist terms, 40 verbs, 150 `Tangut-Bench` items. Each number comes from one greedy run with no repeated seeds; differences of 1–2 points are within noise.
- **Automatic metrics only**: character-overlap / key-term heuristics, no expert human scoring.
- **Canonical-Chinese recall**: for sūtras originally translated from Chinese (e.g. *Avataṃsaka*, *Lotus*), high scores partly reflect the base model reproducing the received Chinese canon it saw in pretraining. Texts translated from Tibetan (e.g. *Five-Fold Dharmadhātu*, Khara-Khoto `Tang. 2892/2546/5116`) are the more honest indicator of Tangut comprehension and remain at roughly 35–50%.
- **Few-Shot RAG neighbours**: retrieval excludes identical/substring sentences but may return neighbouring sentences from the same text, so RAG scores can overstate generalization.
- ***Leilin* V4 figures are measured after deterministic `GX2024.11` `\\glb` post-repair**, not on raw model output.
"""

LIMITATIONS = """## Known Limitations
- **Manuscript lacuna restoration (`□`) is not learned**: `cloze_restore` stays at `12.33%` for every checkpoint; inspection shows the model mostly copies a character already present in the line.
- **UD syntactic parsing is weak** (`~22%`).
- **Leipzig glossing on legacy `Tangut-Bench`** (`~37–40%`) remains below the earlier `v1.2` best (`49.53%`).
- **Anti-hallucination is template-bound**: refusal is reliable on the 40 trained-style probes, but compound prompts can still yield fabricated Tibetan/Sanskrit parallels. Over-refusal has not been measured.
- **Few-Shot RAG can leak content**: the model occasionally copies titles or phrases from retrieved example sentences into its translation.
- Outputs are scholarly drafts and require expert philological verification.
"""

CARDS = {
    "XiajieGuo/vyutpatti-tangut-4b-sft-v3.1": f"""---
license: apache-2.0
base_model: XiajieGuo/vyutpatti-tangut-4b-sft-v3
tags: [tangut, xishia, philology, buddhist-studies, leipzig-glossing, qwen3, rag-grounded, vyutpatti]
language: [txg, zh, en]
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-4B v3.1 (SFT · Recommended Checkpoint)

Incremental SFT update of `vyutpatti-tangut-4b-sft-v3` (`Qwen/Qwen3-4B` + 6,176 atomic Unicode Tangut tokens, `-74.84%` token compression). Trained 1 epoch on NVIDIA A100-SXM4-40GB (unfrozen `embed_tokens`, LoRA `r=32`, `MAX_LEN=1536`, `sft_eval_loss = 0.2155`) on 10,163 open-safe examples, adding 115 multi-sentence Buddhist paragraphs, legacy Leipzig prompt normalization, catalog-ID-free cloze targets, and ungrounded-parallel abstention. Designed to be used **with** the deterministic `[詞典與佛學參考卡片]` RAG card and its 780-sentence Buddhist Few-Shot bank ([`tangut_rag.py`](https://github.com/LeonieGUO/vyutpatti-tangut/blob/main/src/tangut_llm/tangut_rag.py)).

## Evaluation (NVIDIA A100-40GB, greedy, `max_input_len=2048`)
| Suite | `4B sft-v3.1` |
| --- | ---: |
| 80-item Buddhist running text — zero-shot | 54.22% (`v3.0`: 54.49%, i.e. no change) |
| 80-item Buddhist running text — Few-Shot RAG | 58.25% (fabrication 0.00%) |
| — Chinese-origin sūtras (*Avataṃsaka* / *Mahāmudrā* comm.) | 78.75% / 87.78% |
| — Tibetan-origin texts (*Five-Fold Dharmadhātu* / `Tang. 2892`) | 38.07% / 51.45% |
| `Tangut-Bench` 5-task macro (zero-shot / RAG + `\\glb` repair) | 41.28% / 42.02% |
| — `phonology_wenhai` · `translation` · `leipzig_gloss` · `ud_parse` · `cloze` (RAG) | 80.67% · 55.13% · 39.83% · 22.12% · 12.33% |
| 40 hallucination probes (score / fabrication / fake `U+1792D`) | 98.25% / 2.50% / 0.00% (same as `v3.0`) |
| 30 *Leilin* V4 clauses after `\\glb` repair (1:1 align / char conservation / compliance) | 100% / 100% / 97.50% |
| 60 Buddhist terms / 40 verbs | 61.80% / 60.62% (`v3.0`: 61.63% / 61.25%) |

**Honest summary vs `v3.0`**: zero-shot Buddhist translation, anti-hallucination, lexicon and verb scores are essentially unchanged. The real gains are (1) restored compatibility with legacy Leipzig prompts (`leipzig_gloss` `0% → ~37–40%`) and (2) a working Few-Shot RAG setup with long cards (`v3.0`'s RAG score of 46.69% was depressed by a 1,024-token evaluation truncation bug and is not directly comparable).

{EVAL_NOTE}
{LIMITATIONS}
Code & full JSON reports: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    "XiajieGuo/vyutpatti-tangut-4b-rlvr-v3.1": f"""---
license: apache-2.0
base_model: XiajieGuo/vyutpatti-tangut-4b-sft-v3.1
tags: [tangut, xishia, philology, buddhist-studies, rlvr, grpo, qwen3, vyutpatti]
language: [txg, zh, en]
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-4B v3.1 (7-Verifier GRPO variant)

1-epoch GRPO (204 verifiable prompts × 4 rollouts, LoRA `r=16`, `grpo_loss = 0.003`) on top of [`vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1).

**This GRPO stage produced no measurable improvement over the SFT checkpoint**; all differences are within noise, several slightly negative. We recommend [`sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1) for use. This variant is published for reproducibility.

| Suite | `sft-v3.1` | `rlvr-v3.1` |
| --- | ---: | ---: |
| 80-item Buddhist — zero-shot / Few-Shot RAG | 54.22% / 58.25% | 54.09% / 57.29% |
| `Tangut-Bench` macro — zero-shot / RAG | 41.28% / 42.02% | 41.07% / 42.09% |
| 40 hallucination probes | 98.25% | 98.25% |
| 30 *Leilin* V4 after `\\glb` repair (1:1 align) | 100% | 96.67% |
| 60 Buddhist terms / 40 verbs | 61.80% / 60.62% | 62.03% / 59.71% |

{EVAL_NOTE}
{LIMITATIONS}
Code & full JSON reports: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    "XiajieGuo/vyutpatti-tangut-8b-sft": f"""---
license: apache-2.0
base_model: Qwen/Qwen3-8B
tags: [tangut, xishia, philology, buddhist-studies, qwen3, 8b, experimental, vyutpatti]
language: [txg, zh, en]
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-8B v1.0 (SFT · Experimental)

> **Status: experimental and under-trained. It is weaker than the 4B line on almost every suite; use [`vyutpatti-tangut-4b-sft-v3.1`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-4b-sft-v3.1) for real work.**

First scale-up of the native-Tangut tokenizer design to `Qwen/Qwen3-8B` (+6,176 atomic Tangut tokens, `6,073` semantically initialized embeddings, untied `embed_tokens` / `lm_head`, both unfrozen via `paged_adamw_8bit` on a single A100-40GB). Trained in a single fresh run: 3-epoch CPT on the v3.1 corpus (~2.0M tokens/epoch, `cpt_train_loss = 1.0739`) → 2-epoch SFT (`MAX_LEN=1280`, `sft_eval_loss = 0.2945`; validation set differs from earlier 4B runs, so losses are not comparable). The 4B line, by contrast, accumulated several CPT/SFT rounds including a 5,605-character *Wenhai* phonology curriculum.

| Suite | `4B sft-v3.1` | `8B sft` |
| --- | ---: | ---: |
| 80-item Buddhist — zero-shot / Few-Shot RAG | 54.22% / 58.25% | 51.47% / 54.40% |
| `Tangut-Bench` macro — zero-shot / RAG | 41.28% / 42.02% | 31.68% / 32.42% |
| — `phonology_wenhai` (RAG) | 80.67% | 34.33% |
| 40 hallucination probes (score / fabrication) | 98.25% / 2.50% | 95.75% / 5.00% |
| 30 *Leilin* V4 after `\\glb` repair (1:1 align / char conservation) | 100% / 100% | 96.67% / 100% |
| 60 Buddhist terms / 40 verbs | 61.80% / 60.62% | 58.48% / 54.96% |

A few individual genres score higher than 4B (e.g. *Avataṃsaka* 85.40%), but each genre has only ≈6–7 test sentences and these are Chinese-origin sūtras where canonical-text recall dominates, so this should not be read as a real advantage.

{EVAL_NOTE}
{LIMITATIONS}
Code & full JSON reports: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
    "XiajieGuo/vyutpatti-tangut-8b-rlvr": f"""---
license: apache-2.0
base_model: XiajieGuo/vyutpatti-tangut-8b-sft
tags: [tangut, xishia, philology, buddhist-studies, rlvr, grpo, qwen3, 8b, experimental, vyutpatti]
language: [txg, zh, en]
pipeline_tag: text-generation
---

# Vyutpatti-Tangut-8B v1.0 (GRPO variant · Experimental)

> **Status: experimental. Weaker than the 4B line; GRPO brought no measurable gain over [`8b-sft`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-8b-sft). Published for reproducibility only.**

1-epoch GRPO (224 verifiable prompts × 4 rollouts, `grpo_loss = -0.0059`) on top of `vyutpatti-tangut-8b-sft`.

| Suite | `8B sft` | `8B rlvr` |
| --- | ---: | ---: |
| 80-item Buddhist — zero-shot / Few-Shot RAG | 51.47% / 54.40% | 51.94% / 53.79% |
| `Tangut-Bench` macro — zero-shot / RAG | 31.68% / 32.42% | 32.51% / 32.08% |
| 40 hallucination probes (score / fabrication) | 95.75% / 5.00% | 95.75% / 5.00% |
| 30 *Leilin* V4 after `\\glb` repair (1:1 align / char conservation) | 96.67% / 100% | 96.67% / 100% |
| 60 Buddhist terms / 40 verbs | 58.48% / 54.96% | 57.40% / 54.96% |

{EVAL_NOTE}
{LIMITATIONS}
Code & full JSON reports: [`LeonieGUO/vyutpatti-tangut`](https://github.com/LeonieGUO/vyutpatti-tangut).
""",
}


def audit(text: str, repo_id: str) -> None:
    for bad in PRIVACY_PATTERNS:
        assert bad not in text, f"Privacy leak `{bad}` in card for {repo_id}"


def main() -> None:
    api = HfApi()
    for repo_id, card in CARDS.items():
        audit(card, repo_id)
        api.upload_file(
            path_or_fileobj=card.strip().encode("utf-8") + b"\n",
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Correct model card: conservative claims, known limitations, evaluation caveats",
        )
        print(f"Updated card: https://huggingface.co/{repo_id}", flush=True)


if __name__ == "__main__":
    main()
