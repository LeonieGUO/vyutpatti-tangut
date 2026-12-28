#!/usr/bin/env python3
"""
RAG-Grounded & Deterministically Post-Verified Inference CLI for `Vyutpatti-Tangut-4B v3.0`.

Automatically injects `[詞典與佛學參考卡片]` (Buddhist Lexicon v2.3, Tangut Verbinator v3.2,
words.json, GX2024.11 phonology) before generation, and deterministically verifies/repairs
`\\glb` GX2024.11 readings & flags potential hallucinations after generation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tangut_llm.rewards import detect_hallucination_flags
from tangut_llm.tangut_rag import (
    SYSTEM_PROMPT_V3,
    TangutLexiconGrounder,
    wrap_prompt_with_card,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="RAG-grounded Tangut LLM inference with deterministic GLB verification.")
    ap.add_argument("--model", required=True, help="Local checkpoint path or Hugging Face repo ID")
    ap.add_argument("--text", required=True, help="Tangut Unicode sentence or passage")
    ap.add_argument("--mode", choices=["gloss", "translate"], default="gloss")
    ap.add_argument("--no-rag", action="store_true", help="Disable deterministic reference card injection")
    ap.add_argument("--dict-root", type=Path, default=Path.home() / ".gemini/antigravity/scratch/Tangut-dictionary")
    ap.add_argument("--gx-lookup", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "gx2024_lookup.json")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    grounder = TangutLexiconGrounder.from_dirs(dict_root=args.dict_root, gx_lookup_path=args.gx_lookup)
    if args.mode == "gloss":
        base_prompt = (
            "請對以下西夏文句子進行嚴格一對一對齊的 V4 萊比錫四行語法標註（```gloss 區塊），"
            f"並在 \\ft 行以曉暢準確的現代漢語翻譯（保留既定佛教專有名詞）：\n{args.text}"
        )
    else:
        base_prompt = (
            "請將以下西夏文句子翻譯為曉暢準確的現代漢語（保留既定佛教專有名詞，嚴禁編造未提供的藏梵原文）：\n"
            f"{args.text}"
        )

    card = "" if args.no_rag else grounder.build_reference_card(args.text)
    user_prompt = wrap_prompt_with_card(base_prompt, card) if card else base_prompt

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map="auto", torch_dtype=dt, trust_remote_code=True)
    model.eval()

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_V3},
        {"role": "user", "content": user_prompt},
    ]
    try:
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    enc = tok(prompt_str, return_tensors="pt").to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    raw_out = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    if args.mode == "gloss":
        ver = grounder.verify_and_repair_gloss(raw_out, args.text)
        final_out = ver["text"]
        diag = {
            "aligned": ver["aligned"],
            "char_conserved": ver["char_conserved"],
            "glb_fixes": ver["glb_fixes"],
            "hallucination_flags": detect_hallucination_flags(final_out, prompt=user_prompt, allow_tib_skt=False),
        }
    else:
        final_out = raw_out
        diag = {
            "hallucination_flags": detect_hallucination_flags(final_out, prompt=user_prompt, allow_tib_skt=False),
        }

    print(final_out)
    print("\n--- Grounding & Anti-Hallucination Diagnostics ---")
    print(json.dumps(diag, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
