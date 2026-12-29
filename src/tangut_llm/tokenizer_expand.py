"""
Tangut-Native Tokenizer Expansion & Semantic/Phonological Embedding Initialization.

Problem with all stock open-source LLMs (Qwen2.5, Qwen3, Llama, Gemma):
  Unicode Tangut characters (U+17000-U+187FF, U+18D00-U+18D7F) are NOT in their
  BPE vocabularies, so every single Tangut ideograph fragments into 3-4 UTF-8 bytes
  (byte fallback). This inflates sequence lengths by ~3.5x and destroys single-glyph
  semantic and morphological integrity.

Solution:
  1. Add all attested Unicode Tangut characters (6,175 graphs from open Unicode/
     semakosa/tinbreaker inventories + iteration mark U+16FE0) as atomic tokens so
     1 Tangut character == 1 token (~70% token reduction on Tangut text!).
  2. Semantically initialize each new token's input (`embed_tokens`) and output
     (`lm_head`) vectors by averaging the base model's existing embeddings of that
     character's Chinese gloss, English gloss, and GX2024.11 phonological description,
     scaled to match the base embedding norm distribution (plus tiny isotropic noise
     for homographs). This eliminates cold-start random embedding instability during CPT.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

TANGUT_CHAR_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")


def load_vocab_init_map(map_path: Path) -> List[Dict]:
    data = json.loads(map_path.read_text(encoding="utf-8"))
    return data["characters"] if isinstance(data, dict) else data


def measure_compression(tokenizer, texts: List[str]) -> Dict[str, float]:
    total_tchars = 0
    total_tokens = 0
    for txt in texts:
        tchars = TANGUT_CHAR_RE.findall(txt)
        if not tchars:
            continue
        pure = "".join(tchars)
        ids = tokenizer.encode(pure, add_special_tokens=False)
        total_tchars += len(pure)
        total_tokens += len(ids)
    ratio = total_tokens / max(1, total_tchars)
    return {
        "tangut_chars_measured": total_tchars,
        "encoded_tokens": total_tokens,
        "tokens_per_tangut_char": round(ratio, 4),
    }


def expand_tokenizer_and_model(
    base_model_id: str,
    vocab_map_path: Path,
    out_dir: Path,
    *,
    tokenizer_only: bool = False,
    torch_dtype: str = "bfloat16",
    pad_to_multiple_of: int = 64,
) -> Dict:
    """Expand HF tokenizer (and optionally resize + semantically init model weights)."""
    from transformers import AutoTokenizer

    entries = load_vocab_init_map(vocab_map_path)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    orig_vocab_size = len(tokenizer)

    # Measure pre-expansion compression on sample Tangut text
    sample_texts = ["".join(e["char"] for e in entries[i : i + 20]) for i in range(0, min(600, len(entries)), 20)]
    before_stats = measure_compression(tokenizer, sample_texts)

    # Add atomic Tangut glyph tokens (as regular added tokens, NOT special tokens, so BPE never splits them
    # and they remain trainable normal vocabulary entries)
    existing = set(tokenizer.get_vocab().keys())
    new_tokens = [e["char"] for e in entries if e["char"] not in existing]
    num_added = tokenizer.add_tokens(new_tokens, special_tokens=False)
    after_stats = measure_compression(tokenizer, sample_texts)

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))

    report = {
        "base_model": base_model_id,
        "orig_vocab_size": orig_vocab_size,
        "new_tokens_added": num_added,
        "final_vocab_size": len(tokenizer),
        "before_expansion": before_stats,
        "after_expansion": after_stats,
        "compression_gain_pct": round(
            (1.0 - after_stats["tokens_per_tangut_char"] / max(1e-6, before_stats["tokens_per_tangut_char"])) * 100.0,
            2,
        ),
    }

    if tokenizer_only:
        (out_dir / "tangut_expansion_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report

    import inspect
    import torch
    from transformers import AutoModelForCausalLM

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    mkw = {"trust_remote_code": True}
    dt = dtype_map.get(torch_dtype, torch.bfloat16)
    if "dtype" in sig.parameters:
        mkw["dtype"] = dt
    else:
        mkw["torch_dtype"] = dt
    model = AutoModelForCausalLM.from_pretrained(base_model_id, **mkw)

    old_in_emb = model.get_input_embeddings().weight.detach().float().clone()
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    old_out_emb = None if tied else model.get_output_embeddings().weight.detach().float().clone()

    base_in_mean = old_in_emb.mean(dim=0)
    base_in_norm = old_in_emb.norm(dim=1).mean()
    base_out_mean = None if tied else old_out_emb.mean(dim=0)
    base_out_norm = None if tied else old_out_emb.norm(dim=1).mean()

    # Resize token embeddings padded to tensor-core-friendly multiple of 64
    model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=pad_to_multiple_of)

    # Semantic + phonological guided initialization for every added Tangut character
    in_weight = model.get_input_embeddings().weight
    out_weight = model.get_output_embeddings().weight
    g = torch.Generator().manual_seed(42)
    semantic_hits = 0

    with torch.no_grad():
        for e in entries:
            tok = e["char"]
            tid = tokenizer.convert_tokens_to_ids(tok)
            if tid is None or tid < orig_vocab_size:
                continue
            hint = (e.get("init_hint") or "").strip()
            hint_ids: List[int] = []
            if hint:
                # Encode using ONLY original vocabulary IDs
                raw_ids = tokenizer.encode(hint, add_special_tokens=False)
                hint_ids = [i for i in raw_ids if 0 <= i < orig_vocab_size]

            if hint_ids:
                semantic_hits += 1
                vec_in = old_in_emb[hint_ids].mean(dim=0)
                vec_in = vec_in / (vec_in.norm() + 1e-8) * base_in_norm
                vec_in = 0.85 * vec_in + 0.15 * base_in_mean
            else:
                vec_in = base_in_mean.clone()

            noise_in = torch.randn(vec_in.shape, generator=g) * (base_in_norm * 0.015)
            in_weight[tid].copy_((vec_in + noise_in).to(in_weight.dtype))

            if not tied and old_out_emb is not None and base_out_mean is not None and base_out_norm is not None:
                if hint_ids:
                    vec_out = old_out_emb[hint_ids].mean(dim=0)
                    vec_out = vec_out / (vec_out.norm() + 1e-8) * base_out_norm
                    vec_out = 0.85 * vec_out + 0.15 * base_out_mean
                else:
                    vec_out = base_out_mean.clone()
                noise_out = torch.randn(vec_out.shape, generator=g) * (base_out_norm * 0.015)
                out_weight[tid].copy_((vec_out + noise_out).to(out_weight.dtype))

    model.save_pretrained(str(out_dir))
    report["semantic_initialized_tokens"] = semantic_hits
    report["padded_vocab_size"] = int(in_weight.shape[0])
    report["tied_embeddings"] = tied
    (out_dir / "tangut_expansion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Expand open-source LLM tokenizer & embeddings with native Tangut glyphs.")
    ap.add_argument("--base-model", required=True, help="Hugging Face model ID or local path (e.g. Qwen/Qwen3-4B)")
    ap.add_argument("--vocab-map", type=Path, required=True, help="Path to tangut_vocab_init_map.json")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for expanded tokenizer/model")
    ap.add_argument("--tokenizer-only", action="store_true", help="Only expand & benchmark tokenizer without loading weights")
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    args = ap.parse_args()

    rep = expand_tokenizer_and_model(
        args.base_model,
        args.vocab_map,
        args.out_dir,
        tokenizer_only=args.tokenizer_only,
        torch_dtype=args.dtype,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
