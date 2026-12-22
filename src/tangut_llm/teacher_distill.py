#!/usr/bin/env python3
"""
Cloud Teacher Model (14B / 32B) Synthetic Philological Distillation Engine for Google Colab (A100 / H100).

Uses spare monthly Google AI Ultra Colab Compute Units to run a high-capacity cloud teacher
(`Qwen/Qwen2.5-32B-Instruct` on H100 80GB or `Qwen/Qwen2.5-14B-Instruct` on A100 40GB)
with Best-of-N sampling + strict deterministic Tangut philological rejection sampling:

  1. Exact Tangut character conservation (0 hallucinated or dropped glyphs)
  2. Strict `<tok> | <GX2024.11> | <gloss>` + `FT:` line alignment
  3. Exact `GX2024.11` phonological verification against `gx2024_lookup.json`
  4. Canonical Yue Ji (*A Tangut Primer*) affix-hyphen compliance
  5. Zero-leakage filtering against `tangut_bench.jsonl` & any held-out test splits

Exports directly to TWO training formats:
  - `mlx_distill_train.jsonl`      -> ready to merge & train on Apple M4 16GB MLX 4-bit (`tangut-glosser`)
  - `tangut_llm_distill_sft.jsonl` -> ready for `tangut-llm` Stage 3 SFT & ablation matrix
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

TANGUT_CHAR_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")

YUEJI_SYSTEM_PROMPT = (
    "Tangut philologist (Yue Ji A Tangut Primer + GX2024.11). Segment into Yue Ji words: "
    "compounds together (`.` in reading); prefixes separate with trailing `-` "
    "(DIR1-, DIR2-, NEG-, PROH-, POT-, PL-); suffixes/enclitics separate with leading `-` "
    "(-OBJ, -GEN, -ERG, -LOC, -INE, -SUPE, -SUBE, -INS, -INS.CVB, -COM, -NMLZ, -PL, -INDF, "
    "-CAUS, -APPL, -PRF, -FUT, -PROG, -1SG, -2SG, -1PL); free particles no hyphen "
    "(TOP, FOC, QUOT, SFP, COP, COND, CONC, 1SG, 2SG). "
    "Format: `<tok> | <GX2024.11> | <gloss>` per line, then `FT: <translation>`."
)

TANGUT_LLM_SYSTEM_PROMPT = (
    "You are Vyutpatti-Tangut, an open-source philological language model specialized in "
    "Tangut (西夏語 / Xixia) historical linguistics, GX2024.11 & Gong Hwang-cherng phonology, "
    "Wenhai (《文海》) rhyme classification, Leipzig interlinear glossing, and Universal Dependencies syntax."
)

PREFIX_TAGS = {"DIR1-", "DIR2-", "NEG-", "PROH-", "POT-", "PL-"}
SUFFIX_TAGS = {
    "-OBJ", "-GEN", "-ERG", "-LOC", "-INE", "-SUPE", "-SUBE", "-INS", "-INS.CVB",
    "-COM", "-NMLZ", "-PL", "-INDF", "-CAUS", "-APPL", "-PRF", "-FUT", "-PROG",
    "-1SG", "-2SG", "-1PL",
}
FREE_PARTICLES = {"TOP", "FOC", "QUOT", "SFP", "COP", "COND", "CONC", "1SG", "2SG"}

CLOSED_CLASS_HINTS = {
    "𗤋": "NEG-/無",
    "𘖑": "NEG-",
    "𗗟": "PROH-",
    "𗗚": "DIR1-",
    "𗞞": "DIR1-",
    "𗰛": "DIR1-",
    "𗡼": "DIR1-",
    "𗗐": "DIR2-",
    "𗇋": "DIR2-",
    "𗓽": "DIR2-",
    "𗪚": "DIR2-",
    "𗅋": "-OBJ/-DAT",
    "𗷠": "-GEN",
    "𗹪": "-ERG/-INS",
    "𗀔": "-LOC/-SUPE",
    "𗗙": "-INE",
    "𗫥": "-COM",
    "𗢳": "-NMLZ",
    "𘆄": "-PL",
    "𗖌": "-INDF",
    "𗡜": "-1SG",
    "𗸀": "-2SG",
    "𗒉": "-1PL",
    "𘟂": "COP",
    "𘂆": "FOC/CONC",
    "𗫻": "TOP",
    "𗦇": "QUOT",
}


def load_gx_and_vocab(gx_path: Path, vocab_map_path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return `(gx_map, gloss_map)` mapping Tangut char -> GX2024.11 reading & concise gloss."""
    gx_map: Dict[str, str] = {}
    gloss_map: Dict[str, str] = {}
    if gx_path.exists():
        raw = json.loads(gx_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(v, str):
                    gx_map[k] = v
                elif isinstance(v, dict):
                    gx_map[k] = v.get("gx") or v.get("gx2024") or ""
                    if v.get("gloss"):
                        gloss_map[k] = str(v["gloss"])
    if vocab_map_path.exists():
        vdata = json.loads(vocab_map_path.read_text(encoding="utf-8"))
        entries = vdata.get("characters", []) if isinstance(vdata, dict) and isinstance(vdata.get("characters"), list) else vdata
        if isinstance(entries, list):
            for meta in entries:
                if not isinstance(meta, dict):
                    continue
                ch = str(meta.get("char") or "")
                if not ch:
                    continue
                if ch not in gx_map and meta.get("gx"):
                    gx_map[ch] = str(meta["gx"])
                if ch not in gloss_map:
                    zh = str(meta.get("zh") or meta.get("gloss_zh") or "").strip()
                    en = str(meta.get("en") or meta.get("gloss_en") or "").strip()
                    gloss_map[ch] = "/".join([x for x in (zh[:14], en[:16]) if x])
        elif isinstance(entries, dict):
            for ch, meta in entries.items():
                if not isinstance(meta, dict):
                    continue
                if ch not in gx_map and meta.get("gx"):
                    gx_map[ch] = str(meta["gx"])
                if ch not in gloss_map:
                    zh = str(meta.get("zh") or meta.get("gloss_zh") or "").strip()
                    en = str(meta.get("en") or meta.get("gloss_en") or "").strip()
                    gloss_map[ch] = "/".join([x for x in (zh[:14], en[:16]) if x])
    return gx_map, gloss_map


def build_lexicon_prompt(sentence: str, gx_map: Dict[str, str], gloss_map: Dict[str, str]) -> str:
    """Build a compact lexicon-augmented user prompt identical to `tangut-glosser` v4 format."""
    char_notes = []
    for ch in TANGUT_CHAR_RE.findall(sentence):
        gx = gx_map.get(ch, "???")
        hint = CLOSED_CLASS_HINTS.get(ch) or gloss_map.get(ch, "")
        hint_clean = hint.replace("\n", " ").strip()[:24]
        char_notes.append(f"{ch}({gx}:{hint_clean})" if hint_clean else f"{ch}({gx})")
    return (
        f"Tangut: {sentence}\n"
        f"Chars: {' '.join(char_notes)}\n"
        "Provide strict Yue Ji segmentation, exact GX2024.11 readings (`.` inside compounds; "
        "trailing `-` for prefixes; leading `-` for suffixes), Leipzig gloss, and a faithful `FT:` translation."
    )


def verify_teacher_candidate(
    candidate: str,
    input_sentence: str,
    gx_map: Dict[str, str],
) -> Tuple[float, Optional[Dict]]:
    """
    Deterministic philological verifier for Yue Ji `<tok> | <GX2024.11> | <gloss>` + `FT:` output.
    Returns `(score_in_0_1, parsed_dict_or_None)`.
    """
    raw_lines = [ln.strip() for ln in candidate.splitlines() if ln.strip()]
    rows: List[Tuple[str, str, str]] = []
    ft = ""
    for ln in raw_lines:
        if ln.startswith("FT:"):
            ft = ln[3:].strip()
            continue
        if "|" in ln:
            parts = [p.strip() for p in ln.split("|")]
            if len(parts) == 3 and parts[0] and parts[1] and parts[2]:
                rows.append((parts[0], parts[1], parts[2]))

    if not rows:
        return 0.0, None

    # 1. Exact Tangut character conservation (HARD GATE: must be 100% identical!)
    expected_chars = "".join(TANGUT_CHAR_RE.findall(input_sentence))
    pred_chars = "".join(TANGUT_CHAR_RE.findall("".join(r[0] for r in rows)))
    if not expected_chars or pred_chars != expected_chars:
        return 0.0, None

    score = 0.35  # Passed hard character conservation & 3-column structure

    # 2. Exact GX2024.11 reading verification (0.35)
    checked = matched = 0
    for tok, rd, _gl in rows:
        tchars = TANGUT_CHAR_RE.findall(tok)
        if not tchars:
            continue
        exp = [gx_map.get(c, "") for c in tchars]
        if all(exp):
            checked += 1
            rd_clean = rd.strip("-").replace("-", ".")
            if rd_clean == ".".join(exp):
                matched += 1
    if checked > 0:
        gx_acc = matched / checked
        score += 0.35 * gx_acc
    else:
        gx_acc = 0.0

    # 3. Canonical Yue Ji affix-hyphen consistency (0.15)
    affix_checks = affix_ok = 0
    for tok, rd, gl in rows:
        gl_u = gl.strip()
        if gl_u in PREFIX_TAGS:
            affix_checks += 1
            if rd.endswith("-") and len(TANGUT_CHAR_RE.findall(tok)) == 1:
                affix_ok += 1
        elif gl_u in SUFFIX_TAGS:
            affix_checks += 1
            if rd.startswith("-") and len(TANGUT_CHAR_RE.findall(tok)) == 1:
                affix_ok += 1
        elif gl_u in FREE_PARTICLES:
            affix_checks += 1
            if not rd.startswith("-") and not rd.endswith("-"):
                affix_ok += 1
    score += 0.15 * (affix_ok / affix_checks if affix_checks > 0 else 1.0)

    # 4. Non-empty faithful translation & no markdown artifacts (0.15)
    if ft and len(ft) >= 3 and "**" not in ft:
        score += 0.15

    clean_assistant = "\n".join(f"{t} | {r} | {g}" for t, r, g in rows) + f"\nFT: {ft}"
    return round(min(1.0, score), 4), {
        "rows": rows,
        "ft": ft,
        "gx_accuracy": round(gx_acc, 4),
        "clean_assistant": clean_assistant,
    }


def to_tangut_llm_gloss_block(sentence: str, parsed: Dict) -> str:
    """Convert verified Yue Ji rows into strict 5-line ```gloss block for `tangut-llm` SFT."""
    gla = " ".join(r[0] for r in parsed["rows"])
    glb = " ".join(r[1] for r in parsed["rows"])
    glc = " ".join(f"[{r[2]}]" for r in parsed["rows"])
    ft = parsed["ft"]
    return f"```gloss\n\\ex {sentence}\n\\gla {gla}\n\\glb {glb}\n\\glc {glc}\n\\ft {ft}\n```"


def collect_heldout_sentences(paths: List[Path]) -> Set[str]:
    """Collect all Tangut character sequences from benchmark / test splits to prevent leakage."""
    heldout: Set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            chars = "".join(TANGUT_CHAR_RE.findall(ln))
            if len(chars) >= 4:
                heldout.add(chars)
    return heldout


def extract_candidate_sentences(
    cpt_path: Path,
    heldout: Set[str],
    min_chars: int = 5,
    max_chars: int = 22,
    max_sentences: int = 1200,
) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    with cpt_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            text = obj.get("text", "")
            for seg in re.split(r"[\n。！？；，、\s|｜]+", text):
                seq = "".join(TANGUT_CHAR_RE.findall(seg))
                if not (min_chars <= len(seq) <= max_chars):
                    continue
                if seq in seen or any(seq in h or h in seq for h in heldout if len(h) >= 5):
                    continue
                seen.add(seq)
                out.append(seq)
                if len(out) >= max_sentences:
                    return out
    return out


def run_distillation(
    cpt_path: Path,
    gx_path: Path,
    vocab_map_path: Path,
    heldout_paths: List[Path],
    out_dir: Path,
    teacher_model: Optional[str] = None,
    max_sentences: int = 800,
    best_of_n: int = 4,
    batch_size: int = 4,
    min_score: float = 0.90,
    load_in_4bit: bool = False,
    log_path: Optional[Path] = None,
) -> Dict:
    import sys
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("a", encoding="utf-8", buffering=1)

        class _Tee:
            def __init__(self, orig, fh):
                self._orig, self._fh = orig, fh

            def write(self, msg):
                self._orig.write(msg)
                self._fh.write(msg)
                self._fh.flush()

            def flush(self):
                self._orig.flush()
                self._fh.flush()

        sys.stdout = _Tee(sys.stdout, log_fh)
        sys.stderr = _Tee(sys.stderr, log_fh)

    assert torch.cuda.is_available(), "CUDA GPU required for 14B/32B cloud teacher distillation!"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if not teacher_model:
        teacher_model = "Qwen/Qwen2.5-32B-Instruct" if vram_gb >= 70 else "Qwen/Qwen2.5-14B-Instruct"

    t0 = time.time()
    gx_map, gloss_map = load_gx_and_vocab(gx_path, vocab_map_path)
    heldout = collect_heldout_sentences(heldout_paths)
    sentences = extract_candidate_sentences(cpt_path, heldout, max_sentences=max_sentences)

    out_dir.mkdir(parents=True, exist_ok=True)
    mlx_path = out_dir / "mlx_distill_train.jsonl"
    sft_path = out_dir / "tangut_llm_distill_sft.jsonl"
    seen_path = out_dir / "processed_sentences.txt"
    status_path = out_dir / "distill_status.json"

    already_seen: Set[str] = set()
    if seen_path.exists():
        already_seen = {ln.strip() for ln in seen_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    remaining = [s for s in sentences if s not in already_seen]
    prior_kept = sum(1 for _ in mlx_path.open("r", encoding="utf-8")) if mlx_path.exists() else 0

    print("=" * 72, flush=True)
    print(f"==> Teacher: {teacher_model} (VRAM={vram_gb:.1f} GB, 4bit={load_in_4bit}, bs={batch_size}, N={best_of_n})", flush=True)
    print(f"==> Candidates: {len(sentences)} total | {len(already_seen)} resumed | {len(remaining)} remaining | prior_kept={prior_kept}", flush=True)
    print("=" * 72, flush=True)

    if not remaining:
        summary = {
            "status": "done",
            "teacher_model": teacher_model,
            "attempted_sentences": len(sentences),
            "verified_kept": prior_kept,
            "mlx_distill_train": str(mlx_path),
            "tangut_llm_distill_sft": str(sft_path),
        }
        status_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary

    tok = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    mkw = {"device_map": "auto", "trust_remote_code": True}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        mkw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        mkw["dtype" if "dtype" in sig.parameters else "torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(teacher_model, **mkw)
    model.eval()

    kept = prior_kept
    done_cnt = len(already_seen)
    total_score = 0.0
    newly_kept = 0

    with (
        mlx_path.open("a", encoding="utf-8", buffering=1) as f_mlx,
        sft_path.open("a", encoding="utf-8", buffering=1) as f_sft,
        seen_path.open("a", encoding="utf-8", buffering=1) as f_seen,
    ):
        for b_start in range(0, len(remaining), batch_size):
            batch_sents = remaining[b_start : b_start + batch_size]
            user_prompts = [build_lexicon_prompt(s, gx_map, gloss_map) for s in batch_sents]
            chat_strs = [
                tok.apply_chat_template(
                    [
                        {"role": "system", "content": YUEJI_SYSTEM_PROMPT},
                        {"role": "user", "content": up},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for up in user_prompts
            ]
            enc = tok(chat_strs, return_tensors="pt", padding=True).to(model.device)
            padded_in_len = enc["input_ids"].shape[1]

            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=320,
                    do_sample=True,
                    temperature=0.45,
                    top_p=0.9,
                    num_return_sequences=best_of_n,
                    pad_token_id=tok.eos_token_id,
                )

            for bi, (sent, user_prompt) in enumerate(zip(batch_sents, user_prompts)):
                best_score = -1.0
                best_parsed = None
                slice_seqs = gen[bi * best_of_n : (bi + 1) * best_of_n]
                for seq_ids in slice_seqs:
                    cand = tok.decode(seq_ids[padded_in_len:], skip_special_tokens=True).strip()
                    sc, parsed = verify_teacher_candidate(cand, sent, gx_map)
                    if parsed is not None and sc > best_score:
                        best_score = sc
                        best_parsed = parsed

                done_cnt += 1
                f_seen.write(sent + "\n")
                if best_parsed is not None and best_score >= min_score:
                    kept += 1
                    newly_kept += 1
                    total_score += best_score
                    mlx_rec = {
                        "messages": [
                            {"role": "system", "content": YUEJI_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": best_parsed["clean_assistant"]},
                        ],
                        "meta": {
                            "source": "cloud_teacher_distill",
                            "teacher": teacher_model,
                            "verifier_score": best_score,
                            "gx_accuracy": best_parsed["gx_accuracy"],
                        },
                    }
                    f_mlx.write(json.dumps(mlx_rec, ensure_ascii=False) + "\n")

                    sft_rec = {
                        "task": "leipzig_gloss",
                        "source": "cloud_teacher_distill",
                        "verifier_score": best_score,
                        "messages": [
                            {"role": "system", "content": TANGUT_LLM_SYSTEM_PROMPT},
                            {"role": "user", "content": f"請依 Yue Ji 標準與 GX2024.11 擬音對以下西夏文句子進行分詞與 1 對 1 萊比錫標註：\n{sent}"},
                            {"role": "assistant", "content": to_tangut_llm_gloss_block(sent, best_parsed)},
                        ],
                    }
                    f_sft.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")

            f_mlx.flush()
            f_sft.flush()
            f_seen.flush()

            if done_cnt % 20 < batch_size or done_cnt >= len(sentences):
                rate = 100.0 * kept / max(1, done_cnt)
                elapsed = time.time() - t0
                print(f"    [{done_cnt}/{len(sentences)}] Verified kept: {kept} ({rate:.1f}%), elapsed={elapsed:.0f}s", flush=True)
                status_path.write_text(
                    json.dumps(
                        {
                            "status": "running",
                            "teacher_model": teacher_model,
                            "done": done_cnt,
                            "total": len(sentences),
                            "verified_kept": kept,
                            "acceptance_rate": round(kept / max(1, done_cnt), 4),
                            "elapsed_seconds": round(elapsed, 1),
                            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

    summary = {
        "status": "done",
        "teacher_model": teacher_model,
        "attempted_sentences": len(sentences),
        "verified_kept": kept,
        "acceptance_rate": round(kept / max(1, len(sentences)), 4),
        "avg_verifier_score": round(total_score / max(1, newly_kept), 4),
        "min_score_threshold": min_score,
        "best_of_n": best_of_n,
        "batch_size": batch_size,
        "elapsed_seconds": round(time.time() - t0, 1),
        "mlx_distill_train": str(mlx_path),
        "tangut_llm_distill_sft": str(sft_path),
    }
    (out_dir / "distill_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    status_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Cloud 14B/32B Teacher Distillation with Deterministic Tangut Verifier.")
    ap.add_argument("--cpt", type=Path, required=True)
    ap.add_argument("--gx", type=Path, required=True)
    ap.add_argument("--vocab-map", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, nargs="*", default=[])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--teacher-model", default=None)
    ap.add_argument("--max-sentences", type=int, default=800)
    ap.add_argument("--best-of-n", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--min-score", type=float, default=0.90)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--log-file", type=Path, default=None)
    args = ap.parse_args()

    res = run_distillation(
        cpt_path=args.cpt,
        gx_path=args.gx,
        vocab_map_path=args.vocab_map,
        heldout_paths=args.heldout,
        out_dir=args.out_dir,
        teacher_model=args.teacher_model,
        max_sentences=args.max_sentences,
        best_of_n=args.best_of_n,
        batch_size=args.batch_size,
        min_score=args.min_score,
        load_in_4bit=args.load_in_4bit,
        log_path=args.log_file,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
