r"""
Deterministic Philological Verifiers & Reward Functions for RLVR / GRPO Training.

Inspired by reasoning-model verifiable RL (think -> verify -> self-correct), these
pure-Python deterministic reward functions evaluate Tangut model completions without
needing an external LLM judge:
  1. `leipzig_alignment_reward` : Strict 1-to-1 `\gla` / `\glb` / `\glc` token alignment,
                                  exact Tangut character conservation vs `\ex`, and
                                  GX2024.11 phonological table accuracy.
  2. `phonology_lookup_reward`  : Exact match on GX2024.11 / GHC / Wenhai rhyme lookups.
  3. `cloze_restoration_reward` : Exact & Top-K restoration of masked `[□]` Tangut glyphs
                                  in classical manuscripts.
  4. `ud_syntax_reward`         : Valid CoNLL-U format, single root tree, valid UPOS/DEPREL,
                                  and gold attachment / UPOS overlap.
  5. `reasoning_format_reward`  : Mild structural bonus for clean `<think>...</think>`
                                  philological reasoning before final answer.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

TANGUT_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")

VALID_UPOS = {
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
}

CANONICAL_PREFIXES = {"DIR1-", "DIR2-", "NEG-", "PROH-", "POT-", "APPR-"}
CANONICAL_SUFFIXES = {
    "-1SG", "-2SG", "-1PL", "-2PL", "-1DU", "-2DU", "-AGR",
    "-CAUS", "-APPL", "-PRF", "-PROG", "-FUT", "-NEC", "-APPR",
}
CANONICAL_ENCLITICS = {
    "=OBJ", "=ACC", "=GEN", "=ERG", "=INS", "=INS.CVB", "=LOC", "=LOC.CVB",
    "=INE", "=INE.CVB", "=SUPE", "=SUBE", "=COM", "=CMPR",
    "=TOP", "=FOC", "=COND", "=CONC", "=CVB", "=TMP",
    "=SFP", "=SFP:Q", "=NMLZ", "=PL", "=INDF",
}


def strip_think(text: str) -> Tuple[str, bool]:
    """Separate optional <think>...</think> reasoning block from the final answer."""
    m = re.search(r"<think>(.*?)</think>\s*(.*)", text, re.S)
    if m:
        return m.group(2).strip(), len(m.group(1).strip()) >= 12
    return text.strip(), False


def parse_gloss_lines(answer: str) -> Tuple[List[str], List[str], List[str], str]:
    gla, glb, glc, ft = [], [], [], ""
    for line in answer.splitlines():
        t = line.strip()
        if t.startswith("\\gla "):
            gla = t[5:].strip().split()
        elif t.startswith("\\glb "):
            glb = t[5:].strip().split()
        elif t.startswith("\\glc "):
            glc = t[5:].strip().split()
        elif t.startswith("\\ft "):
            ft = t[4:].strip()
    return gla, glb, glc, ft


def leipzig_alignment_reward(
    completion: str,
    ex: str,
    gold_gla: Optional[List[str]] = None,
    gold_glc: Optional[List[str]] = None,
    gx_map: Optional[Dict[str, str]] = None,
) -> float:
    """Return reward in [0.0, 1.0] combining alignment, character fidelity, phonology, and gold overlap."""
    ans, has_think = strip_think(completion)
    gla, glb, glc, ft = parse_gloss_lines(ans)
    if not gla or not glb or not glc:
        return 0.0

    score = 0.0
    # 1. Strict 1-to-1 alignment (0.25)
    if len(gla) == len(glb) == len(glc):
        score += 0.25
    else:
        return 0.05

    # 2. Exact Tangut character conservation vs \ex (0.25)
    ex_chars = "".join(TANGUT_RE.findall(ex))
    gla_chars = "".join(TANGUT_RE.findall("".join(gla)))
    if ex_chars and gla_chars == ex_chars:
        score += 0.25
    elif ex_chars:
        # Partial character overlap
        overlap = sum(1 for a, b in zip(ex_chars, gla_chars) if a == b)
        score += 0.10 * (overlap / max(len(ex_chars), len(gla_chars)))

    # 3. GX2024.11 phonological verification (0.15)
    if gx_map:
        checked = matched = 0
        for a, b in zip(gla, glb):
            tchars = TANGUT_RE.findall(a)
            if not tchars:
                continue
            expected_parts = [
                gx_map.get(tchars[idx - 1], "") if ch == "\U00016fe0" and idx > 0 else gx_map.get(ch, "")
                for idx, ch in enumerate(tchars)
            ]
            if all(expected_parts):
                checked += 1
                b_clean = re.sub(r"[-=~.]+", ".", b.strip("-=~."))
                if b_clean == ".".join(expected_parts):
                    matched += 1
        if checked > 0:
            score += 0.15 * (matched / checked)
    else:
        score += 0.08

    # 4. Gold segmentation span F1 & gloss overlap (0.30)
    if gold_gla:
        def spans(toks: List[str]) -> set:
            out, pos = set(), 0
            for t in toks:
                cs = TANGUT_RE.findall(t)
                if cs:
                    out.add((pos, pos + len(cs)))
                    pos += len(cs)
            return out

        gs, ps = spans(gold_gla), spans(gla)
        tp = len(gs & ps)
        f1 = (2 * tp / (len(gs) + len(ps))) if (gs or ps) else 0.0
        score += 0.20 * f1
    if gold_glc:
        g_set = set(re.findall(r"[A-Z0-9]{2,}|[\u4e00-\u9fff]|[a-z]{3,}", " ".join(gold_glc)))
        p_set = set(re.findall(r"[A-Z0-9]{2,}|[\u4e00-\u9fff]|[a-z]{3,}", " ".join(glc)))
        if g_set:
            score += 0.10 * (len(g_set & p_set) / len(g_set))

    # 5. Free translation + clean reasoning bonus (0.05)
    if ft and len(ft) >= 2:
        score += 0.03
    if has_think:
        score += 0.02

    return round(min(1.0, score), 4)


def phonology_lookup_reward(completion: str, gold_gx: str, gold_rhyme: str = "") -> float:
    ans, has_think = strip_think(completion)
    score = 0.0
    if gold_gx and gold_gx in ans:
        score += 0.70
    elif gold_gx:
        # Tone-stripped partial credit
        base = re.sub(r"[¹²]", "", gold_gx)
        if base and base in ans:
            score += 0.30
    if gold_rhyme and gold_rhyme in ans:
        score += 0.25
    elif not gold_rhyme and score >= 0.70:
        score += 0.25
    if has_think:
        score += 0.05
    return round(min(1.0, score), 4)


def cloze_restoration_reward(completion: str, gold_char: str) -> float:
    ans, has_think = strip_think(completion)
    found = TANGUT_RE.findall(ans)
    if not found:
        return 0.0
    score = 0.0
    if found[0] == gold_char:
        score = 0.95
    elif gold_char in found[:3]:
        score = 0.55
    elif gold_char in found[:5]:
        score = 0.30
    if has_think and score > 0:
        score += 0.05
    return round(min(1.0, score), 4)


def ud_syntax_reward(completion: str, gold_tokens: List[Dict]) -> float:
    """Verify CoNLL-U structural validity, single root, UPOS accuracy, and UAS/LAS."""
    ans, has_think = strip_think(completion)
    pred_rows = []
    for ln in ans.splitlines():
        parts = ln.strip().split("\t")
        if len(parts) >= 8 and parts[0].isdigit():
            pred_rows.append(parts)
    if not pred_rows or not gold_tokens:
        return 0.0

    score = 0.0
    # Valid single-root tree check (0.20)
    roots = [r for r in pred_rows if r[6] == "0" or r[7] == "root"]
    if len(roots) == 1:
        score += 0.15
    if all(r[3] in VALID_UPOS for r in pred_rows):
        score += 0.05

    # Token count + UPOS + UAS + LAS (0.75)
    n = max(len(gold_tokens), len(pred_rows))
    upos_ok = uas_ok = las_ok = 0
    for g, p in zip(gold_tokens, pred_rows):
        if p[1] == g["form"]:
            if p[3] == g["upos"]:
                upos_ok += 1
            if p[6] == str(g["head"]):
                uas_ok += 1
                if p[7] == g["deprel"]:
                    las_ok += 1
    score += 0.25 * (upos_ok / n) + 0.25 * (uas_ok / n) + 0.25 * (las_ok / n)
    if has_think:
        score += 0.05
    return round(min(1.0, score), 4)


def compute_philological_reward(task_type: str, completion: str, meta: Dict, gx_map: Optional[Dict[str, str]] = None) -> float:
    if task_type == "leipzig_gloss":
        return leipzig_alignment_reward(
            completion,
            ex=meta.get("ex", ""),
            gold_gla=meta.get("gla"),
            gold_glc=meta.get("glc"),
            gx_map=gx_map,
        )
    if task_type == "phonology_wenhai":
        return phonology_lookup_reward(completion, meta.get("gx", ""), meta.get("rhyme", ""))
    if task_type == "cloze_restore":
        return cloze_restoration_reward(completion, meta.get("gold_char", ""))
    if task_type == "ud_parse":
        return ud_syntax_reward(completion, meta.get("ud_tokens") or [])
    return 0.0
