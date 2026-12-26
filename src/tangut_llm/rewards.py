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

LEGACY_V3_TAG_RE = re.compile(
    r"\b(?:PFV:[A-Z/]+|PFV/IMP|PFV/OPT|INTRG/OPT(?::[A-Z/]+)?|ACCS|INTESS|TIME\.[AB]|"
    r"FNL|SFPA|SFPB|SFPD|PROHIB|NEG\.PFV|NEG\.MOD|NEG\.POT|12PL|NMLS|NMZ|ANTIERG|ASSC|COMPR)\b"
)
FORBIDDEN_ATTACHED_FREE_RE = re.compile(r"(?:[=-](?:QUOT|COP)\b|\b(?:QUOT|COP)[=-])")
ARCHAIC_ZH_RE = re.compile(
    r"曰|謂之|乃[^是一、，]|時人也|國人也|也[。！？]|乎[？?]|矣|焉[。，！？]|哉|吾|汝|遂|復[以因見言]|"
    r"食之|見之|殺之|聞之|知之|持之|取之|載於|何為|豈有|豈可|既[^然]|而後|而去"
)
BOILERPLATE_RE = re.compile(r"逐字釋讀|逐字释读|預釋|预释")
V4_BOUNDARY_RE = re.compile(r"(?:^|[.\s])(?:DIR1-|DIR2-|NEG-|PROH-|POT-|APPR-)|(?:=(?:OBJ|ACC|GEN|ERG|INS|LOC|INE|SUPE|SUBE|COM|CMPR|TOP|FOC|COND|CONC|CVB|TMP|SFP|SFP:Q|NMLZ|PL|INDF)\b)|(?:-(?:1SG|2SG|1PL|2PL|1DU|2DU|CAUS|APPL|PRF|PROG|FUT|NEC|APPR)\b)|~")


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


def v4_compliance_score(gla: List[str], glb: List[str], glc: List[str], ft: str) -> Tuple[float, Dict[str, bool]]:
    """Deterministic V4 Rgyalrongic-adapted Tangut Leipzig & Modern-ZH compliance check."""
    glc_str = " ".join(glc)
    gla_str = " ".join(gla)
    no_legacy = not bool(LEGACY_V3_TAG_RE.search(glc_str))
    no_bad_free = not bool(FORBIDDEN_ATTACHED_FREE_RE.search(glc_str))
    pure_gla = not bool(re.search(r"[-=~]", gla_str))
    no_boil = not bool(BOILERPLATE_RE.search(ft or ""))
    no_archaic = not bool(ARCHAIC_ZH_RE.search(ft or ""))
    has_v4_syntax = bool(V4_BOUNDARY_RE.search(glc_str))

    score = 0.0
    if no_legacy:
        score += 0.25
    if no_bad_free:
        score += 0.15
    if pure_gla:
        score += 0.15
    if no_boil:
        score += 0.20
    if no_archaic:
        score += 0.15
    if has_v4_syntax:
        score += 0.10

    diag = {
        "no_legacy_v3": no_legacy,
        "no_bad_free": no_bad_free,
        "pure_tangut_gla": pure_gla,
        "no_boilerplate": no_boil,
        "no_archaic_ft": no_archaic,
        "has_v4_boundary": has_v4_syntax,
    }
    return round(min(1.0, score), 4), diag


def leipzig_v4_rlvr_reward(
    completion: str,
    ex: str,
    gold_gla: Optional[List[str]] = None,
    gold_glc: Optional[List[str]] = None,
    gx_map: Optional[Dict[str, str]] = None,
) -> float:
    """V4 RLVR reward combining alignment/phonology fidelity (0.65) and V4/Modern-ZH compliance (0.35)."""
    base = leipzig_alignment_reward(completion, ex=ex, gold_gla=gold_gla, gold_glc=gold_glc, gx_map=gx_map)
    if base <= 0.05:
        return base
    ans, _ = strip_think(completion)
    gla, glb, glc, ft = parse_gloss_lines(ans)
    v4_sc, _ = v4_compliance_score(gla, glb, glc, ft)
    return round(min(1.0, 0.65 * base + 0.35 * v4_sc), 4)


def verb_morphology_reward(completion: str, meta: Dict) -> float:
    """Deterministic verifier for Tangut Verbinator morphology (GX2024.11, Stem B, DIR prefixes, valency)."""
    ans, _ = strip_think(completion)
    if not ans:
        return 0.0
    parts: List[Tuple[float, float]] = []

    gx_a = (meta.get("gxA") or "").strip()
    if gx_a:
        if gx_a in ans:
            parts.append((0.30, 1.0))
        elif re.sub(r"[¹²]", "", gx_a) in ans:
            parts.append((0.30, 0.45))
        else:
            parts.append((0.30, 0.0))

    stem_b = (meta.get("b") or "").strip()
    if stem_b:
        parts.append((0.25, 1.0 if stem_b in ans else 0.0))
        gx_b = (meta.get("gxB") or "").strip()
        if gx_b:
            parts.append((0.10, 1.0 if gx_b in ans else 0.0))

    dirs = [d for d in (meta.get("dirs") or []) if d]
    if dirs:
        hit = sum(1 for d in dirs if d in ans)
        parts.append((0.25, min(1.0, hit / min(len(dirs), 3))))

    vol = (meta.get("vol") or "").strip()
    if vol:
        parts.append((0.10, 1.0 if vol in ans else 0.0))

    zh = (meta.get("zh") or "").strip()
    zh_chars = set(re.findall(r"[\u4e00-\u9fff]", zh.split("（")[0]))
    if zh_chars:
        ans_zh = set(re.findall(r"[\u4e00-\u9fff]", ans))
        parts.append((0.20, len(zh_chars & ans_zh) / len(zh_chars)))

    if not parts:
        return 0.0
    total_w = sum(w for w, _ in parts)
    return round(sum(w * v for w, v in parts) / total_w, 4)


def buddhist_lexicon_reward(completion: str, meta: Dict) -> float:
    """Deterministic verifier for Tangut Buddhist Lexicon (GX2024.11, Chinese, Tibetan, Sanskrit)."""
    ans, _ = strip_think(completion)
    if not ans:
        return 0.0
    parts: List[Tuple[float, float]] = []

    gx = (meta.get("gx") or "").strip()
    if gx:
        gx_toks = gx.split()
        hits = sum(1 for g in gx_toks if g in ans)
        parts.append((0.30, hits / max(1, len(gx_toks))))

    zh = (meta.get("zh") or "").strip()
    zh_core = re.sub(r"[（(][^）)]*[）)]", "", zh)
    zh_chars = set(re.findall(r"[\u4e00-\u9fff]", zh_core))
    if zh_chars:
        ans_zh = set(re.findall(r"[\u4e00-\u9fff]", ans))
        parts.append((0.30, len(zh_chars & ans_zh) / len(zh_chars)))

    tib = (meta.get("tib") or "").strip()
    if tib:
        tib_toks = [t.lower() for t in re.findall(r"[a-zA-Z']{2,}", tib)]
        if tib_toks:
            ans_low = ans.lower()
            parts.append((0.20, sum(1 for t in tib_toks if t in ans_low) / len(tib_toks)))

    skt = (meta.get("skt") or "").strip()
    if skt:
        skt_toks = [t.lower() for t in re.findall(r"[a-zA-Zāīūṛṃḥñṅṭḍṇśṣ]{3,}", skt)]
        if skt_toks:
            ans_low = ans.lower()
            parts.append((0.20, sum(1 for t in skt_toks if t in ans_low) / len(skt_toks)))

    if not parts:
        return 0.0
    total_w = sum(w for w, _ in parts)
    return round(sum(w * v for w, v in parts) / total_w, 4)


def compute_philological_reward(task_type: str, completion: str, meta: Dict, gx_map: Optional[Dict[str, str]] = None) -> float:
    if task_type == "leipzig_gloss":
        return leipzig_alignment_reward(
            completion,
            ex=meta.get("ex", ""),
            gold_gla=meta.get("gla"),
            gold_glc=meta.get("glc"),
            gx_map=gx_map,
        )
    if task_type == "v4_leipzig_gloss":
        return leipzig_v4_rlvr_reward(
            completion,
            ex=meta.get("ex", ""),
            gold_gla=meta.get("gla"),
            gold_glc=meta.get("glc"),
            gx_map=gx_map,
        )
    if task_type == "verb_morphology":
        return verb_morphology_reward(completion, meta)
    if task_type == "buddhist_lexicon":
        return buddhist_lexicon_reward(completion, meta)
    if task_type == "phonology_wenhai":
        return phonology_lookup_reward(completion, meta.get("gx", ""), meta.get("rhyme", ""))
    if task_type == "cloze_restore":
        return cloze_restoration_reward(completion, meta.get("gold_char", ""))
    if task_type == "ud_parse":
        return ud_syntax_reward(completion, meta.get("ud_tokens") or [])
    return 0.0
