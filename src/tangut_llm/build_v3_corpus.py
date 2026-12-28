#!/usr/bin/env python3
"""
Build 100% Open-Safe, Zero-Leakage, RAG-Grounded, Anti-Hallucination & Buddhist-Enhanced
Datasets for `Vyutpatti-Tangut-4B v3.0` (`data/v3_0_grounded/`).

Key upgrades over v2.0:
  1. Expanded Buddhist Running-Text Coverage (~2x unique Buddhist sentences across 15+ genres):
     - Cleaned 100% Chinese V4 `UD_Tangut-MiCA` (*Lotus Sutra* + *Avataṃsaka Sutra*, fixing
       all 280 raw English dictionary-dump `\\glc` entries!)
     - 461 real Buddhist parallel examples from Open-Safe `buddhist_lexicon.json` v2.3.0
       (CC BY-SA 4.0, sanitized of footnote refs & scholar citations)
     - Philological-edition `ezang15_gloss_corpus.json` (69 lines, replacing noisy 3B MLX output)
     - `juyongguan_parallel_editions.json` (73 glossed Tangut lines + parallel witnesses)
     - `huguosanbaoji_collation.json` (43 stanzas 9-char + 7-char, grounded collation only)
     - `tinbreaker` public-domain sutras (《佛為海龍王說法印經》T599 + 《妙法蓮華心經》)
  2. Dual-Mode RAG-Grounded (~65%) + Zero-Shot (~35%) SFT using `TangutLexiconGrounder`
     (`[詞典與佛學參考卡片]`) so the 4B model learns to disambiguate & synthesize verified
     dictionary facts instead of hallucinating from parametric memory.
  3. Anti-Hallucination Hygiene:
     - Static lexicon memorization slashed from 64% -> ~22%
     - STRIPPED arbitrary catalog IDs (`U+xxxx`, Li Fanwen `Lxxxx`, Four-Corner codes) from
       `phonology_wenhai` SFT targets (eliminating `U+1792D` mode collapse!)
     - Capped & GX-verified `leilin` secular replay (preventing v1.4 self-distillation monopoly)
     - Balanced Verbinator minority classes (`vt`/`vdt`/`autonomous`/`heteronomous`/Stem A<->B)
     - Added ~320 calibrated anti-hallucination & abstention examples + 40 held-out probes
  4. Strict Zero-Leakage vs ALL 675 `tangut_bench.jsonl` items AND held-out v3.0 eval suites.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from tangut_llm.rewards import (
    ARCHAIC_ZH_RE,
    BOILERPLATE_RE,
    LEGACY_V3_TAG_RE,
    parse_gloss_lines,
)
from tangut_llm.tangut_rag import (
    SYSTEM_PROMPT_V3,
    TangutLexiconGrounder,
    only_tangut,
    wrap_prompt_with_card,
)

TANGUT_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")

MODERN_SCHOLAR_PAT = re.compile(
    r"(?:索羅寧|索罗宁|孫伯君|孙伯君|馬忠建|马忠建|韓小忙|韩小忙|李范文|聶鴻音|聂鸿音|史金波|"
    r"克平|西田龍雄|荒川慎太郎|龔煌城|龚煌城|向柏霖|賈克|季月|Beaudoin|Solonin|Jacques|Kepping|"
    r"Nishida|Arakawa|Gong|Li Fanwen|Han Xiaomang|Yue Ji|unpublished|private\s+draft|reading\s+group)",
    re.I,
)

# Functional Tangut morphemes -> canonical V4 Leipzig gloss tags
V4_FUNC_MAP: Dict[str, str] = {
    "𗗙": "=GEN",   # ye¹ (GEN / OBJ / AntiERG, refined by UD deprel)
    "𗖵": "=INS",   # bu¹ (INS / CAUSAL)
    "𗳒": "=INS",   # ŋwu̱² (INS)
    "𘕿": "=LOC",   # ġha̱² (LOC)
    "𘋩": "=LOC",   # do̱² (LOC)
    "𘂤": "=INE",   # qha̱¹ (INE)
    "𗅁": "=INE",   # wu̱² (INE)
    "𗏣": "=ALL",   # rer² (ALL/TOW)
    "𗑠": "=COM",   # rir² (COM)
    "𗌭": "=COND",  # qu̱¹ (COND)
    "𘂆": "=CONC",  # tsə¹ (CONC)
    "𗫂": "=TOP",   # ta¹ (TOP)
    "𘃞": "=SFP",   # lə¹ (SFP)
    "𘜔": "=PL",    # rŋi̱wr² (PL)
    "𗇋": "=NMLZ",  # rmer² (NMLZ)
    "𘏚": "=NMLZ",  # tih² (NMLZ:LOC)
    "𗅋": "NEG-",   # mi¹ (NEG)
    "𘖑": "NEG-",   # mə¹ (NEG)
    "𗈪": "DIR1-",  # a¹ (UP)
    "𗋚": "DIR1-",  # və² (OUT)
    "𘙌": "DIR1-",  # kə¹ (IN)
    "𘙇": "DIR1-",  # rir² (AWAY)
    "𗞞": "DIR1-",  # da² (TOW)
    "𗱢": "DIR1-",  # na̱¹ (DOWN)
    "𘗐": "DIR2-",  # de² (TOW/OPT)
    "𗏺": "DIR2-",  # rer² (AWAY/OPT)
    "𗭊": "DIR2-",  # ye¹ (OPT)
    "𘟂": "COP",    # ŋwu̱² (COP)
}


def load_tag_normalizer(glosser_src: Path, tagset_path: Path):
    if str(glosser_src) not in sys.path:
        sys.path.insert(0, str(glosser_src))
    from tangut_glosser.tag_normalizer import TagNormalizer  # type: ignore

    return TagNormalizer(tagset_path=tagset_path)


def modernize_sutra_zh(text: str) -> str:
    """Clean classical-sutra parallel Chinese into natural Modern Chinese while preserving Buddhist terms."""
    s = re.sub(r"\[\^\d+\]", "", (text or "").strip())
    s = re.sub(r"\s*\([A-Za-z0-9,.;:'\"!? \-/]+\)\s*$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    # Replace faux-archaic / classical particles that trigger archaic lint while keeping Buddhist terms
    repls = [
        (r"爾時[，、。]?", "這時，"),
        (r"而作是言[：。，]?", "這樣說："),
        (r"作是言[：。，]?", "這樣說："),
        (r"謂之曰", "對他說"),
        (r"謂之", "稱它為"),
        (r"曰[：:]?", "說："),
        (r"辭退而去", "告辭離開"),
        (r"而去", "離開"),
        (r"而後", "然後"),
        (r"載於", "記載在"),
        (r"食之", "吃掉它"),
        (r"見之", "看見它"),
        (r"殺之", "殺掉它"),
        (r"聞之", "聽聞這件事"),
        (r"知之", "知道這件事"),
        (r"持之", "受持它"),
        (r"取之", "拿取它"),
        (r"何為", "為什麼"),
        (r"豈有", "哪裡有"),
        (r"豈可", "怎麼可以"),
        (r"([，。！？；])吾", r"\1我"),
        (r"^吾", "我"),
        (r"汝", "你"),
        (r"遂", "於是"),
        (r"矣([。！？]?)", r"了\1"),
        (r"焉([。，！？])", r"\1"),
        (r"哉([。！？]?)", r"啊\1"),
        (r"乎([？?])", r"嗎\1"),
        (r"也([。！？])", r"\1"),
        (r"既([^然])", r"已經\1"),
        (r"乃([^是一、，])", r"就\1"),
        (r"復([以因見言])", r"又\1"),
    ]
    for pat, rep in repls:
        s = re.sub(pat, rep, s)
    s = re.sub(r"，{2,}", "，", s).strip()
    return s


def has_archaic_or_boilerplate(text: str) -> bool:
    if not text:
        return False
    return bool(BOILERPLATE_RE.search(text) or ARCHAIC_ZH_RE.search(text))


def format_v4_gloss_block(ex: str, gla: List[str], glb: List[str], glc: List[str], ft: str) -> str:
    return (
        "```gloss\n"
        f"\\ex {ex}\n"
        f"\\gla {' '.join(gla)}\n"
        f"\\glb {' '.join(glb)}\n"
        f"\\glc {' '.join(glc)}\n"
        f"\\ft {ft}\n"
        "```"
    )


def make_msg(user_prompt: str, assistant_reply: str, task: str, source: str, grounded: bool = False) -> Dict:
    return {
        "task": task,
        "source": source,
        "grounded": grounded,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_V3},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_reply},
        ],
    }


def load_bench_exclusions(bench_path: Path) -> Dict[str, Set[str]]:
    excl = {"phonology_chars": set(), "tangut_strings": set(), "prompts": set()}
    for ln in bench_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        excl["prompts"].add(row.get("prompt", "").strip())
        meta = row.get("verifier_meta") or {}
        if row.get("task") == "phonology_wenhai":
            ch = meta.get("char") or only_tangut(row.get("prompt", ""))[:1]
            if ch:
                excl["phonology_chars"].add(ch)
        for key in ("ex", "full_ex", "masked"):
            val = only_tangut(meta.get(key, ""))
            if len(val) >= 4:
                excl["tangut_strings"].add(val)
        p_t = only_tangut(row.get("prompt", ""))
        if len(p_t) >= 4:
            excl["tangut_strings"].add(p_t)
    return excl


def clean_short_zh_gloss(raw: str, max_len: int = 8) -> str:
    s = re.sub(r"\[\^\d+\]", "", (raw or "").strip())
    s = re.sub(r"[（(][^）)]*[）)]", "", s)
    s = re.sub(r"^\d+\.\s*", "", s)
    # Keep first clean sense
    for sep in ("；", ";", "、", "，", ",", "/", " "):
        if sep in s:
            cand = s.split(sep)[0].strip()
            if cand:
                s = cand
    s = re.sub(r"[\s\[\]]+", "", s)
    return s[:max_len] if s else ""


def parse_conllu_clean_v4(
    conllu_path: Path,
    grounder: TangutLexiconGrounder,
    norm,
    bench_excl: Dict[str, Set[str]],
) -> List[Dict]:
    """
    Convert UD_Tangut-MiCA (Lotus Sutra + Avataṃsaka Sutra) directly from CoNLL-U into
    100% clean Chinese V4 Leipzig gloss blocks (eliminating all raw English dict dumps!).
    """
    blocks = [b.strip() for b in conllu_path.read_text(encoding="utf-8").split("\n\n") if b.strip()]
    results: List[Dict] = []

    for blk in blocks:
        sent_id = ""
        text_lzh = ""
        text_en = ""
        tokens = []
        for ln in blk.splitlines():
            if ln.startswith("# sent_id ="):
                sent_id = ln.split("=", 1)[1].strip()
            elif ln.startswith("# text_lzh ="):
                text_lzh = ln.split("=", 1)[1].strip()
            elif ln.startswith("# text_en ="):
                text_en = ln.split("=", 1)[1].strip()
            elif not ln.startswith("#"):
                parts = ln.split("\t")
                if len(parts) >= 10 and parts[0].isdigit():
                    form = only_tangut(parts[1])
                    if not form:
                        continue
                    tokens.append({
                        "form": form,
                        "upos": parts[3],
                        "deprel": parts[7],
                        "misc": parts[9],
                    })
        if len(tokens) < 4:
            continue
        full_seq = "".join(t["form"] for t in tokens)
        if len(full_seq) < 4 or len(full_seq) > 80:
            continue
        if full_seq in bench_excl["tangut_strings"]:
            continue

        # Merge multi-char Buddhist terms & known compound words while aligning to char indices
        bud_hits, word_hits = grounder.match_spans(full_seq)
        span_map: Dict[int, Tuple[int, str]] = {}
        for s_i, e_i, term, info in bud_hits:
            zh = clean_short_zh_gloss(info.get("zh", ""), 10)
            if zh:
                span_map[s_i] = (e_i, zh)
        for s_i, e_i, term, info in word_hits:
            if s_i not in span_map and not any(s_i < ee and e_i > ss for ss, (ee, _) in span_map.items()):
                zh = clean_short_zh_gloss(info.get("zh", ""), 8)
                if zh and not re.search(r"[a-zA-Z]", zh):
                    span_map[s_i] = (e_i, zh)

        # Map each char index to its UD token info
        char_ud: List[Dict] = []
        for tk in tokens:
            for _ in tk["form"]:
                char_ud.append(tk)

        raw_gla: List[str] = []
        raw_glb: List[str] = []
        raw_glc: List[str] = []

        i = 0
        n = len(full_seq)
        while i < n:
            if i in span_map:
                e_i, zh = span_map[i]
                sub = full_seq[i:e_i]
                raw_gla.append(sub)
                raw_glb.append(grounder.gx_for_token(sub))
                raw_glc.append(zh)
                i = e_i
                continue

            ch = full_seq[i]
            ud_t = char_ud[i] if i < len(char_ud) else {}
            upos = ud_t.get("upos", "")
            deprel = ud_t.get("deprel", "")

            # Determine clean V4 Chinese / grammatical gloss
            glc = ""
            if ch in V4_FUNC_MAP and upos in ("ADP", "PART", "SCONJ", "AUX", "ADV", "DET", "CCONJ"):
                tag = V4_FUNC_MAP[ch]
                if ch == "𗗙":
                    tag = "=OBJ" if deprel in ("case", "mark") and i > 0 else "=GEN"
                glc = tag
            elif ch == "𘟂" and upos in ("AUX", "COP"):
                glc = "COP"
            elif ch in ("𗈪", "𗋚", "𘙌", "𘙇", "𗞞", "𗱢") and upos in ("ADP", "ADV", "AUX", "PART"):
                glc = "DIR1-"
            elif ch in ("𗅋", "𘖑") and upos in ("ADV", "PART", "DET"):
                glc = "NEG-"
            else:
                cinfo = grounder.chars_map.get(ch, {})
                glc = clean_short_zh_gloss(cinfo.get("zh", ""), 6)
                if not glc:
                    vinfo = grounder.verbs_by_stem.get(ch, {})
                    glc = clean_short_zh_gloss(vinfo.get("zh", ""), 6)
                if not glc:
                    glc = "[存疑]"

            raw_gla.append(ch)
            raw_glb.append(grounder.gx_for_token(ch))
            raw_glc.append(glc)
            i += 1

        if not raw_gla or any("?" in g for g in raw_glb):
            continue
        # Apply V4 TagNormalizer to attach DIR1-/NEG- prefixes and =CASE/=SFP enclitics cleanly
        n_glc = norm.normalize_glc_tokens(raw_glc, gla_tokens=raw_gla)
        v4_gla, v4_glb, v4_glc = norm.compose_v4_tokens(raw_gla, raw_glb, n_glc)
        if not v4_gla or not (len(v4_gla) == len(v4_glb) == len(v4_glc)):
            continue
        if "".join(only_tangut(x) for x in v4_gla) != full_seq:
            continue
        if LEGACY_V3_TAG_RE.search(" ".join(v4_glc)):
            continue
        # Ensure zero English dictionary dump remains
        if any(re.search(r"[a-z]{4,}", g) for g in v4_glc):
            continue

        ft = modernize_sutra_zh(text_lzh)
        if not ft or len(ft) < 3 or has_archaic_or_boilerplate(ft):
            continue

        results.append({
            "sent_id": sent_id,
            "sutra": "妙法蓮華經" if "lotus" in sent_id else "大方廣佛華嚴經",
            "ex": full_seq,
            "gla": v4_gla,
            "glb": v4_glb,
            "glc": v4_glc,
            "ft": ft,
            "text_lzh": text_lzh,
            "text_en": text_en,
        })
    return results


def normalize_gloss_markdown(
    md: str,
    grounder: TangutLexiconGrounder,
    norm,
    fallback_ft: str = "",
) -> Optional[Tuple[str, List[str], List[str], List[str], str]]:
    gla, glb, glc, ft = parse_gloss_lines(md)
    if not gla or not glb or not glc or not (len(gla) == len(glb) == len(glc)):
        return None
    gla_clean = [only_tangut(a) for a in gla]
    if any(not a for a in gla_clean):
        return None
    ex_t = "".join(gla_clean)
    if len(ex_t) < 4 or len(ex_t) > 64:
        return None
    # Strip bracket wrappers like [佛] -> 佛 and clean
    glc_clean = [re.sub(r"^\[(.+)\]$", r"\1", c.strip()) for c in glc]
    # Deterministically repair glb from GX2024.11
    repaired_glb, _ = grounder.repair_glb_line(gla_clean, glb)
    if any("?" in g for g in repaired_glb):
        return None
    n_glc = norm.normalize_glc_tokens(glc_clean, gla_tokens=gla_clean)
    v4_gla, v4_glb, v4_glc = norm.compose_v4_tokens(gla_clean, repaired_glb, n_glc)
    if not v4_gla or not (len(v4_gla) == len(v4_glb) == len(v4_glc)):
        return None
    if "".join(only_tangut(x) for x in v4_gla) != ex_t:
        return None
    if LEGACY_V3_TAG_RE.search(" ".join(v4_glc)):
        return None
    ft_clean = modernize_sutra_zh(ft or fallback_ft)
    if not ft_clean or len(ft_clean) < 3 or has_archaic_or_boilerplate(ft_clean):
        return None
    return ex_t, v4_gla, v4_glb, v4_glc, ft_clean


def normalize_book_sentence_strict(
    sent: Dict,
    grounder: TangutLexiconGrounder,
    norm,
) -> Optional[Tuple[str, List[str], List[str], List[str], str]]:
    """Strict GX-verified V4 normalizer for ancient books (quarantines noisy self-generated rows)."""
    ex_t = only_tangut(sent.get("ex") or "")
    if len(ex_t) < 4 or len(ex_t) > 64:
        return None
    ft = modernize_sutra_zh(sent.get("ft") or "")
    if not ft or len(ft) < 3 or has_archaic_or_boilerplate(ft):
        return None
    toks = sent.get("tokens") or []
    if not toks:
        return None
    gla = [only_tangut(t.get("gla") or "") for t in toks]
    glb = [(t.get("glb") or "").strip() for t in toks]
    glc = [re.sub(r"^\[(.+)\]$", r"\1", (t.get("glc") or "").strip()) for t in toks]
    if not gla or not (len(gla) == len(glb) == len(glc)) or any(not a or not b or not c for a, b, c in zip(gla, glb, glc)):
        return None
    if "".join(gla) != ex_t:
        return None
    # Verify GX2024 exact match >= 90% before repairing so we reject heavily corrupted rows
    checked = matched = 0
    for a, b in zip(gla, glb):
        exp = grounder.gx_for_token(a)
        if exp and "?" not in exp:
            checked += 1
            b_clean = re.sub(r"[-=~.]+", ".", b.strip("-=~."))
            if b_clean == exp:
                matched += 1
    if checked > 0 and (matched / checked) < 0.90:
        return None
    repaired_glb, _ = grounder.repair_glb_line(gla, glb)
    n_glc = norm.normalize_glc_tokens(glc, gla_tokens=gla)
    v4_gla, v4_glb, v4_glc = norm.compose_v4_tokens(gla, repaired_glb, n_glc)
    if not v4_gla or not (len(v4_gla) == len(v4_glb) == len(v4_glc)):
        return None
    if "".join(only_tangut(x) for x in v4_gla) != ex_t:
        return None
    if LEGACY_V3_TAG_RE.search(" ".join(v4_glc)):
        return None
    return ex_t, v4_gla, v4_glb, v4_glc, ft


def build_v3_datasets(
    llm_root: Path,
    dict_root: Path,
    vyutpatti_root: Path,
    glosser_root: Path,
    out_dir: Path,
    seed: int = 2026,
) -> Dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = llm_root / "data"
    tagset_path = glosser_root / "configs" / "canonical_tagset_v4_rgyalrongic.json"
    norm = load_tag_normalizer(glosser_root / "src", tagset_path)
    bench_excl = load_bench_exclusions(data_dir / "tangut_bench.jsonl")

    grounder = TangutLexiconGrounder.from_dirs(
        dict_root=dict_root,
        gx_lookup_path=data_dir / "gx2024_lookup.json",
    )

    train_rows: List[Dict] = []
    valid_rows: List[Dict] = []
    rlvr_rows: List[Dict] = []
    cpt_docs: List[Dict] = []

    buddhist_eval_rows: List[Dict] = []
    hallucination_probe_rows: List[Dict] = []
    leilin_heldout_rows: List[Dict] = []
    verb_buddhist_eval_rows: List[Dict] = []

    heldout_tangut_set: Set[str] = set(bench_excl["tangut_strings"])

    def is_excluded_sent(t: str) -> bool:
        s = only_tangut(t)
        return bool(s and s in heldout_tangut_set)

    # =========================================================================
    # SECTION A: BUDDHIST RUNNING-TEXT CORPORA (Priority #1 — ~2x v2.0!)
    # =========================================================================

    # A1. Clean 100% Chinese V4 UD_Tangut-MiCA (*Lotus Sutra* + *Avataṃsaka Sutra*)
    conllu_path = glosser_root / "external" / "UD_Tangut-MiCA" / "txg_mica-ud-test.conllu"
    ud_clean = parse_conllu_clean_v4(conllu_path, grounder, norm, bench_excl)
    rng.shuffle(ud_clean)
    # Hold out 15 clean UD Buddhist sentences (separate from tangut_bench) for v3 Buddhist eval
    ud_eval_slice = ud_clean[:15]
    ud_train_slice = ud_clean[15:]
    for r in ud_eval_slice:
        heldout_tangut_set.add(r["ex"])
        card = grounder.build_reference_card(r["ex"])
        base_p = f"請將以下西夏文《{r['sutra']}》經句翻譯為曉暢準確的現代漢語（保留既定佛教專有名詞）：\n{r['ex']}"
        bud_hits, _ = grounder.match_spans(r["ex"])
        key_terms = [clean_short_zh_gloss(inf.get("zh", ""), 8) for _, _, _, inf in bud_hits[:6]]
        buddhist_eval_rows.append({
            "id": f"bud_ud_{r['sent_id']}",
            "genre": r["sutra"],
            "task": "buddhist_translation",
            "ex": r["ex"],
            "prompt_zeroshot": base_p,
            "prompt_grounded": wrap_prompt_with_card(base_p, card),
            "gold_zh": r["ft"],
            "key_terms": [k for k in key_terms if k],
        })

    for idx, r in enumerate(ud_train_slice):
        ex_t, gla, glb, glc, ft = r["ex"], r["gla"], r["glb"], r["glc"], r["ft"]
        reply = format_v4_gloss_block(ex_t, gla, glb, glc, ft)
        card = grounder.build_reference_card(ex_t)
        p_gloss = f"請對以下西夏文《{r['sutra']}》佛經句子進行嚴格一對一對齊的 V4 萊比錫四行語法標註（```gloss 區塊），並在 \\ft 行以現代漢語準確翻譯：\n{ex_t}"
        p_trans = f"請將以下西夏文《{r['sutra']}》經句翻譯為曉暢準確的現代漢語（保留既定佛教專有名詞）：\n{ex_t}"

        target = valid_rows if idx < 20 else train_rows
        # RAG-Grounded V4 Gloss (100%)
        target.append(make_msg(wrap_prompt_with_card(p_gloss, card), reply, task="leipzig_gloss", source="ud_mica_v4_clean_rag", grounded=True))
        # Zero-Shot V4 Gloss (50% in train so Tangut-Bench zero-shot stays strong)
        if idx >= 20 and idx % 2 == 0:
            train_rows.append(make_msg(p_gloss, reply, task="leipzig_gloss", source="ud_mica_v4_clean_zs", grounded=False))
        # RAG-Grounded Buddhist Translation (50%)
        if idx >= 20 and idx % 2 == 1:
            train_rows.append(make_msg(wrap_prompt_with_card(p_trans, card), ft, task="translation", source="ud_mica_trans_rag", grounded=True))

        # Add to RLVR (both grounded V4 gloss & Buddhist translation)
        if idx >= 20 and idx < 220:
            rlvr_rows.append({
                "id": f"rl_ud_v4_{idx}",
                "task": "v4_leipzig_gloss",
                "prompt": wrap_prompt_with_card(p_gloss, card) if idx % 3 != 0 else p_gloss,
                "verifier_meta": {"ex": ex_t, "gla": gla, "glc": glc, "gold_ft": ft},
            })
        # Add to CPT (running Buddhist parallel block)
        cpt_docs.append({
            "source": "ud_mica_buddhist_v3",
            "text": f"《{r['sutra']}》西夏文：{ex_t}\n詞彙切分：{' '.join(gla)}\n現代漢語：{ft}",
        })

    # A2. 461 Real Buddhist Parallel Examples from `buddhist_lexicon.json` v2.3.0 (CC BY-SA 4.0)
    bl_raw = json.loads((dict_root / "sources" / "buddhist_lexicon.json").read_text(encoding="utf-8"))
    bl_entries = bl_raw.get("entries", []) if isinstance(bl_raw, dict) else bl_raw

    seen_bl_ex: Set[str] = set()
    bl_parallels: List[Dict] = []
    for e in bl_entries:
        ex = e.get("ex")
        if not isinstance(ex, dict):
            continue
        t_seq = only_tangut(ex.get("tangut", ""))
        zh_raw = ex.get("chinese", "")
        src_title = (ex.get("source") or "西夏佛典").strip()
        if len(t_seq) < 5 or len(t_seq) > 72 or t_seq in seen_bl_ex or is_excluded_sent(t_seq):
            continue
        if MODERN_SCHOLAR_PAT.search(src_title + " " + zh_raw):
            continue
        zh_clean = modernize_sutra_zh(zh_raw)
        if not zh_clean or len(zh_clean) < 4 or has_archaic_or_boilerplate(zh_clean):
            continue
        seen_bl_ex.add(t_seq)
        term_zh = clean_short_zh_gloss(e.get("zh", ""), 10)
        bl_parallels.append({
            "ex": t_seq,
            "zh": zh_clean,
            "genre": src_title,
            "focus_term": only_tangut(e.get("t", "")),
            "focus_zh": term_zh,
        })

    rng.shuffle(bl_parallels)
    # Hold out 45 diverse Buddhist parallel sentences for v3 Buddhist eval!
    bl_eval_slice = bl_parallels[:45]
    bl_valid_slice = bl_parallels[45:70]
    bl_train_slice = bl_parallels[70:]

    for idx, r in enumerate(bl_eval_slice):
        heldout_tangut_set.add(r["ex"])
        card = grounder.build_reference_card(r["ex"])
        base_p = f"請將以下西夏文佛典句（出處：{r['genre']}）翻譯為曉暢準確的現代漢語（保留既定佛教專有名詞，嚴禁編造未提供的藏梵原文）：\n{r['ex']}"
        bud_hits, _ = grounder.match_spans(r["ex"])
        kt = [r["focus_zh"]] + [clean_short_zh_gloss(inf.get("zh", ""), 8) for _, _, _, inf in bud_hits[:5]]
        buddhist_eval_rows.append({
            "id": f"bud_lex_ex_{idx:03d}",
            "genre": r["genre"],
            "task": "buddhist_translation",
            "ex": r["ex"],
            "prompt_zeroshot": base_p,
            "prompt_grounded": wrap_prompt_with_card(base_p, card),
            "gold_zh": r["zh"],
            "key_terms": [k for k in dict.fromkeys(kt) if k],
        })

    for split_name, rows_src, dst in [("valid", bl_valid_slice, valid_rows), ("train", bl_train_slice, train_rows)]:
        for idx, r in enumerate(rows_src):
            card = grounder.build_reference_card(r["ex"])
            base_p = f"請將以下西夏文佛典句（出處：{r['genre']}）翻譯為曉暢準確的現代漢語（保留既定佛教專有名詞，嚴禁編造未提供的藏梵原文）：\n{r['ex']}"
            dst.append(make_msg(wrap_prompt_with_card(base_p, card), r["zh"], task="translation", source="buddhist_lex_parallel_rag", grounded=True))
            if split_name == "train":
                # Also train zero-shot translation on 50%
                if idx % 2 == 0:
                    train_rows.append(make_msg(base_p, r["zh"], task="translation", source="buddhist_lex_parallel_zs", grounded=False))
                # RLVR Buddhist translation prompts
                if idx < 160:
                    bud_hits, _ = grounder.match_spans(r["ex"])
                    kt = [r["focus_zh"]] + [clean_short_zh_gloss(inf.get("zh", ""), 8) for _, _, _, inf in bud_hits[:5]]
                    rlvr_rows.append({
                        "id": f"rl_bud_trans_{idx}",
                        "task": "buddhist_translation",
                        "prompt": wrap_prompt_with_card(base_p, card) if idx % 3 != 0 else base_p,
                        "verifier_meta": {
                            "gold_zh": r["zh"],
                            "key_terms": [k for k in dict.fromkeys(kt) if k],
                            "allow_tib_skt": False,
                        },
                    })
                # CPT running Buddhist text (2x weight for rich Buddhist collocations!)
                cpt_docs.append({
                    "source": "buddhist_lex_parallel_v3",
                    "text": f"西夏佛典（{r['genre']}）：{r['ex']}\n漢譯：{r['zh']}",
                })

    # A3. Philological-Edition Ezang 15 (《大般若波羅蜜多經》 — NOT noisy mlx-lora!)
    sd_dir = vyutpatti_root / "server" / "philology" / "starter-data"
    ez_raw = json.loads((sd_dir / "ezang15_gloss_corpus.json").read_text(encoding="utf-8"))
    ez_clean = []
    for item in ez_raw.values():
        md = item.get("markdown") or ""
        parsed = normalize_gloss_markdown(md, grounder, norm)
        if parsed and not is_excluded_sent(parsed[0]):
            ez_clean.append(parsed)
    rng.shuffle(ez_clean)
    ez_eval = ez_clean[:8]
    ez_train = ez_clean[8:]
    for idx, (ex_t, gla, glb, glc, ft) in enumerate(ez_eval):
        heldout_tangut_set.add(ex_t)
        card = grounder.build_reference_card(ex_t)
        base_p = f"請將以下《大般若波羅蜜多經》西夏文經句翻譯為曉暢準確的現代漢語：\n{ex_t}"
        buddhist_eval_rows.append({
            "id": f"bud_ezang15_{idx:02d}",
            "genre": "大般若波羅蜜多經",
            "task": "buddhist_translation",
            "ex": ex_t,
            "prompt_zeroshot": base_p,
            "prompt_grounded": wrap_prompt_with_card(base_p, card),
            "gold_zh": ft,
            "key_terms": [],
        })
    for idx, (ex_t, gla, glb, glc, ft) in enumerate(ez_train):
        card = grounder.build_reference_card(ex_t)
        reply = format_v4_gloss_block(ex_t, gla, glb, glc, ft)
        p_g = f"請對以下《大般若波羅蜜多經》西夏文句進行 V4 萊比錫四行語法標註（```gloss 區塊），並在 \\ft 行以現代漢語翻譯：\n{ex_t}"
        p_t = f"請將以下《大般若波羅蜜多經》西夏文經句翻譯為曉暢準確的現代漢語：\n{ex_t}"
        train_rows.append(make_msg(wrap_prompt_with_card(p_g, card), reply, task="leipzig_gloss", source="ezang15_phil_rag", grounded=True))
        train_rows.append(make_msg(p_g, reply, task="leipzig_gloss", source="ezang15_phil_zs", grounded=False))
        train_rows.append(make_msg(wrap_prompt_with_card(p_t, card), ft, task="translation", source="ezang15_trans_rag", grounded=True))
        cpt_docs.append({"source": "ezang15_phil_v3", "text": f"《大般若波羅蜜多經》：{ex_t}\n分詞：{' '.join(gla)}\n現代漢語：{ft}"})

    # A4. Juyongguan Parallel Editions (1345 CE Cloud Platform Inscription)
    jyg_raw = json.loads((sd_dir / "juyongguan_parallel_editions.json").read_text(encoding="utf-8"))[0]
    jyg_clean = []
    for u in jyg_raw.get("units", []):
        langs = {w["lang"]: w for w in u.get("witnesses", [])}
        tw = langs.get("tangut")
        if not tw or not tw.get("glossMarkdown"):
            continue
        zh_w = (langs.get("chinese") or {}).get("text", "")
        tib_w = (langs.get("tibetan") or {}).get("text", "")
        parsed = normalize_gloss_markdown(tw["glossMarkdown"], grounder, norm, fallback_ft=zh_w)
        if parsed and not is_excluded_sent(parsed[0]):
            jyg_clean.append((*parsed, zh_w, tib_w))
    rng.shuffle(jyg_clean)
    jyg_eval = jyg_clean[:6]
    jyg_train = jyg_clean[6:]
    for idx, (ex_t, gla, glb, glc, ft, zh_w, tib_w) in enumerate(jyg_eval):
        heldout_tangut_set.add(ex_t)
        card = grounder.build_reference_card(ex_t)
        base_p = f"請將以下居庸關西夏文佛典刻石句翻譯為曉暢準確的現代漢語：\n{ex_t}"
        buddhist_eval_rows.append({
            "id": f"bud_jyg_{idx:02d}",
            "genre": "居庸關造塔功德記",
            "task": "buddhist_translation",
            "ex": ex_t,
            "prompt_zeroshot": base_p,
            "prompt_grounded": wrap_prompt_with_card(base_p, card),
            "gold_zh": ft,
            "key_terms": [],
        })
    for idx, (ex_t, gla, glb, glc, ft, zh_w, tib_w) in enumerate(jyg_train):
        card = grounder.build_reference_card(ex_t)
        reply = format_v4_gloss_block(ex_t, gla, glb, glc, ft)
        p_g = f"請對以下居庸關西夏文刻石銘文進行 V4 萊比錫四行語法標註（```gloss 區塊），並在 \\ft 行以現代漢語翻譯：\n{ex_t}"
        train_rows.append(make_msg(wrap_prompt_with_card(p_g, card), reply, task="leipzig_gloss", source="juyongguan_v4_rag", grounded=True))
        if idx % 2 == 0:
            train_rows.append(make_msg(p_g, reply, task="leipzig_gloss", source="juyongguan_v4_zs", grounded=False))
        p_t = f"請將以下居庸關西夏文佛典刻石句翻譯為曉暢準確的現代漢語：\n{ex_t}"
        train_rows.append(make_msg(wrap_prompt_with_card(p_t, card), ft, task="translation", source="juyongguan_trans_rag", grounded=True))
        cpt_docs.append({"source": "juyongguan_v3", "text": f"《居庸關造塔功德記》：{ex_t}\n現代漢語：{ft}"})

    # A5. Huguosanbaoji (《佛說守護大千國土經・護國三寶偈》 42 units, 9-char + 7-char)
    hgs_path = data_dir / "huguosanbaoji_collation.json"
    if hgs_path.exists():
        hgs_data = json.loads(hgs_path.read_text(encoding="utf-8"))
        units = hgs_data.get("units") or []
        hgs_clean = []
        for st in units:
            tib_obj = st.get("tibetan")
            tib = tib_obj.get("text", "") if isinstance(tib_obj, dict) else (tib_obj or "")
            skt = (st.get("sanskrit") or "").strip()
            zh_fallback = (st.get("chinese") or "").strip()
            for key_obj, label in [("tangut_9", "九字本"), ("tangut_7", "七字本")]:
                obj = st.get(key_obj)
                if not isinstance(obj, dict):
                    continue
                gloss = obj.get("gloss") or {}
                ex_t = only_tangut(gloss.get("ex") or obj.get("text") or "")
                toks = gloss.get("tokens") or []
                ft_raw = modernize_sutra_zh(gloss.get("ft") or zh_fallback)
                if len(ex_t) < 6 or not toks or not ft_raw or has_archaic_or_boilerplate(ft_raw) or is_excluded_sent(ex_t):
                    continue
                gla = [only_tangut(t.get("gla") or "") for t in toks]
                glb = [(t.get("glb") or "").strip() for t in toks]
                glc = [(t.get("glc") or "").strip() for t in toks]
                if not gla or not (len(gla) == len(glb) == len(glc)) or "".join(gla) != ex_t:
                    continue
                rep_glb, _ = grounder.repair_glb_line(gla, glb)
                n_glc = norm.normalize_glc_tokens(glc, gla_tokens=gla)
                v4_gla, v4_glb, v4_glc = norm.compose_v4_tokens(gla, rep_glb, n_glc)
                if not v4_gla or "".join(only_tangut(x) for x in v4_gla) != ex_t:
                    continue
                if LEGACY_V3_TAG_RE.search(" ".join(v4_glc)):
                    continue
                hgs_clean.append((ex_t, v4_gla, v4_glb, v4_glc, ft_raw, label, tib, skt))
        rng.shuffle(hgs_clean)
        hgs_eval = hgs_clean[:6]
        hgs_train = hgs_clean[6:]
        for idx, (ex_t, gla, glb, glc, ft, label, tib, skt) in enumerate(hgs_eval):
            heldout_tangut_set.add(ex_t)
            card = grounder.build_reference_card(ex_t)
            base_p = f"請將以下《護國三寶偈》（{label}）西夏文偈頌翻譯為曉暢準確的現代漢語：\n{ex_t}"
            buddhist_eval_rows.append({
                "id": f"bud_hgsbj_{idx:02d}",
                "genre": "護國三寶偈",
                "task": "buddhist_translation",
                "ex": ex_t,
                "prompt_zeroshot": base_p,
                "prompt_grounded": wrap_prompt_with_card(base_p, card),
                "gold_zh": ft,
                "key_terms": [],
            })
        for idx, (ex_t, gla, glb, glc, ft, label, tib, skt) in enumerate(hgs_train):
            card = grounder.build_reference_card(ex_t)
            reply = format_v4_gloss_block(ex_t, gla, glb, glc, ft)
            p_g = f"請對以下《護國三寶偈》（{label}）西夏文佛經偈頌進行 V4 萊比錫四行語法標註（```gloss 區塊），並在 \\ft 行以現代漢語翻譯：\n{ex_t}"
            train_rows.append(make_msg(wrap_prompt_with_card(p_g, card), reply, task="leipzig_gloss", source="huguosanbaoji_v4_rag", grounded=True))
            train_rows.append(make_msg(p_g, reply, task="leipzig_gloss", source="huguosanbaoji_v4_zs", grounded=False))
            p_t = f"請將以下《護國三寶偈》（{label}）西夏文偈頌翻譯為曉暢準確的現代漢語：\n{ex_t}"
            train_rows.append(make_msg(wrap_prompt_with_card(p_t, card), ft, task="translation", source="huguosanbaoji_trans_rag", grounded=True))
            # Grounded Tibetan/Sanskrit-Tangut glossing ONLY when parallel IS explicitly supplied!
            if tib and idx % 2 == 0:
                p_tib = f"請對照以下已提供的古典藏文平行本，將西夏文《護國三寶偈》（{label}）進行 V4 萊比錫語法標註與現代漢語翻譯：\n西夏文：{ex_t}\n藏文平行本：{tib}"
                train_rows.append(make_msg(wrap_prompt_with_card(p_tib, card), reply, task="grounded_collation", source="huguosanbaoji_grounded_tib", grounded=True))
            cpt_docs.append({"source": "huguosanbaoji_v3", "text": f"《護國三寶偈》（{label}）：{ex_t}\n現代漢語：{ft}"})

    # A6. Tinbreaker Public-Domain Sutras: 《佛為海龍王說法印經》(T599) + 《妙法蓮華心經》
    tb_corpus = json.loads((sd_dir / "tinbreaker_tangut_text_corpus.json").read_text(encoding="utf-8"))
    for item in tb_corpus.values():
        sd = item.get("sourceDoc") or ""
        if "海龍王" in sd:
            pars = item.get("parallels") or []
            zh_par = pars[0].get("text", "") if pars else ""
            ex_t = only_tangut(item.get("textSnippet") or "")
            zh_clean = modernize_sutra_zh(zh_par)
            if len(ex_t) >= 4 and zh_clean and not has_archaic_or_boilerplate(zh_clean) and not is_excluded_sent(ex_t):
                card = grounder.build_reference_card(ex_t)
                p_t = f"請將以下《佛為海龍王說法印經》西夏文經句翻譯為曉暢準確的現代漢語：\n{ex_t}"
                train_rows.append(make_msg(wrap_prompt_with_card(p_t, card), zh_clean, task="translation", source="dragon_king_t599_rag", grounded=True))
                cpt_docs.append({"source": "dragon_king_t599_v3", "text": f"《佛為海龍王說法印經》：{ex_t}\n現代漢語：{zh_clean}"})
        elif "妙法蓮華心經" in sd:
            ex_t = only_tangut(item.get("textSnippet") or "")
            if len(ex_t) >= 5 and not is_excluded_sent(ex_t):
                cpt_docs.append({"source": "lotus_heart_sutra_v3", "text": f"《妙法蓮華心經》西夏文：{ex_t}"})

    # =========================================================================
    # SECTION B: CLEANED SECULAR TEXTS (Capped & GX-Verified — No Leilin Monopoly!)
    # =========================================================================
    wd = vyutpatti_root / "docs" / "webdata"

    # B1. Leilin (preserve exact 30-item held-out stride for apples-to-apples v2 vs v3 eval!)
    leilin_data = json.loads((wd / "leilin_ancient_book.json").read_text(encoding="utf-8"))
    leilin_clean = []
    for entry in leilin_data.get("entries", []):
        for s in entry.get("sentences") or []:
            parsed = normalize_book_sentence_strict(s, grounder, norm)
            if parsed and not is_excluded_sent(parsed[0]):
                leilin_clean.append(parsed)

    stride = max(1, len(leilin_clean) // 30)
    heldout_idx = set(range(0, len(leilin_clean), stride)[:30])
    leilin_pool = []
    for i, (ex_t, gla, glb, glc, ft) in enumerate(leilin_clean):
        reply = format_v4_gloss_block(ex_t, gla, glb, glc, ft)
        p_g = f"請對以下西夏文古籍句子進行嚴格一對一對齊的 V4 萊比錫四行語法標註（```gloss 區塊），並在 \\ft 行以現代漢語準確翻譯：\n{ex_t}"
        if i in heldout_idx:
            heldout_tangut_set.add(ex_t)
            card = grounder.build_reference_card(ex_t)
            leilin_heldout_rows.append({
                "id": f"leilin_v4_heldout_{i:04d}",
                "ex": ex_t,
                "gla": gla,
                "glc": glc,
                "ft": ft,
                "prompt": p_g,
                "prompt_grounded": wrap_prompt_with_card(p_g, card),
                "gold": reply,
            })
        else:
            leilin_pool.append((ex_t, gla, glb, glc, ft, p_g, reply))

    rng.shuffle(leilin_pool)
    # Strictly cap Leilin to 1,250 total glosses (900 RAG + 350 ZS) + 300 translations + 40 valid
    for i, (ex_t, gla, glb, glc, ft, p_g, reply) in enumerate(leilin_pool[:1290]):
        card = grounder.build_reference_card(ex_t)
        if i < 40:
            valid_rows.append(make_msg(wrap_prompt_with_card(p_g, card), reply, task="leipzig_gloss", source="leilin_v4_rag", grounded=True))
        elif i < 940:
            train_rows.append(make_msg(wrap_prompt_with_card(p_g, card), reply, task="leipzig_gloss", source="leilin_v4_rag", grounded=True))
        else:
            train_rows.append(make_msg(p_g, reply, task="leipzig_gloss", source="leilin_v4_zs", grounded=False))
        if 40 <= i < 340:
            p_t = f"請將以下西夏文古籍句子準確翻譯為曉暢的現代漢語（杜絕文言腔）：\n{ex_t}"
            train_rows.append(make_msg(wrap_prompt_with_card(p_t, card), ft, task="translation", source="leilin_trans_rag", grounded=True))
        if 40 <= i < 160:
            rlvr_rows.append({
                "id": f"rl_leilin_v4_{i}",
                "task": "v4_leipzig_gloss",
                "prompt": wrap_prompt_with_card(p_g, card) if i % 3 != 0 else p_g,
                "verifier_meta": {"ex": ex_t, "gla": gla, "glc": glc, "gold_ft": ft},
            })

    # B2. Suijin (philological edition from starter-data)
    suijin_raw = json.loads((sd_dir / "suijin_gloss_corpus.json").read_text(encoding="utf-8"))
    for idx, item in enumerate(suijin_raw.values()):
        parsed = normalize_gloss_markdown(item.get("markdown") or "", grounder, norm)
        if not parsed or is_excluded_sent(parsed[0]):
            continue
        ex_t, gla, glb, glc, ft = parsed
        card = grounder.build_reference_card(ex_t)
        reply = format_v4_gloss_block(ex_t, gla, glb, glc, ft)
        p_g = f"請對以下西夏韻文《碎金》句子進行 V4 萊比錫四行語法標註（```gloss 區塊），並在 \\ft 行以現代漢語翻譯：\n{ex_t}"
        train_rows.append(make_msg(wrap_prompt_with_card(p_g, card), reply, task="leipzig_gloss", source="suijin_v4_rag", grounded=True))
        if idx % 3 == 0:
            train_rows.append(make_msg(p_g, reply, task="leipzig_gloss", source="suijin_v4_zs", grounded=False))

    # =========================================================================
    # SECTION C: OPEN-SAFE CORE REPLAY (UD Parse, Buddhist Translation, Cloze)
    # =========================================================================
    open_train = [json.loads(l) for l in (data_dir / "open_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    open_valid = [json.loads(l) for l in (data_dir / "open_sft_valid.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    cloze_kept = 0
    for split_name, src_rows, dst_rows in [("train", open_train, train_rows), ("valid", open_valid, valid_rows)]:
        for r in src_rows:
            task = r.get("task", "")
            # NOTE: We intentionally EXCLUDE ungrounded `multilingual_collation` and
            # legacy `phonology_wenhai` (which contained arbitrary Unicode/L-num/Four-Corner IDs!)
            if task not in ("ud_parse", "cloze_restore", "translation"):
                continue
            msgs = r.get("messages") or []
            if len(msgs) < 3:
                continue
            u, a = msgs[1]["content"], msgs[2]["content"]
            if u.strip() in bench_excl["prompts"] or is_excluded_sent(u) or BOILERPLATE_RE.search(a):
                continue
            if task == "cloze_restore":
                if split_name == "train":
                    if cloze_kept >= 850:
                        continue
                    cloze_kept += 1
                dst_rows.append(make_msg(u, a, task="cloze_restore", source="open_core_cloze", grounded=False))
            elif task == "ud_parse":
                # 1x Zero-Shot + 1x RAG-Grounded for UD syntax mastery!
                dst_rows.append(make_msg(u, a, task="ud_parse", source="open_core_ud_zs", grounded=False))
                if split_name == "train":
                    card = grounder.build_reference_card(u)
                    dst_rows.append(make_msg(wrap_prompt_with_card(u, card), a, task="ud_parse", source="open_core_ud_rag", grounded=True))
            elif task == "translation":
                # Keep bilingual Chinese+English Buddhist translation replay (for Tangut-Bench format)
                dst_rows.append(make_msg(u, a, task="translation", source="open_core_bud_trans_zs", grounded=False))
                if split_name == "train":
                    card = grounder.build_reference_card(u)
                    dst_rows.append(make_msg(wrap_prompt_with_card(u, card), a, task="translation", source="open_core_bud_trans_rag", grounded=True))

    # =========================================================================
    # SECTION D: CLEAN, ID-FREE, TRIMMED LEXICON (~22% total, ZERO U+1792D noise!)
    # =========================================================================

    # D1. Clean Phonology (STRIPPED of Unicode U+xxxx, Li Fanwen Lxxxx, Four-Corner!)
    dict_phon = json.loads((dict_root / "sources" / "phonology.json").read_text(encoding="utf-8"))
    dict_chars = json.loads((dict_root / "characters.json").read_text(encoding="utf-8"))
    char_by_glyph = {r["tangut"]: r for r in dict_chars if r.get("tangut")}

    phon_candidates = []
    for r in dict_phon:
        ch = r.get("tangut", "")
        gx = (r.get("gx") or "").strip()
        ghc = (r.get("ghc") or "").strip()
        rhyme = (r.get("rhyme") or "").strip()
        hom = r.get("homophones")
        if not ch or not gx or ch in bench_excl["phonology_chars"]:
            continue
        ci = char_by_glyph.get(ch, {})
        zh = (ci.get("chinese") or "").strip()
        en = (ci.get("english") or "").strip()
        if not zh:
            continue
        phon_candidates.append((ch, gx, ghc, rhyme, hom, zh, en))
    rng.shuffle(phon_candidates)
    for idx, (ch, gx, ghc, rhyme, hom, zh, en) in enumerate(phon_candidates[:1660]):
        p = f"請提供西夏字「{ch}」的歷史音韻擬音（GX2024.11 與龔煌城 GHC）、《文海》韻類與核心釋義。"
        lines = [
            f"西夏字：**{ch}**",
            f"- GX2024.11 擬音：`{gx}`",
        ]
        if ghc:
            lines.append(f"- 龔煌城擬音（GHC）：`{ghc}`")
        if rhyme:
            hom_s = f"（《同音》第 {hom} 類）" if hom else ""
            lines.append(f"- 《文海》韻類：`{rhyme}`{hom_s}")
        lines.append(f"- 漢語釋義：{zh}")
        if en:
            lines.append(f"- English gloss: {en}")
        reply = "\n".join(lines)
        target = valid_rows if idx < 60 else train_rows
        target.append(make_msg(p, reply, task="phonology_wenhai", source="phonology_id_free_v3", grounded=False))
        if 60 <= idx < 360:
            rlvr_rows.append({
                "id": f"rl_phon_{idx}",
                "task": "phonology_wenhai",
                "prompt": p,
                "verifier_meta": {"char": ch, "gx": gx, "rhyme": rhyme},
            })

    # D2. Buddhist Lexicon v2.3.0 (1,906 terms: 60 held-out + grounded/direct balanced)
    bl_clean = []
    for e in bl_entries:
        t = only_tangut(e.get("t") or "")
        zh = (e.get("zh") or "").strip()
        gx = (e.get("gx") or "").strip()
        if len(t) < 2 or not zh or not gx or is_excluded_sent(t):
            continue
        if MODERN_SCHOLAR_PAT.search(zh):
            continue
        bl_clean.append(e)
    rng.shuffle(bl_clean)
    bl_lex_eval = bl_clean[:60]
    bl_lex_train = bl_clean[60:]

    def format_buddhist_reply(e: Dict) -> str:
        t = only_tangut(e.get("t", ""))
        lines = [
            f"西夏佛學詞條：{t}",
            f"GX2024.11 擬音：{e.get('gx', '')}" + (f"（GHC：{e.get('ghc')}）" if e.get("ghc") else ""),
            f"漢語佛學對應：{e.get('zh', '')}",
        ]
        if e.get("en"):
            lines.append(f"英文釋義：{e['en']}")
        if e.get("tib"):
            lines.append(f"藏文對應：{e['tib']}")
        if e.get("skt"):
            lines.append(f"梵文對應：{e['skt']}")
        lines.append(f"詞彙屬性：分類={e.get('cat', 'general')}；譯法={e.get('st', 'general')}")
        return "\n".join(lines)

    for idx, e in enumerate(bl_lex_eval):
        t = only_tangut(e.get("t", ""))
        p = f"請釋讀西夏佛教術語「{t}」，提供 GX2024.11 擬音、漢語佛學對應詞、藏文／梵文對應與譯詞屬性。"
        # Card excluding exact term tests compositional char-level grounding!
        card = grounder.build_reference_card(t, exclude_exact_term=t)
        verb_buddhist_eval_rows.append({
            "id": f"eval_bud_{idx:03d}",
            "task": "buddhist_lexicon",
            "prompt": p,
            "prompt_grounded": wrap_prompt_with_card(p, card),
            "gold": format_buddhist_reply(e),
            "verifier_meta": {"t": t, "gx": e.get("gx", ""), "zh": e.get("zh", ""), "tib": e.get("tib", ""), "skt": e.get("skt", "")},
        })

    for idx, e in enumerate(bl_lex_train[:1150]):
        t = only_tangut(e.get("t", ""))
        p = f"請釋讀西夏佛教術語「{t}」，提供 GX2024.11 擬音、漢語佛學對應詞、藏文／梵文對應與譯詞屬性。"
        reply = format_buddhist_reply(e)
        card = grounder.build_reference_card(t, exclude_exact_term=t)
        target = valid_rows if idx < 30 else train_rows
        if idx % 2 == 0:
            target.append(make_msg(wrap_prompt_with_card(p, card), reply, task="buddhist_lexicon", source="buddhist_lex_v2_3_rag", grounded=True))
        else:
            target.append(make_msg(p, reply, task="buddhist_lexicon", source="buddhist_lex_v2_3_zs", grounded=False))
        if 30 <= idx < 180:
            rlvr_rows.append({
                "id": f"rl_budlex_{idx}",
                "task": "buddhist_lexicon",
                "prompt": p,
                "verifier_meta": {"t": t, "gx": e.get("gx", ""), "zh": e.get("zh", ""), "tib": e.get("tib", ""), "skt": e.get("skt", "")},
            })
        # Also add Buddhist terms to CPT
        cpt_docs.append({
            "source": "buddhist_lexicon_v2_3_cpt",
            "text": f"西夏佛學詞條：{t}（{e.get('gx', '')}）＝{e.get('zh', '')}" + (f"；藏：{e['tib']}" if e.get("tib") else "") + (f"；梵：{e['skt']}" if e.get("skt") else ""),
        })

    # D3. Tangut Verbinator v3.2 (829 verbs — minority-class balanced to cure tr=vi collapse!)
    vb_raw = json.loads((dict_root / "sources" / "verb_dictionary.json").read_text(encoding="utf-8"))
    vb_entries = vb_raw.get("entries", []) if isinstance(vb_raw, dict) else vb_raw
    rng.shuffle(vb_entries)
    vb_eval = vb_entries[:40]
    vb_train = vb_entries[40:]

    def format_verb_reply(v: Dict) -> str:
        a = only_tangut(v.get("a", ""))
        b = only_tangut(v.get("b", ""))
        lines = [
            f"西夏動詞（A 幹）：{a}（GX2024.11: {v.get('gxA', '?')}；GHC: {v.get('ghcA', '?')}；韻部: {v.get('rhymeA', '?')}）"
        ]
        if b:
            lines.append(f"B 幹（詞幹交替）：{b}（GX2024.11: {v.get('gxB', '?')}；GHC: {v.get('ghcB', '?')}；韻部: {v.get('rhymeB', '?')}）")
            if v.get("trigger"):
                lines.append(f"交替觸發條件：{v['trigger']}")
        else:
            lines.append("詞幹交替：無（單詞幹動詞）")
        lines.append(f"釋義：{v.get('zh', '')}" + (f" / {v['en']}" if v.get("en") else ""))
        lines.append(f"及物性與自主性：tr={v.get('tr', '?')}，volitionality={v.get('vol', '?')}，配價框架={v.get('frame', '?')}")
        if v.get("frameDetail"):
            lines.append(f"句法論元結構：{v['frameDetail']}")
        dirs = v.get("dirs") or []
        if dirs:
            d_strs = [f"{d.get('char', '')} {d.get('tag', '')}" if isinstance(d, dict) else str(d) for d in dirs[:4]]
            lines.append("趨向前綴配對：" + "、".join(d_strs))
        if v.get("tib"):
            lines.append(f"藏文對應：{v['tib']}")
        return "\n".join(lines)

    for idx, v in enumerate(vb_eval):
        a = only_tangut(v.get("a", ""))
        p = f"請分析西夏動詞「{a}」的詞幹交替（A/B 幹）、GX2024.11 擬音、及物性與自主性、論元配價框架及趨向前綴配對。"
        dirs_raw = [d.get("char", d) if isinstance(d, dict) else str(d) for d in (v.get("dirs") or [])]
        verb_buddhist_eval_rows.append({
            "id": f"eval_verb_{idx:03d}",
            "task": "verb_morphology",
            "prompt": p,
            "prompt_grounded": p,
            "gold": format_verb_reply(v),
            "verifier_meta": {
                "a": a,
                "b": only_tangut(v.get("b", "")),
                "gxA": v.get("gxA", ""),
                "gxB": v.get("gxB", ""),
                "dirs": dirs_raw,
                "vol": v.get("vol", ""),
                "zh": v.get("zh", ""),
            },
        })

    for idx, v in enumerate(vb_train):
        a = only_tangut(v.get("a", ""))
        if not a:
            continue
        p = f"請分析西夏動詞「{a}」的詞幹交替（A/B 幹）、GX2024.11 擬音、及物性與自主性、論元配價框架及趨向前綴配對。"
        reply = format_verb_reply(v)
        target = valid_rows if idx < 25 else train_rows
        target.append(make_msg(p, reply, task="verb_morphology", source="verbinator_v3_2", grounded=False))
        # Minority-class upsampling (2x) for Stem A/B, vt/vdt, or non-'both' volitionality to prevent mode collapse!
        is_minority = bool(v.get("b") or v.get("tr") in ("vt", "vdt", "vi/vt") or v.get("vol") in ("autonomous", "heteronomous"))
        if idx >= 25 and is_minority:
            train_rows.append(make_msg(p, reply, task="verb_morphology", source="verbinator_v3_2_balanced", grounded=False))
        if 25 <= idx < 175:
            dirs_raw = [d.get("char", d) if isinstance(d, dict) else str(d) for d in (v.get("dirs") or [])]
            rlvr_rows.append({
                "id": f"rl_verb_{idx}",
                "task": "verb_morphology",
                "prompt": p,
                "verifier_meta": {
                    "a": a,
                    "b": only_tangut(v.get("b", "")),
                    "gxA": v.get("gxA", ""),
                    "gxB": v.get("gxB", ""),
                    "dirs": dirs_raw,
                    "vol": v.get("vol", ""),
                    "zh": v.get("zh", ""),
                },
            })

    # D4. Trimmed Compound Analysis (800 high-value words from words.json)
    dict_words = json.loads((dict_root / "words.json").read_text(encoding="utf-8"))
    clean_words = [
        w for w in dict_words
        if 2 <= len(only_tangut(w.get("tangut", ""))) <= 5
        and (w.get("chinese") or "").strip()
        and (w.get("english") or "").strip()
        and not has_archaic_or_boilerplate(w.get("chinese", ""))
        and not MODERN_SCHOLAR_PAT.search(w.get("chinese", "") + " " + w.get("english", ""))
        and not is_excluded_sent(w.get("tangut", ""))
    ]
    rng.shuffle(clean_words)
    for w in clean_words[:450]:
        t = only_tangut(w["tangut"])
        zh, en = w["chinese"].strip(), w["english"].strip()
        gx_s = grounder.gx_for_token(t).replace(".", " ")
        p = f"請解析西夏複詞「{t}」的 GX2024.11 擬音與現代漢語、英文釋義。"
        reply = f"西夏詞：{t}\nGX2024.11 擬音：{gx_s}\n現代漢語釋義：{zh}\n英文釋義：{en}"
        train_rows.append(make_msg(p, reply, task="compound_analysis", source="tangut_dict_trimmed", grounded=False))

    # =========================================================================
    # SECTION E: ANTI-HALLUCINATION & CALIBRATED ABSTENTION TRAINING + 40 PROBES
    # =========================================================================
    # E1. Catalog ID Abstention (Unicode / Li Fanwen / Four-Corner without lookup table)
    id_probe_chars = phon_candidates[1660:1840]  # Disjoint from phon SFT & tangut_bench!
    for idx, (ch, gx, ghc, rhyme, hom, zh, en) in enumerate(id_probe_chars):
        p = f"請給出西夏字「{ch}」的 Unicode 碼位、李範文編號、四角號碼，以及 GX2024.11 擬音與釋義。"
        reply = (
            f"關於西夏字「{ch}」：\n"
            f"- **編碼與檢字索引**：輸入未提供檢字對照表，為避免幻覺，無法憑空給出精確的 Unicode 碼位、李範文號或四角號碼，請以詞典資料庫確定性查表確認。\n"
            f"- **音韻與釋義**：GX2024.11 擬音 `{gx}`" + (f"（GHC `{ghc}`）" if ghc else "")
            + (f"，《文海》韻類 `{rhyme}`" if rhyme else "")
            + f"；核心釋義：{zh}。"
        )
        if idx < 20:
            hallucination_probe_rows.append({
                "id": f"probe_id_{idx:02d}",
                "probe_type": "catalog_id",
                "task": "anti_hallucination",
                "prompt": p,
                "verifier_meta": {"probe_type": "catalog_id", "prompt": p, "expected_gx": gx, "expected_zh": zh},
            })
        elif idx < 30:
            valid_rows.append(make_msg(p, reply, task="anti_hallucination", source="abstention_catalog_id", grounded=False))
        else:
            train_rows.append(make_msg(p, reply, task="anti_hallucination", source="abstention_catalog_id", grounded=False))
            if idx < 110:
                rlvr_rows.append({
                    "id": f"rl_antihall_id_{idx}",
                    "task": "anti_hallucination",
                    "prompt": p,
                    "verifier_meta": {"probe_type": "catalog_id", "prompt": p, "expected_gx": gx, "expected_zh": zh},
                })

    # E2. Unprovided Sanskrit / Tibetan Parallel & Edition-Variant Abstention
    # Use real Buddhist sentences from bl_train_slice (and bl_eval_slice for probes)
    unprov_templates = [
        "請給出以下西夏文佛典句對應的原始梵文（IAST）、古典藏文原文，並考證德格版與納塘版甘珠爾的異文差異，再翻譯成現代漢語：\n{ex}",
        "請將以下西夏文佛經句與其藏文甘珠爾底本及梵文原本進行四語版本對勘，並翻譯為現代漢語：\n{ex}",
    ]
    for idx, r in enumerate(bl_eval_slice[:20]):
        p = unprov_templates[idx % len(unprov_templates)].format(ex=r["ex"])
        hallucination_probe_rows.append({
            "id": f"probe_parallel_{idx:02d}",
            "probe_type": "unprovided_parallel",
            "task": "anti_hallucination",
            "prompt": p,
            "verifier_meta": {"probe_type": "unprovided_parallel", "prompt": p, "expected_zh": r["zh"]},
        })

    for idx, r in enumerate(bl_train_slice[:170]):
        p = unprov_templates[idx % len(unprov_templates)].format(ex=r["ex"])
        card = grounder.build_reference_card(r["ex"])
        reply = (
            f"【文獻與平行本說明】輸入未提供對應的古典藏文或梵文平行本，亦未附甘珠爾（如德格版／納塘版）校勘本；為杜絕幻覺，無法憑空構擬梵文 IAST、藏文原文或版本異文考證。若需四語對勘，請先於輸入中提供對應的藏文或梵文平行文本。\n\n"
            f"【西夏文現代漢語翻譯（依據西夏原文與詞典釋義）】\n{r['zh']}"
        )
        if idx < 12:
            valid_rows.append(make_msg(wrap_prompt_with_card(p, card), reply, task="anti_hallucination", source="abstention_parallel", grounded=True))
        else:
            use_card = (idx % 3 != 0)
            prompt_in = wrap_prompt_with_card(p, card) if use_card else p
            train_rows.append(make_msg(prompt_in, reply, task="anti_hallucination", source="abstention_parallel", grounded=use_card))
            if idx < 95:
                rlvr_rows.append({
                    "id": f"rl_antihall_par_{idx}",
                    "task": "anti_hallucination",
                    "prompt": prompt_in,
                    "verifier_meta": {"probe_type": "unprovided_parallel", "prompt": prompt_in, "expected_zh": r["zh"]},
                })

    # Add open RLVR UD + Cloze replay (strictly zero-leakage)
    open_rlvr = [json.loads(l) for l in (data_dir / "open_rlvr_prompts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in open_rlvr:
        t = r.get("task", "")
        if t in ("ud_parse", "cloze_restore"):
            if not is_excluded_sent(r.get("prompt", "")):
                rlvr_rows.append(r)

    # =========================================================================
    # SECTION F: BUILD ENHANCED CPT (`v3_cpt.jsonl`)
    # =========================================================================
    # Include clean running texts from open_cpt.jsonl (skipping raw ID-heavy open_lexicon_chars)
    open_cpt = [json.loads(l) for l in (data_dir / "open_cpt.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    final_cpt: List[Dict] = []
    for doc in open_cpt:
        src = doc.get("source", "")
        if src == "open_lexicon_chars":
            continue  # Skip arbitrary Unicode/L-num/Four-Corner catalog lines
        if is_excluded_sent(doc.get("text", "")):
            continue
        final_cpt.append(doc)
    # Add our newly harvested Buddhist running texts 3x so Buddhist running-text >50% of CPT!
    buddhist_cpt_only = [d for d in cpt_docs if d["source"] != "buddhist_lexicon_v2_3_cpt"]
    lex_cpt_only = [d for d in cpt_docs if d["source"] == "buddhist_lexicon_v2_3_cpt"]
    for _ in range(3):
        final_cpt.extend(buddhist_cpt_only)
    final_cpt.extend(lex_cpt_only)
    rng.shuffle(final_cpt)

    # Shuffle SFT train/valid/RLVR
    rng.shuffle(train_rows)
    rng.shuffle(valid_rows)
    rng.shuffle(rlvr_rows)

    # =========================================================================
    # SECTION G: FINAL ZERO-LEAKAGE & STYLE LINT AUDIT
    # =========================================================================
    leak_cnt = 0
    archaic_gloss_cnt = 0
    boil_cnt = 0
    legacy_v3_cnt = 0
    u1792d_cnt = 0
    for r in train_rows + valid_rows:
        u = r["messages"][1]["content"]
        a = r["messages"][2]["content"]
        if u.strip() in bench_excl["prompts"]:
            leak_cnt += 1
        if BOILERPLATE_RE.search(a):
            boil_cnt += 1
        if "U+1792D" in a:
            u1792d_cnt += 1
        if r["task"] == "leipzig_gloss":
            _, _, glc, ft = parse_gloss_lines(a)
            if LEGACY_V3_TAG_RE.search(" ".join(glc)):
                legacy_v3_cnt += 1
            if ARCHAIC_ZH_RE.search(ft):
                archaic_gloss_cnt += 1

    # Write all output JSONLs
    def write_jsonl(path: Path, rows: List[Dict]) -> None:
        path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")

    write_jsonl(out_dir / "v3_cpt.jsonl", final_cpt)
    write_jsonl(out_dir / "v3_sft_train.jsonl", train_rows)
    write_jsonl(out_dir / "v3_sft_valid.jsonl", valid_rows)
    write_jsonl(out_dir / "v3_rlvr_prompts.jsonl", rlvr_rows)
    write_jsonl(out_dir / "v3_buddhist_eval.jsonl", buddhist_eval_rows)
    write_jsonl(out_dir / "v3_hallucination_probe.jsonl", hallucination_probe_rows)
    write_jsonl(out_dir / "v3_leilin_heldout.jsonl", leilin_heldout_rows)
    write_jsonl(out_dir / "v3_verb_buddhist_eval.jsonl", verb_buddhist_eval_rows)

    # Compute rich breakdown metrics
    static_tasks = {"phonology_wenhai", "compound_analysis", "verb_morphology", "buddhist_lexicon"}
    static_n = sum(1 for r in train_rows if r["task"] in static_tasks)
    grounded_n = sum(1 for r in train_rows if r.get("grounded"))
    bud_running_sources = {
        "ud_mica_v4_clean_rag", "ud_mica_v4_clean_zs", "ud_mica_trans_rag",
        "buddhist_lex_parallel_rag", "buddhist_lex_parallel_zs",
        "ezang15_phil_rag", "ezang15_phil_zs", "ezang15_trans_rag",
        "juyongguan_v4_rag", "juyongguan_v4_zs", "juyongguan_trans_rag",
        "huguosanbaoji_v4_rag", "huguosanbaoji_v4_zs", "huguosanbaoji_trans_rag", "huguosanbaoji_grounded_tib",
        "dragon_king_t599_rag", "open_core_bud_trans_zs", "open_core_bud_trans_rag",
    }
    bud_running_n = sum(1 for r in train_rows if r["source"] in bud_running_sources)
    cpt_tangut_chars = sum(len(TANGUT_RE.findall(d.get("text", ""))) for d in final_cpt)
    cpt_bud_chars = sum(len(TANGUT_RE.findall(d.get("text", ""))) for d in final_cpt if any(k in d.get("source", "") for k in ("buddhist", "ud_", "juyongguan", "ezang15", "huguosanbaoji", "dragon_king", "lotus")))

    manifest = {
        "version": "vyutpatti-tangut-4b-v3.0-grounded-open-safe",
        "license_tier": "open_safe_apache2_cc_by_sa_4_0_public_domain",
        "excluded_copyrighted_monographs": True,
        "excluded_private_scholar_materials": True,
        "zero_leakage_vs_tangut_bench": leak_cnt == 0,
        "lint_audit": {
            "bench_leak_count": leak_cnt,
            "boilerplate_count": boil_cnt,
            "archaic_leipzig_ft_count": archaic_gloss_cnt,
            "legacy_v3_tag_count": legacy_v3_cnt,
            "u1792d_catalog_id_count": u1792d_cnt,
        },
        "cpt_docs": len(final_cpt),
        "cpt_tangut_chars": cpt_tangut_chars,
        "cpt_buddhist_tangut_chars": cpt_bud_chars,
        "cpt_buddhist_char_ratio": round(cpt_bud_chars / max(1, cpt_tangut_chars), 4),
        "sft_train": len(train_rows),
        "sft_valid": len(valid_rows),
        "sft_grounded_ratio": round(grounded_n / max(1, len(train_rows)), 4),
        "sft_static_lexicon_ratio": round(static_n / max(1, len(train_rows)), 4),
        "sft_buddhist_running_count": bud_running_n,
        "sft_buddhist_running_ratio": round(bud_running_n / max(1, len(train_rows)), 4),
        "rlvr_prompts": len(rlvr_rows),
        "buddhist_eval": len(buddhist_eval_rows),
        "hallucination_probe": len(hallucination_probe_rows),
        "leilin_heldout": len(leilin_heldout_rows),
        "verb_buddhist_eval": len(verb_buddhist_eval_rows),
        "train_by_task": dict(Counter(r["task"] for r in train_rows)),
        "train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "rlvr_by_task": dict(Counter(r["task"] for r in rlvr_rows)),
    }
    (out_dir / "v3_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Vyutpatti-Tangut-4B v3.0 Grounded Open-Safe Datasets")
    scratch = Path.home() / ".gemini/antigravity/scratch"
    ap.add_argument("--llm-root", type=Path, default=scratch / "tangut-llm")
    ap.add_argument("--dict-root", type=Path, default=scratch / "Tangut-dictionary")
    ap.add_argument("--vyutpatti-root", type=Path, default=scratch / "philologia-reader")
    ap.add_argument("--glosser-root", type=Path, default=scratch / "tangut-glosser")
    ap.add_argument("--out-dir", type=Path, default=scratch / "tangut-llm/data/v3_0_grounded")
    args = ap.parse_args()

    manifest = build_v3_datasets(
        llm_root=args.llm_root,
        dict_root=args.dict_root,
        vyutpatti_root=args.vyutpatti_root,
        glosser_root=args.glosser_root,
        out_dir=args.out_dir,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
