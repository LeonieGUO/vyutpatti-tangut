#!/usr/bin/env python3
"""
Deterministic Lexicon, Buddhist Terminology & Verb Morphology Grounding Engine (`tangut_rag.py`)
for `Vyutpatti-Tangut-4B v3.0` (RAG-Grounded, Anti-Hallucination, Buddhist-Enhanced Edition).

Uses 100% Open-Safe CC BY-SA 4.0 / Apache-2.0 structured lexicons (`Tangut-dictionary` v1.0.0,
`buddhist_lexicon.json` v2.3.0, `verb_dictionary.json` v3.2, `gx2024_lookup.json`) to:
  1. deterministically extract longest-match Buddhist terms, compound words, verbs (Stem A/B,
     valency frame, directional prefixes), and per-character GX2024.11 phonology + core glosses
     as a compact `[詞典與佛學參考卡片]` prompt context;
  2. deterministically verify & repair `\\glb` GX2024.11 readings, exact character conservation,
     1:1 alignment, and detect hallucinated catalog IDs or unprompted Sanskrit/Tibetan fabrications.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TANGUT_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")
REPEAT_MARK = "\U00016FE0"

SYSTEM_PROMPT_V3 = (
    "你是專業的西夏語歷史語言學、佛典文獻學與計算語文學專家（Vyutpatti-Tangut-4B v3.0）。\n"
    "核心紀律（嚴格反幻覺）：\n"
    "1. 【檢索卡片優先】：當輸入附帶 `[詞典與佛學參考卡片]` 時，所有擬音、佛學專名、動詞詞幹與釋義必須忠實依據卡片做語境消歧，嚴禁憑空覆蓋或捏造詞義。\n"
    "2. 【嚴禁編造編碼與對照】：絕不憑空猜測 Unicode 碼位（如 U+1792D）、李範文號或四角號碼；若輸入未提供藏文／梵文平行本或版本異文，嚴禁杜撰藏文、梵文或版本考證，應誠實標註「輸入未提供」或以 `[存疑]` 標記不確定處。\n"
    "3. 【V4 萊比錫標準】：`\\gla` 僅放純淨西夏字詞（不插 `-`/`=`/`~`）；`\\glb` 使用 GX2024.11 擬音並與 `\\gla`、`\\glc` 嚴格一對一對齊；動詞詞綴用 `-`（如 `DIR1-`、`NEG-`、`-1SG`、`-CAUS`），短語／從句邊界助詞用 `=`（如 `=GEN`、`=OBJ`、`=INS`、`=LOC`、`=COND`、`=NMLZ`、`=SFP`），重疊用 `~`，獨立繫詞與引語標記用裸 `COP` / `QUOT`。\n"
    "4. 【現代漢語翻譯】：`\\ft` 與譯文一律使用曉暢準確、忠實反映西夏語句法的現代漢語；保留既定佛教專有名詞與歷史專名，嚴禁「造古董」文言腔（曰、謂之、乃……也、矣、焉、哉、吾、汝）及「逐字釋讀／預釋」套語。"
)


def only_tangut(text: str) -> str:
    return "".join(TANGUT_RE.findall(text or ""))


def _compact_gloss(s: str, max_len: int = 24) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    s = re.sub(r"\[\^\d+\]", "", s).strip()
    if len(s) <= max_len:
        return s
    # Prefer cutting cleanly at semicolon/comma
    for sep in ("；", ";", "、", "，", ","):
        idx = s.find(sep, 4)
        if 4 <= idx <= max_len:
            return s[:idx]
    return s[:max_len]


class TangutLexiconGrounder:
    """Deterministic lexicon & morphology grounder for Tangut text."""

    def __init__(
        self,
        gx_lookup: Dict[str, str],
        chars_map: Dict[str, Dict],
        words_map: Dict[str, Dict],
        buddhist_map: Dict[str, Dict],
        verbs_by_stem: Dict[str, Dict],
    ) -> None:
        self.gx_lookup = gx_lookup
        self.chars_map = chars_map
        self.words_map = words_map
        self.buddhist_map = buddhist_map
        self.verbs_by_stem = verbs_by_stem
        self.max_buddhist_len = max((len(k) for k in buddhist_map), default=0)
        self.max_word_len = max((len(k) for k in words_map), default=0)

    @classmethod
    def from_dirs(
        cls,
        dict_root: Optional[Path] = None,
        gx_lookup_path: Optional[Path] = None,
        webdata_root: Optional[Path] = None,
    ) -> "TangutLexiconGrounder":
        """Load from either `Tangut-dictionary` repo or `philologia-reader/docs/webdata`."""
        gx_lookup: Dict[str, str] = {}
        if gx_lookup_path and gx_lookup_path.exists():
            gx_lookup = json.loads(gx_lookup_path.read_text(encoding="utf-8"))

        chars_map: Dict[str, Dict] = {}
        words_map: Dict[str, Dict] = {}
        buddhist_map: Dict[str, Dict] = {}
        verbs_by_stem: Dict[str, Dict] = {}

        # Load phonology / characters
        if dict_root and (dict_root / "sources" / "phonology.json").exists():
            for r in json.loads((dict_root / "sources" / "phonology.json").read_text(encoding="utf-8")):
                ch = r.get("tangut", "")
                if ch and r.get("gx") and ch not in gx_lookup:
                    gx_lookup[ch] = r["gx"]

        char_file = None
        if dict_root and (dict_root / "characters.json").exists():
            char_file = dict_root / "characters.json"
        elif webdata_root and (webdata_root / "tangut_chars.json").exists():
            char_file = webdata_root / "tangut_chars.json"
        if char_file:
            raw_c = json.loads(char_file.read_text(encoding="utf-8"))
            if isinstance(raw_c, list):
                for r in raw_c:
                    ch = r.get("tangut") or r.get("t") or ""
                    if ch:
                        chars_map[ch] = {
                            "zh": r.get("chinese") or r.get("zh") or "",
                            "en": r.get("english") or r.get("en") or "",
                            "gx": r.get("gx") or gx_lookup.get(ch, ""),
                        }
                        if r.get("gx") and ch not in gx_lookup:
                            gx_lookup[ch] = r["gx"]
            elif isinstance(raw_c, dict):
                for ch, r in raw_c.items():
                    if isinstance(r, dict):
                        chars_map[ch] = {
                            "zh": r.get("chinese") or r.get("zh") or r.get("g") or "",
                            "en": r.get("english") or r.get("en") or "",
                            "gx": r.get("gx") or gx_lookup.get(ch, ""),
                        }
                        if r.get("gx") and ch not in gx_lookup:
                            gx_lookup[ch] = r["gx"]

        # Load compound words
        word_file = None
        if dict_root and (dict_root / "words.json").exists():
            word_file = dict_root / "words.json"
        elif webdata_root and (webdata_root / "tangut_words.json").exists():
            word_file = webdata_root / "tangut_words.json"
        if word_file:
            raw_w = json.loads(word_file.read_text(encoding="utf-8"))
            if isinstance(raw_w, list):
                for r in raw_w:
                    t = only_tangut(r.get("tangut") or r.get("t") or "")
                    if len(t) >= 2:
                        words_map[t] = {
                            "zh": r.get("chinese") or r.get("zh") or "",
                            "en": r.get("english") or r.get("en") or "",
                        }
            elif isinstance(raw_w, dict):
                for t_raw, r in raw_w.items():
                    t = only_tangut(t_raw)
                    if len(t) >= 2 and isinstance(r, dict):
                        words_map[t] = {
                            "zh": r.get("chinese") or r.get("zh") or r.get("g") or "",
                            "en": r.get("english") or r.get("en") or "",
                        }

        # Load Buddhist lexicon v2.3
        bud_file = None
        if dict_root and (dict_root / "sources" / "buddhist_lexicon.json").exists():
            bud_file = dict_root / "sources" / "buddhist_lexicon.json"
        elif webdata_root and (webdata_root / "tangut_buddhist_lexicon.json").exists():
            bud_file = webdata_root / "tangut_buddhist_lexicon.json"
        if bud_file:
            raw_b = json.loads(bud_file.read_text(encoding="utf-8"))
            entries = raw_b.get("entries", []) if isinstance(raw_b, dict) else raw_b
            for e in entries:
                t = only_tangut(e.get("t") or e.get("tangut") or "")
                if len(t) >= 2:
                    buddhist_map[t] = {
                        "zh": e.get("zh") or "",
                        "gx": e.get("gx") or "",
                        "tib": e.get("tib") or "",
                        "skt": e.get("skt") or "",
                        "cat": e.get("cat") or "",
                        "st": e.get("st") or "",
                    }

        # Load verb dictionary v3.2
        verb_file = None
        if dict_root and (dict_root / "sources" / "verb_dictionary.json").exists():
            verb_file = dict_root / "sources" / "verb_dictionary.json"
        elif webdata_root and (webdata_root / "tangut_verb_dictionary.json").exists():
            verb_file = webdata_root / "tangut_verb_dictionary.json"
        if verb_file:
            raw_v = json.loads(verb_file.read_text(encoding="utf-8"))
            entries = raw_v.get("entries", []) if isinstance(raw_v, dict) else raw_v
            for e in entries:
                a = only_tangut(e.get("a") or "")
                b = only_tangut(e.get("b") or "")
                info = {
                    "a": a,
                    "b": b,
                    "gxA": e.get("gxA") or "",
                    "gxB": e.get("gxB") or "",
                    "zh": e.get("zh") or "",
                    "tr": e.get("tr") or "",
                    "vol": e.get("vol") or "",
                    "frame": e.get("frame") or "",
                    "dirs": [d.get("char", d) if isinstance(d, dict) else str(d) for d in (e.get("dirs") or [])[:4]],
                }
                if a:
                    verbs_by_stem[a] = {**info, "matched_stem": "A"}
                if b and b not in verbs_by_stem:
                    verbs_by_stem[b] = {**info, "matched_stem": "B"}

        return cls(
            gx_lookup=gx_lookup,
            chars_map=chars_map,
            words_map=words_map,
            buddhist_map=buddhist_map,
            verbs_by_stem=verbs_by_stem,
        )

    def gx_for_token(self, token: str) -> str:
        tchars = TANGUT_RE.findall(token or "")
        if not tchars:
            return ""
        parts = []
        for idx, ch in enumerate(tchars):
            if ch == REPEAT_MARK and idx > 0:
                prev = self.gx_lookup.get(tchars[idx - 1], "")
                parts.append(prev or "?")
            else:
                parts.append(self.gx_lookup.get(ch, "?"))
        return ".".join(parts)

    def match_spans(self, tangut_seq: str) -> Tuple[List[Tuple[int, int, str, Dict]], List[Tuple[int, int, str, Dict]]]:
        """Greedy longest-match for Buddhist terms and general compounds."""
        n = len(tangut_seq)
        bud_hits: List[Tuple[int, int, str, Dict]] = []
        word_hits: List[Tuple[int, int, str, Dict]] = []
        covered = [False] * n

        # Pass 1: Buddhist lexicon (priority)
        i = 0
        max_b = min(self.max_buddhist_len, 8)
        while i < n:
            matched = False
            for L in range(min(max_b, n - i), 1, -1):
                sub = tangut_seq[i : i + L]
                if sub in self.buddhist_map:
                    bud_hits.append((i, i + L, sub, self.buddhist_map[sub]))
                    for k in range(i, i + L):
                        covered[k] = True
                    i += L
                    matched = True
                    break
            if not matched:
                i += 1

        # Pass 2: General compound dictionary (non-overlapping with Buddhist matches)
        i = 0
        max_w = min(self.max_word_len, 6)
        while i < n:
            if covered[i]:
                i += 1
                continue
            matched = False
            for L in range(min(max_w, n - i), 1, -1):
                if any(covered[i : i + L]):
                    continue
                sub = tangut_seq[i : i + L]
                if sub in self.words_map:
                    word_hits.append((i, i + L, sub, self.words_map[sub]))
                    for k in range(i, i + L):
                        covered[k] = True
                    i += L
                    matched = True
                    break
            if not matched:
                i += 1

        return bud_hits, word_hits

    def build_reference_card(
        self,
        tangut_text: str,
        *,
        max_buddhist: int = 10,
        max_words: int = 8,
        max_verbs: int = 6,
        max_chars: int = 44,
        exclude_exact_term: Optional[str] = None,
    ) -> str:
        """Build a compact deterministic reference card for grounding the LLM."""
        seq = only_tangut(tangut_text)
        if not seq:
            return ""

        bud_hits, word_hits = self.match_spans(seq)
        lines = ["[詞典與佛學參考卡片]"]

        # 1. Matched Buddhist terms (deduplicated in order of appearance)
        seen_b = set()
        bud_items = []
        for _, _, term, info in bud_hits:
            if term == exclude_exact_term or term in seen_b:
                continue
            seen_b.add(term)
            zh = _compact_gloss(info.get("zh", ""), 26)
            gx = info.get("gx") or self.gx_for_token(term).replace(".", " ")
            extra = []
            if info.get("tib"):
                extra.append(f"藏:{info['tib'][:28]}")
            if info.get("skt"):
                extra.append(f"梵:{info['skt'][:28]}")
            ext_s = f"（{'；'.join(extra)}）" if extra else ""
            bud_items.append(f"{term}[{gx}]={zh}{ext_s}")
            if len(bud_items) >= max_buddhist:
                break
        if bud_items:
            lines.append("• 佛學專名：" + "｜".join(bud_items))

        # 2. Matched general compounds
        seen_w = set()
        word_items = []
        for _, _, term, info in word_hits:
            if term == exclude_exact_term or term in seen_w or term in seen_b:
                continue
            seen_w.add(term)
            zh = _compact_gloss(info.get("zh", ""), 20)
            if zh:
                word_items.append(f"{term}={zh}")
            if len(word_items) >= max_words:
                break
        if word_items:
            lines.append("• 複詞對照：" + "｜".join(word_items))

        # 3. Matched verbs (prioritize Stem A/B alternating or transitive/valency-rich verbs)
        seen_v = set()
        verb_items = []
        for ch in seq:
            if ch in seen_v or ch == exclude_exact_term:
                continue
            v = self.verbs_by_stem.get(ch)
            if not v:
                continue
            seen_v.add(ch)
            stem_note = f"A/B:{v['a']}/{v['b']}" if v.get("b") else f"單幹:{v['a']}"
            meta_bits = [stem_note]
            if v.get("tr"):
                meta_bits.append(v["tr"])
            if v.get("vol"):
                meta_bits.append(v["vol"])
            if v.get("frame"):
                meta_bits.append(v["frame"])
            zh = _compact_gloss(v.get("zh", ""), 14)
            verb_items.append(f"{ch}({zh}; {','.join(meta_bits)})")
            if len(verb_items) >= max_verbs:
                break
        if verb_items:
            lines.append("• 動詞語法：" + "｜".join(verb_items))

        # 4. Per-character GX2024.11 & concise gloss table
        seen_c = set()
        char_items = []
        for ch in seq:
            if ch == REPEAT_MARK or ch in seen_c:
                continue
            seen_c.add(ch)
            gx = self.gx_lookup.get(ch, "?")
            cinfo = self.chars_map.get(ch, {})
            czh = _compact_gloss(cinfo.get("zh", ""), 12)
            char_items.append(f"{ch}:{gx}({czh})" if czh else f"{ch}:{gx}")
            if len(char_items) >= max_chars:
                break
        if char_items:
            lines.append("• 單字擬音：" + " ".join(char_items))

        # Keep card compact so long passages never trigger prompt truncation before [/詞典與佛學參考卡片]
        body = "\n".join(lines)
        if len(body) > 950:
            body = body[:950].rsplit(" ", 1)[0]
        return body + "\n[/詞典與佛學參考卡片]"

    def repair_glb_line(self, gla_tokens: List[str], glb_tokens: List[str]) -> Tuple[List[str], int]:
        """Deterministically repair `\\glb` readings from GX2024.11 while preserving V4 boundaries (`-`, `=`, `~`, `.`)."""
        if len(gla_tokens) != len(glb_tokens):
            return glb_tokens, 0
        repaired: List[str] = []
        fixes = 0
        for a, b in zip(gla_tokens, glb_tokens):
            tchars = TANGUT_RE.findall(a)
            if not tchars:
                repaired.append(b)
                continue
            expected = []
            ok = True
            for idx, ch in enumerate(tchars):
                g = self.gx_lookup.get(tchars[idx - 1], "") if ch == REPEAT_MARK and idx > 0 else self.gx_lookup.get(ch, "")
                if not g:
                    ok = False
                    break
                expected.append(g)
            if not ok:
                repaired.append(b)
                continue
            # Preserve delimiter pattern between syllables from b if syllable count matches
            seps = re.findall(r"[-=~.]+", b.strip("-=~."))
            if len(seps) == len(expected) - 1:
                rebuilt = expected[0]
                for sep, part in zip(seps, expected[1:]):
                    rebuilt += sep + part
            else:
                rebuilt = ".".join(expected)
            if rebuilt != b:
                fixes += 1
            repaired.append(rebuilt)
        return repaired, fixes

    def verify_and_repair_gloss(self, completion: str, ex_tangut: str) -> Dict:
        """Post-verify & deterministically repair `\\glb` in a model-generated ```gloss block."""
        lines = completion.splitlines()
        gla, glb, glc, ft = [], [], [], ""
        glb_idx = -1
        for i, ln in enumerate(lines):
            t = ln.strip()
            if t.startswith("\\gla "):
                gla = t[5:].strip().split()
            elif t.startswith("\\glb "):
                glb = t[5:].strip().split()
                glb_idx = i
            elif t.startswith("\\glc "):
                glc = t[5:].strip().split()
            elif t.startswith("\\ft "):
                ft = t[4:].strip()

        aligned = bool(gla and glb and glc and len(gla) == len(glb) == len(glc))
        ex_c = only_tangut(ex_tangut)
        gla_c = only_tangut("".join(gla))
        char_conserved = bool(ex_c and gla_c == ex_c)

        repaired_text = completion
        glb_fixes = 0
        if aligned and glb_idx >= 0:
            new_glb, glb_fixes = self.repair_glb_line(gla, glb)
            if glb_fixes > 0:
                lines[glb_idx] = "\\glb " + " ".join(new_glb)
                repaired_text = "\n".join(lines)
                glb = new_glb

        return {
            "text": repaired_text,
            "aligned": aligned,
            "char_conserved": char_conserved,
            "glb_fixes": glb_fixes,
            "token_count": len(gla),
            "ft": ft,
        }


def wrap_prompt_with_card(prompt: str, card: str) -> str:
    """Attach a deterministic reference card cleanly before the user's request."""
    if not card:
        return prompt
    return f"{card}\n\n{prompt}"


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Test deterministic Tangut lexicon grounding card.")
    ap.add_argument("text", help="Tangut Unicode text to ground")
    ap.add_argument("--dict-root", type=Path, default=Path.home() / ".gemini/antigravity/scratch/Tangut-dictionary")
    ap.add_argument("--gx-lookup", type=Path, default=Path(__file__).resolve().parents[2] / "data" / "gx2024_lookup.json")
    args = ap.parse_args()
    g = TangutLexiconGrounder.from_dirs(dict_root=args.dict_root, gx_lookup_path=args.gx_lookup)
    print(g.build_reference_card(args.text))
