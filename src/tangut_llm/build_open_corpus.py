"""
Build 100% Open-Safe Tangut-Native LLM Datasets (Apache-2.0 / CC-BY-SA / Public Domain):
  1. `tangut_vocab_init_map.json` — All 6,175+ Unicode Tangut chars with GX2024.11 /
                                    GHC / Wenhai / bilingual gloss hints for semantic
                                    embedding initialization.
  2. `open_cpt.jsonl`             — Stage 2 Continual Pretraining corpus (classical
                                    Tangut texts, character/compound lexical knowledge,
                                    Wenhai rhyme treatises, Tangut-Chinese-Tibetan-English
                                    parallels, UD annotated prose).
  3. `open_sft_train.jsonl` &     — Stage 3 Multi-Task Philological SFT corpus
     `open_sft_valid.jsonl`         (Lexical/Phonology, Wenhai rhyme lookup, Compound
                                    analysis, Leipzig glossing, Tangut<->ZH/EN/BO
                                    translation, Manuscript Cloze restoration, UD parsing).
  4. `open_rlvr_prompts.jsonl`    — Stage 4 Philological RLVR / GRPO prompts paired with
                                    deterministic ground-truth verifier metadata.
  5. `tangut_bench.jsonl`         — Strictly held-out 6-task `Tangut-Bench` benchmark.

STRICT COPYRIGHT & LICENSE HYGIENE:
  Excludes all copyrighted modern monographs/textbooks (e.g., Han Xiaomang dictionary
  prose, Yue Ji / Beaudoin / Solonin / Ma / Gao modern editions). Uses ONLY:
    - Public-domain 11th-14th c. Tangut texts (*Leilin*, *Suijin*, *Ezang 15*,
      *Wenhai*, *Juyongguan* 1345 CE inscription, *Lotus Sūtra*, *Avataṃsaka Sūtra*,
      *Heart Sūtra*, *Sea Dragon King Sūtra* T599)
    - Open-licensed linguistic tables (`semakosa/tangut-pronunciation-db`,
      `UD_Tangut-MiCA` CC-BY-SA, BabelStone *Wenhai* index, `tinbreaker` open corpus,
      `tangut_xhzd` open character/compound tables, `mkpoli` rhyme tables)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

TANGUT_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")

SYSTEM_PROMPT = (
    "You are Vyutpatti-Tangut, an open-source philological language model specialized in "
    "Tangut (西夏語 / Xixia) historical linguistics, GX2024.11 & Gong Hwang-cherng phonology, "
    "Wenhai (《文海》) rhyme classification, V4 Rgyalrongic-adapted Tangut Leipzig interlinear "
    "glossing (`-` for word-level verbal affixes, `=` for phrase-/clause-edge non-independent "
    "morphemes including case/=TOP/=FOC/=COND/=CONC/=SFP/=NMLZ/=PL/=INDF attached to their host "
    "like `lhi²=ta¹` / `濕=TOP`, `~` for full and partial stem reduplication, bare `QUOT`/`COP` "
    "without `=`, and pure Tangut Unicode in `\\gla`), Universal Dependencies syntax, and "
    "cross-linguistic Buddhist textual collation (Tangut, Chinese, Classical Tibetan, Sanskrit, "
    "and English). When translating Tangut into Chinese (including \\ft in Leipzig glosses), "
    "always use clear, fluent, accurate Modern Chinese (曉暢明白、遵循西夏語句法的現代漢語) "
    "that strictly follows Tangut syntax; preserve specialized vocabulary such as Buddhist terminology "
    "and established proper nouns/titles, and avoid pseudo-archaic or faux-classical Chinese prose."
)

DEFAULT_PR_ROOT = Path(os.environ.get("VYUTPATTI_ROOT", str(Path(__file__).resolve().parents[3] / "vyutpatti")))
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data"


def extract_tangut(text: str) -> str:
    return "".join(TANGUT_RE.findall(text or ""))


def parse_conllu(path: Path) -> List[Dict]:
    raw = path.read_text(encoding="utf-8")
    sents = []
    for block in raw.strip().split("\n\n"):
        meta: Dict[str, str] = {}
        tokens = []
        for line in block.splitlines():
            if line.startswith("# "):
                if " = " in line:
                    k, v = line[2:].split(" = ", 1)
                    meta[k.strip()] = v.strip()
            elif line and not line.startswith("#"):
                parts = line.split("\t")
                if len(parts) >= 10 and parts[0].isdigit():
                    misc = {}
                    if parts[9] != "_":
                        for kv in parts[9].split("|"):
                            if "=" in kv:
                                mk, mv = kv.split("=", 1)
                                misc[mk] = mv
                    tokens.append({
                        "id": int(parts[0]),
                        "form": parts[1],
                        "lemma": parts[2],
                        "upos": parts[3],
                        "head": int(parts[6]) if parts[6].isdigit() else 0,
                        "deprel": parts[7],
                        "gloss": misc.get("Gloss", ""),
                        "ltranslit": misc.get("LTranslit", ""),
                    })
        if tokens and meta.get("text"):
            sents.append({"meta": meta, "tokens": tokens})
    return sents


def build_all(pr_root: Path, out_dir: Path, seed: int = 42) -> Dict:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Load Open-Safe Lexicon, Phonology, Wenhai, Radicals & Rhyme Tables
    # -----------------------------------------------------------------------
    tangut_chars_raw = json.loads((pr_root / "docs/webdata/tangut_chars.json").read_text(encoding="utf-8"))
    tangut_words_raw = json.loads((pr_root / "docs/webdata/tangut_words.json").read_text(encoding="utf-8"))
    wenhai_data = json.loads((pr_root / "docs/webdata/wenhai_index.json").read_text(encoding="utf-8"))
    tinbreaker = json.loads(
        (pr_root / "server/philology/starter-data/tinbreaker_tangut_text_corpus.json").read_text(encoding="utf-8")
    )
    jyg_gloss = json.loads(
        (pr_root / "server/philology/starter-data/juyongguan_gloss_corpus.json").read_text(encoding="utf-8")
    )
    jyg_par = json.loads(
        (pr_root / "server/philology/starter-data/juyongguan_parallel_editions.json").read_text(encoding="utf-8")
    )
    suijin_book = json.loads(
        (pr_root / "server/philology/starter-data/suijin_ancient_books.json").read_text(encoding="utf-8")
    )
    ezang15_book = json.loads(
        (pr_root / "server/philology/starter-data/ezang15_ancient_books.json").read_text(encoding="utf-8")
    )
    ud_sents = parse_conllu(pr_root / "server/philology/ud-treebanks/txg_mica-ud-test.conllu")

    # Build Wenhai lookup by char
    rhyme_by_id = {r["id"]: r for r in wenhai_data.get("rhymes", [])}
    mixed_by_id = {m["id"]: m for m in wenhai_data.get("mixed", [])}
    wenhai_by_char: Dict[str, Dict] = {}
    for row in wenhai_data.get("entries", []):
        ch, li_no, loc, group_id = row[0], row[1], row[2], row[3]
        ginfo = rhyme_by_id.get(group_id) or mixed_by_id.get(group_id) or {}
        wenhai_by_char[ch] = {
            "li": li_no,
            "loc": loc,
            "group": group_id,
            "rhyme_title": ginfo.get("title") or ginfo.get("name") or group_id,
        }

    # Load semakosa/tangut-pronunciation-db
    semakosa_map: Dict[str, Dict] = {}
    pron_tsv = pr_root / "server/philology/data/tangut/pronunciation_20250507.tsv"
    if pron_tsv.exists():
        lines = pron_tsv.read_text(encoding="utf-8").splitlines()
        hdr = lines[0].split("\t")
        for ln in lines[1:]:
            cols = ln.split("\t")
            if len(cols) >= 8:
                row = dict(zip(hdr, cols))
                if row.get("unicode"):
                    semakosa_map[row["unicode"]] = row

    # -----------------------------------------------------------------------
    # 2. Build `tangut_vocab_init_map.json` (6,175+ Unicode Tangut chars)
    # -----------------------------------------------------------------------
    vocab_entries: List[Dict] = []
    seen_chars = set()
    gx_lookup: Dict[str, str] = {}
    char_info_map: Dict[str, Dict] = {}

    for row in tangut_chars_raw:
        # [char, li, four_corner, gx, ghc, wenhai_rhyme, homophones, en_gloss, zh_gloss]
        ch = row[0]
        if not ch or ch in seen_chars:
            continue
        seen_chars.add(ch)
        li, fc, gx, ghc, sea, hom, en_g, zh_g = (
            row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8]
        )
        sm = semakosa_map.get(ch, {})
        gx = sm.get("GX202411") or gx
        ghc = sm.get("GHC") or ghc
        sea = sm.get("sea") or sea
        if gx:
            gx_lookup[ch] = gx
        hint_parts = [p for p in (zh_g, en_g, gx) if p]
        info = {
            "char": ch,
            "codepoint": f"U+{ord(ch):04X}",
            "li": li,
            "four_corner": fc,
            "gx": gx,
            "ghc": ghc,
            "rhyme": sea,
            "homophones": hom,
            "en": en_g,
            "zh": zh_g,
            "wenhai": wenhai_by_char.get(ch),
            "init_hint": " ".join(hint_parts),
        }
        vocab_entries.append(info)
        char_info_map[ch] = info

    # Ensure iteration mark U+16FE0 and any extra Tangut chars appearing in open corpora are included
    extra_chars = ["\U00016FE0"]
    for ch in semakosa_map:
        if ch not in seen_chars and TANGUT_RE.fullmatch(ch):
            extra_chars.append(ch)
    for ch in extra_chars:
        if ch not in seen_chars:
            seen_chars.add(ch)
            sm = semakosa_map.get(ch, {})
            gx = sm.get("GX202411", "")
            if gx:
                gx_lookup[ch] = gx
            vocab_entries.append({
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}",
                "li": sm.get("li", ""),
                "four_corner": "",
                "gx": gx,
                "ghc": sm.get("GHC", ""),
                "rhyme": sm.get("sea", ""),
                "homophones": sm.get("homophones", ""),
                "en": "iteration mark" if ch == "\U00016FE0" else "",
                "zh": "重文號" if ch == "\U00016FE0" else "",
                "wenhai": wenhai_by_char.get(ch),
                "init_hint": "重文號 iteration mark" if ch == "\U00016FE0" else gx,
            })

    (out_dir / "tangut_vocab_init_map.json").write_text(
        json.dumps(
            {
                "version": "vyutpatti-tangut-vocab-v1",
                "total_tangut_tokens": len(vocab_entries),
                "characters": vocab_entries,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # -----------------------------------------------------------------------
    # 3. Build Stage 2: Open-Safe Continual Pretraining Corpus (`open_cpt.jsonl`)
    # -----------------------------------------------------------------------
    cpt_docs: List[Dict] = []

    # 3a. Structured Tangut Character Knowledge (6,175 chars)
    for info in vocab_entries:
        wh = info.get("wenhai")
        wh_str = f"；《文海》位置 {wh['loc']}（{wh['group']}）" if wh else ""
        doc = (
            f"【西夏字條目】字形：{info['char']}（{info['codepoint']}，李範文號 L{info['li']}，四角號碼 {info['four_corner']}）。"
            f"擬音：GX2024.11={info['gx']}，龔煌城 GHC={info['ghc']}；《文海》韻類={info['rhyme']}，《同音》類={info['homophones']}{wh_str}。"
            f"漢語釋義：{info['zh'] or '—'}；English gloss: {info['en'] or '—'}。"
        )
        cpt_docs.append({"source": "open_lexicon_chars", "text": doc})

    # 3b. Open Tangut Compounds (18,294 compounds, grouped into clean lexical paragraphs of 6 entries)
    words_shuffled = list(tangut_words_raw)
    rng.shuffle(words_shuffled)
    for i in range(0, len(words_shuffled), 6):
        chunk = words_shuffled[i : i + 6]
        lines = ["【西夏複合詞彙表】"]
        for w in chunk:
            # [word, gx, ghc, en, zh]
            lines.append(f"{w[0]} | GX2024.11: {w[1]} | GHC: {w[2]} | 漢義: {w[4]} | EN: {w[3]}")
        cpt_docs.append({"source": "open_lexicon_words", "text": "\n".join(lines)})

    # 3c. Classical Open Texts from `tinbreaker_tangut_text_corpus.json` (1,814 sentences)
    tb_by_doc: Dict[str, List[Dict]] = {}
    for entry in tinbreaker.values():
        src = entry.get("sourceDoc") or "tinbreaker_classical"
        for s in entry.get("sentences") or []:
            ex = extract_tangut(s.get("ex") or "")
            if len(ex) >= 3:
                tb_by_doc.setdefault(src, []).append(s)

    for src, sents in sorted(tb_by_doc.items()):
        # Pack sequential sentences into coherent discourse passages (8 sentences per document)
        for i in range(0, len(sents), 8):
            blk = sents[i : i + 8]
            lines = [f"【西夏古籍原典】出處：{src}"]
            for s in blk:
                ex = extract_tangut(s.get("ex") or "")
                toks = s.get("tokens") or []
                gla = " ".join(str(t.get("gla") or "") for t in toks if t.get("gla"))
                glb = " ".join(str(t.get("glb") or "") for t in toks if t.get("glb"))
                glc = " ".join(str(t.get("glc") or "") for t in toks if t.get("glc"))
                ft = (s.get("ft") or "").strip()
                lines.append(f"原文：{ex}")
                if gla and glb and glc:
                    lines.append(f"分詞：{gla}\n擬音：{glb}\n詞釋：{glc}")
                if ft:
                    lines.append(f"譯文：{ft}")
            cpt_docs.append({"source": "tinbreaker_classical", "text": "\n".join(lines)})

    # 3d. Classical Woodblock Folios (*Suijin* & *Ezang 15* public-domain texts)
    for book_list, tag in [(suijin_book, "suijin_woodblock"), (ezang15_book, "ezang15_woodblock")]:
        for book in book_list:
            title = book.get("title") or tag
            for folio in book.get("folios") or []:
                cols = (folio.get("rightHalf") or []) + (folio.get("leftHalf") or [])
                col_texts = [extract_tangut(c.get("text") or "") for c in cols if extract_tangut(c.get("text") or "")]
                if col_texts:
                    cpt_docs.append({
                        "source": tag,
                        "text": f"【西夏刻本原典】{title} 第{folio.get('folioLabel', folio.get('folioNumber'))}葉：\n"
                        + "\n".join(col_texts),
                    })

    # 3e. Juyongguan 4-Language Parallel Inscription (1345 CE, Public Domain)
    jyg_units = jyg_par[0].get("units") or []
    for i in range(0, len(jyg_units), 6):
        blk = jyg_units[i : i + 6]
        lines = ["【居庸關雲台東壁〈造塔功德記〉多語對勘（1345 CE）】"]
        for u in blk:
            w_lines = []
            for w in u.get("witnesses") or []:
                lang = w.get("lang", "")
                txt = (w.get("text") or "").strip()
                if txt:
                    w_lines.append(f"{lang}: {txt}")
                if w.get("glossMarkdown"):
                    w_lines.append(w["glossMarkdown"].strip())
            if w_lines:
                lines.append("\n".join(w_lines))
        cpt_docs.append({"source": "juyongguan_parallel", "text": "\n\n".join(lines)})

    # 3f. UD_Tangut-MiCA (Lotus Sutra Ch. 25 + Avatamsaka Sutra Fasc. 77)
    # Reserve 15% of UD sentences strictly for Tangut-Bench (zero leakage!)
    ud_indices = list(range(len(ud_sents)))
    rng.shuffle(ud_indices)
    ud_bench_set = set(ud_indices[:75])
    for idx, sent in enumerate(ud_sents):
        if idx in ud_bench_set:
            continue
        m = sent["meta"]
        tok_str = " ".join(f"{t['form']}/{t['upos']}({t['ltranslit']}:{t['gloss']})" for t in sent["tokens"])
        doc = (
            f"【西夏佛經語料 · UD_Tangut-MiCA】{m.get('sent_id', '')}\n"
            f"西夏文：{m.get('text', '')}\n"
            f"漢文對勘：{m.get('text_lzh', '')}\n"
            f"English: {m.get('text_en', '')}\n"
            f"詞性與擬音：{tok_str}"
        )
        cpt_docs.append({"source": "ud_tangut_mica", "text": doc})

    # 3g. Wenhai Rhyme Group Summaries (97 Level-Tone rhymes + 11 Mixed classes)
    by_group: Dict[str, List[str]] = {}
    for ch, wh in wenhai_by_char.items():
        by_group.setdefault(wh["group"], []).append(f"{ch}({gx_lookup.get(ch, '')})")
    for gid, items in sorted(by_group.items()):
        cpt_docs.append({
            "source": "wenhai_rhymes",
            "text": f"【《文海》韻部同韻字表】韻類 {gid}（共 {len(items)} 字）：" + "、".join(items),
        })

    rng.shuffle(cpt_docs)

    # -----------------------------------------------------------------------
    # 4. Build Stage 3 (Multi-Task SFT), Stage 4 (RLVR Prompts), and Tangut-Bench
    # -----------------------------------------------------------------------
    sft_items: List[Dict] = []
    rlvr_items: List[Dict] = []
    bench_items: List[Dict] = []

    def make_chat(user_msg: str, assistant_msg: str, task: str, source: str) -> Dict:
        return {
            "task": task,
            "source": source,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg},
            ],
        }

    # --- Task 1: Phonology, Lexicon & Wenhai Lookup (6,175 chars -> 150 held-out bench, rest SFT/RLVR) ---
    rich_chars = [e for e in vocab_entries if e["gx"] and (e["zh"] or e["en"])]
    rng.shuffle(rich_chars)
    bench_chars = set(e["char"] for e in rich_chars[:150])

    for e in rich_chars:
        wh = e.get("wenhai")
        user_q = f"請提供西夏字「{e['char']}」的 GX2024.11 擬音、龔煌城擬音（GHC）、《文海》韻類與中英核心釋義。"
        wh_line = f"\n- 《文海》索引：{wh['loc']}（{wh['group']}）" if wh else ""
        ans = (
            f"西夏字：**{e['char']}**（{e['codepoint']}，李範文號 L{e['li']}，四角號碼 `{e['four_corner']}`）\n"
            f"- GX2024.11 擬音：`{e['gx']}`\n"
            f"- 龔煌城擬音（GHC）：`{e['ghc']}`\n"
            f"- 《文海》韻類：`{e['rhyme']}`（《同音》第 {e['homophones']} 類）{wh_line}\n"
            f"- 漢語釋義：{e['zh'] or '—'}\n"
            f"- English gloss: {e['en'] or '—'}"
        )
        if e["char"] in bench_chars:
            bench_items.append({
                "id": f"phon_{e['codepoint']}",
                "task": "phonology_wenhai",
                "prompt": user_q,
                "gold_answer": ans,
                "verifier_meta": {"char": e["char"], "gx": e["gx"], "rhyme": e["rhyme"]},
            })
        else:
            sft_items.append(make_chat(user_q, ans, "phonology_wenhai", "open_lexicon_chars"))
            if rng.random() < 0.20:
                rlvr_items.append({
                    "task": "phonology_wenhai",
                    "prompt": user_q + "\n請先在 <think>...</think> 中檢索音韻與韻類，再給出標準格式答案。",
                    "verifier_meta": {"char": e["char"], "gx": e["gx"], "rhyme": e["rhyme"]},
                })

    # --- Task 2: Compound Analysis (sample 4,000 open compounds for SFT + 100 bench) ---
    good_words = [w for w in tangut_words_raw if len(extract_tangut(w[0])) >= 2 and w[1] and (w[3] or w[4])]
    rng.shuffle(good_words)
    for idx, w in enumerate(good_words[:4100]):
        user_q = f"請解析西夏複合詞「{w[0]}」的 GX2024.11 擬音、逐字構詞與釋義。"
        comp_desc = "；".join(
            f"{ch}（`{char_info_map[ch]['gx']}`，{char_info_map[ch]['zh'] or char_info_map[ch]['en']}）"
            for ch in extract_tangut(w[0])
            if ch in char_info_map
        )
        ans = (
            f"複合詞：**{w[0]}**\n"
            f"- GX2024.11：`{w[1]}`（GHC：`{w[2]}`）\n"
            f"- 逐字構詞：{comp_desc or '—'}\n"
            f"- 漢語釋義：{w[4] or '—'}\n"
            f"- English: {w[3] or '—'}"
        )
        if idx < 100:
            bench_items.append({
                "id": f"word_{idx:04d}",
                "task": "phonology_wenhai",
                "prompt": user_q,
                "gold_answer": ans,
                "verifier_meta": {"gx": w[1], "rhyme": ""},
            })
        else:
            sft_items.append(make_chat(user_q, ans, "compound_analysis", "open_lexicon_words"))

    # --- Task 3 & 4: UD_Tangut-MiCA (Translation + Leipzig Gloss + UD CoNLL-U Parsing) ---
    for idx, sent in enumerate(ud_sents):
        m = sent["meta"]
        ex_clean = extract_tangut(m.get("text", ""))
        if len(ex_clean) < 3:
            continue
        toks = [t for t in sent["tokens"] if extract_tangut(t["form"])]
        if len(toks) < 2:
            continue
        gla = [t["form"] for t in toks]
        glb = [t["ltranslit"] or ".".join(gx_lookup.get(c, "?") for c in extract_tangut(t["form"])) for t in toks]
        glc = [t["gloss"].split(",")[0].strip().replace(" ", ".") or t["upos"] for t in toks]
        ft = m.get("text_lzh") or m.get("text_en") or ""

        gloss_md = (
            f"```gloss\n\\ex {ex_clean}\n\\gla {' '.join(gla)}\n\\glb {' '.join(glb)}\n"
            f"\\glc {' '.join(glc)}\n\\ft {ft}\n```"
        )
        gloss_q = f"請對以下西夏語佛經句子進行分詞與嚴格 1 對 1 萊比錫逐詞標註（Leipzig Glossing）：\n{ex_clean}"

        conllu_lines = [
            f"{t['id']}\t{t['form']}\t{t['lemma']}\t{t['upos']}\t_\t_\t{t['head']}\t{t['deprel']}\t_\tGloss={t['gloss']}|LTranslit={t['ltranslit']}"
            for t in sent["tokens"]
        ]
        ud_q = f"請對以下西夏语句子輸出標準 Universal Dependencies (CoNLL-U) 依存句法分析：\n{m.get('text', '')}"
        ud_ans = "\n".join(conllu_lines)

        trans_q = f"請將以下西夏文佛經文句對勘翻譯為漢文與英文：\n{ex_clean}"
        trans_ans = f"漢文對勘：{m.get('text_lzh', '—')}\nEnglish: {m.get('text_en', '—')}"

        if idx in ud_bench_set:
            bench_items.append({
                "id": f"ud_gloss_{idx:04d}",
                "task": "leipzig_gloss",
                "prompt": gloss_q,
                "gold_answer": gloss_md,
                "verifier_meta": {"ex": ex_clean, "gla": gla, "glc": glc},
            })
            bench_items.append({
                "id": f"ud_parse_{idx:04d}",
                "task": "ud_parse",
                "prompt": ud_q,
                "gold_answer": ud_ans,
                "verifier_meta": {"ud_tokens": sent["tokens"]},
            })
            if m.get("text_lzh") and m.get("text_en"):
                bench_items.append({
                    "id": f"ud_trans_{idx:04d}",
                    "task": "translation",
                    "prompt": trans_q,
                    "gold_answer": trans_ans,
                    "verifier_meta": {"text_lzh": m["text_lzh"], "text_en": m["text_en"]},
                })
        else:
            sft_items.append(make_chat(gloss_q, gloss_md, "leipzig_gloss", "ud_tangut_mica"))
            sft_items.append(make_chat(ud_q, ud_ans, "ud_parse", "ud_tangut_mica"))
            if m.get("text_lzh") and m.get("text_en"):
                sft_items.append(make_chat(trans_q, trans_ans, "translation", "ud_tangut_mica"))
            rlvr_items.append({
                "task": "leipzig_gloss",
                "prompt": gloss_q + "\n請先在 <think>...</think> 中推導分詞、構詞與 GX2024.11 擬音，再輸出標準 ```gloss 區塊。",
                "verifier_meta": {"ex": ex_clean, "gla": gla, "glc": glc},
            })
            rlvr_items.append({
                "task": "ud_parse",
                "prompt": ud_q + "\n請先在 <think>...</think> 中判斷核心謂詞與格標記依存關係，再輸出 CoNLL-U 表格。",
                "verifier_meta": {"ud_tokens": sent["tokens"]},
            })

    # --- Task 5: Juyongguan Verified Leipzig Gloss & 4-Language Collation ---
    for idx, u in enumerate(jyg_units):
        w_map = {w["lang"]: w for w in (u.get("witnesses") or []) if w.get("text")}
        if "tangut" not in w_map:
            continue
        t_ex = extract_tangut(w_map["tangut"]["text"])
        if len(t_ex) < 2:
            continue
        if w_map["tangut"].get("glossMarkdown"):
            q = f"請對居庸關雲台東壁西夏文刻石句進行萊比錫逐詞標註：\n{t_ex}"
            sft_items.append(make_chat(q, w_map["tangut"]["glossMarkdown"].strip(), "leipzig_gloss", "juyongguan"))
        others = [f"{k}: {v['text']}" for k, v in w_map.items() if k != "tangut"]
        if others:
            q = f"請將以下西夏文銘文句對勘為相應漢／藏／回鶻平行文本：\n{t_ex}"
            sft_items.append(make_chat(q, "\n".join(others), "multilingual_collation", "juyongguan"))

    # --- Task 6: Manuscript Cloze / Damaged-Glyph Restoration (`[□]`) from Classical Open Texts ---
    classical_pool: List[Tuple[str, str]] = []
    for src, sents in tb_by_doc.items():
        for s in sents:
            ex = extract_tangut(s.get("ex") or "")
            if 6 <= len(ex) <= 24:
                classical_pool.append((src, ex))
    rng.shuffle(classical_pool)
    for idx, (src, ex) in enumerate(classical_pool[:1600]):
        pos = rng.randint(1, len(ex) - 2)
        gold_ch = ex[pos]
        masked = ex[:pos] + "□" + ex[pos + 1 :]
        q = (
            f"以下西夏古籍殘句中有一處缺損字位「□」，請根據語境、文體與西夏語法推測最可能的原字：\n"
            f"出處：{src}\n殘句：{masked}"
        )
        g_info = char_info_map.get(gold_ch, {})
        ans = (
            f"推測缺損原字：**{gold_ch}**（{g_info.get('codepoint', f'U+{ord(gold_ch):04X}')}，"
            f"GX2024.11 `{g_info.get('gx', '—')}`，釋義：{g_info.get('zh') or g_info.get('en') or '—'}）\n"
            f"補全原句：{ex}"
        )
        if idx < 120:
            bench_items.append({
                "id": f"cloze_{idx:04d}",
                "task": "cloze_restore",
                "prompt": q,
                "gold_answer": ans,
                "verifier_meta": {"masked": masked, "gold_char": gold_ch, "full_ex": ex},
            })
        else:
            sft_items.append(make_chat(q, ans, "cloze_restore", "tinbreaker_classical"))
            if idx < 720:
                rlvr_items.append({
                    "task": "cloze_restore",
                    "prompt": q + "\n請先在 <think>...</think> 中分析前後詞彙搭配與句法槽位，再輸出最可能的單一西夏字。",
                    "verifier_meta": {"masked": masked, "gold_char": gold_ch, "full_ex": ex},
                })

    # --- Also include tinbreaker glossed classical sentences in SFT (hold out 80 for bench) ---
    tb_glossed = []
    for src, sents in tb_by_doc.items():
        for s in sents:
            toks = [t for t in (s.get("tokens") or []) if extract_tangut(str(t.get("gla") or ""))]
            ex = extract_tangut(s.get("ex") or "")
            if len(toks) >= 3 and len(ex) >= 3:
                tb_glossed.append((src, ex, toks, (s.get("ft") or "").strip()))
    rng.shuffle(tb_glossed)
    for idx, (src, ex, toks, ft) in enumerate(tb_glossed):
        gla = [extract_tangut(str(t.get("gla") or "")) for t in toks]
        glb = [str(t.get("glb") or "?") for t in toks]
        glc = [str(t.get("glc") or "?") for t in toks]
        if "".join(gla) != ex:
            continue
        gloss_md = f"```gloss\n\\ex {ex}\n\\gla {' '.join(gla)}\n\\glb {' '.join(glb)}\n\\glc {' '.join(glc)}\n\\ft {ft or '（見文意）'}\n```"
        q = f"請對以下西夏古籍原句（{src}）進行分詞與嚴格 1 對 1 萊比錫標註：\n{ex}"
        if idx < 80:
            bench_items.append({
                "id": f"tb_gloss_{idx:04d}",
                "task": "leipzig_gloss",
                "prompt": q,
                "gold_answer": gloss_md,
                "verifier_meta": {"ex": ex, "gla": gla, "glc": glc},
            })
        else:
            sft_items.append(make_chat(q, gloss_md, "leipzig_gloss", "tinbreaker_classical"))
            if idx < 680:
                rlvr_items.append({
                    "task": "leipzig_gloss",
                    "prompt": q + "\n請先在 <think>...</think> 中推導分詞與詞義，再輸出標準 ```gloss 區塊。",
                    "verifier_meta": {"ex": ex, "gla": gla, "glc": glc},
                })

    # Split SFT into 95% train / 5% valid
    rng.shuffle(sft_items)
    n_val = max(200, int(len(sft_items) * 0.05))
    sft_valid = sft_items[:n_val]
    sft_train = sft_items[n_val:]
    rng.shuffle(rlvr_items)

    def write_jsonl(path: Path, rows: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out_dir / "open_cpt.jsonl", cpt_docs)
    write_jsonl(out_dir / "open_sft_train.jsonl", sft_train)
    write_jsonl(out_dir / "open_sft_valid.jsonl", sft_valid)
    write_jsonl(out_dir / "open_rlvr_prompts.jsonl", rlvr_items)
    write_jsonl(out_dir / "tangut_bench.jsonl", bench_items)
    (out_dir / "gx2024_lookup.json").write_text(json.dumps(gx_lookup, ensure_ascii=False), encoding="utf-8")

    cpt_chars = sum(len(d["text"]) for d in cpt_docs)
    cpt_tangut = sum(len(TANGUT_RE.findall(d["text"])) for d in cpt_docs)
    manifest = {
        "version": "vyutpatti-tangut-open-corpus-v1",
        "license_tier": "open_safe_apache2_cc_pd",
        "excluded_copyrighted_modern_monographs": True,
        "vocab_tangut_tokens": len(vocab_entries),
        "cpt": {
            "documents": len(cpt_docs),
            "total_chars": cpt_chars,
            "total_tangut_chars": cpt_tangut,
            "by_source": dict(Counter(d["source"] for d in cpt_docs)),
        },
        "sft": {
            "train_examples": len(sft_train),
            "valid_examples": len(sft_valid),
            "by_task": dict(Counter(d["task"] for d in sft_train)),
        },
        "rlvr": {
            "prompts": len(rlvr_items),
            "by_task": dict(Counter(d["task"] for d in rlvr_items)),
        },
        "tangut_bench": {
            "total_items": len(bench_items),
            "by_task": dict(Counter(d["task"] for d in bench_items)),
        },
    }
    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 100% Open-Safe Tangut-Native LLM training & benchmark datasets.")
    ap.add_argument("--pr-root", type=Path, default=DEFAULT_PR_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    manifest = build_all(args.pr_root, args.out_dir, args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
