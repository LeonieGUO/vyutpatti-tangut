#!/usr/bin/env python3
"""
Tangut Manuscript & Woodblock VLM OCR Dataset Builder (Khara-Khoto / Heishuicheng Focus).

Builds a unified Qwen2.5-VL / PaliGemma-compatible multimodal fine-tuning dataset combining:
  1. Real proofread manuscript crops & FlagRain OCR pairs (if provided in `--real-dir`)
  2. Scholar-attested uncertain/hard Tangut glyphs mined from `beaudoin_uncertain_glyphs.md`
     and `solonin_uncertain_glyphs.md` (upsampled 5x so the VLM specializes in hard glyphs)
  3. Realistic Khara-Khoto (黑水城) degraded woodblock & manuscript synthetic renders using
     authentic Tangut Unicode fonts (`Tangut N4694 V3.10.ttf`, `NotoSerifTangut-Regular_hinted.otf`):
     - Both vertical right-to-left (豎排右起) and horizontal strip layouts
     - Aged hemp paper tone, ink bleed/erosion, wormholes/tears (`□` masked glyphs),
       uneven lighting gradients, skew, blur, and scan noise
     - Two tasks:
         (a) `manuscript_ocr` : Image -> exact Tangut Unicode transcription (`□` for illegible)
         (b) `ocr_proofread`  : Image + noisy FlagRain-style hypothesis -> proofread Unicode + diff

Zero Tibetan or Sanskrit data — 100% dedicated to Tangut (西夏文).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

TANGUT_CHAR_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")

SYSTEM_OCR = (
    "You are Vyutpatti-Tangut-OCR, a specialist philological vision-language model "
    "for Tangut (西夏文) Khara-Khoto woodblock prints and manuscripts. "
    "Transcribe Tangut glyphs strictly in standard Unicode (U+17000-U+187FF) in natural "
    "reading order (vertical columns right-to-left, top-to-bottom; or left-to-right for "
    "horizontal strips). Mark physically missing or completely illegible damaged glyphs as □. "
    "Never invent characters."
)

PROMPT_DIRECT_OCR_VERT = (
    "請辨識這張西夏文古籍刻本／寫本殘片圖像（豎排右起），逐行輸出標準 Unicode 西夏字。"
    "若字形因蟲蛀、殘損而完全無法辨識，請以 □ 標記。"
)

PROMPT_DIRECT_OCR_HORIZ = (
    "請辨識這條西夏文文獻行圖（橫排左起），輸出標準 Unicode 西夏字。"
    "若字形殘缺無法辨識，請以 □ 標記。"
)

PROMPT_PROOFREAD_TEMPLATE = (
    "以下為外部 OCR（如 FlagRain）對此西夏文殘片圖像的初步辨識結果，可能存在形近字誤認、漏字或錯行：\n"
    "初步 OCR：{hypothesis}\n\n"
    "請直接對照原圖逐字校勘，輸出：\n"
    "1. `校勘正文：` 修正後的標準 Unicode 西夏文（無法辨識的殘字標記為 □）\n"
    "2. `修正紀錄：` 列出所有修正項目（若無誤則寫「無修正」）"
)


def extract_tangut_lines(cpt_path: Path, min_len: int = 4, max_len: int = 28) -> List[str]:
    """Extract clean Tangut-only lines from `open_cpt.jsonl`."""
    lines: List[str] = []
    seen = set()
    if not cpt_path.exists():
        return lines
    with cpt_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            text = obj.get("text", "")
            for seg in re.split(r"[\n。！？；，、\s|｜]+", text):
                chars = "".join(TANGUT_CHAR_RE.findall(seg))
                if min_len <= len(chars) <= max_len and chars not in seen:
                    seen.add(chars)
                    lines.append(chars)
    return lines


def load_hard_glyphs(paths: Sequence[Path]) -> List[str]:
    """Extract scholar-flagged uncertain/confusable Tangut glyphs from markdown/json notes."""
    glyphs: List[str] = []
    seen = set()
    for p in paths:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for ch in TANGUT_CHAR_RE.findall(txt):
            if ch not in seen:
                seen.add(ch)
                glyphs.append(ch)
    return glyphs


def load_all_attested_glyphs(vocab_map_path: Path) -> List[str]:
    """Load all 6,176 attested Unicode Tangut characters from `tangut_vocab_init_map.json`."""
    if not vocab_map_path.exists():
        return []
    data = json.loads(vocab_map_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("characters"), list):
        data = data["characters"]
    if isinstance(data, dict):
        return [k for k in data.keys() if TANGUT_CHAR_RE.fullmatch(k)]
    if isinstance(data, list):
        out = []
        for item in data:
            ch = item.get("char") or item.get("token") if isinstance(item, dict) else str(item)
            if ch and TANGUT_CHAR_RE.fullmatch(ch):
                out.append(ch)
        return out
    return []


def build_confusion_pool(all_glyphs: List[str], hard_glyphs: List[str]) -> Dict[str, List[str]]:
    """
    Build a lightweight Unicode-neighborhood + hard-glyph confusion pool.
    Unicode Tangut (U+17000-U+187FF) is ordered by radical and stroke count, so
    adjacent code points share structural radicals and frequently confuse OCR engines!
    """
    sorted_g = sorted(set(all_glyphs))
    idx_map = {ch: i for i, ch in enumerate(sorted_g)}
    hard_set = list(set(hard_glyphs))
    pool: Dict[str, List[str]] = {}
    for ch, idx in idx_map.items():
        lo = max(0, idx - 8)
        hi = min(len(sorted_g), idx + 9)
        neighbors = [sorted_g[j] for j in range(lo, hi) if j != idx]
        pool[ch] = neighbors if neighbors else hard_set[:8]
    return pool


def corrupt_hypothesis(
    gold_text: str,
    confusion_pool: Dict[str, List[str]],
    all_glyphs: List[str],
    rng: random.Random,
    error_rate: float = 0.14,
) -> Tuple[str, List[str]]:
    """Simulate realistic FlagRain-style OCR errors (radical-neighbor swaps, drops, insertions)."""
    out_chars: List[str] = []
    diffs: List[str] = []
    pos = 0
    for ch in gold_text:
        if ch in ("\n", " "):
            out_chars.append(ch)
            continue
        pos += 1
        if ch == "□":
            # OCR often hallucinates a random glyph where paper is damaged
            if rng.random() < 0.7 and all_glyphs:
                fake = rng.choice(all_glyphs)
                out_chars.append(fake)
                diffs.append(f"第{pos}字：`{fake}` → `□`（殘損誤認）")
            else:
                out_chars.append("□")
            continue

        r = rng.random()
        if r < error_rate * 0.75:
            # Visual/radical-neighbor substitution
            cands = confusion_pool.get(ch) or all_glyphs
            wrong = rng.choice(cands) if cands else ch
            if wrong != ch:
                out_chars.append(wrong)
                diffs.append(f"第{pos}字：`{wrong}` → `{ch}`（形近誤認）")
            else:
                out_chars.append(ch)
        elif r < error_rate * 0.90:
            # Character drop
            diffs.append(f"第{pos}字：漏字補入 `{ch}`")
        elif r < error_rate:
            # Extra spurious insertion before correct char
            extra = rng.choice(confusion_pool.get(ch) or all_glyphs)
            out_chars.append(extra)
            out_chars.append(ch)
            diffs.append(f"第{pos}字：刪去衍字 `{extra}`")
        else:
            out_chars.append(ch)
    return "".join(out_chars), diffs


def render_manuscript_image(
    columns: List[str],
    font_path: Path,
    out_path: Path,
    rng: random.Random,
    vertical: bool = True,
    damage_positions: Optional[set] = None,
) -> Tuple[int, int]:
    """
    Render a realistic Khara-Khoto woodblock / manuscript page or line crop with Pillow.
    Returns `(width, height)`.
    """
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    font_size = rng.randint(30, 44)
    font = ImageFont.truetype(str(font_path), font_size)
    damage_positions = damage_positions or set()

    # Aged hemp / mulberry paper RGB palette (Khara-Khoto yellowish-brown / gray-buff)
    bg_r = rng.randint(205, 240)
    bg_g = rng.randint(188, 226)
    bg_b = rng.randint(150, 198)
    ink_val = rng.randint(18, 68)
    ink_color = (ink_val + rng.randint(0, 12), ink_val + rng.randint(0, 8), ink_val)

    pad_x = rng.randint(18, 32)
    pad_y = rng.randint(18, 32)
    cell_w = int(font_size * rng.uniform(1.12, 1.32))
    cell_h = int(font_size * rng.uniform(1.08, 1.25))

    if vertical:
        num_cols = len(columns)
        max_rows = max(len(c) for c in columns)
        w = pad_x * 2 + num_cols * cell_w
        h = pad_y * 2 + max_rows * cell_h
    else:
        max_cols = max(len(c) for c in columns)
        num_rows = len(columns)
        w = pad_x * 2 + max_cols * cell_w
        h = pad_y * 2 + num_rows * cell_h

    img = Image.new("RGB", (w, h), (bg_r, bg_g, bg_b))
    draw = ImageDraw.Draw(img)

    # Subtle woodblock column ruling lines (界欄) ~55% of samples
    if vertical and rng.random() < 0.55:
        rule_color = (max(0, bg_r - 55), max(0, bg_g - 55), max(0, bg_b - 55))
        for ci in range(num_cols + 1):
            x_line = pad_x + ci * cell_w
            draw.line([(x_line, pad_y - 6), (x_line, h - pad_y + 6)], fill=rule_color, width=1)
        draw.rectangle([pad_x, pad_y - 6, w - pad_x, h - pad_y + 6], outline=rule_color, width=2)

    # Draw Tangut glyphs with subtle manuscript hand/block jitter
    damage_boxes: List[Tuple[int, int, int, int]] = []
    if vertical:
        # Column 0 is RIGHTMOST (authentic right-to-left vertical reading order!)
        for ci, col_text in enumerate(columns):
            col_x = w - pad_x - (ci + 1) * cell_w
            for ri, ch in enumerate(col_text):
                cx = col_x + rng.randint(-2, 3)
                cy = pad_y + ri * cell_h + rng.randint(-2, 2)
                if (ci, ri) in damage_positions or ch == "□":
                    damage_boxes.append((cx - 2, cy - 2, cx + font_size + 4, cy + font_size + 4))
                else:
                    draw.text((cx, cy), ch, font=font, fill=ink_color)
    else:
        for ri, row_text in enumerate(columns):
            row_y = pad_y + ri * cell_h
            for ci, ch in enumerate(row_text):
                cx = pad_x + ci * cell_w + rng.randint(-2, 2)
                cy = row_y + rng.randint(-2, 2)
                if (ri, ci) in damage_positions or ch == "□":
                    damage_boxes.append((cx - 2, cy - 2, cx + font_size + 4, cy + font_size + 4))
                else:
                    draw.text((cx, cy), ch, font=font, fill=ink_color)

    # Simulate Khara-Khoto wormholes / ink-stains / torn missing glyphs
    for bx0, by0, bx1, by1 in damage_boxes:
        hole_style = rng.choice(["wormhole", "stain", "fade"])
        if hole_style == "wormhole":
            hole_col = (rng.randint(45, 95), rng.randint(40, 80), rng.randint(35, 70))
            draw.ellipse([bx0, by0, bx1, by1], fill=hole_col)
        elif hole_style == "stain":
            stain_col = (max(0, bg_r - 80), max(0, bg_g - 85), max(0, bg_b - 90))
            draw.rectangle([bx0, by0, bx1, by1], fill=stain_col)
        else:
            fade_col = (min(255, bg_r + 12), min(255, bg_g + 10), min(255, bg_b + 8))
            draw.rectangle([bx0, by0, bx1, by1], fill=fade_col)

    # Woodblock ink bleed / erosion / scan blur
    deg_r = rng.random()
    if deg_r < 0.28:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.35)))
    elif deg_r < 0.48:
        img = img.filter(ImageFilter.MinFilter(size=3))  # ink bleed / thickening
    elif deg_r < 0.62:
        img = img.filter(ImageFilter.MaxFilter(size=3))  # worn/thin strokes

    # Subtle paper fiber speckles & foxing spots
    px = img.load()
    n_specks = int((w * h) * rng.uniform(0.008, 0.025))
    for _ in range(n_specks):
        sx = rng.randrange(w)
        sy = rng.randrange(h)
        delta = rng.randint(-38, 28)
        r0, g0, b0 = px[sx, sy]
        px[sx, sy] = (
            max(0, min(255, r0 + delta)),
            max(0, min(255, g0 + delta)),
            max(0, min(255, b0 + delta)),
        )

    # Slight scan skew (-2.5° to +2.5°)
    if rng.random() < 0.7:
        angle = rng.uniform(-2.5, 2.5)
        img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(bg_r, bg_g, bg_b))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG", optimize=True)
    return img.size


def import_real_pairs(real_dir: Path, img_base: Path) -> List[Dict]:
    """
    Import human-proofread real Tangut manuscript crops & optional FlagRain hypotheses.
    Expected formats inside `real_dir`:
      - `manifest.jsonl`: {"image": "rel/path.png", "gold_text": "...", "flagrain_ocr": "...", "vertical": true}
      - OR paired `foo.png` + `foo.gold.txt` (+ optional `foo.flagrain.txt`)
    """
    records: List[Dict] = []
    if not real_dir.exists():
        return records

    manifest = real_dir / "manifest.jsonl"
    if manifest.exists():
        for ln in manifest.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            item = json.loads(ln)
            img_p = (real_dir / item["image"]).resolve()
            if not img_p.exists():
                continue
            gold = item["gold_text"].strip()
            vertical = bool(item.get("vertical", True))
            prompt = PROMPT_DIRECT_OCR_VERT if vertical else PROMPT_DIRECT_OCR_HORIZ
            records.append(
                {
                    "id": f"real_ocr_{len(records):05d}",
                    "task": "manuscript_ocr",
                    "source": "real_manuscript",
                    "image": str(img_p),
                    "gold_text": gold,
                    "messages": [
                        {"role": "system", "content": SYSTEM_OCR},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": str(img_p)},
                                {"type": "text", "text": prompt},
                            ],
                        },
                        {"role": "assistant", "content": gold},
                    ],
                }
            )
            if item.get("flagrain_ocr"):
                hyp = item["flagrain_ocr"].strip()
                diff_note = item.get("diff_note", "已依原圖完成人工校勘修正。")
                records.append(
                    {
                        "id": f"real_proof_{len(records):05d}",
                        "task": "ocr_proofread",
                        "source": "real_flagrain_proofread",
                        "image": str(img_p),
                        "gold_text": gold,
                        "messages": [
                            {"role": "system", "content": SYSTEM_OCR},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": str(img_p)},
                                    {"type": "text", "text": PROMPT_PROOFREAD_TEMPLATE.format(hypothesis=hyp)},
                                ],
                            },
                            {
                                "role": "assistant",
                                "content": f"校勘正文：{gold}\n修正紀錄：{diff_note}",
                            },
                        ],
                    }
                )

    for img_p in sorted(real_dir.glob("*.png")) + sorted(real_dir.glob("*.jpg")):
        gold_p = img_p.with_suffix(".gold.txt")
        if not gold_p.exists():
            continue
        gold = gold_p.read_text(encoding="utf-8").strip()
        records.append(
            {
                "id": f"real_pair_{len(records):05d}",
                "task": "manuscript_ocr",
                "source": "real_manuscript",
                "image": str(img_p.resolve()),
                "gold_text": gold,
                "messages": [
                    {"role": "system", "content": SYSTEM_OCR},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(img_p.resolve())},
                            {"type": "text", "text": PROMPT_DIRECT_OCR_VERT},
                        ],
                    },
                    {"role": "assistant", "content": gold},
                ],
            }
        )
        fr_p = img_p.with_suffix(".flagrain.txt")
        if fr_p.exists():
            hyp = fr_p.read_text(encoding="utf-8").strip()
            records.append(
                {
                    "id": f"real_fr_{len(records):05d}",
                    "task": "ocr_proofread",
                    "source": "real_flagrain_proofread",
                    "image": str(img_p.resolve()),
                    "gold_text": gold,
                    "messages": [
                        {"role": "system", "content": SYSTEM_OCR},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": str(img_p.resolve())},
                                {"type": "text", "text": PROMPT_PROOFREAD_TEMPLATE.format(hypothesis=hyp)},
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": f"校勘正文：{gold}\n修正紀錄：已依寫本原圖校勘 FlagRain 輸出。",
                        },
                    ],
                }
            )
    return records


def build_vlm_ocr_dataset(
    cpt_path: Path,
    vocab_map_path: Path,
    font_paths: Sequence[Path],
    out_dir: Path,
    hard_glyph_files: Sequence[Path] = (),
    real_dir: Optional[Path] = None,
    num_synthetic: int = 3000,
    val_ratio: float = 0.08,
    seed: int = 42,
) -> Dict:
    """Build train/valid JSONL + rendered images for Tangut VLM OCR fine-tuning."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    valid_fonts = [p for p in font_paths if p.exists()]
    if not valid_fonts:
        raise FileNotFoundError(f"No Tangut fonts found in {font_paths}")

    lines = extract_tangut_lines(cpt_path)
    all_glyphs = load_all_attested_glyphs(vocab_map_path)
    hard_glyphs = load_hard_glyphs(hard_glyph_files)
    confusion_pool = build_confusion_pool(all_glyphs, hard_glyphs)

    if not lines and all_glyphs:
        # Fallback synthetic sequences from attested character inventory
        for _ in range(max(num_synthetic, 500)):
            lines.append("".join(rng.choices(all_glyphs, k=rng.randint(6, 16))))

    # Build character-coverage chunks so ALL 6,176 attested Tangut characters & hard glyphs appear!
    coverage_lines: List[str] = []
    if all_glyphs:
        shuffled = all_glyphs[:]
        rng.shuffle(shuffled)
        for i in range(0, len(shuffled), 10):
            coverage_lines.append("".join(shuffled[i : i + 10]))
    if hard_glyphs:
        for _ in range(5):  # 5x upsampling of scholar-attested uncertain glyphs
            hg = hard_glyphs[:]
            rng.shuffle(hg)
            for i in range(0, len(hg), 8):
                chunk = "".join(hg[i : i + 8])
                if len(chunk) >= 4:
                    coverage_lines.append(chunk)

    all_records: List[Dict] = []

    # 1. Real manuscript pairs (upsampled 4x in train split later)
    real_records = import_real_pairs(real_dir, img_dir) if real_dir else []

    # 2. Synthetic Khara-Khoto woodblock & manuscript renders
    pool_lines = coverage_lines + lines
    for idx in range(num_synthetic):
        vertical = rng.random() < 0.72  # Khara-Khoto manuscripts are predominantly vertical RTL
        num_cols = rng.randint(1, 3) if vertical else 1
        cols: List[str] = []
        for _ in range(num_cols):
            if idx < len(coverage_lines):
                txt = coverage_lines[idx]
            else:
                txt = rng.choice(pool_lines)
            if len(txt) > 14:
                start = rng.randint(0, len(txt) - 10)
                txt = txt[start : start + rng.randint(6, 14)]
            cols.append(txt)

        # Inject physical manuscript damage (`□`) in ~25% of samples
        damage_pos = set()
        gold_cols: List[str] = []
        for ci, c in enumerate(cols):
            chars = list(c)
            if rng.random() < 0.25 and len(chars) >= 5:
                k_dmg = rng.randint(1, min(2, len(chars) // 4))
                for pos_d in rng.sample(range(len(chars)), k_dmg):
                    damage_pos.add((ci, pos_d))
                    chars[pos_d] = "□"
            gold_cols.append("".join(chars))

        gold_text = "\n".join(gold_cols)
        font_p = rng.choice(valid_fonts)
        img_path = img_dir / f"syn_{idx:05d}.png"
        render_manuscript_image(
            columns=cols,
            font_path=font_p,
            out_path=img_path,
            rng=rng,
            vertical=vertical,
            damage_positions=damage_pos,
        )

        # 55% direct manuscript OCR, 45% FlagRain-style OCR proofreading
        if rng.random() < 0.55:
            prompt = PROMPT_DIRECT_OCR_VERT if vertical else PROMPT_DIRECT_OCR_HORIZ
            rec = {
                "id": f"syn_ocr_{idx:05d}",
                "task": "manuscript_ocr",
                "source": "synthetic_khara_khoto",
                "vertical": vertical,
                "image": str(img_path),
                "gold_text": gold_text,
                "messages": [
                    {"role": "system", "content": SYSTEM_OCR},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(img_path)},
                            {"type": "text", "text": prompt},
                        ],
                    },
                    {"role": "assistant", "content": gold_text},
                ],
            }
        else:
            hyp, diffs = corrupt_hypothesis(gold_text, confusion_pool, all_glyphs, rng)
            diff_str = "；".join(diffs) if diffs else "無修正"
            rec = {
                "id": f"syn_proof_{idx:05d}",
                "task": "ocr_proofread",
                "source": "synthetic_flagrain_proofread",
                "vertical": vertical,
                "image": str(img_path),
                "hypothesis": hyp,
                "gold_text": gold_text,
                "messages": [
                    {"role": "system", "content": SYSTEM_OCR},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": str(img_path)},
                            {"type": "text", "text": PROMPT_PROOFREAD_TEMPLATE.format(hypothesis=hyp)},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": f"校勘正文：{gold_text}\n修正紀錄：{diff_str}",
                    },
                ],
            }
        all_records.append(rec)

    rng.shuffle(all_records)
    n_val = max(20, int(len(all_records) * val_ratio))
    val_records = all_records[:n_val]
    train_records = all_records[n_val:]

    # Split real records cleanly too (upsample real train pairs 4x so real scans dominate style)
    if real_records:
        rng.shuffle(real_records)
        r_val = max(1, int(len(real_records) * 0.15)) if len(real_records) >= 5 else 0
        val_records.extend(real_records[:r_val])
        train_records.extend(real_records[r_val:] * 4)
        rng.shuffle(train_records)

    train_path = out_dir / "vlm_ocr_train.jsonl"
    val_path = out_dir / "vlm_ocr_valid.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in train_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as fh:
        for r in val_records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "train_examples": len(train_records),
        "valid_examples": len(val_records),
        "real_examples": len(real_records),
        "synthetic_examples": num_synthetic,
        "attested_tangut_chars": len(all_glyphs),
        "hard_uncertain_glyphs": len(hard_glyphs),
        "fonts_used": [p.name for p in valid_fonts],
        "train_path": str(train_path),
        "valid_path": str(val_path),
    }
    (out_dir / "vlm_ocr_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Tangut Khara-Khoto VLM OCR training dataset.")
    ap.add_argument("--cpt", type=Path, required=True, help="Path to open_cpt.jsonl")
    ap.add_argument("--vocab-map", type=Path, required=True, help="Path to tangut_vocab_init_map.json")
    ap.add_argument("--fonts", type=Path, nargs="+", required=True, help="Tangut TTF/OTF font files")
    ap.add_argument("--hard-glyphs", type=Path, nargs="*", default=[], help="Optional uncertain glyph markdown files")
    ap.add_argument("--real-dir", type=Path, default=None, help="Optional dir with real manuscript crops + gold txt")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for images and JSONL splits")
    ap.add_argument("--num-synthetic", type=int, default=3000)
    ap.add_argument("--val-ratio", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stats = build_vlm_ocr_dataset(
        cpt_path=args.cpt,
        vocab_map_path=args.vocab_map,
        font_paths=args.fonts,
        out_dir=args.out_dir,
        hard_glyph_files=args.hard_glyphs,
        real_dir=args.real_dir,
        num_synthetic=args.num_synthetic,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
