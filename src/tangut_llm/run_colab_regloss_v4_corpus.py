#!/usr/bin/env python3
"""
NVIDIA A100 / L4 Resumable Batched Inference Pipeline for V4 (Rgyalrongic-Adapted)
Tangut Leipzig Re-Glossing using `Vyutpatti-Tangut-4B` (`vyutpatti-tangut-4b-sft-v1.4-modern-zh`).

Runs strictly in user-prioritized order:
  1. Queue 1 (`data_private/queue_1_online_dict.jsonl`)     -> `exports/regloss_v4_1_online_dict.jsonl`
  2. Queue 2 (`data_private/queue_2_online_showcase.jsonl`) -> `exports/regloss_v4_2_online_showcase.jsonl`
  3. Queue 3 (`data_private/queue_3_local_drafts.jsonl`)    -> `exports/regloss_v4_3_local_drafts.jsonl`

Optimizations:
  - BF16 + PyTorch SDPA + left-padded length-bucketed batching
  - Dynamic per-batch `max_new_tokens` scaled to longest Tangut sentence in each bucket
  - Dynamic VRAM-aware batch sizing (short/medium/long buckets)
  - 100% resumable per `(key, sent_idx)` with live JSON progress updates
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

CANDIDATES = [
    Path(os.environ.get("TANGUT_LLM_LAB", "")) if os.environ.get("TANGUT_LLM_LAB") else Path("/nonexistent"),
    Path("/content/drive/MyDrive/Tangut-LLM-Lab"),
    Path("/content/drive/My Drive/Tangut-LLM-Lab"),
]
DRIVE_LAB = next((p for p in CANDIDATES if p.exists()), None)
if DRIVE_LAB is None:
    raise RuntimeError("Tangut-LLM-Lab not found! Mount Google Drive or set TANGUT_LLM_LAB.")

sys.path.insert(0, str(DRIVE_LAB / "src"))

CKPT_DIR = DRIVE_LAB / "checkpoints"
EVAL_DIR = DRIVE_LAB / "eval_reports"
EXPORTS_DIR = DRIVE_LAB / "exports"
PRIV_DIR = DRIVE_LAB / "data_private"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = EVAL_DIR / "colab_regloss_v4_corpus.log"
STATUS_FILE = EVAL_DIR / "regloss_v4_corpus_status.json"

TANGUT_RE = re.compile(r"[\U00017000-\U00018AFF\U00018D00-\U00018D7F\U00016FE0]")
ARCHAIC_RE = re.compile(
    r"曰|謂之|乃[^是一]|時人也|國人也|也[。！？]|乎[？?]|矣|焉[。，！？]|哉|吾|汝|遂|復[以因見言]|予[^以]|"
    r"食之|見之|殺之|聞之|知之|持之|取之|載於|何為|豈有|豈可|既[^然]|而後|而去|之[中上後下前]"
)

QUEUES: List[Tuple[str, Path, Path]] = [
    ("online_dict", PRIV_DIR / "queue_1_online_dict.jsonl", EXPORTS_DIR / "regloss_v4_1_online_dict.jsonl"),
    ("online_showcase", PRIV_DIR / "queue_2_online_showcase.jsonl", EXPORTS_DIR / "regloss_v4_2_online_showcase.jsonl"),
    ("local_drafts", PRIV_DIR / "queue_3_local_drafts.jsonl", EXPORTS_DIR / "regloss_v4_3_local_drafts.jsonl"),
]

# Match v1.4-modern-zh's exact training system prompt so generation stays 100% in-distribution
V14_SYSTEM_PROMPT = (
    "You are Vyutpatti-Tangut, an open-source philological language model specialized in "
    "Tangut (西夏語 / Xixia) historical linguistics, GX2024.11 & Gong Hwang-cherng phonology, "
    "Wenhai (《文海》) rhyme classification, Leipzig interlinear glossing, Universal Dependencies "
    "syntax, and cross-linguistic Buddhist textual collation (Tangut, Chinese, Classical Tibetan, "
    "Sanskrit, and English). When translating Tangut into Chinese (including \\ft in Leipzig glosses), "
    "always use clear, fluent, accurate Modern Chinese (曉暢明白、遵循西夏語句法的現代漢語) "
    "that strictly follows Tangut syntax; preserve specialized vocabulary such as Buddhist terminology "
    "and established proper nouns/titles, and avoid pseudo-archaic or faux-classical Chinese prose."
)


class TeeLogger:
    def __init__(self, path: Path):
        self.terminal = sys.stdout
        self.fh = path.open("a", encoding="utf-8", buffering=1)

    def write(self, msg: str) -> None:
        self.terminal.write(msg)
        self.fh.write(msg)
        self.fh.flush()

    def flush(self) -> None:
        self.terminal.flush()
        self.fh.flush()


def write_status(payload: dict) -> None:
    payload["model"] = "vyutpatti-tangut-4b-sft-v1.4-modern-zh"
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def only_tangut(s: str) -> str:
    return "".join(TANGUT_RE.findall(s or ""))


def has_valid_gloss(text: str) -> bool:
    return ("\\gla " in text) and ("\\glc " in text) and ("\\ft " in text)


def row_uid(row: dict) -> str:
    return f"{row.get('key', '')}::{row.get('sent_idx', 0)}"


def build_infer_prompt(ex_text: str) -> str:
    return (
        "請對以下西夏文進行嚴格一對一對齊的 "
        "GX2024.11 與 Yue Ji 標準萊比錫四行語法標註（```gloss 區塊），"
        "並在 \\ft 行以曉暢明白、遵循西夏語句法的現代漢語翻譯（僅保留專有名詞與專業術語，杜絕文言腔）：\n"
        f"{ex_text}"
    )


def make_model_kwargs(dtype):
    from transformers import AutoModelForCausalLM

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    kw = {"device_map": "auto", "trust_remote_code": True}
    if "dtype" in sig.parameters:
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    if "attn_implementation" in sig.parameters:
        kw["attn_implementation"] = "sdpa"
    return kw


def choose_batch_size(max_chars: int, vram_gb: float) -> int:
    if vram_gb >= 70:  # A100-80GB / H100-80GB
        if max_chars <= 6:
            return 256
        if max_chars <= 12:
            return 192
        if max_chars <= 22:
            return 128
        if max_chars <= 36:
            return 64
        return 24
    elif vram_gb >= 35:  # A100-40GB
        if max_chars <= 6:
            return 192
        if max_chars <= 12:
            return 128
        if max_chars <= 22:
            return 88
        if max_chars <= 36:
            return 40
        return 16
    else:  # L4-24GB
        if max_chars <= 6:
            return 128
        if max_chars <= 12:
            return 80
        if max_chars <= 22:
            return 48
        if max_chars <= 36:
            return 24
        return 8


def main() -> None:
    tee = TeeLogger(LOG_FILE)
    sys.stdout = tee
    sys.stderr = tee

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("\n" + "=" * 78)
    print(f"Vyutpatti-Tangut-4B v1.4 -> V4 Corpus Re-Glossing Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    assert torch.cuda.is_available(), "CUDA NVIDIA GPU required! Select A100 or L4."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"NVIDIA GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), BF16={torch.cuda.is_bf16_supported()}")
    print("=" * 78)

    model_dir = CKPT_DIR / "vyutpatti-tangut-4b-sft-v1.4-modern-zh"
    assert (model_dir / "config.json").exists(), f"Checkpoint missing: {model_dir}"

    write_status({"stage": "loading_model", "gpu": gpu_name, "vram_gb": round(vram_gb, 1)})
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **make_model_kwargs(dtype))
    model.eval()
    print(f"Loaded {model_dir.name} in {time.time() - t0:.1f}s")

    def format_prompt(ex_text: str) -> str:
        msgs = [
            {"role": "system", "content": V14_SYSTEM_PROMPT},
            {"role": "user", "content": build_infer_prompt(ex_text)},
        ]
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    summary: Dict[str, dict] = {}
    online_ready = False

    for q_name, in_path, out_path in QUEUES:
        if not in_path.exists():
            print(f"[SKIP] Missing queue file: {in_path}")
            continue
        all_rows = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        done_uids = set()
        if out_path.exists():
            for ln in out_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    obj = json.loads(ln)
                    if obj.get("pred"):
                        done_uids.add(row_uid(obj))
                except Exception:
                    pass

        pending = [r for r in all_rows if row_uid(r) not in done_uids]
        # Sort by Tangut length so padding waste is near zero!
        pending.sort(key=lambda r: len(r.get("ex_tangut") or only_tangut(r.get("ex", ""))))

        print(f"\n==> [{q_name}] total={len(all_rows):,} | done={len(done_uids):,} | pending={len(pending):,}")
        t_q = time.time()
        completed_now = 0
        valid_now = 0
        archaic_now = 0

        if pending:
            out_fh = out_path.open("a", encoding="utf-8", buffering=1)
            try:
                pos = 0
                while pos < len(pending):
                    # Peek ahead to determine bucket length and optimal batch size
                    first_len = len(pending[pos].get("ex_tangut") or only_tangut(pending[pos].get("ex", "")))
                    bs = choose_batch_size(first_len, vram_gb)
                    batch = pending[pos : pos + bs]
                    pos += len(batch)

                    max_chars = max(
                        len(r.get("ex_tangut") or only_tangut(r.get("ex", ""))) for r in batch
                    )
                    max_new = min(640, max(72, max_chars * 18 + 48))

                    prompts = [
                        format_prompt(r.get("ex_tangut") or only_tangut(r.get("ex", "")) or r.get("ex", ""))
                        for r in batch
                    ]
                    try:
                        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                        in_len = enc["input_ids"].shape[1]
                        with torch.inference_mode():
                            gen = model.generate(
                                **enc,
                                max_new_tokens=max_new,
                                do_sample=False,
                                pad_token_id=tok.pad_token_id,
                                eos_token_id=tok.eos_token_id,
                                use_cache=True,
                            )
                        preds = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        preds = []
                        sub_bs = max(1, len(batch) // 4)
                        for s_i in range(0, len(prompts), sub_bs):
                            enc_s = tok(prompts[s_i : s_i + sub_bs], return_tensors="pt", padding=True).to(model.device)
                            in_s = enc_s["input_ids"].shape[1]
                            with torch.inference_mode():
                                gen_s = model.generate(
                                    **enc_s,
                                    max_new_tokens=max_new,
                                    do_sample=False,
                                    pad_token_id=tok.pad_token_id,
                                    eos_token_id=tok.eos_token_id,
                                    use_cache=True,
                                )
                            preds.extend(tok.batch_decode(gen_s[:, in_s:], skip_special_tokens=True))
                            del enc_s, gen_s
                            torch.cuda.empty_cache()

                    for row, pred in zip(batch, preds):
                        if not has_valid_gloss(pred):
                            ex_clean = row.get("ex_tangut") or only_tangut(row.get("ex", "")) or row.get("ex", "")
                            e1 = tok(format_prompt(ex_clean), return_tensors="pt").to(model.device)
                            with torch.inference_mode():
                                g1 = model.generate(
                                    **e1,
                                    max_new_tokens=min(440, max_new + 120),
                                    do_sample=False,
                                    pad_token_id=tok.pad_token_id,
                                    eos_token_id=tok.eos_token_id,
                                    use_cache=True,
                                )
                            pred2 = tok.decode(g1[0][e1["input_ids"].shape[1] :], skip_special_tokens=True)
                            if has_valid_gloss(pred2) or len(pred2) > len(pred):
                                pred = pred2

                        ok = has_valid_gloss(pred)
                        if ok:
                            valid_now += 1
                        m_ft = re.search(r"\\ft\s+(.+)", pred)
                        if m_ft and ARCHAIC_RE.search(m_ft.group(1)):
                            archaic_now += 1

                        rec = {
                            "key": row.get("key", ""),
                            "sent_idx": row.get("sent_idx", 0),
                            "book": row.get("book", ""),
                            "entry_idx": row.get("entry_idx"),
                            "sourceDoc": row.get("sourceDoc", ""),
                            "ex": row.get("ex", ""),
                            "pred": pred.strip(),
                            "valid_gloss": ok,
                        }
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        completed_now += 1

                    out_fh.flush()
                    tot_done = len(done_uids) + completed_now
                    el = time.time() - t_q
                    rate = completed_now / max(el, 0.1)
                    eta_m = (len(pending) - completed_now) / max(rate, 0.01) / 60.0
                    write_status({
                        "stage": f"inferring_{q_name}",
                        "gpu": gpu_name,
                        "online_ready": online_ready,
                        "queue": q_name,
                        "done": tot_done,
                        "total": len(all_rows),
                        "pct": round(100.0 * tot_done / max(1, len(all_rows)), 2),
                        "rate_lps": round(rate, 2),
                        "eta_min": round(eta_m, 1),
                        "valid_now": valid_now,
                        "archaic_now": archaic_now,
                        "completed_queues": summary,
                    })
                    print(
                        f"  [{q_name}] {tot_done:,}/{len(all_rows):,} ({100.0*tot_done/len(all_rows):.1f}%) "
                        f"| bs={len(batch)} max_new={max_new} | valid={valid_now}/{completed_now} "
                        f"| archaic={archaic_now} | {rate:.2f} lines/s | ETA {eta_m:.1f}m"
                    )
            finally:
                out_fh.close()

        q_min = (time.time() - t_q) / 60.0
        summary[q_name] = {
            "total": len(all_rows),
            "done": len(done_uids) + completed_now,
            "valid_now": valid_now,
            "archaic_now": archaic_now,
            "elapsed_min": round(q_min, 2),
            "out_file": out_path.name,
        }
        if q_name == "online_showcase":
            online_ready = True
        print(f"==> [{q_name}] DONE in {q_min:.2f} min: {summary[q_name]}")

    write_status({
        "stage": "completed",
        "gpu": gpu_name,
        "online_ready": True,
        "completed_queues": summary,
    })
    print("\nALL 3 QUEUES COMPLETED! Outputs saved under:", EXPORTS_DIR)


if __name__ == "__main__":
    main()
