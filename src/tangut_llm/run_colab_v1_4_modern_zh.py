#!/usr/bin/env python3
"""
NVIDIA A100 / L4 Continual SFT Training, Evaluation & Full-Leilin Inference Pipeline
for `Vyutpatti-Tangut-4B v1.4` (`vyutpatti-tangut-4b-sft-v1.4-modern-zh`).

Design Objective:
  Train Vyutpatti-Tangut-4B to translate Tangut into clear, fluent, accurate **Modern Chinese**
  that faithfully follows Tangut syntax (曉暢明白、遵循西夏語句法的現代漢語), preserving
  specialized terms such as Buddhist terminology and historical proper nouns/titles while
  eliminating pseudo-archaic / faux-classical Chinese prose ("造古董"文言腔) and legacy
  '逐字釋讀' boilerplate.

Starts cleanly from `checkpoints/vyutpatti-tangut-4b-sft-v1.2-lingzhao` (+6,176 native Tangut
tokens, prior to v1.3's archaic-style Leilin SFT), trains on `data/v1_4_modern_zh/`
(modern-Chinese Leilin Leipzig glosses + modern-Chinese Buddhist/Suijin Leipzig glosses +
dedicated Tangut->Modern-Chinese translation pairs + open multi-task replay), then:
  Stage 1: Merge standalone checkpoint -> `checkpoints/vyutpatti-tangut-4b-sft-v1.4-modern-zh`
  Stage 2: Evaluate on standardized 150-item `Tangut-Bench` -> `eval_reports/v1_4_modern_zh_tangut_bench.json`
  Stage 3: Evaluate on 30 held-out *Leilin* items (verifying 0% boilerplate, ~0% archaic style,
           and high 1:1 alignment) -> `eval_reports/v1_4_leilin_heldout_eval.json`
  Stage 4: Run batched BF16 inference with `v1.4` across ALL 2,985 *Leilin* lines
           -> `exports/leilin_v1_4_gloss_out.jsonl`
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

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

DATA_DIR = DRIVE_LAB / "data"
V14_DATA = DATA_DIR / "v1_4_modern_zh"
CKPT_DIR = DRIVE_LAB / "checkpoints"
EVAL_DIR = DRIVE_LAB / "eval_reports"
EXPORTS_DIR = DRIVE_LAB / "exports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = EVAL_DIR / "colab_v1_4_modern_zh.log"
STATUS_FILE = EVAL_DIR / "v1_4_modern_zh_status.json"
LEILIN_IN = DRIVE_LAB / "data_private" / "leilin_gloss_input.jsonl"
LEILIN_OUT = EXPORTS_DIR / "leilin_v1_4_gloss_out.jsonl"

TANGUT_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")
ARCHAIC_RE = re.compile(
    r"曰|謂之|乃[^是一]|時人也|國人也|也[。！？]|乎[？?]|矣|焉[。，！？]|哉|吾|汝|遂|復[以因見言]|予[^以]|"
    r"食之|見之|殺之|聞之|知之|持之|取之|載於|何為|豈有|豈可|既[^然]|而後|而去|之[中上後下前]"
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


def write_status(stage: str, extra: dict | None = None) -> None:
    payload = {
        "stage": stage,
        "model": "vyutpatti-tangut-4b-sft-v1.4-modern-zh",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        payload.update(extra)
    STATUS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def filter_kwargs(cls, kwargs: dict) -> dict:
    sig = inspect.signature(cls.__init__)
    valid = set(sig.parameters.keys())
    out = {}
    for k, v in kwargs.items():
        if k in valid:
            out[k] = v
        elif k == "eval_strategy" and "evaluation_strategy" in valid:
            out["evaluation_strategy"] = v
    return out


def make_model_kwargs(dtype, use_sdpa: bool = False):
    from transformers import AutoModelForCausalLM

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    kw = {"device_map": "auto", "trust_remote_code": True}
    if "dtype" in sig.parameters:
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    if use_sdpa and "attn_implementation" in sig.parameters:
        kw["attn_implementation"] = "sdpa"
    return kw


def read_jsonl(path: Path) -> List[Dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def only_tangut(s: str) -> str:
    return "".join(TANGUT_RE.findall(s or ""))


def has_valid_gloss(text: str) -> bool:
    return ("\\gla " in text) and ("\\glc " in text) and ("\\ft " in text)


def build_leilin_infer_prompt(ex_text: str) -> str:
    return (
        "請對以下西夏文（出自俄藏黑水城《類林》）進行嚴格一對一對齊的 "
        "GX2024.11 與 Yue Ji 標準萊比錫四行語法標註（```gloss 區塊），"
        "並在 \\ft 行以曉暢明白、遵循西夏語句法的現代漢語翻譯（僅保留專有名詞與專業術語，杜絕文言腔）：\n"
        f"{ex_text}"
    )


def main() -> None:
    tee = TeeLogger(LOG_FILE)
    sys.stdout = tee
    sys.stderr = tee

    import peft
    import torch
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from tangut_llm.build_open_corpus import SYSTEM_PROMPT
    from tangut_llm.evaluate_tangut_bench import run_eval

    print("\n" + "=" * 78)
    print(f"Vyutpatti-Tangut-4B v1.4 Modern-ZH NVIDIA Pipeline Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"Versions: torch={torch.__version__}, transformers={transformers.__version__}, peft={peft.__version__}")
    assert torch.cuda.is_available(), "CUDA NVIDIA GPU required! Select A100 or L4."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"NVIDIA GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), BF16={torch.cuda.is_bf16_supported()}")
    print("=" * 78)

    # Always start cleanly from v1.2-lingzhao (before v1.3 archaic-style Leilin SFT!)
    CANDIDATE_STARTS = [
        CKPT_DIR / "vyutpatti-tangut-4b-sft-v1.2-lingzhao",
        CKPT_DIR / "vyutpatti-tangut-4b-sft-v1.1-collation",
        CKPT_DIR / "vyutpatti-tangut-4b-sft",
    ]
    START_MODEL = str(next(p for p in CANDIDATE_STARTS if (p / "config.json").exists()))
    OUT_DIR = CKPT_DIR / "vyutpatti-tangut-4b-sft-v1.4-modern-zh"
    print(f"Starting from clean pre-v1.3 checkpoint: {START_MODEL}")

    # -----------------------------------------------------------------------
    # Stage 1: Continual SFT on Modern-Chinese Tangut-Syntax-Faithful Corpus
    # -----------------------------------------------------------------------
    if not (OUT_DIR / "config.json").exists():
        write_status("training_sft", {"gpu": gpu_name, "vram_gb": round(vram_gb, 1)})
        t0 = time.time()

        sft_train = read_jsonl(V14_DATA / "v1_4_sft_train.jsonl")
        sft_valid = read_jsonl(V14_DATA / "v1_4_sft_valid.jsonl")
        print(f"v1.4 SFT dataset: {len(sft_train)} train | {len(sft_valid)} valid")
        print("Source distribution:", dict(Counter(r.get("source", "?") for r in sft_train)))
        print("Task distribution:", dict(Counter(r.get("task", "?") for r in sft_train)))

        tok = AutoTokenizer.from_pretrained(START_MODEL, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def encode_chat(ex):
            msgs = ex["messages"]
            prompt_msgs = msgs[:-1]
            try:
                full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
                prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)

            full_ids = tok(full_text, truncation=True, max_length=768, add_special_tokens=False)["input_ids"]
            prompt_ids = tok(prompt_text, truncation=True, max_length=768, add_special_tokens=False)["input_ids"]
            p_len = min(len(prompt_ids), len(full_ids))
            labels = [-100] * p_len + full_ids[p_len:]
            return {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
                "labels": labels,
            }

        ds_train = Dataset.from_list(sft_train).map(encode_chat, remove_columns=list(sft_train[0].keys()))
        ds_valid = Dataset.from_list(sft_valid).map(encode_chat, remove_columns=list(sft_valid[0].keys()))

        model = AutoModelForCausalLM.from_pretrained(START_MODEL, **make_model_kwargs(torch.bfloat16))
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        # VRAM-adaptive batch sizing for effective batch = 16
        if vram_gb >= 70:
            bs, ga = 8, 2
        elif vram_gb >= 35:
            bs, ga = 4, 4
        else:
            bs, ga = 2, 8

        pad_id = tok.pad_token_id

        def collate_fn(features):
            max_len = max(len(f["input_ids"]) for f in features)
            input_ids, attn, labels = [], [], []
            for f in features:
                pad_n = max_len - len(f["input_ids"])
                input_ids.append(f["input_ids"] + [pad_id] * pad_n)
                attn.append(f["attention_mask"] + [0] * pad_n)
                labels.append(f["labels"] + [-100] * pad_n)
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            }

        work_dir = Path("/content/vyutpatti_v1_4_work")
        t_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": str(work_dir),
                    "num_train_epochs": 2,
                    "per_device_train_batch_size": bs,
                    "per_device_eval_batch_size": bs,
                    "gradient_accumulation_steps": ga,
                    "learning_rate": 2.5e-5,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.06,
                    "weight_decay": 0.01,
                    "bf16": True,
                    "logging_steps": 25,
                    "eval_strategy": "epoch",
                    "save_strategy": "no",
                    "report_to": "none",
                    "dataloader_num_workers": 2,
                },
            )
        )

        trainer = Trainer(
            model=model,
            args=t_args,
            train_dataset=ds_train,
            eval_dataset=ds_valid,
            data_collator=collate_fn,
        )
        train_res = trainer.train()
        eval_res = trainer.evaluate()
        train_sec = time.time() - t0

        metrics = {
            "model": "vyutpatti-tangut-4b-sft-v1.4-modern-zh",
            "start_model": START_MODEL,
            "gpu": gpu_name,
            "train_examples": len(sft_train),
            "valid_examples": len(sft_valid),
            "source_counts": dict(Counter(r.get("source", "?") for r in sft_train)),
            "task_counts": dict(Counter(r.get("task", "?") for r in sft_train)),
            "sft_train_loss": round(float(train_res.training_loss), 4),
            "sft_eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
            "sft_seconds": round(train_sec, 1),
        }
        (EVAL_DIR / "v1_4_modern_zh_train_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("SFT Metrics:", json.dumps(metrics, ensure_ascii=False))

        print(f"Merging standalone checkpoint -> {OUT_DIR}")
        merged = model.merge_and_unload()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(OUT_DIR), safe_serialization=True)
        tok.save_pretrained(str(OUT_DIR))
        del merged, model, trainer
        gc.collect()
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Stage 2: Standardized 150-item Tangut-Bench (30 per task x 5 tasks)
    # -----------------------------------------------------------------------
    bench_out_path = EVAL_DIR / "v1_4_modern_zh_tangut_bench.json"
    if bench_out_path.exists():
        bench_rep = json.loads(bench_out_path.read_text(encoding="utf-8"))
        print("\n==> [Stage 2] Reusing existing Tangut-Bench v1.4 report.")
    else:
        write_status("evaluating_tangut_bench", {"gpu": gpu_name})
        print("\n==> [Stage 2] Evaluating on standardized 150-item Tangut-Bench...")
        bench_rep = run_eval(
            str(OUT_DIR),
            DATA_DIR / "tangut_bench.jsonl",
            DATA_DIR / "gx2024_lookup.json",
            bench_out_path,
            max_per_task=30,
            max_new_tokens=320,
            enable_thinking=False,
        )
    print("Tangut-Bench v1.4:", json.dumps({k: v for k, v in bench_rep.items() if k != "sample_outputs"}, ensure_ascii=False))

    # -----------------------------------------------------------------------
    # Stage 3: 30 Held-Out Leilin Modern-Chinese & Zero-Archaic Verification
    # -----------------------------------------------------------------------
    write_status("evaluating_leilin_heldout", {"gpu": gpu_name, "bench_macro": bench_rep.get("macro_average")})
    print("\n==> [Stage 3] Evaluating on 30 held-out Leilin items (verifying 0% boilerplate & modern Chinese style)...")
    heldout = read_jsonl(V14_DATA / "v1_4_leilin_heldout_eval.jsonl")[:30]
    tok = AutoTokenizer.from_pretrained(str(OUT_DIR), trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(OUT_DIR), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
    model.eval()

    results = []
    zhuzi_hits = 0
    archaic_hits = 0
    valid_hits = 0
    exact_align_hits = 0

    for i, item in enumerate(heldout, 1):
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": item["prompt"]},
        ]
        try:
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(p_txt, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=tok.eos_token_id)
        pred = tok.decode(gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        has_zz = ("逐字釋讀" in pred) or ("逐字释读" in pred)
        if has_zz:
            zhuzi_hits += 1
        m_ft = re.search(r"\\ft\s+(.+)", pred)
        ft_txt = m_ft.group(1).strip() if m_ft else ""
        has_arch = bool(ARCHAIC_RE.search(ft_txt))
        if has_arch:
            archaic_hits += 1
        is_valid = has_valid_gloss(pred)
        if is_valid:
            valid_hits += 1
        m_gla = re.search(r"\\gla\s+(.+)", pred)
        m_glc = re.search(r"\\glc\s+(.+)", pred)
        aligned = False
        if m_gla and m_glc:
            gla_t = [t for t in m_gla.group(1).strip().split() if TANGUT_RE.search(t)]
            glc_t = re.findall(r"\[[^\]]+\]|\S+", m_glc.group(1).strip())
            ex_tg = only_tangut(item["verifier_meta"]["ex"])
            gla_tg = only_tangut("".join(gla_t))
            if gla_tg == ex_tg and len(gla_t) == len(glc_t):
                aligned = True
                exact_align_hits += 1
        results.append({
            "id": item["id"],
            "has_zhuzi": has_zz,
            "has_archaic": has_arch,
            "valid_gloss": is_valid,
            "exact_1to1_align": aligned,
            "pred": pred,
            "gold": item["gold_answer"],
        })
        if i % 10 == 0 or i == len(heldout):
            print(
                f"  Held-out Leilin [{i}/{len(heldout)}] | zhuzi={zhuzi_hits} | "
                f"archaic={archaic_hits} | valid={valid_hits} | exact_align={exact_align_hits}"
            )

    heldout_summary = {
        "model": str(OUT_DIR.name),
        "evaluated": len(heldout),
        "zhuzi_boilerplate_count": zhuzi_hits,
        "zhuzi_boilerplate_rate": round(zhuzi_hits / max(1, len(heldout)), 4),
        "archaic_style_count": archaic_hits,
        "archaic_style_rate": round(archaic_hits / max(1, len(heldout)), 4),
        "valid_gloss_rate": round(valid_hits / max(1, len(heldout)), 4),
        "exact_1to1_alignment_rate": round(exact_align_hits / max(1, len(heldout)), 4),
        "samples": results[:12],
    }
    (EVAL_DIR / "v1_4_leilin_heldout_eval.json").write_text(
        json.dumps(heldout_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Held-out Leilin Summary:", json.dumps({k: v for k, v in heldout_summary.items() if k != "samples"}, ensure_ascii=False))

    # -----------------------------------------------------------------------
    # Stage 4: Full 2,985-Line Leilin Batched BF16 Inference by v1.4 Model!
    # -----------------------------------------------------------------------
    assert LEILIN_IN.exists(), f"Missing Leilin input queue: {LEILIN_IN}"
    all_rows = read_jsonl(LEILIN_IN)
    done_keys = set()
    if LEILIN_OUT.exists():
        for ln in LEILIN_OUT.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                obj = json.loads(ln)
                if obj.get("key") and obj.get("pred"):
                    done_keys.add(obj["key"])
            except Exception:
                pass
    pending = [r for r in all_rows if r["key"] not in done_keys]

    if vram_gb >= 70:
        infer_bs = 128
    elif vram_gb >= 35:
        infer_bs = 80
    else:
        infer_bs = 48

    print(
        f"\n==> [Stage 4] Full Leilin v1.4 Batched Inference: "
        f"total={len(all_rows)} | done={len(done_keys)} | pending={len(pending)} | bs={infer_bs}"
    )
    write_status("inferring_leilin", {
        "gpu": gpu_name,
        "bench_macro": bench_rep.get("macro_average"),
        "done": len(done_keys),
        "total": len(all_rows),
    })

    if pending:
        pending.sort(key=lambda r: len(r["ex"]))

        def format_infer_prompt(ex_text: str) -> str:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_leilin_infer_prompt(ex_text)},
            ]
            try:
                return tok.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        t_inf = time.time()
        completed_now = 0
        valid_inf = 0
        arch_inf = 0
        out_fh = LEILIN_OUT.open("a", encoding="utf-8", buffering=1)
        try:
            for start in range(0, len(pending), infer_bs):
                batch = pending[start : start + infer_bs]
                prompts = [format_infer_prompt(only_tangut(r["ex"]) or r["ex"]) for r in batch]
                enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=300,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id,
                        eos_token_id=tok.eos_token_id,
                        use_cache=True,
                    )
                preds = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)

                for row, pred in zip(batch, preds):
                    if not has_valid_gloss(pred):
                        p1 = format_infer_prompt(only_tangut(row["ex"]) or row["ex"])
                        e1 = tok(p1, return_tensors="pt").to(model.device)
                        with torch.inference_mode():
                            g1 = model.generate(
                                **e1,
                                max_new_tokens=384,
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
                        valid_inf += 1
                    m_ft = re.search(r"\\ft\s+(.+)", pred)
                    if m_ft and ARCHAIC_RE.search(m_ft.group(1)):
                        arch_inf += 1
                    rec = {
                        "idx": row["idx"],
                        "key": row["key"],
                        "num": row["num"],
                        "ex": row["ex"],
                        "pred": pred.strip(),
                        "valid_gloss": ok,
                    }
                    out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    completed_now += 1

                out_fh.flush()
                tot_done = len(done_keys) + completed_now
                el = time.time() - t_inf
                rate = completed_now / max(el, 0.1)
                eta = (len(pending) - completed_now) / max(rate, 0.01)
                write_status("inferring_leilin", {
                    "gpu": gpu_name,
                    "done": tot_done,
                    "total": len(all_rows),
                    "pct": round(100.0 * tot_done / len(all_rows), 2),
                    "archaic_so_far": arch_inf,
                })
                print(
                    f"  Leilin v1.4 [{tot_done}/{len(all_rows)}] ({100.0*tot_done/len(all_rows):.1f}%) "
                    f"| valid={valid_inf}/{completed_now} | archaic={arch_inf} | {rate:.2f} lines/s | ETA {eta/60:.1f}m"
                )
        finally:
            out_fh.close()
        print(
            f"Full Leilin v1.4 inference done in {(time.time()-t_inf)/60:.2f} min: "
            f"valid={valid_inf}/{completed_now}, archaic={arch_inf}/{completed_now}"
        )

    write_status("completed", {
        "gpu": gpu_name,
        "bench_macro": bench_rep.get("macro_average"),
        "per_task_mean_score": bench_rep.get("per_task_mean_score"),
        "leilin_zhuzi_rate": heldout_summary["zhuzi_boilerplate_rate"],
        "leilin_archaic_rate": heldout_summary["archaic_style_rate"],
        "leilin_exact_align_rate": heldout_summary["exact_1to1_alignment_rate"],
        "leilin_full_infer_file": str(LEILIN_OUT.name),
    })
    print("\nALL DONE! v1.4 checkpoint, eval reports & full Leilin inference saved under:", DRIVE_LAB)


if __name__ == "__main__":
    main()
