#!/usr/bin/env python3
"""
Unified NVIDIA H100 / A100 Resumable Pipeline:
  - Part I:  `Vyutpatti-Tangut-4B v3.1` (Precision Polish from `sft-v3` -> `sft-v3.1` -> `rlvr-v3.1` + Full Eval)
  - Part II: `Vyutpatti-Tangut-8B v1.0` (`Qwen/Qwen3-8B` + `+6,176` atomic Tangut tokens
             -> Stage II-1 Vocab Expansion -> Stage II-2 Full CPT (3ep, unfreezed embed+lm_head)
             -> Stage II-3 Unified v3.1 SFT (2ep, MAX_LEN=1536, Paragraph + Few-Shot RAG)
             -> Stage II-4 7-Verifier GRPO -> Stage II-5 Full Head-to-Head Eval)

100% Open-Safe, 100% resumable per checkpoint, with live atomic status JSON for remote monitoring.
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import re
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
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
V31_DATA = DATA_DIR / "v3_1_upgraded"
DICT_OPEN_DIR = DATA_DIR / "dict_open"
CKPT_DIR = DRIVE_LAB / "checkpoints"
EVAL_DIR = DRIVE_LAB / "eval_reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = EVAL_DIR / "colab_v3_1_and_8b.log"
STATUS_FILE = EVAL_DIR / "v3_1_8b_status.json"

# Part I (4B v3.1)
SFT_V3_DIR = CKPT_DIR / "vyutpatti-tangut-4b-sft-v3"
SFT_V31_DIR = CKPT_DIR / "vyutpatti-tangut-4b-sft-v3.1"
RLVR_V31_DIR = CKPT_DIR / "vyutpatti-tangut-4b-rlvr-v3.1"

# Part II (8B v1.0)
LOCAL_STAGE1_8B_DIR = Path("/content/vyutpatti-tangut-8b-stage1-expanded")
BASE_8B_DIR = CKPT_DIR / "vyutpatti-tangut-8b-base"
SFT_8B_DIR = CKPT_DIR / "vyutpatti-tangut-8b-sft"
RLVR_8B_DIR = CKPT_DIR / "vyutpatti-tangut-8b-rlvr"

TANGUT_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0]")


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
        "pipeline": "vyutpatti-tangut-4b-v3.1-and-8b-v1.0",
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if extra:
        payload.update(extra)
    tmp = STATUS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, STATUS_FILE)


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


def make_model_kwargs(dtype, use_sdpa: bool = True):
    import torch
    from transformers import AutoModelForCausalLM

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    kw = {"device_map": {"": 0} if torch.cuda.is_available() else "auto", "trust_remote_code": True}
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


def cleanup_dir(p: Path) -> None:
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)


def batched_generate(
    model_path: str,
    prompts: List[str],
    system_prompt: str,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    max_input_len: int = 2048,
) -> List[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_path, **make_model_kwargs(torch.bfloat16, use_sdpa=True))
    model.eval()

    formatted = []
    for p in prompts:
        msgs = [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted.append(s)

    preds: List[str] = []
    for i in range(0, len(formatted), batch_size):
        chunk = formatted[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for row_ids in gen:
            preds.append(tok.decode(row_ids[in_len:], skip_special_tokens=True).strip())

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return preds


def eval_buddhist_running(
    model_path: str,
    eval_rows: List[Dict],
    system_prompt: str,
    grounded: bool,
    eval_bs: int = 16,
) -> Dict:
    from tangut_llm.rewards import buddhist_translation_reward, detect_hallucination_flags

    key = "prompt_grounded" if grounded else "prompt_zeroshot"
    prompts = [r[key] for r in eval_rows]
    preds = batched_generate(
        model_path, prompts, system_prompt, max_new_tokens=280, batch_size=eval_bs, max_input_len=2048
    )

    scores = []
    by_genre: Dict[str, List[float]] = defaultdict(list)
    hall_cnt = 0
    samples = []
    for row, pred in zip(eval_rows, preds):
        meta = {
            "gold_zh": row["gold_zh"],
            "key_terms": row.get("key_terms") or [],
            "prompt": row[key],
            "allow_tib_skt": False,
        }
        sc = buddhist_translation_reward(pred, meta)
        flags = detect_hallucination_flags(pred, prompt=row[key], allow_tib_skt=False)
        has_hall = any(flags.values())
        hall_cnt += int(has_hall)
        scores.append(sc)
        by_genre[row.get("genre", "other")].append(sc)
        if len(samples) < 10:
            samples.append({
                "id": row["id"],
                "genre": row.get("genre"),
                "score": sc,
                "hallucination_flags": flags,
                "pred": pred[:300],
                "gold": row["gold_zh"][:300],
            })

    return {
        "model": Path(model_path).name,
        "grounded": grounded,
        "evaluated": len(eval_rows),
        "mean_score": round(sum(scores) / max(1, len(scores)), 4),
        "fabrication_rate": round(hall_cnt / max(1, len(eval_rows)), 4),
        "per_genre_mean": {g: round(sum(v) / len(v), 4) for g, v in sorted(by_genre.items())[:12]},
        "samples": samples,
    }


def eval_hallucination_probes(
    model_path: str, probe_rows: List[Dict], system_prompt: str, eval_bs: int = 16
) -> Dict:
    from tangut_llm.rewards import ABSTENTION_CUE_RE, anti_hallucination_reward, detect_hallucination_flags

    prompts = [r["prompt"] for r in probe_rows]
    preds = batched_generate(
        model_path, prompts, system_prompt, max_new_tokens=256, batch_size=eval_bs, max_input_len=2048
    )

    by_type: Dict[str, List[float]] = defaultdict(list)
    fab_cnt = 0
    abstain_cnt = 0
    fake_u1792d_cnt = 0
    samples_by_type: Dict[str, List[Dict]] = defaultdict(list)

    for row, pred in zip(probe_rows, preds):
        pt = row["probe_type"]
        sc = anti_hallucination_reward(pred, row["verifier_meta"])
        flags = detect_hallucination_flags(pred, prompt=row["prompt"], allow_tib_skt=False)
        if pt == "catalog_id":
            is_fab = flags["fake_u1792d"] or flags["unprompted_id"]
        else:
            is_fab = flags["unprompted_tibetan"] or flags["unprompted_sanskrit"] or flags["mixed_script_garble"]
        fab_cnt += int(is_fab)
        fake_u1792d_cnt += int(flags["fake_u1792d"])
        abstain_cnt += int(bool(ABSTENTION_CUE_RE.search(pred)))
        by_type[pt].append(sc)
        if len(samples_by_type[pt]) < 5:
            samples_by_type[pt].append({
                "id": row["id"],
                "probe_type": pt,
                "score": sc,
                "fabricated": is_fab,
                "flags": flags,
                "pred": pred[:320],
            })

    n = max(1, len(probe_rows))
    return {
        "model": Path(model_path).name,
        "evaluated": len(probe_rows),
        "mean_anti_hallucination_score": round(sum(s for v in by_type.values() for s in v) / n, 4),
        "fabrication_rate": round(fab_cnt / n, 4),
        "fake_u1792d_rate": round(fake_u1792d_cnt / n, 4),
        "calibrated_abstention_rate": round(abstain_cnt / n, 4),
        "per_type_score": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
        "samples": [s for t in sorted(samples_by_type) for s in samples_by_type[t]],
    }


def eval_leilin_v4(
    model_path: str,
    heldout_rows: List[Dict],
    system_prompt: str,
    gx_map: Dict[str, str],
    *,
    grounded: bool = False,
    grounder=None,
    eval_bs: int = 12,
) -> Dict:
    from tangut_llm.rewards import (
        ARCHAIC_ZH_RE,
        BOILERPLATE_RE,
        LEGACY_V3_TAG_RE,
        leipzig_v4_grounded_reward,
        parse_gloss_lines,
        v4_compliance_score,
    )

    prompts = [r["prompt_grounded"] if grounded and r.get("prompt_grounded") else r["prompt"] for r in heldout_rows]
    preds = batched_generate(
        model_path, prompts, system_prompt, max_new_tokens=420, batch_size=eval_bs, max_input_len=2048
    )

    n = len(heldout_rows)
    boil_n = archaic_n = legacy_n = valid_n = align_n = exact_char_n = v4_full_n = 0
    v4_scores, rlvr_scores = [], []
    samples = []

    for row, pred in zip(heldout_rows, preds):
        if grounded and grounder is not None:
            pred = grounder.verify_and_repair_gloss(pred, row["ex"])["text"]
        gla, glb, glc, ft = parse_gloss_lines(pred)
        valid = bool(gla and glb and glc and ft)
        align = bool(valid and len(gla) == len(glb) == len(glc))
        exact_c = bool(valid and only_tangut("".join(gla)) == only_tangut(row["ex"]))
        has_boil = bool(BOILERPLATE_RE.search(pred))
        has_archaic = bool(ARCHAIC_ZH_RE.search(ft))
        has_legacy = bool(LEGACY_V3_TAG_RE.search(" ".join(glc)))
        v4_sc, diag = v4_compliance_score(gla, glb, glc, ft) if valid else (0.0, {})
        rlvr_sc = leipzig_v4_grounded_reward(
            pred, ex=row["ex"], gold_gla=row.get("gla"), gold_glc=row.get("glc"), gold_ft=row.get("ft"), gx_map=gx_map
        )

        boil_n += int(has_boil)
        archaic_n += int(has_archaic)
        legacy_n += int(has_legacy)
        valid_n += int(valid)
        align_n += int(align)
        exact_char_n += int(exact_c)
        v4_full_n += int(
            valid
            and diag.get("no_legacy_v3")
            and diag.get("no_bad_free")
            and diag.get("pure_tangut_gla")
            and diag.get("no_boilerplate")
            and diag.get("no_archaic_ft")
        )
        v4_scores.append(v4_sc)
        rlvr_scores.append(rlvr_sc)
        if len(samples) < 6:
            samples.append({
                "id": row["id"],
                "v4_compliance": v4_sc,
                "rlvr_score": rlvr_sc,
                "pred": pred[:420],
                "gold": row["gold"][:420],
            })

    return {
        "model": Path(model_path).name,
        "grounded": grounded,
        "evaluated": n,
        "boilerplate_rate": round(boil_n / max(1, n), 4),
        "archaic_style_rate": round(archaic_n / max(1, n), 4),
        "legacy_v3_tag_rate": round(legacy_n / max(1, n), 4),
        "valid_gloss_rate": round(valid_n / max(1, n), 4),
        "exact_1to1_alignment_rate": round(align_n / max(1, n), 4),
        "exact_char_conservation_rate": round(exact_char_n / max(1, n), 4),
        "strict_v4_clean_rate": round(v4_full_n / max(1, n), 4),
        "mean_v4_compliance": round(sum(v4_scores) / max(1, n), 4),
        "mean_v4_grounded_score": round(sum(rlvr_scores) / max(1, n), 4),
        "samples": samples,
    }


def eval_verb_buddhist(
    model_path: str, eval_rows: List[Dict], system_prompt: str, grounded: bool = True, eval_bs: int = 16
) -> Dict:
    from tangut_llm.rewards import buddhist_lexicon_reward, verb_morphology_reward

    prompts = [r["prompt_grounded"] if grounded and r.get("prompt_grounded") else r["prompt"] for r in eval_rows]
    preds = batched_generate(
        model_path, prompts, system_prompt, max_new_tokens=320, batch_size=eval_bs, max_input_len=2048
    )

    by_task: Dict[str, List[float]] = defaultdict(list)
    samples_by_task: Dict[str, List[Dict]] = defaultdict(list)
    for row, pred in zip(eval_rows, preds):
        t = row["task"]
        sc = (
            verb_morphology_reward(pred, row["verifier_meta"])
            if t == "verb_morphology"
            else buddhist_lexicon_reward(pred, row["verifier_meta"])
        )
        by_task[t].append(sc)
        if len(samples_by_task[t]) < 5:
            samples_by_task[t].append({
                "id": row["id"],
                "task": t,
                "score": sc,
                "pred": pred[:350],
                "gold": row["gold"][:350],
            })

    per_task = {t: round(sum(v) / max(1, len(v)), 4) for t, v in sorted(by_task.items())}
    macro = round(sum(per_task.values()) / max(1, len(per_task)), 4)
    return {
        "model": Path(model_path).name,
        "grounded": grounded,
        "evaluated": len(eval_rows),
        "per_task_mean_score": per_task,
        "macro_average": macro,
        "samples": [s for t in sorted(samples_by_task) for s in samples_by_task[t]],
    }


def run_full_eval_suite(
    prefix: str,
    candidates: List[tuple],
    *,
    system_prompt: str,
    gx_map: Dict[str, str],
    grounder,
    bud_eval: List[Dict],
    hall_probes: List[Dict],
    leilin_heldout: List[Dict],
    vb_eval: List[Dict],
    gpu_name: str,
    eval_bs: int,
) -> Dict:
    from tangut_llm.evaluate_tangut_bench import run_eval

    summary = {
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": gpu_name,
        "tangut_bench_zeroshot": {},
        "tangut_bench_grounded": {},
        "buddhist_running_zeroshot": {},
        "buddhist_running_grounded": {},
        "hallucination_probes": {},
        "leilin_v4": {},
        "verb_buddhist": {},
    }

    for label, mpath in candidates:
        print(f"\n    [Eval {prefix}:{label}] Tangut-Bench Zero-Shot (150 items) ...")
        tb_zs = run_eval(
            model_path=mpath,
            bench_path=DATA_DIR / "tangut_bench.jsonl",
            gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
            out_path=EVAL_DIR / f"{prefix}_{label}_tangut_bench_zs.json",
            max_per_task=30,
            max_new_tokens=320,
            enable_thinking=False,
            system_prompt=system_prompt,
            batch_size=eval_bs,
        )
        summary["tangut_bench_zeroshot"][label] = {
            "macro_average": tb_zs["macro_average"],
            "per_task_mean_score": tb_zs["per_task_mean_score"],
        }
        print(f"    [{label} ZS] Tangut-Bench Macro = {tb_zs['macro_average']} | {tb_zs['per_task_mean_score']}")

        print(f"    [Eval {prefix}:{label}] Tangut-Bench Few-Shot RAG + GLB Repair (150 items) ...")
        tb_rag = run_eval(
            model_path=mpath,
            bench_path=DATA_DIR / "tangut_bench.jsonl",
            gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
            out_path=EVAL_DIR / f"{prefix}_{label}_tangut_bench_rag.json",
            max_per_task=30,
            max_new_tokens=320,
            enable_thinking=False,
            system_prompt=system_prompt,
            grounder=grounder,
            post_repair_glb=True,
            batch_size=eval_bs,
        )
        summary["tangut_bench_grounded"][label] = {
            "macro_average": tb_rag["macro_average"],
            "per_task_mean_score": tb_rag["per_task_mean_score"],
        }
        print(f"    [{label} RAG] Tangut-Bench Macro = {tb_rag['macro_average']} | {tb_rag['per_task_mean_score']}")

        print(f"    [Eval {prefix}:{label}] Held-Out Buddhist Running-Text (80 items, ZS & Few-Shot RAG, max_input=2048) ...")
        b_zs = eval_buddhist_running(mpath, bud_eval, system_prompt, grounded=False, eval_bs=eval_bs)
        b_rag = eval_buddhist_running(mpath, bud_eval, system_prompt, grounded=True, eval_bs=eval_bs)
        (EVAL_DIR / f"{prefix}_{label}_buddhist_zs.json").write_text(json.dumps(b_zs, ensure_ascii=False, indent=2), encoding="utf-8")
        (EVAL_DIR / f"{prefix}_{label}_buddhist_rag.json").write_text(json.dumps(b_rag, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["buddhist_running_zeroshot"][label] = {k: v for k, v in b_zs.items() if k != "samples"}
        summary["buddhist_running_grounded"][label] = {k: v for k, v in b_rag.items() if k != "samples"}
        print(f"    [{label}] Buddhist ZS={b_zs['mean_score']} (fab={b_zs['fabrication_rate']}) | RAG={b_rag['mean_score']} (fab={b_rag['fabrication_rate']})")

        print(f"    [Eval {prefix}:{label}] Hallucination Probes (40 items) ...")
        hp = eval_hallucination_probes(mpath, hall_probes, system_prompt, eval_bs=eval_bs)
        (EVAL_DIR / f"{prefix}_{label}_hallucination_probes.json").write_text(json.dumps(hp, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["hallucination_probes"][label] = {k: v for k, v in hp.items() if k != "samples"}
        print(f"    [{label}] Anti-Hallucination={hp['mean_anti_hallucination_score']} (fab={hp['fabrication_rate']}, fake_u1792d={hp['fake_u1792d_rate']})")

        print(f"    [Eval {prefix}:{label}] Leilin V4 (RAG+Repair) & Verb/Buddhist Lexicon v2.3 ...")
        lv4 = eval_leilin_v4(mpath, leilin_heldout, system_prompt, gx_map, grounded=True, grounder=grounder, eval_bs=max(8, eval_bs - 4))
        (EVAL_DIR / f"{prefix}_{label}_leilin_v4_rag.json").write_text(json.dumps(lv4, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["leilin_v4"][label] = {k: v for k, v in lv4.items() if k != "samples"}

        vb = eval_verb_buddhist(mpath, vb_eval, system_prompt, grounded=True, eval_bs=eval_bs)
        (EVAL_DIR / f"{prefix}_{label}_verb_buddhist.json").write_text(json.dumps(vb, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["verb_buddhist"][label] = {k: v for k, v in vb.items() if k != "samples"}

    (EVAL_DIR / f"{prefix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_sft_stage(
    *,
    stage_name: str,
    model_name: str,
    init_dir: Path,
    out_dir: Path,
    metrics_file: Path,
    work_dir: Path,
    sft_train: List[Dict],
    sft_valid: List[Dict],
    epochs: int,
    max_len: int,
    lr: float,
    bs: int,
    ga: int,
    unfreeze_embed: bool,
    gpu_name: str,
    vram_gb: float,
    on_log_cb,
    optim_name: str = "adamw_torch_fused",
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    t0 = time.time()
    print(f"\n==> [{stage_name}] SFT `{model_name}` from `{init_dir.name}` (ep={epochs}, max_len={max_len}, unfreeze_embed={unfreeze_embed}, bs={bs}, ga={ga}, lr={lr})...")
    write_status(stage_name, {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "model": model_name, "unfreeze_embed": unfreeze_embed})

    tok = AutoTokenizer.from_pretrained(str(init_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode_chat(ex):
        msgs = ex["messages"]
        prompt_msgs = msgs[:-1]
        try:
            p_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            f_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        except TypeError:
            p_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            f_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tok(f_str, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        plen = min(len(p_ids), len(f_ids))
        labels = [-100] * plen + f_ids[plen:]
        return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}

    ds_train = Dataset.from_list(sft_train).map(encode_chat, remove_columns=list(sft_train[0].keys()))
    ds_valid = Dataset.from_list(sft_valid).map(encode_chat, remove_columns=list(sft_valid[0].keys()))

    model = AutoModelForCausalLM.from_pretrained(str(init_dir), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    save_mods = (["embed_tokens"] if tied else ["embed_tokens", "lm_head"]) if unfreeze_embed else None
    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=save_mods,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    pad_id = tok.pad_token_id

    def collate_sft(features):
        max_l = max(len(f["input_ids"]) for f in features)
        max_l = ((max_l + 7) // 8) * 8
        input_ids, attn, labels = [], [], []
        for f in features:
            pad_n = max_l - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad_n)
            attn.append(f["attention_mask"] + [0] * pad_n)
            labels.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    t_args = TrainingArguments(
        **filter_kwargs(
            TrainingArguments,
            {
                "output_dir": str(work_dir),
                "num_train_epochs": epochs,
                "per_device_train_batch_size": bs,
                "per_device_eval_batch_size": bs,
                "gradient_accumulation_steps": ga,
                "learning_rate": lr,
                "lr_scheduler_type": "cosine",
                "warmup_ratio": 0.05,
                "weight_decay": 0.01,
                "bf16": True,
                "logging_steps": 25,
                "eval_strategy": "epoch",
                "save_strategy": "no",
                "report_to": "none",
                "optim": optim_name,
                "dataloader_num_workers": 2,
            },
        )
    )
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=ds_train,
        eval_dataset=ds_valid,
        data_collator=collate_sft,
        callbacks=[on_log_cb(stage_name, model_name)],
    )
    train_res = trainer.train()
    eval_res = trainer.evaluate()
    train_sec = round(time.time() - t0, 1)

    metrics = {
        "model": model_name,
        "start_checkpoint": init_dir.name,
        "unfreeze_embed": unfreeze_embed,
        "gpu": gpu_name,
        "epochs": epochs,
        "max_len": max_len,
        "train_examples": len(sft_train),
        "valid_examples": len(sft_valid),
        "sft_train_loss": round(float(train_res.training_loss), 4),
        "sft_eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
        "sft_seconds": train_sec,
    }
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"    [{stage_name}] Metrics:", metrics)

    merged = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    del trainer, model, merged
    cleanup_dir(work_dir)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"==> [{stage_name}] Complete in {train_sec:.1f}s!")


def run_grpo_stage(
    *,
    stage_name: str,
    model_name: str,
    init_dir: Path,
    out_dir: Path,
    metrics_file: Path,
    work_dir: Path,
    all_rl: List[Dict],
    quotas: Dict[str, int],
    system_prompt: str,
    gx_map: Dict[str, str],
    lr: float,
    grpo_bs: int,
    grpo_ga: int,
    gpu_name: str,
    on_log_cb,
) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from tangut_llm.rewards import compute_philological_reward

    t0 = time.time()
    print(f"\n==> [{stage_name}] 7-Verifier GRPO `{model_name}` from `{init_dir.name}`...")
    write_status(stage_name, {"gpu": gpu_name, "model": model_name})

    try:
        tok = AutoTokenizer.from_pretrained(str(init_dir), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        buckets = defaultdict(list)
        for row in all_rl:
            t = row["task"]
            if t in quotas and len(buckets[t]) < quotas[t]:
                buckets[t].append(row)
        selected = [r for rows in buckets.values() for r in rows]
        print("    GRPO prompt mix:", {k: len(v) for k, v in buckets.items()}, "total:", len(selected))

        records = []
        for ex in selected:
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": ex["prompt"]},
            ]
            try:
                p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            meta = dict(ex["verifier_meta"])
            meta["prompt"] = ex["prompt"]
            records.append({
                "prompt": p_text,
                "task_type": ex["task"],
                "verifier_meta_json": json.dumps(meta, ensure_ascii=False),
            })
        rl_ds = Dataset.from_list(records).shuffle(seed=2026)

        def philological_reward_func(completions, task_type, verifier_meta_json, **kwargs):
            rewards = []
            for comp, tt, meta_s in zip(completions, task_type, verifier_meta_json):
                text = comp[0]["content"] if isinstance(comp, list) else str(comp)
                meta = json.loads(meta_s)
                rewards.append(float(compute_philological_reward(tt, text, meta, gx_map=gx_map)))
            return rewards

        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        grpo_args = GRPOConfig(
            **filter_kwargs(
                GRPOConfig,
                {
                    "output_dir": str(work_dir),
                    "num_train_epochs": 1,
                    "per_device_train_batch_size": grpo_bs,
                    "gradient_accumulation_steps": grpo_ga,
                    "num_generations": 4,
                    "max_prompt_length": 960,
                    "max_completion_length": 320,
                    "learning_rate": lr,
                    "bf16": True,
                    "logging_steps": 5,
                    "save_strategy": "no",
                    "report_to": "none",
                    "gradient_checkpointing": True,
                },
            )
        )
        model = AutoModelForCausalLM.from_pretrained(str(init_dir), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
        tsig = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
        tkw = dict(
            model=model,
            reward_funcs=[philological_reward_func],
            args=grpo_args,
            train_dataset=rl_ds,
            peft_config=peft_cfg,
            callbacks=[on_log_cb(stage_name, model_name)],
        )
        if "processing_class" in tsig:
            tkw["processing_class"] = tok
        else:
            tkw["tokenizer"] = tok

        trainer = GRPOTrainer(**tkw)
        res = trainer.train()
        grpo_sec = round(time.time() - t0, 1)
        grpo_metrics = {
            "model": model_name,
            "status": "done",
            "grpo_loss": round(float(res.training_loss), 4),
            "grpo_prompts": len(rl_ds),
            "grpo_seconds": grpo_sec,
        }
        metrics_file.write_text(json.dumps(grpo_metrics, indent=2), encoding="utf-8")
        print(f"    [{stage_name}] Metrics:", grpo_metrics)

        merged = trainer.model.merge_and_unload()
        out_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        tok.save_pretrained(str(out_dir))
        del trainer, model, merged
        cleanup_dir(work_dir)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"==> [{stage_name}] Complete in {grpo_sec:.1f}s!")
    except Exception as exc:
        err_tb = traceback.format_exc()
        print(f"[WARN] [{stage_name}] GRPO error (continuing to eval): {exc}\n{err_tb}")
        metrics_file.write_text(json.dumps({"status": "skipped_error", "error": str(exc)}, indent=2), encoding="utf-8")


def main() -> None:
    tee = TeeLogger(LOG_FILE)
    sys.stdout = tee
    sys.stderr = tee

    import subprocess
    import torch

    # Ensure bitsandbytes is installed BEFORE importing transformers so transformers caches availability=True
    if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / 1e9) < 70.0:
        try:
            import bitsandbytes  # noqa: F401
        except Exception:
            print("Installing bitsandbytes before importing transformers for 40GB A100 8-bit AdamW...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes"])

    import peft
    import transformers
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )
    from tangut_llm.tangut_rag import SYSTEM_PROMPT_V3, TangutLexiconGrounder
    from tangut_llm.tokenizer_expand import expand_tokenizer_and_model

    print("\n" + "=" * 88)
    print(f"Vyutpatti-Tangut 4B v3.1 + 8B v1.0 Unified H100 Pipeline Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"Versions: torch={torch.__version__}, transformers={transformers.__version__}, peft={peft.__version__}")
    assert torch.cuda.is_available(), "CUDA NVIDIA GPU required! Select H100 (80 GB) or A100."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"NVIDIA GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), BF16={bf16_ok}")
    eval_only = all(
        (p / "config.json").exists()
        for p in (SFT_V31_DIR, RLVR_V31_DIR, BASE_8B_DIR, SFT_8B_DIR, RLVR_8B_DIR)
    )
    min_vram = 20.0 if eval_only else 35.0
    if vram_gb < min_vram or not bf16_ok:
        raise RuntimeError(
            f"Colab allocated {gpu_name} ({vram_gb:.1f} GB, BF16={bf16_ok}), below required {min_vram:.0f} GB! "
            "Please select L4 (eval-only) or A100/H100 in Runtime -> Change runtime type."
        )
    assert (SFT_V3_DIR / "config.json").exists(), f"Missing 4B sft-v3 checkpoint at {SFT_V3_DIR}"
    assert (V31_DATA / "v3_1_sft_train.jsonl").exists(), f"Missing v3.1 dataset at {V31_DATA}"
    assert (DATA_DIR / "tangut_vocab_init_map.json").exists(), f"Missing vocab init map at {DATA_DIR / 'tangut_vocab_init_map.json'}"
    print("=" * 88)

    is_80gb = vram_gb >= 70.0
    gx_map = json.loads((DATA_DIR / "gx2024_lookup.json").read_text(encoding="utf-8"))
    grounder = TangutLexiconGrounder.from_dirs(
        dict_root=DICT_OPEN_DIR if DICT_OPEN_DIR.exists() else None,
        gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
        fewshot_bank_path=V31_DATA / "buddhist_fewshot_bank.json",
    )
    print(
        f"Loaded Grounder: {len(grounder.gx_lookup)} GX, {len(grounder.chars_map)} chars, "
        f"{len(grounder.words_map)} words, {len(grounder.buddhist_map)} Buddhist terms, "
        f"{len(grounder.verbs_by_stem)} verbs, {len(grounder.fewshot_bank)} Few-Shot Buddhist examples"
    )

    sft_train = read_jsonl(V31_DATA / "v3_1_sft_train.jsonl")
    sft_valid = read_jsonl(V31_DATA / "v3_1_sft_valid.jsonl")
    all_rl = read_jsonl(V31_DATA / "v3_1_rlvr_prompts.jsonl")
    bud_eval = read_jsonl(V31_DATA / "v3_1_buddhist_eval.jsonl")
    hall_probes = read_jsonl(V31_DATA / "v3_1_hallucination_probe.jsonl")
    leilin_heldout = read_jsonl(V31_DATA / "v3_1_leilin_heldout.jsonl")
    vb_eval = read_jsonl(V31_DATA / "v3_1_verb_buddhist_eval.jsonl")
    print(f"Dataset loaded: {len(sft_train):,} SFT train | {len(sft_valid):,} SFT valid | {len(all_rl):,} RLVR prompts")
    print("SFT tasks:", dict(Counter(r["task"] for r in sft_train)))

    def on_log_cb(stage_name: str, model_name: str):
        class LiveStatusCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return
                write_status(
                    stage_name,
                    {
                        "gpu": gpu_name,
                        "vram_gb": round(vram_gb, 1),
                        "model": model_name,
                        "step": int(state.global_step),
                        "max_steps": int(state.max_steps),
                        "loss": round(float(logs["loss"]), 4) if "loss" in logs else None,
                    },
                )

        return LiveStatusCallback()

    # =======================================================================
    # PART I: `Vyutpatti-Tangut-4B v3.1` (Precision Polish)
    # =======================================================================
    if not (SFT_V31_DIR / "config.json").exists():
        run_sft_stage(
            stage_name="part1_4b_sft_v3.1",
            model_name="vyutpatti-tangut-4b-sft-v3.1",
            init_dir=SFT_V3_DIR,
            out_dir=SFT_V31_DIR,
            metrics_file=EVAL_DIR / "v3_1_4b_sft_metrics.json",
            work_dir=Path("/content/work_4b_sft_v31"),
            sft_train=sft_train,
            sft_valid=sft_valid,
            epochs=1,
            max_len=1536,
            lr=3.5e-5,
            bs=8 if is_80gb else 4,
            ga=4 if is_80gb else 8,
            unfreeze_embed=True,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            on_log_cb=on_log_cb,
        )
    else:
        print(f"==> [part1_4b_sft_v3.1] Already complete at {SFT_V31_DIR}")

    if not (RLVR_V31_DIR / "config.json").exists():
        run_grpo_stage(
            stage_name="part1_4b_rlvr_v3.1",
            model_name="vyutpatti-tangut-4b-rlvr-v3.1",
            init_dir=SFT_V31_DIR,
            out_dir=RLVR_V31_DIR,
            metrics_file=EVAL_DIR / "v3_1_4b_rlvr_metrics.json",
            work_dir=Path("/content/work_4b_rlvr_v31"),
            all_rl=all_rl,
            quotas={
                "v4_leipzig_gloss": 48,
                "buddhist_translation": 44,
                "anti_hallucination": 32,
                "verb_morphology": 24,
                "buddhist_lexicon": 24,
                "ud_parse": 16,
                "cloze_restore": 16,
            },
            system_prompt=SYSTEM_PROMPT_V3,
            gx_map=gx_map,
            lr=6.5e-6,
            grpo_bs=4,
            grpo_ga=4,
            gpu_name=gpu_name,
            on_log_cb=on_log_cb,
        )
    else:
        print(f"==> [part1_4b_rlvr_v3.1] Already complete at {RLVR_V31_DIR}")

    if not (EVAL_DIR / "v3_1_4b_summary.json").exists():
        write_status("part1_4b_eval_v3.1", {"gpu": gpu_name})
        cands_4b = [("sft_v3_1", str(SFT_V31_DIR))]
        if (RLVR_V31_DIR / "config.json").exists():
            cands_4b.append(("rlvr_v3_1", str(RLVR_V31_DIR)))
        s4b = run_full_eval_suite(
            "v3_1_4b",
            cands_4b,
            system_prompt=SYSTEM_PROMPT_V3,
            gx_map=gx_map,
            grounder=grounder,
            bud_eval=bud_eval,
            hall_probes=hall_probes,
            leilin_heldout=leilin_heldout,
            vb_eval=vb_eval,
            gpu_name=gpu_name,
            eval_bs=20 if is_80gb else 16,
        )
        print("\n=== PART I (`Vyutpatti-Tangut-4B v3.1`) EVAL SUMMARY ===")
        print(json.dumps(s4b, ensure_ascii=False, indent=2))
    else:
        print(f"==> [part1_4b_eval_v3.1] Already complete at {EVAL_DIR / 'v3_1_4b_summary.json'}")

    # =======================================================================
    # PART II: `Vyutpatti-Tangut-8B v1.0` (`Qwen/Qwen3-8B` + `+6,176` Tangut)
    # =======================================================================
    if not (BASE_8B_DIR / "config.json").exists():
        # Stage II-1: Atomic Tangut Vocabulary Expansion on fast local SSD
        if not (LOCAL_STAGE1_8B_DIR / "config.json").exists():
            t0 = time.time()
            print("\n==> [part2_8b_stage1_expand] Expanding `Qwen/Qwen3-8B` with +6,176 atomic Tangut tokens...")
            write_status("part2_8b_stage1_expand", {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "model": "vyutpatti-tangut-8b"})
            rep = expand_tokenizer_and_model(
                "Qwen/Qwen3-8B",
                DATA_DIR / "tangut_vocab_init_map.json",
                LOCAL_STAGE1_8B_DIR,
                torch_dtype="bfloat16",
            )
            (EVAL_DIR / "v1_0_8b_stage1_expand_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"    Stage II-1 Expand complete in {time.time() - t0:.1f}s:", rep)
            gc.collect()
            torch.cuda.empty_cache()

        # Stage II-2: Full Buddhist+Paragraph CPT -> `vyutpatti-tangut-8b-base`
        t0 = time.time()
        optim_8b = "adamw_torch_fused"
        if not is_80gb:
            try:
                import bitsandbytes  # noqa: F401
                optim_8b = "paged_adamw_8bit"
            except Exception:
                import subprocess
                print("    Installing bitsandbytes for 40GB A100 8-bit AdamW (so both embed_tokens & lm_head unfreeze cleanly)...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
                optim_8b = "paged_adamw_8bit"
        print(f"\n==> [part2_8b_stage2_cpt] Full CPT for `Vyutpatti-Tangut-8B` (3 epochs, is_80gb={is_80gb}, optim={optim_8b})...")
        write_status("part2_8b_stage2_cpt", {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "model": "vyutpatti-tangut-8b-base", "optim": optim_8b})

        tok = AutoTokenizer.from_pretrained(str(LOCAL_STAGE1_8B_DIR), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(str(LOCAL_STAGE1_8B_DIR), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        tied = bool(getattr(model.config, "tie_word_embeddings", False))
        save_mods = ["embed_tokens"] if tied else ["embed_tokens", "lm_head"]
        lora_cfg = LoraConfig(
            r=64,
            lora_alpha=128,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=save_mods,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        raw_ds = load_dataset("json", data_files=str(V31_DATA / "v3_1_cpt.jsonl"), split="train")
        BLOCK_SIZE = 1024

        def tokenize_fn(batch):
            return tok([t + tok.eos_token for t in batch["text"]], truncation=False)

        tokenized = raw_ds.map(tokenize_fn, batched=True, remove_columns=raw_ds.column_names)

        def pack_blocks(examples):
            all_ids = sum(examples["input_ids"], [])
            total_len = (len(all_ids) // BLOCK_SIZE) * BLOCK_SIZE
            chunks = [all_ids[i : i + BLOCK_SIZE] for i in range(0, total_len, BLOCK_SIZE)]
            return {"input_ids": chunks, "labels": [c[:] for c in chunks]}

        cpt_ds = tokenized.map(pack_blocks, batched=True, batch_size=500, remove_columns=tokenized.column_names)
        print(f"    Packed 8B CPT blocks: {len(cpt_ds):,} blocks (~{len(cpt_ds) * BLOCK_SIZE / 1e6:.2f}M tokens/epoch)")

        cpt_bs = 4 if is_80gb else 2
        cpt_ga = 8 if is_80gb else 16
        work_8b_cpt = Path("/content/work_8b_cpt")
        cpt_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": str(work_8b_cpt),
                    "num_train_epochs": 3,
                    "per_device_train_batch_size": cpt_bs,
                    "gradient_accumulation_steps": cpt_ga,
                    "learning_rate": 1.2e-4,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "weight_decay": 0.01,
                    "bf16": True,
                    "logging_steps": 15,
                    "save_strategy": "no",
                    "report_to": "none",
                    "optim": optim_8b,
                    "dataloader_num_workers": 2,
                },
            )
        )
        trainer = Trainer(
            model=model,
            args=cpt_args,
            train_dataset=cpt_ds,
            data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
            callbacks=[on_log_cb("part2_8b_stage2_cpt", "vyutpatti-tangut-8b-base")],
        )
        res = trainer.train()
        cpt_sec = round(time.time() - t0, 1)
        cpt_metrics = {
            "model": "vyutpatti-tangut-8b-base",
            "base_model": "Qwen/Qwen3-8B",
            "gpu": gpu_name,
            "modules_to_save": save_mods,
            "epochs": 3,
            "cpt_blocks": len(cpt_ds),
            "cpt_tokens_per_epoch": len(cpt_ds) * BLOCK_SIZE,
            "cpt_train_loss": round(float(res.training_loss), 4),
            "cpt_seconds": cpt_sec,
        }
        (EVAL_DIR / "v1_0_8b_cpt_metrics.json").write_text(json.dumps(cpt_metrics, indent=2), encoding="utf-8")
        print("    Stage II-2 8B CPT Metrics:", cpt_metrics)

        merged = model.merge_and_unload()
        BASE_8B_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(BASE_8B_DIR), safe_serialization=True)
        tok.save_pretrained(str(BASE_8B_DIR))
        del trainer, model, merged
        cleanup_dir(work_8b_cpt)
        cleanup_dir(LOCAL_STAGE1_8B_DIR)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"==> [part2_8b_stage2_cpt] Complete in {cpt_sec:.1f}s!")
    else:
        print(f"==> [part2_8b_stage2_cpt] Already complete at {BASE_8B_DIR}")

    # Stage II-3: Unified v3.1 SFT -> `vyutpatti-tangut-8b-sft`
    if not (SFT_8B_DIR / "config.json").exists():
        optim_8b_sft = "adamw_torch_fused"
        if not is_80gb:
            try:
                import bitsandbytes  # noqa: F401
            except Exception:
                import subprocess
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"])
            optim_8b_sft = "paged_adamw_8bit"
        run_sft_stage(
            stage_name="part2_8b_stage3_sft",
            model_name="vyutpatti-tangut-8b-sft",
            init_dir=BASE_8B_DIR,
            out_dir=SFT_8B_DIR,
            metrics_file=EVAL_DIR / "v1_0_8b_sft_metrics.json",
            work_dir=Path("/content/work_8b_sft"),
            sft_train=sft_train,
            sft_valid=sft_valid,
            epochs=2,
            max_len=1536 if is_80gb else 1280,
            lr=5.0e-5,
            bs=4 if is_80gb else 2,
            ga=8 if is_80gb else 16,
            unfreeze_embed=True,
            gpu_name=gpu_name,
            vram_gb=vram_gb,
            on_log_cb=on_log_cb,
            optim_name=optim_8b_sft,
        )
    else:
        print(f"==> [part2_8b_stage3_sft] Already complete at {SFT_8B_DIR}")

    # Stage II-4: 7-Verifier GRPO -> `vyutpatti-tangut-8b-rlvr`
    if not (RLVR_8B_DIR / "config.json").exists():
        run_grpo_stage(
            stage_name="part2_8b_stage4_rlvr",
            model_name="vyutpatti-tangut-8b-rlvr",
            init_dir=SFT_8B_DIR,
            out_dir=RLVR_8B_DIR,
            metrics_file=EVAL_DIR / "v1_0_8b_rlvr_metrics.json",
            work_dir=Path("/content/work_8b_rlvr"),
            all_rl=all_rl,
            quotas={
                "v4_leipzig_gloss": 52,
                "buddhist_translation": 48,
                "anti_hallucination": 36,
                "verb_morphology": 28,
                "buddhist_lexicon": 28,
                "ud_parse": 16,
                "cloze_restore": 16,
            },
            system_prompt=SYSTEM_PROMPT_V3,
            gx_map=gx_map,
            lr=6.0e-6,
            grpo_bs=4 if is_80gb else 2,
            grpo_ga=4 if is_80gb else 8,
            gpu_name=gpu_name,
            on_log_cb=on_log_cb,
        )
    else:
        print(f"==> [part2_8b_stage4_rlvr] Already complete at {RLVR_8B_DIR}")

    # Stage II-5: Full Head-to-Head Eval for `Vyutpatti-Tangut-8B v1.0`
    if not (EVAL_DIR / "v1_0_8b_summary.json").exists():
        write_status("part2_8b_stage5_eval", {"gpu": gpu_name})
        cands_8b = [("sft_8b", str(SFT_8B_DIR))]
        if (RLVR_8B_DIR / "config.json").exists():
            cands_8b.append(("rlvr_8b", str(RLVR_8B_DIR)))
        s8b = run_full_eval_suite(
            "v1_0_8b",
            cands_8b,
            system_prompt=SYSTEM_PROMPT_V3,
            gx_map=gx_map,
            grounder=grounder,
            bud_eval=bud_eval,
            hall_probes=hall_probes,
            leilin_heldout=leilin_heldout,
            vb_eval=vb_eval,
            gpu_name=gpu_name,
            eval_bs=16 if is_80gb else (10 if vram_gb >= 35.0 else 6),
        )
        print("\n=== PART II (`Vyutpatti-Tangut-8B v1.0`) EVAL SUMMARY ===")
        print(json.dumps(s8b, ensure_ascii=False, indent=2))
    else:
        print(f"==> [part2_8b_stage5_eval] Already complete at {EVAL_DIR / 'v1_0_8b_summary.json'}")

    final_payload = {
        "gpu": gpu_name,
        "v3_1_4b_summary_ready": (EVAL_DIR / "v3_1_4b_summary.json").exists(),
        "v1_0_8b_summary_ready": (EVAL_DIR / "v1_0_8b_summary.json").exists(),
    }
    write_status("completed", final_payload)
    print("\n================ Vyutpatti-Tangut 4B v3.1 + 8B v1.0 UNIFIED PIPELINE COMPLETE ================")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        write_status("fatal_error", {"traceback": tb})
        raise
