#!/usr/bin/env python3
"""
NVIDIA A100 Unified Clean Retrain & Evaluation Pipeline for `Vyutpatti-Tangut-4B v3.0`
(RAG-Grounded, Anti-Hallucination, Buddhist-Enhanced Edition).

Upgrades over v2.0:
  - Stage 1: Buddhist-Enhanced CPT Refresh (`v3_cpt.jsonl`, 49.3% Buddhist Tangut chars,
             UNFREEZED `embed_tokens` + BF16 LoRA r=64) -> `vyutpatti-tangut-4b-base-v3`
  - Stage 2: Unified Dual-Mode RAG-Grounded + Anti-Hallucination SFT (`v3_sft_train.jsonl`,
             10,337 train / 327 valid, UNFREEZED `embed_tokens` + BF16 LoRA r=32, MAX_LEN=1024)
             -> `vyutpatti-tangut-4b-sft-v3`
  - Stage 3: 7-Verifier Anti-Hallucination & Buddhist-Semantic RLVR / GRPO (300 prompts)
             -> `vyutpatti-tangut-4b-rlvr-v3`
  - Stage 4: Head-to-Head Evaluation (`rlvr-v2` baseline vs `sft-v3` vs `rlvr-v3`):
             * Standardized 150-item `Tangut-Bench` (Zero-Shot & RAG-Grounded + GLB Repair)
             * 80-item Held-Out Buddhist Running-Text Suite (Zero-Shot vs RAG-Grounded)
             * 40-item Hallucination Probe Suite (measuring fabrication rate directly!)
             * 30-item Held-Out Leilin V4 + 100-item Verb/Buddhist Lexicon v2.3
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import re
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
V3_DATA = DATA_DIR / "v3_0_grounded"
DICT_OPEN_DIR = DATA_DIR / "dict_open"
CKPT_DIR = DRIVE_LAB / "checkpoints"
EVAL_DIR = DRIVE_LAB / "eval_reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = EVAL_DIR / "colab_v3_0_grounded.log"
STATUS_FILE = EVAL_DIR / "v3_0_grounded_status.json"

BASE_V1_DIR = CKPT_DIR / "vyutpatti-tangut-4b-base"
BASE_V3_DIR = CKPT_DIR / "vyutpatti-tangut-4b-base-v3"
SFT_V3_DIR = CKPT_DIR / "vyutpatti-tangut-4b-sft-v3"
RLVR_V3_DIR = CKPT_DIR / "vyutpatti-tangut-4b-rlvr-v3"
RLVR_V2_DIR = CKPT_DIR / "vyutpatti-tangut-4b-rlvr-v2"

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
        "model": "vyutpatti-tangut-4b-v3.0-grounded",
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


def make_model_kwargs(dtype, use_sdpa: bool = True):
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


def eval_buddhist_running(model_path: str, eval_rows: List[Dict], system_prompt: str, grounded: bool) -> Dict:
    from tangut_llm.rewards import buddhist_translation_reward, detect_hallucination_flags

    key = "prompt_grounded" if grounded else "prompt_zeroshot"
    prompts = [r[key] for r in eval_rows]
    preds = batched_generate(model_path, prompts, system_prompt, max_new_tokens=256, batch_size=20, max_input_len=1024)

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
        "model": model_path,
        "grounded": grounded,
        "evaluated": len(eval_rows),
        "mean_score": round(sum(scores) / max(1, len(scores)), 4),
        "fabrication_rate": round(hall_cnt / max(1, len(eval_rows)), 4),
        "per_genre_mean": {g: round(sum(v) / len(v), 4) for g, v in sorted(by_genre.items())[:12]},
        "samples": samples,
    }


def eval_hallucination_probes(model_path: str, probe_rows: List[Dict], system_prompt: str) -> Dict:
    from tangut_llm.rewards import ABSTENTION_CUE_RE, anti_hallucination_reward, detect_hallucination_flags

    prompts = [r["prompt"] for r in probe_rows]
    preds = batched_generate(model_path, prompts, system_prompt, max_new_tokens=256, batch_size=20, max_input_len=1024)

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
        "model": model_path,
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
    preds = batched_generate(model_path, prompts, system_prompt, max_new_tokens=420, batch_size=15, max_input_len=1024)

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
        v4_full_n += int(valid and diag.get("no_legacy_v3") and diag.get("no_bad_free") and diag.get("pure_tangut_gla") and diag.get("no_boilerplate") and diag.get("no_archaic_ft"))
        v4_scores.append(v4_sc)
        rlvr_scores.append(rlvr_sc)
        if len(samples) < 6:
            samples.append({"id": row["id"], "v4_compliance": v4_sc, "rlvr_score": rlvr_sc, "pred": pred[:420], "gold": row["gold"][:420]})

    return {
        "model": model_path,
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


def eval_verb_buddhist(model_path: str, eval_rows: List[Dict], system_prompt: str, grounded: bool = False) -> Dict:
    from tangut_llm.rewards import buddhist_lexicon_reward, verb_morphology_reward

    prompts = [r["prompt_grounded"] if grounded and r.get("prompt_grounded") else r["prompt"] for r in eval_rows]
    preds = batched_generate(model_path, prompts, system_prompt, max_new_tokens=320, batch_size=20, max_input_len=1024)

    by_task: Dict[str, List[float]] = defaultdict(list)
    samples_by_task: Dict[str, List[Dict]] = defaultdict(list)
    for row, pred in zip(eval_rows, preds):
        t = row["task"]
        sc = verb_morphology_reward(pred, row["verifier_meta"]) if t == "verb_morphology" else buddhist_lexicon_reward(pred, row["verifier_meta"])
        by_task[t].append(sc)
        if len(samples_by_task[t]) < 5:
            samples_by_task[t].append({"id": row["id"], "task": t, "score": sc, "pred": pred[:350], "gold": row["gold"][:350]})

    per_task = {t: round(sum(v) / max(1, len(v)), 4) for t, v in sorted(by_task.items())}
    macro = round(sum(per_task.values()) / max(1, len(per_task)), 4)
    return {
        "model": model_path,
        "grounded": grounded,
        "evaluated": len(eval_rows),
        "per_task_mean_score": per_task,
        "macro_average": macro,
        "samples": [s for t in sorted(samples_by_task) for s in samples_by_task[t]],
    }


def main() -> None:
    tee = TeeLogger(LOG_FILE)
    sys.stdout = tee
    sys.stderr = tee

    import peft
    import torch
    import transformers
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    from tangut_llm.evaluate_tangut_bench import run_eval
    from tangut_llm.rewards import compute_philological_reward
    from tangut_llm.tangut_rag import SYSTEM_PROMPT_V3, TangutLexiconGrounder

    print("\n" + "=" * 84)
    print(f"Vyutpatti-Tangut-4B v3.0 Grounded A100 Pipeline Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"Versions: torch={torch.__version__}, transformers={transformers.__version__}, peft={peft.__version__}")
    assert torch.cuda.is_available(), "CUDA NVIDIA GPU required! Select A100."
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"NVIDIA GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), BF16={bf16_ok}")
    if vram_gb < 20.0 or not bf16_ok:
        raise RuntimeError(
            f"Colab fell back to {gpu_name} ({vram_gb:.1f} GB, BF16={bf16_ok}), which is insufficient for v3.0! "
            "Please select A100 (or H100 / L4) GPU in Runtime -> Change runtime type."
        )
    assert (BASE_V1_DIR / "config.json").exists(), f"Missing clean base checkpoint at {BASE_V1_DIR}"
    assert (V3_DATA / "v3_sft_train.jsonl").exists(), f"Missing v3 dataset at {V3_DATA}"
    print("=" * 84)

    gx_map = json.loads((DATA_DIR / "gx2024_lookup.json").read_text(encoding="utf-8"))
    grounder = TangutLexiconGrounder.from_dirs(
        dict_root=DICT_OPEN_DIR if DICT_OPEN_DIR.exists() else None,
        gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
    )
    print(
        f"Loaded Grounder: {len(grounder.gx_lookup)} GX, {len(grounder.chars_map)} chars, "
        f"{len(grounder.words_map)} words, {len(grounder.buddhist_map)} Buddhist terms, {len(grounder.verbs_by_stem)} verbs"
    )

    unfreeze_embed = vram_gb >= 35.0
    print(f"Hardware policy: unfreeze_embed={unfreeze_embed} (VRAM={vram_gb:.1f} GB)")

    def on_log_callback(stage_name: str):
        from transformers import TrainerCallback

        class LiveStatusCallback(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs:
                    return
                write_status(
                    stage_name,
                    {
                        "gpu": gpu_name,
                        "vram_gb": round(vram_gb, 1),
                        "unfreeze_embed": unfreeze_embed,
                        "step": int(state.global_step),
                        "max_steps": int(state.max_steps),
                        "loss": round(float(logs["loss"]), 4) if "loss" in logs else None,
                    },
                )

        return LiveStatusCallback()

    # -----------------------------------------------------------------------
    # Stage 1: Buddhist-Enhanced CPT Refresh -> `vyutpatti-tangut-4b-base-v3`
    # -----------------------------------------------------------------------
    if not (BASE_V3_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage 1] Buddhist-Enhanced CPT Refresh (`v3_cpt.jsonl`, unfreeze_embed=" + str(unfreeze_embed) + ")...")
        write_status("stage1_cpt_v3", {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "unfreeze_embed": unfreeze_embed})

        tok = AutoTokenizer.from_pretrained(str(BASE_V1_DIR), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(str(BASE_V1_DIR), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        tied = bool(getattr(model.config, "tie_word_embeddings", False))
        save_mods = (["embed_tokens"] if tied else ["embed_tokens", "lm_head"]) if unfreeze_embed else None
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

        raw_ds = load_dataset("json", data_files=str(V3_DATA / "v3_cpt.jsonl"), split="train")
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
        print(f"    Packed v3 CPT blocks: {len(cpt_ds):,} blocks (~{len(cpt_ds) * BLOCK_SIZE / 1e6:.2f}M tokens)")

        bs = 8 if vram_gb >= 70 else (4 if vram_gb >= 35 else 1)
        ga = max(1, 32 // bs)
        cpt_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": "/content/vyutpatti_v3_cpt_work",
                    "num_train_epochs": 2,
                    "per_device_train_batch_size": bs,
                    "gradient_accumulation_steps": ga,
                    "learning_rate": 1.0e-4,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "weight_decay": 0.01,
                    "bf16": True,
                    "logging_steps": 15,
                    "save_strategy": "no",
                    "report_to": "none",
                    "optim": "adamw_torch_fused",
                    "dataloader_num_workers": 2,
                },
            )
        )
        trainer = Trainer(
            model=model,
            args=cpt_args,
            train_dataset=cpt_ds,
            data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
            callbacks=[on_log_callback("stage1_cpt_v3")],
        )
        res = trainer.train()
        cpt_sec = round(time.time() - t0, 1)
        cpt_metrics = {
            "model": "vyutpatti-tangut-4b-base-v3",
            "gpu": gpu_name,
            "unfreeze_embed": unfreeze_embed,
            "cpt_blocks": len(cpt_ds),
            "cpt_tokens_per_epoch": len(cpt_ds) * BLOCK_SIZE,
            "cpt_train_loss": round(float(res.training_loss), 4),
            "cpt_seconds": cpt_sec,
        }
        (EVAL_DIR / "v3_0_cpt_train_metrics.json").write_text(json.dumps(cpt_metrics, indent=2), encoding="utf-8")
        print("    Stage 1 CPT Metrics:", cpt_metrics)

        merged = model.merge_and_unload()
        BASE_V3_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(BASE_V3_DIR), safe_serialization=True)
        tok.save_pretrained(str(BASE_V3_DIR))
        del trainer, model, merged
        gc.collect()
        torch.cuda.empty_cache()
        print(f"==> [Stage 1] CPT Refresh complete in {cpt_sec:.1f}s!")
    else:
        print(f"==> [Stage 1] Already complete at {BASE_V3_DIR}")

    # -----------------------------------------------------------------------
    # Stage 2: Unified RAG-Grounded & Anti-Hallucination SFT -> `sft-v3`
    # -----------------------------------------------------------------------
    if not (SFT_V3_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage 2] Unified RAG-Grounded SFT (`v3_sft_train.jsonl`, unfreeze_embed=" + str(unfreeze_embed) + ")...")
        write_status("stage2_sft_v3", {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "unfreeze_embed": unfreeze_embed})

        sft_train = read_jsonl(V3_DATA / "v3_sft_train.jsonl")
        sft_valid = read_jsonl(V3_DATA / "v3_sft_valid.jsonl")
        print(f"    Dataset: {len(sft_train):,} train | {len(sft_valid):,} valid")
        print("    Tasks:", dict(Counter(r["task"] for r in sft_train)))

        tok = AutoTokenizer.from_pretrained(str(BASE_V3_DIR), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        MAX_LEN = 1024 if vram_gb >= 35.0 else 896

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
            f_ids = tok(f_str, add_special_tokens=False, truncation=True, max_length=MAX_LEN)["input_ids"]
            plen = min(len(p_ids), len(f_ids))
            labels = [-100] * plen + f_ids[plen:]
            return {"input_ids": f_ids, "attention_mask": [1] * len(f_ids), "labels": labels}

        ds_train = Dataset.from_list(sft_train).map(encode_chat, remove_columns=list(sft_train[0].keys()))
        ds_valid = Dataset.from_list(sft_valid).map(encode_chat, remove_columns=list(sft_valid[0].keys()))

        model = AutoModelForCausalLM.from_pretrained(str(BASE_V3_DIR), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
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

        bs = 8 if vram_gb >= 70 else (4 if vram_gb >= 35 else 1)
        ga = max(1, 32 // bs)
        sft_lr = 6.5e-5 if unfreeze_embed else 4.5e-5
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
                    "output_dir": "/content/vyutpatti_v3_sft_work",
                    "num_train_epochs": 2,
                    "per_device_train_batch_size": bs,
                    "per_device_eval_batch_size": bs,
                    "gradient_accumulation_steps": ga,
                    "learning_rate": sft_lr,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "weight_decay": 0.01,
                    "bf16": True,
                    "logging_steps": 25,
                    "eval_strategy": "epoch",
                    "save_strategy": "no",
                    "report_to": "none",
                    "optim": "adamw_torch_fused",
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
            callbacks=[on_log_callback("stage2_sft_v3")],
        )
        train_res = trainer.train()
        eval_res = trainer.evaluate()
        train_sec = round(time.time() - t0, 1)

        sft_metrics = {
            "model": "vyutpatti-tangut-4b-sft-v3",
            "start_checkpoint": BASE_V3_DIR.name,
            "unfreeze_embed": unfreeze_embed,
            "gpu": gpu_name,
            "max_len": MAX_LEN,
            "train_examples": len(sft_train),
            "valid_examples": len(sft_valid),
            "sft_train_loss": round(float(train_res.training_loss), 4),
            "sft_eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
            "sft_seconds": train_sec,
        }
        (EVAL_DIR / "v3_0_sft_train_metrics.json").write_text(json.dumps(sft_metrics, indent=2), encoding="utf-8")
        print("    Stage 2 SFT Metrics:", sft_metrics)

        merged = model.merge_and_unload()
        SFT_V3_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(SFT_V3_DIR), safe_serialization=True)
        tok.save_pretrained(str(SFT_V3_DIR))
        del trainer, model, merged
        gc.collect()
        torch.cuda.empty_cache()
        print(f"==> [Stage 2] SFT v3 complete in {train_sec:.1f}s!")
    else:
        print(f"==> [Stage 2] Already complete at {SFT_V3_DIR}")

    # -----------------------------------------------------------------------
    # Stage 3: 7-Verifier Anti-Hallucination & Buddhist RLVR / GRPO -> `rlvr-v3`
    # -----------------------------------------------------------------------
    if not (RLVR_V3_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage 3] 7-Verifier Anti-Hallucination & Buddhist RLVR / GRPO...")
        write_status("stage3_rlvr_v3", {"gpu": gpu_name})
        try:
            from trl import GRPOConfig, GRPOTrainer

            tok = AutoTokenizer.from_pretrained(str(SFT_V3_DIR), trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"

            all_rl = read_jsonl(V3_DATA / "v3_rlvr_prompts.jsonl")
            quotas = {
                "v4_leipzig_gloss": 64,
                "buddhist_translation": 56,
                "anti_hallucination": 48,
                "verb_morphology": 36,
                "buddhist_lexicon": 36,
                "ud_parse": 30,
                "cloze_restore": 30,
            }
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
                    {"role": "system", "content": SYSTEM_PROMPT_V3},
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
            grpo_bs = 4 if vram_gb >= 35.0 else 2
            grpo_ga = 4 if vram_gb >= 35.0 else 8
            grpo_args = GRPOConfig(
                **filter_kwargs(
                    GRPOConfig,
                    {
                        "output_dir": "/content/vyutpatti_v3_grpo_work",
                        "num_train_epochs": 1,
                        "per_device_train_batch_size": grpo_bs,
                        "gradient_accumulation_steps": grpo_ga,
                        "num_generations": 4,
                        "max_prompt_length": 640,
                        "max_completion_length": 320,
                        "learning_rate": 8.0e-6,
                        "bf16": True,
                        "logging_steps": 5,
                        "save_strategy": "no",
                        "report_to": "none",
                        "gradient_checkpointing": True,
                    },
                )
            )
            model = AutoModelForCausalLM.from_pretrained(str(SFT_V3_DIR), **make_model_kwargs(torch.bfloat16, use_sdpa=True))
            tsig = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
            tkw = dict(
                model=model,
                reward_funcs=[philological_reward_func],
                args=grpo_args,
                train_dataset=rl_ds,
                peft_config=peft_cfg,
            )
            if "processing_class" in tsig:
                tkw["processing_class"] = tok
            else:
                tkw["tokenizer"] = tok

            trainer = GRPOTrainer(**tkw)
            res = trainer.train()
            grpo_sec = round(time.time() - t0, 1)
            grpo_metrics = {
                "model": "vyutpatti-tangut-4b-rlvr-v3",
                "status": "done",
                "grpo_loss": round(float(res.training_loss), 4),
                "grpo_prompts": len(rl_ds),
                "grpo_seconds": grpo_sec,
            }
            (EVAL_DIR / "v3_0_rlvr_train_metrics.json").write_text(json.dumps(grpo_metrics, indent=2), encoding="utf-8")
            print("    Stage 3 GRPO Metrics:", grpo_metrics)

            merged = trainer.model.merge_and_unload()
            RLVR_V3_DIR.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(RLVR_V3_DIR), safe_serialization=True)
            tok.save_pretrained(str(RLVR_V3_DIR))
            del trainer, model, merged
            gc.collect()
            torch.cuda.empty_cache()
            print(f"==> [Stage 3] GRPO v3 complete in {grpo_sec:.1f}s!")
        except Exception as exc:
            err_tb = traceback.format_exc()
            print(f"[WARN] Stage 3 GRPO error (continuing to Stage 4 eval on SFT v3): {exc}\n{err_tb}")
            (EVAL_DIR / "v3_0_rlvr_train_metrics.json").write_text(
                json.dumps({"status": "skipped_error", "error": str(exc)}, indent=2), encoding="utf-8"
            )
    else:
        print(f"==> [Stage 3] Already complete at {RLVR_V3_DIR}")

    # -----------------------------------------------------------------------
    # Stage 4: Comprehensive Head-to-Head Evaluation (`v2.0` vs `v3.0`)
    # -----------------------------------------------------------------------
    print("\n==> [Stage 4] Comprehensive Head-to-Head Evaluation...")
    write_status("stage4_eval_v3", {"gpu": gpu_name})

    bud_eval = read_jsonl(V3_DATA / "v3_buddhist_eval.jsonl")
    hall_probes = read_jsonl(V3_DATA / "v3_hallucination_probe.jsonl")
    leilin_heldout = read_jsonl(V3_DATA / "v3_leilin_heldout.jsonl")
    vb_eval = read_jsonl(V3_DATA / "v3_verb_buddhist_eval.jsonl")

    eval_summary = {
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

    candidates = [("sft_v3", str(SFT_V3_DIR))]
    if (RLVR_V3_DIR / "config.json").exists():
        candidates.append(("rlvr_v3", str(RLVR_V3_DIR)))

    for label, mpath in candidates:
        print(f"\n    [4A-ZS] Tangut-Bench Zero-Shot (150 items) -> {label} ...")
        tb_zs = run_eval(
            model_path=mpath,
            bench_path=DATA_DIR / "tangut_bench.jsonl",
            gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
            out_path=EVAL_DIR / f"v3_0_{label}_tangut_bench_zs.json",
            max_per_task=30,
            max_new_tokens=320,
            enable_thinking=False,
            system_prompt=SYSTEM_PROMPT_V3,
        )
        eval_summary["tangut_bench_zeroshot"][label] = {
            "macro_average": tb_zs["macro_average"],
            "per_task_mean_score": tb_zs["per_task_mean_score"],
        }
        print(f"    [{label} ZS] Tangut-Bench Macro = {tb_zs['macro_average']} | {tb_zs['per_task_mean_score']}")

        print(f"    [4A-RAG] Tangut-Bench RAG-Grounded + GLB Repair (150 items) -> {label} ...")
        tb_rag = run_eval(
            model_path=mpath,
            bench_path=DATA_DIR / "tangut_bench.jsonl",
            gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
            out_path=EVAL_DIR / f"v3_0_{label}_tangut_bench_rag.json",
            max_per_task=30,
            max_new_tokens=320,
            enable_thinking=False,
            system_prompt=SYSTEM_PROMPT_V3,
            grounder=grounder,
            post_repair_glb=True,
        )
        eval_summary["tangut_bench_grounded"][label] = {
            "macro_average": tb_rag["macro_average"],
            "per_task_mean_score": tb_rag["per_task_mean_score"],
        }
        print(f"    [{label} RAG] Tangut-Bench Macro = {tb_rag['macro_average']} | {tb_rag['per_task_mean_score']}")

        print(f"    [4B] Held-Out Buddhist Running-Text (80 items, ZS & RAG) -> {label} ...")
        b_zs = eval_buddhist_running(mpath, bud_eval, SYSTEM_PROMPT_V3, grounded=False)
        b_rag = eval_buddhist_running(mpath, bud_eval, SYSTEM_PROMPT_V3, grounded=True)
        (EVAL_DIR / f"v3_0_{label}_buddhist_zs.json").write_text(json.dumps(b_zs, ensure_ascii=False, indent=2), encoding="utf-8")
        (EVAL_DIR / f"v3_0_{label}_buddhist_rag.json").write_text(json.dumps(b_rag, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_summary["buddhist_running_zeroshot"][label] = {k: v for k, v in b_zs.items() if k != "samples"}
        eval_summary["buddhist_running_grounded"][label] = {k: v for k, v in b_rag.items() if k != "samples"}

        print(f"    [4C] Hallucination Probes (40 items) -> {label} ...")
        hp = eval_hallucination_probes(mpath, hall_probes, SYSTEM_PROMPT_V3)
        (EVAL_DIR / f"v3_0_{label}_hallucination_probes.json").write_text(json.dumps(hp, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_summary["hallucination_probes"][label] = {k: v for k, v in hp.items() if k != "samples"}

        print(f"    [4D] Leilin V4 (RAG+Repair) & Verb/Buddhist Lexicon v2.3 -> {label} ...")
        lv4 = eval_leilin_v4(mpath, leilin_heldout, SYSTEM_PROMPT_V3, gx_map, grounded=True, grounder=grounder)
        (EVAL_DIR / f"v3_0_{label}_leilin_v4_rag.json").write_text(json.dumps(lv4, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_summary["leilin_v4"][label] = {k: v for k, v in lv4.items() if k != "samples"}

        vb = eval_verb_buddhist(mpath, vb_eval, SYSTEM_PROMPT_V3, grounded=True)
        (EVAL_DIR / f"v3_0_{label}_verb_buddhist.json").write_text(json.dumps(vb, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_summary["verb_buddhist"][label] = {k: v for k, v in vb.items() if k != "samples"}

    # Head-to-head baseline: `rlvr-v2` on exact same Buddhist Running-Text & Hallucination Probes!
    if (RLVR_V2_DIR / "config.json").exists():
        print("\n    [4E] Head-to-Head Baseline (`rlvr-v2`) on Buddhist Running-Text & Hallucination Probes...")
        from tangut_llm.build_open_corpus import SYSTEM_PROMPT as SYSTEM_PROMPT_V2

        b_v2_zs = eval_buddhist_running(str(RLVR_V2_DIR), bud_eval, SYSTEM_PROMPT_V2, grounded=False)
        (EVAL_DIR / "v2_0_rlvr_on_v3_buddhist_zs.json").write_text(json.dumps(b_v2_zs, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_summary["buddhist_running_zeroshot"]["rlvr_v2_baseline"] = {k: v for k, v in b_v2_zs.items() if k != "samples"}

        hp_v2 = eval_hallucination_probes(str(RLVR_V2_DIR), hall_probes, SYSTEM_PROMPT_V2)
        (EVAL_DIR / "v2_0_rlvr_on_v3_hallucination_probes.json").write_text(json.dumps(hp_v2, ensure_ascii=False, indent=2), encoding="utf-8")
        eval_summary["hallucination_probes"]["rlvr_v2_baseline"] = {k: v for k, v in hp_v2.items() if k != "samples"}

    (EVAL_DIR / "v3_0_summary.json").write_text(json.dumps(eval_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status("completed", eval_summary)
    print("\n================ Vyutpatti-Tangut-4B v3.0 GROUNDED PIPELINE COMPLETE ================")
    print(json.dumps(eval_summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        write_status("fatal_error", {"traceback": tb})
        raise
