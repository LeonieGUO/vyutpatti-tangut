#!/usr/bin/env python3
"""
Version-resilient end-to-end training & evaluation pipeline for Google Colab (A100 / H100).
Automatically detects `transformers` / `peft` / `trl` API signatures (supports transformers 4.x & 5.x),
tees all logs live to `Tangut-LLM-Lab/eval_reports/colab_run.log`, and runs:
  Stage 1: Tokenizer expansion (+6,176 native Tangut tokens) + semantic init (skips if done)
  Stage 2: Open-Safe CPT -> `vyutpatti-tangut-4b-base`
  Stage 3: Multi-Task Philological SFT (7 tasks) -> `vyutpatti-tangut-4b-sft`
  Stage 4: Philological RLVR / GRPO (4 deterministic verifiers) -> `vyutpatti-tangut-4b-rlvr`
  Stage 5: Standardized Tangut-Bench evaluation -> `eval_reports/tangut_bench_comparison.json`
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

CANDIDATES = [
    Path("/content/drive/MyDrive/Tangut-LLM-Lab"),
    Path("/content/drive/My Drive/Tangut-LLM-Lab"),
]
DRIVE_LAB = next((p for p in CANDIDATES if p.exists()), None)
if DRIVE_LAB is None:
    raise RuntimeError("Tangut-LLM-Lab not found on /content/drive/MyDrive!")

sys.path.insert(0, str(DRIVE_LAB / "src"))

DATA_DIR = DRIVE_LAB / "data"
CKPT_DIR = DRIVE_LAB / "checkpoints"
EVAL_DIR = DRIVE_LAB / "eval_reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = EVAL_DIR / "colab_run.log"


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


def filter_kwargs(cls, kwargs: dict) -> dict:
    """Filter kwargs safely to match the installed class __init__ signature (transformers 4.x / 5.x)."""
    sig = inspect.signature(cls.__init__)
    valid = set(sig.parameters.keys())
    out = {}
    for k, v in kwargs.items():
        if k in valid:
            out[k] = v
        elif k == "eval_strategy" and "evaluation_strategy" in valid:
            out["evaluation_strategy"] = v
        elif k == "warmup_ratio" and "warmup_steps" in valid and "warmup_steps" not in kwargs:
            # transformers 5.x accepts float warmup_steps (fraction) or integer steps
            out["warmup_steps"] = 20
    return out


def make_model_kwargs(dtype):
    import transformers
    from transformers import AutoModelForCausalLM

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    kw = {"device_map": "auto", "trust_remote_code": True}
    # transformers 5.x prefers `dtype=`, 4.x uses `torch_dtype=`
    if "dtype" in sig.parameters:
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    return kw


def write_status(stage: str, detail: dict) -> None:
    status_path = EVAL_DIR / "pipeline_status.json"
    prev = {}
    if status_path.exists():
        try:
            prev = json.loads(status_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    prev["current_stage"] = stage
    prev["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    prev[stage] = detail
    status_path.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    tee = TeeLogger(LOG_FILE)
    sys.stdout = tee
    sys.stderr = tee

    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset, load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    from tangut_llm.build_open_corpus import SYSTEM_PROMPT
    from tangut_llm.evaluate_tangut_bench import run_eval
    from tangut_llm.rewards import compute_philological_reward
    from tangut_llm.tokenizer_expand import expand_tokenizer_and_model

    print("\n" + "=" * 72)
    print(f"Vyutpatti-Tangut-4B Pipeline Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"Versions: torch={torch.__version__}, transformers={transformers.__version__}, peft={peft.__version__}, trl={trl.__version__}")
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), BF16={torch.cuda.is_bf16_supported()}")
    print("=" * 72)

    BASE_MODEL = "Qwen/Qwen3-4B"
    MODEL_SLUG = "vyutpatti-tangut-4b"
    STAGE1_DIR = CKPT_DIR / f"{MODEL_SLUG}-stage1-expanded"
    STAGE2_DIR = CKPT_DIR / f"{MODEL_SLUG}-base"
    STAGE3_DIR = CKPT_DIR / f"{MODEL_SLUG}-sft"
    STAGE4_DIR = CKPT_DIR / f"{MODEL_SLUG}-rlvr"

    # -----------------------------------------------------------------------
    # Stage 1: Tokenizer Expansion + Semantic Init
    # -----------------------------------------------------------------------
    if not (STAGE1_DIR / "config.json").exists():
        t0 = time.time()
        print("==> [Stage 1] Expanding tokenizer & initializing +6,176 Tangut embeddings...")
        rep = expand_tokenizer_and_model(
            base_model_id=BASE_MODEL,
            vocab_map_path=DATA_DIR / "tangut_vocab_init_map.json",
            out_dir=STAGE1_DIR,
            tokenizer_only=False,
            torch_dtype="bfloat16",
        )
        write_status("stage1", {"done": True, "seconds": round(time.time() - t0, 1), **rep})
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(f"==> [Stage 1] Already complete at {STAGE1_DIR}")
        if (STAGE1_DIR / "tangut_expansion_report.json").exists():
            rep = json.loads((STAGE1_DIR / "tangut_expansion_report.json").read_text(encoding="utf-8"))
            write_status("stage1", {"done": True, **rep})

    # -----------------------------------------------------------------------
    # Stage 2: Open-Safe Continual Pretraining (CPT) -> `vyutpatti-tangut-4b-base`
    # -----------------------------------------------------------------------
    if not (STAGE2_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage 2] Open-Safe Continual Pretraining (CPT)...")
        write_status("stage2_cpt", {"status": "running"})
        tok = AutoTokenizer.from_pretrained(str(STAGE1_DIR), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(str(STAGE1_DIR), **make_model_kwargs(torch.bfloat16))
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

        raw_ds = load_dataset("json", data_files=str(DATA_DIR / "open_cpt.jsonl"), split="train")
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
        print(f"    Packed CPT blocks: {len(cpt_ds):,} blocks (~{len(cpt_ds)*BLOCK_SIZE/1e6:.2f}M tokens)")

        bs = 8 if vram_gb >= 70 else 2
        grad_acc = max(1, 32 // bs)
        cpt_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": "/content/cpt_work",
                    "num_train_epochs": 3,
                    "per_device_train_batch_size": bs,
                    "gradient_accumulation_steps": grad_acc,
                    "learning_rate": 1.5e-4,
                    "lr_scheduler_type": "cosine",
                    "warmup_steps": 15,
                    "weight_decay": 0.01,
                    "bf16": True,
                    "logging_steps": 10,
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
        )
        res = trainer.train()
        cpt_metrics = {
            "status": "done",
            "cpt_train_loss": round(float(res.training_loss), 4),
            "cpt_blocks": len(cpt_ds),
            "cpt_tokens_per_epoch": len(cpt_ds) * BLOCK_SIZE,
            "cpt_seconds": round(time.time() - t0, 1),
        }
        (EVAL_DIR / "stage2_cpt_metrics.json").write_text(json.dumps(cpt_metrics, indent=2), encoding="utf-8")
        write_status("stage2_cpt", cpt_metrics)
        print("    CPT Metrics:", cpt_metrics)

        print(f"    Merging CPT weights into standalone base model: {STAGE2_DIR}")
        merged = model.merge_and_unload()
        STAGE2_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(STAGE2_DIR), safe_serialization=True)
        tok.save_pretrained(str(STAGE2_DIR))
        del trainer, model, merged
        gc.collect()
        torch.cuda.empty_cache()
        print(f"==> [Stage 2] Complete in {time.time() - t0:.1f}s!")
    else:
        print(f"==> [Stage 2] Already complete at {STAGE2_DIR}")

    # -----------------------------------------------------------------------
    # Stage 3: Multi-Task Philological SFT -> `vyutpatti-tangut-4b-sft`
    # -----------------------------------------------------------------------
    if not (STAGE3_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage 3] Multi-Task Philological SFT (13,756 examples across 7 tasks)...")
        write_status("stage3_sft", {"status": "running"})
        tok = AutoTokenizer.from_pretrained(str(STAGE2_DIR), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(str(STAGE2_DIR), **make_model_kwargs(torch.bfloat16))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        tied = bool(getattr(model.config, "tie_word_embeddings", False))
        save_mods = ["embed_tokens"] if tied else ["embed_tokens", "lm_head"]
        peft_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=save_mods,
        )
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()

        MAX_LEN = 896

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

        train_raw = load_dataset("json", data_files=str(DATA_DIR / "open_sft_train.jsonl"), split="train")
        valid_raw = load_dataset("json", data_files=str(DATA_DIR / "open_sft_valid.jsonl"), split="train")
        train_ds = train_raw.map(encode_chat, remove_columns=train_raw.column_names)
        valid_ds = valid_raw.map(encode_chat, remove_columns=valid_raw.column_names)
        print(f"    Encoded SFT: train={len(train_ds):,}, valid={len(valid_ds):,}")

        def collate_sft(features):
            max_l = max(len(f["input_ids"]) for f in features)
            max_l = ((max_l + 7) // 8) * 8
            pad_id = tok.pad_token_id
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

        bs = 8 if vram_gb >= 70 else 2
        grad_acc = max(1, 32 // bs)
        sft_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": "/content/sft_work",
                    "num_train_epochs": 2,
                    "per_device_train_batch_size": bs,
                    "per_device_eval_batch_size": bs,
                    "gradient_accumulation_steps": grad_acc,
                    "learning_rate": 8e-5,
                    "lr_scheduler_type": "cosine",
                    "warmup_steps": 40,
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
            args=sft_args,
            train_dataset=train_ds,
            eval_dataset=valid_ds,
            data_collator=collate_sft,
        )
        train_res = trainer.train()
        eval_res = trainer.evaluate()
        sft_metrics = {
            "status": "done",
            "sft_train_loss": round(float(train_res.training_loss), 4),
            "sft_eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
            "sft_seconds": round(time.time() - t0, 1),
        }
        (EVAL_DIR / "stage3_sft_metrics.json").write_text(json.dumps(sft_metrics, indent=2), encoding="utf-8")
        write_status("stage3_sft", sft_metrics)
        print("    SFT Metrics:", sft_metrics)

        print(f"    Merging SFT weights into {STAGE3_DIR}...")
        merged = model.merge_and_unload()
        STAGE3_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(STAGE3_DIR), safe_serialization=True)
        tok.save_pretrained(str(STAGE3_DIR))
        del trainer, model, merged
        gc.collect()
        torch.cuda.empty_cache()
        print(f"==> [Stage 3] Complete in {time.time() - t0:.1f}s!")
    else:
        print(f"==> [Stage 3] Already complete at {STAGE3_DIR}")

    # -----------------------------------------------------------------------
    # Stage 4: Philological RLVR / GRPO -> `vyutpatti-tangut-4b-rlvr`
    # -----------------------------------------------------------------------
    if not (STAGE4_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage 4] Philological RLVR / GRPO (balanced 320 verifiable prompts)...")
        write_status("stage4_grpo", {"status": "running"})
        try:
            from trl import GRPOConfig, GRPOTrainer

            gx_map = json.loads((DATA_DIR / "gx2024_lookup.json").read_text(encoding="utf-8"))
            tok = AutoTokenizer.from_pretrained(str(STAGE3_DIR), trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"

            all_rl = [
                json.loads(ln)
                for ln in (DATA_DIR / "open_rlvr_prompts.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            buckets = defaultdict(list)
            for row in all_rl:
                if len(buckets[row["task"]]) < 80:
                    buckets[row["task"]].append(row)
            selected = [r for rows in buckets.values() for r in rows]
            print("    GRPO prompts:", {k: len(v) for k, v in buckets.items()}, "total:", len(selected))

            records = []
            for ex in selected:
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": ex["prompt"]},
                ]
                try:
                    p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    p_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                records.append({
                    "prompt": p_text,
                    "task_type": ex["task"],
                    "verifier_meta_json": json.dumps(ex["verifier_meta"], ensure_ascii=False),
                })
            rl_ds = Dataset.from_list(records).shuffle(seed=42)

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
                        "output_dir": "/content/grpo_work",
                        "num_train_epochs": 1,
                        "per_device_train_batch_size": 4,
                        "gradient_accumulation_steps": 4,
                        "num_generations": 4,
                        "max_prompt_length": 384,
                        "max_completion_length": 256,
                        "learning_rate": 1.2e-5,
                        "bf16": True,
                        "logging_steps": 5,
                        "save_strategy": "no",
                        "report_to": "none",
                        "gradient_checkpointing": True,
                    },
                )
            )
            model = AutoModelForCausalLM.from_pretrained(str(STAGE3_DIR), **make_model_kwargs(torch.bfloat16))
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
            grpo_metrics = {
                "status": "done",
                "grpo_loss": round(float(res.training_loss), 4),
                "grpo_prompts": len(rl_ds),
                "grpo_seconds": round(time.time() - t0, 1),
            }
            (EVAL_DIR / "stage4_grpo_metrics.json").write_text(json.dumps(grpo_metrics, indent=2), encoding="utf-8")
            write_status("stage4_grpo", grpo_metrics)
            print("    GRPO Metrics:", grpo_metrics)

            merged = trainer.model.merge_and_unload()
            STAGE4_DIR.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(str(STAGE4_DIR), safe_serialization=True)
            tok.save_pretrained(str(STAGE4_DIR))
            del trainer, model, merged
            gc.collect()
            torch.cuda.empty_cache()
            print(f"==> [Stage 4] Complete in {time.time() - t0:.1f}s!")
        except Exception as exc:
            err_msg = traceback.format_exc()
            print(f"[WARN] Stage 4 GRPO encountered error (continuing to Stage 5 eval on SFT): {exc}\n{err_msg}")
            write_status("stage4_grpo", {"status": "skipped_error", "error": str(exc)})
    else:
        print(f"==> [Stage 4] Already complete at {STAGE4_DIR}")

    # -----------------------------------------------------------------------
    # Stage 5: Standardized Tangut-Bench Evaluation
    # -----------------------------------------------------------------------
    print("\n==> [Stage 5] Evaluating Stock Base vs Stage 3 SFT vs Stage 4 RLVR on Tangut-Bench...")
    write_status("stage5_eval", {"status": "running"})
    results = {
        "base_model": BASE_MODEL,
        "model_slug": MODEL_SLUG,
        "gpu": gpu_name,
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    models_to_eval = [
        ("stock_base", BASE_MODEL),
        ("stage3_sft", str(STAGE3_DIR)),
    ]
    if (STAGE4_DIR / "config.json").exists():
        models_to_eval.append(("stage4_rlvr", str(STAGE4_DIR)))

    for label, mpath in models_to_eval:
        t0 = time.time()
        print(f"    Evaluating [{label}] ({mpath})...")
        rep = run_eval(
            model_path=mpath,
            bench_path=DATA_DIR / "tangut_bench.jsonl",
            gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
            out_path=EVAL_DIR / f"{label}_tangut_bench.json",
            max_per_task=30,
            max_new_tokens=320,
            enable_thinking=False,
        )
        results[label] = {
            "evaluated_items": rep["evaluated_items"],
            "per_task_mean_score": rep["per_task_mean_score"],
            "macro_average": rep["macro_average"],
            "eval_seconds": round(time.time() - t0, 1),
        }
        print(f"    [{label}] Macro Average = {rep['macro_average']} | Per-task = {rep['per_task_mean_score']}")
        gc.collect()
        torch.cuda.empty_cache()

    comp_path = EVAL_DIR / "tangut_bench_comparison.json"
    comp_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status("stage5_eval", {"status": "done", "comparison_file": str(comp_path)})
    print("\n================ ALL 5 STAGES COMPLETE ================")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        print(tb)
        write_status("fatal_error", {"traceback": tb})
        raise
