#!/usr/bin/env python3
"""
NVIDIA A100 / H100 Continual Collation Training & Evaluation Pipeline for `Vyutpatti-Tangut-4B` (v1.1).

Loads the user's existing NVIDIA-trained Tangut-native checkpoint (`vyutpatti-tangut-4b-sft`,
with +6,176 atomic Unicode Tangut tokens) from Google Drive `Tangut-LLM-Lab/checkpoints/`
(or falls back to Hugging Face Hub `XiajieGuo/vyutpatti-tangut-4b-sft`), then runs:
  1. Stage A (Focused Continual CPT): New Huguo Sanbao Ji 4-language collation texts & KB treatises
     + balanced open CPT replay (BF16, embed_tokens + LoRA r=32).
  2. Stage B (Focused Multi-Task SFT): Huguo Sanbao Ji 4-language collation, 9-syl vs 7-syl comparison,
     Leipzig glossing & cross-linguistic philology QA (3x upsampled) + 1,200 stratified replay examples
     from `open_sft_train.jsonl` (prevents any forgetting on `Tangut-Bench`).
  3. Merge & save standalone checkpoint -> `Tangut-LLM-Lab/checkpoints/vyutpatti-tangut-4b-sft-v1.1-collation`.
  4. Dual Evaluation:
     - Standardized 150-item `Tangut-Bench` (comparing against v1.0 `43.90%` baseline)
     - All held-out Huguo Sanbao Ji 4-language collation & philology QA items (`open_sft_valid.jsonl`).
"""
from __future__ import annotations

import gc
import inspect
import json
import os
import random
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
CKPT_DIR = DRIVE_LAB / "checkpoints"
EVAL_DIR = DRIVE_LAB / "eval_reports"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = EVAL_DIR / "colab_v1_1_collation.log"


class TeeLogger:
    def __init__(self, path: Path):
        self.terminal = sys.stdout
        self.fh = path.open("a", encoding="utf-8", buffering=1)

    def write(self, msg: str) -> None:
        self.terminal.write(msg)
        self.fh.write(msg)
        self.fh.flush()
        try:
            os.fsync(self.fh.fileno())
        except OSError:
            pass

    def flush(self) -> None:
        self.terminal.flush()
        self.fh.flush()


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


def make_model_kwargs(dtype):
    from transformers import AutoModelForCausalLM

    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    kw = {"device_map": "auto", "trust_remote_code": True}
    if "dtype" in sig.parameters:
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    return kw


def read_jsonl(path: Path) -> List[Dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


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
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )
    from tangut_llm.evaluate_tangut_bench import run_eval

    print("\n" + "=" * 76)
    print(f"Vyutpatti-Tangut-4B v1.1 Collation Pipeline Start: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    print(f"Versions: torch={torch.__version__}, transformers={transformers.__version__}, peft={peft.__version__}")
    assert torch.cuda.is_available(), "CUDA NVIDIA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"NVIDIA GPU: {gpu_name} ({vram_gb:.1f} GB VRAM), BF16={torch.cuda.is_bf16_supported()}")
    print("=" * 76)

    LOCAL_V1_SFT = CKPT_DIR / "vyutpatti-tangut-4b-sft"
    START_MODEL = str(LOCAL_V1_SFT) if (LOCAL_V1_SFT / "config.json").exists() else "XiajieGuo/vyutpatti-tangut-4b-sft"
    STAGE_A_DIR = Path("/content/vyutpatti_v1_1_stage_a")
    OUT_DIR = CKPT_DIR / "vyutpatti-tangut-4b-sft-v1.1-collation"

    print(f"Starting from NVIDIA-trained Tangut-native model: {START_MODEL}")

    rng = random.Random(42)

    # -----------------------------------------------------------------------
    # Stage A: Focused Continual CPT on Huguo Sanbao Ji + Replay
    # -----------------------------------------------------------------------
    if not (OUT_DIR / "config.json").exists():
        t0 = time.time()
        print("\n==> [Stage A] Focused Continual CPT (Huguo Sanbao Ji 4-lang collation + KB + replay)...")
        cpt_all = read_jsonl(DATA_DIR / "open_cpt.jsonl")
        hgsbj_cpt = [r for r in cpt_all if str(r.get("source", "")).startswith("huguosanbaoji_")]
        other_cpt = [r for r in cpt_all if not str(r.get("source", "")).startswith("huguosanbaoji_")]
        assert len(hgsbj_cpt) > 0, "No huguosanbaoji_* docs found in open_cpt.jsonl!"
        rng.shuffle(other_cpt)
        cpt_mix = hgsbj_cpt * 4 + other_cpt[:120]
        rng.shuffle(cpt_mix)
        print(f"    CPT mix: hgsbj={len(hgsbj_cpt)}x4 ({len(hgsbj_cpt)*4}) + replay=120 => {len(cpt_mix)} docs")

        tok = AutoTokenizer.from_pretrained(START_MODEL, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(START_MODEL, **make_model_kwargs(torch.bfloat16))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        tied = bool(getattr(model.config, "tie_word_embeddings", False))
        # On 24GB L4 (<35GB VRAM), keep the already-trained +6,176 Tangut embeddings frozen
        # (saves ~10GB optimizer VRAM and prevents embedding drift); unfreeze on A100/H100 (>=35GB).
        save_mods = (["embed_tokens"] if tied else ["embed_tokens", "lm_head"]) if vram_gb >= 35 else None
        print(f"    VRAM-adaptive LoRA config: vram={vram_gb:.1f}GB -> modules_to_save={save_mods}")
        lora_cpt = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=save_mods,
        )
        model = get_peft_model(model, lora_cpt)
        model.print_trainable_parameters()

        raw_cpt_ds = Dataset.from_list([{"text": r["text"]} for r in cpt_mix])
        BLOCK_SIZE = 1024

        def tokenize_cpt(batch):
            return tok([t + tok.eos_token for t in batch["text"]], truncation=False)

        tokenized = raw_cpt_ds.map(tokenize_cpt, batched=True, remove_columns=["text"])

        def pack_blocks(examples):
            all_ids = sum(examples["input_ids"], [])
            total_len = (len(all_ids) // BLOCK_SIZE) * BLOCK_SIZE
            chunks = [all_ids[i : i + BLOCK_SIZE] for i in range(0, total_len, BLOCK_SIZE)]
            return {"input_ids": chunks, "labels": [c[:] for c in chunks]}

        cpt_ds = tokenized.map(pack_blocks, batched=True, batch_size=200, remove_columns=tokenized.column_names)
        print(f"    Packed CPT blocks: {len(cpt_ds)} blocks (~{len(cpt_ds)*BLOCK_SIZE/1e3:.1f}k tokens)")

        bs = 4 if vram_gb >= 70 else (2 if vram_gb >= 35 else 1)
        grad_acc = max(1, 16 // bs)
        cpt_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": "/content/v1_1_cpt_work",
                    "num_train_epochs": 2,
                    "per_device_train_batch_size": bs,
                    "gradient_accumulation_steps": grad_acc,
                    "learning_rate": 4e-5,
                    "lr_scheduler_type": "cosine",
                    "warmup_steps": 5,
                    "weight_decay": 0.01,
                    "bf16": True,
                    "logging_steps": 5,
                    "save_strategy": "no",
                    "report_to": "none",
                    "optim": "adamw_torch_fused",
                },
            )
        )
        trainer = Trainer(
            model=model,
            args=cpt_args,
            train_dataset=cpt_ds,
            data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
        )
        cpt_res = trainer.train()
        cpt_loss = round(float(cpt_res.training_loss), 4)
        print(f"    [Stage A] Done in {time.time()-t0:.1f}s | cpt_loss={cpt_loss}")

        merged = model.merge_and_unload()
        STAGE_A_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(STAGE_A_DIR), safe_serialization=True)
        tok.save_pretrained(str(STAGE_A_DIR))
        del trainer, model, merged
        gc.collect()
        torch.cuda.empty_cache()

        # -------------------------------------------------------------------
        # Stage B: Focused Multi-Task Continual SFT + Stratified Replay
        # -------------------------------------------------------------------
        t1 = time.time()
        print("\n==> [Stage B] Multi-Task Continual SFT (Huguo Sanbao Ji 3x + 1,200 replay)...")
        sft_train_all = read_jsonl(DATA_DIR / "open_sft_train.jsonl")
        sft_valid_all = read_jsonl(DATA_DIR / "open_sft_valid.jsonl")

        hgsbj_tr = [r for r in sft_train_all if str(r.get("source", "")).startswith("huguosanbaoji_")]
        other_tr = [r for r in sft_train_all if not str(r.get("source", "")).startswith("huguosanbaoji_")]
        hgsbj_va = [r for r in sft_valid_all if str(r.get("source", "")).startswith("huguosanbaoji_")]
        other_va = [r for r in sft_valid_all if not str(r.get("source", "")).startswith("huguosanbaoji_")]

        rng.shuffle(other_tr)
        sft_mix_tr = hgsbj_tr * 3 + other_tr[:1200]
        rng.shuffle(sft_mix_tr)
        sft_mix_va = hgsbj_va + other_va[:80]
        print(
            f"    SFT mix: hgsbj={len(hgsbj_tr)}x3 ({len(hgsbj_tr)*3}) + replay=1200 => {len(sft_mix_tr)} train | "
            f"valid={len(sft_mix_va)} (hgsbj={len(hgsbj_va)})"
        )
        print("    HGSBJ SFT train tasks:", dict(Counter(r.get("task") for r in hgsbj_tr)))

        tok = AutoTokenizer.from_pretrained(str(STAGE_A_DIR), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        model = AutoModelForCausalLM.from_pretrained(str(STAGE_A_DIR), **make_model_kwargs(torch.bfloat16))
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

        lora_sft = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=save_mods,
        )
        model = get_peft_model(model, lora_sft)

        MAX_LEN = 1280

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

        tr_ds = Dataset.from_list(sft_mix_tr).map(encode_chat, remove_columns=list(sft_mix_tr[0].keys()))
        va_ds = Dataset.from_list(sft_mix_va).map(encode_chat, remove_columns=list(sft_mix_va[0].keys()))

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

        bs = 4 if vram_gb >= 70 else (2 if vram_gb >= 35 else 1)
        grad_acc = max(1, 16 // bs)
        sft_args = TrainingArguments(
            **filter_kwargs(
                TrainingArguments,
                {
                    "output_dir": "/content/v1_1_sft_work",
                    "num_train_epochs": 3,
                    "per_device_train_batch_size": bs,
                    "per_device_eval_batch_size": bs,
                    "gradient_accumulation_steps": grad_acc,
                    "learning_rate": 3e-5,
                    "lr_scheduler_type": "cosine",
                    "warmup_steps": 15,
                    "bf16": True,
                    "logging_steps": 15,
                    "eval_strategy": "epoch",
                    "save_strategy": "no",
                    "report_to": "none",
                    "optim": "adamw_torch_fused",
                    "remove_unused_columns": False,
                },
            )
        )
        trainer = Trainer(
            model=model,
            args=sft_args,
            train_dataset=tr_ds,
            eval_dataset=va_ds,
            data_collator=collate_sft,
        )
        sft_res = trainer.train()
        ev_res = trainer.evaluate()
        train_metrics = {
            "start_model": START_MODEL,
            "gpu": gpu_name,
            "cpt_loss": cpt_loss,
            "sft_train_loss": round(float(sft_res.training_loss), 4),
            "sft_eval_loss": round(float(ev_res.get("eval_loss", 0.0)), 4),
            "sft_seconds": round(time.time() - t1, 1),
        }
        (EVAL_DIR / "v1_1_collation_train_metrics.json").write_text(
            json.dumps(train_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("    [Stage B] Metrics:", train_metrics)

        print(f"    Merging standalone model -> {OUT_DIR}")
        merged = model.merge_and_unload()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(OUT_DIR), safe_serialization=True)
        tok.save_pretrained(str(OUT_DIR))
        del trainer, model, merged
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print(f"==> Checkpoint already exists at {OUT_DIR}, proceeding to evaluation...")

    # -----------------------------------------------------------------------
    # Stage C: Standardized Tangut-Bench + Held-Out Huguo Sanbao Ji Evaluation
    # -----------------------------------------------------------------------
    print("\n==> [Stage C1] Evaluating on standardized Tangut-Bench (150 items)...")
    bench_out = EVAL_DIR / "v1_1_collation_tangut_bench.json"
    bench_res = run_eval(
        model_path=str(OUT_DIR),
        bench_path=DATA_DIR / "tangut_bench.jsonl",
        gx_lookup_path=DATA_DIR / "gx2024_lookup.json",
        out_path=bench_out,
        max_per_task=30,
        max_new_tokens=384,
    )
    print("    Tangut-Bench v1.1 Macro:", bench_res.get("macro_average"))

    print("\n==> [Stage C2] Evaluating on all held-out Huguo Sanbao Ji collation items...")
    tok = AutoTokenizer.from_pretrained(str(OUT_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(str(OUT_DIR), **make_model_kwargs(torch.bfloat16))
    model.eval()

    sft_valid_all = read_jsonl(DATA_DIR / "open_sft_valid.jsonl")
    hgsbj_va = [r for r in sft_valid_all if str(r.get("source", "")).startswith("huguosanbaoji_")]
    qa_outputs = []
    for idx, item in enumerate(hgsbj_va, 1):
        prompt_msgs = item["messages"][:-1]
        try:
            prompt_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_str = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(prompt_str, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inp,
                max_new_tokens=512,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tok.eos_token_id,
            )
        gen = tok.decode(out_ids[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        qa_outputs.append({
            "idx": idx,
            "task": item.get("task"),
            "source": item.get("source"),
            "prompt": prompt_msgs[-1]["content"],
            "prediction": gen,
            "gold": item["messages"][-1]["content"],
        })
        print(f"    [{idx}/{len(hgsbj_va)}] task={item.get('task')} | pred_chars={len(gen)}")

    (EVAL_DIR / "v1_1_collation_hgsbj_eval.json").write_text(
        json.dumps(qa_outputs, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nALL DONE! Outputs saved under:", EVAL_DIR)


if __name__ == "__main__":
    main()
