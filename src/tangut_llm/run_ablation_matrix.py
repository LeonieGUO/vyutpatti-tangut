#!/usr/bin/env python3
"""
Automated Colab A100/H100 Ablation Matrix Runner for Vyutpatti-Tangut.

Systematically benchmarks model sizes (3B / 4B / 7B), LoRA ranks (16 / 32 / 64),
and data regimes (Gold-only vs Gold + 14B/32B Cloud Teacher Distilled) on
`Tangut-Bench` (zero-leakage held-out test suite).

Outputs:
  - `Tangut-LLM-Lab/eval_reports/ablation_matrix.json`
  - `Tangut-LLM-Lab/eval_reports/ablation_matrix.md` (publication-ready table)
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


@dataclass
class AblationExperiment:
    name: str
    base_model: str
    lora_r: int
    use_distilled: bool
    epochs: int = 2
    lr: float = 1.5e-4


DEFAULT_GRID: List[AblationExperiment] = [
    AblationExperiment("qwen25_3b_r16_gold", "Qwen/Qwen2.5-3B-Instruct", 16, False, epochs=2, lr=1.5e-4),
    AblationExperiment("qwen25_3b_r32_gold", "Qwen/Qwen2.5-3B-Instruct", 32, False, epochs=2, lr=1.5e-4),
    AblationExperiment("qwen25_3b_r32_distill", "Qwen/Qwen2.5-3B-Instruct", 32, True, epochs=2, lr=1.2e-4),
    AblationExperiment("qwen3_4b_r32_distill", "Qwen/Qwen3-4B", 32, True, epochs=2, lr=1.2e-4),
    AblationExperiment("qwen25_7b_r32_distill", "Qwen/Qwen2.5-7B-Instruct", 32, True, epochs=2, lr=1.0e-4),
    AblationExperiment("qwen25_7b_r64_distill", "Qwen/Qwen2.5-7B-Instruct", 64, True, epochs=2, lr=1.0e-4),
]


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
    kw["dtype" if "dtype" in sig.parameters else "torch_dtype"] = dtype
    return kw


def load_sft_rows(gold_path: Path, distill_path: Optional[Path], use_distilled: bool) -> List[Dict]:
    rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if use_distilled and distill_path and distill_path.exists():
        distill_rows = [json.loads(l) for l in distill_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        rows.extend(distill_rows)
    return rows


def render_markdown_table(results: List[Dict]) -> str:
    lines = [
        "# Vyutpatti-Tangut Ablation Matrix (`Tangut-Bench`)",
        "",
        "| Experiment | Base Model | LoRA Rank | Regime | Train Loss | Macro Avg | Leipzig Gloss | Phonology | Cloze | UD Parse | Translation | GPU Time (s) |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda x: x.get("macro_average", 0.0), reverse=True):
        pt = r.get("per_task_mean_score", {})
        regime = "Gold + Distill" if r["use_distilled"] else "Gold Only"
        lines.append(
            f"| `{r['name']}` | `{r['base_model']}` | {r['lora_r']} | {regime} | "
            f"{r.get('train_loss', 0):.4f} | **{r.get('macro_average', 0):.4f}** | "
            f"{pt.get('leipzig_gloss', 0):.4f} | {pt.get('phonology_wenhai', 0):.4f} | "
            f"{pt.get('cloze_restore', 0):.4f} | {pt.get('ud_parse', 0):.4f} | "
            f"{pt.get('translation', 0):.4f} | {r.get('elapsed_seconds', 0):.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_single_experiment(
    exp: AblationExperiment,
    gold_sft_path: Path,
    distill_sft_path: Optional[Path],
    bench_path: Path,
    gx_lookup_path: Path,
    ckpt_root: Path,
    eval_root: Path,
    max_eval_per_task: int = 40,
    max_train_rows: Optional[int] = None,
) -> Dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    from tangut_llm.evaluate_tangut_bench import run_eval

    t0 = time.time()
    out_ckpt = ckpt_root / f"ablation_{exp.name}"
    eval_json = eval_root / f"ablation_{exp.name}_bench.json"

    if eval_json.exists():
        print(f"==> [Skip] {exp.name} already evaluated at {eval_json}")
        cached = json.loads(eval_json.read_text(encoding="utf-8"))
        return {
            **asdict(exp),
            "macro_average": cached.get("macro_average", 0.0),
            "per_task_mean_score": cached.get("per_task_mean_score", {}),
            "train_loss": cached.get("train_loss", 0.0),
            "elapsed_seconds": cached.get("elapsed_seconds", 0.0),
            "checkpoint": str(out_ckpt),
        }

    print("\n" + "=" * 72)
    print(f"==> [Ablation] {exp.name} | model={exp.base_model} | r={exp.lora_r} | distill={exp.use_distilled}")
    print("=" * 72)

    rows = load_sft_rows(gold_sft_path, distill_sft_path, exp.use_distilled)
    if max_train_rows and len(rows) > max_train_rows:
        rows = rows[:max_train_rows]

    tok = AutoTokenizer.from_pretrained(exp.base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(exp.base_model, **make_model_kwargs(torch.bfloat16))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=exp.lora_r,
        lora_alpha=exp.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def format_sample(row: Dict) -> Dict:
        msgs = row["messages"]
        try:
            full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        enc = tok(full_text, truncation=True, max_length=1024)
        p_ids = tok(prompt_text, truncation=True, max_length=1024)["input_ids"]
        labels = enc["input_ids"][:]
        p_len = min(len(p_ids), len(labels))
        labels[:p_len] = [-100] * p_len
        enc["labels"] = labels
        return enc

    ds = Dataset.from_list([format_sample(r) for r in rows])

    def pad_collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        pad_id = tok.pad_token_id
        input_ids, attn, labels = [], [], []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad_n)
            attn.append([1] * len(x["input_ids"]) + [0] * pad_n)
            labels.append(x["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bs = 4 if vram_gb >= 70 else 2
    grad_acc = max(1, 16 // bs)

    t_args = TrainingArguments(
        **filter_kwargs(
            TrainingArguments,
            {
                "output_dir": f"/content/ablation_work_{exp.name}",
                "num_train_epochs": exp.epochs,
                "per_device_train_batch_size": bs,
                "gradient_accumulation_steps": grad_acc,
                "learning_rate": exp.lr,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 20,
                "weight_decay": 0.01,
                "bf16": True,
                "logging_steps": 20,
                "save_strategy": "no",
                "report_to": "none",
                "optim": "adamw_torch_fused",
            },
        )
    )
    trainer = Trainer(model=model, args=t_args, train_dataset=ds, data_collator=pad_collate)
    tr_res = trainer.train()
    train_loss = round(float(tr_res.training_loss), 4)

    merged = model.merge_and_unload()
    out_ckpt.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_ckpt), safe_serialization=True)
    tok.save_pretrained(str(out_ckpt))

    del trainer, model, merged
    gc.collect()
    torch.cuda.empty_cache()

    eval_rep = run_eval(
        str(out_ckpt),
        bench_path=bench_path,
        gx_lookup_path=gx_lookup_path,
        out_path=eval_json,
        max_per_task=max_eval_per_task,
    )
    elapsed = round(time.time() - t0, 1)
    eval_rep["train_loss"] = train_loss
    eval_rep["elapsed_seconds"] = elapsed
    eval_json.write_text(json.dumps(eval_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    gc.collect()
    torch.cuda.empty_cache()

    return {
        **asdict(exp),
        "train_examples": len(rows),
        "train_loss": train_loss,
        "macro_average": eval_rep["macro_average"],
        "per_task_mean_score": eval_rep["per_task_mean_score"],
        "elapsed_seconds": elapsed,
        "checkpoint": str(out_ckpt),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Tangut 3B/4B/7B x LoRA Rank x Distillation Ablation Matrix.")
    ap.add_argument("--gold-sft", type=Path, required=True)
    ap.add_argument("--distill-sft", type=Path, default=None)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--gx-lookup", type=Path, required=True)
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="Optional subset of experiment names to run")
    ap.add_argument("--max-eval-per-task", type=int, default=40)
    ap.add_argument("--max-train-rows", type=int, default=None)
    args = ap.parse_args()

    grid = DEFAULT_GRID
    if args.only:
        wanted = set(args.only)
        grid = [e for e in DEFAULT_GRID if e.name in wanted]

    results: List[Dict] = []
    for exp in grid:
        res = run_single_experiment(
            exp=exp,
            gold_sft_path=args.gold_sft,
            distill_sft_path=args.distill_sft,
            bench_path=args.bench,
            gx_lookup_path=args.gx_lookup,
            ckpt_root=args.ckpt_root,
            eval_root=args.eval_root,
            max_eval_per_task=args.max_eval_per_task,
            max_train_rows=args.max_train_rows,
        )
        results.append(res)
        # Checkpoint incremental summary after each experiment
        (args.eval_root / "ablation_matrix.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (args.eval_root / "ablation_matrix.md").write_text(
            render_markdown_table(results), encoding="utf-8"
        )

    print("\n" + render_markdown_table(results))


if __name__ == "__main__":
    main()
