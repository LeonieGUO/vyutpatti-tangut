#!/usr/bin/env python3
"""
Tangut Manuscript VLM OCR LoRA Trainer & CER Evaluator for Google Colab (A100 / H100).

Fine-tunes `Qwen/Qwen2.5-VL-7B-Instruct` (or `Qwen/Qwen2.5-VL-3B-Instruct` for lightweight
Apple Silicon M4 16GB MLX-VLM deployment) on Tangut Khara-Khoto manuscript OCR &
FlagRain OCR proofreading pairs.

Features:
  - Version-resilient transformers 4.x / 5.x compatibility
  - LoRA across language + multimodal projection modules
  - Exact Tangut Character Error Rate (CER), Exact Line Match, and Proofread Error Reduction
  - Merges & saves final Hugging Face weights straight to `Tangut-LLM-Lab/checkpoints/`
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

TANGUT_OR_MASK_RE = re.compile(r"[\U00017000-\U000187FF\U00018D00-\U00018D7F\U00016FE0□]")


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def extract_pred_tangut(output_text: str, task: str) -> str:
    """Extract transcribed/proofread Tangut string (plus □) from model response."""
    text = output_text.strip()
    if task == "ocr_proofread":
        m = re.search(r"校勘正文[:：]\s*(.+?)(?:\n修正紀錄[:：]|$)", text, re.S)
        if m:
            text = m.group(1).strip()
    return "".join(TANGUT_OR_MASK_RE.findall(text))


def compute_ocr_metrics(preds: List[Dict]) -> Dict:
    total_chars = 0
    total_edits = 0
    exact_matches = 0
    by_task: Dict[str, Dict[str, float]] = {}

    for row in preds:
        task = row.get("task", "manuscript_ocr")
        gold = "".join(TANGUT_OR_MASK_RE.findall(row["gold_text"]))
        pred = extract_pred_tangut(row["pred_text"], task)
        edits = levenshtein(gold, pred)
        total_chars += max(1, len(gold))
        total_edits += edits
        em = 1 if gold == pred else 0
        exact_matches += em

        bucket = by_task.setdefault(task, {"chars": 0, "edits": 0, "exact": 0, "n": 0})
        bucket["chars"] += max(1, len(gold))
        bucket["edits"] += edits
        bucket["exact"] += em
        bucket["n"] += 1

    summary = {
        "samples": len(preds),
        "overall_cer": round(total_edits / max(1, total_chars), 4),
        "overall_char_accuracy": round(max(0.0, 1.0 - total_edits / max(1, total_chars)), 4),
        "exact_match_rate": round(exact_matches / max(1, len(preds)), 4),
        "by_task": {},
    }
    for task, b in by_task.items():
        cer = b["edits"] / max(1, b["chars"])
        summary["by_task"][task] = {
            "samples": int(b["n"]),
            "cer": round(cer, 4),
            "char_accuracy": round(max(0.0, 1.0 - cer), 4),
            "exact_match_rate": round(b["exact"] / max(1, b["n"]), 4),
        }
    return summary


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


def load_vlm_model_and_processor(model_id: str, dtype):
    import torch
    from transformers import AutoProcessor

    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLMClass
    except ImportError:
        from transformers import AutoModelForImageTextToText as VLMClass

    sig = inspect.signature(VLMClass.from_pretrained)
    kw = {"device_map": "auto", "trust_remote_code": True}
    if "dtype" in sig.parameters:
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype

    model = VLMClass.from_pretrained(model_id, **kw)
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=128 * 28 * 28,
        max_pixels=768 * 28 * 28,
        trust_remote_code=True,
    )
    return model, processor


def evaluate_vlm(model, processor, valid_rows: List[Dict], max_eval: int = 80) -> Tuple[Dict, List[Dict]]:
    import torch
    from PIL import Image

    model.eval()
    subset = valid_rows[:max_eval]
    results = []
    for row in subset:
        img = Image.open(row["image"]).convert("RGB")
        # Build inference messages (system + user only)
        infer_msgs = row["messages"][:2]
        text_prompt = processor.apply_chat_template(
            infer_msgs, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=[text_prompt], images=[img], return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
            )
        trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
        pred_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        results.append(
            {
                "id": row["id"],
                "task": row["task"],
                "image": row["image"],
                "gold_text": row["gold_text"],
                "pred_text": pred_text,
            }
        )
    return compute_ocr_metrics(results), results


def train_tangut_vlm_ocr(
    base_model: str,
    train_jsonl: Path,
    valid_jsonl: Path,
    out_dir: Path,
    eval_report_path: Path,
    epochs: int = 3,
    lora_r: int = 32,
    lr: float = 1.5e-4,
    batch_size: int = 2,
    grad_accum: int = 8,
    max_eval: int = 60,
) -> Dict:
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainingArguments

    train_rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid_rows = [json.loads(l) for l in valid_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    t0 = time.time()
    status_path = eval_report_path.parent / "vlm_ocr_status.json"
    eval_report_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps({"status": "loading", "base_model": base_model, "train_examples": len(train_rows), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2),
        encoding="utf-8",
    )
    print(f"==> Loading VLM base model: {base_model} ({len(train_rows)} train, {len(valid_rows)} valid)", flush=True)
    model, processor = load_vlm_model_and_processor(base_model, torch.bfloat16)

    # Zero-shot baseline CER before fine-tuning
    print(f"==> Running zero-shot baseline evaluation on {min(max_eval, len(valid_rows))} Tangut manuscript samples...", flush=True)
    base_metrics, _ = evaluate_vlm(model, processor, valid_rows, max_eval=max_eval)
    print("    Zero-shot baseline:", json.dumps(base_metrics, ensure_ascii=False), flush=True)
    status_path.write_text(
        json.dumps({"status": "training", "base_model": base_model, "zero_shot_baseline": base_metrics, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Force right-padding during supervised training so prompt-length masking aligns cleanly from index 0
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "right"

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    class TangutOCRDataset(Dataset):
        def __init__(self, rows: List[Dict]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, i: int) -> Dict:
            return self.rows[i]

    def collate_vlm(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        texts = []
        prompt_texts = []
        images = []
        for item in batch:
            images.append(Image.open(item["image"]).convert("RGB"))
            full_t = processor.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=False)
            prompt_t = processor.apply_chat_template(item["messages"][:2], tokenize=False, add_generation_prompt=True)
            texts.append(full_t)
            prompt_texts.append(prompt_t)

        enc = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask prompt tokens so loss applies strictly to Tangut transcription/proofreading output
        for idx, pt in enumerate(prompt_texts):
            p_enc = processor(text=[pt], images=[images[idx]], return_tensors="pt")
            p_len = p_enc["input_ids"].shape[1]
            labels[idx, :p_len] = -100

        # Mask image special tokens if present
        for tok_name in ("image_token_id", "video_token_id"):
            tid = getattr(processor.tokenizer, tok_name, None)
            if tid is not None:
                labels[labels == tid] = -100

        enc["labels"] = labels
        return enc

    work_dir = Path("/content/tangut_vlm_ocr_work")
    t_args = TrainingArguments(
        **filter_kwargs(
            TrainingArguments,
            {
                "output_dir": str(work_dir),
                "num_train_epochs": epochs,
                "per_device_train_batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "learning_rate": lr,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 20,
                "weight_decay": 0.01,
                "bf16": True,
                "logging_steps": 10,
                "save_strategy": "no",
                "report_to": "none",
                "remove_unused_columns": False,
                "optim": "adamw_torch_fused",
            },
        )
    )

    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=TangutOCRDataset(train_rows),
        data_collator=collate_vlm,
    )
    train_res = trainer.train()

    print("==> Merging LoRA weights and saving to Google Drive...")
    merged = model.merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))

    print(f"==> Running post-training evaluation on {min(max_eval, len(valid_rows))} samples...")
    ft_metrics, ft_samples = evaluate_vlm(merged, processor, valid_rows, max_eval=max_eval)
    print("    Fine-tuned Tangut VLM OCR:", json.dumps(ft_metrics, ensure_ascii=False))

    report = {
        "base_model": base_model,
        "output_dir": str(out_dir),
        "epochs": epochs,
        "lora_r": lora_r,
        "train_examples": len(train_rows),
        "train_loss": round(float(train_res.training_loss), 4),
        "elapsed_seconds": round(time.time() - t0, 1),
        "zero_shot_baseline": base_metrics,
        "fine_tuned": ft_metrics,
        "cer_reduction_abs": round(base_metrics["overall_cer"] - ft_metrics["overall_cer"], 4),
        "sample_predictions": ft_samples[:15],
    }
    eval_report_path.parent.mkdir(parents=True, exist_ok=True)
    eval_report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    status_path.write_text(
        json.dumps(
            {
                "status": "done",
                "base_model": base_model,
                "train_loss": report["train_loss"],
                "zero_shot_baseline": base_metrics,
                "fine_tuned": ft_metrics,
                "cer_reduction_abs": report["cer_reduction_abs"],
                "elapsed_seconds": report["elapsed_seconds"],
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune Tangut Manuscript VLM OCR LoRA on Colab GPU.")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--valid-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--eval-report", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-eval", type=int, default=60)
    args = ap.parse_args()

    rep = train_tangut_vlm_ocr(
        base_model=args.base_model,
        train_jsonl=args.train_jsonl,
        valid_jsonl=args.valid_jsonl,
        out_dir=args.out_dir,
        eval_report_path=args.eval_report,
        epochs=args.epochs,
        lora_r=args.lora_r,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_eval=args.max_eval,
    )
    print(json.dumps({k: v for k, v in rep.items() if k != "sample_predictions"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
