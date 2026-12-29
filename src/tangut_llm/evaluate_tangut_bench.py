"""
Standardized Evaluator for `Tangut-Bench` (675 held-out items across 5 philological tasks).
Runs on Colab GPU (PyTorch/Transformers) or any Hugging Face checkpoint directory.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from .build_open_corpus import SYSTEM_PROMPT
from .rewards import compute_philological_reward, strip_think


def evaluate_translation(pred: str, meta: Dict) -> float:
    ans, _ = strip_think(pred)
    ref_zh = set(re.findall(r"[\u4e00-\u9fff]", meta.get("text_lzh", "")))
    pred_zh = set(re.findall(r"[\u4e00-\u9fff]", ans))
    zh_f1 = 0.0
    if ref_zh and pred_zh:
        tp = len(ref_zh & pred_zh)
        p, r = tp / len(pred_zh), tp / len(ref_zh)
        zh_f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    ref_en = set(re.findall(r"[a-z]{3,}", meta.get("text_en", "").lower()))
    pred_en = set(re.findall(r"[a-z]{3,}", ans.lower()))
    en_rec = len(ref_en & pred_en) / len(ref_en) if ref_en else 0.0
    return round(0.6 * zh_f1 + 0.4 * en_rec, 4)


def run_eval(
    model_path: str,
    bench_path: Path,
    gx_lookup_path: Path,
    out_path: Path,
    *,
    max_per_task: int = 50,
    max_new_tokens: int = 384,
    enable_thinking: bool = False,
    system_prompt: str = SYSTEM_PROMPT,
    grounder=None,
    post_repair_glb: bool = False,
    batch_size: int = 12,
    max_input_len: int = 2048,
) -> Dict:
    import gc
    import inspect
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gx_map = json.loads(gx_lookup_path.read_text(encoding="utf-8"))
    items = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_task: Dict[str, List[Dict]] = defaultdict(list)
    for it in items:
        if len(by_task[it["task"]]) < max_per_task:
            by_task[it["task"]].append(it)
    eval_items = [it for task_list in by_task.values() for it in task_list]

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
    mkw = {"device_map": {"": 0} if torch.cuda.is_available() else "auto", "trust_remote_code": True}
    if "dtype" in sig.parameters:
        mkw["dtype"] = dt
    else:
        mkw["torch_dtype"] = dt
    if "attn_implementation" in sig.parameters:
        mkw["attn_implementation"] = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(model_path, **mkw)
    model.eval()

    scores_by_task: Dict[str, List[float]] = defaultdict(list)
    samples_by_task: Dict[str, List[Dict]] = defaultdict(list)

    formatted_prompts: List[str] = []
    for it in eval_items:
        user_prompt = it["prompt"]
        if grounder is not None and it["task"] in ("leipzig_gloss", "translation", "ud_parse"):
            fs_k = 2 if it["task"] == "translation" else 0
            card = grounder.build_reference_card(user_prompt, include_fewshot=fs_k)
            if card:
                user_prompt = f"{card}\n\n{user_prompt}"
        msgs = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            prompt = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        formatted_prompts.append(prompt)

    bs = max(1, int(batch_size))
    for start in range(0, len(eval_items), bs):
        chunk_items = eval_items[start : start + bs]
        chunk_prompts = formatted_prompts[start : start + bs]
        inputs = tok(
            chunk_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_len,
        ).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        for row_ids, it in zip(gen, chunk_items):
            comp = tok.decode(row_ids[in_len:], skip_special_tokens=True)
            if post_repair_glb and grounder is not None and it["task"] == "leipzig_gloss":
                ex = it.get("verifier_meta", {}).get("ex", "")
                comp = grounder.verify_and_repair_gloss(comp, ex)["text"]
            if it["task"] == "translation":
                sc = evaluate_translation(comp, it["verifier_meta"])
            else:
                sc = compute_philological_reward(it["task"], comp, it["verifier_meta"], gx_map=gx_map)
            scores_by_task[it["task"]].append(sc)
            if len(samples_by_task[it["task"]]) < 5:
                samples_by_task[it["task"]].append({"id": it["id"], "task": it["task"], "score": sc, "pred": comp[:480]})
        done_n = min(len(eval_items), start + bs)
        if done_n % 24 < bs or done_n == len(eval_items):
            print(f"  Evaluated {done_n}/{len(eval_items)}", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    samples_out = [s for t in sorted(samples_by_task) for s in samples_by_task[t]]
    summary = {
        "model": model_path,
        "grounded": bool(grounder is not None),
        "post_repair_glb": bool(post_repair_glb),
        "evaluated_items": len(eval_items),
        "per_task_mean_score": {
            t: round(sum(v) / max(1, len(v)), 4) for t, v in sorted(scores_by_task.items())
        },
        "macro_average": round(
            sum(sum(v) / max(1, len(v)) for v in scores_by_task.values()) / max(1, len(scores_by_task)),
            4,
        ),
        "sample_outputs": samples_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a Tangut LLM on Tangut-Bench.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--gx-lookup", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-per-task", type=int, default=50)
    args = ap.parse_args()
    rep = run_eval(args.model, args.bench, args.gx_lookup, args.out, max_per_task=args.max_per_task)
    print(json.dumps({k: v for k, v in rep.items() if k != "sample_outputs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
