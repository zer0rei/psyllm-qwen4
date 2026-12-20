"""Reusable CBT-Bench evaluator (distortions_test & core_major_test).

Evaluates any Hugging Face causal LM with controlled decoding, separates <think>
content from visible answer text, logs mean token lengths, and computes micro F1,
macro F1, and exact-match accuracy against the exact multi-label CBT-Bench vocab.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

DISTORTION_LABELS = [
    "all-or-nothing thinking",
    "mind reading",
    "fortune-telling",
    "personalization",
    "emotional reasoning",
    "overgeneralization",
    "labeling",
    "should statements",
    "magnification",
    "mental filter",
]
CORE_BELIEF_LABELS = ["helpless", "unlovable", "worthless"]

SYSTEM_PROMPT_UNIFIED = (
    "You are a clinically informed psychotherapy reasoning assistant for research "
    "and educational use. You do not diagnose or replace a licensed professional."
)


def parse_think_and_content(text: str) -> tuple[str, str]:
    m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    if m:
        return m.group(1).strip(), text[m.end():].strip()
    if "</think>" in text:
        think, rest = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), rest.strip()
    if "<think>" in text:
        # Truncated before closing </think>: do not leak reasoning text as final answer.
        return text.split("<think>", 1)[1].strip(), ""
    return "", text.strip()


def extract_labels(visible: str, vocab: list[str]) -> list[str]:
    low = visible.lower()
    # First try strict JSON array parse. If valid JSON parses to [], honor it (no fallback!).
    for m in re.finditer(r"\[[^\]]*\]", low, flags=re.S):
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                return [lbl for lbl in vocab if any(str(x).strip().lower() == lbl for x in arr)]
        except Exception:
            pass
    # Fallback only when no valid JSON array was emitted.
    return [lbl for lbl in vocab if lbl in low]


def build_prompt(task: str, row: dict) -> str:
    situation = (row.get("situation") or "").strip()
    thoughts = (row.get("thoughts") or "").strip()
    if task == "distortions_test":
        labels_str = ", ".join(f'"{x}"' for x in DISTORTION_LABELS)
        return (
            f"Identify ALL cognitive distortions present in the client's thoughts from this exact list:\n"
            f"[{labels_str}]\n\n"
            f"Situation: {situation}\n"
            f"Thoughts: {thoughts}\n\n"
            f"Return ONLY a JSON list of matching distortion names."
        )
    labels_str = ", ".join(f'"{x}"' for x in CORE_BELIEF_LABELS)
    return (
        f"Identify ALL major core belief categories present from this exact list:\n"
        f"[{labels_str}]\n\n"
        f"Situation: {situation}\n"
        f"Thoughts: {thoughts}\n\n"
        f"Return ONLY a JSON list of matching category names."
    )


def eval_task(
    model,
    tokenizer,
    task: str,
    vocab: list[str],
    use_system_prompt: bool,
    enable_thinking: bool,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
    limit: int | None,
) -> dict:
    ds = load_dataset("Psychotherapy-LLM/CBT-Bench", task, split="train")
    rows = list(ds)[:limit] if limit else list(ds)
    gold_key = "distortions" if task == "distortions_test" else "core_belief_major"

    prompts = []
    for r in rows:
        msgs = []
        if use_system_prompt:
            msgs.append({"role": "system", "content": SYSTEM_PROMPT_UNIFIED})
        msgs.append({"role": "user", "content": build_prompt(task, r)})
        try:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(text)

    y_true, y_pred, details = [], [], []
    think_lens, vis_lens = [], []
    t0 = time.time()

    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i:i + batch_size]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        eos_ids = list(dict.fromkeys([
            tok_id for tok_id in [
                tokenizer.eos_token_id,
                tokenizer.convert_tokens_to_ids("<|im_end|>"),
                tokenizer.convert_tokens_to_ids("<|endoftext|>"),
            ] if tok_id is not None and tok_id >= 0
        ]))
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        in_len = enc["input_ids"].shape[1]
        for j, seq in enumerate(out):
            raw = tokenizer.decode(seq[in_len:], skip_special_tokens=True)
            think, vis = parse_think_and_content(raw)
            think_lens.append(len(tokenizer.encode(think, add_special_tokens=False)) if think else 0)
            vis_lens.append(len(tokenizer.encode(vis, add_special_tokens=False)))

            row = rows[i + j]
            gold = row[gold_key]
            gold_set = {str(x).strip().lower() for x in (gold if isinstance(gold, list) else [gold])}
            pred_set = set(extract_labels(vis, vocab))

            y_true.append([1 if lbl in gold_set else 0 for lbl in vocab])
            y_pred.append([1 if lbl in pred_set else 0 for lbl in vocab])
            details.append({
                "id": row.get("id"),
                "gold": sorted(gold_set),
                "pred": sorted(pred_set),
                "think_tokens": think_lens[-1],
                "visible_tokens": vis_lens[-1],
                "visible": vis[:400],
            })

    exact = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {
        "task": task,
        "n": len(rows),
        "exact_match": round(float(exact), 4),
        "micro_f1": round(float(micro_f1), 4),
        "macro_f1": round(float(macro_f1), 4),
        "mean_think_tokens": round(sum(think_lens) / max(1, len(think_lens)), 1),
        "mean_visible_tokens": round(sum(vis_lens) / max(1, len(vis_lens)), 1),
        "elapsed_sec": round(time.time() - t0, 1),
        "predictions": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter dir (unmerged)")
    ap.add_argument("--load-in-4bit", action="store_true", help="Load base model in 4-bit via Unsloth")
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--label", default=None, help="Optional human-readable run label")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--use-system-prompt", action="store_true")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.load_in_4bit:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
            dtype=torch.bfloat16,
            offload_layers="auto",
        )
        tokenizer.padding_side = "left"
        if args.adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        FastLanguageModel.for_inference(model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto", device_map="auto")
        if args.adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    results = {
        "label": args.label or (f"{args.model}+{args.adapter.name}" if args.adapter else args.model),
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "load_in_4bit": args.load_in_4bit,
        "use_system_prompt": args.use_system_prompt,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "tasks": {},
    }
    for task, vocab in [("distortions_test", DISTORTION_LABELS), ("core_major_test", CORE_BELIEF_LABELS)]:
        res = eval_task(
            model, tokenizer, task, vocab, args.use_system_prompt,
            args.enable_thinking, args.max_new_tokens, args.temperature,
            args.batch_size, args.limit,
        )
        print(f"{task}: micro_f1={res['micro_f1']} macro_f1={res['macro_f1']} exact={res['exact_match']} "
              f"think_tok={res['mean_think_tokens']} vis_tok={res['mean_visible_tokens']} time={res['elapsed_sec']}s")
        results["tasks"][task] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
