"""Reusable CBT-Bench evaluator (distortions_test & core_major_test).

Evaluates any Hugging Face causal LM or unmerged PEFT LoRA adapter (e.g. Qwen4 4-bit
via Unsloth) with controlled decoding, safe <think> separation (handles prompt-ended
`<think>` and `skip_special_tokens=False`), exact chat-template alignment with Stage 1
SFT / Stage 2 DPO, and micro F1 / macro F1 / exact-match scoring.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from datasets import load_dataset
from sklearn.metrics import f1_score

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


def strip_control_tokens(text: str, tokenizer) -> str:
    for tok in ["<|im_end|>", "<|endoftext|>", "<|im_start|>", tokenizer.pad_token, tokenizer.eos_token]:
        if tok and tok not in ("<think>", "</think>"):
            text = text.replace(tok, "")
    return text.strip()


def parse_think_and_content(text: str) -> tuple[str, str, bool]:
    """Return (think_text, visible_text, truncated_unclosed_think)."""
    m = re.search(r"<think>(.*?)</think>", text, flags=re.S)
    if m:
        return m.group(1).strip(), text[m.end():].strip(), False
    if "</think>" in text:
        think, rest = text.split("</think>", 1)
        return think.replace("<think>", "").strip(), rest.strip(), False
    if "<think>" in text:
        # Truncated before closing </think>: do not leak reasoning text as final answer.
        return text.split("<think>", 1)[1].strip(), "", True
    return "", text.strip(), False


def extract_labels(visible: str, vocab: list[str]) -> list[str]:
    low = visible.lower()
    # Prefer the LAST valid JSON list of strings (ignores e.g. `[1]` citations or empty noise).
    last_string_list = None
    last_any_list = None
    for m in re.finditer(r"\[[^\]]*\]", low, flags=re.S):
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                last_any_list = arr
                if arr and all(isinstance(x, str) for x in arr):
                    last_string_list = arr
        except Exception:
            pass
    chosen = last_string_list if last_string_list is not None else last_any_list
    if chosen is not None:
        return [lbl for lbl in vocab if any(str(x).strip().lower() == lbl for x in chosen)]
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


def build_chat_prompt(tokenizer, msgs: list[dict], enable_thinking: bool, direct_template_mode: str) -> str:
    if enable_thinking:
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if direct_template_mode == "sft_empty_think":
        # Match Stage 1 SFT & Stage 2 DPO direct rendering byte-for-byte.
        base = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return base + "</think>" if base.rstrip().endswith("<think>") else base
    try:
        return tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def collect_eos_ids(model, tokenizer) -> list[int]:
    tok = getattr(tokenizer, "tokenizer", tokenizer)
    raw_ids = []
    for src in [
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("<|endoftext|>"),
    ]:
        if isinstance(src, (list, tuple)):
            raw_ids.extend(src)
        elif src is not None:
            raw_ids.append(src)
    unk = getattr(tok, "unk_token_id", None)
    return list(dict.fromkeys([i for i in raw_ids if isinstance(i, int) and i >= 0 and i != unk]))


def eval_task(
    model,
    tokenizer,
    task: str,
    vocab: list[str],
    use_system_prompt: bool,
    enable_thinking: bool,
    direct_template_mode: str,
    max_seq_length: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
    limit: int | None,
) -> dict:
    import torch

    ds = load_dataset("Psychotherapy-LLM/CBT-Bench", task, split="train")
    rows = list(ds)[:limit] if limit else list(ds)
    gold_key = "distortions" if task == "distortions_test" else "core_belief_major"

    prompts = []
    for r in rows:
        msgs = []
        if use_system_prompt:
            msgs.append({"role": "system", "content": SYSTEM_PROMPT_UNIFIED})
        msgs.append({"role": "user", "content": build_prompt(task, r)})
        prompts.append(build_chat_prompt(tokenizer, msgs, enable_thinking, direct_template_mode))

    eos_ids = collect_eos_ids(model, tokenizer)
    y_true, y_pred, details = [], [], []
    think_lens, vis_lens = [], []
    truncated_count = 0
    t0 = time.time()

    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i:i + batch_size]
        enc = tokenizer(
            batch_p,
            return_tensors="pt",
            padding=True,
            truncation=True,
            add_special_tokens=False,
            max_length=max_seq_length,
        ).to(model.device)
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
        )
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            gen_kwargs.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        in_len = enc["input_ids"].shape[1]
        for j, seq in enumerate(out):
            raw = tokenizer.decode(seq[in_len:], skip_special_tokens=False)
            raw = strip_control_tokens(raw, tokenizer)
            if batch_p[j].rstrip().endswith("<think>") and not raw.lstrip().startswith("<think>"):
                raw = "<think>" + raw
            think, vis, is_trunc = parse_think_and_content(raw)
            if is_trunc:
                truncated_count += 1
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
                "truncated_think": is_trunc,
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
        "truncated_count": truncated_count,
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
    ap.add_argument(
        "--direct-template-mode",
        choices=["sft_empty_think", "native_off"],
        default="sft_empty_think",
    )
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.load_in_4bit:
        # Unsloth MUST be imported before transformers/peft/torch!
        from unsloth import FastLanguageModel
        import torch

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
            dtype=torch.bfloat16,
            offload_layers="auto",
        )
        # Qwen4 returns a VL processor wrapper; unwrap to the underlying text tokenizer.
        if hasattr(tokenizer, "tokenizer"):
            tokenizer = tokenizer.tokenizer
        tokenizer.padding_side = "left"
        if args.adapter is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=False)
        FastLanguageModel.for_inference(model)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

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
        "direct_template_mode": args.direct_template_mode,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "tasks": {},
    }
    for task, vocab in [("distortions_test", DISTORTION_LABELS), ("core_major_test", CORE_BELIEF_LABELS)]:
        res = eval_task(
            model,
            tokenizer,
            task,
            vocab,
            args.use_system_prompt,
            args.enable_thinking,
            args.direct_template_mode,
            args.max_seq_length,
            args.max_new_tokens,
            args.temperature,
            args.batch_size,
            args.limit,
        )
        print(
            f"{task}: micro_f1={res['micro_f1']} macro_f1={res['macro_f1']} exact={res['exact_match']} "
            f"think_tok={res['mean_think_tokens']} vis_tok={res['mean_visible_tokens']} "
            f"trunc={res['truncated_count']} time={res['elapsed_sec']}s",
            flush=True,
        )
        results["tasks"][task] = res

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
