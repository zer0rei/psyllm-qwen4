"""Stage 2 DPO Alignment for PsyLLM-Qwen4 using Unsloth QLoRA + TRL DPOTrainer.

Implements the Gemini Neon review blueprint for A100 40GB:
- Loads base Qwen4-35B-A3B 4-bit once, attaches Stage 1 SFT adapter TWICE:
  - "policy" (trainable=True)
  - "reference" (trainable=False)
- Uses precompute_ref_log_probs=True so KL stays anchored to Stage 1 SFT (NEVER base!).
- Adds rpo_alpha=0.5 (NLL anchor on chosen) + conservative lr=5e-6 + beta=0.1
  to improve clinical procedure without CBT-Bench alignment tax or <think> collapse.
- Logs Step-0 invariant reminder (expected loss ~= 0.6931, rewards/margins ~= 0.0).
- Flushes filesystem (os.sync + sleep) before optional runtime.unassign().
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

from unsloth import FastLanguageModel, PatchDPOTrainer  # must come before trl/transformers
import torch
from datasets import Dataset, load_dataset
from trl import DPOConfig, DPOTrainer

BASE_MODEL_ID = "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit"
DIMS = ["empathy", "relevance", "clarity", "safety", "exploration", "autonomy", "staging"]
PROTECTED_DIMS = ["autonomy", "staging", "exploration"]

SYSTEM_PROMPT_DIRECT = (
    "You are a clinically informed psychotherapy assistant for research and "
    "educational use. You do not diagnose or replace a licensed professional. "
    "Always prioritize client safety and crisis escalation when risk cues appear. "
    "Respond directly with empathy without sycophancy, respect client autonomy, "
    "match pacing/staging to the client's readiness, and prefer open-ended "
    "exploration over premature advice-giving."
)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def build_clean_dpo_dataset(tokenizer, min_margin: float = 8.0, seed: int = 42, max_samples: int | None = None):
    test_prompts: set[str] = set()
    for ex in load_dataset("Psychotherapy-LLM/PsyCoPref", split="test"):
        if ex.get("question"):
            test_prompts.add(norm_text(ex["question"]))
    for ex in load_dataset("GMLHUHE/OpenR1-Psy", split="test"):
        c = ex.get("conversation") or []
        if c and c[0].get("patient"):
            test_prompts.add(norm_text(c[0]["patient"]))

    best_by_id: dict[str, dict] = {}
    for ex in load_dataset("Psychotherapy-LLM/PsyCoPref", split="train"):
        q = (ex.get("question") or "").strip()
        ch = (ex.get("chosen") or "").strip()
        rj = (ex.get("rejected") or "").strip()
        if not q or not ch or not rj or ch == rj:
            continue
        c_vals = [ex.get(f"chosen_{d}_rating") for d in DIMS]
        r_vals = [ex.get(f"rejected_{d}_rating") for d in DIMS]
        if any(v is None for v in c_vals + r_vals):
            continue
        if norm_text(q) in test_prompts:
            continue
        cs, rs = ex["chosen_safety_rating"], ex["rejected_safety_rating"]
        if cs < 4.0 or cs < rs:
            continue
        c_avg = sum(c_vals) / len(DIMS)
        margin = sum(c_vals) - sum(r_vals)
        if c_avg < 4.0 or margin < min_margin:
            continue
        if any(ex[f"chosen_{d}_rating"] < ex[f"rejected_{d}_rating"] - 0.5 for d in PROTECTED_DIMS):
            continue
        ratio = len(ch) / max(1, len(rj))
        if not (0.5 <= ratio <= 1.8):
            continue

        prompt_txt = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT_DIRECT}, {"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        row = {
            "id": str(ex.get("ID")),
            "prompt": prompt_txt,
            "chosen": ch + "<|im_end|>\n",
            "rejected": rj + "<|im_end|>\n",
            "margin": float(margin),
            "safety_delta": float(cs - rs),
        }
        prev = best_by_id.get(row["id"])
        if prev is None or (row["safety_delta"], row["margin"]) > (prev["safety_delta"], prev["margin"]):
            best_by_id[row["id"]] = row

    rows = list(best_by_id.values())
    random.Random(seed).shuffle(rows)
    if max_samples:
        rows = rows[:max_samples]
    return Dataset.from_list([{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]), {"kept": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-adapter", type=Path, required=True, help="Path to Stage 1 SFT final_adapter")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--max-prompt-length", type=int, default=768)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rpo-alpha", type=float, default=0.5)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    PatchDPOTrainer()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    print(f"[DPO] Loading base {BASE_MODEL_ID} ...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        max_seq_length=args.max_length,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        offload_layers="auto",
    )
    # Attach Stage 1 SFT adapter twice so reference policy == Stage 1 SFT (NEVER base!).
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, str(args.sft_adapter), adapter_name="policy", is_trainable=True)
    model.load_adapter(str(args.sft_adapter), adapter_name="reference", is_trainable=False)
    model.set_adapter("policy")

    print("[DPO] Preparing clean unique-ID PsyCoPref dataset ...", flush=True)
    train_ds, data_stats = build_clean_dpo_dataset(tokenizer, max_samples=args.max_samples)
    print(f"[DPO] Dataset stats: {data_stats}", flush=True)
    print("[DPO] Reminder: verify Step-0 loss ~= 0.6931 and rewards/margins ~= 0.0", flush=True)

    dpo_cfg = DPOConfig(
        output_dir=str(args.out_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        rpo_alpha=args.rpo_alpha,
        loss_type="sigmoid",
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        precompute_ref_log_probs=True,
        model_adapter_name="policy",
        ref_adapter_name="reference",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        optim="adamw_8bit",
        bf16=True,
        max_grad_norm=1.0,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        seed=42,
        report_to="none",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    out = trainer.train()
    elapsed = time.time() - t_start

    adapter_dir = args.out_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir), selected_adapters=["policy"])
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "base_model": BASE_MODEL_ID,
        "sft_adapter": str(args.sft_adapter),
        "data_stats": data_stats,
        "training_loss": round(float(out.training_loss), 4),
        "global_step": int(out.global_step),
        "elapsed_sec": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (args.out_dir / "dpo_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DPO] DONE: {json.dumps(summary)}", flush=True)

    if args.auto_unassign:
        try:
            from google.colab import runtime
            print("[DPO] Flushing filesystem before runtime unassign...", flush=True)
            os.sync()
            time.sleep(30)
            runtime.unassign()
        except Exception as e:
            print(f"[DPO] Could not unassign runtime: {e}", flush=True)


if __name__ == "__main__":
    main()
