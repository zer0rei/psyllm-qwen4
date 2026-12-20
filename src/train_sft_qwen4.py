"""Stage 1 SFT for PsyLLM-Qwen4 using Unsloth QLoRA on Qwen4-35B-A3B.

Designed to run detached in Colab (nohup python train_sft_qwen4.py ... > train.log 2>&1 &)
so MCP tool calls never block or time out.

Fixes baked in:
- Requires transformers >= 5.26.0 (verified with 5.27.1).
- Uses native Qwen4 chat_template via `reasoning_content` (no double <think> tags).
- Dual-mode prompts: SYSTEM_PROMPT_THINK (OpenR1-Psy) vs SYSTEM_PROMPT_DIRECT (AnnoMI high).
- Exact normalized deduplication against OpenR1-Psy test & PsyCoPref test splits.
- Periodic checkpointing + optional --resume and --auto-unassign to avoid idle CCU burn.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

from unsloth import FastLanguageModel  # must be imported before trl/transformers/peft
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from trl import SFTConfig, SFTTrainer

MODEL_ID = "unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit"
ANNOMI_URL = "https://raw.githubusercontent.com/uccollab/AnnoMI/main/AnnoMI-full.csv"

SYSTEM_PROMPT_THINK = (
    "You are a clinically informed psychotherapy reasoning assistant for research "
    "and educational use. You do not diagnose or replace a licensed professional. "
    "Always prioritize client safety and crisis escalation when risk cues appear. "
    "Before responding, reason carefully inside <think>...</think> about the "
    "client's context, emotions, potential cognitive patterns, safety screening, "
    "appropriate therapeutic framework (e.g., CBT, ACT, MI, psychodynamic), and "
    "pacing/staging. Respond with empathy without sycophancy, respect client "
    "autonomy, and prefer open-ended exploration over premature advice-giving."
)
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


def build_dual_mode_sft(tokenizer, seed: int = 42, max_samples: int | None = None) -> tuple[Dataset, dict]:
    test_prompts: set[str] = set()
    for ex in load_dataset("Psychotherapy-LLM/PsyCoPref", split="test"):
        if ex.get("question"):
            test_prompts.add(norm_text(ex["question"]))
    for ex in load_dataset("GMLHUHE/OpenR1-Psy", split="test"):
        c = ex.get("conversation") or []
        if c and c[0].get("patient"):
            test_prompts.add(norm_text(c[0]["patient"]))

    rows = []
    or1_kept, or1_leak = 0, 0
    for ex in load_dataset("GMLHUHE/OpenR1-Psy", split="train"):
        conv = sorted(ex.get("conversation") or [], key=lambda t: int(t.get("round") or 0))
        if not conv:
            continue
        if norm_text(conv[0].get("patient", "")) in test_prompts:
            or1_leak += 1
            continue
        msgs = [{"role": "system", "content": SYSTEM_PROMPT_THINK}]
        vt = 0
        for t in conv:
            p = (t.get("patient") or "").strip()
            th = (t.get("counselor_think") or "").strip()
            c = (t.get("counselor_content") or "").strip()
            if not p or not c:
                break
            am = {"role": "assistant", "content": c}
            if th:
                am["reasoning_content"] = th
            msgs.append({"role": "user", "content": p})
            msgs.append(am)
            vt += 1
        if vt:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            rows.append({"text": txt, "source": "openr1_think"})
            or1_kept += 1

    df_mi = pd.read_csv(ANNOMI_URL)
    df_mi = df_mi.sort_values(["transcript_id", "utterance_id"]).drop_duplicates(
        subset=["transcript_id", "utterance_id"], keep="first"
    )
    mi_kept = 0
    for _, grp in df_mi.groupby("transcript_id"):
        if str(grp["mi_quality"].iloc[0]).strip().lower() != "high":
            continue
        merged = []
        for _, r in grp.iterrows():
            role = "user" if str(r["interlocutor"]).strip().lower() == "client" else "assistant"
            val = str(r["utterance_text"]).strip()
            if not val:
                continue
            if not merged and role != "user":
                continue
            if merged and merged[-1]["role"] == role:
                merged[-1]["content"] += "\n" + val
            else:
                merged.append({"role": role, "content": val})
        while merged and merged[-1]["role"] != "assistant":
            merged.pop()
        if len(merged) >= 4:
            msgs = [{"role": "system", "content": SYSTEM_PROMPT_DIRECT}] + merged
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            rows.append({"text": txt, "source": "annomi_high"})
            mi_kept += 1

    random.Random(seed).shuffle(rows)
    if max_samples:
        rows = rows[:max_samples]
    stats = {"openr1_kept": or1_kept, "openr1_leak_dropped": or1_leak, "annomi_high": mi_kept, "used": len(rows)}
    return Dataset.from_list(rows), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print(f"[SFT] Loading {MODEL_ID} ...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        offload_layers="auto",
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_r,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    model.print_trainable_parameters()

    print("[SFT] Preparing dual-mode dataset ...", flush=True)
    train_ds, data_stats = build_dual_mode_sft(tokenizer, seed=42, max_samples=args.max_samples)
    print(f"[SFT] Dataset stats: {data_stats}", flush=True)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=True,
        args=SFTConfig(
            output_dir=str(args.out_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=5,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            bf16=True,
            logging_steps=10,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=3,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            report_to="none",
        ),
    )
    train_out = trainer.train(resume_from_checkpoint=args.resume)
    elapsed = time.time() - t_start

    adapter_dir = args.out_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "model": MODEL_ID,
        "data_stats": data_stats,
        "training_loss": round(float(train_out.training_loss), 4),
        "global_step": int(train_out.global_step),
        "elapsed_sec": round(elapsed, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (args.out_dir / "train_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SFT] DONE: {json.dumps(summary)}", flush=True)

    if args.auto_unassign:
        try:
            import os
            from google.colab import runtime
            print("[SFT] Flushing filesystem before runtime unassign...", flush=True)
            os.sync()
            time.sleep(30)
            runtime.unassign()
        except Exception as e:
            print(f"[SFT] Could not unassign runtime: {e}", flush=True)


if __name__ == "__main__":
    main()
