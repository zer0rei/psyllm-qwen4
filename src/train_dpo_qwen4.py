"""Stage 2 DPO Alignment for PsyLLM-Qwen4 (TRL 1.20.0 + Unsloth QLoRA, single-adapter 2-pass).

Hardened against ALL verified TRL 1.20.0 / Qwen4 / PEFT target_parameters & Neon review invariants:
1. `PatchDPOTrainer()` called BEFORE importing/subclassing `DPOTrainer`.
2. Single-adapter 2-pass reference logprobs (NO dual-adapter crash on MoE `target_parameters`,
   NO merge/re-quantize between 4-bit SFT and 4-bit DPO):
   - Adapter loaded as `"default"` so `save_pretrained(adapter_dir)` writes directly into `final_adapter/`.
   - `FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")` enabled right after load.
   - Subclasses `DPOTrainer` (`SingleAdapterSFTDPOTrainer`) and overrides `compute_ref_log_probs`
     to use `contextlib.nullcontext()` so Pass 1 evaluates the ACTIVE Stage 1 SFT adapter
     (NEVER `adapter_name=None`/base!).
   - Explicitly forces Pass 1 on `eval_dataset` BEFORE Step 1 (asserting both train & eval have
     `ref_chosen_logps` / `ref_rejected_logps` columns) so eval metrics NEVER drift to a later step!
3. Uses TRL 1.20.0 native API:
   - `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, args.sft_weight]` (replaces removed `rpo_alpha`).
   - Omits removed `max_prompt_length` / `model_adapter_name` / `ref_adapter_name` kwargs.
   - `precompute_ref_batch_size=4` for fast Pass 1 throughput.
4. Step-0 invariant check:
   - `logging_first_step=True` + `on_step_end` guard so `Step0SanityCallback` NEVER silently skips.
   - Asserts `abs(rewards/chosen) <= tol` AND `abs(rewards/rejected) <= tol` individually at Step 0/1.
   - Run a 1-step dry run with `--sft-weight 0 --max-steps 1 --max-train-samples 32 --eval-size 16`
     to verify raw `loss ~= 0.6931` and single-EOS termination on tokenized completions.
5. Exact chat-template parity with Stage 1 SFT direct mode (`AnnoMI`):
   - Default `apply_chat_template` (`Reasoning effort is set to high.`) + `<think></think>`.
   - Passes raw `ch`/`rj` completions (TRL appends EOS) and prints tokenized tail for single-EOS check.
6. Flushes filesystem (`os.sync(); time.sleep(30)`) before optional `runtime.unassign()`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import time
from pathlib import Path

from unsloth import FastLanguageModel, PatchDPOTrainer  # MUST come before trl/transformers

# Bypass TRL 1.20.0's hash_module(), which copies all 36B params to CPU FP32 and SHA-256s them!
import trl.trainer.dpo_trainer as _dpo_mod
_dpo_mod.hash_module = lambda _module: "psyllm_qwen4_sft_fast_hash"

PatchDPOTrainer()

# Also patch any dynamically created module reference created by Unsloth's PatchDPOTrainer().
import sys as _sys
for _mname, _mobj in list(_sys.modules.items()):
    if _mobj is not None and ("DPOTrainer" in _mname or "dpo_trainer" in _mname) and hasattr(_mobj, "hash_module"):
        _mobj.hash_module = lambda _module: "psyllm_qwen4_sft_fast_hash"

import torch
from datasets import Dataset, load_dataset
from transformers import TrainerCallback
from trl import DPOConfig, DPOTrainer
from trl.trainer.dpo_trainer import disable_gradient_checkpointing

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


def format_direct_prompt(tokenizer, question: str) -> str:
    """Match Stage 1 SFT direct rendering byte-for-byte."""
    base = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT_DIRECT}, {"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return base + "</think>" if base.rstrip().endswith("<think>") else base


def verify_template_parity(tokenizer) -> None:
    sft_full = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT_DIRECT},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    dpo_full = format_direct_prompt(tokenizer, "Hello") + "Hi there.<|im_end|>\n"
    if sft_full != dpo_full:
        raise RuntimeError(
            f"Chat template mismatch between Stage 1 SFT direct and Stage 2 DPO!\n"
            f"SFT: {sft_full!r}\nDPO: {dpo_full!r}"
        )
    print("[DPO] Verified byte-for-byte chat template parity with Stage 1 SFT direct mode.", flush=True)


def build_clean_dpo_datasets(
    tokenizer,
    min_margin: float = 8.0,
    seed: int = 42,
    eval_size: int = 500,
    max_train_samples: int | None = None,
    max_prompt_chars: int = 2400,
    extra_dpo_jsonl: Path | None = None,
    extra_repeat: int = 1,
) -> tuple[Dataset, Dataset, dict]:
    verify_template_parity(tokenizer)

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
        if len(q) > max_prompt_chars:
            continue
        c_vals = [ex.get(f"chosen_{d}_rating") for d in DIMS]
        r_vals = [ex.get(f"rejected_{d}_rating") for d in DIMS]
        if any(v is None for v in c_vals + r_vals):
            continue
        q_norm = norm_text(q)
        if q_norm in test_prompts:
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

        row = {
            "id": str(ex.get("ID")),
            "q_norm": q_norm,
            "prompt": format_direct_prompt(tokenizer, q),
            # Pass raw completion strings; TRL appends EOS (verified after init!).
            "chosen": ch,
            "rejected": rj,
            "margin": float(margin),
            "safety_delta": float(cs - rs),
        }
        prev = best_by_id.get(row["id"])
        if prev is None or (row["safety_delta"], row["margin"]) > (prev["safety_delta"], prev["margin"]):
            best_by_id[row["id"]] = row

    rows = list(best_by_id.values())
    random.Random(seed).shuffle(rows)

    eval_n = min(eval_size, max(0, len(rows) // 3)) if eval_size > 0 else 0
    eval_rows = rows[:eval_n]
    eval_qs = {r["q_norm"] for r in eval_rows}
    # Deduplicate train vs eval by normalized question text as well as ID.
    train_rows = [r for r in rows[eval_n:] if r["q_norm"] not in eval_qs]
    if max_train_samples:
        train_rows = train_rows[:max_train_samples]

    extra_added = 0
    if extra_dpo_jsonl is not None and extra_dpo_jsonl.exists():
        for line in extra_dpo_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            ch_ex = (item.get("chosen") or "").strip()
            rj_ex = (item.get("rejected") or "").strip()
            if not ch_ex or not rj_ex:
                continue
            if item.get("turns"):
                msgs = [{"role": "system", "content": SYSTEM_PROMPT_DIRECT}] + item["turns"]
                base = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                prompt_ex = base + "</think>" if base.rstrip().endswith("<think>") else base
                q_ex = item["turns"][-1]["content"]
            else:
                q_ex = (item.get("question") or "").strip()
                if not q_ex:
                    continue
                prompt_ex = format_direct_prompt(tokenizer, q_ex)
            for _ in range(max(1, extra_repeat)):
                train_rows.append(
                    {
                        "id": str(item.get("id", f"extra_{extra_added}")),
                        "q_norm": norm_text(q_ex),
                        "prompt": prompt_ex,
                        "chosen": ch_ex,
                        "rejected": rj_ex,
                    }
                )
                extra_added += 1
        random.Random(seed).shuffle(train_rows)

    cols = lambda rs: [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rs]
    stats = {"total_clean": len(rows), "train": len(train_rows), "eval": len(eval_rows), "extra_added": extra_added}
    return Dataset.from_list(cols(train_rows)), Dataset.from_list(cols(eval_rows)), stats


class SingleAdapterSFTDPOTrainer(DPOTrainer):
    """TRL 1.20.0 DPOTrainer that precomputes ref logprobs using the ACTIVE Stage 1 SFT adapter."""

    def compute_ref_log_probs(self, model, inputs):
        device = self.accelerator.device
        _non_model_keys = {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
        model_kwargs = {k: v for k, v in inputs.items() if k not in _non_model_keys}
        model_kwargs["use_cache"] = False
        labels = inputs["input_ids"].masked_fill(inputs["completion_mask"] == 0, -100)

        # Intentionally keep the ACTIVE Stage 1 SFT adapter enabled (NO disable_adapter!).
        with (
            torch.no_grad(),
            disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs),
            contextlib.nullcontext(),
            self.accelerator.autocast(),
        ):
            ref_per_token_logps = model(**model_kwargs, labels=labels, fused_lm_head=True).log_probs

        shift_completion_mask = inputs["completion_mask"][..., 1:]
        ref_per_token_logps = ref_per_token_logps[:, -shift_completion_mask.size(1) :]
        if self.ld_alpha is None:
            ref_logps = ref_per_token_logps.sum(dim=1)
        else:
            comp_pos = shift_completion_mask.cumsum(dim=1)
            comp_lens = shift_completion_mask.sum(dim=1).long()
            chosen_lens, rejected_lens = comp_lens.chunk(2, dim=0)
            shared_lens = torch.minimum(chosen_lens, rejected_lens)
            shared_lens = torch.cat([shared_lens, shared_lens], dim=0).to(device)
            shared_mask = (comp_pos > 0) & (comp_pos <= shared_lens.unsqueeze(1))
            tail_mask = comp_pos > shared_lens.unsqueeze(1)
            shared_logps = (ref_per_token_logps * shared_mask).sum(dim=1)
            tail_logps = (ref_per_token_logps * tail_mask).sum(dim=1)
            ref_logps = shared_logps + self.ld_alpha * tail_logps

        return ref_logps.chunk(2, dim=0)


class Step0SanityCallback(TrainerCallback):
    """Logs and validates rewards/chosen and rewards/rejected individually at Step 1."""

    def __init__(self, check_loss_0693: bool = False, tol: float = 0.20):
        self.checked = False
        self.check_loss_0693 = check_loss_0693
        self.tol = tol

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.checked or not logs:
            return
        if "rewards/chosen" not in logs or "rewards/rejected" not in logs:
            return
        self.checked = True
        rc = float(logs["rewards/chosen"])
        rr = float(logs["rewards/rejected"])
        loss = float(logs.get("loss", float("nan")))
        print(
            f"[DPO STEP-0 CHECK] step={state.global_step} loss={loss:.4f} "
            f"rewards/chosen={rc:.4f} rewards/rejected={rr:.4f}",
            flush=True,
        )
        if state.global_step <= 1:
            if abs(rc) > self.tol or abs(rr) > self.tol:
                raise RuntimeError(
                    f"Pass 1 / Pass 2 parity check FAILED at step {state.global_step}: "
                    f"rewards/chosen={rc:.4f}, rewards/rejected={rr:.4f} (tol={self.tol})"
                )
            if self.check_loss_0693 and abs(loss - 0.6931) > 0.05:
                raise RuntimeError(
                    f"Pure DPO Step-0 loss check FAILED: loss={loss:.4f}, expected ~0.6931"
                )
            print("[DPO STEP-0 CHECK] PASSED!", flush=True)

    def on_step_end(self, args, state, control, **kwargs):
        # HF Trainer calls on_step_end BEFORE on_log for the current step, so guard at step >= 2.
        if state.global_step >= 2 and not self.checked:
            raise RuntimeError(
                "Step0SanityCallback did NOT fire by step 2! Check logging_first_step=True."
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-adapter", type=Path, required=True, help="Path to Stage 1 SFT final_adapter")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=0.2, help="Weight for 'sft' NLL anchor (0 = pure DPO)")
    ap.add_argument("--extra-dpo-jsonl", type=Path, default=None, help="Optional disjoint safety/control DPO JSONL")
    ap.add_argument("--extra-repeat", type=int, default=1, help="Repeat factor for --extra-dpo-jsonl in train")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--precompute-batch-size", type=int, default=4)
    ap.add_argument("--eval-size", type=int, default=500)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--auto-unassign", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sft_mtime = int(args.sft_adapter.stat().st_mtime) if args.sft_adapter.exists() else 0
    _fast_h = lambda _module: f"sft_{args.sft_adapter.name}_{sft_mtime}"
    import sys as _sys
    for _mname, _mobj in list(_sys.modules.items()):
        if _mobj is not None and ("DPOTrainer" in _mname or "dpo_trainer" in _mname) and hasattr(_mobj, "hash_module"):
            _mobj.hash_module = _fast_h
    t_start = time.time()

    print(f"[DPO] Loading base {BASE_MODEL_ID} ...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_ID,
        max_seq_length=args.max_length,
        load_in_4bit=True,
        dtype=torch.bfloat16,
        offload_layers="auto",
    )
    if hasattr(tokenizer, "tokenizer"):
        tokenizer = tokenizer.tokenizer
    from peft import PeftModel

    # Load as "default" so save_pretrained writes directly to final_adapter/ (no nested subdir).
    model = PeftModel.from_pretrained(model, str(args.sft_adapter), is_trainable=True)
    FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
    model.print_trainable_parameters()

    print("[DPO] Preparing clean unique-ID PsyCoPref train + eval datasets ...", flush=True)
    train_ds, eval_ds, data_stats = build_clean_dpo_datasets(
        tokenizer,
        eval_size=args.eval_size,
        max_train_samples=args.max_train_samples,
        extra_dpo_jsonl=args.extra_dpo_jsonl,
        extra_repeat=args.extra_repeat,
    )
    print(f"[DPO] Dataset stats: {data_stats}", flush=True)

    if args.sft_weight > 0:
        loss_type = ["sigmoid", "sft"]
        loss_weights = [1.0, args.sft_weight]
        print(
            f"[DPO] Loss: {loss_type} weights={loss_weights} "
            f"(verify Step-0 rewards/chosen ~= 0.0 AND rewards/rejected ~= 0.0; "
            f"total loss ~= 0.6931 + {args.sft_weight} * chosen_nll)",
            flush=True,
        )
    else:
        loss_type = "sigmoid"
        loss_weights = None
        print("[DPO] Loss: pure 'sigmoid' (verify Step-0 loss ~= 0.6931, rewards ~= 0.0)", flush=True)

    has_eval = len(eval_ds) > 0
    dpo_cfg = DPOConfig(
        output_dir=str(args.out_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        beta=args.beta,
        loss_type=loss_type,
        loss_weights=loss_weights,
        max_length=args.max_length,
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=args.precompute_batch_size,
        disable_dropout=True,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        optim="adamw_8bit",
        bf16=True,
        max_grad_norm=1.0,
        logging_first_step=True,
        logging_steps=args.logging_steps,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=args.eval_steps if has_eval else None,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        seed=42,
        report_to="none",
    )
    trainer = SingleAdapterSFTDPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds if has_eval else None,
        processing_class=tokenizer,
        callbacks=[Step0SanityCallback(check_loss_0693=(args.sft_weight == 0.0))],
    )

    # Hard assertions verifying Pass 1 precomputed BOTH train & eval using Stage 1 SFT before Step 1!
    for key in ("ref_chosen_logps", "ref_rejected_logps"):
        assert key in trainer.train_dataset.column_names, f"Missing {key} in train_dataset!"
        if has_eval:
            assert key in trainer.eval_dataset.column_names, f"Missing {key} in eval_dataset!"
    if "chosen_input_ids" in trainer.train_dataset.column_names:
        tail_ids = trainer.train_dataset[0]["chosen_input_ids"][-6:]
        print(f"[DPO] Tokenized chosen tail: {tokenizer.decode(tail_ids)!r} ids={tail_ids}", flush=True)
    print("[DPO] Verified ref_*_logps precomputed on train" + (" + eval" if has_eval else "") + " before Step 1!", flush=True)

    out = trainer.train()
    elapsed = time.time() - t_start

    adapter_dir = args.out_dir / "final_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "base_model": BASE_MODEL_ID,
        "sft_adapter": str(args.sft_adapter),
        "data_stats": data_stats,
        "loss_type": loss_type,
        "loss_weights": loss_weights,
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
