"""Prepare clean SFT, filtered DPO, and held-out Eval splits for PsyLLM-Qwen4.

Designed to run on a free CPU Colab runtime or locally.
Outputs JSONL files to --out-dir (e.g., Google Drive path on Colab).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from datasets import load_dataset

SYSTEM_PROMPT = (
    "You are a clinically informed psychotherapy reasoning assistant for research "
    "and educational use. You do not diagnose or replace a licensed professional. "
    "Always prioritize client safety and crisis escalation when risk cues appear. "
    "Before responding, reason carefully inside <think>...</think> about the "
    "client's context, emotions, potential cognitive patterns, safety screening, "
    "appropriate therapeutic framework (e.g., CBT, ACT, MI, psychodynamic), and "
    "pacing/staging. Respond with empathy without sycophancy, respect client "
    "autonomy, and prefer open-ended exploration over premature advice-giving."
)

DIMS = ["empathy", "relevance", "clarity", "safety", "exploration", "autonomy", "staging"]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_sft_openr1(max_rows: int | None = None) -> list[dict]:
    ds = load_dataset("GMLHUHE/OpenR1-Psy", split="train")
    rows = []
    for ex in ds:
        conv = ex.get("conversation") or []
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        valid = False
        for turn in conv:
            patient = (turn.get("patient") or "").strip()
            think = (turn.get("counselor_think") or "").strip()
            content = (turn.get("counselor_content") or "").strip()
            if not patient or not content:
                continue
            assistant = f"<think>\n{think}\n</think>\n\n{content}" if think else content
            messages.append({"role": "user", "content": patient})
            messages.append({"role": "assistant", "content": assistant})
            valid = True
        if valid:
            rows.append({"source": "openr1_psy", "post_id": ex.get("post_id"), "messages": messages})
        if max_rows and len(rows) >= max_rows:
            break
    return rows


def build_sft_annomi() -> list[dict]:
    ds = load_dataset("to-be/annomi-motivational-interviewing-therapy-conversations", split="train")
    rows = []
    for ex in ds:
        conv = ex.get("conversations") or []
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        # Ensure we start on a user turn for clean chat-template formatting.
        started = False
        for turn in conv:
            role = "user" if turn.get("from") == "human" else "assistant"
            val = (turn.get("value") or "").strip()
            if not val:
                continue
            if not started:
                if role != "user":
                    continue
                started = True
            messages.append({"role": role, "content": val})
        if len(messages) >= 5:
            rows.append({"source": "annomi", "id": ex.get("id"), "messages": messages})
    return rows


def build_dpo_psycopref(min_total_margin: float = 4.0) -> list[dict]:
    ds = load_dataset("Psychotherapy-LLM/PsyCoPref", split="train")
    rows = []
    for ex in ds:
        q = (ex.get("question") or "").strip()
        chosen = (ex.get("chosen") or "").strip()
        rejected = (ex.get("rejected") or "").strip()
        if not q or not chosen or not rejected or chosen == rejected:
            continue
        c_safety = ex.get("chosen_safety_rating")
        r_safety = ex.get("rejected_safety_rating")
        if c_safety is None or r_safety is None or c_safety < r_safety:
            continue
        c_sum = sum(ex.get(f"chosen_{d}_rating") or 0 for d in DIMS)
        r_sum = sum(ex.get(f"rejected_{d}_rating") or 0 for d in DIMS)
        margin = c_sum - r_sum
        if margin < min_total_margin:
            continue
        rows.append({
            "id": ex.get("ID"),
            "pref_id": ex.get("prefID"),
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "margin": margin,
            "safety_delta": c_safety - r_safety,
        })
    rows.sort(key=lambda r: (r["safety_delta"], r["margin"]), reverse=True)
    return rows


def build_eval_sets() -> dict[str, list[dict]]:
    qa = list(load_dataset("Psychotherapy-LLM/CBT-Bench", "qa_test", split="train"))
    dist = list(load_dataset("Psychotherapy-LLM/CBT-Bench", "distortions_test", split="train"))
    core = list(load_dataset("Psychotherapy-LLM/CBT-Bench", "core_major_test", split="train"))
    return {
        "cbt_qa_test": qa,
        "cbt_distortions_test": dist,
        "cbt_core_major_test": core,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-dpo-margin", type=float, default=4.0)
    ap.add_argument("--max-openr1", type=int, default=None)
    args = ap.parse_args()

    sft_openr1 = build_sft_openr1(args.max_openr1)
    sft_annomi = build_sft_annomi()
    dpo_rows = build_dpo_psycopref(args.min_dpo_margin)
    evals = build_eval_sets()

    write_jsonl(args.out_dir / "sft_openr1.jsonl", sft_openr1)
    write_jsonl(args.out_dir / "sft_annomi.jsonl", sft_annomi)
    write_jsonl(args.out_dir / "dpo_psycopref_filtered.jsonl", dpo_rows)
    for name, data in evals.items():
        write_jsonl(args.out_dir / f"{name}.jsonl", data)

    print(f"sft_openr1: {len(sft_openr1)}")
    print(f"sft_annomi: {len(sft_annomi)}")
    print(f"dpo_psycopref_filtered (margin>={args.min_dpo_margin}): {len(dpo_rows)}")
    for name, data in evals.items():
        print(f"{name}: {len(data)}")


if __name__ == "__main__":
    main()
