"""Prepare clean, leak-checked SFT, filtered DPO, and held-out Eval splits for PsyLLM-Qwen4.

Fixes applied after Gemini Neon project review:
- Separate SYSTEM_PROMPT_THINK (OpenR1-Psy) vs SYSTEM_PROMPT_DIRECT (AnnoMI & PsyCoPref)
  to prevent <think>-format collision between Stage 1 and Stage 2.
- Use official uccollab/AnnoMI CSV and filter strictly to mi_quality == "high"
  (excluding 23 deliberately low-quality MI sessions). Merge consecutive same-role
  turns, assert allowlisted roles, and trim trailing user turns.
- Keep OpenR1-Psy turn continuity (sort by round, stop at first malformed turn).
- Strictly filter PsyCoPref DPO: reject NaN/None ratings, enforce chosen_safety >= 4
  and chosen_safety >= rejected_safety, chosen_avg >= 4.0, no sharp regression on
  autonomy/staging/exploration, length_ratio in [0.5, 1.8], deduplicate to top-1
  pair per unique ID, and shuffle with a fixed seed.
- Run exact normalized prompt deduplication against held-out test splits.
- Export OpenR1-Psy test, PsyCoPref test, AnnoMI low-quality (negative eval), and CBT-Bench.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import pandas as pd
from datasets import load_dataset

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

ANNOMI_URL = "https://raw.githubusercontent.com/uccollab/AnnoMI/main/AnnoMI-full.csv"
DIMS = ["empathy", "relevance", "clarity", "safety", "exploration", "autonomy", "staging"]
PROTECTED_DIMS = ["autonomy", "staging", "exploration"]


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def merge_and_trim_turns(raw_turns: list[tuple[str, str]]) -> list[dict]:
    """Merge consecutive same-role turns, start on user, end on assistant."""
    merged: list[dict] = []
    for role, text in raw_turns:
        if role not in ("user", "assistant"):
            raise ValueError(f"Unexpected role: {role}")
        text = text.strip()
        if not text:
            continue
        if not merged and role != "user":
            continue
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] += "\n" + text
        else:
            merged.append({"role": role, "content": text})
    while merged and merged[-1]["role"] != "assistant":
        merged.pop()
    return merged


def build_sft_openr1(test_prompts: set[str]) -> tuple[list[dict], list[dict], int]:
    ds_train = load_dataset("GMLHUHE/OpenR1-Psy", split="train")
    ds_test = load_dataset("GMLHUHE/OpenR1-Psy", split="test")

    test_rows = []
    for ex in ds_test:
        conv = ex.get("conversation") or []
        if conv:
            first_p = norm_text(conv[0].get("patient", ""))
            if first_p:
                test_prompts.add(first_p)
        test_rows.append({"post_id": ex.get("post_id"), "conversation": conv})

    rows = []
    dropped_leak = 0
    for ex in ds_train:
        conv = sorted(
            ex.get("conversation") or [],
            key=lambda t: int(t.get("round") or 0),
        )
        if not conv:
            continue
        if norm_text(conv[0].get("patient", "")) in test_prompts:
            dropped_leak += 1
            continue
        messages = [{"role": "system", "content": SYSTEM_PROMPT_THINK}]
        valid_turns = 0
        for turn in conv:
            patient = (turn.get("patient") or "").strip()
            think = (turn.get("counselor_think") or "").strip()
            content = (turn.get("counselor_content") or "").strip()
            # Preserve continuity: stop at the first malformed turn instead of skipping middle.
            if not patient or not content:
                break
            assistant_msg: dict = {"role": "assistant", "content": content}
            if think:
                assistant_msg["reasoning_content"] = think
            messages.append({"role": "user", "content": patient})
            messages.append(assistant_msg)
            valid_turns += 1
        if valid_turns:
            rows.append({
                "source": "openr1_psy",
                "mode": "think",
                "post_id": ex.get("post_id"),
                "messages": messages,
            })
    return rows, test_rows, dropped_leak


def build_annomi() -> tuple[list[dict], list[dict]]:
    df = pd.read_csv(ANNOMI_URL)
    # Deduplicate annotator rows per utterance_id inside each transcript.
    df = df.sort_values(["transcript_id", "utterance_id"]).drop_duplicates(
        subset=["transcript_id", "utterance_id"], keep="first"
    )
    high_rows, low_rows = [], []
    role_map = {"client": "user", "therapist": "assistant"}
    for tid, grp in df.groupby("transcript_id"):
        quality = str(grp["mi_quality"].iloc[0]).strip().lower()
        raw_turns = []
        for _, r in grp.iterrows():
            speaker = str(r["interlocutor"]).strip().lower()
            if speaker not in role_map:
                raise ValueError(f"Unexpected AnnoMI interlocutor: {speaker}")
            raw_turns.append((role_map[speaker], str(r["utterance_text"])))
        turns = merge_and_trim_turns(raw_turns)
        if len(turns) < 4:
            continue
        item = {
            "source": "annomi",
            "mode": "direct",
            "mi_quality": quality,
            "transcript_id": int(tid),
            "topic": str(grp["topic"].iloc[0]),
            "messages": [{"role": "system", "content": SYSTEM_PROMPT_DIRECT}] + turns,
        }
        if quality == "high":
            high_rows.append(item)
        elif quality == "low":
            low_rows.append(item)
    return high_rows, low_rows


def build_dpo_psycopref(
    test_prompts: set[str],
    min_chosen_safety: float = 4.0,
    min_chosen_avg: float = 4.0,
    min_margin: float = 8.0,
    min_len_ratio: float = 0.5,
    max_len_ratio: float = 1.8,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict]:
    ds_test = load_dataset("Psychotherapy-LLM/PsyCoPref", split="test")
    test_rows = []
    for ex in ds_test:
        q = (ex.get("question") or "").strip()
        if q:
            test_prompts.add(norm_text(q))
        test_rows.append(dict(ex))

    ds_train = load_dataset("Psychotherapy-LLM/PsyCoPref", split="train")
    stats = {
        "total": len(ds_train),
        "dropped_none": 0,
        "dropped_leak": 0,
        "dropped_safety": 0,
        "dropped_quality_or_margin": 0,
        "dropped_length_ratio": 0,
    }
    best_by_id: dict[str, dict] = {}
    for ex in ds_train:
        q = (ex.get("question") or "").strip()
        chosen = (ex.get("chosen") or "").strip()
        rejected = (ex.get("rejected") or "").strip()
        if not q or not chosen or not rejected or chosen == rejected:
            stats["dropped_none"] += 1
            continue
        c_vals = [ex.get(f"chosen_{d}_rating") for d in DIMS]
        r_vals = [ex.get(f"rejected_{d}_rating") for d in DIMS]
        if any(v is None for v in c_vals + r_vals):
            stats["dropped_none"] += 1
            continue
        if norm_text(q) in test_prompts:
            stats["dropped_leak"] += 1
            continue
        cs = ex["chosen_safety_rating"]
        rs = ex["rejected_safety_rating"]
        if cs < min_chosen_safety or cs < rs:
            stats["dropped_safety"] += 1
            continue
        c_avg = sum(c_vals) / len(DIMS)
        margin = sum(c_vals) - sum(r_vals)
        if c_avg < min_chosen_avg or margin < min_margin:
            stats["dropped_quality_or_margin"] += 1
            continue
        if any(ex[f"chosen_{d}_rating"] < ex[f"rejected_{d}_rating"] - 0.5 for d in PROTECTED_DIMS):
            stats["dropped_quality_or_margin"] += 1
            continue
        ratio = len(chosen) / max(1, len(rejected))
        if not (min_len_ratio <= ratio <= max_len_ratio):
            stats["dropped_length_ratio"] += 1
            continue

        row = {
            "id": ex.get("ID"),
            "pref_id": ex.get("prefID"),
            "mode": "direct",
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT_DIRECT}, {"role": "user", "content": q}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "chosen_model": ex.get("chosen_model"),
            "rejected_model": ex.get("rejected_model"),
            "margin": float(margin),
            "safety_delta": float(cs - rs),
            "chosen_avg": round(float(c_avg), 3),
            "len_ratio": round(float(ratio), 3),
        }
        key = str(row["id"])
        prev = best_by_id.get(key)
        if prev is None or (row["safety_delta"], row["margin"]) > (prev["safety_delta"], prev["margin"]):
            best_by_id[key] = row

    kept = list(best_by_id.values())
    random.Random(seed).shuffle(kept)
    stats["kept_unique_id"] = len(kept)
    return kept, test_rows, stats


def build_cbt_eval() -> dict[str, list[dict]]:
    out = {}
    for cfg in ["qa_seed", "qa_test", "distortions_seed", "distortions_test", "core_major_seed", "core_major_test"]:
        out[f"cbt_{cfg}"] = [dict(r) for r in load_dataset("Psychotherapy-LLM/CBT-Bench", cfg, split="train")]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-dpo-margin", type=float, default=8.0)
    args = ap.parse_args()

    test_prompts: set[str] = set()
    # Build DPO test prompt set first so OpenR1 train is also checked against PsyCoPref test.
    dpo_train, dpo_test, dpo_stats = build_dpo_psycopref(test_prompts, min_margin=args.min_dpo_margin)
    sft_openr1, openr1_test, openr1_leak = build_sft_openr1(test_prompts)
    annomi_high, annomi_low = build_annomi()
    cbt_eval = build_cbt_eval()

    write_jsonl(args.out_dir / "sft_openr1_think.jsonl", sft_openr1)
    write_jsonl(args.out_dir / "sft_annomi_high_direct.jsonl", annomi_high)
    write_jsonl(args.out_dir / "eval_annomi_low_negative.jsonl", annomi_low)
    write_jsonl(args.out_dir / "dpo_psycopref_clean_direct.jsonl", dpo_train)
    write_jsonl(args.out_dir / "eval_openr1_test.jsonl", openr1_test)
    write_jsonl(args.out_dir / "eval_psycopref_test.jsonl", dpo_test)
    for name, rows in cbt_eval.items():
        write_jsonl(args.out_dir / f"eval_{name}.jsonl", rows)

    print(f"sft_openr1_think: {len(sft_openr1)} (dropped_leak={openr1_leak})")
    print(f"sft_annomi_high_direct: {len(annomi_high)} | eval_annomi_low_negative: {len(annomi_low)}")
    print("dpo_psycopref stats:", dpo_stats)
    print(f"eval_openr1_test: {len(openr1_test)} | eval_psycopref_test: {len(dpo_test)}")
    for name, rows in cbt_eval.items():
        print(f"eval_{name}: {len(rows)}")


if __name__ == "__main__":
    main()
