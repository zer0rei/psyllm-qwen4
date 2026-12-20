# 01 — Data & Audit (Free CPU)

**Date:** 2026-12-20 | **Runtime:** Google Colab (Free CPU, Python `3.13.18`) | **CCU Spent:** `0`

## Goal
Find public psychotherapy datasets, audit their raw schemas and quality, fix data bugs before touching GPUs, and build clean, leak-free Stage 1 SFT, Stage 2 DPO, and held-out Eval splits.

## Key Decisions & What We Learned
1. **HF Mirror Contamination (`AnnoMI`):** The `to-be/annomi-...` HF mirror dropped `mi_quality`, mixing **23 deliberately bad** MI sessions with **110 good** ones. Switched to official `uccollab/AnnoMI` (`AnnoMI-full.csv`): `high` → SFT, `low` → negative eval.
2. **Dual-Mode Prompts (`<think>` collision):** Separated `SYSTEM_PROMPT_THINK` (`OpenR1-Psy`, using `reasoning_content`) from `SYSTEM_PROMPT_DIRECT` (`AnnoMI` & `PsyCoPref`) so non-`<think>` replies don't break Stage 1 reasoning.
3. **Train–Test Leakage:** Exact prompt deduplication removed **`1,007` overlapping rows** (`692` OpenR1-Psy + `315` PsyCoPref).
4. **DPO Length Bias & Noise (`PsyCoPref`):** Raw `chosen/rejected` length ratio hits **`4.42×` at p90** (`13.06×` at p99), and minimum margin is `7.0`. Filtering (`chosen_safety >= 4`, `chosen_avg >= 4.0`, `margin >= 8`, `len_ratio ∈ [0.5, 1.8]`, top-1 per unique `ID`) produced **`6,922` crisp pairs** — **4.9× smaller & cheaper** with avg `len_ratio = 1.10`.
5. **Licensing & Eval Keys:** `PsyCoPref` is **`CC-BY-NC-4.0`** (non-commercial). `CBT-Bench` `distortions_test` (146) and `core_major_test` (184) have local labels; `qa_test` (220) keys live on the official Space.

## Final Outputs Produced
- `sft_openr1_think.jsonl`: **18,167** conversations (`692` leaks dropped)
- `sft_annomi_high_direct.jsonl`: **110** high-quality MI sessions
- `eval_annomi_low_negative.jsonl`: **23** low-quality MI sessions
- `dpo_psycopref_clean_direct.jsonl`: **6,922** unique-ID pairs (`avg len_ratio 1.10`, `avg margin 10.28/35`)
- `eval_openr1_test.jsonl` (**450**) & `eval_psycopref_test.jsonl` (**2,324**)

## Files in This Folder
- `summary.json` — Combined verified dataset & filter statistics.
- `p0_audit_checks.py` — Script used to verify `AnnoMI`, `CBT-Bench`, and `PsyCoPref` issues.
- Canonical pipeline: [`../../src/prepare_data.py`](../../src/prepare_data.py).
