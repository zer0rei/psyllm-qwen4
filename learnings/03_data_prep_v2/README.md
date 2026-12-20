# Step 03 — Hardened Data Prep v2 (Free CPU)

**Date:** 2026-12-20 | **Runtime:** Google Colab (Free CPU) | **CCU Spent:** `0`

## Goal
Run the hardened, leak-checked data pipeline (`src/prepare_data.py`) to produce clean Stage 1 SFT, Stage 2 DPO, and held-out eval files ready for GPU runs.

## Result Summary
- **`sft_openr1_think.jsonl`:** **18,167** conversations (`692` train–test leaks removed).
- **`sft_annomi_high_direct.jsonl`:** **110** high-quality MI sessions.
- **`eval_annomi_low_negative.jsonl`:** **23** low-quality MI sessions (negative eval set).
- **`dpo_psycopref_clean_direct.jsonl`:** **6,922** unique-ID pairs (**4.9× smaller & cheaper** than raw `33,667`!):
  - Dropped `315` leaked prompts, `743` safety failures/regressions, `13,488` low-quality/low-margin pairs, and `9,802` length-biased pairs.
  - **Avg `len_ratio`:** **`1.10`** (almost perfectly length-balanced!).
  - **Avg clinical margin:** **`10.28 / 35`**.

## What We Learned
- **Exact deduplication matters:** Even between different benchmark releases, **1,007 total prompts** overlapped train and test (`692` OpenR1-Psy + `315` PsyCoPref).
- **Less DPO data can beat more DPO data:** Filtering out noisy, redundant, and length-biased pairs cut DPO compute by ~5× while raising average signal quality and removing verbosity bias.

## Files in This Step
- `prep_stats.json` — Exact counts and filter statistics from the v2 run.
- Canonical runnable script: [`../../src/prepare_data.py`](../../src/prepare_data.py).
