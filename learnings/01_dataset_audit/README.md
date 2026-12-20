# Step 01 — Dataset Audit (Free CPU)

**Date:** 2026-12-20 | **Runtime:** Google Colab (Free CPU, Python `3.13.18`) | **CCU Spent:** `0`

## Goal
Before choosing a training recipe or spending any GPU compute units, verify which public psychotherapy datasets exist on Hugging Face, whether they are gated, what columns they actually contain, and how large they are.

## What We Learned
- **All 5 candidate datasets are public (`gated=False`)** and fast to inspect with `streaming=True` (no need to download gigabytes just to inspect schemas).
- **Rich clinical supervision already exists:**
  - `OpenR1-Psy` stores explicit reasoning in `counselor_think` separate from `counselor_content`.
  - `PsyCoPref` isn't just binary `chosen > rejected` — it has **7 numeric clinical scores (1–5)** (`empathy`, `relevance`, `clarity`, `safety`, `exploration`, `autonomy`, `staging`) on *both* responses.
- **Always inspect raw rows**, not just dataset cards — that habit sets up everything we caught in Step 02.

## Files in This Step
- `inspect_datasets.py` — Script run on Colab CPU to check Hub metadata, configs, splits, and nested fields.
- `audit_summary.json` — Verified counts and schema summary captured from the run.
