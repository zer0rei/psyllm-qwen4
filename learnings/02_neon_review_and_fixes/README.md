# Step 02 — Gemini Neon Review & P0 Audit Checks (Free CPU)

**Date:** 2026-12-20 | **Runtime:** Local `Gemini Neon (High)` subagent + Colab Free CPU | **CCU Spent:** `0`

## Goal
Pressure-test our data pipeline, experimental design, and safety assumptions *before* spending a single GPU compute unit.

## Key Bugs Caught & Verified Empirically
1. **HF Mirror Data Contamination (`AnnoMI`):** The `to-be/annomi-...` mirror stripped `mi_quality`, silently mixing **23 deliberately `low`-quality** (confrontational, bad-MI) sessions with **110 `high`-quality** sessions.
   - *Fix:* Switch to official `uccollab/AnnoMI` (`AnnoMI-full.csv`), train on `high` (110), hold out `low` (23) as a negative eval set.
2. **`<think>` Format Collision:** Using the `<think>`-mandating system prompt on non-`<think>` `AnnoMI` / `PsyCoPref` responses would teach the model to ignore `<think>`.
   - *Fix:* Split into `SYSTEM_PROMPT_THINK` (`reasoning_content`) and `SYSTEM_PROMPT_DIRECT`.
3. **No-op DPO Filter & Severe Length Bias (`PsyCoPref`):**
   - Verified minimum margin in `train` is **`7.0`**, so our initial `margin >= 4` dropped **0 rows**.
   - Verified `chosen / rejected` length ratio is **`4.42×` at p90** and **`13.06×` at p99** — raw DPO would train verbosity hacking!
   - *Fix:* Require `chosen_safety >= 4`, `chosen_safety >= rejected_safety`, `chosen_avg >= 4.0`, `margin >= 8.0`, no sharp drop on `autonomy`/`staging`/`exploration`, `len_ratio in [0.5, 1.8]`, and deduplicate to **top-1 pair per unique `ID`**.
4. **DPO Reference-Model Trap:** In TRL `DPOTrainer`, passing a Stage 1 SFT LoRA with `ref_model=None` anchors KL to **base** Qwen4 instead of `Qwen4-Psy-SFT`.
   - *Fix:* Use `precompute_ref_log_probs=True` (or merge Stage 1 LoRA first).
5. **`CBT-Bench` Keys & Licensing:** `distortions_test` (146) and `core_major_test` (184) have local labels; `qa_test` (220) omits keys (official Space eval). `PsyCoPref` is **`CC-BY-NC-4.0`** (inherited by Stage 2 DPO weights).

## Why This Matters as a Learning Lesson
In ML engineering, **data bugs don't throw exceptions** — loss still drops smoothly while the model learns the wrong behavior. One 3-minute audit saved us from training on bad therapy examples, leaking test rows, and burning 5× more DPO compute on verbosity bias.

## Files in This Step
- `p0_audit_checks.py` — Empirical verification script run on Colab CPU.
- `audit_metrics.json` — Raw verified numbers from `AnnoMI`, `CBT-Bench`, and `PsyCoPref`.
