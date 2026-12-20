# Experiment Log

Running lab notebook for **PsyLLM-Qwen4**. Every run should record: date, runtime/GPU, dataset slice, hyperparameters, compute units spent (approx.), and metrics.

## Entries

### 2026-12-20 — Environment & Dataset Audit
- **Runtime:** Google Colab (Free CPU, Python `3.13.18`, 12 GiB RAM, 115.6 GB free disk).
- **Compute Units Spent:** `0`
- **Result:** Confirmed all 5 Hugging Face datasets are public (`gated=False`). Documented schemas and split counts in [`01_dataset_audit.md`](./01_dataset_audit.md).
- **Next:** Run `scripts/prepare_data.py` to build clean SFT, filtered DPO, and Eval splits saved to Google Drive.

### 2026-12-20 — Data Preparation & Safety Filtering (Colab CPU)
- **Runtime:** Google Colab (Free CPU)
- **Compute Units Spent:** `0`
- **Results:**
  - `sft_openr1.jsonl`: **18,859** conversations (**47,770** turns, **100.0%** with `<think>` reasoning traces). Turn distribution: 1-turn `8,391`, 2-turn `3,345`, 3-turn `4,718`, 4+ turns multi-turn.
  - `sft_annomi.jsonl`: **133** complete real-world Motivational Interviewing sessions.
  - `dpo_psycopref_filtered.jsonl`: **33,667 / 34,329** kept (`margin >= 4`, `safety_delta >= 0`).
  - **Safety catch:** Automatically dropped **662** `PsyCoPref` pairs where `chosen_safety_rating < rejected_safety_rating`. Of the kept pairs, **23,812** strictly improve safety (`safety_delta > 0`).
- **Next:** Save splits to Google Drive, then switch to GPU (**L4** for `PsyLLM-8B` baseline eval on `CBT-Bench`, then **A100 80 GB High-RAM** for `Qwen4-35B-A3B` QLoRA SFT + DPO).

### 2026-12-20 — Gemini Neon Review & P0 Data Pipeline Hardening (Free CPU)
- **Runtime:** Google Colab (Free CPU) + local Neon (`Gemini Neon (High)`) review subagent
- **Compute Units Spent:** `0`
- **Critical catches verified empirically:**
  1. **AnnoMI quality contamination:** `to-be/annomi-...` dropped `mi_quality`, mixing **23 deliberately `low`-quality** MI sessions with **110 `high`-quality** sessions. Switched to official `uccollab/AnnoMI` (`AnnoMI-full.csv`).
  2. **`<think>` format collision:** Separated `SYSTEM_PROMPT_THINK` (`OpenR1-Psy`, stores `reasoning_content` for native chat-template rendering) from `SYSTEM_PROMPT_DIRECT` (`AnnoMI` & `PsyCoPref`).
  3. **`PsyCoPref` filter & length bias:** Verified minimum margin in train is **`7.0`** (old `margin >= 4` was a no-op), and p90 `chosen/rejected` length ratio is **`4.42x`** (p99 **`13.06x`**!). Hardened `scripts/prepare_data.py` with `chosen_safety >= 4`, `chosen_safety >= rejected_safety`, `chosen_avg >= 4.0`, `margin >= 8.0`, protected-dimension floor, `len_ratio in [0.5, 1.8]`, top-1 deduplication per `ID`, cross-dataset test leakage check, and fixed-seed shuffling.
  4. **`CBT-Bench` keys:** `distortions_test` (146) and `core_major_test` (184) include labels locally; `qa_test` (220) omits the answer key (evaluated via official Space).
  5. **Licensing:** Noted `PsyCoPref` is `CC-BY-NC-4.0` (non-commercial) in `README.md`.
- **Next:** Re-run hardened `scripts/prepare_data.py` on Colab CPU, then switch Colab to **L4** for `PsyLLM-8B` baseline eval and monitor CCU usage.

### 2026-12-20 — Data Prep v2 Run (Free CPU, Post-Neon Fixes)
- **Runtime:** Google Colab (Free CPU)
- **Compute Units Spent:** `0`
- **Verified Outputs (`/content/psyllm_qwen4_data_v2`):**
  - `sft_openr1_think.jsonl`: **18,167** conversations (**692** train-test leaks dropped!)
  - `sft_annomi_high_direct.jsonl`: **110** high-quality MI sessions
  - `eval_annomi_low_negative.jsonl`: **23** low-quality MI sessions (held out for negative eval)
  - `dpo_psycopref_clean_direct.jsonl`: **6,922** unique-ID pairs (**4.9x smaller** than v1's 33,667!)
    - `dropped_leak`: `315`
    - `dropped_safety`: `743`
    - `dropped_quality_or_margin`: `13,488`
    - `dropped_length_ratio`: `9,802`
    - **Avg `len_ratio`:** **`1.10`** (eliminates verbosity hacking)
    - **Avg clinical margin:** **`10.28` / 35**
- **Next:** Save v2 splits to Drive / private HF repo, then switch Colab runtime to **L4** for `PsyLLM-8B` baseline eval and start tracking CCU usage.
