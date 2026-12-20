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
