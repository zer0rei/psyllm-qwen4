# Experiment Log

Running lab notebook for **PsyLLM-Qwen4**. Every run should record: date, runtime/GPU, dataset slice, hyperparameters, compute units spent (approx.), and metrics.

## Entries

### 2026-12-20 — Environment & Dataset Audit
- **Runtime:** Google Colab (Free CPU, Python `3.13.18`, 12 GiB RAM, 115.6 GB free disk).
- **Compute Units Spent:** `0`
- **Result:** Confirmed all 5 Hugging Face datasets are public (`gated=False`). Documented schemas and split counts in [`01_dataset_audit.md`](./01_dataset_audit.md).
- **Next:** Run `scripts/prepare_data.py` to build clean SFT, filtered DPO, and Eval splits saved to Google Drive.
