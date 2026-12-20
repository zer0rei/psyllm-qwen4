# Learnings & Experiment Process

Broad milestone folders — each has a `README.md` (what we did, what we learned, CCU spent), scripts used, and generated stats/artifacts.

| Step | Folder | Runtime | CCU Spent | Key Outcome |
| :--- | :--- | :--- | ---: | :--- |
| 01 | [`01_data_and_audit/`](./01_data_and_audit/) | Colab Free CPU | `0` | Clean SFT (18,167 + 110) & DPO (6,922) splits; removed 1,007 leaks & 23 bad MI sessions |
| 02 | [`02_baseline_eval/`](./02_baseline_eval/) | Colab L4 (~10 min) | *log exact* | `PsyLLM-8B` direct: `distortions_test` F1 **`0.3938`**, `core_major_test` F1 **`0.7296`** |
| 03 | `03_sft_training/` | *Next (A100 80GB High-RAM)* | — | Stage 1 QLoRA SFT on `Qwen4-35B-A3B` |
| 04 | `04_dpo_alignment/` | *Planned (A100)* | — | Stage 2 DPO on clean `PsyCoPref` |
| 05 | `05_final_eval_and_export/` | *Planned (L4/CPU)* | — | Head-to-head comparison, red-team, GGUF export |
