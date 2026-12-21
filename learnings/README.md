# Learnings & Experiment Process

Broad milestone folders — each has a `README.md` (what we did, what we learned, CCU spent), scripts used, and generated stats/artifacts.

| Step | Folder | Runtime | CCU Spent | Key Outcome |
| :--- | :--- | :--- | ---: | :--- |
| 01 | [`01_data_and_audit/`](./01_data_and_audit/) | Colab Free CPU | `0` | Clean SFT (18,167 + 110) & DPO (6,922) splits; removed 1,007 leaks & 23 bad MI sessions |
| 02 | [`02_baseline_eval/`](./02_baseline_eval/) | Colab L4 (~12 min) | `0.33` | `PsyLLM-8B` direct: `distortions` F1 **`0.3938`** (`think n=24`: **`0.4429`**), `core_major` F1 **`0.7296`** |
| 03 | [`03_sft_training/`](./03_sft_training/) | Colab A100 40GB | `53.18` | Stage 1 SFT (`45.99`) + Eval (`7.19`): `distortions` F1 **`0.4528`**, `core_major` F1 **`0.7795`**; Tier-1 red-team `8/13` hard fail |
| 04 | [`04_dpo_alignment/`](./04_dpo_alignment/) | Colab A100 40GB | `41.57` | Single-adapter 2-pass DPO (`409` steps, `39.05 GB` VRAM): **`99.6%` eval acc**, `eval_loss 0.2494`, `margin +5.833` |
| 05 | `05_final_eval_and_export/` | *Planned (L4/CPU)* | — | Head-to-head comparison, red-team, GGUF export |
