# PsyLLM-Qwen4

An open research and learning project exploring whether pairing a stronger MoE reasoning backbone (**`Qwen4-35B-A3B`**) with **clinical procedure alignment (SFT + filtered DPO)** can outperform SFT-only psychotherapy research models like [`PsyLLM-8B`](https://github.com/Emo-gml/PsyLLM).

> **Important Safety & Scope Notice:** This is strictly a **research, educational, and clinical-training prototype**. It is **not** a medical device, does not provide clinical diagnoses, and is **not** a replacement for licensed mental health professionals or crisis intervention services.

## Hypothesis
`PsyLLM` (`GMLHUHE/PsyLLM-8B`, `4B`, `1.7B`) demonstrated that explicit diagnostic and therapeutic `<think>` reasoning traces (`OpenR1-Psy`) significantly improve over empathy-only counseling models. However, it:
1. Tops out at an **8B** dense backbone.
2. Uses **SFT only** (no preference alignment against common therapeutic failure modes such as premature advice-giving, sycophantically validating cognitive distortions, poor pacing/staging, or missing safety cues).

We test two upgrades:
1. **Backbone:** `Qwen4-35B-A3B` (~35B total / ~3.8B active MoE) via Unsloth QLoRA.
2. **Alignment:** **Stage 1 SFT** (`OpenR1-Psy` + `AnnoMI` multi-turn pacing) followed by **Stage 2 DPO** on high-margin clinical preference pairs from `PsyCoPref` (7 scored dimensions: empathy, relevance, clarity, safety, exploration, autonomy, staging).

## Datasets (All Public / Non-Gated on Hugging Face)
| Role | Dataset | Size (Verified) |
| :--- | :--- | :--- |
| Stage 1 SFT (Reasoning) | [`GMLHUHE/OpenR1-Psy`](https://huggingface.co/datasets/GMLHUHE/OpenR1-Psy) | 18,859 train / 450 test |
| Stage 1 SFT (MI Pacing) | [`to-be/annomi-motivational-interviewing-therapy-conversations`](https://huggingface.co/datasets/to-be/annomi-motivational-interviewing-therapy-conversations) | 133 full sessions |
| Stage 2 DPO (Procedure) | [`Psychotherapy-LLM/PsyCoPref`](https://huggingface.co/datasets/Psychotherapy-LLM/PsyCoPref) | 34,329 train / 2,324 test |
| Held-out Eval | [`Psychotherapy-LLM/CBT-Bench`](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | `qa_test` (220), `distortions_test` (146), `core_major_test` (184) |

## Repository Structure
- `configs/experiment_plan.yaml` — Experiment plan, splits, and compute budget.
- `docs/01_dataset_audit.md` — Verified dataset schemas, row counts, and notes.
- `docs/experiment_log.md` — Chronological log of every run, config, and result.
- `eval/rubric.md` — Evaluation protocol comparing Base Qwen4, PsyLLM-8B, SFT, and SFT+DPO.
- `scripts/prepare_data.py` — Reproducible data cleaning and formatting pipeline.

## Compute Split (Colab)
- **Free CPU:** Data audit, cleaning, deduplication, formatting, rubric prep.
- **A100 80 GB High-RAM:** `Qwen4-35B-A3B` QLoRA SFT, DPO, and GGUF export.
- **L4 24 GB:** `PsyLLM-8B` baseline eval and `CBT-Bench` grading.
