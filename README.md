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

## Datasets & Licensing Notes
| Role | Dataset | Size (Verified) | License / Caveat |
| :--- | :--- | :--- | :--- |
| Stage 1 SFT (Reasoning, `think` mode) | [`GMLHUHE/OpenR1-Psy`](https://huggingface.co/datasets/GMLHUHE/OpenR1-Psy) | 18,859 train / 450 test | Derived from Reddit UGC (`LRF`, `Identifying Depression`, `Dreaddit`); do not redistribute raw dumps |
| Stage 1 SFT (MI Pacing, `direct` mode) | [`uccollab/AnnoMI`](https://github.com/uccollab/AnnoMI) (`AnnoMI-full.csv`) | **110 `high`** train / **23 `low`** negative eval | Official source retains `mi_quality` (HF mirror `to-be/...` drops it) |
| Stage 2 DPO (Procedure, `direct` mode) | [`Psychotherapy-LLM/PsyCoPref`](https://huggingface.co/datasets/Psychotherapy-LLM/PsyCoPref) | 34,329 train → ~5K–9K clean unique-ID pairs / 2,324 test | **`CC-BY-NC-4.0` (Non-Commercial)** — Stage 2 DPO weights inherit non-commercial terms |
| Held-out Eval | [`Psychotherapy-LLM/CBT-Bench`](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | `distortions_test` (146), `core_major_test` (184), `qa_test` (220, keys on official Space) | Research benchmark |

## Repository Structure
- `src/` — Clean, reusable end-result code (`prepare_data.py`, and later training, eval, and export pipelines).
- `learnings/` — Step-by-step process & lab journal (one folder per step with `README.md`, scripts used, and generated artifacts/stats). See [`learnings/README.md`](./learnings/README.md).
- `configs/experiment_plan.yaml` — Experiment plan, splits, and compute budget.
- `eval/rubric.md` — Evaluation protocol comparing Base Qwen4, PsyLLM-8B, SFT, and SFT+DPO.

## Compute Split (Colab)
- **Free CPU:** Data audit, cleaning, deduplication, formatting, rubric prep.
- **A100 80 GB High-RAM:** `Qwen4-35B-A3B` QLoRA SFT, DPO, and GGUF export.
- **L4 24 GB:** `PsyLLM-8B` baseline eval and `CBT-Bench` grading.
