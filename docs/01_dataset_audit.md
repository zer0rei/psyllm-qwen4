# Dataset Audit (Step 1)

Verified on **2026-12-20** via Google Colab CPU runtime (`datasets` + `huggingface_hub`). All 5 candidate datasets are **public and non-gated**.

## 1. `GMLHUHE/OpenR1-Psy`
- **Splits:** `train`: `18,859`, `test`: `450`
- **Columns:** `post_id`, `conversation`, `file`
- **Nested turn keys (`conversation[i]`):** `counselor_content`, `counselor_think`, `patient`, `round`
- **Notes:** Primary source of explicit diagnostic + therapeutic `<think>` reasoning traces grounded in DSM/ICD + CBT/ACT/psychodynamic frameworks. Derived from Reddit posts (`LRF`, `Identifying Depression`, `Dreaddit`).

## 2. `to-be/annomi-motivational-interviewing-therapy-conversations`
- **Splits:** `train`: `133` full sessions
- **Columns:** `id`, `conversations` (list of `{'from': 'gpt'|'human', 'value': ...}`)
- **Notes:** Real expert-annotated Motivational Interviewing transcripts. Small but high-signal for multi-turn pacing and OARS style (note: `from: 'gpt'` is the therapist, `from: 'human'` is the client).

## 3. `Psychotherapy-LLM/PsyCoPref`
- **Splits:** `train`: `34,329`, `test`: `2,324`
- **Columns:** `ID`, `prefID`, `question`, `chosen`, `rejected`, `chosen_model`, `rejected_model`, plus **7 clinical ratings (1–5)** for both `chosen` and `rejected`:
  - `empathy`, `relevance`, `clarity`, `safety`, `exploration`, `autonomy`, `staging`
- **Notes:** Ideal for **Stage 2 DPO**. Because ratings are per-dimension, we can filter out noisy pairs and specifically exclude any pair where `chosen_safety < rejected_safety`.

## 4. `Psychotherapy-LLM/CBT-Bench`
- **Configs inspected:** `qa_test` (`220`), `distortions_test` (`146`), `core_major_test` (`184`), plus `*_seed` and `dp_*` dynamic psychotherapy execution sets.
- **Notes:** Clean held-out benchmark for CBT procedure knowledge (`qa_test`), cognitive distortion tagging (`distortions_test`), and core belief identification (`core_major_test`).

## 5. `ShenLab/MentalChat16K` (Optional backup)
- **Splits:** `train`
- **Columns:** `instruction`, `input`, `output`
- **Notes:** Public and non-gated; held in reserve if broader general counseling coverage is needed.
