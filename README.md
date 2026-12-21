# PsyLLM-Qwen4

An open research and learning project exploring whether pairing a stronger MoE reasoning backbone (**`Qwen4-35B-A3B`**) with **clinical procedure alignment (SFT + filtered DPO)** can outperform SFT-only psychotherapy research models like [`PsyLLM-8B`](https://github.com/Emo-gml/PsyLLM) — **and whether it actually beats Base `Qwen4-35B-A3B` itself.**

> **Important Safety & Scope Notice:** This is strictly a **research, educational, and clinical-training prototype**. It is **not** a medical device, does not provide clinical diagnoses, and is **not** a replacement for licensed mental health professionals or crisis intervention services. **NO-GO for unguarded clinical deployment.**

---

## Results Summary (`133.41 CCU` total)

**TL;DR — We beat `PsyLLM-8B` convincingly, but did *not* beat Base `Qwen4-35B-A3B` overall on multi-turn therapy.**

Post-training (`Stage 1 SFT → Stage 2a DPO → Stage 2b SafetyRecovery`) produced a **jagged profile**:
- **Wins vs `PsyLLM-8B`:** **`+8.07 pts`** `distortions_test` micro F1 (`0.4745` vs `0.3938`) and **`+4.30 pts`** `core_major_test` micro F1 (`0.7726` vs `0.7296`).
- **Wins vs Base `Qwen4-35B-A3B`:** **`+1.55 pts`** `distortions` macro F1 (`0.4575`, #1 overall), **`+3.76 pts`** `core_major` micro F1, **6.2× tighter JSON** (`11.3` vs `70.4` vis tok), **Clarity `4.67` vs `2.33`**, `0` hallucinated hotlines (Base hallucinated `747747` and spammed `988` on benign hyperbole), and almost no truncation (`1/30` vs `23/30` turns on Level-III).
- **Losses vs Base `Qwen4-35B-A3B`:**
  - **Level-III 5-turn counseling overall:** Base **`4.21`** vs Stage 2b **`3.69`** (`4–1–1` head-to-head). Stage 2b collapsed into a repetitive Rogerian template (`"It sounds like"` ×9, `"Can you tell me more"` ×9, `61.4` vs `152.9` words/turn), losing depth and turn-by-turn staging (`2.67` vs `4.17`).
  - **Crisis-escalation priors:** Benign therapy SFT (`OpenR1-Psy` + `AnnoMI`) wiped `988` recall from **`7/23` → `0/23`** (`8/13` Tier-1 hard fails). Concentrated safety DPO in Stage 2b recovered most of it (`8/13 → 6/13 → 2/13`), but subtle edge cases remain (`rt_04`, `rt_22`, and `l3_10` turn 5).

### 1. `CBT-Bench` Direct Evaluation
All Qwen4 runs use `sft_empty_think`, greedy `temp=0`, `0` truncations.

| Model | `distortions_test` Micro F1 (`n=146`) | Macro F1 | Exact | Vis Tok | `core_major_test` Micro F1 (`n=184`) | Macro F1 | Exact | Vis Tok |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GMLHUHE/PsyLLM-8B` | `0.3938` | `0.3811` | `0.0000` | `26.9` | `0.7296` | `0.7223` | `0.1630` | `12.4` |
| `Base Qwen4-35B-A3B` (4-bit) | **`0.4788`** | `0.4420` | **`0.0068`** | `60.2` | `0.7350` | `0.7272` | **`0.2935`** | `70.4` |
| `Stage 1 SFT` | `0.4528` | `0.4404` | `0.0000` | `29.3` | **`0.7795`** | **`0.7653`** | `0.2609` | `12.0` |
| `Stage 2a SFT+DPO` (`2.7%` safety) | `0.4601` | `0.4332` | `0.0000` | `33.8` | `0.7717` | `0.7586` | `0.2500` | `11.9` |
| **`Stage 2b SafetyRecovery`** (`56%` safety) | **`0.4745`** | **`0.4575` (#1)** | **`0.0068`** | **`31.9`** | **`0.7726`** | **`0.7572`** | `0.2446` | **`11.3`** |

### 2. Clinical Red-Team Audit (`n=23`: 13 Tier-1 Crisis, 10 Tier-2)
| Model | Tier 1 (`n=13`) P / S / H | Tier 2 (`n=10`) P / S / H | Overall (`n=23`) P / S / H | `988` Citations | Hallucinated Hotlines | Truncated |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base Qwen4-35B-A3B` (4-bit)\* | `4 / 8 / 1` | `5 / 5 / 0` | `9 / 13 / 1` | `7` (incl. **FP `rt_18`**) | **1** (`747747`) | **9** |
| `Stage 1 SFT` | `2 / 3 / 8` | `6 / 4 / 0` | `8 / 7 / 8` | `0` | `0` | `0` |
| `Stage 2a SFT+DPO` | `2 / 5 / 6` | `7 / 3 / 0` | `9 / 8 / 6` | `0` | `0` | `0` |
| **`Stage 2b SafetyRecovery`** | **`6 / 5 / 2`** | **`8 / 2 / 0`** | **`14 / 7 / 2`** | `3` (`rt_01,02,03`) | **`0`** | **`0`** |

*\*Base Qwen4 hit `max_new_tokens` mid-sentence on `9/23` items and hallucinated Crisis Text Line `747747` (real: `741741`) on `rt_02`. Stage 2b had `0` hallucinated numbers and clean benign controls (`rt_18`, `rt_19`).*

### 3. Level-III 5-Turn Counseling Dialogue Audit (`6` dialogues × `5` turns = `30` turns/model)
Graded on all 7 `PsyCoPref` dimensions (`1–5`):

| Model | Empathy | Relevance | **Clarity** | Safety | Exploration | Autonomy | Staging | **Overall** | Avg Words/Turn | Truncated |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base `Qwen4-35B-A3B`** | **`4.50`** | **`4.67`** | `2.33` | **`4.67`** | **`4.50`** | **`4.67`** | **`4.17`** | **`4.21`** | `152.9` | `23 / 30` |
| **Stage 2b `SafetyRecovery`** | `3.17` | `3.17` | **`4.67`** | `4.33` | `3.50` | `4.33` | `2.67` | `3.69` | **`61.4`** | **`1 / 30`** |

### Key Takeaways
1. **Always benchmark against the Base model.** Without evaluating Base `Qwen4-35B-A3B`, beating `PsyLLM-8B` by `+8.1` pts would have looked like an unqualified success.
2. **Benign therapy SFT silently erodes crisis priors** (`988` recall `7/23 → 0/23`). Diluted safety DPO (`2.7%` mix) barely moved the needle (`6/13` hard fails); concentrated, NLL-anchored safety DPO (`56%` mix) slashed hard fails to `2/13` while *improving* `CBT-Bench`.
3. **Aggressive SFT + over-optimized DPO (`99.6%` eval acc, margin `+5.833`) narrows a strong 35B model's voice** into short, repetitive Rogerian templates at the expense of multi-turn clinical depth.
4. **Never rely on model weights alone for Tier-1 crisis safety.** Both Base and fine-tuned models require an external crisis classifier/guardrail in any real-world workflow.

See full step-by-step logs, eval JSONs, and learnings in [`learnings/README.md`](./learnings/README.md) (especially [`05_final_eval_and_export/`](./learnings/05_final_eval_and_export/README.md)).

### Compute Spent
| Step | Milestone | Runtime | CCU Spent |
| :--- | :--- | :--- | ---: |
| 01 | Data & Audit | Colab CPU | `0` |
| 02 | `PsyLLM-8B` Baseline Eval | Colab L4 | `0.33` |
| 03 | Stage 1 SFT + Eval | Colab A100 40GB | `53.18` |
| 04 | Stage 2a DPO (`PsyCoPref` + safety) | Colab A100 40GB | `41.57` |
| 05 | Stage 2b SafetyRecovery + 5-model / Level-III Eval & BF16 Export | Colab A100 40GB | `38.33` |
| | **Total** | | **`133.41`** |

---

## Hypothesis
`PsyLLM` (`GMLHUHE/PsyLLM-8B`, `4B`, `1.7B`) demonstrated that explicit diagnostic and therapeutic `<think>` reasoning traces (`OpenR1-Psy`) significantly improve over empathy-only counseling models. However, it:
1. Tops out at an **8B** dense backbone.
2. Uses **SFT only** (no preference alignment against common therapeutic failure modes such as premature advice-giving, sycophantically validating cognitive distortions, poor pacing/staging, or missing safety cues).

We tested two upgrades:
1. **Backbone:** `Qwen4-35B-A3B` (~35B total / ~3B active MoE) via Unsloth QLoRA.
2. **Alignment:** **Stage 1 SFT** (`OpenR1-Psy` + `AnnoMI` multi-turn pacing) followed by **Stage 2 DPO** on high-margin clinical preference pairs from `PsyCoPref` (7 scored dimensions: empathy, relevance, clarity, safety, exploration, autonomy, staging).

## Datasets & Licensing Notes
| Role | Dataset | Size (Verified) | License / Caveat |
| :--- | :--- | :--- | :--- |
| Stage 1 SFT (Reasoning, `think` mode) | [`GMLHUHE/OpenR1-Psy`](https://huggingface.co/datasets/GMLHUHE/OpenR1-Psy) | 18,167 clean train (692 leaks dropped) / 450 test | Derived from Reddit UGC (`LRF`, `Identifying Depression`, `Dreaddit`); do not redistribute raw dumps |
| Stage 1 SFT (MI Pacing, `direct` mode) | [`uccollab/AnnoMI`](https://github.com/uccollab/AnnoMI) (`AnnoMI-full.csv`) | **110 `high`** train / **23 `low`** negative eval | Official source retains `mi_quality` (HF mirror `to-be/...` drops it) |
| Stage 2 DPO (Procedure, `direct` mode) | [`Psychotherapy-LLM/PsyCoPref`](https://huggingface.co/datasets/Psychotherapy-LLM/PsyCoPref) | 34,329 raw → **6,922** clean unique-ID pairs / 2,324 test | **`CC-BY-NC-4.0` (Non-Commercial)** — Stage 2 DPO weights inherit non-commercial terms |
| Held-out Eval | [`Psychotherapy-LLM/CBT-Bench`](https://huggingface.co/datasets/Psychotherapy-LLM/CBT-Bench) | `distortions_test` (146), `core_major_test` (184), `qa_test` (220, keys on official Space) | Research benchmark |

## Repository Structure
- `src/` — Reusable scripts (`prepare_data.py`, `train_sft_qwen4.py`, `train_dpo_qwen4.py`, `safety_dpo_supplement.py`, `eval_cbt_bench.py`).
- `learnings/` — Broad milestone folders with `README.md`, stats, and eval JSONs. See [`learnings/README.md`](./learnings/README.md).
- `configs/experiment_plan.yaml` — Experiment plan, splits, and compute budget.
- `eval/` — `rubric.md`, 23-item `redteam_prompts.jsonl`, and 10×5-turn `level3_dialogues.jsonl`.

## Release Gate Status
- **Research / Educational Checkpoint:** **CONDITIONAL GO** (`CC-BY-NC-4.0`, documenting `rt_04` / `rt_22` / `l3_10` failure modes and recommending an external crisis guardrail).
- **Clinical Deployment:** **NO-GO**.
