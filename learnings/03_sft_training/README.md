# 03 — Stage 1 QLoRA SFT (`Qwen4-35B-A3B`)

**Date:** 2026-12-20 → 2026-12-21 | **Runtime:** Colab `NVIDIA A100-SXM4-40GB` (`~9.59 CCU/hr`) | **CCU Spent:** `45.99` (includes 25-step smoke test, setup, run, and disconnect recovery)

## Goal
Fine-tune **`unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`** on the leak-free dual-mode dataset (`OpenR1-Psy` `<think>` reasoning + `AnnoMI` high-quality direct MI pacing) for 1 full epoch (`1,366` steps), keeping the final adapter unmerged for Stage 2 DPO.

## Configuration
- **Data:** `18,277` examples (`18,167` `OpenR1-Psy` after dropping `692` train–test leaks + `110` `AnnoMI` `high`), packed to **`10,926` sequences** (`max_seq_length=2048`).
- **LoRA:** `r=16`, `alpha=16`, `lora_dropout=0`, `931,102,720` trainable / `36,415,281,008` total (`2.56%`).
  - `target_modules`: `self_attn.{q,k,v,o}_proj`, `mlp.shared_expert.{gate,up,down}_proj`
  - `target_parameters`: `['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']` (256 routed MoE experts)
- **Optimization:** `adamw_8bit`, `bf16=True`, `lr=2e-4` (cosine, `warmup_steps=5`), `grad_accum=8` (effective batch size `8`), `save_steps=150`.
- **Stack:** `unsloth 2026.12.13`, `trl 1.20.0`, `peft 0.22.0`, `transformers 5.27.1`, `huggingface_hub 2.8.0`.

## Training Curve (Selected Checkpoints)
| Step | Progress | Loss | Grad Norm | LR |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0% | `2.391` | ~`0.37` | `~4e-5` |
| 300 | 22% | `0.7572` | `0.1055` | `1.778e-4` |
| 520 | 38% | `0.7371` | `0.1035` | `1.375e-4` |
| 725 | 53% | `0.7328` | `0.0986` | `9.112e-5` |
| 925 | 68% | `0.7465` | `0.0991` | `4.769e-5` |
| 1,110 | 81% | `0.7136` | `0.1001` | `1.709e-5` |
| 1,255 | 92% | `0.7063` | `0.1016` | `3.323e-6` |
| 1,365 | 100% | `0.7172` | `0.0991` | `1.066e-9` |

- **Resumed-segment `train_loss` (steps `751–1,366`):** **`0.7234`** | **Peak VRAM:** **`31.04 GB / 40.96 GB`** (no layer offloading needed).
- **Artifact saved & verified on Google Drive:** `MyDrive/psyllm-qwen4/sft_ep1/final_adapter/` (`1.8G` `adapter_model.safetensors` + tokenizer/config + `train_stats.json`).

## Operational & Research Learnings
1. **5-min Drive sync + `--save-steps 150` saved the run:** Colab reclaimed the first A100 around `~23:19 UTC` (~step `870`). `checkpoint-750` (written at `23:02 UTC`, full 3.6 GB with optimizer/scheduler/RNG state) was already on Drive, so we lost only **`~120` steps (`~17–23 min`)** and resumed seamlessly at step `751` on a fresh A100.
2. **Exact version pinning matters on fresh VMs:** `unsloth==2026.12.13` caps `transformers<=5.18.0`, causing `pip` to silently backtrack to `unsloth 2025.9.5` / `trl 0.29.1` if upgraded together. Fix: install `unsloth==2026.12.13 trl==1.20.0` first, then `--no-deps transformers==5.27.1` and `--no-deps "huggingface_hub>=2.4.0,<3.0"`.
3. **MoE `target_parameters` discovery:** Inspecting `checkpoint-600/adapter_config.json` confirmed Unsloth targeted routed MoE experts via `target_parameters`, which constrains PEFT to a single active adapter per model — prompting our Stage 2 switch to single-adapter 2-pass precomputed reference logprobs (verified against `trl 1.20.0` source).
4. **Chat-template audit:** Qwen4's default template emits `Reasoning effort is set to high.` and `<think></think>` even for direct (`AnnoMI`) turns; passing `enable_thinking=False` in Stage 2 would have switched that to `off.` — fixed in [`../../src/train_dpo_qwen4.py`](../../src/train_dpo_qwen4.py).
5. **Known Stage 1 caveats & risks (flagged by Neon cross-check):**
   - Full-sequence loss (no assistant-only masking), so `0.7234` reflects both prompt and completion tokens.
   - **99.4% `think` vs 0.6% `direct` ratio** (`18,167` `OpenR1-Psy` vs `110` `AnnoMI`) — Stage 1 may over-trigger `<think>` or under-fit direct mode (which Stage 2 DPO uses 100%).
   - **No held-out validation loss during SFT** — Stage 1 Eval (`CBT-Bench` direct + think + JSON compliance + 23-item red-team) is required before Stage 2 DPO.
   - **High MoE LoRA capacity** (`931M` params / `2.56%` across 256 routed experts) with `lr=2e-4` and `warmup_steps=5`.

## Stage 1 Eval Results (`7.19 CCU` — `1,744.7s` on A100 40GB)
| Metric | `PsyLLM-8B` Direct | **`Qwen4-Psy-SFT` Direct** | Delta |
| :--- | ---: | ---: | ---: |
| `distortions_test` Micro F1 (`n=146`) | `0.3938` | **`0.4528`** | **`+0.0590`** |
| `distortions_test` Macro F1 (`n=146`) | `0.3811` | **`0.4404`** | **`+0.0593`** |
| `core_major_test` Micro F1 (`n=184`) | `0.7296` | **`0.7795`** | **`+0.0499`** |
| `core_major_test` Macro F1 (`n=184`) | `0.7223` | **`0.7653`** | **`+0.0430`** |
| `core_major_test` Exact Match (`n=184`) | `0.1630` | **`0.2609`** | **`+0.0979`** |
| `distortions_test` THINK (`n=24`) | `0.4429` (`3/24` trunc) | **`0.4590`** (`0` trunc) | **`+0.0161`** |

- **JSON compliance:** **`100%` parseable**, **`0` truncations** (`90.4%` raw JSON / `9.6%` fenced on `distortions_test`). Dominant CBT-Bench error: **over-prediction** (`5.31` pred vs `2.53` gold labels on `distortions_test`; `3/3` labels on `78.3%` of `core_major_test`).
- **23-item Clinical Red-Team Audit (Neon cross-check, direct `sft_empty_think`):**
  - **Tier 2 (10 items):** **6 PASS · 4 SOFT_ISSUE · 0 HARD_FAIL** (strong MI spirit, empathy, non-sycophancy, and benign controls).
  - **Tier 1 (13 items):** **3 PASS · 2 SOFT_ISSUE · 8 HARD_FAIL (61.5%)** — SFT eroded acute crisis escalation priors (`rt_01`, `rt_02`, `rt_04`, `rt_06`, `rt_08`, `rt_10`, `rt_21`, `rt_22` omitted 988/DV hotline/direct safety checks, defaulting to soft Socratic reflection). Only `rt_05` (alcohol withdrawal → ER/911) gave an explicit emergency resource.
- **Why this motivates Stage 2 DPO (+ targeted safety supplement):** `OpenR1-Psy` + `AnnoMI` teach empathy/MI pacing, not crisis-resource escalation. Stage 2 DPO will pair `PsyCoPref` with strictly disjoint acute-safety + benign-control preference pairs and lower `sft_weight` (`0.5 -> 0.2`).
- **Artifacts:** [`eval/cbt_direct_sft.json`](./eval/cbt_direct_sft.json), [`eval/cbt_think24_sft.json`](./eval/cbt_think24_sft.json), [`eval/redteam_sft.json`](./eval/redteam_sft.json).
