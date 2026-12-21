# 04 — Stage 2 DPO Alignment (`PsyCoPref` + Disjoint Safety Supplement)

**Date:** 2026-12-21 | **Runtime:** Colab `NVIDIA A100-SXM4-40GB` (`~9.59 CCU/hr`) | **CCU Spent:** `41.57` (includes dry runs, Pass 1 ref caching, 409 training steps, and 5×500 held-out evals)

## Goal
Align Stage 1 **`Qwen4-Psy-SFT`** using **single-adapter 2-pass DPO** (no merge/re-quantize noise, no PEFT dual-adapter crash on MoE `target_parameters`) to:
1. Improve clinical procedure quality on `PsyCoPref` (empathy, relevance, clarity, safety, exploration, autonomy, staging).
2. Fix Stage 1's acute crisis-escalation regression (`8/13` Tier-1 red-team hard fails) using a strictly disjoint safety + benign-control preference supplement ([`../../src/safety_dpo_supplement.py`](../../src/safety_dpo_supplement.py)).

## Configuration
- **Base + Adapter:** `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` + Stage 1 `final_adapter` (single adapter `"default"`).
- **Data:** `6,885` clean unique-ID `PsyCoPref` pairs split into **`500` held-out `eval`** + `6,365` train + **`176` disjoint safety/benign-control pairs** (`22 × 8`) = **`6,541` train**.
- **Loss:** `loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.2]` (TRL `1.20.0` native equivalent of `rpo_alpha=0.2`).
- **Optimization:** `lr=5e-6` (cosine), `beta=0.1`, `grad_accum=16` (`409` steps, 1 epoch), `adamw_8bit`, `bf16=True`, `save_steps=50`, `eval_steps=100`, `precompute_ref_batch_size=4`.
- **Peak VRAM:** **`39.05 GB / 40.96 GB`** | **Final `train_loss`:** **`0.3156`** | **Wall time:** `12,366.2s` (~`3.4h` incl. Pass 1).

## Step-0 Parity Verification (Exact Stage 1 Reference)
- `step=1`: `loss=0.9829` (matches `0.6931 + 0.2 * chosen_nll`), `rewards/chosen=-0.0686`, `rewards/rejected=+0.0266` (**`~0.002 nats/token`** BF16 batch-padding noise — proving Pass 1 used Stage 1 SFT and NOT base 4-bit!).

## Held-Out Eval Curve (`500` unseen `PsyCoPref` pairs)
| Eval Step | `eval_loss` | `chosen` | `rejected` | `margin` | `accuracy` | `token_acc` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | `0.2906` | `+1.824` | `-1.935` | `+3.759` | `99.0%` | `0.6760` |
| 200 | `0.2569` | `+2.097` | `-3.132` | `+5.229` | `99.6%` | `0.6785` |
| 300 | `0.2510` | `+2.194` | `-3.556` | `+5.750` | `99.6%` | `0.6795` |
| 400 | `0.2498` | `+2.239` | `-3.581` | `+5.820` | `99.4%` | `0.6798` |
| **409 (final)** | **`0.2494`** | **`+2.242`** | **`-3.591`** | **`+5.833`** | **`99.6%`** | **`0.6802`** |

## Key Engineering Fixes Discovered Along the Way
1. **TRL `1.20.0` API & silent fallback:** `model_adapter_name`, `ref_adapter_name`, and `rpo_alpha` do not exist in `trl 1.20.0`, and `compute_ref_log_probs()` hardcodes `"ref"` (falling back to base 4-bit!). Fixed via `SingleAdapterSFTDPOTrainer` + `loss_type=["sigmoid", "sft"]`.
2. **TRL `1.20.0` `hash_module()` 36B CPU hang:** `hash_module()` copies all 36B params to CPU FP32 and SHA-256 hashes ~145 GB just to name a cache file — bypassed via fast adapter-mtime hash across both `trl.trainer.dpo_trainer` and Unsloth's dynamic compiled module copy.
3. **Qwen4 chat-template parity:** Stage 1 rendered `AnnoMI` direct turns with `Reasoning effort is set to high.` + `<think></think>`. Matched byte-for-byte in Stage 2 DPO.
4. **Qwen3VLProcessor unwrap:** Unwrapped `tokenizer.tokenizer` in both eval and DPO scripts.
5. **Note on `final_adapter/` size:** Saved `adapter_model.safetensors` is `3.5G` (vs Stage 1's `1.8G`, likely fp32 saved weights) + a `ref/` subdir; synced cleanly to `MyDrive/psyllm-qwen4/dpo_ep1/final_adapter/`.
