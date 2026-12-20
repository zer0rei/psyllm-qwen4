# 02 — Baseline Evaluation (`GMLHUHE/PsyLLM-8B` on L4)

**Date:** 2026-12-20 | **Runtime:** Colab NVIDIA L4 (`23,034 MiB`, `52 GiB` RAM, PyTorch `2.14.1+cu130`)

## What We Ran
1. **Smoke test (`n=8`, `enable_thinking=True`, `max_new_tokens=1024`):**
   - Loaded `GMLHUHE/PsyLLM-8B` (`bf16`) in `97.2s`, **`16.38 GB` VRAM**.
   - **Important bug caught:** `PsyLLM-8B` often runs >1,024 tokens inside `<think>` without closing `</think>`, which originally leaked reasoning text into label extraction. Fixed `parse_think_and_content()` in [`../../src/eval_cbt_bench.py`](../../src/eval_cbt_bench.py) to return empty visible output when `<think>` is unclosed.
2. **Full `DIRECT` baseline (`enable_thinking=False`, `max_new_tokens=128`, `batch_size=32`, greedy):**

| Task | `n` | Micro F1 | Macro F1 | Exact Match | Mean Vis Tok | Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `distortions_test` | 146 | **`0.3938`** | **`0.3811`** | **`0.0000`** | `26.9` | `35.3s` |
| `core_major_test` | 184 | **`0.7296`** | **`0.7223`** | **`0.1630`** | `12.4` | `23.9s` |

3. **`THINK`-mode slice (`n=24`, `enable_thinking=True`, `max_new_tokens=1536`):**
   - `distortions_test`: **`micro_f1 = 0.4429`** (+`0.0491` over direct!), `macro_f1 = 0.3911`, `exact = 0.0000`, `mean_think_tokens = 795.0`, `mean_visible_tokens = 19.3`, **`truncated = 3/24`**, `time = 187.7s`.
   - **Research takeaway:** Explicit `<think>` reasoning gave a **~+5 pt micro F1 boost** on identifying cognitive distortions, but cost ~30× more tokens and still truncated on 12.5% of examples!

## What We Learned
- **Exact JSON compliance in direct mode is clean** (`12–27` tokens!), and total eval time for all 330 items is under **1 minute** on L4!
- **`distortions_test` has massive headroom** (`micro_f1 = 0.3938`, `exact = 0.00`) — a great target to beat with **`Qwen4-35B-A3B`** + clinical procedure alignment!
- **`core_major_test` is already decent** (`micro_f1 = 0.7296`) — we'll watch it carefully for any alignment tax during DPO.
