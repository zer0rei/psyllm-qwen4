# Learnings & Experiment Process

Each step we run gets its own folder containing:
- `README.md` — What we did, why we did it, what we learned, and CCU spent.
- Python scripts used in that step.
- Artifacts / JSON stats generated during that step.

| Step | Folder | Runtime | CCU Spent | Key Takeaway |
| :--- | :--- | :--- | ---: | :--- |
| 01 | [`01_dataset_audit/`](./01_dataset_audit/) | Colab Free CPU | `0` | All 5 HF datasets are public; `PsyCoPref` has 7 clinical scores |
| 02 | [`02_neon_review_and_fixes/`](./02_neon_review_and_fixes/) | Neon Subagent + CPU | `0` | Caught 23 bad `AnnoMI` sessions, `<think>` mismatch, 4.42× length bias |
| 03 | [`03_data_prep_v2/`](./03_data_prep_v2/) | Colab Free CPU | `0` | Removed 1,007 leaked rows; cut DPO to 6,922 crisp balanced pairs |
