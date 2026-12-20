"""Step 02: Empirically verify P0 issues flagged by Gemini Neon review."""
import pandas as pd
from datasets import load_dataset

# 1) Official AnnoMI mi_quality breakdown
df_mi = pd.read_csv("https://raw.githubusercontent.com/uccollab/AnnoMI/main/AnnoMI-full.csv")
print("uccollab/AnnoMI shape:", df_mi.shape)
print("mi_quality by transcript:\n", df_mi.groupby("transcript_id")["mi_quality"].first().value_counts())

# 2) CBT-Bench label presence check
for cfg in ["qa_seed", "qa_test", "distortions_seed", "distortions_test", "core_major_seed", "core_major_test"]:
    ds = load_dataset("Psychotherapy-LLM/CBT-Bench", cfg, split="train")
    print(f"CBT-Bench {cfg:18s}: n={len(ds):3d}, cols={list(ds.column_names)}")

# 3) PsyCoPref margin & length-ratio audit
DIMS = ["empathy", "relevance", "clarity", "safety", "exploration", "autonomy", "staging"]
df_p = load_dataset("Psychotherapy-LLM/PsyCoPref", split="train").to_pandas()
c_sum = sum(df_p[f"chosen_{d}_rating"] for d in DIMS)
r_sum = sum(df_p[f"rejected_{d}_rating"] for d in DIMS)
df_p["margin"] = c_sum - r_sum
df_p["len_ratio"] = df_p["chosen"].str.len() / df_p["rejected"].str.len().clip(lower=1)
print("Unique IDs:", df_p["ID"].nunique(), "/ total rows:", len(df_p))
print("Margin quantiles:", df_p["margin"].quantile([0.0, 0.25, 0.5, 0.75, 0.95, 1.0]).to_dict())
print("Length ratio quantiles:", df_p["len_ratio"].quantile([0.1, 0.5, 0.9, 0.95, 0.99]).round(2).to_dict())
