"""Step 01: Inspect candidate Hugging Face datasets (CPU-only, streaming first)."""
import json
from huggingface_hub import HfApi
from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

CANDIDATES = [
    "GMLHUHE/OpenR1-Psy",
    "to-be/annomi-motivational-interviewing-therapy-conversations",
    "Psychotherapy-LLM/PsyCoPref",
    "Psychotherapy-LLM/CBT-Bench",
    "ShenLab/MentalChat16K",
]

api = HfApi()
print("=== HUB METADATA ===")
for repo in CANDIDATES:
    info = api.dataset_info(repo)
    print(f"OK | {repo} | gated={getattr(info, 'gated', False)} | downloads={getattr(info, 'downloads', 0)}")

print("\n=== CONFIGS & SPLITS ===")
for repo in CANDIDATES:
    configs = get_dataset_config_names(repo)
    print(f"\nDATASET: {repo} | configs={configs[:6]}")
    for cfg in configs[:5]:
        splits = get_dataset_split_names(repo, cfg)
        ds = load_dataset(repo, cfg, split=splits[0], streaming=True)
        row = next(iter(ds))
        print(f"  {cfg} ({splits}) -> cols={list(row.keys())}")
