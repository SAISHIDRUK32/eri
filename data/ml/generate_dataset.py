"""
data/ml/generate_dataset.py — Reproducible CLI script to generate the Part 2 ML dataset.

Usage:
    python data/ml/generate_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from config import ML_DIR, settings
from relevance.dataset_builder import build_and_save_dataset


def main() -> None:
    paths = build_and_save_dataset(
        output_dir=ML_DIR,
        scenarios_per_type=5,
        seed=settings.ml_random_seed,
    )
    for split_name in ("train", "val", "test"):
        df = pd.read_csv(paths[split_name])
        pos = int((df["relevance_label"] == 1).sum())
        neg = int((df["relevance_label"] == 0).sum())
        scenarios = df["scenario_id"].nunique()
        print(
            f"{split_name.upper():5s} | rows={len(df):4d} | scenarios={scenarios:2d} "
            f"| relevant(1)={pos:3d} | irrelevant(0)={neg:3d} | file={paths[split_name]}"
        )


if __name__ == "__main__":
    main()
