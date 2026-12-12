"""Write the exact train/val/test assignment to one portable CSV (no machine-specific paths).

    python scripts/export_split.py            # -> outputs/split_assignment.csv

Columns: image_id, lesion_id, dx, split. Shipped with the code so the split can be checked
without re-running prepare_data.py (which is deterministic for seed 42, but depends on the
installed scikit-learn version).
"""
import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--out", default="outputs/split_assignment.csv")
    args = ap.parse_args()
    parts = []
    for s in ["train", "val", "test"]:
        df = pd.read_csv(Path(args.splits) / f"{s}.csv")[["image_id", "lesion_id", "dx"]]
        df["split"] = s
        parts.append(df)
    all_ = pd.concat(parts, ignore_index=True)
    assert all_["image_id"].is_unique, "an image appears in two splits"
    leak = all_.groupby("lesion_id")["split"].nunique()
    assert (leak == 1).all(), "a lesion appears in more than one split"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    all_.to_csv(args.out, index=False)
    print(all_.groupby(["dx", "split"]).size().unstack().to_string())
    print(f"saved {len(all_)} rows to {args.out}")


if __name__ == "__main__":
    main()
