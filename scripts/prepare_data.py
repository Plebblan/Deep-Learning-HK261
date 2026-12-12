"""Inspect HAM10000 and create a leakage-free, lesion-level train/val/test split.

Usage (from project root):
    python scripts/prepare_data.py --raw data/raw --out data/splits --seed 42

Requires: pandas, scikit-learn
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def find_images(raw: Path) -> dict:
    """Map image_id -> path across both Kaggle image folders."""
    paths = {}
    for folder in raw.glob("HAM10000_images_part_*"):
        for p in folder.glob("*.jpg"):
            paths[p.stem] = str(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(raw / "HAM10000_metadata.csv")
    paths = find_images(raw)
    meta["path"] = meta["image_id"].map(paths)

    # ---- 1. sanity checks -------------------------------------------------
    missing = meta["path"].isna().sum()
    print(f"Images in metadata: {len(meta)} | image files found: {len(paths)} "
          f"| metadata rows without a file: {missing}")
    assert missing == 0, "Some metadata rows have no image file. Check folder names."
    print(f"Unique lesions: {meta['lesion_id'].nunique()} "
          f"(avg {len(meta)/meta['lesion_id'].nunique():.2f} images per lesion)")
    print("Duplicate image_ids:", meta["image_id"].duplicated().sum())
    print("Missing values per column:\n", meta.isna().sum().to_string(), "\n")

    # A lesion must have exactly one label, otherwise lesion-level stratification breaks
    labels_per_lesion = meta.groupby("lesion_id")["dx"].nunique()
    assert (labels_per_lesion == 1).all(), "Some lesions have conflicting labels."

    # ---- 2. class distribution (put this in the report) -------------------
    dist = meta["dx"].value_counts()
    print("Class distribution (images):")
    print(pd.DataFrame({"count": dist, "percent": (100 * dist / len(meta)).round(2)}), "\n")

    # ---- 3. lesion-level stratified split --------------------------------
    lesions = meta.groupby("lesion_id")["dx"].first().reset_index()
    holdout = args.val_frac + args.test_frac

    train_l, rest_l = train_test_split(
        lesions, test_size=holdout, stratify=lesions["dx"], random_state=args.seed)
    val_l, test_l = train_test_split(
        rest_l, test_size=args.test_frac / holdout,
        stratify=rest_l["dx"], random_state=args.seed)

    split_of = {}
    for name, df in [("train", train_l), ("val", val_l), ("test", test_l)]:
        for lid in df["lesion_id"]:
            split_of[lid] = name
    meta["split"] = meta["lesion_id"].map(split_of)

    # ---- 4. leakage check -------------------------------------------------
    sets = {s: set(meta.loc[meta.split == s, "lesion_id"]) for s in ["train", "val", "test"]}
    assert not (sets["train"] & sets["val"]), "lesion leakage train/val"
    assert not (sets["train"] & sets["test"]), "lesion leakage train/test"
    assert not (sets["val"] & sets["test"]), "lesion leakage val/test"
    print("Leakage check passed: no lesion appears in more than one split.\n")

    # ---- 5. save + report split stats ------------------------------------
    cols = ["lesion_id", "image_id", "dx", "path", "age", "sex", "localization"]
    for s in ["train", "val", "test"]:
        meta.loc[meta.split == s, cols].to_csv(out / f"{s}.csv", index=False)

    summary = pd.crosstab(meta["dx"], meta["split"])[["train", "val", "test"]]
    summary["total"] = summary.sum(axis=1)
    print("Images per class per split:")
    print(summary.to_string())
    print(f"\nSaved train/val/test CSVs to {out}/")


if __name__ == "__main__":
    main()
