"""Pre-resize all images once to speed up data loading (JPEG decoding of 600x450 images is the bottleneck).

Reads data/splits/{train,val,test}.csv, writes resized copies to --cache_dir and
rewrites the CSVs' `path` column to point at them (originals are kept as *_orig.csv).

Same resize for every split and every method, so comparisons stay fair.
The train/eval transforms then resize 256 -> 224 as usual.

Usage:
    python scripts/cache_images.py --splits data/splits --cache_dir data/cache_256 --size 256
"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image


def resize_one(args):
    src, dst, size = args
    if not Path(dst).exists():
        Image.open(src).convert("RGB").resize((size, size), Image.BICUBIC).save(dst, quality=95)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--cache_dir", default="data/cache_256")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    splits, cache = Path(args.splits), Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    dfs = {s: pd.read_csv(splits / f"{s}.csv") for s in ["train", "val", "test"]}
    jobs = []
    for df in dfs.values():
        for p in df["path"]:
            jobs.append((p, str(cache / (Path(p).stem + ".jpg")), args.size))

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(resize_one, jobs))
    print(f"Resized {len(jobs)} images to {args.size}x{args.size} in {cache}")

    for s, df in dfs.items():
        orig = splits / f"{s}_orig.csv"
        if not orig.exists():
            shutil.copy(splits / f"{s}.csv", orig)
        df["path"] = df["path"].map(lambda p: str(cache / (Path(p).stem + ".jpg")))
        df.to_csv(splits / f"{s}.csv", index=False)
    print("Rewrote split CSVs (originals saved as *_orig.csv)")


if __name__ == "__main__":
    main()
