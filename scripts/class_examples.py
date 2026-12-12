"""Figure of example training images per class (Fig. 2 of the report).

    python scripts/class_examples.py --per_class 4 --seed 0       # -> outputs/class_examples.pdf

Images are drawn at RANDOM (fixed seed) from the TRAIN split, not hand-picked; one column per class.
Uses original-resolution images if cache_images.py created data/splits/train_orig.csv.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--per_class", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/class_examples.pdf")
    args = ap.parse_args()

    orig = Path(args.splits) / "train_orig.csv"
    df = pd.read_csv(orig if orig.exists() else Path(args.splits) / "train.csv")

    n = args.per_class
    fig, ax = plt.subplots(n, len(CLASSES), figsize=(4.8, 0.62 * n + 0.3),
                           gridspec_kw=dict(wspace=0.04, hspace=0.04))
    for c_idx, c in enumerate(CLASSES):
        rows = df[df.dx == c].sample(n, random_state=args.seed)
        for k in range(n):
            a = ax[k, c_idx]
            a.imshow(Image.open(rows.iloc[k]["path"]).convert("RGB"))
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
            if k == 0:
                a.set_title(c, fontsize=8, pad=2)
    plt.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.005)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
