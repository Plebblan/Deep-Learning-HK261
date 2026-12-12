"""Figure of the row-normalised test confusion matrices (plain KD vs class-aware KD), summed over seeds.

    python scripts/plot_confusion.py            # -> outputs/confusion.pdf   (Fig. 3 of the report)

Reads outputs/results/*.json only (no GPU, no data needed); also prints the largest off-diagonal rates.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def summed_cm(results, name, seeds):
    return sum(np.array(json.load(open(Path(results) / f"{name}_seed{s}.json"))["test"]["confusion_matrix"])
               for s in seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="outputs/confusion.pdf")
    args = ap.parse_args()

    runs = [("student_kd", "Plain KD"), ("student_ckd", "Class-aware KD")]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for a, (name, title) in zip(ax, runs):
        cm = summed_cm(args.results, name, args.seeds)
        n = cm / cm.sum(1, keepdims=True)
        a.imshow(n, cmap="Blues", vmin=0, vmax=1)
        for i in range(7):
            for j in range(7):
                a.text(j, i, f"{n[i, j]:.2f}", ha="center", va="center", fontsize=6,
                       color="white" if n[i, j] > .5 else "black")
        a.set_xticks(range(7), CLASSES, rotation=45, fontsize=7)
        a.set_yticks(range(7), CLASSES, fontsize=7)
        a.set_title(title, fontsize=9); a.set_xlabel("predicted", fontsize=8); a.set_ylabel("true", fontsize=8)
        off = sorted(((n[i, j], CLASSES[i], CLASSES[j]) for i in range(7) for j in range(7) if i != j), reverse=True)[:3]
        print(title, "largest confusions:", [f"{t}->{p} {v:.3f}" for v, t, p in off])
    plt.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
