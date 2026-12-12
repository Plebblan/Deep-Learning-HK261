"""Aggregate result JSONs into tables (mean +- std over seeds).

    python scripts/aggregate.py --results outputs/results --out outputs/summary.csv

Rare classes are fixed in advance (< 5% of the training set): akiec, df, vasc.
Rare-class F1 / recall = unweighted mean over those three classes.
Runs only need pandas (no torch), so this works on the laptop.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RARE = ["akiec", "df", "vasc"]
ALL = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def load(results_dir):
    rows = []
    for f in sorted(Path(results_dir).glob("*.json")):
        r = json.load(open(f))
        t, pc = r["test"], r["test"]["per_class"]
        row = {
            "method": r["config"]["name"], "seed": r["seed"],
            "params_M": r["params"]["total"] / 1e6,
            "val_macro_f1": r["val"]["macro_f1"],
            "test_macro_f1": t["macro_f1"], "test_bal_acc": t["balanced_acc"],
            "test_acc": t["accuracy"],
            "rare_f1": np.mean([pc[c]["f1"] for c in RARE]),
            "rare_recall": np.mean([pc[c]["recall"] for c in RARE]),
        }
        row.update({f"recall_{c}": pc[c]["recall"] for c in ALL})
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(x):
    n = len(x)
    return f"{x.mean():.3f}" + (f" ± {x.std(ddof=1):.3f}" if n > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--out", default="outputs/summary.csv")
    args = ap.parse_args()

    df = load(args.results)
    if df.empty:
        raise SystemExit(f"No result JSONs in {args.results}")

    main_cols = ["val_macro_f1", "test_macro_f1", "test_bal_acc", "rare_f1", "rare_recall"]
    g = df.groupby("method")
    table = pd.DataFrame({"seeds": g.size(), "params_M": g["params_M"].first().round(1)})
    for c in main_cols:
        table[c] = g[c].apply(fmt)
    print("\n=== Main results (test unless noted; rare = akiec, df, vasc) ===")
    print(table.to_string())

    rec = g[[f"recall_{c}" for c in ALL]].mean().round(3)
    rec.columns = ALL
    print("\n=== Per-class test recall (mean over seeds) ===")
    print(rec.to_string())

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nPer-run rows saved to {args.out}")


if __name__ == "__main__":
    main()
