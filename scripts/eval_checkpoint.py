"""Re-evaluate saved checkpoints WITHOUT training and compare with the stored results.

    python scripts/eval_checkpoint.py --run student_ckd_seed0
    python scripts/eval_checkpoint.py --all

Needs: data/splits/{train,val,test}.csv (see README), checkpoints/<run>.pt, outputs/results/<run>.json.
The stored JSON was produced by src/train.py with the same checkpoint and the same evaluation
function (src/eval.py), so macro-F1 should match closely; small differences (<~0.005) can appear
on other GPUs/CPUs because evaluation uses mixed precision on CUDA.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data import get_loaders
from src.eval import compute_metrics, predict
from src.models import build_model


def evaluate(result_json, ckpt_dir, device, num_workers):
    r = json.load(open(result_json))
    cfg, seed, run = r["config"], r["seed"], r["run"]
    cfg["data"]["num_workers"] = num_workers
    loaders = get_loaders(cfg, seed)
    m = cfg["model"]
    model = build_model(m["name"], num_classes=7, pretrained=False,
                        drop_rate=m.get("drop_rate", 0.2)).to(device)
    state = torch.load(Path(ckpt_dir) / f"{run}.pt", map_location=device)
    model.load_state_dict(state)
    val = compute_metrics(*predict(model, loaders["val"], device))
    test = compute_metrics(*predict(model, loaders["test"], device))
    return run, r, val, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run name, e.g. student_ckd_seed0")
    ap.add_argument("--all", action="store_true", help="evaluate every run in --results")
    ap.add_argument("--results", default="outputs/results")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()
    if not args.run and not args.all:
        ap.error("give --run NAME or --all")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(Path(args.results).glob("*.json")) if args.all else [Path(args.results) / f"{args.run}.json"]
    print(f"{'run':28s} {'val F1 (stored/new)':>22s} {'test F1 (stored/new)':>22s}  status")
    n_bad = 0
    for f in files:
        run, r, val, test = evaluate(f, args.ckpt_dir, device, args.num_workers)
        dv = abs(val["macro_f1"] - r["val"]["macro_f1"])
        dt = abs(test["macro_f1"] - r["test"]["macro_f1"])
        ok = max(dv, dt) < 0.005
        n_bad += not ok
        print(f"{run:28s} {r['val']['macro_f1']:10.4f}/{val['macro_f1']:.4f} "
              f"{r['test']['macro_f1']:11.4f}/{test['macro_f1']:.4f}  {'ok' if ok else 'DIFFERS'}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
