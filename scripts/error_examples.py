"""Per-image test predictions + example figure for the error analysis.

    python scripts/error_examples.py --seed 0

Needs checkpoints/student_kd_seed{S}.pt and checkpoints/student_ckd_seed{S}.pt and data/splits/test.csv.
Writes outputs/test_predictions.csv and outputs/error_examples.pdf.

Selection rule (fixed here, not chosen by eye): row 1 = the 3 melanomas that class-aware KD
predicts as nevus with the HIGHEST confidence; row 2 = the 3 melanomas that class-aware KD
classifies correctly but plain KD misses, with the highest class-aware confidence.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data import CLASSES, HAMDataset, build_transforms
from src.models import build_model

MEL, NV = CLASSES.index("mel"), CLASSES.index("nv")


@torch.no_grad()
def run(name, seed, loader, device):
    model = build_model("mobilenetv3_large_100", 7, pretrained=False, drop_rate=0.2).to(device)
    model.load_state_dict(torch.load(f"checkpoints/{name}_seed{seed}.pt", map_location=device))
    model.eval()
    out = []
    for x, _ in loader:
        out.append(torch.softmax(model(x.to(device)).float(), 1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--splits", default="data/splits")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    csv = Path(args.splits) / "test.csv"
    df = pd.read_csv(csv)
    loader = DataLoader(HAMDataset(csv, build_transforms(224, False)), batch_size=64, shuffle=False)
    p_kd = run("student_kd", args.seed, loader, device)
    p_ck = run("student_ckd", args.seed, loader, device)
    y = df["dx"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    df["pred_kd"] = [CLASSES[i] for i in p_kd.argmax(1)]
    df["conf_kd"] = p_kd.max(1)
    df["pred_ckd"] = [CLASSES[i] for i in p_ck.argmax(1)]
    df["conf_ckd"] = p_ck.max(1)
    Path("outputs").mkdir(exist_ok=True)
    df.to_csv("outputs/test_predictions.csv", index=False)

    # use the original-resolution image if the cached copies were made by cache_images.py
    orig = Path(args.splits) / "test_orig.csv"
    paths = pd.read_csv(orig)["path"].tolist() if orig.exists() else df["path"].tolist()

    wrong = np.where((y == MEL) & (p_ck.argmax(1) == NV))[0]
    wrong = wrong[np.argsort(-p_ck[wrong, NV])][:3]
    fixed = np.where((y == MEL) & (p_ck.argmax(1) == MEL) & (p_kd.argmax(1) != MEL))[0]
    fixed = fixed[np.argsort(-p_ck[fixed, MEL])][:3]

    fig, ax = plt.subplots(2, 3, figsize=(8, 5.6))
    for row, (idx, label) in enumerate([(wrong, "failure"), (fixed, "fixed by class-aware KD")]):
        for col in range(3):
            a = ax[row, col]; a.axis("off")
            if col < len(idx):
                i = idx[col]
                a.imshow(Image.open(paths[i]).convert("RGB"))
                a.set_title(f"true mel | CA-KD: {df.pred_ckd[i]} ({df.conf_ckd[i]:.2f})\n"
                            f"KD: {df.pred_kd[i]} ({df.conf_kd[i]:.2f})  [{df.image_id[i]}]", fontsize=7)
        ax[row, 0].text(-0.02, 0.5, label, transform=ax[row, 0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=8)
    plt.tight_layout(); plt.savefig("outputs/error_examples.pdf")
    print("image ids shown:", df.image_id[wrong].tolist(), df.image_id[fixed].tolist())
    print("Saved outputs/test_predictions.csv and outputs/error_examples.pdf")


if __name__ == "__main__":
    main()
