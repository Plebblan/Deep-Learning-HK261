"""Train + evaluate one configuration.

    python -m src.train --config configs/student_ce.yaml --seed 0

Protocol: hyper-parameters and the checkpoint are chosen on VAL macro-F1 only.
The TEST set is evaluated once, at the end, with the best-val checkpoint.
"""
import argparse
import json
import math
import platform
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
import yaml

from .data import class_counts, get_loaders
from .eval import compute_metrics, predict
from .losses import build_loss
from .models import build_model, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_with_warmup(optimizer, warmup_steps, total_steps):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_name = f"{cfg['name']}_seed{args.seed}"
    ckpt_dir = Path(cfg["paths"]["ckpt_dir"]); ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(cfg["paths"]["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    loaders = get_loaders(cfg, args.seed)
    counts = class_counts(f"{cfg['data']['splits_dir']}/train.csv")  # TRAIN counts only
    print("train class counts:", counts.tolist())

    m = cfg["model"]
    model = build_model(m["name"], num_classes=7, pretrained=m["pretrained"],
                        drop_rate=m.get("drop_rate", 0.2)).to(device)
    print("params:", count_params(model))

    criterion = build_loss(cfg, counts, device)

    # Knowledge distillation: frozen teacher, sees the same augmented batch as the student
    teacher = None
    if cfg["loss"]["name"] in ("kd", "ckd", "bkd"):
        tc = cfg["teacher"]
        teacher = build_model(tc["name"], num_classes=7, pretrained=False, drop_rate=0.0).to(device)
        teacher.load_state_dict(torch.load(tc["ckpt"], map_location=device))
        teacher.eval()
        for p_ in teacher.parameters():
            p_.requires_grad = False
        tm = compute_metrics(*predict(teacher, loaders["val"], device))
        print(f"teacher loaded | val macroF1 {tm['macro_f1']:.4f} | params {count_params(teacher)['total']}")
    t = cfg["train"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    total_steps = t["epochs"] * len(loaders["train"])
    scheduler = cosine_with_warmup(optimizer, t["warmup_epochs"] * len(loaders["train"]), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1, best_epoch, bad = -1.0, -1, 0
    history = []
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    for epoch in range(t["epochs"]):
        model.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                out = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
                    loss = criterion(out, t_out, y)
                else:
                    loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); scheduler.step()
            run_loss += loss.item() * x.size(0); n += x.size(0)

        val = compute_metrics(*predict(model, loaders["val"], device))
        history.append({"epoch": epoch, "train_loss": run_loss / n,
                        "val_macro_f1": val["macro_f1"], "val_bal_acc": val["balanced_acc"]})
        print(f"ep {epoch:02d} loss {run_loss/n:.4f} | val macroF1 {val['macro_f1']:.4f} "
              f"balAcc {val['balanced_acc']:.4f} | {time.time()-t0:.0f}s")

        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = val["macro_f1"], epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
            if bad >= t["patience"]:
                print("early stopping"); break

    # ---- final evaluation: test touched once, with best-val checkpoint ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    val_m = compute_metrics(*predict(model, loaders["val"], device))
    test_m = compute_metrics(*predict(model, loaders["test"], device))
    print(f"BEST epoch {best_epoch} | val macroF1 {val_m['macro_f1']:.4f} | "
          f"TEST macroF1 {test_m['macro_f1']:.4f} balAcc {test_m['balanced_acc']:.4f}")

    result = {
        "run": run_name, "seed": args.seed, "config": cfg, "best_epoch": best_epoch,
        "params": count_params(model), "val": val_m, "test": test_m, "history": history,
        "env": {"torch": torch.__version__, "timm": timm.__version__,
                "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"},
    }
    json.dump(result, open(out_dir / f"{run_name}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
