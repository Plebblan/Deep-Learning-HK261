"""Parameters / latency / throughput / memory benchmark (teacher vs student).

Run on an IDLE machine: close other apps, plug in the laptop, set power mode to
"Best performance". Latency does not depend on trained weights, so models are built
without pretrained weights. Checkpoint file size is read from checkpoints/ if present.

    python scripts/benchmark.py --out outputs/benchmark.json
"""
import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import timm
from src.models import build_model, count_params

MODELS = {  # label -> (timm name, checkpoint)
    "student": ("mobilenetv3_large_100", "checkpoints/student_ckd_seed0.pt"),
    "teacher": ("convnext_small", "checkpoints/teacher_ce_seed0.pt"),
}


@torch.no_grad()
def measure(model, device, bs, size, warmup, iters, amp):
    model.eval()
    x = torch.randn(bs, 3, size, size, device=device)
    cuda = device.type == "cuda"

    def run():
        with torch.autocast(device_type=device.type, enabled=amp and cuda):
            model(x)

    for _ in range(warmup):
        run()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        run()
        if cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    med = statistics.median(times)
    out = {"batch": bs, "amp": amp, "median_ms": round(med, 3),
           "p10_ms": round(times[len(times) // 10], 3),
           "p90_ms": round(times[(9 * len(times)) // 10], 3),
           "throughput_img_s": round(bs / (med / 1000), 1)}
    if cuda:
        out["peak_mem_MB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--cpu_threads", type=int, default=4)
    ap.add_argument("--out", default="outputs/benchmark.json")
    args = ap.parse_args()

    results = {"env": {"torch": torch.__version__, "timm": timm.__version__,
                       "python": platform.python_version(), "input": f"3x{args.size}x{args.size}",
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       "cpu_threads": args.cpu_threads,
                       "protocol": f"{args.warmup} warm-up + {args.iters} timed forward passes, median; "
                                   "CUDA synchronised before each timer read"},
               "models": {}}

    for label, (name, ckpt) in MODELS.items():
        model = build_model(name, num_classes=7, pretrained=False)
        entry = {"timm_name": name, "params_M": round(count_params(model)["total"] / 1e6, 2),
                 "ckpt_MB": round(Path(ckpt).stat().st_size / 2**20, 1) if Path(ckpt).exists() else None,
                 "runs": {}}
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            m = model.to(dev)
            for bs in (1, 32):
                for amp in (False, True):
                    entry["runs"][f"gpu_bs{bs}_{'amp' if amp else 'fp32'}"] = measure(
                        m, dev, bs, args.size, args.warmup, args.iters, amp)
            model = m.cpu()
            torch.cuda.empty_cache()
        torch.set_num_threads(args.cpu_threads)
        entry["runs"]["cpu_bs1_fp32"] = measure(
            model, torch.device("cpu"), 1, args.size, 10, 30, False)
        results["models"][label] = entry
        print(label, json.dumps(entry, indent=1))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)

    print("\nSpeed-up (teacher / student, median latency):")
    for k in results["models"]["student"]["runs"]:
        s = results["models"]["student"]["runs"][k]["median_ms"]
        t = results["models"]["teacher"]["runs"][k]["median_ms"]
        print(f"  {k:18s} teacher {t:8.2f} ms | student {s:8.2f} ms | x{t / s:.1f}")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
