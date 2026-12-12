"""Run every experiment of the report in the right order (teacher first, then all students).

    python scripts/run_all.py                 # seeds 0 1 2, skips runs whose result JSON already exists
    python scripts/run_all.py --seeds 0       # quick pass with one seed
    python scripts/run_all.py --force         # re-run everything

Equivalent to calling `python -m src.train --config configs/<name>.yaml --seed <s>` for each run.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ORDER = ["teacher_ce",                                   # must come first: all KD students load it
         "student_ce", "student_wce", "student_kd", "student_bkd", "student_ckd",
         "student_abl_ceW", "student_abl_both", "student_abl_pow1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name in ORDER:
        for seed in ([0] if name == "teacher_ce" else args.seeds):   # teacher: single run
            out = root / "outputs" / "results" / f"{name}_seed{seed}.json"
            if out.exists() and not args.force:
                print(f"skip {name} seed {seed} (result exists)")
                continue
            cmd = [sys.executable, "-m", "src.train", "--config", f"configs/{name}.yaml", "--seed", str(seed)]
            print("RUN ", " ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=root, check=True)
    print("done; now run: python scripts/aggregate.py")


if __name__ == "__main__":
    main()
