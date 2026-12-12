"""Check that every file in checkpoints/SHA256SUMS.txt exists and has the expected SHA-256.

    python scripts/verify_checkpoints.py [--dir checkpoints]

Needs only the Python standard library.
"""
import argparse
import hashlib
import sys
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="checkpoints")
    args = ap.parse_args()
    d = Path(args.dir)
    bad = 0
    for line in (d / "SHA256SUMS.txt").read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        p = d / name.strip()
        if not p.exists():
            print(f"MISSING  {name}"); bad += 1
        elif sha256(p) != expected:
            print(f"MISMATCH {name}"); bad += 1
        else:
            print(f"ok       {name}")
    print("all checkpoints verified" if bad == 0 else f"{bad} problem(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
