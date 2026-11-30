"""Download the first ~4 MB (about 18-25k drawings) of every Quick, Draw! category.

Usage: python scripts/fetch_quickdraw.py [--bytes 4000000] [--workers 16]
Writes data/quickdraw_bin/<category>.bin and data/categories.txt
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drawwalk import quickdraw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bytes", type=int, default=quickdraw.BYTES_PER_CLASS)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    quickdraw.BYTES_PER_CLASS = args.bytes
    cats = quickdraw.fetch_categories(ROOT / "data" / "categories.txt")
    print(f"{len(cats)} categories")
    t = time.time()
    quickdraw.fetch_all(cats, ROOT / "data" / "quickdraw_bin", workers=args.workers)
    total = sum(p.stat().st_size for p in (ROOT / "data" / "quickdraw_bin").glob("*.bin"))
    print(f"downloaded {total / 1e6:.0f} MB in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
