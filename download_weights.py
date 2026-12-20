"""Download the pretrained weights into ./weights.

    python download_weights.py            # everything
    python download_weights.py yunet lama # only some
    python download_weights.py --list
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request

from restore.weights import WEIGHTS, WEIGHTS_DIR, has_weight, weight_path


def download(name: str) -> None:
    filename, url, size, _ = WEIGHTS[name]
    dst = weight_path(name)
    if has_weight(name):
        print(f"[skip] {filename} already present")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[get ] {filename} (~{size}) <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "historical-restoration/0.1"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r       {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    shutil.move(tmp, dst)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"subset of: {', '.join(WEIGHTS)}")
    ap.add_argument("--list", action="store_true", help="show what is available and installed")
    args = ap.parse_args()

    if args.list:
        for name, (filename, _, size, use) in WEIGHTS.items():
            mark = "x" if has_weight(name) else " "
            print(f"[{mark}] {name:20s} {filename:40s} ~{size:7s} {use}")
        return 0

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    names = args.names or list(WEIGHTS)
    unknown = [n for n in names if n not in WEIGHTS]
    if unknown:
        print(f"unknown weights: {unknown}; choose from {list(WEIGHTS)}")
        return 2
    failed = []
    for name in names:
        try:
            download(name)
        except Exception as exc:  # keep going, report at the end
            print(f"\n[fail] {name}: {exc}")
            failed.append(name)
    if failed:
        print(f"Failed: {failed}. Those stages will fall back to classical methods.")
        return 1
    print("All weights ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
