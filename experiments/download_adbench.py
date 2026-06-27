"""Download ADBench Classical datasets used by the real-data experiments.

By default fetches the six-dataset evaluation subset (E2-E4, E7) into
``data/adbench6/`` and, optionally, all datasets under 1 MB into
``data/adbench/``. Data are pulled from the public ADBench GitHub repository.

Usage::

    python experiments/download_adbench.py            # the 6-dataset eval set
    python experiments/download_adbench.py --all       # + all small datasets
"""
import os
import argparse
import urllib.request

API = "https://api.github.com/repos/Minqi824/ADBench/contents/adbench/datasets/Classical"
EVAL6 = ["31_satimage-2", "38_thyroid", "6_cardio",
         "30_satellite", "4_breastw", "35_SpamBase"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)


def _listing():
    import json
    with urllib.request.urlopen(API, timeout=60) as r:
        return json.load(r)


def _fetch(items, dst):
    os.makedirs(dst, exist_ok=True)
    for name, url in items:
        out = os.path.join(dst, name)
        if os.path.exists(out):
            continue
        try:
            urllib.request.urlretrieve(url, out)
            print(f"[ok] {name}")
        except Exception as e:
            print(f"[fail] {name}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="also download every dataset under 1 MB into data/adbench/")
    args = ap.parse_args()
    listing = _listing()
    by_name = {x["name"].replace(".npz", ""): x for x in listing
               if x["name"].endswith(".npz")}

    eval_items = [(f"{n}.npz", by_name[n]["download_url"]) for n in EVAL6 if n in by_name]
    _fetch(eval_items, os.path.join(_ROOT, "data", "adbench6"))
    print(f"6-dataset eval set -> {os.path.join(_ROOT, 'data', 'adbench6')}")

    if args.all:
        small = [(x["name"], x["download_url"]) for x in listing
                 if x["name"].endswith(".npz") and x["size"] < 1_000_000]
        _fetch(small, os.path.join(_ROOT, "data", "adbench"))
        print(f"{len(small)} small datasets -> {os.path.join(_ROOT, 'data', 'adbench')}")


if __name__ == "__main__":
    main()
