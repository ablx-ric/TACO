"""Balanced, deterministic selection of Bottle / Can / Cup images.

Algorithm (seed=42):
  a) include ALL images with at least one Can or Cup annotation;
  b) fill with Bottle-only images (no Can/Cup), sampled at random,
     until TARGET_BOTTLE images contain a Bottle.

Writes subset/manifest_all.csv, subset/manifest_selected.csv, subset/holdout.csv.

Usage: uv run python scripts/select_subset.py
"""

import csv
import hashlib
import random
from collections import Counter

from taco_common import RAW_DIR, SUBSET_DIR, load_annotations

SUPERCATS = ("Bottle", "Can", "Cup")
TARGET_BOTTLE = 190
SEED = 42


def sha256(path):
    """sha256 of a raw/ file, or "" if it has not been downloaded yet."""
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


FIELDS = ["image_id", "file_name", "flickr_url", "width", "height",
          "n_bottle", "n_can", "n_cup", "sha256", "selected"]


def main():
    d = load_annotations()
    supercat = {c["id"]: c["supercategory"] for c in d["categories"]}
    images = {im["id"]: im for im in d["images"]}

    counts = {}  # image_id -> Counter(supercategory -> n instances)
    for a in d["annotations"]:
        sc = supercat[a["category_id"]]
        if sc in SUPERCATS:
            counts.setdefault(a["image_id"], Counter())[sc] += 1

    ids = sorted(counts)
    can_cup = [i for i in ids if counts[i]["Can"] or counts[i]["Cup"]]
    bottle_only = [i for i in ids if i not in set(can_cup)]
    n_missing = TARGET_BOTTLE - sum(counts[i]["Bottle"] > 0 for i in can_cup)
    fill = random.Random(SEED).sample(bottle_only, n_missing)
    selected = set(can_cup) | set(fill)

    rows = []
    for i in ids:
        im = images[i]
        rows.append({
            "image_id": i, "file_name": im["file_name"], "flickr_url": im["flickr_url"],
            "width": im["width"], "height": im["height"],
            "n_bottle": counts[i]["Bottle"], "n_can": counts[i]["Can"], "n_cup": counts[i]["Cup"],
            "sha256": sha256(RAW_DIR / im["file_name"]), "selected": int(i in selected),
        })

    SUBSET_DIR.mkdir(exist_ok=True)
    for name, subset in [("manifest_all.csv", rows),
                         ("manifest_selected.csv", [r for r in rows if r["selected"]]),
                         ("holdout.csv", [r for r in rows if not r["selected"]])]:
        with open(SUBSET_DIR / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(subset)

    missing_sha = sum(not r["sha256"] for r in rows)
    missing_sel = sum(not r["sha256"] for r in rows if r["selected"])
    print(f"candidates (any of {SUPERCATS}): {len(rows)}")
    print(f"selected: {len(selected)}   holdout: {len(rows) - len(selected)}")
    if missing_sha:
        print(f"[warn] {missing_sha} images not in raw/ yet (empty sha256), "
              f"{missing_sel} of them selected; re-run once the download finishes")
    for label, group in [("selected", [r for r in rows if r["selected"]]),
                         ("holdout", [r for r in rows if not r["selected"]])]:
        print(f"\n{label}:")
        print(f"  {'class':<8}{'images':>8}{'instances':>11}")
        for k in ("bottle", "can", "cup"):
            n_img = sum(r[f"n_{k}"] > 0 for r in group)
            n_inst = sum(r[f"n_{k}"] for r in group)
            print(f"  {k:<8}{n_img:>8}{n_inst:>11}")
        multi = sum(sum(r[f"n_{k}"] > 0 for k in ("bottle", "can", "cup")) > 1 for r in group)
        print(f"  images with more than one class: {multi}")


if __name__ == "__main__":
    main()
