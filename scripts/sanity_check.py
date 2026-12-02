"""Draw official TACO bboxes (Bottle/Can/Cup) on 6 random subset images.

Visual check that orientation is right after exif_transpose. TACO bboxes are
in the upright frame (width/height in annotations.json), so they should line
up with the objects in subset/images/.

Usage: uv run python scripts/sanity_check.py [--seed 0]
"""

import argparse
import csv
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image

from taco_common import SUBSET_DIR, load_annotations

COLORS = {"Bottle": "#1f77b4", "Can": "#d62728", "Cup": "#2ca02c"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    d = load_annotations()
    supercat = {c["id"]: c["supercategory"] for c in d["categories"]}
    with open(SUBSET_DIR / "manifest_selected.csv") as f:
        rows = random.Random(args.seed).sample([r for r in csv.DictReader(f) if r["subset_file"]], 6)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, r in zip(axes.flat, rows):
        im = Image.open(SUBSET_DIR / "images" / r["subset_file"])
        ax.imshow(im)
        for a in d["annotations"]:
            sc = supercat[a["category_id"]]
            if a["image_id"] == int(r["image_id"]) and sc in COLORS:
                x, y, w, h = a["bbox"]
                ax.add_patch(patches.Rectangle((x, y), w, h, fill=False, lw=2, ec=COLORS[sc]))
                ax.text(x, y, sc.lower(), color="white", fontsize=8, va="bottom",
                        bbox=dict(fc=COLORS[sc], ec="none", pad=1))
        match = (im.width, im.height) == (int(r["width"]), int(r["height"]))
        ax.set_title(f"{r['subset_file']}  {im.width}x{im.height}"
                     + ("" if match else "  SIZE MISMATCH"), fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    out = SUBSET_DIR / "sanity_check.png"
    fig.savefig(out, dpi=80)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
