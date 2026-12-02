"""Build subset/images/ from raw/ for every image in subset/manifest_selected.csv.

Each image is rotated upright with ImageOps.exif_transpose(), the EXIF
Orientation tag is dropped, and it is saved as JPEG quality 95 with a flat
name (batch_1/000006.jpg -> batch_1_000006.jpg). raw/ is only read.
Incremental: images missing from raw/ are skipped (reported as pending) and
images already in subset/images/ are not rebuilt, so it can be re-run while
the download is still going. Adds a `subset_file` column to
manifest_selected.csv (empty while the image is pending).

Usage: uv run python scripts/build_subset.py
"""

import csv
from multiprocessing import Pool

from PIL import Image, ImageOps
from tqdm import tqdm

from taco_common import RAW_DIR, SUBSET_DIR

OUT_DIR = SUBSET_DIR / "images"
MANIFEST = SUBSET_DIR / "manifest_selected.csv"
ORIENTATION = 0x0112


def flat_name(file_name):
    return file_name.replace("/", "_")


def convert(file_name):
    out = OUT_DIR / flat_name(file_name)
    with Image.open(RAW_DIR / file_name) as im:
        im = ImageOps.exif_transpose(im)
        exif = im.getexif()
        exif.pop(ORIENTATION, None)
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.save(out, "JPEG", quality=95, exif=exif.tobytes())
    return file_name


def main():
    with open(MANIFEST) as f:
        rows = list(csv.DictReader(f))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    available = [r["file_name"] for r in rows if (RAW_DIR / r["file_name"]).is_file()]
    todo = [f for f in available if not (OUT_DIR / flat_name(f)).is_file()]
    with Pool() as pool:
        for _ in tqdm(pool.imap_unordered(convert, todo), total=len(todo), desc="build"):
            pass

    for r in rows:
        built = (OUT_DIR / flat_name(r["file_name"])).is_file()
        r["subset_file"] = flat_name(r["file_name"]) if built else ""
    fields = [k for k in rows[0] if k != "subset_file"] + ["subset_file"]
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    present = sum(bool(r["subset_file"]) for r in rows)
    with_orientation = 0
    for r in rows:
        if not r["subset_file"]:
            continue
        with Image.open(OUT_DIR / r["subset_file"]) as im:
            with_orientation += ORIENTATION in im.getexif()
    print(f"manifest rows: {len(rows)}  built now: {len(todo)}  "
          f"in {OUT_DIR.relative_to(SUBSET_DIR.parent)}: {present}  pending (not in raw/): {len(rows) - present}")
    print(f"images still carrying an EXIF Orientation tag: {with_orientation}")


if __name__ == "__main__":
    main()
