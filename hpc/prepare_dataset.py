"""Build YOLO detection + segmentation datasets from a Label Studio export (runs locally).

Input : Label Studio JSON export of the project (Export -> JSON) + subset/images/.
Output: hpc/taco_yolo.zip, ready to upload to the HPC for hpc/train.py:

    taco_yolo/
      det/  images/{train,val[,test]}  labels/{train,val[,test]}  data.yaml   <- boxes   (bottle/can/cup)
      seg/  images/{train,val[,test]}  labels/{train,val[,test]}  data.yaml   <- polygons (bottle-seg/...)
      split.csv                                                               <- image, split, in_seg

Rules
- Only tasks with a submitted (non-cancelled) annotation are used; the latest one wins.
- A submitted annotation with no regions is a background image (empty label file).
- An image goes into the segmentation set when its polygons match its boxes per class.
  Multi-part occluded TACO objects sharing the same base ID (e.g. taco4277_0 + taco4277_1)
  are counted as 1 logical object when comparing against boxes, while all polygon parts
  are preserved in the YOLO-seg label file. Excluded images are listed explicitly.
- Polygon labels drop the "-seg" suffix; both tasks use bottle=0, can=1, cup=2.
- Split by image (seed 42, default 70/15/15 train/val/test), stratified by the set of
  classes present; the segmentation set reuses the exact same split.
- Images are downscaled so the longest side is at most --max-side (labels are
  normalized, so they are unaffected) to keep transfers fast.

Usage:
  uv run python hpc/prepare_dataset.py --export label_studio/export_actual.json
  # Optional 80/20 without test split:
  uv run python hpc/prepare_dataset.py --export label_studio/export_actual.json --val 0.2 --test 0
"""

import argparse
import csv
import json
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, unquote, urlparse

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "subset" / "images"
OUT = ROOT / "hpc" / "build" / "taco_yolo"
ZIP = ROOT / "hpc" / "taco_yolo.zip"
NAMES = ["bottle", "can", "cup"]
CLS = {n: i for i, n in enumerate(NAMES)}
SEED = 42


def image_name(task):
    src = task["data"]["image"]
    q = parse_qs(urlparse(src).query).get("d")
    return PurePosixPath(unquote(q[0] if q else urlparse(src).path)).name


def taco_group_key(region_id):
    """Return 'tacoNNNN' base key for multi-part TACO polygons, else None."""
    if region_id and region_id.startswith("taco") and "_" in region_id:
        return region_id.split("_", 1)[0]
    return None


def parse_task(task):
    """Return (boxes, polys) for the latest submitted annotation, or None if not annotated.

    boxes: [(cls, xc, yc, w, h)]  normalized 0-1
    polys: [(cls, [x1, y1, ...], group_key)]  normalized 0-1; group_key groups split TACO parts
    """
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    if not anns:
        return None
    ann = max(anns, key=lambda a: a.get("updated_at") or a.get("created_at") or "")
    boxes, polys = [], []
    for idx, r in enumerate(ann.get("result", [])):
        v = r.get("value", {})
        if r.get("type") == "rectanglelabels":
            if v.get("rotation", 0):
                raise ValueError(f"rotated box in {image_name(task)}: not supported")
            x, y, w, h = (min(max(v[k] / 100, 0), 1) for k in ("x", "y", "width", "height"))
            w, h = min(w, 1 - x), min(h, 1 - y)
            if w > 0 and h > 0:
                boxes.append((CLS[v["rectanglelabels"][0]], x + w / 2, y + h / 2, w, h))
        elif r.get("type") == "polygonlabels":
            label = v["polygonlabels"][0].removesuffix("-seg")
            pts = [min(max(c / 100, 0), 1) for p in v["points"] for c in p]
            if len(pts) >= 6:
                gkey = taco_group_key(r.get("id")) or f"p_{idx}"
                polys.append((CLS[label], pts, gkey))
    return boxes, polys


def logical_poly_counts(polys):
    """Count logical objects per class (merging sibling parts of the same tacoXXXX object)."""
    seen = set()
    counts = Counter()
    for c, _, gkey in polys:
        token = (c, gkey)
        if token not in seen:
            seen.add(token)
            counts[c] += 1
    return counts


def seg_complete(boxes, polys):
    b = Counter(c for c, *_ in boxes)
    p = logical_poly_counts(polys)
    return b == p


def stratified_split(items, val_frac, test_frac):
    """items: {name: frozenset(classes)} -> {name: 'train'|'val'|'test'}"""
    if val_frac <= 0 or test_frac < 0 or (val_frac + test_frac) >= 1.0:
        raise ValueError(f"invalid split fractions: val={val_frac}, test={test_frac}")
    groups = defaultdict(list)
    for name, key in sorted(items.items()):
        groups[key].append(name)
    rng = random.Random(SEED)
    split = {}
    for key in sorted(groups, key=lambda k: sorted(k)):
        names = groups[key]
        rng.shuffle(names)
        n = len(names)
        n_test = round(n * test_frac) if test_frac > 0 else 0
        n_val = round(n * val_frac)
        if test_frac > 0:
            if n >= 3:
                n_val = max(n_val, 1)
                n_test = max(n_test, 1)
            elif n == 2:
                n_val = max(n_val, 1)
                n_test = 0
        elif n >= 2:
            n_val = max(n_val, 1)
        # Keep at least 1 image in train when possible
        while n >= 1 and (n_val + n_test) >= n:
            if n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break
        for i, nm in enumerate(names):
            if i < n_test:
                split[nm] = "test"
            elif i < n_test + n_val:
                split[nm] = "val"
            else:
                split[nm] = "train"
    return split


def write_image(name, dst, max_side):
    with Image.open(IMAGES / name) as im:
        if max(im.size) > max_side:
            scale = max_side / max(im.size)
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        im.convert("RGB").save(dst, "JPEG", quality=92)


def write_yaml(task_dir, has_test):
    lines = [
        "# path is set at training time (absolute), see hpc/train.py",
        "train: images/train",
        "val: images/val",
    ]
    if has_test:
        lines.append("test: images/test")
    lines.append("names:")
    lines.extend(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (task_dir / "data.yaml").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Build YOLO det+seg zip from Label Studio JSON export")
    ap.add_argument("--export", required=True, help="Label Studio JSON export of the project")
    ap.add_argument("--val", type=float, default=0.15, help="validation fraction (default 0.15)")
    ap.add_argument("--test", type=float, default=0.15, help="test fraction (default 0.15; use 0 for train/val only)")
    ap.add_argument("--max-side", type=int, default=1600, help="longest image side in the zip (default 1600)")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="build directory (default hpc/build/taco_yolo)")
    ap.add_argument("--zip-path", type=Path, default=ZIP, help="output zip path (default hpc/taco_yolo.zip)")
    args = ap.parse_args()

    out_dir = args.out_dir
    zip_path = args.zip_path
    splits = ("train", "val", "test") if args.test > 0 else ("train", "val")

    tasks = json.load(open(args.export))
    data, task_ids, skipped_seg = {}, {}, []
    for t in tasks:
        parsed = parse_task(t)
        if parsed is None:
            continue
        name = image_name(t)
        if not (IMAGES / name).is_file():
            raise FileNotFoundError(f"{name} is in the export but not in subset/images/")
        data[name] = parsed
        task_ids[name] = t.get("id")

    split = stratified_split(
        {n: frozenset(c for c, *_ in b) for n, (b, _) in data.items()},
        args.val,
        args.test,
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    for task in ("det", "seg"):
        for kind in ("images", "labels"):
            for s in splits:
                (out_dir / task / kind / s).mkdir(parents=True)
        write_yaml(out_dir / task, has_test=(args.test > 0))

    stats = {t: {s: Counter() for s in splits} for t in ("det", "seg")}
    rows = []
    multipart_included = []
    for name, (boxes, polys) in sorted(data.items()):
        s = split[name]
        stem = Path(name).stem
        in_seg = seg_complete(boxes, polys)
        targets = [("det", [f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for c, xc, yc, w, h in boxes])]
        if in_seg:
            if len(polys) > len(boxes):
                multipart_included.append((task_ids[name], name, len(boxes), len(polys)))
            targets.append(("seg", [f"{c} " + " ".join(f"{v:.6f}" for v in pts) for c, pts, _ in polys]))
        else:
            bc = {NAMES[k]: v for k, v in Counter(c for c, *_ in boxes).items()}
            pc = {NAMES[k]: v for k, v in logical_poly_counts(polys).items()}
            skipped_seg.append((task_ids[name], name, bc, pc))
        for task, lines in targets:
            img_dst = out_dir / task / "images" / s / f"{stem}.jpg"
            if task == "seg":  # same pixels as det: copy instead of re-encoding
                shutil.copyfile(out_dir / "det" / "images" / s / f"{stem}.jpg", img_dst)
            else:
                write_image(name, img_dst, args.max_side)
            (out_dir / task / "labels" / s / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            st = stats[task][s]
            st["images"] += 1
            st["background"] += not lines
            for line in lines:
                st[NAMES[int(line.split()[0])]] += 1
        rows.append({"image": name, "split": s, "in_seg": int(in_seg)})

    with open(out_dir / "split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "split", "in_seg"])
        w.writeheader()
        w.writerows(rows)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # JPEGs don't compress further
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out_dir.parent))

    print(f"annotated images in export: {len(data)}  (tasks in export: {len(tasks)})")
    for task in ("det", "seg"):
        print(f"\n[{task}]")
        print(f"  {'split':<6}{'images':>8}{'backgr.':>9}" + "".join(f"{n:>8}" for n in NAMES))
        for s in splits:
            st = stats[task][s]
            print(f"  {s:<6}{st['images']:>8}{st['background']:>9}" + "".join(f"{st[n]:>8}" for n in NAMES))
    print(f"\nmulti-part TACO objects included in seg: {len(multipart_included)}")
    for tid, nm, nb, np_ in multipart_included:
        print(f"  - ID {tid} ({nm}): {nb} boxes, {np_} polygon parts")
    print(f"excluded from seg (boxes != logical polygons): {len(skipped_seg)}")
    for tid, nm, bc, pc in skipped_seg:
        print(f"  - ID {tid} ({nm}): boxes={bc} vs polys={pc}")
    rel_zip = zip_path.relative_to(ROOT) if zip_path.is_relative_to(ROOT) else zip_path
    print(f"\nzip: {rel_zip}  ({zip_path.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
