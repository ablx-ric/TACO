"""Load TACO's official polygons (Bottle/Can/Cup) into Label Studio as predictions.

Predictions are attached to the tasks that already exist in the project
(matched by image file name), so no tasks are duplicated and no existing
annotation is touched. Each polygon is labelled with the class name plus
SEG_SUFFIX (bottle-seg/can-seg/cup-seg, the PolygonLabels values in the project)
and keeps the original TACO category as region meta text.

Polygons go to the PolygonLabels control named "seg" (see label_studio/config.xml).
TACO coordinates are in the upright frame, which matches subset/images/
(exif_transpose was applied when building it).

Usage:
  # 1) offline: build label_studio/taco_predictions.json and print stats
  uv run python scripts/taco_to_labelstudio.py --dry-run
  # 2) upload (token from Label Studio: Account & Settings -> Personal Access Token)
  LS_TOKEN=... uv run python scripts/taco_to_labelstudio.py --project 1
  # 3) replace previously uploaded TACO predictions (e.g. after renaming labels)
  LS_TOKEN=... uv run python scripts/taco_to_labelstudio.py --project 1 --replace
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import PurePosixPath
from urllib.parse import parse_qs, unquote, urlparse

import requests

from taco_common import ROOT, SUBSET_DIR, load_annotations

CLASSES = {"Bottle": "bottle", "Can": "can", "Cup": "cup"}
SEG_SUFFIX = "-seg"  # polygon labels are named apart from the box labels
MODEL_VERSION = "TACO-official"
FROM_NAME, TO_NAME = "seg", "image"
OUT_JSON = ROOT / "label_studio" / "taco_predictions.json"


def build_predictions():
    """Return {subset_file: [result, ...]} for every selected image."""
    d = load_annotations()
    cats = {c["id"]: c for c in d["categories"]}
    with open(SUBSET_DIR / "manifest_selected.csv") as f:
        rows = {int(r["image_id"]): r for r in csv.DictReader(f)}

    preds = {r["subset_file"]: [] for r in rows.values()}
    for a in d["annotations"]:
        r = rows.get(a["image_id"])
        cat = cats[a["category_id"]]
        if r is None or cat["supercategory"] not in CLASSES:
            continue
        w, h = int(r["width"]), int(r["height"])
        for k, flat in enumerate(a["segmentation"]):
            # A few TACO vertices sit just outside the image; clamp to [0, 100] %.
            points = [[round(min(max(100 * x / w, 0), 100), 4), round(min(max(100 * y / h, 0), 100), 4)]
                      for x, y in zip(flat[0::2], flat[1::2])]
            preds[r["subset_file"]].append({
                "id": f"taco{a['id']}_{k}",
                "from_name": FROM_NAME, "to_name": TO_NAME, "type": "polygonlabels",
                "original_width": w, "original_height": h, "image_rotation": 0,
                "value": {"points": points, "closed": True,
                          "polygonlabels": [CLASSES[cat["supercategory"]] + SEG_SUFFIX]},
                "meta": {"text": [f"TACO: {cat['name']}"]},
            })
    return preds


def session_for(url, token):
    """Authenticated session; accepts a Personal Access Token (JWT refresh
    token, exchanged for an access token) or a legacy API token."""
    s = requests.Session()
    if token.startswith("ey"):
        r = s.post(f"{url}/api/token/refresh", json={"refresh": token}, timeout=30)
        r.raise_for_status()
        s.headers["Authorization"] = f"Bearer {r.json()['access']}"
    else:
        s.headers["Authorization"] = f"Token {token}"
    return s


def task_image_name(task):
    """batch_1_000006.jpg from data.image (e.g. /data/local-files/?d=images/batch_1_000006.jpg)."""
    src = task["data"].get(TO_NAME, "")
    q = parse_qs(urlparse(src).query).get("d")
    return PurePosixPath(unquote(q[0] if q else urlparse(src).path)).name


def list_tasks(s, url, project):
    tasks, page = [], 1
    while True:
        r = s.get(f"{url}/api/tasks/", params={"project": project, "page": page, "page_size": 100},
                  timeout=60)
        if r.status_code == 404:  # past the last page
            break
        r.raise_for_status()
        body = r.json()
        batch = body["tasks"] if isinstance(body, dict) else body
        tasks += batch
        total = body.get("total") if isinstance(body, dict) else None
        if not batch or (total is not None and len(tasks) >= total):
            break
        page += 1
    return tasks


def our_predictions(s, url, project):
    """Predictions from MODEL_VERSION in the project."""
    r = s.get(f"{url}/api/predictions/", params={"project": project}, timeout=60)
    r.raise_for_status()
    body = r.json()
    items = body.get("results", body) if isinstance(body, dict) else body
    return [p for p in items if p.get("model_version") == MODEL_VERSION]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=int, help="Label Studio project id (number in the project URL)")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--dry-run", action="store_true", help="only write the JSON file and print stats")
    parser.add_argument("--replace", action="store_true",
                        help=f"delete existing {MODEL_VERSION} predictions before uploading")
    args = parser.parse_args()

    preds = build_predictions()
    OUT_JSON.write_text(json.dumps(preds))
    n_poly = Counter(p["value"]["polygonlabels"][0] for res in preds.values() for p in res)
    print(f"images: {len(preds)}  with polygons: {sum(bool(v) for v in preds.values())}  "
          f"polygons: {sum(n_poly.values())} {dict(n_poly)}")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    if args.dry_run:
        return
    if not args.project:
        sys.exit("--project is required to upload")
    token = os.environ.get("LS_TOKEN")
    if not token:
        sys.exit("set LS_TOKEN to your Label Studio access token")

    url = args.url.rstrip("/")
    s = session_for(url, token)
    tasks = list_tasks(s, url, args.project)
    existing = our_predictions(s, url, args.project)
    if args.replace:
        for p in existing:
            s.delete(f"{url}/api/predictions/{p['id']}/", timeout=60).raise_for_status()
        print(f"deleted {len(existing)} existing {MODEL_VERSION} predictions")
        existing = []
    done = {p["task"] for p in existing}
    print(f"tasks in project {args.project}: {len(tasks)}  already with {MODEL_VERSION}: {len(done)}")

    created = skipped = unmatched = 0
    for t in tasks:
        name = task_image_name(t)
        if name not in preds:
            unmatched += 1
            continue
        if t["id"] in done or not preds[name]:
            skipped += 1
            continue
        r = s.post(f"{url}/api/predictions/", timeout=60, json={
            "task": t["id"], "model_version": MODEL_VERSION, "score": 1.0, "result": preds[name]})
        r.raise_for_status()
        created += 1
    print(f"predictions created: {created}  skipped (already there / no polygons): {skipped}  "
          f"tasks not in subset: {unmatched}")


if __name__ == "__main__":
    main()
