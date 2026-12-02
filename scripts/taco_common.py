"""Shared helpers for the local TACO subset workflow."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS = ROOT / "data" / "annotations.json"
RAW_DIR = ROOT / "raw"
SUBSET_DIR = ROOT / "subset"


def load_annotations(path=ANNOTATIONS):
    """Load TACO annotations.

    The working copy may have been reformatted locally (e.g. trailing commas),
    which makes it invalid JSON. In that case fall back to the committed
    version via `git show HEAD:<path>`; it holds the same data.
    """
    path = Path(path)
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError:
        rel = path.resolve().relative_to(ROOT).as_posix()
        blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"])
        print(f"[info] {rel} is not valid JSON in the working tree; using HEAD:{rel}", file=sys.stderr)
        return json.loads(blob)
