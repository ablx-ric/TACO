"""Download all TACO images (original resolution) to raw/, byte-for-byte.

- Uses flickr_url and writes the exact response bytes via curl (no PIL re-save, EXIF intact).
- Adaptive pacing: one request every MIN_INTERVAL s across all threads; on HTTP 429
  every thread pauses (exponential cooldown) and the interval grows x1.5; after a
  streak of successes it shrinks again.
- --supercats Bottle Can Cup restricts the run to images with those supercategories;
  --manifest CSV restricts it to the file_name column of a CSV (e.g. subset/manifest_selected.csv).
- Keeps the batch_X/NNNNNN.jpg layout from file_name.
- Resumable: files that already exist and pass Image.verify() are skipped.
- Writes raw/checksums.csv (file_name, bytes, sha256, format) and raw/failed.txt.

Usage: uv run python scripts/download_raw.py [--workers 8] [--supercats ...] [--manifest CSV] [--interval S]
"""

import argparse
import csv
import hashlib
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from PIL import Image
from tqdm import tqdm

from taco_common import RAW_DIR, load_annotations

TIMEOUT = (10, 120)  # connect, whole transfer (seconds)
RETRIES = 3  # for network/HTTP errors; HTTP 429 is handled separately
MIN_INTERVAL = 3.0  # initial seconds between request starts, across all threads
INTERVAL_MIN, INTERVAL_MAX = 1.0, 30.0
SPEEDUP_EVERY = 30  # successes in a row before shrinking the interval
COOLDOWN_START, COOLDOWN_MAX = 60, 900
MAX_429 = 20  # per image, before giving up on it


class RateLimited(Exception):
    pass


class Throttle:
    """Shared pacing: a minimum spacing between requests, and a global pause
    (exponential cooldown) whenever the server answers 429."""

    def __init__(self):
        self.lock = threading.Lock()
        self.next_slot = 0.0
        self.paused_until = 0.0
        self.cooldown = COOLDOWN_START
        self.interval = MIN_INTERVAL
        self.streak = 0
        self.n_429 = 0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot, self.paused_until)
            self.next_slot = slot + self.interval
        time.sleep(max(0.0, slot - time.monotonic()))

    def hit_429(self):
        with self.lock:
            self.n_429 += 1
            self.streak = 0
            now = time.monotonic()
            if now >= self.paused_until:  # first thread to notice sets the pause
                self.paused_until = now + self.cooldown
                self.interval = min(self.interval * 1.5, INTERVAL_MAX)
                tqdm.write(f"[429] rate limited by Flickr; pausing all threads {self.cooldown}s, "
                           f"then 1 request every {self.interval:.1f}s", file=sys.stderr)
                self.cooldown = min(self.cooldown * 2, COOLDOWN_MAX)

    def ok(self):
        with self.lock:
            self.cooldown = max(COOLDOWN_START, self.cooldown // 2)
            self.streak += 1
            if self.streak >= SPEEDUP_EVERY:
                self.streak = 0
                self.interval = max(self.interval * 0.9, INTERVAL_MIN)


throttle = Throttle()


def verify(path):
    """Return the image format if PIL can verify the file, else None. Never modifies it."""
    try:
        with Image.open(path) as im:
            fmt = im.format
            im.verify()
        return fmt
    except Exception:
        return None


def fetch(url, dest):
    """Write the exact response body to dest with curl; return the HTTP status.

    curl is used instead of requests because Flickr's CloudFront answers 429 to
    Python's HTTP client while serving curl normally. Without --compressed,
    curl stores the bytes as sent; it errors out (exit 18) on truncated bodies.
    """
    proc = subprocess.run(
        ["curl", "-sS", "-L", "--connect-timeout", str(TIMEOUT[0]), "--max-time", str(TIMEOUT[1]),
         "-o", str(dest), "-w", "%{http_code}", url],
        capture_output=True, text=True)
    if proc.returncode != 0:
        dest.unlink(missing_ok=True)
        raise OSError(f"curl exit {proc.returncode}: {proc.stderr.strip()}")
    status = int(proc.stdout or 0)
    if status != 200:
        dest.unlink(missing_ok=True)
    return status


def download(image):
    dest = RAW_DIR / image["file_name"]
    if dest.exists() and verify(dest):
        return image["file_name"], "skipped", None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err, errors, n_429 = None, 0, 0
    while errors < RETRIES and n_429 < MAX_429:
        throttle.wait()
        try:
            status = fetch(image["flickr_url"], tmp)
            if status == 429:
                raise RateLimited("HTTP 429")
            if status != 200:
                raise ValueError(f"HTTP {status}")
            if not verify(tmp):
                tmp.unlink()
                raise ValueError("downloaded file is not a valid image")
            tmp.replace(dest)
            throttle.ok()
            return image["file_name"], "downloaded", None
        except RateLimited as e:
            last_err, n_429 = e, n_429 + 1
            throttle.hit_429()
        except Exception as e:
            last_err, errors = e, errors + 1
            time.sleep(2 ** errors)
    return image["file_name"], "failed", repr(last_err)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--supercats", nargs="+", metavar="NAME",
                        help="only images with at least one annotation in these supercategories")
    parser.add_argument("--manifest", help="only images whose file_name is listed in this CSV")
    parser.add_argument("--interval", type=float, default=MIN_INTERVAL,
                        help="initial seconds between requests (adapts on 429)")
    args = parser.parse_args()
    throttle.interval = args.interval

    d = load_annotations()
    images = d["images"]
    if args.supercats:
        cat_ids = {c["id"] for c in d["categories"] if c["supercategory"] in args.supercats}
        wanted = {a["image_id"] for a in d["annotations"] if a["category_id"] in cat_ids}
        images = [im for im in images if im["id"] in wanted]
        print(f"restricted to {args.supercats}: {len(images)} images")
    if args.manifest:
        with open(args.manifest) as f:
            listed = {r["file_name"] for r in csv.DictReader(f)}
        images = [im for im in images if im["file_name"] in listed]
        print(f"restricted to {args.manifest}: {len(images)} images")
    RAW_DIR.mkdir(exist_ok=True)

    status, failed = {}, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(download, im) for im in images]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="download", mininterval=5):
            name, st, err = fut.result()
            status[name] = st
            if st == "failed":
                failed.append(f"{name}\t{err}")

    rows, valid = [], 0
    # Checksums always cover every annotated image present in raw/, not just this run.
    for im in tqdm(d["images"], desc="checksums"):
        path = RAW_DIR / im["file_name"]
        if not path.exists():
            continue
        fmt = verify(path)
        valid += fmt is not None
        rows.append({"file_name": im["file_name"], "bytes": path.stat().st_size,
                     "sha256": sha256(path), "format": fmt or "INVALID"})

    with open(RAW_DIR / "checksums.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file_name", "bytes", "sha256", "format"])
        w.writeheader()
        w.writerows(rows)
    (RAW_DIR / "failed.txt").write_text("\n".join(failed) + ("\n" if failed else ""))

    counts = {k: sum(v == k for v in status.values()) for k in ("downloaded", "skipped", "failed")}
    total_bytes = sum(r["bytes"] for r in rows)
    print(f"images in this run: {len(images)}")
    print(f"downloaded: {counts['downloaded']}  skipped (already valid): {counts['skipped']}  failed: {counts['failed']}")
    print(f"files on disk (all of raw/): {len(rows)}/{len(d['images'])}  valid (Image.verify): {valid}")
    print(f"HTTP 429 responses: {throttle.n_429}")
    print(f"total size: {total_bytes / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
