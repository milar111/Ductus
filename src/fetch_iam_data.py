"""
fetch_iam_data.py
-----------------
Download (or use a local copy of) the IAM On-Line Handwriting Database
(IAM-OnDB), parse the line-stroke XML + ASCII transcriptions, and convert them
into the SAME JSON structure produced by collect_data.py, so train_model.py can
pretrain on it directly.

Output record format (identical to collect_data.py):
    {"text": "<line transcription>", "points": [[x, y, dt, eos], ...]}
    eos = 1 on the last point of each pen-down stroke (Graves convention).

--------------------------------------------------------------------------
IMPORTANT — registration:
The official IAM-OnDB host (FKI, University of Bern / HEIA-FR) requires a FREE
account to download the archives. There is no fully credential-free mirror we
should rely on. So this script supports three modes:

  (A) Download with your IAM credentials:
        export IAM_USER=you@example.com
        export IAM_PASSWORD=yourpassword
        python fetch_iam_data.py
      (or pass --user / --password). Register at:
        https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database

  (B) You already downloaded the two archives manually:
        python fetch_iam_data.py \
            --strokes-archive lineStrokes-all.tar.gz \
            --ascii-archive   ascii-all.tar.gz

  (C) You already extracted them somewhere (a folder containing the
      'lineStrokes' and 'ascii' directories):
        python fetch_iam_data.py --raw-dir ./iam_raw
--------------------------------------------------------------------------

Usage examples:
    python fetch_iam_data.py                       # download + convert all
    python fetch_iam_data.py --limit 500           # quick smoke test
    python fetch_iam_data.py --subsample 2         # halve point density
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# ^ src/ so the pipeline modules find each other, then the repo root so
#   relative data paths still resolve when run as "python3 src/x.py".
try:
    import _paths; _paths.install()
except ImportError:
    pass
import argparse
import base64
import glob
import json
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

# Best-known official locations. Override with --strokes-url / --ascii-url if
# the host layout has changed.
IAM_BASE = "https://fki.tic.heia-fr.ch/DBs/iamOnDB/data/"
STROKES_FILE = "lineStrokes-all.tar.gz"
ASCII_FILE = "ascii-all.tar.gz"

OUTPUT_PATH = "data/iam_dataset.json"
WORKDIR = "iam_raw"


# ---------------------------------------------------------------- download
def download(url, dest, user=None, password=None):
    print(f"Downloading {url}\n        -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "vbsm-fetch/1.0"})
    if user:
        token = base64.b64encode(f"{user}:{password}".encode()).decode()
        req.add_header("Authorization", "Basic " + token)
    try:
        with urllib.request.urlopen(req) as resp, open(dest, "wb") as f:
            shutil.copyfileobj(resp, f)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise SystemExit(
                f"\nAccess denied ({e.code}). IAM-OnDB requires a free account.\n"
                "Register at: https://fki.tic.heia-fr.ch/databases/"
                "iam-on-line-handwriting-database\n"
                "Then either set IAM_USER / IAM_PASSWORD env vars, or download the\n"
                "archives manually and pass --strokes-archive / --ascii-archive.\n")
        raise SystemExit(f"\nDownload failed ({e.code} {e.reason}) for {url}\n"
                         "If the URL is stale, pass --strokes-url / --ascii-url, "
                         "or download manually and use --strokes-archive / "
                         "--ascii-archive.\n")
    except urllib.error.URLError as e:
        raise SystemExit(f"\nNetwork error: {e.reason}\nDownload the archives "
                         "manually and use --strokes-archive / --ascii-archive.\n")


def extract(archive, dest):
    print(f"Extracting {archive} ...")
    with tarfile.open(archive, "r:*") as tar:
        # filter='data' (Python 3.12+) blocks unsafe members; fall back if absent.
        try:
            tar.extractall(dest, filter="data")
        except TypeError:
            tar.extractall(dest)


# ---------------------------------------------------------------- parsing
def find_dir(base, name):
    """Locate a directory named `name` anywhere under `base`."""
    if os.path.basename(os.path.normpath(base)) == name:
        return base
    for root, dirs, _ in os.walk(base):
        if name in dirs:
            return os.path.join(root, name)
    return None


def parse_strokes_xml(path):
    """Return [[x, y, dt, eos], ...] for one IAM line-stroke file."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return []
    points = []
    prev_t = None
    for stroke in root.iter("Stroke"):
        pts = stroke.findall("Point")
        last = len(pts) - 1
        for i, p in enumerate(pts):
            try:
                x = float(p.get("x"))
                y = float(p.get("y"))
            except (TypeError, ValueError):
                continue
            t = p.get("time")
            try:
                t = float(t) if t is not None else None
            except ValueError:
                t = None
            dt = 0.0 if (prev_t is None or t is None) else max(0.0, t - prev_t)
            prev_t = t
            points.append([x, y, dt, 1 if i == last else 0])
    return points


# Some IAM forms were never transcribed and carry this sentinel where the text
# should be. Treated as real text it would teach the model to draw a whole line
# of handwriting for the literal words "Please Enter Transcription here".
PLACEHOLDER = "please enter transcription here"


def parse_ascii(path):
    """Return the ordered list of line transcriptions from an IAM ascii file."""
    try:
        with open(path, "r", errors="ignore") as f:
            content = f.read()
    except OSError:
        return []
    idx = content.find("CSR:")
    if idx == -1:
        idx = content.find("OCR:")
    if idx == -1:
        return []
    after = content[idx:].split("\n")[1:]          # drop the 'CSR:'/'OCR:' line
    lines = [ln.strip() for ln in after]
    while lines and lines[0] == "":                # drop leading blank line(s)
        lines.pop(0)
    return [ln for ln in lines                     # transcription lines are contiguous
            if ln != "" and ln.strip().lower() != PLACEHOLDER]


def subsample_points(points, factor):
    """Keep every `factor`-th point per stroke, always preserving stroke ends."""
    if factor <= 1:
        return points
    out, stroke = [], []
    for p in points:
        stroke.append(p)
        if p[3] == 1:
            kept = stroke[::factor]
            if kept[-1] is not stroke[-1]:
                kept.append(stroke[-1])
            for q in kept:
                q[3] = 0
            kept[-1][3] = 1
            out.extend(kept)
            stroke = []
    if stroke:
        out.extend(stroke[::factor])
    return out


def build_dataset(strokes_root, ascii_root, limit=None, subsample=1):
    records = []
    ascii_files = sorted(glob.glob(os.path.join(ascii_root, "**", "*.txt"),
                                   recursive=True))
    print(f"Found {len(ascii_files)} ascii transcription files.")
    matched_forms = 0
    skipped_forms = 0
    dropped_lines = 0
    for af in ascii_files:
        texts = parse_ascii(af)
        if not texts:
            continue
        rel = os.path.relpath(af, ascii_root)
        form_dir = os.path.dirname(rel)                # e.g. a01/a01-000
        sdir = os.path.join(strokes_root, form_dir)
        if not os.path.isdir(sdir):
            continue
        # A form directory can hold SEVERAL writer variants (a01-001w-*.xml and
        # a01-001z-*.xml), one per ascii file. Scope the glob to this ascii
        # file's own stem, or the transcription gets paired with another
        # writer's strokes.
        stem = os.path.splitext(os.path.basename(af))[0]          # e.g. a01-001z
        xmls = sorted(glob.glob(os.path.join(sdir, stem + "-*.xml")))
        if not xmls:
            continue
        # zip() would silently truncate to the shorter side. A count mismatch
        # means the line segmentation itself is untrustworthy, so skip the whole
        # form rather than emit a mislabelled prefix.
        if len(texts) != len(xmls):
            skipped_forms += 1
            dropped_lines += min(len(texts), len(xmls))
            print(f"  WARN {rel}: {len(texts)} transcription lines vs "
                  f"{len(xmls)} stroke files -- skipping form.")
            continue
        matched_forms += 1
        for text, xml_path in zip(texts, xmls):       # align by line index
            pts = parse_strokes_xml(xml_path)
            pts = subsample_points(pts, subsample)
            if len(pts) < 2:
                continue
            # `stem` (e.g. "a01-001z") identifies one writer-variant of one
            # form: every line sharing it was written by the same hand in the
            # same session. That is the grouping a style-conditioned model needs
            # -- IAM ships no explicit writer id in the stroke files. Extra key,
            # so every existing loader ignores it.
            records.append({"text": text, "points": pts, "writer": stem})
            if limit and len(records) >= limit:
                print(f"Reached --limit {limit}.")
                return records
    print(f"Matched {matched_forms} forms.")
    if skipped_forms:
        print(f"Skipped {skipped_forms} forms with mismatched line/stroke counts "
              f"({dropped_lines} lines not emitted).")
    return records


def atomic_write_json(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Fetch & convert IAM-OnDB to JSON")
    parser.add_argument("--out", default=OUTPUT_PATH)
    parser.add_argument("--workdir", default=WORKDIR,
                        help="Where archives are downloaded/extracted")
    parser.add_argument("--raw-dir", default=None,
                        help="Folder already containing 'lineStrokes' and 'ascii'")
    parser.add_argument("--strokes-archive", default=None,
                        help="Path to a pre-downloaded lineStrokes-all.tar.gz")
    parser.add_argument("--ascii-archive", default=None,
                        help="Path to a pre-downloaded ascii-all.tar.gz")
    parser.add_argument("--strokes-url", default=IAM_BASE + STROKES_FILE)
    parser.add_argument("--ascii-url", default=IAM_BASE + ASCII_FILE)
    parser.add_argument("--user", default=os.environ.get("IAM_USER"))
    parser.add_argument("--password", default=os.environ.get("IAM_PASSWORD"))
    parser.add_argument("--limit", type=int, default=None,
                        help="Stop after N lines (handy for a quick test)")
    parser.add_argument("--subsample", type=int, default=1,
                        help="Keep every Nth point (2 = ~half, faster training)")
    args = parser.parse_args()

    # Resolve where the extracted data lives.
    if args.raw_dir:
        base = args.raw_dir
    else:
        os.makedirs(args.workdir, exist_ok=True)
        strokes_arc = args.strokes_archive or os.path.join(args.workdir, STROKES_FILE)
        ascii_arc = args.ascii_archive or os.path.join(args.workdir, ASCII_FILE)
        if not os.path.exists(strokes_arc):
            download(args.strokes_url, strokes_arc, args.user, args.password)
        if not os.path.exists(ascii_arc):
            download(args.ascii_url, ascii_arc, args.user, args.password)
        extract(strokes_arc, args.workdir)
        extract(ascii_arc, args.workdir)
        base = args.workdir

    strokes_root = find_dir(base, "lineStrokes")
    ascii_root = find_dir(base, "ascii")
    if not strokes_root or not ascii_root:
        raise SystemExit(
            f"Could not locate 'lineStrokes' and 'ascii' under {base!r}.\n"
            "Point --raw-dir at the folder that contains both directories.")

    print(f"lineStrokes: {strokes_root}\nascii:       {ascii_root}")
    records = build_dataset(strokes_root, ascii_root,
                            limit=args.limit, subsample=args.subsample)
    if not records:
        raise SystemExit("No records parsed — check the directory structure.")

    atomic_write_json(args.out, records)
    total_pts = sum(len(r["points"]) for r in records)
    print(f"\nWrote {len(records)} lines ({total_pts:,} points) to {args.out}")
    print("Next: python train_model.py        # pretrain on this IAM data")


if __name__ == "__main__":
    main()
