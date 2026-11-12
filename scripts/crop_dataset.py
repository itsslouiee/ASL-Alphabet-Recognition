"""
Stage 2: hand crop. Every image in dataset/ becomes a square hand crop of the same size.

Input : dataset/<split>/<CLASS>/<P>_<CLASS>_<n>.jpg          (stage 1, never modified)
Output: dataset_cropped/<split>/<CLASS>/<same filename>      (CROP_SIZE x CROP_SIZE)
        docs/crop_report.csv                                 (one row per image: what happened)
"""
import argparse
import csv
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import hand_crop as hc   

SRC_DIR = Path("dataset")
DST_DIR = Path("data")
REPORT = Path("docs/crop_report.csv")
CHECK_DIR = Path("checks")
SPLITS = ["train", "val", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
FIELDS = ["split", "label", "new_name", "participant", "status", "src_w", "src_h", "square"]


def number_of(path):
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else 0


def list_images(folder):
    return sorted((f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS),
                  key=number_of)


def collect(src, splits):
    """Every image as (split, label, path)."""
    items = []
    for split in splits:
        split_dir = src / split
        if not split_dir.is_dir():
            continue
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            items += [(split, cls_dir.name, f) for f in list_images(cls_dir)]
    return items


def participant_key(p):
    m = re.match(r"P(\d+)", p)
    return (int(m.group(1)) if m else 10**6, p)      # P2 before P10; 'P13-val' still works


def participant_of(path):
    return path.stem.split("_")[0]


def make_crop(cropper, img, label, participant, resize_only):
    """Participants in resize_only skip the hand detection (their images are already hand crops)."""
    if participant in resize_only:
        return cropper.resize_only(img)
    return cropper.crop(img, fallback_center=(label == "NO_SIGN"))


# ---------------------------------------------------------------- preview
def preview(items, cropper, per_participant, out_path, resize_only=(), seed=42):
    """One picture with a few images from EVERY participant: original with the square drawn
    on it, and the crop next to it. Use it to check the margin and the detection by eye."""
    rng = random.Random(seed)
    by_p = defaultdict(list)
    for it in items:
        by_p[participant_of(it[2])].append(it)
    picked = []
    for p in sorted(by_p, key=participant_key):
        picked += rng.sample(by_p[p], min(per_participant, len(by_p[p])))

    S, pairs_per_row = 224, 3
    tiles = []
    for split, label, path in picked:
        img = hc.read_image(path)
        if img is None:
            continue
        res = make_crop(cropper, img, label, participant_of(path), resize_only)
        h, w = img.shape[:2]
        scale = S / max(h, w)
        left = np.zeros((S, S, 3), np.uint8)
        small = cv2.resize(img, (int(w * scale), int(h * scale)))
        left[:small.shape[0], :small.shape[1]] = small
        if res.square:
            x1, y1, x2, y2 = [int(v * scale) for v in res.square]
            cv2.rectangle(left, (x1, y1), (x2, y2), (0, 255, 0), 2)
        right = res.image if res.image is not None else np.zeros((S, S, 3), np.uint8)
        right = cv2.resize(right, (S, S))
        color = {"hand": (0, 255, 0), "center_fallback": (0, 255, 255), "resized_only": (255, 200, 0),
                 "no_hand": (0, 0, 255)}[res.status]
        tile = np.hstack([left, right])
        cv2.putText(tile, f"{path.stem} [{res.status}]", (4, S - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 3)
        cv2.putText(tile, f"{path.stem} [{res.status}]", (4, S - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1)
        tiles.append(tile)
    while len(tiles) % pairs_per_row:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + pairs_per_row]) for i in range(0, len(tiles), pairs_per_row)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hc.write_image(out_path, np.vstack(rows), quality=90)
    print(f"Saved {out_path}  ({len(picked)} images, {per_participant} per participant)")
    print("Left = original with the square used. Right = the crop. Green = hand found, "
          "yellow = centre fallback (NO_SIGN), blue = resized only, red = no hand (dropped).")


# ---------------------------------------------------------------- report
def load_report():
    if not REPORT.exists():
        return {}
    with open(REPORT, newline="") as f:
        return {(r["split"], r["label"], r["new_name"]): r for r in csv.DictReader(f)}


def save_report(rows):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows.values(), key=lambda r: (SPLITS.index(r["split"]) if r["split"] in SPLITS else 9,
                                                   r["label"], participant_key(r["participant"]),
                                                   number_of(Path(r["new_name"]))))
    with open(REPORT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ordered)


def print_summary(rows):
    rows = list(rows)
    print("\n================ CROP SUMMARY ================")
    for split in SPLITS:
        r = [x for x in rows if x["split"] == split]
        if not r:
            continue
        letters = [x for x in r if x["label"] != "NO_SIGN"]
        ns = [x for x in r if x["label"] == "NO_SIGN"]
        hand = sum(x["status"] == "hand" for x in letters)
        resized = sum(x["status"] == "resized_only" for x in letters)
        lost = sum(x["status"] in ("no_hand", "unreadable") for x in letters)
        detected = len(letters) - resized          # images that went through the detector
        print(f"\n{split}: {len(r)} images")
        if letters:
            line = f"  letters : {hand}/{detected} hands found ({100 * hand / max(detected, 1):.1f}%), {lost} dropped"
            print(line + (f", {resized} resized only" if resized else ""))
        if ns:
            h = sum(x["status"] == "hand" for x in ns)
            print(f"  NO_SIGN : {len(ns)} kept ({h} with a hand, {len(ns) - h} centre crop)")

    # detection rate per participant (letters only): shows which source MediaPipe struggles with
    print("\nHand found per participant (letters only):")
    per_p = defaultdict(lambda: [0, 0])
    for x in rows:
        if x["label"] != "NO_SIGN" and x["status"] != "resized_only":
            per_p[x["participant"]][1] += 1
            per_p[x["participant"]][0] += x["status"] == "hand"
    for p in sorted(per_p, key=participant_key):
        ok, n = per_p[p]
        flag = "   <-- check" if ok / n < 0.95 else ""
        print(f"  {p:8s} {ok:5d}/{n:<5d} {100 * ok / n:5.1f}%{flag}")

    dropped = Counter(x["label"] for x in rows if x["status"] == "no_hand")
    if dropped:
        print("\nDropped per class (top 10):", dict(dropped.most_common(10)))

    # class balance after cropping, per split
    print("\nImages per class after cropping (min / max):")
    for split in SPLITS:
        counts = Counter(x["label"] for x in rows if x["split"] == split and x["status"] != "no_hand")
        if counts:
            lo, hi = min(counts, key=counts.get), max(counts, key=counts.get)
            print(f"  {split:5s} min {counts[lo]} ({lo}) | max {counts[hi]} ({hi}) | {len(counts)} classes")


# ---------------------------------------------------------------- main
def main(detector=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=SRC_DIR)
    ap.add_argument("--dst", type=Path, default=DST_DIR)
    ap.add_argument("--size", type=int, default=hc.CROP_SIZE, help="side of the output square")
    ap.add_argument("--margin", type=float, default=hc.MARGIN, help="space around the hand (0.25 = 25%%)")
    ap.add_argument("--min-conf", type=float, default=hc.MIN_CONFIDENCE)
    ap.add_argument("--splits", nargs="+", default=SPLITS, choices=SPLITS)
    ap.add_argument("--preview", action="store_true", help="only save checks/crop_preview.jpg")
    ap.add_argument("--per-participant", type=int, default=2, help="preview: images per participant")
    ap.add_argument("--resize-only", nargs="*", default=[], metavar="P",
                    help="participants whose images are already hand crops: no detection, "
                         "just centre square + resize (e.g. --resize-only P11)")
    ap.add_argument("--redo", action="store_true", help="ignore the existing report and outputs")
    args = ap.parse_args()

    items = collect(args.src, args.splits)
    if not items:
        sys.exit(f"No images found in {args.src}/. Run the stage 1 scripts first.")
    print(f"{len(items)} images found in {args.src}/")

    cropper = hc.HandCropper(args.size, args.margin, args.min_conf, detector=detector)
    if args.preview:
        return preview(items, cropper, args.per_participant, CHECK_DIR / "crop_preview.jpg",
                       resize_only=set(args.resize_only))

    from tqdm import tqdm
    rows = {} if args.redo else load_report()
    todo = []
    for split, label, path in items:
        key = (split, label, path.name)
        done = key in rows and (rows[key]["status"] == "no_hand" or (args.dst / split / label / path.name).exists())
        if not done:
            todo.append((split, label, path))
    print(f"{len(items) - len(todo)} already done, {len(todo)} to crop "
          f"(size {args.size}, margin {args.margin}).")

    try:
        for n, (split, label, path) in enumerate(tqdm(todo, unit="img"), 1):
            img = hc.read_image(path)
            if img is None:
                rows[(split, label, path.name)] = dict(
                    split=split, label=label, new_name=path.name, participant=participant_of(path),
                    status="unreadable", src_w="", src_h="", square="")
                continue
            res = make_crop(cropper, img, label, participant_of(path), set(args.resize_only))
            if res.image is not None:
                out = args.dst / split / label / path.name
                out.parent.mkdir(parents=True, exist_ok=True)
                hc.write_image(out, res.image)
            h, w = img.shape[:2]
            rows[(split, label, path.name)] = dict(
                split=split, label=label, new_name=path.name, participant=participant_of(path),
                status=res.status, src_w=w, src_h=h,
                square=" ".join(map(str, res.square)) if res.square else "")
            if n % 2000 == 0:
                save_report(rows)
    finally:
        save_report(rows)            # also runs after Ctrl+C, so nothing is lost

    print_summary(rows.values())
    print(f"\nReport: {REPORT}   Crops: {args.dst}/")
    print("Next: python scripts/crop_dataset.py --preview  (if you have not looked yet), "
          "then point data_loader.py at dataset_cropped/.")


if __name__ == "__main__":
    main()