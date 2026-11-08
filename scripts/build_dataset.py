"""
Stage 1: build the unified dataset from the raw datasets.

    python scripts/build_dataset.py mendeley
    python scripts/build_dataset.py check-kaggle      # look at the 3 Kaggle blocks BEFORE sampling
    python scripts/build_dataset.py kaggle
    python scripts/build_dataset.py signalpha
    python scripts/build_dataset.py all               # mendeley + kaggle + signalpha
    python scripts/build_dataset.py summary           # count what is in dataset/

Add --dry-run to any build command to see what WOULD happen without copying anything.

Raw datasets are only COPIED from, never modified.
Output: dataset/<split>/<CLASS>/P<participant>_<CLASS>_<number>.jpg
        docs/manifests/manifest_<name>.csv   (new name -> original path; commit this)
To rebuild from scratch, delete dataset/ first.
"""
import argparse
import csv
import random
import re
import shutil
from collections import Counter
from pathlib import Path

# ---------------- Config ----------------
MENDELEY_DIR = Path("MendeleyASL-HG_dataset")
KAGGLE_DIR = Path("grassknoted_dataset")
SIGNALPHA_DIR = Path("SignAlphaSet_dataset")
OUT_DIR = Path("dataset")
MANIFEST_DIR = Path("docs/manifests")
CHECK_DIR = Path("checks")

LETTERS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in "JZ"]  # 24 classes
IMG_EXTS = {".jpg", ".jpeg", ".png"}
SEED = 42

# Mendeley: the participant ID alone decides the split.
MENDELEY_PER_SIGNER = 100
MENDELEY_SPLIT = {
    1: "train", 2: "train", 3: "train", 4: "train", 5: "train", 8: "train",
    9: "val", 10: "val",
    6: "test", 7: "test",
}

# Kaggle (P11): 100 per class, spread over 3 blocks of 1000 images. Training only.
KAGGLE_PARTICIPANT = 11
KAGGLE_PER_CLASS = 100
KAGGLE_BLOCKS = 3
KAGGLE_NO_SIGN_FOLDER = "nothing"   # its images become the NO_SIGN class
KAGGLE_SKIP = {"M", "N"}            # P11's M and N use a different sign than the other datasets

# SignAlphaSet (P12): 100 per class, random sample. Training only.
SIGNALPHA_PARTICIPANT = 12
SIGNALPHA_PER_CLASS = 100
SIGNALPHA_EXTRA = {"M": 100, "N": 100}   # replaces the skipped Kaggle M and N (200 each)


# ---------------- Helpers ----------------
def number_of(path):
    """Trailing number in a filename: 'A1' -> 1, 'A_10' -> 10, 'P1_A_100' -> 100."""
    return int(re.search(r"(\d+)$", path.stem).group(1))


def list_images(folder):
    """Image files in a folder, sorted by their number (numeric, not alphabetical)."""
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXTS]
    return sorted(files, key=number_of)


def evenly_spaced(items, k):
    """Pick k items spread evenly across the list (centre of k equal slices)."""
    n = len(items)
    if n < k:
        raise ValueError(f"need {k} items but only have {n}")
    return [items[int((i + 0.5) * n / k)] for i in range(k)]


def kaggle_blocks(files):
    """Split a sorted list into KAGGLE_BLOCKS contiguous blocks (by position)."""
    n = len(files)
    return [files[b * n // KAGGLE_BLOCKS:(b + 1) * n // KAGGLE_BLOCKS] for b in range(KAGGLE_BLOCKS)]


def export(jobs, name, dry_run):
    """jobs: list of dicts with src, split, label, participant, number.
    Copies each file to dataset/<split>/<label>/P<participant>_<label>_<number>.<ext>
    and writes a manifest CSV that maps the new name back to the original file."""
    seen = set()
    rows = []
    for j in jobs:
        new_name = f"P{j['participant']}_{j['label']}_{j['number']}{j['src'].suffix.lower()}"
        dest = OUT_DIR / j["split"] / j["label"] / new_name
        if dest in seen:  # two images would overwrite each other: a bug, so stop
            raise RuntimeError(f"Duplicate destination: {dest}")
        seen.add(dest)
        rows.append([new_name, str(j["src"]), name, j["split"]])
        if not dry_run and not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(j["src"], dest)

    counts = Counter((j["split"], j["participant"]) for j in jobs)
    print(f"\n{name}: {len(jobs)} images {'(dry run, nothing copied)' if dry_run else 'copied'}")
    for (split, p), n in sorted(counts.items()):
        print(f"  {split:5s}  P{p}: {n}")

    if not dry_run:
        MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
        with open(MANIFEST_DIR / f"manifest_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["new_name", "original_path", "dataset", "split"])
            w.writerows(rows)


# ---------------- Mendeley ----------------
NAME_RE = re.compile(r"^P(\d+)_([A-Za-z])_(\d+)$")  # e.g. P10_A_901


def build_mendeley(dry_run):
    jobs = []
    for letter in LETTERS:
        folder = MENDELEY_DIR / letter
        if not folder.is_dir():
            print(f"WARNING: missing folder {folder}")
            continue

        # 1. Group this letter's images by participant, using the filename.
        by_participant = {}
        for f in list_images(folder):
            m = NAME_RE.match(f.stem)
            if not m or m.group(2).upper() != letter:
                print(f"WARNING: skipping unexpected file {f}")
                continue
            by_participant.setdefault(int(m.group(1)), []).append(f)

        # 2. For each participant: files are already sorted by number; renumber 1..100.
        for p, files in sorted(by_participant.items()):
            if p not in MENDELEY_SPLIT:
                print(f"WARNING: P{p} has no split assigned, skipping")
                continue
            if len(files) != MENDELEY_PER_SIGNER:
                print(f"WARNING: P{p} letter {letter} has {len(files)} images, expected {MENDELEY_PER_SIGNER}")
            for new_number, f in enumerate(files, start=1):
                jobs.append(dict(src=f, split=MENDELEY_SPLIT[p], label=letter,
                                 participant=p, number=new_number))
    export(jobs, "mendeley", dry_run)


# ---------------- Kaggle ----------------
def build_kaggle(dry_run):
    print("Reminder: run 'check-kaggle' first to confirm the 3 blocks are what we think.")
    jobs = []
    folders = [(l, l) for l in LETTERS] + [(KAGGLE_NO_SIGN_FOLDER, "NO_SIGN")]
    known = {f for f, _ in folders}
    for extra in sorted(d.name for d in KAGGLE_DIR.iterdir() if d.is_dir() and d.name not in known):
        print(f"NOTE: ignoring unexpected Kaggle folder '{extra}'")

    # 100 images over 3 blocks -> 34 + 33 + 33
    base, extra = divmod(KAGGLE_PER_CLASS, KAGGLE_BLOCKS)
    quotas = [base + (1 if b < extra else 0) for b in range(KAGGLE_BLOCKS)]

    for folder_name, label in folders:
        if label in KAGGLE_SKIP:
            print(f"NOTE: skipping Kaggle letter {label} (see KAGGLE_SKIP)")
            continue
        folder = KAGGLE_DIR / folder_name
        if not folder.is_dir():
            print(f"WARNING: missing folder {folder}")
            continue
        chosen = []
        for block, quota in zip(kaggle_blocks(list_images(folder)), quotas):
            chosen += evenly_spaced(block, quota)   # spread within each block
        for new_number, f in enumerate(chosen, start=1):
            jobs.append(dict(src=f, split="train", label=label,
                             participant=KAGGLE_PARTICIPANT, number=new_number))
    export(jobs, "kaggle", dry_run)


def check_kaggle(letter):
    """Save a picture: one row per block, 8 images per row spread over that block.
    If each row looks like ONE setting, and rows differ from each other, the blocks are right."""
    from PIL import Image
    folder = KAGGLE_DIR / (KAGGLE_NO_SIGN_FOLDER if letter == "nothing" else letter)
    blocks = kaggle_blocks(list_images(folder))
    cols, size = 8, 140
    sheet = Image.new("RGB", (cols * size, KAGGLE_BLOCKS * size), "white")
    for r, block in enumerate(blocks):
        for c, f in enumerate(evenly_spaced(block, cols)):
            img = Image.open(f).convert("RGB").resize((size, size))
            sheet.paste(img, (c * size, r * size))
    CHECK_DIR.mkdir(exist_ok=True)
    out = CHECK_DIR / f"kaggle_blocks_{letter}.jpg"
    sheet.save(out)
    print(f"Saved {out}  (row 1 = first third, row 2 = second, row 3 = last third)")


# ---------------- SignAlphaSet ----------------
def build_signalpha(dry_run):
    rng = random.Random(SEED)     # fixed seed: same pick every run
    jobs = []
    for letter in LETTERS:
        folder = SIGNALPHA_DIR / letter
        if not folder.is_dir():
            print(f"WARNING: missing folder {folder}")
            continue
        k = SIGNALPHA_PER_CLASS + SIGNALPHA_EXTRA.get(letter, 0)
        chosen = sorted(rng.sample(list_images(folder), k), key=number_of)
        for new_number, f in enumerate(chosen, start=1):
            jobs.append(dict(src=f, split="train", label=letter,
                             participant=SIGNALPHA_PARTICIPANT, number=new_number))
    export(jobs, "signalpha", dry_run)


# ---------------- Summary ----------------
def summary():
    """Count images per split / class and check no participant is in two splits."""
    participant_splits = {}
    for split in ("train", "val", "test"):
        split_dir = OUT_DIR / split
        if not split_dir.is_dir():
            print(f"\n{split}: (not built yet)")
            continue
        per_class = Counter()
        per_participant = Counter()
        for cls_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
            for f in list_images(cls_dir):
                per_class[cls_dir.name] += 1
                participant = f.stem.split("_")[0]          # "P8_A_1" -> "P8"
                per_participant[participant] += 1
                participant_splits.setdefault(participant, set()).add(split)
        print(f"\n{split}: {sum(per_class.values())} images, {len(per_class)} classes")
        if per_class:
            print(f"  per class: min {min(per_class.values())}, max {max(per_class.values())}")
            print("  per participant:", dict(sorted(per_participant.items(), key=lambda x: int(x[0][1:]))))
    leaks = {p: s for p, s in participant_splits.items() if len(s) > 1}
    print("\nLEAKAGE CHECK:", "OK, no participant in two splits" if not leaks else f"PROBLEM {leaks}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["mendeley", "kaggle", "signalpha", "all", "check-kaggle", "summary"])
    ap.add_argument("--dry-run", action="store_true", help="show counts, copy nothing")
    ap.add_argument("--letter", default="A", help="for check-kaggle: letter or 'nothing'")
    args = ap.parse_args()
    if args.command in ("mendeley", "all"):
        build_mendeley(args.dry_run)
    if args.command in ("kaggle", "all"):
        build_kaggle(args.dry_run)
    if args.command in ("signalpha", "all"):
        build_signalpha(args.dry_run)
    if args.command == "check-kaggle":
        check_kaggle(args.letter)
    if args.command == "summary":
        summary()