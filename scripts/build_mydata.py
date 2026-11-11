import csv, shutil
from collections import Counter
from pathlib import Path

SRC = Path("mydata")
DST = Path("dataset")
MANIFEST = Path("docs/manifest_mydata.csv")

# session folder -> (participant label, split)
SESSIONS = {
    "bright-grey": ("P13", "train"),
    "closet":      ("P13", "train"),
    "pink":        ("P13", "train"),
    "bib":         ("P13-val", "val"),
}

def next_number(folder, prefix):
    nums = []
    for f in folder.glob(f"{prefix}_*"):
        try:
            nums.append(int(f.stem.rsplit("_", 1)[1]))
        except ValueError:
            pass
    return max(nums, default=0) + 1

done = set()
if MANIFEST.exists():
    with open(MANIFEST, newline="") as f:
        done = {r["original_path"] for r in csv.DictReader(f)}

rows, counts = [], Counter()
for session, (pid, split) in SESSIONS.items():
    for cls_dir in sorted((SRC / session).iterdir()):
        if not cls_dir.is_dir():
            continue
        cls = cls_dir.name
        if cls in ("J", "Z"):
            print(f"skipping {session}/{cls}")
            continue
        out = DST / split / cls
        out.mkdir(parents=True, exist_ok=True)
        n = next_number(out, f"{pid}_{cls}")
        for img in sorted(cls_dir.glob("*.jpg")):  # timestamps, so name order = recording order
            if str(img) in done:
                continue
            new_name = f"{pid}_{cls}_{n}.jpg"
            shutil.copy2(img, out / new_name)  # copy, raw data is never modified
            rows.append({"new_name": new_name, "original_path": str(img),
                         "dataset": "My Data", "split": split})
            counts[(split, cls)] += 1
            n += 1

new_file = not MANIFEST.exists()
with open(MANIFEST, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["new_name", "original_path", "dataset", "split"])
    if new_file:
        w.writeheader()
    w.writerows(rows)

print(f"\nCopied {len(rows)} images")
for (split, cls), c in sorted(counts.items()):
    print(f"  {split}/{cls}: {c}")