'''This script prints a tree of the given dataset folders, showing the number of images and subfolders in each folder.
shows how the dataset were structured before preprocessing them.

python show_tree.py MendeleyASL-HG_dataset grassknoted_dataset SignAlphaSet_dataset
'''
import sys
from pathlib import Path

IMG = {".jpg", ".jpeg", ".png"}

def show(p, depth=0, max_depth=3, max_subs=6):
    subs = sorted(d for d in p.iterdir() if d.is_dir())
    imgs = sorted(f.name for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMG)
    pad = "  " * depth
    print(f"{pad}{p.name}/  ({len(imgs)} images, {len(subs)} subfolders)")
    if imgs:
        print(f"{pad}  e.g. {', '.join(imgs[:3])}")
    if depth < max_depth:
        for d in subs[:max_subs]:
            show(d, depth + 1, max_depth, max_subs)
        if len(subs) > max_subs:
            print(f"{pad}  ... +{len(subs) - max_subs} more folders")

for root in sys.argv[1:]:
    show(Path(root))
    print()


'''
Results:
MendeleyASL-HG_dataset/  (0 images, 24 subfolders)
  A/  (1000 images, 0 subfolders)
    e.g. P10_A_1000.jpg, P10_A_901.jpg, P10_A_902.jpg
  B/  (1000 images, 0 subfolders)
    e.g. P10_B_1000.jpg, P10_B_901.jpg, P10_B_902.jpg
  C/  (1000 images, 0 subfolders)
    e.g. P10_C_1000.jpg, P10_C_901.jpg, P10_C_902.jpg
  D/  (1000 images, 0 subfolders)
    e.g. P10_D_1000.jpg, P10_D_901.jpg, P10_D_902.jpg
  E/  (1000 images, 0 subfolders)
    e.g. P10_E_1000.jpg, P10_E_901.jpg, P10_E_902.jpg
  F/  (1000 images, 0 subfolders)
    e.g. P10_F_1000.jpg, P10_F_901.jpg, P10_F_902.jpg
  ... +18 more folders

grassknoted_dataset/  (0 images, 25 subfolders)
  A/  (3000 images, 0 subfolders)
    e.g. A1.jpg, A10.jpg, A100.jpg
  B/  (3000 images, 0 subfolders)
    e.g. B1.jpg, B10.jpg, B100.jpg
  C/  (3000 images, 0 subfolders)
    e.g. C1.jpg, C10.jpg, C100.jpg
  D/  (3000 images, 0 subfolders)
    e.g. D1.jpg, D10.jpg, D100.jpg
  E/  (3000 images, 0 subfolders)
    e.g. E1.jpg, E10.jpg, E100.jpg
  F/  (3000 images, 0 subfolders)
    e.g. F1.jpg, F10.jpg, F100.jpg
  ... +19 more folders

SignAlphaSet_dataset/  (0 images, 24 subfolders)
  A/  (1000 images, 0 subfolders)
    e.g. A_0.jpg, A_1.jpg, A_10.jpg
  B/  (1000 images, 0 subfolders)
    e.g. B_0.jpg, B_1.jpg, B_10.jpg
  C/  (1000 images, 0 subfolders)
    e.g. C_0.jpg, C_1.jpg, C_10.jpg
  D/  (1000 images, 0 subfolders)
    e.g. D_0.jpg, D_1.jpg, D_10.jpg
  E/  (1000 images, 0 subfolders)
    e.g. E_0.jpg, E_1.jpg, E_10.jpg
  F/  (1000 images, 0 subfolders)
    e.g. F_0.jpg, F_1.jpg, F_10.jpg
  ... +18 more folders

'''