"""
ASL Alphabet data loading with Background-Invariance Augmentation.
Subset-based, 80/20 stratified split, 64x64 normalization.
"""
from pathlib import Path
import random
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms 
#torchvision.transforms is a  toolbox in PyTorch that does basic image processing.

# ---- Config ----
# The "settings" for our data pipeline.
DATA_ROOT = Path("data/asl_alphabet_train")
IMG_SIZE   = 64     #forcing all images to this size to save memory
BATCH_SIZE = 64     #looks at 64 images at a time
MAX_PER_CLASS = 200   # subset per letter -> ~5,800 images total
SEED = 42 #to be random the same way every time

def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE + 10, IMG_SIZE + 10)), 
        transforms.RandomCrop(IMG_SIZE),                   
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5), 
        transforms.RandomHorizontalFlip(),                 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    #No cropping, no color changes.
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return train_tf, val_tf

#This function guarantees exactly 200 images of every letter
#and splits them 80% train / 20% val.
def _stratified_subset_indices(targets, max_per_class, val_frac, seed):
    rng = random.Random(seed)
    by_class = {}
    for idx, y in enumerate(targets):
        by_class.setdefault(y, []).append(idx)

    train_idx, val_idx = [], []
    for y, idxs in by_class.items():
        rng.shuffle(idxs)
        idxs = idxs[:max_per_class]
        n_val = max(1, int(len(idxs) * val_frac))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return train_idx, val_idx

def get_dataloaders(data_root=DATA_ROOT, val_frac=0.2, batch_size=BATCH_SIZE,
                    max_per_class=MAX_PER_CLASS, num_workers=0):
    train_tf, val_tf = build_transforms()

# ImageFolder automatically reads your folders. 
# If it sees a folder named "A", it assigns it the number 0. "B" becomes 1, etc.    
    base_val   = datasets.ImageFolder(data_root, transform=val_tf)
    base_train = datasets.ImageFolder(data_root, transform=train_tf)

    train_idx, val_idx = _stratified_subset_indices(
        base_val.targets, max_per_class, val_frac, SEED
    )

    train_ds = Subset(base_train, train_idx)
    val_ds   = Subset(base_val,   val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, base_val.classes

if __name__ == "__main__":
    tr, va, classes = get_dataloaders()
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train batches: {len(tr)} | Val batches: {len(va)}")
    xb, yb = next(iter(tr))
    print(f"One batch: images={tuple(xb.shape)} dtype={xb.dtype} "
          f"labels={tuple(yb.shape)} range=[{xb.min():.2f}, {xb.max():.2f}]")