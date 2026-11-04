"""
ASL data loading for MobileNetV2 (letters A-Z).
Uses the original Mendeley filenames (e.g., P1_A_1.jpg) to split by volunteer.
"""
from pathlib import Path
import random
import re

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ---- Config ----
DATA_ROOT = Path("data")  # Where the A, B, C folders are (ignoring 0-9)

IMG_SIZE   = 128        
BATCH_SIZE = 64
SEED       = 42         # Decides which volunteers are held out for validation

NUM_VOLUNTEERS       = 10
NUM_VAL_VOLUNTEERS   = 2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
IMG_EXTS = {".jpg", ".jpeg", ".png"}

def build_transforms(img_size=IMG_SIZE, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    margin = round(img_size * 10 / 64)
    big = img_size + margin

    train_tf = transforms.Compose([
        transforms.Resize((big, big)),
        transforms.RandomCrop(img_size),
        transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((big, big)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, val_tf

class ASLDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        image = Image.open(path).convert("RGB")
        return self.transform(image), label

def split_by_volunteer(root, seed=SEED):
    """Hold out whole volunteers for validation. Returns train samples, val samples, held-out ids."""
    rng = random.Random(seed)
    val_volunteers = sorted(rng.sample(range(1, NUM_VOLUNTEERS + 1), NUM_VAL_VOLUNTEERS))

    train, val = [], []
    for label, name in enumerate(CLASSES):
        folder = Path(root) / name
        if not folder.is_dir():
            print(f"Warning: Missing folder for letter {name}. Skipping.")
            continue
            
        for path in folder.iterdir():
            if path.suffix.lower() not in IMG_EXTS:
                continue
            
            # Regex to find the volunteer number in the filename (e.g., P1_A_1.jpg -> 1)
            match = re.search(r'[Pp](\d+)', path.name)
            if match:
                volunteer = int(match.group(1))
                if volunteer in val_volunteers:
                    val.append((path, label))
                else:
                    train.append((path, label))
                
    return train, val, val_volunteers

def get_dataloaders(batch_size=BATCH_SIZE, num_workers=2, img_size=IMG_SIZE):
    train_tf, val_tf = build_transforms(img_size)

    train_samples, val_samples, val_volunteers = split_by_volunteer(DATA_ROOT)
    
    print(f"Train: {len(train_samples)} photos | Val: {len(val_samples)} photos")
    print(f"Validation volunteers (never trained on): {val_volunteers}")

    train_ds = ASLDataset(train_samples, train_tf)
    val_ds   = ASLDataset(val_samples, val_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, CLASSES

if __name__ == "__main__":
    tr, va, classes = get_dataloaders()
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train batches: {len(tr)} | Val batches: {len(va)}")
    xb, yb = next(iter(tr))
    print(f"One batch: images={tuple(xb.shape)} dtype={xb.dtype} labels={tuple(yb.shape)}")