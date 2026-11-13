from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# ---- Config ----
DATA_ROOT = Path("data")

IMG_SIZE = 224
BATCH_SIZE = 64

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASSES = [chr(c) for c in range(ord("A"), ord("Z") + 1)
           if chr(c) not in ("J", "Z")] + ["NO_SIGN"]

IMG_EXTS = {".jpg", ".jpeg", ".png"}


def build_transforms():
    train_tf = transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])

    return train_tf, val_tf


class ASLDataset(Dataset):
    def __init__(self, root, transform):
        self.samples = []
        self.transform = transform

        for label, name in enumerate(CLASSES):
            folder = Path(root) / name

            if not folder.is_dir():
                raise FileNotFoundError(f"Missing class folder: {folder}")

            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in IMG_EXTS:
                    self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]

        with Image.open(path) as img:
            image = img.convert("RGB")

        return self.transform(image), label


def get_dataloaders(batch_size=BATCH_SIZE, num_workers=2):
    train_tf, val_tf = build_transforms()

    train_ds = ASLDataset(DATA_ROOT / "train", train_tf)
    val_ds = ASLDataset(DATA_ROOT / "val", val_tf)
    test_ds = ASLDataset(DATA_ROOT / "test", val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )

    return train_loader, val_loader, test_loader, CLASSES


if __name__ == "__main__":
    train, val, test, classes = get_dataloaders()

    print(f"Classes ({len(classes)}): {classes}")
    print(f"Train: {len(train.dataset)} images")
    print(f"Validation: {len(val.dataset)} images")
    print(f"Test: {len(test.dataset)} images")

    xb, yb = next(iter(train))

    print(f"Batch images: {xb.shape}")
    print(f"Batch labels: {yb.shape}")
    print(f"Image dtype: {xb.dtype}")
