import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data_loader import get_dataloaders
from model import build_mobilenet, freeze_backbone, unfreeze_last_blocks, count_parameters

# ---- Configuration ----
SEED = 42
PRETRAINED = True
HEAD_EPOCHS = 3
HEAD_LR = 1e-3
FINETUNE_EPOCHS = 7
FINETUNE_LR = 1e-4
UNFREEZE_BLOCKS = 6
WEIGHT_DECAY = 1e-4
SAVE_PATH = "mobilenet_asl.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def keep_frozen_bn_in_eval(model):
    """Prevent frozen BatchNorm layers from updating their statistics."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


def run_epoch(model, loader, criterion, optimizer=None, desc=None):
    training = optimizer is not None

    if training:
        model.train()
        keep_frozen_bn_in_eval(model)
    else:
        model.eval()

    total_loss, correct, total = 0.0, 0, 0
    iterator = tqdm(loader, desc=desc) if desc else loader

    with torch.set_grad_enabled(training):
        for images, labels in iterator:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), 100 * correct / total


def run_stage(stage_name, model, train_loader, val_loader, criterion,
              epochs, lr, best_val_acc):
    # Only optimize parameters that are allowed to learn.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n=== {stage_name}: {count_parameters(model, True):,} "
          f"trainable parameters, lr={lr} ===")

    for epoch in range(epochs):
        start = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer,
            desc=f"{stage_name} {epoch + 1}/{epochs}"
        )

        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()

        print(f"\nEpoch {epoch + 1}/{epochs} ({time.time() - start:.0f}s)")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"New best! Saved {SAVE_PATH} (val acc {best_val_acc:.2f}%)")

    return best_val_acc


def train():
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f"Device: {DEVICE}")
    print("Loading dataset...")

    train_loader, val_loader, test_loader, classes = get_dataloaders()

    print(f"Classes: {len(classes)}")
    print(f"Train: {len(train_loader.dataset)} images")
    print(f"Validation: {len(val_loader.dataset)} images")
    print(f"Test: {len(test_loader.dataset)} images")

    model = build_mobilenet(
        num_classes=len(classes),
        pretrained=PRETRAINED
    ).to(DEVICE)

    print(f"Total parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_val_acc = 0.0
    total_start = time.time()

    # Stage 1: train only the classifier.
    freeze_backbone(model)
    best_val_acc = run_stage(
        "Stage 1: Head training", model, train_loader, val_loader,
        criterion, HEAD_EPOCHS, HEAD_LR, best_val_acc
    )

    # Stage 2: fine-tune the last backbone blocks.
    unfreeze_last_blocks(model, UNFREEZE_BLOCKS)
    best_val_acc = run_stage(
        "Stage 2: Fine-tuning", model, train_loader, val_loader,
        criterion, FINETUNE_EPOCHS, FINETUNE_LR, best_val_acc
    )

    minutes = (time.time() - total_start) / 60
    print(f"\nTraining complete in {minutes:.1f} minutes.")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Best model saved at: {SAVE_PATH}")
    print("Next step: evaluate the saved model on the test set.")


if __name__ == "__main__":
    train()
