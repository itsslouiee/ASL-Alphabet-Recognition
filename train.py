import time
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from data_loader import get_dataloaders
from model import (build_mobilenet, freeze_backbone,
                   unfreeze_last_blocks, count_parameters)

# --- CONFIGURATION ---
PRETRAINED = True        # start from ImageNet weights (downloads them the first time)

HEAD_EPOCHS = 3          # Stage 1: only the new final layer learns
HEAD_LR = 1e-3
FINETUNE_EPOCHS = 7      # Stage 2: last blocks of MobileNet adapt too
FINETUNE_LR = 1e-4       # much smaller steps so we don't wreck the pretrained knowledge
UNFREEZE_BLOCKS = 6
WEIGHT_DECAY = 1e-4
SAVE_PATH = "mobilenet_asl.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def keep_frozen_bn_in_eval(model):
    """Frozen layers should not change at all. BatchNorm layers quietly update their running
    statistics in train mode even when frozen, so we put those in eval mode."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def run_epoch(model, loader, criterion, optimizer=None, desc=None):
    """One pass over the data. If an optimizer is given we train, otherwise we only validate."""
    training = optimizer is not None
    if training:
        model.train()
        keep_frozen_bn_in_eval(model)
    else:
        model.eval()

    total_loss, correct, total = 0.0, 0, 0
    iterator = tqdm(loader, desc=desc) if desc else loader

    with torch.set_grad_enabled(training):       # no gradients needed when validating
        for images, labels in iterator:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)                    # guess the answers (forward pass)
            loss = criterion(outputs, labels)          # how wrong was it

            if training:
                optimizer.zero_grad()                  # clear old mistakes
                loss.backward()                        # backpropagate
                optimizer.step()                       # update the weights

            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), 100 * correct / total


def run_stage(stage_name, model, train_loader, val_loader, criterion, epochs, lr, best_val_acc):
    # Only give the optimizer the weights that are allowed to change.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(f"\n=== {stage_name}: {count_parameters(model, trainable_only=True):,} "
          f"trainable parameters, lr={lr} ===")

    for epoch in range(epochs):
        start = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer,
                                          desc=f"{stage_name} {epoch+1}/{epochs}")
        val_loss, val_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()

        print(f"\nEpoch {epoch+1}/{epochs} ({time.time() - start:.0f}s)")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%  (unseen volunteers)")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"New best! Saved {SAVE_PATH} (val acc {best_val_acc:.2f}%)")
        print()

    return best_val_acc


def train():
    print(f"Loading data and moving to {DEVICE}...")
    train_loader, val_loader, classes = get_dataloaders()

    model = build_mobilenet(num_classes=len(classes), pretrained=PRETRAINED).to(DEVICE)
    print(f"MobileNetV2 has {count_parameters(model):,} parameters in total")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    total_start = time.time()
    best_val_acc = 0.0

    # Stage 1: backbone frozen, only the new head learns.
    freeze_backbone(model)
    best_val_acc = run_stage("Stage 1 (head only)", model, train_loader, val_loader,
                             criterion, HEAD_EPOCHS, HEAD_LR, best_val_acc)

    # Stage 2: unfreeze the last blocks and fine-tune gently.
    unfreeze_last_blocks(model, UNFREEZE_BLOCKS)
    best_val_acc = run_stage("Stage 2 (fine-tune)", model, train_loader, val_loader,
                             criterion, FINETUNE_EPOCHS, FINETUNE_LR, best_val_acc)

    minutes = (time.time() - total_start) / 60
    print(f"Training complete in {minutes:.1f} min! Best val acc: {best_val_acc:.2f}% "
          f"(saved as {SAVE_PATH})")
    print("Val accuracy is measured on volunteers the model never saw. "
          "Still test with python webcam.py to see how it does on YOUR hand.")


if __name__ == "__main__":
    train()