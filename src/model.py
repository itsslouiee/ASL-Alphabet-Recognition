import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mobilenet_asl.pth"

NUM_CLASSES = 25

def build_mobilenet(num_classes=NUM_CLASSES, pretrained=True):
    """MobileNetV2 adapted for ASL classification."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    # Replace the original ImageNet classifier with our ASL classifier.
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, num_classes)
    )
    return model

def freeze_backbone(model):
    """Stage 1: train only the new classification head."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

def unfreeze_last_blocks(model, n_blocks):
    """Stage 2: fine-tune the last backbone blocks."""
    for block in model.features[-n_blocks:]:
        for p in block.parameters():
            p.requires_grad = True

def count_parameters(model, trainable_only=False):
    return sum(
        p.numel()
        for p in model.parameters()
        if not trainable_only or p.requires_grad
    )

# Quick test
if __name__ == "__main__":

    model = build_mobilenet(num_classes=NUM_CLASSES, pretrained=False)

    fake_images = torch.randn(2, 3, 224, 224)
    output = model(fake_images)

    print(f"Output shape: {output.shape}")
    print(f"Total parameters: {count_parameters(model):,}")

    freeze_backbone(model)
    print(
        f"Trainable parameters (Stage 1): "
        f"{count_parameters(model, True):,}"
    )
    unfreeze_last_blocks(model, 6)
    print(
        f"Trainable parameters (Stage 2): "
        f"{count_parameters(model, True):,}"
    )
