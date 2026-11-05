import torch
import torch.nn as nn
from torchvision import models


def build_mobilenet(num_classes=29, pretrained=True):
    """MobileNetV2 with its final layer replaced so it outputs one score per ASL class.
    """
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, num_classes),
    )
    return model


def freeze_backbone(model):
    """Stage 1: lock all the pretrained layers so only the new head learns."""
    for p in model.features.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True


def unfreeze_last_blocks(model, n_blocks):
    """Stage 2: let the last n_blocks of the pretrained backbone adapt to ASL too.
    Early blocks (edges, textures) stay frozen because they are already general."""
    for block in model.features[-n_blocks:]:
        for p in block.parameters():
            p.requires_grad = True


def count_parameters(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters()
               if (p.requires_grad or not trainable_only))


# A quick test 
if __name__ == "__main__":
    model = build_mobilenet(num_classes=29, pretrained=False)   # False = no download needed
    fake_images = torch.randn(2, 3, 128, 128)
    output = model(fake_images)

    print(f"Output shape: {output.shape}")   # expect (2, 29)
    print(f"Total parameters: {count_parameters(model):,}")
    freeze_backbone(model)
    print(f"Trainable with backbone frozen: {count_parameters(model, trainable_only=True):,}")
    unfreeze_last_blocks(model, 6)
    print(f"Trainable after unfreezing last 6 blocks: {count_parameters(model, trainable_only=True):,}")