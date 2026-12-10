"""Pretrained torchvision backbones shared by Model 2 (frozen features) and Model 3 (fine-tuning).

Every backbone returns its pooled penultimate-layer vector (classifier replaced
by Identity). Each uses the eval preprocessing its weights were trained with
(resize, center crop, interpolation, ImageNet normalization).

"Blocks" for fine-tuning are the last stages of the network, counted from the
top: unfreeze_blocks=1 trains the last stage only (ResNet layer4, ConvNeXt
stage 4, the last 3 of the 12 ViT encoder layers), 2 adds the stage below.
Modules listed in `always` (final norms) train whenever any block does.

v1 and v2 used resnet18 only; it stays the default so their runs reproduce.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import nn
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
BILINEAR = transforms.InterpolationMode.BILINEAR
BICUBIC = transforms.InterpolationMode.BICUBIC


@dataclass(frozen=True)
class Spec:
    dim: int
    resize: int
    crop: int
    interpolation: transforms.InterpolationMode
    blocks: list[list[str]]  # top stage first; each entry = dotted module names
    always: list[str] = field(default_factory=list)


SPECS: dict[str, Spec] = {
    "resnet18": Spec(512, 256, 224, BILINEAR, [["layer4"], ["layer3"], ["layer2"], ["layer1"]]),
    "resnet50": Spec(2048, 232, 224, BILINEAR, [["layer4"], ["layer3"], ["layer2"], ["layer1"]]),
    "convnext_tiny": Spec(768, 236, 224, BILINEAR, [["features.7"], ["features.6", "features.5"]], ["classifier.0"]),
    "efficientnet_v2_s": Spec(1280, 384, 384, BILINEAR, [["features.7", "features.6"], ["features.5"]]),
    "vit_b_16": Spec(768, 224, 224, BICUBIC,
                     [[f"encoder.layers.encoder_layer_{i}" for i in (9, 10, 11)],
                      [f"encoder.layers.encoder_layer_{i}" for i in (6, 7, 8)]], ["encoder.ln"]),
}


def build(name: str, pretrained: bool = True) -> nn.Module:
    """Pretrained backbone with its classifier replaced by Identity.

    pretrained=False builds the same architecture without downloading ImageNet
    weights, for loading a saved state_dict that overwrites them anyway (demo app).
    """
    if name == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Identity()
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Identity()
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[2] = nn.Identity()
    elif name == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Identity()
    elif name == "vit_b_16":
        # SWAG weights (weakly supervised on 3.6B Instagram images, linear head on ImageNet-1k).
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_SWAG_LINEAR_V1 if pretrained else None)
        m.heads = nn.Identity()
    else:
        raise ValueError(f"unknown backbone {name!r}; choose from {sorted(SPECS)}")
    return m


def sizes(name: str, img_size: int | None = None) -> tuple[int, int]:
    """(resize, crop). img_size overrides the crop and scales the resize with it."""
    s = SPECS[name]
    if img_size is None or img_size == s.crop:
        return s.resize, s.crop
    return round(img_size * s.resize / s.crop), img_size


def eval_transform(name: str = "resnet18", img_size: int | None = None) -> transforms.Compose:
    resize, crop = sizes(name, img_size)
    return transforms.Compose([
        transforms.Resize(resize, interpolation=SPECS[name].interpolation),
        transforms.CenterCrop(crop),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(name: str = "resnet18", img_size: int | None = None, min_scale: float = 0.5) -> transforms.Compose:
    _, crop = sizes(name, img_size)
    return transforms.Compose([
        transforms.RandomResizedCrop(crop, scale=(min_scale, 1.0), interpolation=SPECS[name].interpolation),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def preload_side(name: str = "resnet18", img_size: int | None = None) -> int:
    """Short side images are decoded to: at least 288 (v1/v2 value), more for large inputs."""
    return max(288, sizes(name, img_size)[0])


def trainable_modules(model: nn.Module, name: str, unfreeze_blocks: int) -> list[nn.Module]:
    spec = SPECS[name]
    names = [n for block in spec.blocks[:unfreeze_blocks] for n in block]
    if unfreeze_blocks > 0:
        names += spec.always
    return [model.get_submodule(n) for n in names]
