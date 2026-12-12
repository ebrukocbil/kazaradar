"""Karşılaştırılan üç model ve yardımcı fonksiyonlar.

1) SimpleCNN       — sıfırdan tasarladığımız 4 bloklu evrişimli ağ (baseline).
                     Transfer learning'in ne kadar fark yarattığını göstermek için.
2) ResNet-50       — ImageNet'te önceden eğitilmiş, artık (residual)
                     bağlantılı 50 katmanlı derin ağ.
3) EfficientNet-B0 — ImageNet'te önceden eğitilmiş, derinlik/genişlik/
                     çözünürlüğü dengeli ölçekleyen hafif ve verimli ağ.

Tüm modellerin çıktısı 2 sayıdır (logit): [kaza_yok, kaza_var].
Softmax ile olasılığa çevrilir.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models as tvm

from . import config


class ConvBlock(nn.Sequential):
    """Evrişim -> Batch Normalization -> ReLU -> Evrişim -> BN -> ReLU -> Max Pooling"""

    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),     # 224 -> 112
            ConvBlock(32, 64),    # 112 -> 56
            ConvBlock(64, 128),   # 56  -> 28
            ConvBlock(128, 256),  # 28  -> 14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def build_model(name: str, pretrained: bool = True, dropout: float = 0.3, num_classes: int = 2) -> nn.Module:
    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes, dropout=max(dropout, 0.0))
    if name == "resnet50":
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = tvm.resnet50(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return model
    if name == "efficientnet_b0":
        weights = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.efficientnet_b0(weights=weights)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier[1].in_features, num_classes))
        return model
    raise ValueError(f"Bilinmeyen model: {name}")


def classifier_head(model: nn.Module, name: str) -> nn.Module:
    if name == "resnet50":
        return model.fc
    return model.classifier


def set_backbone_trainable(model: nn.Module, name: str, trainable: bool) -> None:
    """Transfer learning 1. aşama: gövde (backbone) dondurulur, yalnızca yeni
    eklenen sınıflandırıcı katman eğitilir. 2. aşama: tüm ağ küçük öğrenme
    oranıyla ince ayar (fine-tuning) yapılır."""
    if name == "simple_cnn":
        return
    for p in model.parameters():
        p.requires_grad = trainable
    for p in classifier_head(model, name).parameters():
        p.requires_grad = True


def gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Grad-CAM için son evrişim bloğu (uzamsal bilginin hâlâ korunduğu en derin katman)."""
    if name == "simple_cnn":
        return model.features[-1]
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b0":
        return model.features[-1]
    raise ValueError(name)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


# --------------------------------------------------------------------------
# Kaydetme / yükleme
# --------------------------------------------------------------------------

def save_checkpoint(model: nn.Module, name: str, path: Path, extra: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": name,
        "state_dict": model.state_dict(),
        "class_names": config.CLASS_NAMES,
        "img_size": config.IMG_SIZE,
        "extra": extra or {},
    }, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    name = ckpt["model_name"]
    dropout = ckpt.get("extra", {}).get("dropout", 0.3)
    model = build_model(name, pretrained=False, dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
