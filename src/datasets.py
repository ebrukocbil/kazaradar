"""PyTorch veri kümeleri ve görüntü dönüşümleri (ön işleme + veri artırma)."""
from __future__ import annotations

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from . import config


def build_transforms(train: bool, augment: bool = True, img_size: int = config.IMG_SIZE) -> T.Compose:
    """Eğitim dönüşümleri veri artırma içerir; doğrulama/test dönüşümleri içermez.

    Veri artırma (data augmentation), her epoch'ta görüntünün biraz farklı
    bir halini gösterir. Böylece model ezberlemek yerine genel özellikleri
    öğrenir; aşırı öğrenmeyi (overfitting) azaltan temel yöntemlerden biridir.
    """
    normalize = T.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)
    if train and augment:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=8),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.2),
            T.ToTensor(),
            normalize,
            T.RandomErasing(p=0.15, scale=(0.02, 0.08)),
        ])
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        normalize,
    ])


class ImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform: T.Compose):
        self.paths = df["path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


def build_loaders(split_df: pd.DataFrame, batch_size: int = 32, augment: bool = True,
                  num_workers: int = 2, balance: bool = False) -> dict[str, DataLoader]:
    """train/val/test DataLoader'larını oluşturur.

    balance=True ise azınlık sınıfı eğitimde daha sık örneklenir
    (WeightedRandomSampler) — sınıf dengesizliği varsa kullanılır.
    """
    loaders: dict[str, DataLoader] = {}
    for split in ("train", "val", "test"):
        part = split_df[split_df["split"] == split]
        ds = ImageDataset(part, build_transforms(train=(split == "train"), augment=augment))
        sampler = None
        shuffle = split == "train"
        if split == "train" and balance:
            counts = part["label"].value_counts().to_dict()
            weights = part["label"].map(lambda y: 1.0 / counts[y]).tolist()
            sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
            shuffle = False
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
                                    num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return loaders


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize edilmiş tensörü görselleştirme için 0-1 aralığına geri çevirir."""
    mean = torch.tensor(config.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(config.IMAGENET_STD).view(3, 1, 1)
    return (tensor.cpu() * std + mean).clamp(0, 1)
