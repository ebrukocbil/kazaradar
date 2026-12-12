"""Açıklanabilir yapay zeka (XAI): Grad-CAM ve Occlusion Sensitivity.

Grad-CAM (Gradient-weighted Class Activation Mapping):
    Modelin "kaza var" kararını verirken görüntünün HANGİ bölgelerine
    baktığını gösteren ısı haritası üretir.
      1. Görüntü modelden geçirilir, son evrişim katmanının aktivasyonları
         (A_k, her biri bir özellik haritası) saklanır.
      2. Hedef sınıfın skoru y_c'nin bu aktivasyonlara göre gradyanı
         (∂y_c/∂A_k) geri yayılımla hesaplanır.
      3. Her özellik haritasının önemi = gradyanlarının uzamsal ortalaması (α_k).
      4. Isı haritası = ReLU( Σ_k α_k · A_k ), görüntü boyutuna büyütülür.

Occlusion Sensitivity (örtme duyarlılığı):
    Modelden bağımsız (model-agnostic) ikinci bir yöntem. Görüntünün küçük
    bir bölgesi gri bir kareyle kapatılır ve "kaza var" olasılığının ne
    kadar düştüğüne bakılır. Olasılığı en çok düşüren bölgeler, karar için
    en önemli bölgelerdir. Grad-CAM ile aynı bölgeleri göstermesi,
    açıklamanın güvenilir olduğunu destekler.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """x: (1, 3, H, W). Döndürür: (ısı haritası HxW [0-1], sınıf olasılıkları)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            idx = int(probs.argmax()) if class_idx is None else class_idx
            self.model.zero_grad(set_to_none=True)
            logits[0, idx].backward()

        acts, grads = self.activations.detach(), self.gradients.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)               # α_k
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))       # ReLU(Σ α_k A_k)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, probs


def occlusion_sensitivity(model: nn.Module, x: torch.Tensor, class_idx: int = 1,
                          patch: int = 32, stride: int = 16, batch_size: int = 32) -> np.ndarray:
    """Her bölge kapatıldığında hedef sınıf olasılığındaki düşüşü haritalar."""
    model.eval()
    _, _, h, w = x.shape
    with torch.inference_mode():
        base = torch.softmax(model(x), dim=1)[0, class_idx].item()
        positions = [(i, j) for i in range(0, h - patch + 1, stride) for j in range(0, w - patch + 1, stride)]
        drops = np.zeros(len(positions), dtype=np.float32)
        for start in range(0, len(positions), batch_size):
            chunk = positions[start:start + batch_size]
            batch = x.repeat(len(chunk), 1, 1, 1)
            for k, (i, j) in enumerate(chunk):
                batch[k, :, i:i + patch, j:j + patch] = 0.0   # normalize uzayında 0 = ortalama gri
            p = torch.softmax(model(batch), dim=1)[:, class_idx].cpu().numpy()
            drops[start:start + len(chunk)] = base - p

    heat = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for (i, j), d in zip(positions, drops):
        heat[i:i + patch, j:j + patch] += d
        count[i:i + patch, j:j + patch] += 1
    heat = heat / np.maximum(count, 1)
    heat = np.clip(heat, 0, None)
    return heat / (heat.max() + 1e-8)


def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Isı haritasını (0-1) orijinal görüntünün üzerine renkli olarak bindirir."""
    h, w = image_rgb.shape[:2]
    heat = cv2.resize(heatmap, (w, h))
    colored = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb.astype(np.uint8), 1 - alpha, colored, alpha, 0)
