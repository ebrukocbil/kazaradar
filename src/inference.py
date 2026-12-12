"""Eğitilmiş modelle tahmin: tek görüntü, Grad-CAM ve video analizi."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from . import config
from .datasets import build_transforms
from .explain import GradCAM, occlusion_sensitivity, overlay_heatmap
from .models import gradcam_target_layer, load_checkpoint


@dataclass
class Prediction:
    label: int
    class_name: str
    prob_accident: float
    probs: list[float]


class Predictor:
    """Model dosyasını bir kez yükler; görüntü/video tahmini ve açıklama üretir."""

    def __init__(self, checkpoint_path: Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.ckpt = load_checkpoint(checkpoint_path, self.device)
        self.model_name = self.ckpt["model_name"]
        self.threshold = float(self.ckpt.get("extra", {}).get("threshold", config.DEFAULT_THRESHOLD))
        self.transform = build_transforms(train=False)

    # ---------------- görüntü ----------------
    def preprocess(self, image: Image.Image | np.ndarray) -> torch.Tensor:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    def predict(self, image, threshold: float | None = None) -> Prediction:
        t = self.threshold if threshold is None else threshold
        with torch.inference_mode():
            probs = torch.softmax(self.model(self.preprocess(image)), dim=1)[0].cpu().numpy()
        label = int(probs[1] >= t)
        return Prediction(label, config.CLASS_NAMES[label], float(probs[1]), probs.tolist())

    def gradcam(self, image, class_idx: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """(ısı haritası bindirilmiş görüntü, ham ısı haritası) döndürür."""
        rgb = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else image
        cam = GradCAM(self.model, gradcam_target_layer(self.model, self.model_name))
        try:
            heat, _ = cam(self.preprocess(rgb), class_idx=class_idx)
        finally:
            cam.remove()
        return overlay_heatmap(rgb, heat), heat

    def occlusion(self, image, class_idx: int = 1) -> tuple[np.ndarray, np.ndarray]:
        rgb = np.array(image.convert("RGB")) if isinstance(image, Image.Image) else image
        heat = occlusion_sensitivity(self.model, self.preprocess(rgb), class_idx=class_idx)
        return overlay_heatmap(rgb, heat), heat

    # ---------------- video ----------------
    def predict_frames(self, frames: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        probs = []
        with torch.inference_mode():
            for i in range(0, len(frames), batch_size):
                batch = torch.cat([self.preprocess(f) for f in frames[i:i + batch_size]])
                probs.extend(torch.softmax(self.model(batch), dim=1)[:, 1].cpu().tolist())
        return np.array(probs)


def read_video_frames(path: str | Path, every_sec: float = config.VIDEO_SAMPLE_EVERY_SEC,
                      max_frames: int = config.VIDEO_MAX_FRAMES) -> tuple[list[np.ndarray], list[float], dict]:
    """Videodan her `every_sec` saniyede bir kare alır (RGB). (kareler, zamanlar, bilgi) döndürür."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Video açılamadı.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps * every_sec)))
    if total and total / step > max_frames:          # çok uzun videoda örnekleme aralığını büyüt
        step = int(np.ceil(total / max_frames))

    frames, times, idx = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            times.append(idx / fps)
            if len(frames) >= max_frames:
                break
        idx += 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    info = {"fps": fps, "total_frames": total, "duration": total / fps if fps else 0.0,
            "width": w, "height": h, "sample_step": step}
    return frames, times, info


def smooth(values: np.ndarray, window: int = config.VIDEO_SMOOTH_WINDOW) -> np.ndarray:
    """Hareketli ortalama: tek karelik yanlış alarmları bastırır."""
    if window <= 1 or len(values) < window:
        return np.asarray(values, dtype=float)
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def detect_events(times: list[float], probs: np.ndarray, threshold: float, min_len: int = 2) -> list[dict]:
    """Eşiği art arda en az `min_len` örnekte aşan bölümleri 'olay' olarak döndürür."""
    events, start = [], None
    above = np.asarray(probs) >= threshold
    for i, flag in enumerate(list(above) + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_len:
                seg = probs[start:i]
                events.append({"start": times[start], "end": times[i - 1],
                               "peak_time": times[start + int(np.argmax(seg))],
                               "peak_prob": float(np.max(seg)), "mean_prob": float(np.mean(seg))})
            start = None
    return events
