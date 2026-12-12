"""Projenin tüm sabitleri ve dosya yolları tek bir yerde.

Bir ayar değişecekse yalnızca bu dosya güncellenir.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_NAME = "KazaRadar AI"
PROJECT_TAGLINE = "CCTV görüntülerinden derin öğrenme ile trafik kazası tespiti"

# --------------------------------------------------------------------------
# Dosya yolları
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
HISTORY_DIR = ARTIFACTS_DIR / "history"
DATA_ARTIFACTS_DIR = ARTIFACTS_DIR / "data"
SUMMARY_PATH = ARTIFACTS_DIR / "summary.json"

# Elinizdeki ACCIDENT veri seti (gerçek dünya testi ve video demosu için).
# Farklı bir yerdeyse ortam değişkeniyle değiştirilebilir: KAZARADAR_ARCHIVE_DIR
ARCHIVE_DIR = PROJECT_ROOT / "archive"

# --------------------------------------------------------------------------
# Veri seti
# --------------------------------------------------------------------------
KAGGLE_DATASET = "ckay16/accident-detection-from-cctv-footage"

# Sınıf sırası modelin çıktı sırasıdır: indeks 0 = kaza yok, indeks 1 = kaza var.
CLASS_NAMES = ["Kaza Yok", "Kaza Var"]
POSITIVE_CLASS = 1

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Bölme oranları (benzer görüntü grupları aynı bölümde kalacak şekilde)
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Perceptual hash Hamming mesafesi eşiği: bu değerin altındaki iki görüntü
# "neredeyse aynı" kabul edilir (64 bitlik hash üzerinden).
DUPLICATE_HASH_THRESHOLD = 6

# --------------------------------------------------------------------------
# Görüntü ön işleme
# --------------------------------------------------------------------------
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------
# Modeller
# --------------------------------------------------------------------------
MODEL_NAMES = ["simple_cnn", "resnet50", "efficientnet_b0"]

MODEL_DISPLAY_NAMES = {
    "simple_cnn": "Basit CNN (sıfırdan)",
    "resnet50": "ResNet-50 (transfer learning)",
    "efficientnet_b0": "EfficientNet-B0 (transfer learning)",
}

# Video analizi
VIDEO_SAMPLE_EVERY_SEC = 0.5
VIDEO_MAX_FRAMES = 240
VIDEO_SMOOTH_WINDOW = 3
DEFAULT_THRESHOLD = 0.5


def ensure_artifact_dirs() -> None:
    for d in (MODELS_DIR, FIGURES_DIR, METRICS_DIR, HISTORY_DIR, DATA_ARTIFACTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
