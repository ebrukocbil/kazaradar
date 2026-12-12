"""Rapor ve sunum için tutarlı görünümlü grafikler (matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402

COLORS = {"Kaza Yok": "#2a9d8f", "Kaza Var": "#e63946"}
MODEL_COLORS = {"simple_cnn": "#8d99ae", "resnet50": "#457b9d", "efficientnet_b0": "#e76f51"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
})


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _read_rgb(path: str, max_side: int = 480) -> np.ndarray:
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s) if s < 1 else img


# ----------------------------- Veri -----------------------------

def class_distribution(df: pd.DataFrame, path: Path) -> Path:
    counts = df["class_name"].value_counts().reindex(config.CLASS_NAMES).fillna(0)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    bars = ax.bar(counts.index, counts.values, color=[COLORS[c] for c in counts.index])
    ax.bar_label(bars, labels=[f"{int(v)}\n(%{100 * v / counts.sum():.0f})" for v in counts.values], padding=3)
    ax.set_ylabel("Görüntü sayısı"); ax.set_title("Sınıf dağılımı")
    ax.set_ylim(0, counts.max() * 1.25)
    return _save(fig, path)


def sample_grid(df: pd.DataFrame, path: Path, n_per_class: int = 6, seed: int = config.SEED) -> Path:
    fig, axes = plt.subplots(2, n_per_class, figsize=(2.6 * n_per_class, 5.6))
    for r, cls in enumerate(config.CLASS_NAMES):
        part = df[df["class_name"] == cls].sample(min(n_per_class, (df["class_name"] == cls).sum()), random_state=seed)
        for c in range(n_per_class):
            ax = axes[r, c]; ax.axis("off")
            if c < len(part):
                ax.imshow(_read_rgb(part.iloc[c]["path"]))
                if c == 0:
                    ax.set_title(cls, color=COLORS[cls], loc="left", fontsize=13)
    fig.suptitle("Veri setinden örnek görüntüler", fontweight="bold")
    return _save(fig, path)


def image_sizes(df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for cls in config.CLASS_NAMES:
        part = df[df["class_name"] == cls]
        ax.scatter(part["width"], part["height"], s=12, alpha=0.5, label=cls, color=COLORS[cls])
    ax.set_xlabel("Genişlik (piksel)"); ax.set_ylabel("Yükseklik (piksel)"); ax.legend()
    ax.set_title("Görüntü çözünürlükleri")
    return _save(fig, path)


def brightness_hist(df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for cls in config.CLASS_NAMES:
        ax.hist(df.loc[df["class_name"] == cls, "brightness"], bins=30, alpha=0.6, label=cls, color=COLORS[cls])
    ax.set_xlabel("Ortalama parlaklık (0-255)"); ax.set_ylabel("Görüntü sayısı"); ax.legend()
    ax.set_title("Parlaklık dağılımı (gece/gündüz çeşitliliği)")
    return _save(fig, path)


def duplicate_examples(df: pd.DataFrame, path: Path, n_groups: int = 4) -> Path | None:
    sizes = df.groupby("group").size()
    groups = sizes[sizes >= 2].sort_values(ascending=False).index[:n_groups]
    if len(groups) == 0:
        return None
    fig, axes = plt.subplots(len(groups), 3, figsize=(9, 2.8 * len(groups)), squeeze=False)
    for r, g in enumerate(groups):
        part = df[df["group"] == g].head(3)
        for c in range(3):
            ax = axes[r, c]; ax.axis("off")
            if c < len(part):
                row = part.iloc[c]
                ax.imshow(_read_rgb(row["path"], 320))
                ax.set_title(f"orijinal bölüm: {row['orig_split']}", fontsize=9)
    fig.suptitle("Neredeyse aynı görüntü grupları (her satır bir grup)", fontweight="bold")
    return _save(fig, path)


def split_distribution(split_df: pd.DataFrame, path: Path) -> Path:
    table = split_df.groupby(["split", "class_name"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bottom = np.zeros(len(table))
    for cls in config.CLASS_NAMES:
        vals = table.get(cls, pd.Series(0, index=table.index)).values
        bars = ax.bar(["Eğitim", "Doğrulama", "Test"], vals, bottom=bottom, label=cls, color=COLORS[cls])
        ax.bar_label(bars, label_type="center", color="white", fontweight="bold")
        bottom += vals
    ax.set_ylabel("Görüntü sayısı"); ax.legend(); ax.set_title("Grup korumalı train / val / test bölmesi")
    return _save(fig, path)


def augmentation_examples(image_path: str, transform, path: Path, n: int = 7) -> Path:
    from PIL import Image

    from .datasets import denormalize

    img = Image.open(image_path).convert("RGB")
    fig, axes = plt.subplots(1, n + 1, figsize=(2.4 * (n + 1), 2.8))
    axes[0].imshow(img); axes[0].set_title("Orijinal"); axes[0].axis("off")
    for i in range(1, n + 1):
        axes[i].imshow(denormalize(transform(img)).permute(1, 2, 0).numpy())
        axes[i].set_title(f"Artırılmış #{i}"); axes[i].axis("off")
    fig.suptitle("Veri artırma: aynı görüntünün her epoch'ta farklı hali", fontweight="bold")
    return _save(fig, path)


# ----------------------------- Eğitim -----------------------------

def learning_curves(histories: dict[str, dict], path: Path) -> Path:
    fig, axes = plt.subplots(len(histories), 2, figsize=(11, 3.4 * len(histories)), squeeze=False)
    for r, (name, h) in enumerate(histories.items()):
        ep = h["epoch"]
        for c, (metric, label) in enumerate((("loss", "Kayıp (loss)"), ("acc", "Doğruluk"))):
            ax = axes[r, c]
            ax.plot(ep, h[f"train_{metric}"], "-o", ms=3, label="Eğitim", color="#1d3557")
            ax.plot(ep, h[f"val_{metric}"], "-o", ms=3, label="Doğrulama", color="#e63946")
            if h.get("best_epoch"):
                ax.axvline(h["best_epoch"], ls="--", color="gray", lw=1)
                ax.text(h["best_epoch"], ax.get_ylim()[1], " en iyi", va="top", fontsize=8, color="gray")
            stages = h.get("stage", [])
            if "2-ince-ayar" in stages:
                s = ep[stages.index("2-ince-ayar")]
                ax.axvspan(ep[0] - 0.5, s - 0.5, color="#f1faee", zorder=0)
            ax.set_title(f"{config.MODEL_DISPLAY_NAMES.get(name, name)} — {label}")
            ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path)


def overfitting_comparison(h_noreg: dict, h_reg: dict, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, h, title in ((axes[0], h_noreg, "Düzenlileştirme YOK\n(veri artırma, dropout, weight decay kapalı)"),
                         (axes[1], h_reg, "Düzenlileştirme VAR\n(veri artırma + dropout + weight decay + erken durdurma)")):
        ax.plot(h["epoch"], h["train_loss"], "-o", ms=3, label="Eğitim kaybı", color="#1d3557")
        ax.plot(h["epoch"], h["val_loss"], "-o", ms=3, label="Doğrulama kaybı", color="#e63946")
        ax.set_title(title, fontsize=10); ax.set_xlabel("Epoch"); ax.legend(fontsize=8)
    axes[0].set_ylabel("Kayıp")
    fig.suptitle("Aşırı öğrenme (overfitting) deneyi — Basit CNN", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def hparam_heatmap(df: pd.DataFrame, path: Path, value: str = "val_f1") -> Path:
    pivot = df.pivot_table(index="dropout", columns="lr", values=value)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    im = ax.imshow(pivot.values, cmap="YlGn")
    ax.set_xticks(range(len(pivot.columns)), [f"{v:.0e}" for v in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", fontweight="bold")
    ax.set_xlabel("Öğrenme oranı"); ax.set_ylabel("Dropout"); ax.set_title(f"Hiperparametre araması ({value})")
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _save(fig, path)


# ----------------------------- Değerlendirme -----------------------------

def confusion(metrics: dict, title: str, path: Path) -> Path:
    cm = metrics["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]}\n(%{100 * mat[i, j] / max(mat[i].sum(), 1):.0f})", ha="center", va="center",
                    color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=12, fontweight="bold")
    ax.set_xticks([0, 1], config.CLASS_NAMES); ax.set_yticks([0, 1], config.CLASS_NAMES)
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(title)
    return _save(fig, path)


def roc_pr(all_metrics: dict[str, dict], roc_path: Path, pr_path: Path) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(5, 4.4))
    for name, m in all_metrics.items():
        ax.plot(m["roc_curve"]["fpr"], m["roc_curve"]["tpr"], lw=2, color=MODEL_COLORS.get(name),
                label=f"{config.MODEL_DISPLAY_NAMES.get(name, name)} (AUC={m['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Rastgele tahmin")
    ax.set_xlabel("Yanlış pozitif oranı (FPR)"); ax.set_ylabel("Doğru pozitif oranı (TPR)")
    ax.set_title("ROC eğrileri (test seti)"); ax.legend(fontsize=8, loc="lower right")
    _save(fig, roc_path)

    fig, ax = plt.subplots(figsize=(5, 4.4))
    for name, m in all_metrics.items():
        ax.plot(m["pr_curve"]["recall"], m["pr_curve"]["precision"], lw=2, color=MODEL_COLORS.get(name),
                label=f"{config.MODEL_DISPLAY_NAMES.get(name, name)} (AP={m['pr_auc']:.3f})")
    ax.set_xlabel("Duyarlılık (recall)"); ax.set_ylabel("Kesinlik (precision)")
    ax.set_title("Precision-Recall eğrileri (test seti)"); ax.legend(fontsize=8, loc="lower left")
    return roc_path, _save(fig, pr_path)


def image_grid(images: list[np.ndarray], titles: list[str], path: Path, ncols: int = 4,
               suptitle: str | None = None, title_colors: list[str] | None = None) -> Path:
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.1 * nrows), squeeze=False)
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(images):
            ax.imshow(images[k])
            ax.set_title(titles[k], fontsize=9, color=(title_colors[k] if title_colors else "black"))
    if suptitle:
        fig.suptitle(suptitle, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)
