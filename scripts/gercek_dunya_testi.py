#!/usr/bin/env python3
"""Gerçek dünya (dış veri seti) testi — elinizdeki ACCIDENT veri setiyle.

Model Kaggle CCTV görüntüleriyle eğitildi. Bu betik, modelin HİÇ GÖRMEDİĞİ,
farklı kaynaktan gelen gerçek CCTV videolarında nasıl çalıştığını ölçer
(domain shift / alan kayması testi). Bilimsel olarak çok değerli bir
deneydir: test setindeki başarının gerçek hayata ne kadar taşındığını gösterir.

Yöntem:
    metadata-real.csv her video için kazanın olduğu kareyi (accident_frame) verir.
    - Pozitif örnek ("Kaza Var"):  kazadan `--after-sec` saniye SONRAKİ kare
    - Negatif örnek ("Kaza Yok"):  kazadan `--before-sec` saniye ÖNCEKİ kare
    Böylece aynı sahneden, yalnızca kaza olup olmamasıyla farklılaşan iki kare
    karşılaştırılır.

Kullanım (proje klasöründen, sanal ortam aktifken):
    python scripts/gercek_dunya_testi.py
    python scripts/gercek_dunya_testi.py --n-videos 300 --model artifacts/models/efficientnet_b0.pt

Çıktı:
    artifacts/metrics/external_accident.json
    artifacts/figures/external_examples.png
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import save_json  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.inference import Predictor  # noqa: E402


def default_model_path() -> Path:
    if config.SUMMARY_PATH.exists():
        best = json.loads(config.SUMMARY_PATH.read_text(encoding="utf-8")).get("best_model")
        if best and (config.MODELS_DIR / f"{best}.pt").exists():
            return config.MODELS_DIR / f"{best}.pt"
    pts = sorted(config.MODELS_DIR.glob("*.pt"))
    if not pts:
        raise SystemExit("artifacts/models içinde model bulunamadı. Önce Colab notebook'unu çalıştırın.")
    return pts[0]


def read_frame(path: Path, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, index))
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, default=config.ARCHIVE_DIR)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--n-videos", type=int, default=200)
    ap.add_argument("--after-sec", type=float, default=1.0)
    ap.add_argument("--before-sec", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    csv_path = args.archive / "metadata-real.csv"
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} bulunamadı. archive klasörünü proje köküne koyun veya --archive ile yol verin.")

    rows = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            p = args.archive / r.get("path", "")
            try:
                acc, total, dur = int(float(r["accident_frame"])), int(float(r["no_frames"])), float(r["duration"])
            except (KeyError, ValueError):
                continue
            if p.is_file() and total > 0 and dur > 0 and 0 <= acc < total:
                rows.append({"path": p, "acc": acc, "total": total, "fps": total / dur,
                             "type": r.get("type", ""), "weather": r.get("weather", ""),
                             "day_time": r.get("day_time", "")})
    if not rows:
        raise SystemExit("Kullanılabilir video bulunamadı.")

    # Eğitim/doğrulamada kareleri kullanılmış videolar bu testten çıkarılır (adil test).
    idx_path = config.DATA_ARTIFACTS_DIR / "dataset_index.csv"
    if idx_path.exists():
        import pandas as pd
        di = pd.read_csv(idx_path)
        if "video_id" in di:
            used = set(di.loc[di["split"].isin(["train", "val"]) & di["video_id"].notna(), "video_id"])
            before = len(rows)
            rows = [r for r in rows if r["path"].relative_to(args.archive).with_suffix("").as_posix().replace("/", "__") not in used]
            print(f"Eğitim/doğrulamada kullanılan {before - len(rows)} video testten çıkarıldı.")
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n_videos]

    model_path = args.model or default_model_path()
    predictor = Predictor(model_path)
    print(f"Model: {model_path.name} ({predictor.model_name}), eşik: {predictor.threshold:.2f}")
    print(f"{len(rows)} video işlenecek...")

    samples, frames, labels = [], [], []
    for k, r in enumerate(rows, 1):
        pos_idx = min(r["total"] - 1, r["acc"] + int(args.after_sec * r["fps"]))
        neg_idx = r["acc"] - int(args.before_sec * r["fps"])
        for idx, lab in ((pos_idx, 1), (neg_idx, 0)):
            if idx < 0:
                continue
            fr = read_frame(r["path"], idx)
            if fr is None:
                continue
            frames.append(fr); labels.append(lab)
            samples.append({"video": r["path"].name, "frame": idx, "label": lab,
                            "type": r["type"], "weather": r["weather"], "day_time": r["day_time"]})
        if k % 25 == 0:
            print(f"  {k}/{len(rows)} video okundu")

    probs = predictor.predict_frames(frames)
    for s, p in zip(samples, probs):
        s["prob"] = float(p)

    y = np.array(labels)
    metrics = compute_metrics(y, probs, threshold=predictor.threshold)

    # Alt grup analizi: gece/gündüz ve hava durumuna göre başarı
    subgroups = {}
    for key in ("day_time", "weather"):
        subgroups[key] = {}
        for val in sorted({s[key] for s in samples if s[key]}):
            idx = [i for i, s in enumerate(samples) if s[key] == val]
            yy, pp = y[idx], probs[idx]
            if len(set(yy)) == 2 and len(idx) >= 10:
                m = compute_metrics(yy, pp, predictor.threshold)
                subgroups[key][val] = {"n": len(idx), "accuracy": m["accuracy"], "f1": m["f1"], "roc_auc": m["roc_auc"]}

    out = {"model": predictor.model_name, "model_file": model_path.name, "n_videos": len(rows),
           "after_sec": args.after_sec, "before_sec": args.before_sec,
           "metrics": metrics, "subgroups": subgroups, "samples": samples}
    save_json(out, config.METRICS_DIR / "external_accident.json")

    # Örnek görseller: doğru ve yanlış tahminlerden birkaçı
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pred = (probs >= predictor.threshold).astype(int)
        groups = [("Doğru: Kaza Var", (y == 1) & (pred == 1)), ("Kaçırılan kaza", (y == 1) & (pred == 0)),
                  ("Doğru: Kaza Yok", (y == 0) & (pred == 0)), ("Yanlış alarm", (y == 0) & (pred == 1))]
        fig, axes = plt.subplots(4, 4, figsize=(14, 12))
        for row, (title, mask) in enumerate(groups):
            idxs = np.nonzero(mask)[0][:4]
            for col in range(4):
                ax = axes[row, col]; ax.axis("off")
                if col < len(idxs):
                    i = idxs[col]
                    ax.imshow(frames[i]); ax.set_title(f"{title}\np(kaza)={probs[i]:.2f}", fontsize=9)
        plt.tight_layout()
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(config.FIGURES_DIR / "external_examples.png", dpi=110)
        plt.close(fig)
    except Exception as exc:  # görsel üretimi isteğe bağlı
        print("Örnek görsel üretilemedi:", exc)

    print("\n=== Gerçek dünya testi sonuçları ===")
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        v = metrics[k]
        print(f"{k:>10}: {v:.3f}" if v is not None else f"{k:>10}: -")
    print(f"Kaydedildi: {config.METRICS_DIR / 'external_accident.json'}")


if __name__ == "__main__":
    main()
