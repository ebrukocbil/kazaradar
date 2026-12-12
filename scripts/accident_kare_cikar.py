#!/usr/bin/env python3
"""ACCIDENT veri setinden eğitim karesi çıkarır → accident_frames.zip

Neden?
    Kaggle veri seti 989 görüntü içeriyor ama bunlar yalnızca ~185 farklı
    sahneden geliyor. Model bu kadar az sahneyle görmediği kameralara
    genelleyemiyor. ACCIDENT veri setinde ~2.000 farklı kameradan gerçek kaza
    videosu var; her videodan birkaç kare alarak sahne çeşitliliğini
    10 kattan fazla artırıyoruz.

Hangi kareler alınır? (metadata-real.csv'deki accident_frame'e göre)
    Kaza Var  : kazadan 0.5 ve 1.5 saniye SONRAKİ kareler
    Kaza Yok  : kazadan 3 ve 6 saniye ÖNCEKİ kareler (video yeterince uzunsa)
    Aynı videodan gelen tüm kareler eğitimde aynı gruba konur; böylece bir
    videonun kareleri hem eğitim hem test bölümüne düşmez (veri sızıntısı yok).

Kullanım (proje klasöründe, sanal ortam aktifken):
    python scripts/accident_kare_cikar.py
    python scripts/accident_kare_cikar.py --max-videos 800        (daha hızlı / daha küçük)

Çıktı: proje klasöründe accident_frames.zip  → bunu Drive'daki proje klasörüne yükleyin.
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import sys
import time
import zipfile
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", type=Path, default=config.ARCHIVE_DIR)
    ap.add_argument("--out", type=Path, default=ROOT / "accident_frames.zip")
    ap.add_argument("--max-videos", type=int, default=1200)
    ap.add_argument("--pos", type=str, default="0.5,1.5", help="kazadan SONRA saniye (virgülle)")
    ap.add_argument("--neg", type=str, default="3,6", help="kazadan ÖNCE saniye (virgülle)")
    ap.add_argument("--max-side", type=int, default=480)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    csv_path = args.archive / "metadata-real.csv"
    if not csv_path.exists():
        raise SystemExit(f"Bulunamadı: {csv_path}\narchive klasörünü proje klasörünün içine koyun.")
    pos_off = [float(x) for x in args.pos.split(",") if x]
    neg_off = [float(x) for x in args.neg.split(",") if x]

    rows = []
    with csv_path.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            p = args.archive / r.get("path", "")
            try:
                acc, total, dur = int(float(r["accident_frame"])), int(float(r["no_frames"])), float(r["duration"])
            except (KeyError, ValueError, TypeError):
                continue
            if p.is_file() and total > 0 and dur > 0 and 0 <= acc < total:
                rows.append({"path": p, "acc": acc, "total": total, "fps": total / dur,
                             "type": r.get("type", ""), "weather": r.get("weather", ""), "day_time": r.get("day_time", "")})
    if not rows:
        raise SystemExit("Diskte metadata ile eşleşen video bulunamadı. archive/real_videos klasörünü kontrol edin.")
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.max_videos]
    print(f"{len(rows)} video işlenecek → {args.out}")

    manifest = io.StringIO()
    w = csv.writer(manifest)
    w.writerow(["rel_path", "video_id", "label", "frame", "offset_sec", "type", "weather", "day_time"])
    n_pos = n_neg = 0
    t0 = time.time()
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_STORED) as zf:
        for k, r in enumerate(rows, 1):
            vid = r["path"].relative_to(args.archive).with_suffix("").as_posix().replace("/", "__")
            targets = [(r["acc"] + int(o * r["fps"]), 1, o) for o in pos_off] + \
                      [(r["acc"] - int(o * r["fps"]), 0, -o) for o in neg_off]
            cap = cv2.VideoCapture(str(r["path"]))
            for idx, label, off in targets:
                if not (0 <= idx < r["total"]):
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok:
                    continue
                s = args.max_side / max(frame.shape[:2])
                if s < 1:
                    frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    continue
                folder = "Accident" if label else "Non Accident"
                rel = f"accident_frames/{folder}/{vid}_f{idx}.jpg"
                zf.writestr(rel, buf.tobytes())
                w.writerow([rel, vid, label, idx, off, r["type"], r["weather"], r["day_time"]])
                n_pos += label; n_neg += 1 - label
            cap.release()
            if k % 50 == 0 or k == len(rows):
                el = time.time() - t0
                print(f"  {k}/{len(rows)} video · {n_pos} kaza / {n_neg} normal kare · "
                      f"kalan ~{el / k * (len(rows) - k) / 60:.1f} dk")
        zf.writestr("accident_frames/manifest.csv", manifest.getvalue())

    mb = args.out.stat().st_size / 1e6
    print(f"\n✅ Bitti: {args.out} ({mb:.0f} MB) · {n_pos} 'Kaza Var' + {n_neg} 'Kaza Yok' kare")
    print("Bu dosyayı Google Drive'daki proje klasörüne (src klasörünün yanına) yükleyin.")


if __name__ == "__main__":
    main()
