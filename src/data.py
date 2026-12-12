"""Veri seti tarama, keşifsel analiz, benzer görüntü tespiti ve bölme.

Bu modül PyTorch'a bağımlı değildir (yalnızca numpy, pandas, OpenCV,
scikit-learn); böylece veri hazırlığı ayrı test edilebilir.

Neden benzer görüntü temizliği yapıyoruz?
    Kaggle'daki CCTV kaza veri seti, aynı videodan arka arkaya alınmış çok
    benzer kareler içerir. Bu kareler hem eğitim hem test bölümüne düşerse
    model test görüntüsünün "neredeyse aynısını" eğitimde görmüş olur ve
    başarı yapay olarak yüksek çıkar (veri sızıntısı / data leakage).
    Literatürde de bu veri seti için aynı sorun raporlanmıştır.
    Çözüm: her görüntünün algısal özetini (perceptual hash) çıkarıp benzer
    görüntüleri gruplamak ve bir grubun tamamını TEK bir bölüme koymak.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config

# --------------------------------------------------------------------------
# 1) Veri setini tarama
# --------------------------------------------------------------------------

_NEGATIVE_KEYS = ("nonaccident", "noaccident", "notaccident", "normal", "negative")
_POSITIVE_KEYS = ("accident", "crash", "collision", "positive")
_SPLIT_KEYS = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def label_from_path(path: Path) -> int | None:
    """Klasör adlarından etiketi çıkarır. Önce 'kaza yok' anahtarları aranır,
    çünkü 'nonaccident' kelimesi 'accident' kelimesini de içerir."""
    for part in reversed(path.parts[:-1]):
        n = _normalize(part)
        if any(k == n or n.startswith(k) for k in _NEGATIVE_KEYS):
            return 0
        if any(k == n or n.startswith(k) for k in _POSITIVE_KEYS):
            return 1
    return None


def original_split_from_path(path: Path) -> str:
    for part in path.parts[:-1]:
        n = _normalize(part)
        if n in _SPLIT_KEYS:
            return _SPLIT_KEYS[n]
    return "unknown"


def scan_image_folder(root: Path, source: str = "kaggle") -> pd.DataFrame:
    """Kök klasörü gezer ve her görüntü için (yol, etiket, orijinal bölüm, kaynak) üretir."""
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in config.IMAGE_EXTENSIONS or not p.is_file():
            continue
        label = label_from_path(p.relative_to(root))
        if label is None:
            continue
        rows.append({
            "path": str(p),
            "rel_path": str(p.relative_to(root)).replace("\\", "/"),
            "label": label,
            "class_name": config.CLASS_NAMES[label],
            "orig_split": original_split_from_path(p.relative_to(root)),
            "source": source,
        })
    if not rows:
        raise RuntimeError(f"{root} altında etiketlenebilir görüntü bulunamadı.")
    return pd.DataFrame(rows)


def add_image_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Keşifsel analiz için her görüntünün boyut ve parlaklık bilgisini ekler."""
    widths, heights, brightness, readable = [], [], [], []
    for p in df["path"]:
        img = cv2.imread(p)
        if img is None:
            widths.append(np.nan); heights.append(np.nan); brightness.append(np.nan); readable.append(False)
            continue
        h, w = img.shape[:2]
        widths.append(w); heights.append(h)
        brightness.append(float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()))
        readable.append(True)
    out = df.copy()
    out["width"], out["height"], out["brightness"], out["readable"] = widths, heights, brightness, readable
    return out


# --------------------------------------------------------------------------
# 2) Algısal özet (perceptual hash) ile benzer görüntü tespiti
# --------------------------------------------------------------------------

def perceptual_hash(path: str, hash_size: int = 8) -> int | None:
    """pHash: görüntü 32x32 griye indirilir, 2B ayrık kosinüs dönüşümü (DCT)
    alınır, en düşük frekanslı 8x8 katsayı medyanla karşılaştırılarak 64
    bitlik bir parmak izi oluşturulur. Benzer görüntülerin parmak izleri de
    benzerdir; küçük renk/sıkıştırma farklarından etkilenmez."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    size = hash_size * 4
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(img)[:hash_size, :hash_size]
    bits = (dct > np.median(dct)).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming_distance(a: str, b: str) -> int:
    """İki onaltılık (hex) hash arasındaki farklı bit sayısı."""
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def group_near_duplicates(df: pd.DataFrame, threshold: int = config.DUPLICATE_HASH_THRESHOLD) -> pd.DataFrame:
    """Benzer görüntüleri birleşim-bul (union-find) ile gruplar.

    Döndürülen tabloya iki sütun eklenir:
        phash  — görüntünün 64 bitlik algısal özeti
        group  — aynı gruptaki görüntüler birbirinin neredeyse aynısıdır
    """
    out = df.copy().reset_index(drop=True)
    hashes = [perceptual_hash(p) for p in out["path"]]
    valid = np.array([h is not None for h in hashes])
    out = out[valid].reset_index(drop=True)
    hash_arr = np.array([h for h in hashes if h is not None], dtype=np.uint64)
    out["phash"] = [f"{int(h):016x}" for h in hash_arr]

    n = len(out)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Bellek dostu olması için bloklar halinde karşılaştır.
    block = 1024
    for start in range(0, n, block):
        sub = hash_arr[start:start + block]
        xor = sub[:, None] ^ hash_arr[None, :]
        dist = np.unpackbits(xor.view(np.uint8).reshape(len(sub), n, 8), axis=2).sum(axis=2)
        ii, jj = np.nonzero(dist <= threshold)
        for i, j in zip(ii + start, jj):
            if i < j:
                ri, rj = find(int(i)), find(int(j))
                if ri != rj:
                    parent[rj] = ri

    # Aynı videodan gelen kareler (video_id) benzer olmasalar da aynı gruba konur:
    # bir videonun kareleri asla hem eğitim hem test bölümünde bulunmamalı.
    if "video_id" in out:
        first_of_video: dict = {}
        for i, vid in enumerate(out["video_id"]):
            if isinstance(vid, str) and vid:
                if vid in first_of_video:
                    ri, rj = find(first_of_video[vid]), find(i)
                    if ri != rj:
                        parent[rj] = ri
                else:
                    first_of_video[vid] = i

    roots = [find(i) for i in range(n)]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    out["group"] = [remap[r] for r in roots]
    return out


def leakage_report(df: pd.DataFrame, split_col: str = "orig_split") -> dict:
    """Verilen bölmede, test/val görüntülerinden kaçının eğitimde neredeyse
    aynısının bulunduğunu hesaplar (veri sızıntısı ölçüsü)."""
    report: dict = {"split_column": split_col}
    if split_col not in df or df[split_col].nunique() < 2:
        report["note"] = "Karşılaştırılacak birden fazla bölüm yok."
        return report
    train_groups = set(df.loc[df[split_col] == "train", "group"])
    for split in ("val", "test"):
        part = df[df[split_col] == split]
        if len(part) == 0:
            continue
        leaked = int(part["group"].isin(train_groups).sum())
        report[split] = {
            "images": int(len(part)),
            "leaked_images": leaked,
            "leaked_ratio": round(leaked / len(part), 4),
        }
    return report


def duplicate_stats(df: pd.DataFrame) -> dict:
    sizes = df.groupby("group").size()
    mixed = df.groupby("group")["label"].nunique()
    return {
        "images": int(len(df)),
        "groups": int(sizes.size),
        "groups_with_duplicates": int((sizes > 1).sum()),
        "images_in_duplicate_groups": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
        "groups_with_conflicting_labels": int((mixed > 1).sum()),
    }


def resolve_conflicting_groups(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Aynı grupta hem 'kaza var' hem 'kaza yok' etiketli görüntü varsa bu
    etiket gürültüsüdür; bu grupların görüntüleri çoğunluk etiketiyle
    tutarsız olanlar atılarak temizlenir."""
    keep = []
    removed = 0
    for _, g in df.groupby("group"):
        if g["label"].nunique() == 1:
            keep.append(g)
            continue
        majority = g["label"].mode().iloc[0]
        kept = g[g["label"] == majority]
        removed += len(g) - len(kept)
        keep.append(kept)
    return pd.concat(keep).sort_index(), removed


# --------------------------------------------------------------------------
# 3) Grup korumalı, sınıf oranını koruyan bölme
# --------------------------------------------------------------------------

def group_stratified_split(df: pd.DataFrame, val_ratio: float = config.VAL_RATIO,
                           test_ratio: float = config.TEST_RATIO, seed: int = config.SEED) -> pd.DataFrame:
    """Benzer görüntü gruplarını bölmeden, sınıf oranlarını koruyarak
    train/val/test ayırır (scikit-learn StratifiedGroupKFold)."""
    from sklearn.model_selection import StratifiedGroupKFold

    out = df.copy().reset_index(drop=True)
    out["split"] = "train"

    n_test = max(2, round(1 / test_ratio))
    sgkf = StratifiedGroupKFold(n_splits=n_test, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(out, out["label"], out["group"]))
    out.loc[test_idx, "split"] = "test"

    rest = out[out["split"] == "train"]
    n_val = max(2, round((1 - test_ratio) / val_ratio))
    sgkf = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=seed + 1)
    _, val_local = next(sgkf.split(rest, rest["label"], rest["group"]))
    out.loc[rest.index[val_local], "split"] = "val"

    # Güvenlik kontrolü: hiçbir grup iki bölümde birden olmamalı.
    assert out.groupby("group")["split"].nunique().max() == 1, "Grup sızıntısı var!"
    return out


def split_summary(df: pd.DataFrame, split_col: str = "split") -> dict:
    table = df.groupby([split_col, "class_name"]).size().unstack(fill_value=0)
    return {split: {cls: int(v) for cls, v in row.items()} for split, row in table.iterrows()}


def export_sample_thumbnails(df: pd.DataFrame, out_dir: Path, n_per_class: int = 8,
                             max_side: int = 360, seed: int = config.SEED) -> list[dict]:
    """Streamlit uygulamasının veri seti olmadan da örnek gösterebilmesi için
    her sınıftan birkaç küçük görüntüyü artifacts/data/samples altına kopyalar."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for label, cls in enumerate(config.CLASS_NAMES):
        part = df[df["label"] == label]
        part = part.sample(min(n_per_class, len(part)), random_state=seed)
        for k, row in enumerate(part.itertuples()):
            img = cv2.imread(row.path)
            if img is None:
                continue
            s = max_side / max(img.shape[:2])
            if s < 1:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            name = f"{'kaza_var' if label else 'kaza_yok'}_{k:02d}.jpg"
            cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            records.append({"file": name, "label": label, "class_name": cls})
    return records


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
