"""Test seti üzerinde tahmin ve performans metrikleri.

Kaza tespitinde neden yalnızca doğruluk (accuracy) yetmez?
    Bir kazayı kaçırmak (yanlış negatif), olmayan bir kaza için alarm
    vermekten (yanlış pozitif) çok daha maliyetlidir. Bu yüzden duyarlılık
    (recall), kesinlik (precision), F1 ve eşikten bağımsız ROC-AUC / PR-AUC
    birlikte raporlanır.
"""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm


def predict_proba(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """(gerçek etiketler, 'kaza var' olasılıkları) döndürür."""
    import torch

    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for x, y in loader:
            prob = torch.softmax(model(x.to(device)), dim=1)[:, 1]
            ys.extend(y.tolist())
            ps.extend(prob.cpu().tolist())
    return np.array(ys), np.array(ps)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    has_both = len(np.unique(y_true)) == 2
    fpr, tpr, roc_thr = skm.roc_curve(y_true, y_prob) if has_both else (np.array([0, 1]), np.array([0, 1]), np.array([1, 0]))
    prec_c, rec_c, _ = skm.precision_recall_curve(y_true, y_prob) if has_both else (np.array([1]), np.array([0]), None)

    return {
        "threshold": threshold,
        "n_samples": int(len(y_true)),
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_pred)) if has_both else None,
        "precision": float(skm.precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(skm.recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "f1": float(skm.f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(skm.roc_auc_score(y_true, y_prob)) if has_both else None,
        "pr_auc": float(skm.average_precision_score(y_true, y_prob)) if has_both else None,
        "mcc": float(skm.matthews_corrcoef(y_true, y_pred)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": {"fpr": _thin(fpr), "tpr": _thin(tpr)},
        "pr_curve": {"precision": _thin(prec_c), "recall": _thin(rec_c)},
    }


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5,
                 n_boot: int = 1000, seed: int = 42) -> dict:
    """Bootstrap ile %95 güven aralığı: test seti küçükken sonucun ne kadar
    oynak olduğunu gösterir. Test örnekleri yerine koyarak yeniden örneklenir,
    her örneklemde metrik tekrar hesaplanır; 2.5 ve 97.5 yüzdelikleri alınır."""
    rng = np.random.default_rng(seed)
    y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    vals = {"accuracy": [], "f1": [], "roc_auc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        yt, yp = y_true[idx], y_prob[idx]
        pred = (yp >= threshold).astype(int)
        vals["accuracy"].append(skm.accuracy_score(yt, pred))
        vals["f1"].append(skm.f1_score(yt, pred, zero_division=0))
        if len(np.unique(yt)) == 2:
            vals["roc_auc"].append(skm.roc_auc_score(yt, yp))
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in vals.items() if v}


def pick_threshold_balanced(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Dengeli doğruluğu (iki sınıfın duyarlılıklarının ortalaması = Youden J'nin karşılığı)
    en yüksek yapan eşik. Eşitlikte 0.5'e en yakın olan seçilir.

    Neden F1 değil? Pozitif sınıf çoğunluktayken F1'i en yüksek yapan eşik genellikle
    çok düşüktür ve model neredeyse her şeye 'kaza var' der; dengeli doğruluk ise bu
    stratejiye yalnızca 0.5 verir."""
    y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, dtype=float)
    best_t, best_s = 0.5, -1.0
    for t in np.round(np.linspace(0.05, 0.95, 91), 2):
        s = skm.balanced_accuracy_score(y_true, (y_prob >= t).astype(int))
        if s > best_s + 1e-9 or (abs(s - best_s) < 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_s = float(t), s
    return best_t


def threshold_sweep(y_true: np.ndarray, y_prob: np.ndarray, steps: int = 19) -> list[dict]:
    """Farklı karar eşiklerinde precision/recall/F1 değişimi (eşik seçimi analizi)."""
    rows = []
    for t in np.linspace(0.05, 0.95, steps):
        y_pred = (y_prob >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 3),
            "precision": float(skm.precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(skm.recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(skm.f1_score(y_true, y_pred, zero_division=0)),
        })
    return rows


def _thin(arr, max_points: int = 200) -> list[float]:
    arr = np.asarray(arr, dtype=float)
    if len(arr) > max_points:
        idx = np.linspace(0, len(arr) - 1, max_points).round().astype(int)
        arr = arr[idx]
    return [round(float(v), 5) for v in arr]
