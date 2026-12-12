"""Eğitim döngüsü: iki aşamalı transfer learning, erken durdurma, öğrenme
oranı planlaması ve epoch bazında öğrenme eğrisi kaydı.

Aşırı öğrenmeye (overfitting) karşı kullanılan yöntemler:
    - Veri artırma (datasets.py)
    - Dropout (models.py)
    - Weight decay (AdamW, L2 düzenlileştirmenin doğru uygulanmış hali)
    - Label smoothing (modelin aşırı emin olmasını engeller)
    - Erken durdurma (early stopping): doğrulama kaybı `patience` epoch
      boyunca iyileşmezse eğitim durur ve EN İYİ epoch'un ağırlıkları geri yüklenir
    - Öğrenme oranı planlaması (ReduceLROnPlateau)
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from .models import set_backbone_trainable


@dataclass
class TrainConfig:
    model_name: str
    epochs: int = 30
    lr: float = 3e-4                 # 2. aşama (ince ayar) / sıfırdan eğitim öğrenme oranı
    head_lr: float = 1e-3            # 1. aşama (yalnızca sınıflandırıcı) öğrenme oranı
    warmup_epochs: int = 3           # 1. aşama epoch sayısı (önceden eğitilmiş modeller için)
    weight_decay: float = 1e-4
    dropout: float = 0.3
    label_smoothing: float = 0.1
    batch_size: int = 32
    patience: int = 6                # erken durdurma sabrı
    augment: bool = True
    early_stopping: bool = True
    class_weights: list[float] | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None) -> dict:
    """Bir epoch eğitim (optimizer verilirse) veya değerlendirme yapar."""
    train = optimizer is not None
    model.train(train)
    total_loss, y_true, y_pred = 0.0, [], []
    use_amp = scaler is not None and device.type == "cuda"

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()      # geri yayılım (backpropagation)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()                    # geri yayılım (backpropagation)
                    optimizer.step()                   # ağırlık güncellemesi
            total_loss += loss.item() * len(y)
            y_true.extend(y.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())

    n = max(len(y_true), 1)
    y_true_a, y_pred_a = np.array(y_true), np.array(y_pred)
    return {
        "loss": total_loss / n,
        "acc": float((y_true_a == y_pred_a).mean()) if len(y_true) else 0.0,
        "f1": float(f1_score(y_true_a, y_pred_a, zero_division=0)) if len(y_true) else 0.0,
    }


def train_model(model: nn.Module, loaders: dict, cfg: TrainConfig, device: torch.device,
                verbose: bool = True) -> tuple[nn.Module, dict]:
    """Modeli eğitir; en iyi doğrulama kaybına sahip ağırlıkları geri yükleyip
    modeli ve epoch epoch geçmişi (history) döndürür."""
    model.to(device)
    weight = torch.tensor(cfg.class_weights, dtype=torch.float32, device=device) if cfg.class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    pretrained_stage = cfg.model_name != "simple_cnn" and cfg.warmup_epochs > 0
    if pretrained_stage:
        set_backbone_trainable(model, cfg.model_name, trainable=False)
        optimizer = _make_optimizer(model, cfg.head_lr, cfg.weight_decay)
        stage = "1-sınıflandırıcı"
    else:
        set_backbone_trainable(model, cfg.model_name, trainable=True)
        optimizer = _make_optimizer(model, cfg.lr, cfg.weight_decay)
        stage = "tam-eğitim"
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    history = {"epoch": [], "stage": [], "lr": [], "train_loss": [], "train_acc": [], "train_f1": [],
               "val_loss": [], "val_acc": [], "val_f1": [], "seconds": []}
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0

    for epoch in range(1, cfg.epochs + 1):
        if pretrained_stage and epoch == cfg.warmup_epochs + 1:
            # 2. aşama: tüm ağı aç, küçük öğrenme oranıyla ince ayar yap.
            set_backbone_trainable(model, cfg.model_name, trainable=True)
            optimizer = _make_optimizer(model, cfg.lr, cfg.weight_decay)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
            stage = "2-ince-ayar"
            bad_epochs = 0

        t0 = time.time()
        tr = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler)
        va = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step(va["loss"])
        lr_now = optimizer.param_groups[0]["lr"]

        for k, v in (("epoch", epoch), ("stage", stage), ("lr", lr_now),
                     ("train_loss", tr["loss"]), ("train_acc", tr["acc"]), ("train_f1", tr["f1"]),
                     ("val_loss", va["loss"]), ("val_acc", va["acc"]), ("val_f1", va["f1"]),
                     ("seconds", time.time() - t0)):
            history[k].append(v)

        improved = va["loss"] < best_loss - 1e-4
        if improved:
            best_loss, best_epoch, bad_epochs = va["loss"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

        if verbose:
            mark = " *" if improved else ""
            print(f"[{cfg.model_name}] epoch {epoch:02d} ({stage}) lr={lr_now:.1e} | "
                  f"train loss {tr['loss']:.4f} acc {tr['acc']:.3f} | "
                  f"val loss {va['loss']:.4f} acc {va['acc']:.3f} f1 {va['f1']:.3f}{mark}")

        if cfg.early_stopping and bad_epochs >= cfg.patience:
            if verbose:
                print(f"  Erken durdurma: {cfg.patience} epoch boyunca iyileşme yok. En iyi epoch: {best_epoch}")
            break

    if best_state is not None and cfg.early_stopping:
        model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch if cfg.early_stopping else history["epoch"][-1]
    history["best_val_loss"] = best_loss
    history["stopped_early"] = cfg.early_stopping and len(history["epoch"]) < cfg.epochs
    history["config"] = cfg.to_dict()
    return model, history
