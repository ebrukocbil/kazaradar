"""Eğitim çıktılarını (artifacts/) okuyan, önbellekli yardımcı fonksiyonlar."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path: Path) -> dict | None:
    path = Path(path)
    return _read_json(str(path), path.stat().st_mtime) if path.exists() else None


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def read_csv(path: Path) -> pd.DataFrame | None:
    path = Path(path)
    return _read_csv(str(path), path.stat().st_mtime) if path.exists() else None


def summary() -> dict | None:
    return read_json(config.SUMMARY_PATH)


def data_summary() -> dict | None:
    return read_json(config.DATA_ARTIFACTS_DIR / "data_summary.json")


def dataset_index() -> pd.DataFrame | None:
    return read_csv(config.DATA_ARTIFACTS_DIR / "dataset_index.csv")


def model_metrics(name: str) -> dict | None:
    return read_json(config.METRICS_DIR / f"{name}.json")


def history(name: str) -> dict | None:
    return read_json(config.HISTORY_DIR / f"{name}.json")


def available_models() -> list[str]:
    return [m for m in config.MODEL_NAMES if (config.MODELS_DIR / f"{m}.pt").exists()]


def figure(name: str) -> Path | None:
    p = config.FIGURES_DIR / name
    return p if p.exists() else None


def selected_model() -> str | None:
    models = available_models()
    if not models:
        return None
    key = st.session_state.get("model_key")
    if key in models:
        return key
    s = summary()
    return s["best_model"] if s and s.get("best_model") in models else models[0]


@st.cache_resource(show_spinner="Model yükleniyor...")
def _load_predictor(path: str, mtime: float):
    from src.inference import Predictor

    return Predictor(Path(path), device="cpu")


def predictor(name: str | None = None):
    name = name or selected_model()
    if not name:
        return None
    path = config.MODELS_DIR / f"{name}.pt"
    return _load_predictor(str(path), path.stat().st_mtime)


def archive_metadata() -> pd.DataFrame | None:
    """Elinizdeki ACCIDENT veri setinin metadata-real.csv dosyası (varsa), yalnızca diskte bulunan videolar."""
    csv_path = config.ARCHIVE_DIR / "metadata-real.csv"
    df = read_csv(csv_path)
    if df is None or "path" not in df:
        return None
    df = df.copy()
    df["abs_path"] = df["path"].map(lambda p: str(config.ARCHIVE_DIR / str(p)))
    df = df[df["abs_path"].map(lambda p: Path(p).is_file())]
    return df.reset_index(drop=True)
