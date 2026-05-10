"""Utilidades compartidas: rutas, IO, parámetros globales."""
from __future__ import annotations

from pathlib import Path
import json
import logging
import sys

import numpy as np
import pandas as pd


def project_root() -> Path:
    """Carpeta raíz del proyecto (project/).

    Funciona tanto si el módulo se importa desde notebook, dashboard o main.
    """
    here = Path(__file__).resolve()
    return here.parents[1]


PATHS = {
    "raw": project_root() / "data" / "raw",
    "processed": project_root() / "data" / "processed",
    "external": project_root() / "data" / "external",
    "figures": project_root() / "outputs" / "figures",
    "tables": project_root() / "outputs" / "tables",
    "reports": project_root() / "outputs" / "reports",
    "presentation": project_root() / "outputs" / "presentation",
}

# --- Constantes del modelo TCO simplificado (LEER.png) ---
KM_VIDA_UTIL = 100_000     # km usados para amortizar el precio de adquisición
KM_REFERENCIA = 15_000     # km usados para estimar costo anual energía/mantención
KM_ANUAL_DEFAULT = 15_000  # km/año del usuario tipo (sensibilizable)


def ensure_dirs() -> None:
    """Crea todas las carpetas de salida si no existen."""
    for p in PATHS.values():
        p.mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "ev_ice") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def parse_decimal_comma(s: pd.Series) -> pd.Series:
    """Convierte strings con coma decimal española a float."""
    if s.dtype.kind in ("f", "i"):
        return s.astype(float)
    return (
        s.astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
        .replace({"nan": np.nan, "None": np.nan, "": np.nan})
        .astype(float)
    )


def save_table(df: pd.DataFrame, name: str) -> Path:
    """Guarda un DataFrame como CSV en outputs/tables."""
    ensure_dirs()
    path = PATHS["tables"] / name
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def save_json(obj: dict, name: str, base: str = "tables") -> Path:
    ensure_dirs()
    path = PATHS[base] / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    return path
