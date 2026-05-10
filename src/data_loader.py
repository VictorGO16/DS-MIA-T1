"""Carga robusta de los CSV crudos del proyecto.

Cada función devuelve un DataFrame con columnas estandarizadas y tipos correctos.
Si un archivo no está disponible se devuelve un DataFrame vacío con las
columnas esperadas y se registra un warning, para que el pipeline siga corriendo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import PATHS, get_logger, parse_decimal_comma

log = get_logger()

RAW = PATHS["raw"]


def _safe_read(path: Path, **kw) -> pd.DataFrame:
    if not path.exists():
        log.warning("Archivo no encontrado: %s — se devuelve DF vacío", path.name)
        return pd.DataFrame()
    return pd.read_csv(path, **kw)


def load_consolidado() -> pd.DataFrame:
    """consolidado_EV_vs_ICE_con_TCO_CLP_km.csv — separado por ;"""
    df = _safe_read(RAW / "consolidado_EV_vs_ICE_con_TCO_CLP_km.csv", sep=";")
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    df["Año"] = df["Año"].astype(int)
    df["Mes"] = df["Mes"].astype(int)
    df["Fecha"] = pd.to_datetime(
        dict(year=df["Año"], month=df["Mes"], day=1), errors="coerce"
    )
    num_cols = [
        "Precio_entrada", "IPC", "Precio_real", "Rendimiento_km_L",
        "Autonomia_km", "Capacidad_bateria_kWh", "Consumo_kWh_100km",
        "Combustible_CLP_L", "Electricidad_CLP_kWh", "Km_referencia",
        "Costo_combustible", "Costo_electricidad", "Costo_energia",
        "Costo_mantencion", "Km_vida_util", "Costo_adquisicion_CLP_km",
        "Costo_energia_CLP_km", "Costo_mantencion_CLP_km", "TCO_CLP_km",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "."), errors="coerce")
    return df


def load_data_modelaje_full() -> pd.DataFrame:
    df = _safe_read(RAW / "data_modelaje_full.csv")
    if df.empty:
        return df
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["fecha"] = pd.to_datetime(
        dict(year=df["ano"], month=df["mes"], day=1), errors="coerce"
    )
    return df


def load_ice_retro() -> pd.DataFrame:
    df = _safe_read(RAW / "ICE_precios_retroproyectados_mensual.csv")
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    df["Fecha"] = pd.to_datetime(df["Fecha"], errors="coerce")
    return df


def load_ev_proyectados() -> pd.DataFrame:
    df = _safe_read(RAW / "EV_precios_proyectados_mensual_2020_2050.csv", sep=";")
    if df.empty:
        return df
    df["Fecha"] = pd.to_datetime(df["Fecha"], format="%d-%m-%Y", errors="coerce")
    return df


def load_gasolina_95() -> pd.DataFrame:
    df = _safe_read(RAW / "precio_95_rm_comuna_mes_2018_2026_consolidado.csv")
    if df.empty:
        return df
    df["fecha"] = pd.to_datetime(df["fecha"], format="%d-%m-%Y", errors="coerce")
    df = df.rename(columns={"año": "anio", "año_mes": "anio_mes"})
    return df


def load_electricidad() -> pd.DataFrame:
    df = _safe_read(RAW / "Energia_santiago_mes_a_mes.csv", sep=";")
    if df.empty:
        return df
    df["fecha"] = pd.to_datetime(df["fecha"], format="%Y-%m", errors="coerce")
    # Convierte columnas numéricas con coma decimal
    for c in df.columns:
        if c in ("archivo_origen", "fecha", "anio", "mes", "n_comunas"):
            continue
        df[c] = parse_decimal_comma(df[c])
    return df


def load_mantenciones_ice() -> pd.DataFrame:
    df = _safe_read(RAW / "mantenciones_consolidado_unico.csv")
    if df.empty:
        return df
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def load_mantenciones_ev() -> pd.DataFrame:
    df = _safe_read(RAW / "EV_con_mantenciones.csv", sep=";")
    if df.empty:
        return df
    df.columns = [c.strip() for c in df.columns]
    if "Capacidad batería (kWh)" in df.columns:
        df["Capacidad batería (kWh)"] = parse_decimal_comma(df["Capacidad batería (kWh)"])
    return df


def load_all() -> dict[str, pd.DataFrame]:
    """Carga todos los datasets disponibles en un dict."""
    return {
        "consolidado": load_consolidado(),
        "data_modelaje_full": load_data_modelaje_full(),
        "ice_retro": load_ice_retro(),
        "ev_proy": load_ev_proyectados(),
        "gasolina95": load_gasolina_95(),
        "electricidad": load_electricidad(),
        "mant_ice": load_mantenciones_ice(),
        "mant_ev": load_mantenciones_ev(),
    }
