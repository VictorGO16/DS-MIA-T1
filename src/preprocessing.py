"""Limpieza y estandarización de datasets crudos.

- Estandariza nombres de columnas, tipos, fechas y unidades.
- Construye el dataset analítico maestro listo para EDA y modelo TCO.
- Persiste salidas en data/processed/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import load_all
from .utils import PATHS, ensure_dirs, get_logger, save_table

log = get_logger()


def _normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.replace(" ", "_")
        .str.replace("á", "a").str.replace("é", "e").str.replace("í", "i")
        .str.replace("ó", "o").str.replace("ú", "u").str.replace("ñ", "n")
        .str.replace("Á", "A").str.replace("É", "E").str.replace("Í", "I")
        .str.replace("Ó", "O").str.replace("Ú", "U").str.replace("Ñ", "N")
        .str.lower()
    )
    return df


def quality_report(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Genera tabla con shape, nulos por columna y rango temporal."""
    rows = []
    for name, df in dfs.items():
        if df.empty:
            rows.append({"dataset": name, "n_rows": 0, "n_cols": 0,
                         "pct_nulls": np.nan, "fecha_min": None, "fecha_max": None})
            continue
        fecha_col = next((c for c in df.columns
                          if c.lower() in ("fecha", "fecha_evento")), None)
        fmin = fmax = None
        if fecha_col is not None:
            try:
                s = pd.to_datetime(df[fecha_col], errors="coerce")
                fmin, fmax = s.min(), s.max()
            except Exception:
                pass
        n_rows, n_cols = df.shape
        pct = float(df.isna().mean().mean()) * 100
        rows.append({
            "dataset": name, "n_rows": n_rows, "n_cols": n_cols,
            "pct_nulls": round(pct, 2),
            "fecha_min": fmin, "fecha_max": fmax,
        })
    return pd.DataFrame(rows)


def build_master_panel(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Construye el panel analítico maestro 2020-2026 a partir de data_modelaje_full.

    Por feedback del equipo (Tom, mayo 2026): data_modelaje_full contiene la
    integración correcta de precios EV (precio real ajustado al último IPC),
    mientras que el consolidado tiene precios EV deflactados al pasado, lo que
    distorsiona la comparación temporal.

    Si hace falta refuerza columnas faltantes con joins desde gasolina/electricidad.
    Devuelve un DataFrame mensual por (ano, mes, modelo, tipo).
    """
    df = dfs.get("data_modelaje_full", pd.DataFrame()).copy()
    if df.empty:
        log.warning("data_modelaje_full vacío — fallback al consolidado")
        df = dfs["consolidado"].copy()
        if df.empty:
            return df
        df = _normalize_cols(df)
    # data_modelaje_full ya viene con columnas snake_case correctas.
    df = df.dropna(subset=["fecha"]).copy()

    # Asegura tipos
    int_cols = ["ano", "mes", "km_referencia", "km_vida_util"]
    for c in int_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    # Refuerzo de gasolina si falta combustible_clp_l (mediana RM por mes)
    if "combustible_clp_l" in df.columns and df["combustible_clp_l"].isna().any():
        gas = dfs.get("gasolina95", pd.DataFrame())
        if not gas.empty:
            gas_m = (
                gas.groupby(["anio", "mes"])["precio_promedio_comuna_mes"]
                .median()
                .reset_index()
                .rename(columns={
                    "anio": "ano",
                    "precio_promedio_comuna_mes": "combustible_clp_l_proxy",
                })
            )
            df = df.merge(gas_m, on=["ano", "mes"], how="left")
            df["combustible_clp_l"] = df["combustible_clp_l"].fillna(
                df["combustible_clp_l_proxy"])
            df = df.drop(columns=["combustible_clp_l_proxy"])

    # Refuerzo de electricidad si falta
    if "electricidad_clp_k_wh" in df.columns or "electricidad_clp_kwh" in df.columns:
        col = "electricidad_clp_kwh" if "electricidad_clp_kwh" in df.columns else "electricidad_clp_k_wh"
        elec = dfs.get("electricidad", pd.DataFrame())
        if not elec.empty and df[col].isna().any():
            elec_m = elec[["anio", "mes", "Costo energia - Promedio Santiago"]].copy()
            elec_m = elec_m.rename(columns={
                "anio": "ano",
                "Costo energia - Promedio Santiago": "elec_proxy",
            })
            df = df.merge(elec_m, on=["ano", "mes"], how="left")
            df[col] = df[col].fillna(df["elec_proxy"])
            df = df.drop(columns=["elec_proxy"])

    df = df.sort_values(["fecha", "tipo", "modelo"]).reset_index(drop=True)
    return df


def aggregate_monthly_by_type(panel: pd.DataFrame) -> pd.DataFrame:
    """Mediana mensual por tipo (EV/ICE) de las variables clave.

    Devuelve un panel ancho que sirve para gráficos de evolución temporal.
    """
    if panel.empty:
        return panel
    cols_med = [
        "precio_real", "tco_clp_km", "costo_adquisicion_clp_km",
        "costo_energia_clp_km", "costo_mantencion_clp_km",
        "combustible_clp_l", "electricidad_clp_k_wh",
        "rendimiento_km_l", "consumo_k_wh_100km",
    ]
    cols_med = [c for c in cols_med if c in panel.columns]
    g = panel.groupby(["fecha", "tipo"])[cols_med].median().reset_index()
    return g


def gasolina_monthly_rm(dfs: dict[str, pd.DataFrame],
                         year_min: int = 2020) -> pd.DataFrame:
    """Serie mensual de gasolina 95 RM (mediana entre comunas).

    Por defecto filtra a year_min=2020 para alinear con el período del análisis
    EV vs ICE. El histórico 2018-2026 está disponible bajando year_min=2018.
    """
    gas = dfs.get("gasolina95", pd.DataFrame())
    if gas.empty:
        return gas
    g = (
        gas.groupby(["fecha", "anio", "mes"])
        ["precio_promedio_comuna_mes"].median().reset_index()
        .rename(columns={"precio_promedio_comuna_mes": "gasolina95_clp_l"})
        .sort_values("fecha")
    )
    if year_min is not None:
        g = g[g["anio"] >= year_min].reset_index(drop=True)
    return g


def electricidad_monthly(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Serie mensual de costo energía Santiago."""
    elec = dfs.get("electricidad", pd.DataFrame())
    if elec.empty:
        return elec
    cols = [c for c in elec.columns if "Costo energia" in c]
    out = elec[["fecha", "anio", "mes"] + cols].copy()
    out = out.rename(columns={cols[0]: "elec_clp_kwh"}) if cols else out
    return out.sort_values("fecha")


def run(persist: bool = True) -> dict[str, pd.DataFrame]:
    """Pipeline principal de preprocesamiento."""
    ensure_dirs()
    dfs = load_all()
    qr = quality_report(dfs)
    panel = build_master_panel(dfs)
    monthly_type = aggregate_monthly_by_type(panel)
    gas = gasolina_monthly_rm(dfs)
    elec = electricidad_monthly(dfs)

    if persist:
        save_table(qr, "data_quality_report.csv")
        if not panel.empty:
            panel.to_csv(PATHS["processed"] / "panel_master.csv", index=False)
        if not monthly_type.empty:
            monthly_type.to_csv(PATHS["processed"] / "monthly_by_type.csv", index=False)
        if not gas.empty:
            gas.to_csv(PATHS["processed"] / "gasolina95_rm_monthly.csv", index=False)
        if not elec.empty:
            elec.to_csv(PATHS["processed"] / "electricidad_monthly.csv", index=False)

    log.info("Preprocesamiento listo · panel=%s · monthly_by_type=%s",
             panel.shape, monthly_type.shape)

    return {
        "panel": panel,
        "monthly_by_type": monthly_type,
        "gasolina_monthly": gas,
        "elec_monthly": elec,
        "quality_report": qr,
    }


if __name__ == "__main__":
    run()
