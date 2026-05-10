"""Feature engineering: precio real, lags, medias móviles, volatilidad, brecha EV–ICE."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import PATHS, get_logger, save_table

log = get_logger()


def add_real_price(df: pd.DataFrame, ipc_col: str = "ipc",
                    nominal_col: str = "precio_entrada",
                    base_ipc: float | None = None) -> pd.DataFrame:
    """Agrega columna 'precio_real_calc' = nominal · IPC_base / IPC_t.

    Si base_ipc no se entrega usa el último IPC disponible.
    """
    out = df.copy()
    if ipc_col not in out.columns or nominal_col not in out.columns:
        return out
    if base_ipc is None:
        base_ipc = float(out[ipc_col].dropna().iloc[-1])
    out["precio_real_calc"] = out[nominal_col] * base_ipc / out[ipc_col]
    return out


def rolling_features(series: pd.Series, windows=(3, 12)) -> pd.DataFrame:
    """Devuelve DF con rolling mean y rolling std para cada ventana."""
    feats = {}
    for w in windows:
        feats[f"roll_mean_{w}"] = series.rolling(w, min_periods=max(2, w // 2)).mean()
        feats[f"roll_std_{w}"] = series.rolling(w, min_periods=max(2, w // 2)).std()
    return pd.DataFrame(feats, index=series.index)


def lags(series: pd.Series, ks=(1, 3, 6, 12)) -> pd.DataFrame:
    return pd.DataFrame({f"lag_{k}": series.shift(k) for k in ks}, index=series.index)


def gasolina_features(gas_monthly: pd.DataFrame) -> pd.DataFrame:
    """Variación %, rolling y lags sobre la serie mensual de gasolina 95 RM."""
    if gas_monthly is None or gas_monthly.empty:
        return pd.DataFrame()
    g = gas_monthly.sort_values("fecha").copy().reset_index(drop=True)
    s = g["gasolina95_clp_l"]
    g["pct_chg_m"] = s.pct_change()
    g["pct_chg_yoy"] = s.pct_change(12)
    g = pd.concat([g, rolling_features(s)], axis=1)
    g = pd.concat([g, lags(s)], axis=1)
    return g


def gap_ev_ice(monthly_by_type: pd.DataFrame) -> pd.DataFrame:
    """A partir de medianas mensuales por tipo, devuelve panel ancho con brechas."""
    if monthly_by_type is None or monthly_by_type.empty:
        return pd.DataFrame()
    wide = monthly_by_type.pivot_table(index="fecha", columns="tipo",
                                       values=["tco_clp_km", "precio_real",
                                               "costo_adquisicion_clp_km",
                                               "costo_energia_clp_km",
                                               "costo_mantencion_clp_km"])
    wide.columns = [f"{a}_{b.lower()}" for a, b in wide.columns]
    wide = wide.reset_index().sort_values("fecha")
    if "tco_clp_km_ev" in wide and "tco_clp_km_ice" in wide:
        wide["gap_tco_ev_minus_ice"] = wide["tco_clp_km_ev"] - wide["tco_clp_km_ice"]
        wide["ratio_tco_ev_ice"] = wide["tco_clp_km_ev"] / wide["tco_clp_km_ice"]
    return wide


def cumulative_tco_panel(panel: pd.DataFrame, km_anual: int = 15_000,
                         years: int = 10) -> pd.DataFrame:
    """Construye TCO acumulado por año-de-tenencia para EV mediano e ICE mediano.

    Toma medianas de los componentes en el último año disponible y proyecta
    el TCO acumulado bajo supuesto de costos constantes.
    """
    if panel.empty:
        return panel
    last_year = int(panel["ano"].max())
    snap = panel[panel["ano"] == last_year]
    rows = []
    for tipo in ["EV", "ICE"]:
        sub = snap[snap["tipo"] == tipo]
        if sub.empty:
            continue
        precio = float(sub["precio_real"].median(skipna=True))
        e_anual = float(sub["costo_energia"].median(skipna=True)) if "costo_energia" in sub else np.nan
        m_anual = float(sub["costo_mantencion"].median(skipna=True)) if "costo_mantencion" in sub else np.nan
        # Escala a km_anual respecto del km_referencia=15.000
        factor = km_anual / 15_000
        for y in range(1, years + 1):
            rows.append({
                "tipo": tipo,
                "year": y,
                "tco_acum": precio + (e_anual + m_anual) * factor * y,
                "precio_inicial": precio,
                "costo_energia_anual": e_anual * factor,
                "costo_mantencion_anual": m_anual * factor,
            })
    return pd.DataFrame(rows)


def break_even_year(cum_panel: pd.DataFrame) -> dict:
    """Calcula el año (entero) en que TCO_EV ≤ TCO_ICE acumulado.

    Si nunca cruza dentro del horizonte devuelve None.
    """
    if cum_panel.empty:
        return {"break_even_year": None, "horizonte": None}
    wide = cum_panel.pivot(index="year", columns="tipo", values="tco_acum")
    if "EV" not in wide or "ICE" not in wide:
        return {"break_even_year": None, "horizonte": int(cum_panel["year"].max())}
    diff = wide["EV"] - wide["ICE"]
    cross = diff[diff <= 0]
    be = int(cross.index.min()) if not cross.empty else None
    return {
        "break_even_year": be,
        "horizonte": int(wide.index.max()),
        "tco_ev_y1": float(wide["EV"].iloc[0]),
        "tco_ice_y1": float(wide["ICE"].iloc[0]),
        "tco_ev_yn": float(wide["EV"].iloc[-1]),
        "tco_ice_yn": float(wide["ICE"].iloc[-1]),
    }


def run(processed: dict) -> dict:
    """Aplica feature engineering y persiste artefactos."""
    out = {}
    if not processed["gasolina_monthly"].empty:
        gas_fe = gasolina_features(processed["gasolina_monthly"])
        out["gasolina_features"] = gas_fe
        gas_fe.to_csv(PATHS["processed"] / "gasolina95_features.csv", index=False)

    if not processed["monthly_by_type"].empty:
        gap = gap_ev_ice(processed["monthly_by_type"])
        out["gap_ev_ice"] = gap
        gap.to_csv(PATHS["processed"] / "gap_ev_ice_monthly.csv", index=False)

    cum = cumulative_tco_panel(processed["panel"])
    out["cum_tco"] = cum
    if not cum.empty:
        cum.to_csv(PATHS["processed"] / "cumulative_tco.csv", index=False)
        be = break_even_year(cum)
        out["break_even"] = be
        save_table(pd.DataFrame([be]), "break_even_simple.csv")
    log.info("Feature engineering listo")
    return out


if __name__ == "__main__":
    from .preprocessing import run as pre_run
    p = pre_run()
    run(p)
