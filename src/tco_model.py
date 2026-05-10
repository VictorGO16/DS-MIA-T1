"""Modelo TCO simplificado parametrizable.

Implementa la fórmula declarada en LEER.png:

    TCO_CLP_km = Precio_real / K_vida + Costo_energia / K_ref + Costo_mantencion / K_ref

donde Costo_energia = Costo_combustible (ICE) o Costo_electricidad (EV).

Se complementa con un TCO acumulado en CLP que multiplica por km/año y horizonte.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np
import pandas as pd

from .utils import KM_REFERENCIA, KM_VIDA_UTIL


@dataclass
class TCOInputs:
    precio_real: float            # CLP, precio del vehículo en términos reales
    costo_energia_anual: float    # CLP por 15.000 km (ICE: combustible · L/15.000km)
    costo_mantencion_anual: float # CLP por 15.000 km
    km_anual: int = 15_000
    horizonte_anios: int = 10
    inflacion_anual: float = 0.04
    km_vida_util: int = KM_VIDA_UTIL
    km_referencia: int = KM_REFERENCIA

    def as_dict(self) -> dict:
        return asdict(self)


def tco_clp_per_km(precio_real: float, costo_energia: float,
                    costo_mantencion: float,
                    km_vida: int = KM_VIDA_UTIL,
                    km_ref: int = KM_REFERENCIA) -> float:
    """Implementación literal de la fórmula del LEER.png."""
    return precio_real / km_vida + costo_energia / km_ref + costo_mantencion / km_ref


def tco_acumulado(inputs: TCOInputs) -> pd.DataFrame:
    """Devuelve un DF con TCO acumulado año a año.

    La adquisición se imputa en el año 0 (compra) y los costos operativos se
    inflactan al ritmo `inflacion_anual` (sobre los CLP nominales).
    """
    factor_km = inputs.km_anual / inputs.km_referencia
    rows = []
    acum = inputs.precio_real
    e0 = inputs.costo_energia_anual * factor_km
    m0 = inputs.costo_mantencion_anual * factor_km
    rows.append({"year": 0, "tco_anual": inputs.precio_real,
                 "tco_acumulado": acum,
                 "energia_anual": 0, "mantencion_anual": 0,
                 "adquisicion": inputs.precio_real})
    for y in range(1, inputs.horizonte_anios + 1):
        infl = (1 + inputs.inflacion_anual) ** (y - 1)
        e = e0 * infl
        m = m0 * infl
        anual = e + m
        acum += anual
        rows.append({"year": y, "tco_anual": anual, "tco_acumulado": acum,
                     "energia_anual": e, "mantencion_anual": m,
                     "adquisicion": 0})
    return pd.DataFrame(rows)


def compare_ev_vs_ice(ev: TCOInputs, ice: TCOInputs) -> pd.DataFrame:
    """Devuelve panel con TCO acumulado EV, ICE, diferencia y bandera de break-even."""
    e = tco_acumulado(ev).rename(columns={"tco_acumulado": "tco_ev",
                                           "tco_anual": "tco_ev_anual"})
    i = tco_acumulado(ice).rename(columns={"tco_acumulado": "tco_ice",
                                            "tco_anual": "tco_ice_anual"})
    out = e[["year", "tco_ev", "tco_ev_anual"]].merge(
        i[["year", "tco_ice", "tco_ice_anual"]], on="year")
    out["delta_ev_minus_ice"] = out["tco_ev"] - out["tco_ice"]
    out["ev_es_mas_barato"] = out["delta_ev_minus_ice"] <= 0
    return out


def break_even_year(comparison: pd.DataFrame) -> int | None:
    cross = comparison[comparison["delta_ev_minus_ice"] <= 0]
    return int(cross["year"].iloc[0]) if not cross.empty else None


def default_inputs_from_panel(panel: pd.DataFrame, year: int | None = None
                              ) -> tuple[TCOInputs, TCOInputs]:
    """Calibra inputs EV e ICE como medianas del panel para el año indicado."""
    if year is None:
        year = int(panel["ano"].max())
    snap = panel[panel["ano"] == year]
    out = []
    for tipo in ["EV", "ICE"]:
        sub = snap[snap["tipo"] == tipo]
        if sub.empty:
            # Fallback: muestra el último disponible
            sub = panel[panel["tipo"] == tipo].sort_values("fecha").tail(20)
        out.append(TCOInputs(
            precio_real=float(sub["precio_real"].median(skipna=True)),
            costo_energia_anual=float(sub["costo_energia"].median(skipna=True)),
            costo_mantencion_anual=float(sub["costo_mantencion"].median(skipna=True)),
        ))
    return out[0], out[1]


def sensitivity_grid(panel: pd.DataFrame,
                     km_grid: Iterable[int] = (8_000, 12_000, 15_000, 20_000, 25_000),
                     horizonte: int = 10) -> pd.DataFrame:
    """Sensibilidad del año de break-even respecto a km/año."""
    ev, ice = default_inputs_from_panel(panel)
    rows = []
    for km in km_grid:
        ev2 = TCOInputs(**{**ev.as_dict(), "km_anual": km, "horizonte_anios": horizonte})
        ic2 = TCOInputs(**{**ice.as_dict(), "km_anual": km, "horizonte_anios": horizonte})
        comp = compare_ev_vs_ice(ev2, ic2)
        rows.append({
            "km_anual": km,
            "break_even_year": break_even_year(comp),
            "delta_anio_horizonte": float(comp["delta_ev_minus_ice"].iloc[-1]),
        })
    return pd.DataFrame(rows)
