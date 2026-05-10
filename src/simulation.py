"""Simulación de Monte Carlo del año de break-even EV vs ICE.

Variables aleatorias por defecto:
- precio_real EV: lognormal calibrada con mediana e IQR del panel.
- precio_real ICE: idem.
- combustible CLP/L: empírico (resampleo del histórico mensual).
- electricidad CLP/kWh: empírico.
- km_anual: triangular (8.000 / 15.000 / 25.000).
- inflación: triangular (0.02 / 0.04 / 0.07).
- eficiencia ICE (km/L): truncnorm centrado en mediana del panel.
- consumo EV (kWh/100km): truncnorm centrado en mediana del panel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .tco_model import TCOInputs, compare_ev_vs_ice, break_even_year
from .utils import KM_REFERENCIA, get_logger

log = get_logger()


@dataclass
class MCConfig:
    n_iter: int = 5_000
    horizonte_anios: int = 12
    seed: int = 42


def _empirical_sampler(rng: np.random.Generator, values: np.ndarray):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return lambda n: np.full(n, np.nan)
    return lambda n: rng.choice(values, size=n, replace=True)


def _truncnorm(rng, mu, sigma, lo, hi, n):
    out = rng.normal(mu, sigma, size=n)
    return np.clip(out, lo, hi)


def calibrate(panel: pd.DataFrame, gas_monthly: pd.DataFrame,
              elec_monthly: pd.DataFrame) -> dict:
    """Devuelve dict con muestreadores parametrizados a partir de los datos."""
    last_year = int(panel["ano"].max())
    snap = panel[panel["ano"] == last_year]
    pri_ev = snap.loc[snap["tipo"] == "EV", "precio_real"].dropna()
    pri_ice = snap.loc[snap["tipo"] == "ICE", "precio_real"].dropna()

    # Lognormal calibrada por mediana + IQR
    def lognorm_params(s: pd.Series):
        med = float(s.median())
        iqr = float(s.quantile(0.75) - s.quantile(0.25))
        sigma = max(0.1, iqr / med * 0.74) if med > 0 else 0.2
        mu = np.log(med) if med > 0 else 0.0
        return mu, sigma

    mu_ev, sg_ev = lognorm_params(pri_ev)
    mu_ic, sg_ic = lognorm_params(pri_ice)

    rendimiento = snap.loc[snap["tipo"] == "ICE", "rendimiento_km_l"].dropna()
    consumo_ev = snap.loc[snap["tipo"] == "EV", "consumo_k_wh_100km"].dropna() if "consumo_k_wh_100km" in snap.columns else snap.loc[snap["tipo"] == "EV", "consumo_kwh_100km"].dropna()

    gas_vals = gas_monthly["gasolina95_clp_l"].dropna().values if gas_monthly is not None and not gas_monthly.empty else np.array([])
    elec_col = next((c for c in (elec_monthly.columns if elec_monthly is not None else []) if "elec" in c), None)
    elec_vals = elec_monthly[elec_col].dropna().values if elec_col else np.array([])

    return {
        "mu_ev": mu_ev, "sg_ev": sg_ev,
        "mu_ic": mu_ic, "sg_ic": sg_ic,
        "rendimiento_med": float(rendimiento.median()) if len(rendimiento) else 12.0,
        "rendimiento_sd": float(rendimiento.std()) if len(rendimiento) > 1 else 1.5,
        "consumo_ev_med": float(consumo_ev.median()) if len(consumo_ev) else 16.0,
        "consumo_ev_sd": float(consumo_ev.std()) if len(consumo_ev) > 1 else 2.0,
        "gas_vals": gas_vals,
        "elec_vals": elec_vals,
        "mant_ev_med": float(snap.loc[snap["tipo"] == "EV", "costo_mantencion"].median(skipna=True)) if "costo_mantencion" in snap.columns else 200_000,
        "mant_ic_med": float(snap.loc[snap["tipo"] == "ICE", "costo_mantencion"].median(skipna=True)) if "costo_mantencion" in snap.columns else 500_000,
    }


def run_monte_carlo(panel: pd.DataFrame, gas_monthly: pd.DataFrame,
                    elec_monthly: pd.DataFrame,
                    cfg: Optional[MCConfig] = None) -> pd.DataFrame:
    cfg = cfg or MCConfig()
    rng = np.random.default_rng(cfg.seed)
    p = calibrate(panel, gas_monthly, elec_monthly)

    n = cfg.n_iter

    pre_ev = rng.lognormal(p["mu_ev"], p["sg_ev"], n)
    pre_ic = rng.lognormal(p["mu_ic"], p["sg_ic"], n)

    sample_gas = _empirical_sampler(rng, p["gas_vals"])
    sample_elec = _empirical_sampler(rng, p["elec_vals"])
    gas = sample_gas(n)
    elec = sample_elec(n)

    rend = _truncnorm(rng, p["rendimiento_med"], max(p["rendimiento_sd"], 0.5),
                       6, 25, n)
    cons_ev = _truncnorm(rng, p["consumo_ev_med"], max(p["consumo_ev_sd"], 1),
                          8, 30, n)

    km_anual = rng.triangular(8_000, 15_000, 25_000, n)
    infl = rng.triangular(0.02, 0.04, 0.07, n)

    # Costo energía anual = combustible/(km/L) * km_anual; análogo para EV
    costo_comb_anual_ic = gas / np.maximum(rend, 1) * km_anual
    costo_elec_anual_ev = elec * (cons_ev / 100) * km_anual

    mant_ic = np.full(n, p["mant_ic_med"]) * (km_anual / KM_REFERENCIA)
    mant_ev = np.full(n, p["mant_ev_med"]) * (km_anual / KM_REFERENCIA)

    rows = []
    for i in range(n):
        ev_in = TCOInputs(
            precio_real=float(pre_ev[i]),
            costo_energia_anual=float(costo_elec_anual_ev[i] * KM_REFERENCIA / km_anual[i]),
            costo_mantencion_anual=float(p["mant_ev_med"]),
            km_anual=int(km_anual[i]),
            horizonte_anios=cfg.horizonte_anios,
            inflacion_anual=float(infl[i]),
        )
        ic_in = TCOInputs(
            precio_real=float(pre_ic[i]),
            costo_energia_anual=float(costo_comb_anual_ic[i] * KM_REFERENCIA / km_anual[i]),
            costo_mantencion_anual=float(p["mant_ic_med"]),
            km_anual=int(km_anual[i]),
            horizonte_anios=cfg.horizonte_anios,
            inflacion_anual=float(infl[i]),
        )
        comp = compare_ev_vs_ice(ev_in, ic_in)
        be = break_even_year(comp)
        rows.append({
            "iter": i,
            "be_year": be if be is not None else np.nan,
            "delta_horizonte": float(comp["delta_ev_minus_ice"].iloc[-1]),
            "precio_ev": pre_ev[i], "precio_ic": pre_ic[i],
            "gas_clp_l": gas[i], "elec_clp_kwh": elec[i],
            "rend_km_l": rend[i], "cons_ev_kwh100": cons_ev[i],
            "km_anual": int(km_anual[i]), "infl": float(infl[i]),
        })
    return pd.DataFrame(rows)


def summarize_mc(mc: pd.DataFrame) -> dict:
    if mc.empty:
        return {}
    be = mc["be_year"].dropna()
    return {
        "n_iter": int(len(mc)),
        "p_break_even_<=horizonte": round(float(be.notna().mean() if len(mc) else 0), 4) if False else round(float(len(be)) / float(len(mc)), 4),
        "be_mediana": float(be.median()) if len(be) else None,
        "be_p10": float(be.quantile(0.1)) if len(be) else None,
        "be_p90": float(be.quantile(0.9)) if len(be) else None,
        "p_be_<=5y": round(float((be <= 5).mean()), 4) if len(be) else 0.0,
        "p_be_<=8y": round(float((be <= 8).mean()), 4) if len(be) else 0.0,
        "delta_horizonte_mediana": float(mc["delta_horizonte"].median()),
    }
