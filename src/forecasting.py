"""Proyección simple de gasolina 95 RM y TCO por tipo.

Usa Holt-Winters / SARIMAX de statsmodels con caída controlada a un modelo
lineal trivial cuando la serie es muy corta o falla la convergencia.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger()
warnings.filterwarnings("ignore")


def _train_test_split_time(s: pd.Series, test_size: int = 6):
    if len(s) <= test_size + 12:
        cut = max(int(len(s) * 0.8), len(s) - test_size)
        return s.iloc[:cut], s.iloc[cut:]
    return s.iloc[:-test_size], s.iloc[-test_size:]


def _eval(y_true: pd.Series, y_pred: pd.Series) -> dict:
    y_true, y_pred = y_true.align(y_pred, join="inner")
    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan}
    err = y_true - y_pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err / y_true.replace(0, np.nan)))) * 100
    return {"mae": mae, "rmse": rmse, "mape": mape}


def fit_forecast(series: pd.Series, horizon: int = 24,
                  method: str = "auto") -> pd.DataFrame:
    """Ajusta modelo y devuelve DataFrame con histórico + forecast + IC95.

    `method` ∈ {auto, holtwinters, sarimax, linear}.
    """
    s = series.dropna().sort_index().astype(float)
    if len(s) < 12:
        method = "linear"

    chosen = method
    if method == "auto":
        chosen = "holtwinters"

    fc, lo, hi = None, None, None
    metrics = {}
    try:
        if chosen == "holtwinters":
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            train, test = _train_test_split_time(s)
            m = ExponentialSmoothing(train, trend="add",
                                     seasonal="add" if len(train) >= 24 else None,
                                     seasonal_periods=12 if len(train) >= 24 else None
                                     ).fit(optimized=True)
            pred_test = m.forecast(len(test)) if len(test) else pd.Series(dtype=float)
            metrics = _eval(test, pred_test)
            full = ExponentialSmoothing(s, trend="add",
                                         seasonal="add" if len(s) >= 24 else None,
                                         seasonal_periods=12 if len(s) >= 24 else None
                                         ).fit(optimized=True)
            fc = full.forecast(horizon)
            resid_std = float(np.nanstd(full.resid))
            lo = fc - 1.96 * resid_std
            hi = fc + 1.96 * resid_std
        elif chosen == "sarimax":
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            train, test = _train_test_split_time(s)
            m = SARIMAX(train, order=(1, 1, 1),
                        seasonal_order=(1, 0, 1, 12) if len(train) >= 24 else (0, 0, 0, 0))
            r = m.fit(disp=False)
            pred_test = r.forecast(len(test)) if len(test) else pd.Series(dtype=float)
            metrics = _eval(test, pred_test)
            full_m = SARIMAX(s, order=(1, 1, 1),
                             seasonal_order=(1, 0, 1, 12) if len(s) >= 24 else (0, 0, 0, 0))
            full_r = full_m.fit(disp=False)
            fobj = full_r.get_forecast(horizon)
            fc = fobj.predicted_mean
            ic = fobj.conf_int(alpha=0.05)
            lo = ic.iloc[:, 0]; hi = ic.iloc[:, 1]
        else:
            raise RuntimeError("falling back to linear")
    except Exception as e:
        log.warning("Forecast %s falló (%s) — usando lineal", chosen, e)
        chosen = "linear"
        x = np.arange(len(s))
        coef = np.polyfit(x, s.values, 1)
        future_x = np.arange(len(s), len(s) + horizon)
        idx_future = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(),
                                    periods=horizon, freq="MS")
        fc = pd.Series(np.polyval(coef, future_x), index=idx_future)
        resid = s.values - np.polyval(coef, x)
        sigma = float(np.std(resid))
        lo = fc - 1.96 * sigma
        hi = fc + 1.96 * sigma
        metrics = {"mae": np.nan, "rmse": float(sigma), "mape": np.nan}

    hist = s.rename("y").to_frame().reset_index().rename(columns={"index": "fecha"})
    hist["tipo"] = "historico"
    fcdf = fc.rename("y").to_frame()
    fcdf["lo95"] = lo
    fcdf["hi95"] = hi
    fcdf = fcdf.reset_index().rename(columns={"index": "fecha"})
    fcdf["tipo"] = "forecast"
    fcdf["modelo"] = chosen
    out = pd.concat([hist, fcdf], ignore_index=True, sort=False)
    out.attrs["metrics"] = metrics
    out.attrs["model"] = chosen
    return out


def forecast_gasolina(gas_monthly: pd.DataFrame, horizon: int = 36) -> pd.DataFrame:
    if gas_monthly is None or gas_monthly.empty:
        return pd.DataFrame()
    s = gas_monthly.set_index("fecha")["gasolina95_clp_l"]
    return fit_forecast(s, horizon=horizon, method="holtwinters")


def forecast_tco_by_type(monthly_by_type: pd.DataFrame, horizon: int = 36) -> dict:
    out = {}
    if monthly_by_type is None or monthly_by_type.empty:
        return out
    for tipo, sub in monthly_by_type.groupby("tipo"):
        s = sub.set_index("fecha")["tco_clp_km"].dropna()
        if len(s) < 6:
            continue
        out[tipo] = fit_forecast(s, horizon=horizon, method="holtwinters")
    return out
