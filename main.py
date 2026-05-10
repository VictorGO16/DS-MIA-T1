"""Pipeline principal del proyecto EV vs ICE Chile.

Ejecuta todas las etapas:
1. Preprocesamiento.
2. Feature engineering.
3. EDA + visualizaciones.
4. Modelo TCO base + sensibilidad.
5. Forecast (gasolina y TCO).
6. Simulación Monte Carlo.
7. Persistencia de tablas e imágenes.

Uso:
    python main.py [--mc-iter N] [--horizon HORIZON]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src import preprocessing as pp
from src import feature_engineering as fe
from src import forecasting as fc
from src import simulation as sim
from src import visualization as viz
from src.tco_model import (TCOInputs, default_inputs_from_panel,
                           compare_ev_vs_ice, break_even_year,
                           sensitivity_grid)
from src.utils import PATHS, ensure_dirs, get_logger, save_table, save_json

log = get_logger()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc-iter", type=int, default=2_000,
                     help="N de simulaciones Monte Carlo (default 2000)")
    ap.add_argument("--horizon", type=int, default=12,
                     help="Horizonte (años) del modelo TCO y MC (default 12)")
    ap.add_argument("--forecast-h", type=int, default=36,
                     help="Horizonte (meses) del forecast (default 36)")
    return ap.parse_args()


def main(mc_iter: int = 2_000, horizon: int = 12, forecast_h: int = 36):
    ensure_dirs()

    log.info("== Etapa 1-2: Preprocesamiento + auditoría ==")
    processed = pp.run(persist=True)
    panel = processed["panel"]
    monthly_by_type = processed["monthly_by_type"]
    gas_monthly = processed["gasolina_monthly"]
    elec_monthly = processed["elec_monthly"]

    log.info("== Etapa 3: Feature engineering ==")
    feats = fe.run(processed)

    log.info("== Etapa 4a: Cobertura de datos recaudados (transparencia) ==")
    from src.data_loader import load_all
    raw_dfs = load_all()
    fig_paths = []
    fig_paths.append(viz.fig_cobertura_datos(raw_dfs))
    fig_paths.append(viz.fig_filas_por_anio_tipo(raw_dfs))
    fig_paths.append(viz.fig_descriptivo_panel_modelado(panel))

    log.info("== Etapa 4b: EDA / visualizaciones del panel modelado ==")
    fig_paths.append(viz.fig_gasolina_evolucion(gas_monthly))
    fig_paths.append(viz.fig_precios_reales_por_tipo(monthly_by_type))
    fig_paths.append(viz.fig_tco_evolucion(monthly_by_type))
    fig_paths.append(viz.fig_descomposicion_costos(panel))
    fig_paths.append(viz.fig_distribucion_tco(panel))
    fig_paths.append(viz.fig_correlacion(panel))

    log.info("== Etapa 5: Modelo TCO base ==")
    ev_in, ic_in = default_inputs_from_panel(panel)
    ev_in.horizonte_anios = horizon
    ic_in.horizonte_anios = horizon
    comp = compare_ev_vs_ice(ev_in, ic_in)
    save_table(comp, "tco_acumulado_base.csv")
    be = break_even_year(comp)
    save_json({
        "ev_inputs": ev_in.as_dict(),
        "ice_inputs": ic_in.as_dict(),
        "break_even_year": be,
    }, "tco_base_summary.json")
    fig_paths.append(viz.fig_tco_acumulado(comp))

    sens = sensitivity_grid(panel, horizonte=horizon)
    save_table(sens, "sensibilidad_km_anual.csv")
    fig_paths.append(viz.fig_sensibilidad_km(sens))

    log.info("== Etapa 6: Forecast ==")
    try:
        fc_gas = fc.forecast_gasolina(gas_monthly, horizon=forecast_h)
        if not fc_gas.empty:
            fc_gas.to_csv(PATHS["processed"] / "forecast_gasolina.csv", index=False)
            fig_paths.append(viz.fig_forecast_gasolina(fc_gas))
            save_json({"model": fc_gas.attrs.get("model"),
                       "metrics_holdout": fc_gas.attrs.get("metrics", {})},
                      "forecast_gasolina_metrics.json")
    except Exception as e:
        log.warning("Forecast gasolina falló: %s", e)

    log.info("== Etapa 7: Monte Carlo (%d iter) ==", mc_iter)
    try:
        cfg = sim.MCConfig(n_iter=mc_iter, horizonte_anios=horizon, seed=42)
        mc = sim.run_monte_carlo(panel, gas_monthly, elec_monthly, cfg)
        mc.to_csv(PATHS["processed"] / "monte_carlo.csv", index=False)
        smry = sim.summarize_mc(mc)
        save_json(smry, "monte_carlo_summary.json")
        fig_paths.append(viz.fig_mc_break_even(mc))
        fig_paths.append(viz.fig_mc_delta(mc))
    except Exception as e:
        log.warning("Monte Carlo falló: %s", e)

    log.info("== FIN: figuras generadas ==")
    fig_paths = [str(p) for p in fig_paths if p is not None]
    save_json({"figures": fig_paths,
               "tables_dir": str(PATHS["tables"]),
               "processed_dir": str(PATHS["processed"])},
              "pipeline_run_summary.json")
    return {
        "panel": panel,
        "comp": comp,
        "be": be,
        "sens": sens,
    }


if __name__ == "__main__":
    args = parse_args()
    main(mc_iter=args.mc_iter, horizon=args.horizon, forecast_h=args.forecast_h)
