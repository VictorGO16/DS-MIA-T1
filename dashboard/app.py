"""Dashboard Streamlit interactivo para el modelo TCO EV vs ICE.

Ejecutar desde la raíz del proyecto:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Agrega project/ al sys.path para importar src/
PROJ = Path(__file__).resolve().parents[1]
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_all
from src.preprocessing import (build_master_panel, aggregate_monthly_by_type,
                               gasolina_monthly_rm, electricidad_monthly)
from src.tco_model import (TCOInputs, compare_ev_vs_ice, break_even_year,
                           default_inputs_from_panel)
from src.simulation import MCConfig, run_monte_carlo, summarize_mc

st.set_page_config(page_title="EV vs ICE Chile · TCO", layout="wide")

sns.set_theme(style="whitegrid", context="notebook")


@st.cache_data(show_spinner="Cargando datasets…")
def load_cached():
    dfs = load_all()
    panel = build_master_panel(dfs)
    monthly_by_type = aggregate_monthly_by_type(panel)
    gas = gasolina_monthly_rm(dfs)
    elec = electricidad_monthly(dfs)
    return panel, monthly_by_type, gas, elec


@st.cache_data(show_spinner=False)
def cached_mc(panel: pd.DataFrame, gas: pd.DataFrame, elec: pd.DataFrame,
              n_iter: int, horizon: int, seed: int):
    cfg = MCConfig(n_iter=n_iter, horizonte_anios=horizon, seed=seed)
    mc = run_monte_carlo(panel, gas, elec, cfg)
    return mc, summarize_mc(mc)


panel, monthly_by_type, gas, elec = load_cached()
ev_def, ic_def = default_inputs_from_panel(panel)

# -- SIDEBAR: parámetros
st.sidebar.title("Parámetros del modelo TCO")
st.sidebar.markdown("Ajusta los supuestos y observa el impacto en el TCO acumulado y el break-even.")

km_anual = st.sidebar.slider("Km/año", 5_000, 40_000,
                              value=15_000, step=500)
horizon = st.sidebar.slider("Horizonte (años)", 3, 20, value=12)
inflacion = st.sidebar.slider("Inflación anual",
                                0.0, 0.12, value=0.04, step=0.005)

st.sidebar.subheader("Vehículo EV")
precio_ev = st.sidebar.number_input("Precio real EV (CLP)",
                                     min_value=5_000_000,
                                     max_value=120_000_000,
                                     value=int(ev_def.precio_real), step=500_000)
energia_ev = st.sidebar.number_input("Costo energía anual EV (CLP @ 15.000 km)",
                                       min_value=50_000, max_value=5_000_000,
                                       value=int(max(ev_def.costo_energia_anual, 50_000)),
                                       step=10_000)
mant_ev = st.sidebar.number_input("Costo mantención anual EV (CLP @ 15.000 km)",
                                    min_value=10_000, max_value=2_000_000,
                                    value=int(max(ev_def.costo_mantencion_anual, 10_000)),
                                    step=10_000)

st.sidebar.subheader("Vehículo ICE")
precio_ic = st.sidebar.number_input("Precio real ICE (CLP)",
                                     min_value=3_000_000,
                                     max_value=80_000_000,
                                     value=int(ic_def.precio_real), step=500_000)
energia_ic = st.sidebar.number_input("Costo combustible anual ICE (CLP @ 15.000 km)",
                                       min_value=100_000, max_value=10_000_000,
                                       value=int(max(ic_def.costo_energia_anual, 100_000)),
                                       step=10_000)
mant_ic = st.sidebar.number_input("Costo mantención anual ICE (CLP @ 15.000 km)",
                                    min_value=50_000, max_value=4_000_000,
                                    value=int(max(ic_def.costo_mantencion_anual, 50_000)),
                                    step=10_000)

ev = TCOInputs(precio_real=precio_ev, costo_energia_anual=energia_ev,
                costo_mantencion_anual=mant_ev, km_anual=km_anual,
                horizonte_anios=horizon, inflacion_anual=inflacion)
ic = TCOInputs(precio_real=precio_ic, costo_energia_anual=energia_ic,
                costo_mantencion_anual=mant_ic, km_anual=km_anual,
                horizonte_anios=horizon, inflacion_anual=inflacion)

comp = compare_ev_vs_ice(ev, ic)
be = break_even_year(comp)

# -- HEADER
st.title("¿Cuándo me cambio a auto eléctrico?")
st.caption("Modelo TCO simplificado · EV vs ICE Chile · Maestría DS")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Break-even (años)", "—" if be is None else f"{be}")
c2.metric("Δ TCO al horizonte (M CLP)",
            f"{(comp['delta_ev_minus_ice'].iloc[-1])/1e6:,.1f}")
c3.metric("TCO EV horizonte (M CLP)", f"{comp['tco_ev'].iloc[-1]/1e6:,.1f}")
c4.metric("TCO ICE horizonte (M CLP)", f"{comp['tco_ice'].iloc[-1]/1e6:,.1f}")

tab_tco, tab_eda, tab_mc, tab_data = st.tabs(
    ["Modelo TCO", "EDA histórico", "Monte Carlo", "Datos / supuestos"]
)

with tab_tco:
    st.subheader("TCO acumulado EV vs ICE")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(comp["year"], comp["tco_ev"]/1e6, marker="o",
             color="#2ecc71", lw=2.2, label="EV")
    ax.plot(comp["year"], comp["tco_ice"]/1e6, marker="s",
             color="#e67e22", lw=2.2, label="ICE")
    if be is not None:
        ax.axvline(be, ls="--", color="black", alpha=0.7,
                    label=f"Break-even año {be}")
    ax.set_xlabel("Años de tenencia"); ax.set_ylabel("CLP (M)")
    ax.legend()
    st.pyplot(fig, use_container_width=True)

    st.subheader("Diferencia acumulada EV − ICE (CLP, M)")
    st.bar_chart(data=comp.assign(delta_M=comp["delta_ev_minus_ice"]/1e6).set_index("year")[["delta_M"]])

    st.subheader("Detalle por año")
    st.dataframe((comp.assign(
        tco_ev_M=lambda d: (d["tco_ev"]/1e6).round(2),
        tco_ice_M=lambda d: (d["tco_ice"]/1e6).round(2),
        delta_M=lambda d: (d["delta_ev_minus_ice"]/1e6).round(2))
        [["year","tco_ev_M","tco_ice_M","delta_M","ev_es_mas_barato"]]),
        use_container_width=True, hide_index=True)

    csv = comp.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Descargar comparación (CSV)",
                        csv, "tco_comparacion.csv", "text/csv")

with tab_eda:
    yh1 = int(monthly_by_type["fecha"].dt.year.min()) if not monthly_by_type.empty else 2020
    yh2 = int(monthly_by_type["fecha"].dt.year.max()) if not monthly_by_type.empty else 2026
    st.subheader(f"Evolución del TCO mediano por tipo · {yh1}–{yh2} (CLP/km)")
    fig, ax = plt.subplots(figsize=(10, 4))
    for t, grp in monthly_by_type.groupby("tipo"):
        c = "#2ecc71" if t == "EV" else "#e67e22"
        ax.plot(grp["fecha"], grp["tco_clp_km"], marker="o", ms=3, color=c, label=t)
    ax.set_ylabel("CLP/km"); ax.legend()
    st.pyplot(fig, use_container_width=True)

    yg1 = int(gas["anio"].min()) if not gas.empty else 2020
    yg2 = int(gas["anio"].max()) if not gas.empty else 2026
    st.subheader(f"Gasolina 95 RM mensual · {yg1}–{yg2} (CLP/L)")
    if not gas.empty:
        fig, ax = plt.subplots(figsize=(10, 4))
        s = gas.set_index("fecha")["gasolina95_clp_l"]
        ax.plot(s.index, s.values, color="#34495e", lw=1.8, label="Mediana")
        ax.plot(s.index, s.rolling(12).mean(), color="#c0392b", lw=2, label="MA12")
        ax.legend()
        st.pyplot(fig, use_container_width=True)
    else:
        st.info("Sin datos de gasolina")

    st.subheader("Descomposición del TCO (mediana, último año)")
    last_y = int(panel["ano"].max())
    last = panel[panel["ano"] == last_y]
    cols = ["costo_adquisicion_clp_km","costo_energia_clp_km","costo_mantencion_clp_km"]
    g = last.groupby("tipo")[cols].median()
    fig, ax = plt.subplots(figsize=(8, 4))
    g.plot(kind="bar", stacked=True, ax=ax,
            color=["#3498db","#9b59b6","#1abc9c"])
    plt.xticks(rotation=0)
    st.pyplot(fig, use_container_width=True)

with tab_mc:
    st.subheader("Simulación Monte Carlo del año de break-even")
    n_iter = st.slider("Iteraciones", 500, 10_000, value=2_000, step=500)
    seed = st.number_input("Seed", value=42, step=1)
    if st.button("▶ Correr simulación", type="primary"):
        mc, summary = cached_mc(panel, gas, elec, n_iter, horizon, int(seed))
        st.session_state["mc"] = mc
        st.session_state["mc_summary"] = summary

    mc = st.session_state.get("mc")
    summary = st.session_state.get("mc_summary")

    if mc is not None:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BE mediana (años)",
                   "—" if summary["be_mediana"] is None else f"{summary['be_mediana']:.1f}")
        c2.metric("P(BE ≤ horizonte)",
                   f"{summary['p_break_even_<=horizonte']*100:.1f}%")
        c3.metric("P(BE ≤ 5 años)", f"{summary['p_be_<=5y']*100:.1f}%")
        c4.metric("P(BE ≤ 8 años)", f"{summary['p_be_<=8y']*100:.1f}%")

        fig, ax = plt.subplots(figsize=(10, 4))
        be_series = mc["be_year"].dropna()
        if len(be_series):
            sns.histplot(be_series, bins=range(1, int(be_series.max())+2),
                          color="#2ecc71", edgecolor="white", ax=ax)
            ax.axvline(be_series.median(), color="black", ls="--",
                        label=f"Mediana {be_series.median():.1f}")
            ax.legend()
            ax.set_xlabel("Año de break-even")
        st.pyplot(fig, use_container_width=True)

        fig2, ax2 = plt.subplots(figsize=(10, 4))
        sns.histplot(mc["delta_horizonte"]/1e6, bins=60,
                      color="#9b59b6", edgecolor="white", ax=ax2)
        ax2.axvline(0, ls="--", color="black", label="EV = ICE")
        ax2.set_xlabel("ΔTCO al horizonte (CLP, M)")
        ax2.legend()
        st.pyplot(fig2, use_container_width=True)

        st.dataframe(mc.head(50), use_container_width=True)
    else:
        st.info("Pulsa **▶ Correr simulación** para iniciar el Monte Carlo.")

with tab_data:
    st.subheader("Supuestos del modelo TCO simplificado")
    st.markdown("""
- **K_vida_util** = 100.000 km (amortización del precio)
- **K_referencia** = 15.000 km (referencia anual de uso)
- TCO = Precio_real / K_vida + Costo_energía / K_ref + Costo_mantención / K_ref
- **No considera** valor residual, seguros, permisos ni neumáticos.
- Los datos corresponden al panel `consolidado_EV_vs_ICE_con_TCO_CLP_km.csv`.
""")
    st.subheader("Panel maestro (vista)")
    st.dataframe(panel.head(30), use_container_width=True)
