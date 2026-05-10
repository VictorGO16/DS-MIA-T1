"""Generación de gráficos para EDA, TCO, forecast y Monte Carlo.

Todos los gráficos se guardan en outputs/figures/ con el mismo nombre que la
función que los crea, y la función devuelve la ruta del archivo.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from .utils import PATHS, ensure_dirs

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.titleweight"] = "bold"

EV_COLOR = "#2ecc71"
ICE_COLOR = "#e67e22"


def _save(fig: plt.Figure, name: str) -> Path:
    ensure_dirs()
    out = PATHS["figures"] / name
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_gasolina_evolucion(gas_monthly: pd.DataFrame) -> Path:
    if gas_monthly is None or gas_monthly.empty:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    s = gas_monthly.set_index("fecha")["gasolina95_clp_l"]
    ax.plot(s.index, s.values, color="#34495e", lw=2)
    ax.fill_between(s.index, s.rolling(12).mean() - s.rolling(12).std(),
                    s.rolling(12).mean() + s.rolling(12).std(),
                    alpha=0.18, color="#7f8c8d", label="±1σ móvil 12m")
    ax.plot(s.index, s.rolling(12).mean(), color="#c0392b", lw=2,
            label="Media móvil 12m")
    ymin = pd.to_datetime(s.index.min()).year if len(s) else 2020
    ymax = pd.to_datetime(s.index.max()).year if len(s) else 2026
    ax.set_title(f"Gasolina 95 RM · evolución mensual y volatilidad · {ymin}–{ymax} (CLP/L)")
    ax.set_xlabel(""); ax.set_ylabel("CLP/L")
    ax.legend()
    return _save(fig, "01_gasolina_evolucion.png")


def fig_precios_reales_por_tipo(monthly_by_type: pd.DataFrame) -> Path:
    if monthly_by_type is None or monthly_by_type.empty:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    for tipo, grp in monthly_by_type.groupby("tipo"):
        c = EV_COLOR if tipo == "EV" else ICE_COLOR
        ax.plot(grp["fecha"], grp["precio_real"], marker="o", ms=3,
                lw=1.6, color=c, label=tipo)
    ymin = pd.to_datetime(monthly_by_type["fecha"].min()).year
    ymax = pd.to_datetime(monthly_by_type["fecha"].max()).year
    ax.set_title(f"Precio real mediano por tipo · {ymin}–{ymax} (CLP, base IPC último período)")
    ax.set_ylabel("CLP"); ax.set_xlabel(""); ax.legend()
    return _save(fig, "02_precio_real_por_tipo.png")


def fig_tco_evolucion(monthly_by_type: pd.DataFrame) -> Path:
    if monthly_by_type is None or monthly_by_type.empty:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    for tipo, grp in monthly_by_type.groupby("tipo"):
        c = EV_COLOR if tipo == "EV" else ICE_COLOR
        ax.plot(grp["fecha"], grp["tco_clp_km"], marker="o", ms=3,
                lw=1.6, color=c, label=tipo)
    ymin2 = pd.to_datetime(monthly_by_type["fecha"].min()).year
    ymax2 = pd.to_datetime(monthly_by_type["fecha"].max()).year
    ax.set_title(f"TCO simplificado mediano por tipo · {ymin2}–{ymax2} (CLP/km)")
    ax.set_ylabel("CLP/km"); ax.set_xlabel(""); ax.legend()
    return _save(fig, "03_tco_evolucion.png")


def fig_descomposicion_costos(panel: pd.DataFrame) -> Path:
    if panel.empty:
        return None
    last = panel[panel["ano"] == panel["ano"].max()]
    cols = ["costo_adquisicion_clp_km", "costo_energia_clp_km", "costo_mantencion_clp_km"]
    cols = [c for c in cols if c in last.columns]
    if not cols:
        return None
    g = last.groupby("tipo")[cols].median()
    fig, ax = plt.subplots(figsize=(9, 5))
    g.plot(kind="bar", stacked=True, ax=ax,
           color=["#3498db", "#9b59b6", "#1abc9c"], edgecolor="white")
    ax.set_title(f"Descomposición del TCO mediano por tipo · {int(panel['ano'].max())}")
    ax.set_ylabel("CLP/km"); ax.set_xlabel("")
    ax.legend(title=None, fontsize=10)
    plt.xticks(rotation=0)
    return _save(fig, "04_descomposicion_tco.png")


def fig_distribucion_tco(panel: pd.DataFrame) -> Path:
    if panel.empty or "tco_clp_km" not in panel.columns:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(data=panel.dropna(subset=["tco_clp_km"]),
                   x="tipo", y="tco_clp_km",
                   palette={"EV": EV_COLOR, "ICE": ICE_COLOR},
                   inner="quartile", ax=ax)
    ymin3 = int(panel["ano"].min()) if "ano" in panel.columns else 2020
    ymax3 = int(panel["ano"].max()) if "ano" in panel.columns else 2026
    ax.set_title(f"Distribución de TCO_CLP_km por tipo · {ymin3}–{ymax3}")
    ax.set_ylabel("CLP/km"); ax.set_xlabel("")
    return _save(fig, "05_distribucion_tco.png")


def fig_correlacion(panel: pd.DataFrame) -> Path:
    if panel.empty:
        return None
    cols = [c for c in [
        "precio_real", "tco_clp_km", "combustible_clp_l",
        "electricidad_clp_k_wh", "rendimiento_km_l", "consumo_k_wh_100km",
        "costo_energia", "costo_mantencion",
    ] if c in panel.columns]
    if len(cols) < 3:
        return None
    corr = panel[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                ax=ax, cbar_kws={"shrink": 0.7}, annot_kws={"size": 9})
    yh1 = int(panel["ano"].min()) if "ano" in panel.columns else 2020
    yh2 = int(panel["ano"].max()) if "ano" in panel.columns else 2026
    ax.set_title(f"Correlación de variables clave · {yh1}–{yh2}")
    return _save(fig, "06_correlacion.png")


def fig_tco_acumulado(comparison: pd.DataFrame) -> Path:
    if comparison is None or comparison.empty:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(comparison["year"], comparison["tco_ev"] / 1e6,
            marker="o", color=EV_COLOR, lw=2.2, label="EV")
    ax.plot(comparison["year"], comparison["tco_ice"] / 1e6,
            marker="s", color=ICE_COLOR, lw=2.2, label="ICE")
    cross = comparison[comparison["delta_ev_minus_ice"] <= 0]
    if not cross.empty:
        y = int(cross["year"].iloc[0])
        ax.axvline(y, color="black", ls="--", alpha=0.6,
                   label=f"Break-even ≈ año {y}")
    ax.set_title("TCO acumulado EV vs ICE (CLP, millones)")
    ax.set_xlabel("Años de tenencia"); ax.set_ylabel("CLP (M)")
    ax.legend()
    return _save(fig, "07_tco_acumulado.png")


def fig_sensibilidad_km(sens_df: pd.DataFrame) -> Path:
    if sens_df is None or sens_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(sens_df["km_anual"].astype(str), sens_df["delta_anio_horizonte"] / 1e6,
           color=["#27ae60" if v <= 0 else "#c0392b"
                  for v in sens_df["delta_anio_horizonte"]])
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Sensibilidad: ΔTCO al horizonte (EV − ICE) por km/año")
    ax.set_xlabel("km/año"); ax.set_ylabel("ΔTCO (CLP, M)")
    for i, row in sens_df.reset_index(drop=True).iterrows():
        be = row["break_even_year"]
        be_label = "no cruza" if (be is None or pd.isna(be)) else f"año {int(be)}"
        ax.annotate(be_label,
                    (i, row["delta_anio_horizonte"] / 1e6), ha="center",
                    va="bottom" if row["delta_anio_horizonte"] >= 0 else "top",
                    fontsize=9)
    return _save(fig, "08_sensibilidad_km.png")


def fig_forecast_gasolina(fc_df: pd.DataFrame) -> Path:
    if fc_df is None or fc_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(11, 5))
    h = fc_df[fc_df["tipo"] == "historico"]
    f = fc_df[fc_df["tipo"] == "forecast"]
    ax.plot(h["fecha"], h["y"], color="#34495e", lw=1.8, label="Histórico")
    ax.plot(f["fecha"], f["y"], color="#c0392b", lw=2, label="Forecast")
    if "lo95" in f.columns:
        ax.fill_between(f["fecha"], f["lo95"], f["hi95"],
                         color="#c0392b", alpha=0.18, label="IC95")
    h_fc = fc_df[fc_df["tipo"]=="historico"]
    yfh = pd.to_datetime(h_fc["fecha"].min()).year if not h_fc.empty else 2020
    yfm = pd.to_datetime(fc_df["fecha"].max()).year if not fc_df.empty else 2026
    ax.set_title(f"Forecast gasolina 95 RM · histórico {yfh}–{int(pd.to_datetime(h_fc['fecha'].max()).year)} + proyección a {yfm} (CLP/L)")
    ax.set_ylabel("CLP/L"); ax.legend()
    return _save(fig, "09_forecast_gasolina.png")


def fig_mc_break_even(mc: pd.DataFrame) -> Path:
    if mc is None or mc.empty:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    be = mc["be_year"].dropna()
    if len(be):
        sns.histplot(be, bins=range(1, int(be.max()) + 2), ax=ax,
                     color=EV_COLOR, edgecolor="white")
        ax.axvline(be.median(), color="black", ls="--",
                   label=f"Mediana: {be.median():.1f} años")
    ax.set_title("Distribución del año de break-even (Monte Carlo)")
    ax.set_xlabel("Año de break-even"); ax.set_ylabel("Frecuencia")
    ax.legend()
    return _save(fig, "10_mc_break_even.png")


def fig_cobertura_datos(dfs: dict) -> Path:
    """Heatmap de cobertura temporal por dataset (datos recaudados, sin filtrar).

    Muestra qué meses tiene presencia cada dataset entre 2018 y 2026, lo que
    explicita la asimetría temporal (gasolina desde 2018, EV desde 2020, etc.).
    """
    rows = []
    sources = [
        ("Gasolina 95 RM",
         dfs.get("gasolina95"), "fecha"),
        ("Electricidad Santiago",
         dfs.get("electricidad"), "fecha"),
        ("ICE retroproyectado",
         dfs.get("ice_retro"), "Fecha"),
        ("EV proyectado",
         dfs.get("ev_proy"), "Fecha"),
        ("Panel modelado (data_modelaje_full)",
         dfs.get("data_modelaje_full"), "fecha"),
    ]
    fechas = pd.date_range("2009-01-01", "2026-12-01", freq="MS")
    matrix = []
    labels = []
    for name, df, fcol in sources:
        if df is None or df.empty or fcol not in df.columns:
            continue
        s = pd.to_datetime(df[fcol], errors="coerce").dropna()
        meses = set(s.dt.to_period("M").unique())
        row = [1 if pd.Period(f, freq="M") in meses else 0 for f in fechas]
        matrix.append(row)
        labels.append(name)

    if not matrix:
        return None

    mat = np.array(matrix)
    fig, ax = plt.subplots(figsize=(13, 0.55 * len(labels) + 1.8))
    cmap = plt.cm.colors.ListedColormap(["#ECF0F1", "#27AE60"])
    ax.imshow(mat, aspect="auto", cmap=cmap,
               extent=[fechas[0].toordinal(), fechas[-1].toordinal(),
                       len(labels) - 0.5, -0.5])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    years = pd.date_range(fechas[0], fechas[-1], freq="YS")
    ax.set_xticks([y.toordinal() for y in years])
    ax.set_xticklabels([y.year for y in years], fontsize=9, rotation=0)
    ax.set_title("Cobertura temporal de los datasets recaudados (presencia mensual)",
                  pad=14)
    # Línea vertical en 2020-01 marcando inicio del panel modelado
    cut = pd.Timestamp("2020-01-01").toordinal()
    ax.axvline(cut, color="#C0392B", lw=2, ls="--")
    ax.text(cut, len(labels) - 0.4,
             "  Inicio panel modelado (2020-01) →",
            color="#C0392B", fontsize=9, va="top", ha="left",
             fontweight="bold")
    return _save(fig, "12_cobertura_datasets.png")


def fig_filas_por_anio_tipo(dfs: dict) -> Path:
    """Conteo de filas por año y tipo, evidenciando el vacío EV pre-2020.

    Combina ICE retroproyectado y EV proyectado (datos recaudados, sin filtrar)
    para mostrar la disparidad de cobertura.
    """
    ice = dfs.get("ice_retro", pd.DataFrame())
    ev = dfs.get("ev_proy", pd.DataFrame())
    rows = []
    if not ice.empty and "Año" in ice.columns:
        c = ice.groupby("Año").size().reset_index(name="filas")
        c["tipo"] = "ICE"
        rows.append(c.rename(columns={"Año": "anio"}))
    if not ev.empty and "Anio" in ev.columns:
        # ev_proy duplica filas por escenario; usamos la mitad para que sea comparable
        c = ev.groupby("Anio").size().reset_index(name="filas")
        c["filas"] = c["filas"] / ev["Escenario"].nunique()
        c["tipo"] = "EV"
        rows.append(c.rename(columns={"Anio": "anio"}))
    if not rows:
        return None
    big = pd.concat(rows, ignore_index=True)
    big = big[(big["anio"] >= 2009) & (big["anio"] <= 2026)]

    pivot = big.pivot_table(index="anio", columns="tipo",
                              values="filas", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    pivot.plot(kind="bar", ax=ax, width=0.85,
                color={"EV": EV_COLOR, "ICE": ICE_COLOR},
                edgecolor="white")
    ax.axvline(pivot.index.tolist().index(2020) - 0.5,
                color="#C0392B", lw=2, ls="--",
                label="Inicio mercado EV en Chile")
    ax.set_title("Datos recaudados por año y tipo · evidencia del vacío EV pre-2020")
    ax.set_ylabel("Filas / observaciones")
    ax.set_xlabel("Año")
    ax.legend(title=None, fontsize=10)
    plt.xticks(rotation=0)
    return _save(fig, "13_filas_por_anio_tipo.png")


def fig_descriptivo_panel_modelado(panel: pd.DataFrame) -> Path:
    """Descriptivo del panel modelado: distribución de precio real por marca/tipo.

    Muestra qué entró efectivamente al modelo después del filtro 2020-2026.
    """
    if panel.empty:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel izquierdo: distribución de precio real por tipo
    ax = axes[0]
    sns.boxplot(data=panel.dropna(subset=["precio_real"]),
                 x="tipo", y="precio_real",
                 palette={"EV": EV_COLOR, "ICE": ICE_COLOR}, ax=ax)
    ax.set_title("Precio real por tipo (panel modelado)")
    ax.set_ylabel("CLP")
    ax.set_xlabel("")
    # Y axis en millones
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda x, _: f"{x/1e6:.0f}M"))

    # Panel derecho: top marcas por tipo
    ax = axes[1]
    if "marca" in panel.columns:
        top = (panel.groupby(["tipo", "marca"]).size()
               .reset_index(name="n_obs")
               .sort_values(["tipo", "n_obs"], ascending=[True, False]))
        # Top 5 marcas por tipo
        top_ev = top[top["tipo"] == "EV"].head(5)
        top_ic = top[top["tipo"] == "ICE"].head(5)
        marcas = pd.concat([top_ic, top_ev], ignore_index=True)
        if not marcas.empty:
            for i, (tipo, grp) in enumerate(marcas.groupby("tipo")):
                offset = -0.2 if tipo == "ICE" else 0.2
                color = ICE_COLOR if tipo == "ICE" else EV_COLOR
                xs = np.arange(len(grp))
                ax.barh(xs + offset, grp["n_obs"], height=0.4,
                         color=color, label=tipo, edgecolor="white")
                for x, (m, n) in zip(xs + offset, zip(grp["marca"], grp["n_obs"])):
                    ax.text(n + 5, x, f"{m} ({int(n)})",
                            va="center", fontsize=9)
        ax.set_yticks([])
        ax.set_title("Marcas con más observaciones (top 5 por tipo)")
        ax.set_xlabel("N° de observaciones mensuales")
        ax.legend(loc="lower right")
    plt.tight_layout()
    return _save(fig, "14_descriptivo_panel_modelado.png")


def fig_mc_delta(mc: pd.DataFrame) -> Path:
    if mc is None or mc.empty:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(mc["delta_horizonte"] / 1e6, ax=ax, bins=60,
                  color="#9b59b6", edgecolor="white")
    ax.axvline(0, color="black", ls="--", label="EV = ICE")
    ax.set_title("Δ TCO al horizonte (EV − ICE) · Monte Carlo")
    ax.set_xlabel("CLP, millones"); ax.set_ylabel("Frecuencia")
    ax.legend()
    return _save(fig, "11_mc_delta.png")
