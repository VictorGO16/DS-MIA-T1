# ¿Cuándo me cambio a auto eléctrico?

Análisis cuantitativo del **Costo Total de Propiedad (TCO)** de vehículos eléctricos (EV) y de combustión interna (ICE) en Chile (2009–2026), con un modelo parametrizable, forecasts de combustible y simulación Monte Carlo del año de **break-even**.

> **Trabajo Final · Maestría en Data Science · Grupo 10** (Toledo, Gallano, Baladrón, Muñoz)

## Objetivo

Determinar bajo qué condiciones y horizonte temporal un EV se vuelve económicamente equivalente o preferible a un ICE para el consumidor promedio chileno.

## Preguntas SMART

1. **Q1.** Cómo evolucionó el TCO_CLP_km mediano EV vs ICE en Chile entre 2020 y 2026.
2. **Q2.** Qué componente (adquisición, energía, mantención) explica la mayor parte de la brecha.
3. **Q3.** Volatilidad mensual del combustible 95 RM y cuánto agrega al riesgo del TCO ICE.
4. **Q4.** En qué año (mediana de 5.000 simulaciones MC) un EV mediano supera al ICE para 15.000 km/año.

## Estructura

```
project/
├── data/
│   ├── raw/              # CSVs originales del proyecto
│   ├── processed/        # panel maestro, features, forecasts, MC
│   └── external/
├── notebooks/
│   ├── proyecto_ev_ice_chile.ipynb   # notebook ejecutable end-to-end
│   └── build_notebook.py             # script auxiliar que reconstruye el .ipynb
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── tco_model.py
│   ├── forecasting.py
│   ├── simulation.py
│   ├── visualization.py
│   └── utils.py
├── dashboard/
│   └── app.py                        # Streamlit
├── outputs/
│   ├── figures/                      # 11 gráficos PNG
│   ├── tables/                       # CSVs y JSON con métricas
│   ├── reports/
│   │   └── informe_presentacion.md
│   └── presentation/
│       ├── presentacion_base.pptx
│       └── build_pptx.py
├── requirements.txt
├── README.md
└── main.py                           # pipeline end-to-end
```

## Datos utilizados

| Dataset | Filas | Cobertura |
|---|---|---|
| `consolidado_EV_vs_ICE_con_TCO_CLP_km.csv` | 2.543 | 2009–2026 |
| `data_modelaje_full.csv` | 1.575 | 2020–2026 |
| `ICE_precios_retroproyectados_mensual.csv` | 1.568 | 2009–2026 |
| `EV_precios_proyectados_mensual_2020_2050.csv` | 14.136 | 2020–2050 |
| `precio_95_rm_comuna_mes_2018_2026_consolidado.csv` | 5.006 | 2018–2026 |
| `Energia_santiago_mes_a_mes.csv` | 66 | 2020–2026 |
| `mantenciones_consolidado_unico.csv` (ICE) | 223 | – |
| `EV_con_mantenciones.csv` | 19 | – |

## Metodología (8 etapas)

1. **Auditoría** de datos y reporte de calidad.
2. **Limpieza** (decimales con coma, separadores `;`/`,`, fechas).
3. **Feature engineering**: precio real, lags, rolling std, brecha EV–ICE, TCO acumulado.
4. **EDA** profesional con 6 figuras.
5. **Modelo TCO simplificado** parametrizable (LEER.png).
6. **Forecast** Holt-Winters de gasolina 95 RM.
7. **Simulación Monte Carlo** del año de break-even.
8. **Dashboard Streamlit** interactivo.

## Cómo instalar

```powershell
# 1) Crea entorno virtual (opcional pero recomendado)
python -m venv .venv
.venv\Scripts\activate

# 2) Instala dependencias
pip install -r requirements.txt
```

## Cómo ejecutar el pipeline completo

```powershell
# Desde la carpeta project/
python main.py --mc-iter 5000 --horizon 12 --forecast-h 36
```

Genera:
- `data/processed/` (panel + features + forecast + MC)
- `outputs/figures/01_*.png` … `11_*.png`
- `outputs/tables/` (CSV + JSON con métricas)

## Cómo ejecutar el notebook

```powershell
# Desde project/
jupyter notebook notebooks/proyecto_ev_ice_chile.ipynb
# o si prefieres jupyter lab:
jupyter lab notebooks/proyecto_ev_ice_chile.ipynb
```

## Cómo abrir el dashboard

```powershell
# Desde project/
streamlit run dashboard/app.py
```

Se abrirá en `http://localhost:8501`.

**Funcionalidades del dashboard**

- Sliders: km/año (5.000–40.000), horizonte (3–20 años), inflación, precios y costos.
- Pestaña **Modelo TCO**: gráfico TCO acumulado, ΔTCO, tabla descargable.
- Pestaña **EDA**: TCO por tipo, gasolina mensual, descomposición.
- Pestaña **Monte Carlo**: ejecuta on-demand 500–10.000 iteraciones.
- Pestaña **Datos**: panel maestro y supuestos.

## Outputs generados

| Carpeta | Archivo | Descripción |
|---|---|---|
| figures/ | `01_gasolina_evolucion.png` | Serie + volatilidad gasolina 95 RM |
| | `02_precio_real_por_tipo.png` | Precios reales EV vs ICE |
| | `03_tco_evolucion.png` | TCO_CLP_km por tipo |
| | `04_descomposicion_tco.png` | Descomposición en componentes |
| | `05_distribucion_tco.png` | Violinplot TCO por tipo |
| | `06_correlacion.png` | Heatmap de correlaciones |
| | `07_tco_acumulado.png` | TCO acumulado y break-even |
| | `08_sensibilidad_km.png` | Sensibilidad por km/año |
| | `09_forecast_gasolina.png` | Forecast Holt-Winters |
| | `10_mc_break_even.png` | Distribución Monte Carlo |
| | `11_mc_delta.png` | ΔTCO al horizonte (MC) |
| tables/ | `data_quality_report.csv` | Auditoría de datasets |
| | `tco_acumulado_base.csv` | Comparación EV vs ICE año a año |
| | `sensibilidad_km_anual.csv` | BE por km/año |
| | `monte_carlo.csv` | Iteraciones MC |
| | `*.json` | Resúmenes de métricas |
| reports/ | `informe_presentacion.md` | Informe escrito |
| presentation/ | `presentacion_base.pptx` | 15 diapositivas con figuras |

## Limitaciones (resumen, ver informe completo)

- Sin serie Brent disponible — proxy: gasolina 95 RM.
- ICE limitado a 8 modelos SUV → mediana sesgada.
- Mantención EV con 54% NaN.
- Sin valor residual, seguros ni permisos (TCO simplificado).
- Inflación post-2026 extrapolada con tasa promedio reciente.

## Próximos pasos

1. Incorporar serie Brent oficial (FRED `DCOILBRENTEU`) y modelar pass-through.
2. Sumar valor residual / depreciación EV vs ICE.
3. Modelo bayesiano del año de break-even por segmento.
4. Cruce con ventas ANAC para validar elección revelada.
5. Empaquetar el dashboard como app pública.
