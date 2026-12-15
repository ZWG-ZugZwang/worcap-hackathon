# 🌧️ ZugZwang — South American Precipitation Forecasting

<p align="center">
  <img src="assets/precipitation-banner.gif" alt="South American precipitation visualization" width="100%" />
</p>

<p align="center">
  <strong>Scientific Machine Learning for next-month precipitation forecasting across South America.</strong>
  <br />
  <em>Completed challenge submission · Continuously evolving in research, error analysis, and ML engineering.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Status-Completed%20%26%20Evolving-123458?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-3.12-304B8E?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Kaggle-Notebook-4E8D9C?style=for-the-badge&logo=kaggle&logoColor=white" />
  <img src="https://img.shields.io/badge/xarray-Data%20Analysis-123458?style=for-the-badge" />
  <img src="https://img.shields.io/badge/NumPy-Scientific%20Computing-304B8E?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-Visualization-4E8D9C?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Domain-Climate%20Science-123458?style=flat-square" />
  <img src="https://img.shields.io/badge/Task-Spatiotemporal%20Forecasting-304B8E?style=flat-square" />
  <img src="https://img.shields.io/badge/Dataset-ERA5%20Reanalysis-4E8D9C?style=flat-square" />
</p>

---

## Overview

**ZugZwang** is a scientific machine learning project focused on predicting the **next month's mean precipitation over South America** using historical precipitation records and atmospheric variables from the **ERA5** reanalysis dataset.

Originally completed as part of a precipitation forecasting challenge, the project is now being systematically refined as a portfolio and research initiative—moving beyond a competition deliverable to investigate error patterns, feature engineering, anomaly forecasting, and reproducible ML engineering.

Rather than jumping straight into complex neural architectures, the workflow follows a disciplined scientific progression:

1. Understand spatial, temporal, and physical properties of the climate grid.
2. Establish transparent statistical and climatological baselines.
3. Enforce strict chronological validation to prevent temporal data leakage.
4. Diagnose where errors concentrate before scaling model complexity.

---

## The Challenge

Given historical atmospheric observations, predict the mean precipitation for the following month across a regular geographical grid covering South America.

| Property           | Description                    |
| ------------------ | ------------------------------ |
| Target variable    | Total precipitation (`tp`)     |
| Forecast horizon   | 1 month ahead                  |
| Historical period  | January 1940 – December 2022   |
| Evaluation period  | January 2023 – December 2024   |
| Spatial resolution | 0.25° × 0.25°                  |
| Latitude           | -60° to 15°                    |
| Longitude          | -90° to -25°                   |
| Grid dimensions    | 301 × 261                      |
| Evaluation metric  | Root Mean Squared Error (RMSE) |

Each prediction represents a full **2D spatial precipitation field** over time rather than a single regional scalar, making spatial structure and seasonal regimes central to the problem.

---

## Dataset

The project uses **ERA5 monthly reanalysis data**, which combines numerical weather prediction models with historical observations to provide physically consistent atmospheric records.

### Atmospheric & Surface Variables

| Variable           | Description                          | Physical Role                                |
| ------------------ | ------------------------------------ | -------------------------------------------- |
| `tp`               | Total precipitation                  | Target field & historical rainfall signal    |
| `t2`               | 2-meter temperature                  | Surface thermal state & energy context       |
| `cloud_cover`      | Cloud cover                          | Radiative & convective cloud presence        |
| `surface_pressure` | Surface pressure                     | Large-scale synoptic pressure patterns       |
| `shum_850`         | Specific humidity at 850 hPa         | Low-level moisture availability              |
| `rel_hum_850`      | Relative humidity at 850 hPa         | Low-level saturation & moisture transport    |
| `temperature_850`  | Temperature at 850 hPa               | Lower-tropospheric thermal structure         |
| `geopotential_850` | Geopotential at 850 hPa              | Circulation & height anomalies at 850 hPa    |
| `u_850`            | Zonal wind component at 850 hPa      | West–east atmospheric flow                   |
| `v_850`            | Meridional wind component at 850 hPa | South–north moisture & air-mass advection    |

---

## Exploratory Data Analysis

Initial exploratory data analysis established the structure, completeness, and seasonal dynamics of the precipitation field:

- **996 monthly observations** in the historical precipitation dataset.
- **78,561 grid points** per monthly field across the South American domain.
- **Zero missing values** in the historical precipitation variable.
- **Non-negative distribution** with strong spatial heterogeneity and clear seasonal cycles across South America.

### Visual Exploration

<p align="center">
  <img src="assets/precipitation-map.png" alt="Precipitation spatial distribution across South America" width="82%" />
  <br />
  <em>Spatial precipitation distribution over South America (export from EDA notebook to <code>assets/precipitation-map.png</code>).</em>
</p>

<p align="center">
  <img src="assets/monthly-climatology.gif" alt="Monthly precipitation climatology animation" width="82%" />
  <br />
  <em>Monthly precipitation climatology cycle (export animation to <code>assets/monthly-climatology.gif</code>).</em>
</p>

---

## Methodology & Current Progress

### 1. Data Exploration
- Inspect NetCDF datasets with `xarray` and validate spatial/temporal coordinates.
- Check data completeness, non-negativity, and spatial variance.
- Map seasonal precipitation shifts and monthly climatology.

### 2. Baseline Models
Simple, interpretable benchmarks establish reference performance before ML modeling:

| Baseline            | Description                                             | Status      |
| ------------------- | ------------------------------------------------------- | ----------- |
| Monthly climatology | Historical monthly mean precipitation from training data  | Implemented |
| Persistence         | Uses the previous month's precipitation                 | Planned     |
| Anomaly persistence | Combines monthly climatology with prior-month anomaly   | Planned     |
| Moving average      | Uses rolling historical precipitation windows           | Planned     |

### 3. Machine Learning & Refinement Directions
Once baselines and error diagnostics are complete, planned refinements include:

- Regional, monthly, and seasonal error breakdowns (including high-precipitation events).
- Lag features, rolling windows, climatological anomalies, and `850 hPa` moisture/wind interactions.
- Tabular/tree-based ML models and spatial/spatiotemporal architectures (CNN, U-Net, ConvLSTM/ConvGRU).
- Model ensembles and reproducible end-to-end pipelines.

---

## Baseline Results

The first completed baseline computes monthly climatology strictly from the training split to prevent leakage:

- **Training period:** 1940–2017
- **Validation period:** 2018–2022

| Model               | Validation RMSE | Notes                                 |
| ------------------- | --------------- | ------------------------------------- |
| Monthly climatology | `2.3612 mm/day` | Internal chronological validation score |

Because RMSE penalizes large errors quadratically, tracking **where** (regions, seasons, and extreme rainfall months) errors spike is a priority for upcoming iterations.

---

## Evaluation Strategy

- **Chronological validation only:** Random splits leak future temporal context and overestimate forecasting skill. Training observations always precede validation observations.
- **Multi-slice diagnostics:** Pair overall RMSE with regional maps, seasonal/monthly error profiles, extreme-event behavior, and direct comparisons against simple baselines.

---

## Technology Stack

| Technology       | Role in Project                        |
| ---------------- | -------------------------------------- |
| Python 3.12      | Core language and scientific workflow  |
| Kaggle Notebooks | Initial experiment environment         |
| `xarray`         | Multidimensional climate array handling |
| `NumPy`          | Numerical operations and grid math     |
| `Matplotlib`     | Spatial maps and climatology visuals   |
| NetCDF           | Multidimensional climate data format   |
| CSV              | Forecast submission format             |

---

## Repository Structure

```text
zugzwang/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   └── 03_model_experiments.ipynb
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── evaluation/
│
├── assets/
│   ├── precipitation-banner.gif
│   ├── precipitation-map.png
│   └── monthly-climatology.gif
│
├── reports/
│   └── experiments/
│
├── docs/
├── CHANGELOG.md
├── README.md
└── requirements.txt
```

---

## Reproducing the Experiments

1. Open the notebooks in `notebooks/`.
2. Attach the precipitation forecasting competition / ERA5 dataset.
3. Configure the dataset path in the notebook environment.
4. Run `01_eda.ipynb` followed by `02_baselines.ipynb`.

*The raw competition dataset is not hosted in this repository; please follow the original dataset and challenge terms for access.*

---

## Refinement Roadmap

- [x] Initial dataset inspection & EDA
- [x] Chronological train/validation split
- [x] Monthly climatology baseline (`2.3612 mm/day` internal RMSE)
- [ ] Export EDA figures & climatology animation to `assets/`
- [ ] Implement persistence, anomaly persistence, and moving-average baselines
- [ ] Build spatial error maps and seasonal/regional error analysis
- [ ] Engineer lag, anomaly, and atmospheric (`850 hPa` / surface) features
- [ ] Benchmark ML & spatiotemporal deep learning models and ensemble approaches
- [ ] Consolidate reproducible `src/` pipeline and experiment logs

---

## Research Questions

- How much predictive skill comes from recent precipitation history versus climatological seasonality?
- Which surface and `850 hPa` atmospheric variables carry the strongest signal for next-month rainfall?
- Does predicting **precipitation anomalies** relative to climatology improve generalization over direct rainfall prediction?
- Where do statistical baselines struggle most across South American sub-regions and seasons?

---

## 👥 Team — ZugZwang

Originally developed by **Team ZugZwang** during a precipitation forecasting challenge, and actively refined as an ongoing research and engineering portfolio project.

| Member              | Links |
| ------------------- | ----- |
| Raphaela Monteiro   | [GitHub](https://github.com/raphaelamonteiro) · [LinkedIn](https://www.linkedin.com/in/raphaelamonteiro/) |
| Raul Germano Duarte | [GitHub](https://github.com/Raul-Germano-Rosendo) · [LinkedIn](https://www.linkedin.com/in/raul-germano-rod/) |

---

<p align="center">
  <strong>Understanding the atmosphere, one prediction at a time. 🌎</strong>
</p>
