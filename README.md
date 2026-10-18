# Benchmarking Knowledge-guided Machine Learning Models for North Texas Air Quality Analysis

A reproducible **Knowledge-guided Machine Learning (KGML)** benchmarking suite for **multi-horizon AQI forecasting**
in North Texas (Dallas County). This module proposes **MLP+KG** and **LSTM+KG**, which embed the **EPA AQI
breakpoint equation** as domain knowledge in the training loss, for predicting AQI at multiple horizons
(**LAG = 1, 7, 14, 30**) using daily **PM₂.₅** and **Ozone** data of the U.S. Environmental Protection Agency (EPA)
(2020–2025), and sets a **benchmark** by comparing them with persistence, statistical, machine learning and deep
learning models.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [GitHub Setup Instructions](#github-setup-instructions)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create a Virtual Environment](#2-create-a-virtual-environment)
  - [3. Install Dependencies](#3-install-dependencies)
  - [4. Run the Notebooks](#4-run-the-notebooks)
- [Project Folder Structure](#project-folder-structure)
- [Datasets](#datasets)
- [How It Works](#how-it-works)
- [Benchmarked Notebooks](#benchmarked-notebooks)
- [Metrics](#metrics)
- [Outputs](#outputs)
- [Final Notes](#final-notes)
- [Copyright](#copyright)

---

## Overview

This benchmarking module evaluates **knowledge-guided learning** for AQI forecasting:

- Forecasting target: `AQI(t + LAG)`
- Forecast horizons: `LAG ∈ {1, 7, 14, 30}`
- Pollutants:
  - **PM₂.₅ AQI**
  - **Ozone AQI**
- Region: Dallas County, Texas (county-level daily series, 2020–2025)

### Knowledge-Guided Objective

A reference AQI is computed from the target-day pollutant concentration using the **EPA 2024 piecewise breakpoint
equation** and used as domain knowledge during training.

Training uses a composite loss:

- Total Loss = (λ_data × Data Loss) + (λ_KG × KG Loss)

Where:
- Data Loss = MSE(predicted AQI, observed AQI)
- KG Loss = MSE(predicted AQI, EPA breakpoint AQI of the target-day concentration)

The target-day concentration is used only in the training loss; it is never a model input.

---

## Features

- Multi-horizon AQI forecasting (**LAG 1 / 7 / 14 / 30**)
- Knowledge-guided deep learning models:
  - **MLP + KG**
  - **LSTM + KG** (input window of the last LAG days)
- Baselines:
  - Persistence
  - Linear Regression
  - SARIMAX
  - MLP
  - LSTM
- Chronological split by target year: training 2020–2023, validation 2024, test 2025
- Model settings selected on the validation year only
- Five random seeds per model (42–46), results reported as mean ± SD
- Statistical significance tests (paired t-test over seeds)
- Shared pipeline code and one configuration file for every notebook

---

## Tech Stack

- Python 3.12
- PyTorch
- NumPy, Pandas, SciPy
- scikit-learn
- Statsmodels (SARIMAX)
- Matplotlib
- Jupyter Notebook

---

## GitHub Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/d3lab-unt/AQ_KGML.git
cd AQ_KGML
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Notebooks

```bash
jupyter lab
```

Run the notebooks in this order:

1. `analysis/data_preparation.ipynb`
2. `models/persistence.ipynb`, `models/linear_regression.ipynb`, `models/sarimax.ipynb`, `models/mlp_kg.ipynb`
   and `models/lstm_kg.ipynb`
3. `analysis/results_summary.ipynb` and `analysis/significance.ipynb`

The MLP and LSTM notebooks run on a GPU when one is available and fall back to the CPU otherwise.

---

## Project Folder Structure

```bash
AQ_KGML/
├── analysis/
│   ├── figures/                        # Result figures
│   ├── data_preparation.ipynb          # County series, lag-wise datasets and data reports
│   ├── results_summary.ipynb           # Result tables of all models
│   └── significance.ipynb              # Statistical significance tests
├── data/
│   ├── raw/                            # EPA AirData daily files, 2020–2025
│   │   ├── {year}_PM.csv               # PM2.5 daily records
│   │   └── {year}_Ozone.csv            # Ozone daily records
│   └── processed/                      # Lag-wise datasets used by the models
│       ├── lag_PM25_L{1,7,14,30}.csv   # PM2.5 datasets (LAG 1 / 7 / 14 / 30)
│       └── lag_O3_L{1,7,14,30}.csv     # Ozone datasets (LAG 1 / 7 / 14 / 30)
├── models/
│   ├── config.yaml                     # All settings: data, split, seeds, λ grid, model hyperparameters
│   ├── pipeline.py                     # Shared functions used by every notebook
│   ├── persistence.ipynb               # Persistence baseline
│   ├── linear_regression.ipynb         # Linear Regression baseline
│   ├── sarimax.ipynb                   # SARIMAX baseline
│   ├── mlp_kg.ipynb                    # MLP and MLP + KG
│   └── lstm_kg.ipynb                   # LSTM and LSTM + KG
├── requirements.txt
└── README.md                           # Main project README
```

---

## Datasets

All datasets are stored under the `data/` directory.
The raw air quality data were collected from the **United States Environmental Protection Agency (EPA)** official
source:

- EPA AirData: https://www.epa.gov/outdoor-air-quality-data/download-daily-data

This project focuses on two pollutants measured at Dallas County monitoring stations:
- **PM₂.₅ (24-hour mean)**: Convention Center, Dallas Hinton, Dallas Bexar Street
- **Ozone (daily maximum 8-hour mean)**: Dallas Hinton, Dallas North #2, Dallas Redbird Airport Executive

The overall dataset preparation pipeline follows a reproducible two-stage procedure:
1) **Multi-year county-level daily series (2020–2025)**
2) **Lag-wise (multi-horizon) supervised dataset generation**

### Raw Datasets

The unmodified EPA daily files, one per year and pollutant:

- `data/raw/{year}_PM.csv`
- `data/raw/{year}_Ozone.csv`

for `year ∈ {2020, …, 2025}`.

### Lag-wise Supervised Datasets (Multi-Horizon Forecasting)

#### PM₂.₅ Lag Datasets
- `lag_PM25_L1.csv`
- `lag_PM25_L7.csv`
- `lag_PM25_L14.csv`
- `lag_PM25_L30.csv`

#### Ozone Lag Datasets
- `lag_O3_L1.csv`
- `lag_O3_L7.csv`
- `lag_O3_L14.csv`
- `lag_O3_L30.csv`

#### Key Columns (Lag Dataset)
- `Date`: issue day `t`
- `Target_Date`: target day `t + LAG`
- `Current_Pollutant`, `Current_AQI`: model inputs on day `t`
- `True_Future_AQI`: forecasting target `AQI(t + LAG)`
- `True_Future_Pollutant`: target-day concentration, used only for the KG loss
- `Input_Imputed`, `Target_Imputed`: flags for filled days
- `Split`: `train`, `val` or `test`

### Dataset Preparation

The notebook `analysis/data_preparation.ipynb` builds the datasets in two stages.

#### Stage 1: Multi-Year County-Level Daily Series

1. Load the EPA daily files for 2020–2025 for the configured stations
2. Remove records with a missing date, concentration or AQI
3. Average the monitors of each station, then average the stations reporting on each day
4. Complete the daily calendar; days without any report are forward-filled (at most 7 days)

#### Stage 2: Lag-Based Dataset Construction

For each horizon `LAG ∈ {1, 7, 14, 30}`:

1. Pair every issue day `t` with the AQI on day `t + LAG`
2. Keep the inputs `[Pollutant(t), AQI(t)]`, the target `AQI(t + LAG)` and the target-day concentration
3. Remove samples whose target date falls outside the study period
4. Assign each sample to training (2020–2023), validation (2024) or test (2025) by the year of its target date
5. Save each horizon dataset separately (L1, L7, L14, L30)

---

## How It Works

This benchmarking module evaluates **multi-horizon AQI forecasting** using both **knowledge-guided deep learning**
and **baseline models**.

### 1) Multi-Horizon Forecasting

- MLP and Linear Regression: `X(t) = [Pollutant(t), AQI(t)]`
- LSTM: the sequence `[Pollutant, AQI]` of days `t − LAG + 1, …, t`
- SARIMAX: the AQI history with the concentration lagged by LAG days as an exogenous regressor
- Persistence: `AQI(t)`
- Target: `y(t) = AQI(t + LAG)`

All inputs and targets are standardized with training statistics, and every forecast is evaluated in AQI units.

### 2) Knowledge-Guided Learning

The EPA breakpoint equation maps the target-day concentration to a reference AQI:

- `AQI_KG(t + LAG) = f_EPA(Pollutant(t + LAG))`

Training uses a composite loss:

- `Total Loss = (λ_data × Data Loss) + (λ_KG × KG Loss)`

Lambda settings are swept to analyze the effect of the domain knowledge:

- `(λ_data, λ_KG) ∈ {(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (0.3, 0.7), (0.0, 1.0)}`

where `(1.0, 0.0)` is the plain MLP or LSTM.

### 3) Model Benchmarking

Models evaluated in this module include:
- `Persistence`
- `Linear Regression`
- `SARIMAX`
- `MLP`
- `MLP + KG`
- `LSTM`
- `LSTM + KG`

Each model is trained and evaluated separately for:
- pollutant type (PM₂.₅ and Ozone)
- forecasting horizon (LAG 1/7/14/30)
- knowledge-guided weighting configuration (lambda sweep)
- random seed (42–46)

All model settings are stored in `models/config.yaml`.

### 4) Significance Testing

For each pollutant and horizon, the knowledge-guided configuration with the lowest validation MAE is compared with
every other model by a paired t-test over the five seeds on the test MAE and RMSE.

---

## Benchmarked Notebooks

This project includes notebooks for **dataset preparation**, **baseline models**, **knowledge-guided deep learning
models** and **result analysis**.

### Analysis
- `analysis/data_preparation.ipynb`: county-level series, lag-wise datasets and data reports
- `analysis/results_summary.ipynb`: result tables of all models and loss weightings
- `analysis/significance.ipynb`: paired t-test significance tests

### Baselines
- `models/persistence.ipynb`: Persistence
- `models/linear_regression.ipynb`: Linear Regression
- `models/sarimax.ipynb`: SARIMAX

### Knowledge-Guided Deep Learning Models
- `models/mlp_kg.ipynb`: MLP and MLP + KG for **PM₂.₅** and **Ozone**
- `models/lstm_kg.ipynb`: LSTM and LSTM + KG for **PM₂.₅** and **Ozone**

---

## Metrics

This benchmarking suite reports the following evaluation metrics for each model and forecasting horizon
(LAG 1/7/14/30):

- **MAE (Mean Absolute Error)**
  - Measures average absolute difference between predicted AQI and observed AQI.
  - Lower is better.

- **RMSE (Root Mean Squared Error)**
  - Penalizes larger prediction errors more heavily than MAE.
  - Lower is better.

- **NRMSE (Normalized Root Mean Squared Error)**
  - Range-normalized error to allow fair comparison across pollutants and horizons.
  - Computed as:

    `NRMSE = RMSE / (max(y_true) − min(y_true))`

  - Lower is better.

---

## Outputs

This benchmarking pipeline generates:

### 1) Result Tables
- Baseline performance for each pollutant and horizon (LAG 1/7/14/30)
- MLP + KG and LSTM + KG performance across all loss weightings
- Statistical significance of the knowledge-guided models
- Metrics included: **MAE**, **RMSE**, **NRMSE** (mean ± SD over five seeds)

### 2) Figures and Visualizations
Figures are saved under `analysis/figures/`:

- `multi_horizon_targets.png`: current and future AQI at every horizon
- `mlp_kg_test_series_LAG1.png`, `lstm_kg_test_series_LAG1.png`: observed and next-day forecast AQI of the
  knowledge-guided models
- `{model}_test_{PM25,O3}.png`: observed and forecast AQI of every model at all horizons
- `{mlp,lstm}_kg_validation_curves_{PM25,O3}.png`: validation loss curves of every loss weighting and seed

### 3) Notebook Outputs
All experiment results, tables and figures are shown in the notebooks and are reproducible by running the
notebooks under:

- `analysis/`
- `models/`

---

## Final Notes

This benchmarking suite supports reproducible **Knowledge-guided Machine Learning (KGML)** experiments for AQI
forecasting by providing:

- County-level datasets for **PM₂.₅** and **Ozone** in Dallas County (2020–2025)
- Lag-wise multi-horizon supervised learning setup (**LAG 1 / 7 / 14 / 30**)
- Time-aware evaluation with separate training, validation and test years
- Benchmark comparison between:
  - Knowledge-guided deep learning (**MLP+KG**, **LSTM+KG**)
  - Baselines (**Persistence**, **Linear Regression**, **SARIMAX**, **MLP**, **LSTM**)
- Knowledge-guided learning through the EPA pollutant-to-AQI breakpoint formulation
- Statistical significance testing of the results
- Fully reproducible notebooks with saved results and figures

## Copyright

© 2026 Data Driven Decisions LAB, Data Science Department, University of North Texas. All rights reserved.

This repository and its contents (code, experiments, figures, and documentation) are intended for academic and
research purposes.
No part of this project may be reproduced, redistributed, or used for commercial purposes without explicit
permission from the author.
