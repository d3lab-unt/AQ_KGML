"""AQ_KGML pipeline: data preparation, models, training, evaluation, significance tests, tables and figures.

County-level, multi-horizon AQI forecasting for Dallas County (PM2.5 and O3, 2020-2025).
Inputs are the pollutant concentration and AQI of the issue day (MLP) or of the last L issue days (LSTM);
the target is the AQI L days ahead.
Knowledge-guided (KG) models add an EPA breakpoint-AQI term to the loss:

    L_total = lambda_data * MSE(AQI_hat, AQI_(t+L)) + lambda_KG * MSE(AQI_hat, f_EPA(C_(t+L)))

C_(t+L) is used only on the training side of the loss; it is never a model input.
"""

import copy
import json
import os
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parent.parent  # project folder; this file sits in models/
POLLUTANTS = ("PM25", "O3")
SPLITS = ("train", "val", "test")
FEATURES = ["Current_Pollutant", "Current_AQI"]
METRICS = ["MAE", "RMSE", "NRMSE"]
LAMBDA_ORDER = [(0.0, 1.0), (0.3, 0.7), (0.5, 0.5), (0.7, 0.3), (1.0, 0.0)]
FAMILY_DIR = {"Persistence": "persistence", "LR": "linear_regression", "SARIMAX": "sarimax",
              "MLP": "mlp", "LSTM": "lstm"}
BASELINES = ("Persistence", "LR", "SARIMAX")
NETWORKS = ("MLP", "LSTM")
LABEL = {"PM25": "PM$_{2.5}$", "O3": "O$_3$"}


# ============================================================================ configuration


def load_config(path=ROOT / "models" / "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def data_path(cfg, kind, *parts):
    """Path under data/raw or data/processed."""
    p = ROOT / cfg["paths"][kind] / Path(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def result_path(cfg, kind, *parts):
    """Path under analysis/<kind>/ (tables, figures, metrics, predictions, logs)."""
    p = ROOT / cfg["paths"]["results"] / kind / Path(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed):
    """Seed Python, NumPy and PyTorch and make PyTorch deterministic."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# ============================================================================ EPA AQI

# (C_low, C_high, I_low, I_high), EPA Technical Assistance Document EPA-454/B-24-002 (2024).
BREAKPOINTS = {
    "PM25": [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
             (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)],
    "O3": [(0.000, 0.054, 0, 50), (0.055, 0.070, 51, 100), (0.071, 0.085, 101, 150),
           (0.086, 0.105, 151, 200), (0.106, 0.200, 201, 300)],
}
DECIMALS = {"PM25": 1, "O3": 3}
AQI_CAP = {"PM25": 500.0, "O3": 300.0}


def truncate(conc, pollutant):
    """EPA truncation (PM2.5: 1 decimal, O3: 3 decimals), robust to floating-point noise."""
    scale = 10 ** DECIMALS[pollutant]
    return np.floor(np.round(np.asarray(conc, dtype=float) * scale, 6)) / scale


def epa_aqi(conc, pollutant, round_result=False):
    """Piecewise-linear EPA AQI of a concentration; round_result gives the reported integer AQI."""
    c = np.clip(truncate(conc, pollutant), 0.0, None)
    aqi = np.full(c.shape, np.nan)
    table = BREAKPOINTS[pollutant]
    for c_lo, c_hi, i_lo, i_hi in table:
        mask = (c >= c_lo) & (c <= c_hi)
        # I = (I_hi - I_lo) / (C_hi - C_lo) * (C - C_lo) + I_lo within the breakpoint band (Eq. 5)
        aqi[mask] = (i_hi - i_lo) / (c_hi - c_lo) * (c[mask] - c_lo) + i_lo
    aqi[c > table[-1][1]] = AQI_CAP[pollutant]
    aqi[np.isnan(np.asarray(conc, dtype=float))] = np.nan
    return np.floor(aqi + 0.5) if round_result else aqi


def epa_band(conc, pollutant):
    """Index of the EPA breakpoint band of each concentration."""
    c = np.clip(truncate(conc, pollutant), 0.0, None)
    lows = np.array([lo for lo, _, _, _ in BREAKPOINTS[pollutant]])
    return np.searchsorted(lows, c, side="right") - 1


# ============================================================================ data preparation

CONC_COLUMN = {"PM25": "Daily Mean PM2.5 Concentration", "O3": "Daily Max 8-hour Ozone Concentration"}


def raw_files(cfg, pollutant):
    pattern = cfg["data"]["file_pattern"][pollutant]
    files = {y: data_path(cfg, "raw", pattern.format(year=y)) for y in cfg["data"]["years"][pollutant]}
    return {y: f for y, f in files.items() if f.exists()}


def load_raw(cfg, pollutant):
    """Station rows of the configured sites; certified AQS rows preferred over AirNow duplicates."""
    files = raw_files(cfg, pollutant)
    if not files:
        raise FileNotFoundError(f"No raw files for {pollutant} in {cfg['paths']['raw']}/")
    raw = pd.concat([pd.read_csv(f, dtype={"Site ID": str}) for f in files.values()], ignore_index=True)
    raw["Date"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y")
    log = {"files": {y: f.name for y, f in files.items()}, "rows_loaded": len(raw)}

    sites = cfg["data"]["sites"][pollutant]
    in_sites = raw["Site ID"].isin(sites)
    log["rows_other_sites"] = int((~in_sites).sum())
    raw = raw[in_sites].rename(columns={CONC_COLUMN[pollutant]: "Conc", "Daily AQI Value": "AQI"})
    raw["Site"] = raw["Site ID"].map(sites)
    log["missing_conc"] = int(raw["Conc"].isna().sum())
    log["missing_aqi"] = int(raw["AQI"].isna().sum())
    raw = raw.dropna(subset=["Conc", "AQI"])

    raw["_rank"] = (raw["Source"] != "AQS").astype(int)
    raw = raw.sort_values(["Site ID", "POC", "Date", "_rank"])
    dup = raw.duplicated(["Site ID", "POC", "Date"], keep="first")
    log["duplicate_monitor_days_removed"] = int(dup.sum())
    raw = raw[~dup].drop(columns="_rank")
    log["rows_used"] = len(raw)
    log["negative_conc_rows"] = int((raw["Conc"] < 0).sum())
    return raw.reset_index(drop=True), log


def site_daily(raw):
    """One row per station-day; monitors (POCs) at a station are averaged first."""
    return (raw.groupby(["Site", "Date"])
            .agg(Conc=("Conc", "mean"), AQI=("AQI", "mean"), n_monitors=("POC", "nunique"))
            .reset_index())


def county_daily(sites_df, pollutant):
    """One row per day: independent means of station concentration and station AQI."""
    county = (sites_df.groupby("Date")
              .agg(Conc=("Conc", "mean"), AQI=("AQI", "mean"), n_sites=("Site", "nunique"),
                   Sites=("Site", lambda s: ";".join(sorted(s))))
              .reset_index().sort_values("Date").reset_index(drop=True))
    county["EPA_AQI_from_Conc"] = epa_aqi(county["Conc"].values, pollutant)
    return county


def full_calendar(county, cfg, pollutant):
    years = cfg["data"]["years"][pollutant]
    days = pd.date_range(f"{min(years)}-01-01", f"{max(years)}-12-31", freq="D")
    return county.set_index("Date").reindex(days).rename_axis("Date").reset_index()


def impute_county(county, cfg, pollutant):
    """Complete daily calendar; days without any station report are forward-filled.

    Forward fill uses only earlier days, so an imputed input never carries future information.
    """
    imp = cfg["data"]["imputation"]
    if imp["method"] != "ffill":
        raise ValueError(f"Unsupported imputation method: {imp['method']}")
    cal = full_calendar(county, cfg, pollutant)
    missing = cal["Conc"].isna()
    for col in ("Conc", "AQI"):
        cal[col] = cal[col].ffill(limit=imp["max_gap_days"])
    cal["Imputed"] = missing & cal["Conc"].notna()
    cal["n_sites"] = cal["n_sites"].fillna(0).astype(int)
    cal["Sites"] = cal["Sites"].fillna("")
    cal["EPA_AQI_from_Conc"] = epa_aqi(cal["Conc"].values, pollutant)
    return cal


def split_of_year(cfg):
    s = cfg["split"]
    return {**{y: "train" for y in s["train_years"]}, **{y: "val" for y in s["val_years"]},
            **{y: "test" for y in s["test_years"]}}


def build_lag_dataset(series, horizon, cfg, pollutant):
    """Samples pairing issue date t with target date t + horizon (calendar days).

    The split is assigned by target year. Returns (samples, counts of dropped rows).
    """
    s = series.set_index("Date")
    target_dates = s.index + pd.Timedelta(days=horizon)
    fut = s.reindex(target_dates)
    df = pd.DataFrame({
        "Pollutant": pollutant,
        "Date": s.index,
        "Target_Date": target_dates,
        "Horizon": horizon,
        "Current_Pollutant": s["Conc"].values,
        "Current_AQI": s["AQI"].values,
        "Input_Imputed": s["Imputed"].values,
        "True_Future_AQI": fut["AQI"].values,
        "True_Future_Pollutant": fut["Conc"].values,
        "Target_Imputed": fut["Imputed"].fillna(False).astype(bool).values,
    })
    df["Split"] = df["Target_Date"].dt.year.map(split_of_year(cfg))

    drops = {"missing_input": int(df[FEATURES].isna().any(axis=1).sum()),
             "missing_target": int(df["True_Future_AQI"].isna().sum()),
             "imputed_target": 0,
             "target_outside_split_years": int(df["Split"].isna().sum())}
    keep = df[FEATURES].notna().all(axis=1) & df["True_Future_AQI"].notna() & df["Split"].notna()
    if not cfg["data"]["imputation"]["use_imputed_targets"]:
        drops["imputed_target"] = int((keep & df["Target_Imputed"]).sum())
        keep &= ~df["Target_Imputed"]
    samples = df[keep].reset_index(drop=True)
    if cfg["data"]["imputation"]["use_imputed_targets"]:
        check_complete(samples, f"{pollutant} L={horizon}")
    return samples, drops


def check_complete(samples, label):
    """Raise unless every split has no missing values and consecutive target days."""
    cols = FEATURES + ["True_Future_AQI", "True_Future_Pollutant"]
    n_missing = int(samples[cols].isna().sum().sum())
    if n_missing:
        raise ValueError(f"{label}: {n_missing} missing values after imputation")
    for name, part in samples.groupby("Split"):
        dates = part["Target_Date"]
        expected = pd.date_range(dates.min(), dates.max(), freq="D")
        if len(dates) != len(expected) or not dates.is_monotonic_increasing:
            raise ValueError(f"{label} {name}: target dates are not consecutive calendar days")


def split_summary(samples, drops, pollutant, horizon):
    rows = []
    for name in SPLITS:
        part = samples[samples["Split"] == name]
        rows.append({"Pollutant": pollutant, "Horizon": horizon, "Split": name, "N": len(part),
                     "Target_Start": part["Target_Date"].min().date(),
                     "Target_End": part["Target_Date"].max().date(),
                     "Issue_Start": part["Date"].min().date(), "Issue_End": part["Date"].max().date(),
                     "Imputed_Inputs": int(part["Input_Imputed"].sum()),
                     "Imputed_Targets": int(part["Target_Imputed"].sum()),
                     **{f"Dropped_{k}": v for k, v in drops.items()}})
    return rows


def missing_data_report(county, filled, raw_log, cfg, pollutant):
    """Missing and imputed days per year plus an overall row."""
    cal = full_calendar(county, cfg, pollutant)
    cal["Imputed"] = filled["Imputed"].values
    cal["Still_Missing"] = filled["Conc"].isna().values
    rows = []
    for label, part in [*cal.groupby(cal["Date"].dt.year), ("All", cal)]:
        observed = part["Conc"].notna()
        missing_dates = part.loc[~observed, "Date"].dt.strftime("%Y-%m-%d").tolist()
        rows.append({"Pollutant": pollutant, "Period": str(label),
                     "First_Date": part.loc[observed, "Date"].min().date(),
                     "Last_Date": part.loc[observed, "Date"].max().date(),
                     "Expected_Calendar_Days": len(part), "Observed_Unique_Dates": int(observed.sum()),
                     "Missing_Calendar_Dates": len(missing_dates), "Missing_Dates_List": ";".join(missing_dates),
                     "Days_1_Site": int((part["n_sites"] == 1).sum()),
                     "Days_2_Sites": int((part["n_sites"] == 2).sum()),
                     "Days_3_Sites": int((part["n_sites"] == 3).sum()),
                     "Days_Imputed_Ffill": int(part["Imputed"].sum()),
                     "Days_Still_Missing": int(part["Still_Missing"].sum())})
    report = pd.DataFrame(rows)
    overall = report["Period"] == "All"
    for key, col in (("rows_loaded", "Raw_Rows_Loaded"), ("missing_conc", "Raw_Missing_Pollutant_Values"),
                     ("missing_aqi", "Raw_Missing_AQI_Values"),
                     ("duplicate_monitor_days_removed", "Raw_Duplicate_Monitor_Days_Removed"),
                     ("negative_conc_rows", "Raw_Negative_Concentration_Rows_Kept")):
        report.loc[overall, col] = raw_log[key]
    return report


def site_coverage(raw, sites_df):
    """Station-days per year with the monitors, parameter codes and data sources behind them."""
    days = sites_df.groupby(["Site", sites_df["Date"].dt.year]).size().unstack(fill_value=0)
    days.columns = [f"Days_{c}" for c in days.columns]
    span = sites_df.groupby("Site")["Date"].agg(First_Date="min", Last_Date="max")
    meta = raw.groupby("Site").agg(
        Site_ID=("Site ID", "first"),
        POCs=("POC", lambda s: ";".join(map(str, sorted(s.unique())))),
        Parameter_Codes=("AQS Parameter Code", lambda s: ";".join(map(str, sorted(s.unique())))),
        Sources=("Source", lambda s: ";".join(f"{k}:{v}" for k, v in s.value_counts().items())))
    out = meta.join(span).join(days).reset_index()
    out["First_Date"] = out["First_Date"].dt.date
    out["Last_Date"] = out["Last_Date"].dt.date
    return out


def epa_consistency_summary(county, pollutant, tolerances):
    """Observed county AQI vs EPA AQI of the county-mean concentration, per year and overall."""
    df = county.dropna(subset=["Conc", "AQI"]).copy()
    df["Diff"] = df["AQI"] - df["EPA_AQI_from_Conc"]
    rows = []
    for label, part in [*df.groupby(df["Date"].dt.year), ("All", df)]:
        d = part["Diff"]
        row = {"Pollutant": pollutant, "Period": str(label), "N_Days": len(d), "Mean_Diff": d.mean(),
               "Mean_Abs_Diff": d.abs().mean(), "Median_Abs_Diff": d.abs().median(), "SD_Diff": d.std(),
               "Max_Abs_Diff": d.abs().max(), "RMSE": np.sqrt((d ** 2).mean()),
               "Pct_Exact": 100 * (d.abs() < 1e-9).mean()}
        for tol in tolerances:
            row[f"Pct_Within_{tol}_AQI"] = 100 * (d.abs() <= tol).mean()
        row["Pct_Single_Site_Days"] = 100 * (part["n_sites"] == 1).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def consistency_by_day_type(sites_df, county, pollutant):
    """The same comparison split by why the two can differ.

    One station: rounding only. Several stations in one EPA band: f_EPA is linear there.
    Stations in different bands: the mean of station AQI differs from the AQI of the mean.
    """
    s = sites_df.assign(Band=epa_band(sites_df["Conc"].values, pollutant))
    n_bands = s.groupby("Date")["Band"].nunique().rename("N_Bands")
    df = county.dropna(subset=["Conc", "AQI"]).set_index("Date").join(n_bands)
    df["Abs_Diff"] = (df["AQI"] - df["EPA_AQI_from_Conc"]).abs()
    df["Day_Type"] = np.select([df["n_sites"] == 1, df["N_Bands"] == 1],
                               ["1 station", "Several stations, same EPA band"],
                               "Several stations, different EPA bands")
    rows = []
    for label, part in [*df.groupby("Day_Type", sort=False), ("All days", df)]:
        rows.append({"Pollutant": pollutant, "Day_Type": label, "N_Days": len(part),
                     "Pct_Days": 100 * len(part) / len(df), "Mean_Abs_Diff": part["Abs_Diff"].mean(),
                     "Median_Abs_Diff": part["Abs_Diff"].median(), "Max_Abs_Diff": part["Abs_Diff"].max()})
    return pd.DataFrame(rows)


def window_columns(window):
    """Input columns of a window of issue days, oldest first; day t keeps the plain feature names."""
    return [f if k == 0 else f"{f}_lag{k}" for k in range(window - 1, -1, -1) for f in FEATURES]


def add_input_window(df, window):
    """Add the inputs of days t-1 ... t-window+1 to every sample; samples without that history are dropped.

    Rows are issue days in calendar order, so shifting by k rows gives day t-k. Only inputs observed on
    or before the issue day enter the window; targets and target-day concentrations are never shifted in.
    """
    df = df.sort_values("Date").reset_index(drop=True)
    if not (df["Date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("issue dates are not consecutive calendar days")
    for k in range(1, window):
        for f in FEATURES:
            df[f"{f}_lag{k}"] = df[f].shift(k)
    return df.dropna(subset=window_columns(window)).reset_index(drop=True)


def load_lag(cfg, pollutant, horizon, window=None):
    """Lag dataset as {'train', 'val', 'test'} frames, optionally with an input window of `window` days."""
    df = pd.read_csv(data_path(cfg, "processed", f"lag_{pollutant}_L{horizon}.csv"),
                     parse_dates=["Date", "Target_Date"])
    if window and window > 1:
        df = add_input_window(df, window)
    return {name: df[df["Split"] == name].reset_index(drop=True) for name in SPLITS}


def window_length(cfg, kind, horizon):
    """Issue days per LSTM input sequence: the configured seq_len, or the horizon for seq_len 'horizon'."""
    if kind != "LSTM":
        return None
    n = cfg["lstm"].get("seq_len", 1)
    return horizon if n == "horizon" else n


def load_task(cfg, kind, pollutant, horizon):
    """Lag dataset with the input window required by `kind`."""
    return load_lag(cfg, pollutant, horizon, window_length(cfg, kind, horizon))


def xy(part):
    return part[FEATURES].values, part["True_Future_AQI"].values


# ============================================================================ metrics


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def nrmse(y, yhat):
    """RMSE divided by the range of the observed values."""
    y = np.asarray(y)
    y_range = float(np.max(y) - np.min(y))
    return float("nan") if y_range == 0 else rmse(y, yhat) / y_range


def evaluate(part, yhat):
    y = part["True_Future_AQI"].values
    yhat = np.asarray(yhat)
    observed = ~part["Target_Imputed"].values
    return {"MAE": mae(y, yhat), "RMSE": rmse(y, yhat), "NRMSE": nrmse(y, yhat),
            "MAE_Observed": mae(y[observed], yhat[observed]),
            "RMSE_Observed": rmse(y[observed], yhat[observed])}


# ============================================================================ result files

PREDICTION_COLUMNS = ["Date", "Target_Date", "Split", "Current_Pollutant", "Current_AQI", "True_Future_AQI",
                      "Predicted_AQI", "Absolute_Error", "Target_Imputed", "Horizon", "Model",
                      "Lambda_Data", "Lambda_KG", "Seed"]


def family_of(model):
    return model.split("+")[0]


def model_name(kind, lambdas=None):
    """Reported model name: the plain network for lambda_KG = 0, otherwise <network>+KG."""
    return kind if lambdas is None or lambdas[1] == 0 else f"{kind}+KG"


def model_tag(model, lambdas=None, seed=None):
    tag = model.replace("+", "_")
    if lambdas is not None:
        tag += f"_lambda_{lambdas[0]}_{lambdas[1]}"
    return tag if seed is None else f"{tag}_seed{seed}"


def prediction_path(cfg, pollutant, horizon, model, lambdas=None, seed=None):
    name = f"{pollutant}_LAG{horizon}_{model_tag(model, lambdas, seed)}.csv"
    return result_path(cfg, "predictions", FAMILY_DIR[family_of(model)], name)


def record(cfg, pollutant, horizon, model, splits, preds, seed, lambdas=None, details=None):
    """Score validation and test predictions, save test predictions, return one result row."""
    val, test = evaluate(splits["val"], preds["val"]), evaluate(splits["test"], preds["test"])
    lam_d, lam_p = lambdas if lambdas is not None else (None, None)
    row = {"Pollutant": pollutant, "Horizon": horizon, "Model": model, "Family": family_of(model),
           "Lambda_Data": lam_d, "Lambda_KG": lam_p, **test}
    row.update({f"Val_{k}": v for k, v in val.items() if not k.endswith("Observed")})
    for name, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        row[f"{label}_Start"] = splits[name]["Target_Date"].min().date()
        row[f"{label}_End"] = splits[name]["Target_Date"].max().date()
        row[f"N_{label}"] = len(splits[name])
    row["Seed"] = seed
    row["Details"] = json.dumps(details or {})

    out = splits["test"].copy()
    out["Predicted_AQI"] = preds["test"]
    out["Absolute_Error"] = (out["True_Future_AQI"] - out["Predicted_AQI"]).abs()
    out["Model"], out["Lambda_Data"], out["Lambda_KG"], out["Seed"] = model, lam_d, lam_p, seed
    out[PREDICTION_COLUMNS].to_csv(prediction_path(cfg, pollutant, horizon, model, lambdas, seed), index=False)
    return row


def save_metrics(cfg, rows, filename):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(result_path(cfg, "metrics", filename), index=False)
    return df


def save_by_pollutant(cfg, rows, stem):
    """Save analysis/metrics/<stem>_<pollutant>.csv."""
    out = {}
    for p, part in pd.DataFrame(rows).groupby("Pollutant", sort=False):
        out[p] = save_metrics(cfg, part, f"{stem}_{p}.csv")
    return out


def save_log(cfg, family, name, payload):
    with open(result_path(cfg, "logs", FAMILY_DIR[family], f"{name}.json"), "w") as f:
        json.dump(payload, f, indent=2, default=str)


# ============================================================================ baselines


def persistence(splits):
    """AQI_hat(t+L) = AQI_t."""
    return {name: part["Current_AQI"].values for name, part in splits.items()}


def linear_regression(splits, variant=None):
    """Linear model on [C_t, AQI_t] with train-fitted scaling.

    variant: {"model": "ols" | "ridge" | "huber", "degree": 1 | 2, "alpha": float}
    """
    v = {"model": "ols", "degree": 1, "alpha": 0.0, **(variant or {})}
    estimator = {"ols": lambda: LinearRegression(), "ridge": lambda: Ridge(alpha=v["alpha"]),
                 "huber": lambda: HuberRegressor(alpha=v["alpha"], max_iter=1000)}[v["model"]]()
    steps = [StandardScaler()]
    if v["degree"] > 1:
        steps += [PolynomialFeatures(v["degree"], include_bias=False), StandardScaler()]
    pipe = make_pipeline(*steps, estimator)
    pipe.fit(*xy(splits["train"]))
    preds = {name: pipe.predict(xy(part)[0]) for name, part in splits.items()}
    est = pipe[-1]
    names = pipe[:-1].get_feature_names_out(["Current_Pollutant", "Current_AQI"])
    return preds, {"variant": v, "intercept": round(float(est.intercept_), 4),
                   "coef_scaled": dict(zip(names, np.round(est.coef_, 4).tolist()))}


def sarimax_series(series, horizon):
    """Daily AQI (endogenous) and the pollutant lagged by `horizon` days (exogenous).

    With x_s = C_(s-L), every exogenous value needed for an L-step forecast from t is known at t.
    """
    s = series.set_index("Date").asfreq("D")
    x = s["Conc"].shift(horizon).rename("Conc_lag")
    keep = x.notna()
    return s["AQI"][keep], x[keep]


def _fit_sarimax(y, x, order, seasonal_order):
    import statsmodels.api as sm

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sm.tsa.SARIMAX(y, exog=x, order=order, seasonal_order=seasonal_order,
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


def rolling_forecast(fitted, y, x, issue_dates, horizon):
    """L-step-ahead forecast from each issue date t using data up to t and fixed parameters."""
    day = pd.Timedelta(days=1)
    out = np.empty(len(issue_dates))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, t in enumerate(issue_dates):
            res = fitted.apply(y[:t], exog=x[:t])
            out[i] = res.forecast(horizon, exog=x[t + day: t + horizon * day]).iloc[-1]
    return out


def sarimax(series, splits, horizon, order, seasonal_order, parts=("val", "test")):
    """Fit on the training period, then rolling forecasts for validation and test.

    AQI and the exogenous concentration are standardised with training statistics, as for the networks;
    forecasts are mapped back to AQI units.
    """
    y, x = sarimax_series(series, horizon)
    train_end = splits["train"]["Target_Date"].max()
    y_mean, y_std = float(y[:train_end].mean()), float(y[:train_end].std())
    x_scaler = StandardScaler().fit(x[:train_end].to_frame())
    y_s = (y - y_mean) / y_std
    x_s = pd.Series(x_scaler.transform(x.to_frame()).ravel(), index=x.index, name=x.name)
    fitted = _fit_sarimax(y_s[:train_end], x_s[:train_end], tuple(order), tuple(seasonal_order))
    preds = {name: rolling_forecast(fitted, y_s, x_s, splits[name]["Date"], horizon) * y_std + y_mean
             for name in parts}
    return preds, {"order": list(order), "seasonal_order": list(seasonal_order),
                   "exog": f"Conc lagged {horizon} days", "scaling": "standard", "aic": round(fitted.aic, 2)}


# ============================================================================ neural models


class MLP(nn.Module):
    def __init__(self, n_inputs=2, hidden=(64, 32), dropout=0.0):
        super().__init__()
        layers, prev = [], n_inputs
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class LSTMForecaster(nn.Module):
    """Stacked LSTM layers (one per entry of lstm_hidden) followed by a dense head.

    Input shape (batch, seq_len, n_inputs).
    """

    def __init__(self, n_inputs=2, lstm_hidden=(32, 32), mlp_hidden=(128, 64, 32), dropout=0.1):
        super().__init__()
        sizes = [n_inputs, *lstm_hidden]
        self.lstms = nn.ModuleList(nn.LSTM(a, b, batch_first=True) for a, b in zip(sizes[:-1], sizes[1:]))
        layers, prev = [], lstm_hidden[-1]
        for h in mlp_hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        out = x
        for lstm in self.lstms:
            out, _ = lstm(out)
        return self.head(out[:, -1, :])


def build_model(kind, cfg):
    if kind == "MLP":
        return MLP(hidden=tuple(cfg["mlp"]["hidden"]), dropout=cfg["mlp"].get("dropout", 0.0))
    c = cfg[kind.lower()]
    return LSTMForecaster(lstm_hidden=tuple(c["lstm_hidden"]), mlp_hidden=tuple(c["mlp_hidden"]),
                          dropout=c["dropout"])


@dataclass
class Scalers:
    x: StandardScaler
    y_mean: float = 0.0
    y_std: float = 1.0


def _tensors(part, scalers, seq_len):
    """Scaled inputs [C, AQI] (issue day, or a window of issue days) and scaled target AQI(t+L) as tensors."""
    days = part[window_columns(seq_len or 1)].values.reshape(-1, len(FEATURES))  # one row per input day
    x = torch.tensor(scalers.x.transform(days).astype(np.float32))
    if seq_len is not None:
        x = x.reshape(-1, seq_len, len(FEATURES))  # LSTM input: (samples, sequence length, features)
    y = (part["True_Future_AQI"].values - scalers.y_mean) / scalers.y_std
    return x, torch.tensor(y, dtype=torch.float32).reshape(-1, 1)


def kg_target(part):
    """f_EPA(C(t+L)): EPA 2024 breakpoint AQI (Eq. 5) of the target-day concentration.

    Computed during training for the knowledge-guided loss only; C(t+L) is never a model input.
    """
    return epa_aqi(part["True_Future_Pollutant"].values, part["Pollutant"].iloc[0])


def get_device(cfg):
    """Configured torch device; falls back to CPU when CUDA is unavailable."""
    name = cfg.get("device", "cpu")
    return torch.device(name if name == "cpu" or torch.cuda.is_available() else "cpu")


def train_model(kind, train, val, lambdas, cfg, seed):
    """Train on `train`; early stopping, checkpoint and LR schedule use validation data MSE only."""
    c = cfg[kind.lower()]
    dev = get_device(cfg)
    seq_len = window_length(cfg, kind, int(train["Horizon"].iloc[0]))
    lam_data, lam_kg = lambdas
    torch.set_num_threads(cfg["torch_threads"])
    set_seed(seed)

    # scaling statistics come from the training split only (issue-day inputs, shared by every window position)
    scalers = Scalers(StandardScaler().fit(train[FEATURES].values))
    if c.get("target_scaling") == "standard":
        scalers.y_mean = float(train["True_Future_AQI"].mean())
        scalers.y_std = float(train["True_Future_AQI"].std())
    x_tr, y_tr = (t.to(dev) for t in _tensors(train, scalers, seq_len))
    x_va, y_va = (t.to(dev) for t in _tensors(val, scalers, seq_len))
    # KG target: EPA breakpoint equation applied to the target-day concentration, on the same scale as y
    kg = (kg_target(train) - scalers.y_mean) / scalers.y_std
    kg_tr = torch.tensor(kg, dtype=torch.float32).reshape(-1, 1).to(dev)

    model = build_model(kind, cfg).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", 0.0))
    sched = None
    if "scheduler" in c:
        s = c["scheduler"]
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"],
                                                           patience=s["patience"], min_lr=s["min_lr"])
    mse = nn.MSELoss()
    n = len(x_tr)
    batch = c["batch_size"] or n
    gen = torch.Generator().manual_seed(seed)
    scale2 = scalers.y_std ** 2

    best = {"val_mse": float("inf"), "epoch": 0, "state": None}
    hist = {"train_data": [], "train_kg": [], "val_data": [], "lr": []}
    t0 = time.time()
    for epoch in range(1, c["max_epochs"] + 1):
        model.train()
        order = torch.randperm(n, generator=gen) if batch < n else torch.arange(n)
        sum_d = sum_p = 0.0
        for i in range(0, n, batch):
            idx = order[i:i + batch].to(dev)
            pred = model(x_tr[idx])
            loss_d, loss_p = mse(pred, y_tr[idx]), mse(pred, kg_tr[idx])  # data loss (Eq. 6), KG loss (Eq. 7)
            loss = lam_data * loss_d + lam_kg * loss_p  # total loss (Eq. 8)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sum_d += loss_d.item() * len(idx)
            sum_p += loss_p.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_mse = mse(model(x_va), y_va).item() * scale2
        hist["train_data"].append(sum_d / n * scale2)
        hist["train_kg"].append(sum_p / n * scale2)
        hist["val_data"].append(val_mse)
        hist["lr"].append(opt.param_groups[0]["lr"])
        if sched is not None:
            sched.step(val_mse)

        # early stopping on the validation data error; keep the weights of the best validation epoch
        if val_mse < best["val_mse"]:
            best = {"val_mse": val_mse, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= c["patience"]:
            break

    model.load_state_dict(best["state"])
    model.eval()
    hist.update(best_epoch=best["epoch"], epochs_run=epoch, best_val_mse=best["val_mse"],
                seconds=round(time.time() - t0, 1))
    return model, scalers, hist


def predict(model, scalers, part, kind, cfg):
    seq_len = window_length(cfg, kind, int(part["Horizon"].iloc[0]))
    x, _ = _tensors(part, scalers, seq_len)
    with torch.no_grad():
        out = model(x.to(next(model.parameters()).device))
    return out.cpu().numpy().ravel() * scalers.y_std + scalers.y_mean


def run_grid(kind, splits, cfg, seed):
    """Train every lambda pair for one dataset and seed; return predictions and histories."""
    preds, hists = {}, {}
    for lam in map(tuple, cfg["lambda_grid"]):
        model, scalers, hist = train_model(kind, splits["train"], splits["val"], lam, cfg, seed)
        preds[lam] = {name: predict(model, scalers, splits[name], kind, cfg) for name in ("val", "test")}
        hists[lam] = hist
    return preds, hists


# ============================================================================ significance


def best_kg(cfg, pollutant, horizon, criterion="Val_MAE"):
    """The KG configuration (network and λ pair) with the lowest mean `criterion` among all KG runs."""
    df = pd.concat([pd.read_csv(result_path(cfg, "metrics", f"{n.lower()}_kg_{pollutant}.csv")) for n in NETWORKS])
    df = df[(df["Horizon"] == horizon) & (df["Lambda_KG"] > 0)]
    mean = df.groupby(["Family", "Lambda_Data", "Lambda_KG"])[criterion].mean()
    family, lam_data, lam_kg = mean.idxmin()
    return family, (float(lam_data), float(lam_kg))


def seed_scores(cfg, pollutant, horizon, model, lambdas=None):
    """Test metrics of one configuration, one row per seed."""
    file = {"Persistence": "persistence", "LR": "linear_regression", "SARIMAX": "sarimax"}.get(
        model, f"{model.lower()}_kg")
    df = pd.read_csv(result_path(cfg, "metrics", f"{file}_{pollutant}.csv"))
    df = df[df["Horizon"] == horizon]
    if lambdas is not None:
        df = df[(df["Lambda_Data"] == lambdas[0]) & (df["Lambda_KG"] == lambdas[1])]
    return df.set_index("Seed").sort_index()


def significance_table(cfg, criterion="Val_MAE", metrics=("MAE", "RMSE")):
    """Paired t-test over seeds of the selected KG configuration against every other model.

    For each pollutant and horizon, the KG configuration with the lowest mean `criterion` (validation MAE) is
    compared on the test metrics; for the deterministic baselines the test reduces to a one-sample test.
    Returns the table (rows: (LAG h, compared model); columns: (pollutant, metric, Δ | p)), where Δ is the mean
    error of the KG model minus that of the compared model, and the selected configurations.
    """
    from scipy import stats

    selected, columns = {}, {}
    for p in POLLUTANTS:
        for h in cfg["horizons"]:
            family, lam = best_kg(cfg, p, h, criterion)
            selected.setdefault(p, {})[h] = f"{family}+KG ({lam[0]:g}, {lam[1]:g})"
            kg = seed_scores(cfg, p, h, family, lam)
            for other in (*BASELINES, *NETWORKS):
                ref = seed_scores(cfg, p, h, other, (1.0, 0.0) if other in NETWORKS else None).loc[kg.index]
                for m in metrics:
                    row = (f"LAG {h}", other)
                    columns.setdefault((p, m, "Δ"), {})[row] = (kg[m] - ref[m]).mean()
                    columns.setdefault((p, m, "p"), {})[row] = stats.ttest_rel(kg[m].values, ref[m].values).pvalue
    table = pd.DataFrame(columns)
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    table.index = pd.MultiIndex.from_tuples(table.index, names=["LAG", "Model"])
    return table, selected


def _p_text(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _delta_text(d):
    return "0.00" if round(d, 2) == 0 else f"{d:+.2f}"


def styled_significance(table, caption=None):
    """Notebook view: Δ and p per cell, p < 0.05 in bold."""
    text = table.copy().astype(object)
    for col in table.columns:
        text[col] = [_p_text(v) if col[2] == "p" else _delta_text(v) for v in table[col]]
    def bold(col):
        return ["font-weight: bold" if col.name[2] == "p" and table.loc[i, col.name] < 0.05 else ""
                for i in col.index]

    sty = text.style.apply(bold, axis=0)
    return sty.set_caption(caption) if caption else sty


SIGNIFICANCE_NOTE = ("Differences with p < 0.05 are considered significant; negative Δ values indicate lower errors "
                     "for the knowledge-guided model. Selected gives the knowledge-guided configuration "
                     "(λ_data, λ_KG) tested at each horizon.")


def add_significance_sheet(cfg, workbook, table, selected, caption, title="Significance"):
    """Add the significance table (Δ and p per pollutant and metric, one block per LAG) to an existing workbook."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    path = result_path(cfg, "tables", f"{workbook}.xlsx")
    wb = load_workbook(path)
    if title in wb.sheetnames:
        del wb[title]
    ws = wb.create_sheet(title)
    pollutants = list(dict.fromkeys(c[0] for c in table.columns))
    metrics = list(dict.fromkeys(c[1] for c in table.columns))
    width = 2 * len(metrics)  # columns per pollutant
    ncol = 2 + width * len(pollutants)
    center, thin = Alignment(horizontal="center", vertical="center"), Side(style="thin")

    ws.cell(1, 1, caption).font = Font(bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    ws.cell(2, 1, "LAG")
    ws.cell(2, 2, "Compared model")
    for k, p in enumerate(pollutants):
        c0 = 3 + k * width
        ws.cell(2, c0, TEXT_LABEL[p])
        ws.merge_cells(start_row=2, start_column=c0, end_row=2, end_column=c0 + width - 1)
        for j, m in enumerate(metrics):
            ws.cell(3, c0 + 2 * j, m)
            ws.merge_cells(start_row=3, start_column=c0 + 2 * j, end_row=3, end_column=c0 + 2 * j + 1)
            ws.cell(4, c0 + 2 * j, "Δ")
            ws.cell(4, c0 + 2 * j + 1, "p")
    for r in (2, 3, 4):
        for c in range(1, ncol + 1):
            cell = ws.cell(r, c)
            cell.font, cell.alignment = Font(bold=True), center
            cell.border = Border(top=thin) if r == 2 else Border(bottom=thin) if r == 4 else Border()

    r = 5
    for lag in dict.fromkeys(i[0] for i in table.index):
        h = int(lag.split()[1])
        ws.cell(r, 1, h).alignment = center
        ws.cell(r, 2, "Selected").font = Font(italic=True)
        for k, p in enumerate(pollutants):
            c0 = 3 + k * width
            cell = ws.cell(r, c0, selected[p][h])
            cell.font, cell.alignment = Font(italic=True), center
            ws.merge_cells(start_row=r, start_column=c0, end_row=r, end_column=c0 + width - 1)
        r += 1
        for model in table.loc[lag].index:
            row = table.loc[(lag, model)]
            ws.cell(r, 2, model)
            c = 3
            for p in pollutants:
                for m in metrics:
                    ws.cell(r, c, _delta_text(row[(p, m, "Δ")])).alignment = center
                    ws.cell(r, c + 1, _p_text(row[(p, m, "p")])).alignment = center
                    c += 2
            r += 1
    for c in range(1, ncol + 1):
        ws.cell(r - 1, c).border = Border(bottom=thin)
    ws.cell(r, 1, SIGNIFICANCE_NOTE).font = Font(italic=True, size=9)
    ws.column_dimensions["A"].width = 6
    ws.column_dimensions["B"].width = 16
    for c in range(3, ncol + 1):
        ws.column_dimensions[get_column_letter(c)].width = 9
    ws.freeze_panes = ws.cell(5, 3)
    wb.save(path)
    return path


# ============================================================================ tables


def wide(df, row_keys, horizons, metrics=METRICS):
    """Mean and SD over seeds, columns (LAG h, metric), one row per row_keys combination."""
    g = df.groupby(row_keys + ["Horizon"], sort=False)[metrics]
    out = []
    for stat in (g.mean(), g.std()):
        t = stat.unstack("Horizon").reindex(columns=pd.MultiIndex.from_product([metrics, horizons]))
        t = t.swaplevel(axis=1).reindex(columns=pd.MultiIndex.from_product([horizons, metrics]))
        t.columns = pd.MultiIndex.from_tuples([(f"LAG {h}", m) for h, m in t.columns])
        out.append(t)
    return out[0], out[1].fillna(0.0)


def formatted(mean, sd, decimals=4):
    """'mean ± sd' strings."""
    cell = lambda m, s: f"{m:.{decimals}f} ± {s:.{decimals}f}"  # noqa: E731
    return pd.DataFrame({c: [cell(m, s) for m, s in zip(mean[c], sd[c])] for c in mean.columns}, index=mean.index)


def styled(mean, sd, caption=None, decimals=4):
    """Notebook view with the best (lowest) mean of each column in bold."""
    best = mean.eq(mean.min())
    sty = formatted(mean, sd, decimals).style.apply(
        lambda col: ["font-weight: bold" if best.loc[i, col.name] else "" for i in col.index], axis=0)
    return sty.set_caption(caption) if caption else sty


def save_table(mean, sd, cfg, name):
    """Write analysis/tables/<name>.csv with the mean and SD over seeds."""
    pd.concat({"mean": mean, "sd": sd}, axis=1).to_csv(result_path(cfg, "tables", f"{name}.csv"))


def load_results(cfg, pollutant):
    """All result rows of one pollutant."""
    files = ("persistence", "linear_regression", "sarimax", "mlp_kg", "lstm_kg")
    return pd.concat([pd.read_csv(result_path(cfg, "metrics", f"{f}_{pollutant}.csv")) for f in files],
                     ignore_index=True)


def baseline_rows(df):
    """Rows for the baseline tables: deterministic models and the plain networks (lambda_KG = 0)."""
    order = [*BASELINES, *NETWORKS]
    out = df[df["Model"].isin(order)].copy()
    out["Model"] = pd.Categorical(out["Model"], order, ordered=True)
    return out.sort_values(["Model", "Horizon", "Seed"])


def lambda_rows(df, family):
    """Rows for the lambda-sensitivity tables, in manuscript order."""
    out = df[df["Family"] == family].copy()
    rank = {lam: i for i, lam in enumerate(LAMBDA_ORDER)}
    out["_r"] = [rank[(d, p)] for d, p in zip(out["Lambda_Data"], out["Lambda_KG"])]
    out = out.sort_values(["_r", "Horizon", "Seed"]).drop(columns="_r")
    return out.rename(columns={"Lambda_Data": "λ_data", "Lambda_KG": "λ_KG"})


def config_label(model, lam_data, lam_kg):
    return model if pd.isna(lam_kg) or lam_kg == 0 else f"{model} ({lam_data}, {lam_kg})"


def all_rows(df):
    """Rows for the overall comparison: every model and every KG λ pair, in a fixed order."""
    out = df.assign(Configuration=[config_label(m, d, p) for m, d, p in
                                   zip(df["Model"], df["Lambda_Data"], df["Lambda_KG"])])
    order = list(BASELINES)
    for family in NETWORKS:
        order += [family] + [config_label(f"{family}+KG", d, p) for d, p in LAMBDA_ORDER if p > 0]
    out["Configuration"] = pd.Categorical(out["Configuration"], order, ordered=True)
    return out.sort_values(["Configuration", "Horizon", "Seed"])


def best_on_test(df):
    """Per horizon, the configuration with the lowest mean test RMSE."""
    rows = all_rows(df)
    agg = (rows.groupby(["Horizon", "Configuration"], observed=True)
           .agg(MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), RMSE_SD=("RMSE", "std"), NRMSE=("NRMSE", "mean"))
           .reset_index())
    return agg.loc[agg.groupby("Horizon")["RMSE"].idxmin()].reset_index(drop=True)


TEXT_LABEL = {"PM25": "PM2.5", "O3": "O₃"}


def run_note(cfg):
    """One-line description of the split, seeds and hardware for table captions."""
    s = cfg["split"]
    device = cfg.get("device", "cpu")
    hw = torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "CPU"
    return (f"Train {min(s['train_years'])}–{max(s['train_years'])}, validation {s['val_years'][0]}, "
            f"test {s['test_years'][0]}; mean ± std over {len(cfg['seeds'])} seeds ({', '.join(map(str, cfg['seeds']))}); "
            f"MLP/LSTM trained on {hw}, baselines deterministic; NRMSE = RMSE / range of observed test AQI.")


def _excel_table(ws, mean, sd, caption, note, decimals=4):
    """Manuscript-style sheet: caption, merged LAG headers, 'mean ± std' cells, lowest mean in bold."""
    from openpyxl.styles import Alignment, Border, Font, Side
    from openpyxl.utils import get_column_letter

    text = formatted(mean, sd, decimals)
    best = mean.eq(mean.min())
    keys = [n or "Model" for n in mean.index.names]
    lags = list(dict.fromkeys(c[0] for c in mean.columns))
    metrics = list(dict.fromkeys(c[1] for c in mean.columns))
    ncol = len(keys) + len(mean.columns)
    center, thin = Alignment(horizontal="center", vertical="center"), Side(style="thin")

    ws.cell(1, 1, caption).font = Font(bold=True)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=ncol)
    for j, k in enumerate(keys, 1):
        ws.cell(2, j, k)
        ws.merge_cells(start_row=2, start_column=j, end_row=3, end_column=j)
    for i, lag in enumerate(lags):
        c0 = len(keys) + 1 + i * len(metrics)
        ws.cell(2, c0, lag)
        ws.merge_cells(start_row=2, start_column=c0, end_row=2, end_column=c0 + len(metrics) - 1)
        for j, m in enumerate(metrics):
            ws.cell(3, c0 + j, m)
    for r in (2, 3):
        for c in range(1, ncol + 1):
            cell = ws.cell(r, c)
            cell.font, cell.alignment = Font(bold=True), center
            cell.border = Border(top=thin) if r == 2 else Border(bottom=thin)
    for r, (idx, row) in enumerate(text.iterrows(), 4):
        for j, k in enumerate(idx if isinstance(idx, tuple) else (idx,), 1):
            ws.cell(r, j, f"{k:.1f}" if isinstance(k, float) else k).alignment = center if j > 1 else Alignment()
        for j, (col, v) in enumerate(row.items(), len(keys) + 1):
            cell = ws.cell(r, j, v)
            cell.alignment = center
            if best.loc[idx, col]:
                cell.font = Font(bold=True)
    last = 3 + len(text)
    for c in range(1, ncol + 1):
        ws.cell(last, c).border = Border(bottom=thin)
    ws.cell(last + 1, 1, note).font = Font(italic=True, size=9)
    ws.column_dimensions["A"].width = max(16, 2 + max(len(str(i[0] if isinstance(i, tuple) else i)) for i in text.index))
    for c in range(2, ncol + 1):
        ws.column_dimensions[get_column_letter(c)].width = 8 if c <= len(keys) else 18
    ws.freeze_panes = ws.cell(4, len(keys) + 1)


def write_protocol_sheet(ws, cfg):
    """Experimental protocol: data split, validation approach and leakage safeguards."""
    from openpyxl.styles import Alignment, Font

    s, seeds = cfg["split"], cfg["seeds"]

    def heading(text):
        ws.append([])
        ws.append([text])
        ws.cell(ws.max_row, 1).font = Font(bold=True, size=12)

    def header(*cols):
        ws.append(list(cols))
        for c in ws[ws.max_row]:
            c.font = Font(bold=True)

    ws.append(["AQ_KGML: experimental protocol and data split"])
    ws.cell(1, 1).font = Font(bold=True, size=14)
    ws.append(["Persistence, LR, SARIMAX, MLP, LSTM, MLP+KG and LSTM+KG forecast county-level daily AQI L ∈ "
               f"{{{', '.join(map(str, cfg['horizons']))}}} days ahead for PM2.5 and O3 (Dallas County, EPA AirData "
               f"{min(cfg['data']['years']['PM25'])}–{max(cfg['data']['years']['PM25'])}). All settings are chosen on the "
               "validation year; the test year is used once, for the reported results."])

    heading("1. Train / validation / test split (assigned by target date t + L)")
    split = pd.read_csv(result_path(cfg, "tables", "data_split_summary.csv"))
    split = split[split["Pollutant"] == "PM25"]
    header("Split", "Target years", "Samples (LAG " + " / ".join(map(str, cfg["horizons"])) + ")", "Used for")
    use = {"train": "Model parameters and all scaling statistics",
           "val": "Model selection, early stopping and learning-rate schedule",
           "test": "Final evaluation (result tables and significance tests)"}
    for name, years in (("train", s["train_years"]), ("val", s["val_years"]), ("test", s["test_years"])):
        n = split[split["Split"] == name].set_index("Horizon")["N"]
        ws.append([{"train": "Train", "val": "Validation", "test": "Test"}[name],
                   f"{min(years)}–{max(years)}" if len(years) > 1 else str(years[0]),
                   " / ".join(str(int(n[h])) for h in cfg["horizons"]), use[name]])

    heading("2. Validation approach")
    header("Item", "Description")
    for row in (("Scheme", f"Chronological hold-out: the {s['val_years'][0]} validation year follows the training years."),
                ("KG variants", "Use the settings of the plain network; all five λ pairs are reported."),
                ("Early stopping", "Validation data MSE every epoch; the weights of the best epoch are restored."),
                ("Final runs", f"Seeds {', '.join(map(str, seeds))}; mean ± SD in every table.")):
        ws.append(list(row))

    heading("3. Leakage safeguards")
    header("Item", "Safeguard")
    for row in (("Test data", "Never used for fitting, early stopping, the learning-rate schedule or setting selection."),
                ("Split", "Assigned by target year; no target day appears in two splits; no shuffling across splits."),
                ("Scaling", "All scalers are fitted on the training split only."),
                ("Imputation", f"Missing county days are forward-filled (≤ {cfg['data']['imputation']['max_gap_days']} "
                               "days); no interpolation or backward fill."),
                ("Inputs", "Only values observed on or before the issue day t; C(t+L) enters only the training loss "
                           "of the KG variants."),
                ("SARIMAX", "Parameters fitted on the training years; each forecast uses data up to the issue day."),
                ("Reproducibility", "Fixed seeds and deterministic PyTorch algorithms.")):
        ws.append(list(row))

    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 70
    ws.column_dimensions["C"].width = 60
    ws.column_dimensions["D"].width = 60
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")


def write_workbook(cfg, results, horizons, name, decimals=4):
    """analysis/tables/<name>.xlsx: protocol, result tables, best configuration per LAG, all seed-level rows."""
    from openpyxl import Workbook
    from openpyxl.styles import Font

    note = run_note(cfg) + " Bold = lowest mean in the column."
    wb = Workbook()
    wb.remove(wb.active)
    write_protocol_sheet(wb.create_sheet("Protocol"), cfg)
    sheets = []
    for p in POLLUTANTS:
        m, s = wide(baseline_rows(results[p]), ["Model"], horizons)
        sheets.append((f"Baselines {TEXT_LABEL[p]}", f"Baseline performance of Persistence, LR, SARIMAX, "
                       f"MLP and LSTM models for {TEXT_LABEL[p]} AQI forecasting across all lag-wise datasets.", m, s))
    for family, p in (("MLP", "PM25"), ("MLP", "O3"), ("LSTM", "PM25"), ("LSTM", "O3")):
        m, s = wide(lambda_rows(results[p], family), ["Model", "λ_data", "λ_KG"], horizons)
        sheets.append((f"{family}+KG {TEXT_LABEL[p]}", f"Knowledge-guided {family} performance for "
                       f"{TEXT_LABEL[p]} across forecasting horizons with different λ_data and λ_KG settings.", m, s))
    for title, caption, m, s in sheets:
        _excel_table(wb.create_sheet(title), m, s, caption, note, decimals)

    ws = wb.create_sheet("Best per LAG")
    ws.append(["Lowest mean test RMSE per pollutant and LAG."])
    ws.append(["Pollutant", "LAG", "Configuration", *METRICS])
    for p in POLLUTANTS:
        rows = all_rows(results[p])
        for h, b in zip(*[best_on_test(results[p])[c] for c in ("Horizon", "Configuration")]):
            g = rows[(rows["Horizon"] == h) & (rows["Configuration"] == b)]
            ws.append([TEXT_LABEL[p], int(h), str(b)] +
                      [f"{g[k].mean():.{decimals}f} ± {g[k].std(ddof=1) if len(g) > 1 else 0:.{decimals}f}"
                       for k in METRICS])
    ws.append([note])
    for r in (1, 2):
        for c in ws[r]:
            c.font = Font(bold=True)
    ws.column_dimensions["C"].width = 26
    for col in "DEF":
        ws.column_dimensions[col].width = 18

    ws = wb.create_sheet("All seeds")
    cols = ["Pollutant", "Model", "Lambda_Data", "Lambda_KG", "Horizon", "Seed", *METRICS]
    ws.append(cols)
    for c in ws[1]:
        c.font = Font(bold=True)
    for p in POLLUTANTS:
        df = results[p].assign(Pollutant=TEXT_LABEL[p])
        for row in df.reindex(columns=cols).itertuples(index=False):
            ws.append([None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row])

    path = result_path(cfg, "tables", f"{name}.xlsx")
    wb.save(path)
    return path


# ============================================================================ figures


def save_figure(fig, cfg, name, dpi=200):
    fig.savefig(result_path(cfg, "figures", name), dpi=dpi, bbox_inches="tight")


def horizon_rows(df, family=None):
    """Seed-level rows with a 'Label' per line of the error-vs-horizon figures, and the line order.

    family=None: the baseline set; otherwise one network with every λ pair, plain model first.
    """
    if family is None:
        rows = baseline_rows(df)
        return rows.assign(Label=rows["Model"].astype(str)), list(rows["Model"].cat.categories)
    rows = all_rows(df)
    rows = rows[rows["Family"] == family]
    order = [family] + [config_label(f"{family}+KG", d, p) for d, p in reversed(LAMBDA_ORDER) if p > 0]
    return rows.assign(Label=rows["Configuration"].astype(str)), order


def plot_metrics_vs_horizon(df, order, title, horizons, dashed=()):
    """Seed-mean test MAE, RMSE and NRMSE vs horizon (columns) for each pollutant (rows); one line per label."""
    fig, axes = plt.subplots(len(POLLUTANTS), len(METRICS), figsize=(18, 4.6 * len(POLLUTANTS)), squeeze=False)
    colors = plt.cm.tab10(np.arange(len(order)) % 10)
    markers = "osD^v<>pPX"
    for r, p in enumerate(POLLUTANTS):
        mean = df[df["Pollutant"] == p].groupby(["Label", "Horizon"])[METRICS].mean()
        for c, metric in enumerate(METRICS):
            ax = axes[r, c]
            for name, color, marker in zip(order, colors, markers):
                s = mean.loc[name, metric]
                ax.plot(s.index, s.values, color=color, marker=marker, ms=7, lw=2, alpha=0.85,
                        ls="--" if name in dashed else "-", label=name)
            ax.set_title(f"{metric} ({LABEL[p]})", fontsize=14, fontweight="bold")
            ax.set_xticks(horizons)
            ax.set_xlabel("Horizon (days)", fontsize=12, fontweight="bold")
            if c == 0:
                ax.set_ylabel("Error value", fontsize=12, fontweight="bold")
            ax.grid(True, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(order), 6), fontsize=12, frameon=True,
               prop={"weight": "bold", "size": 12}, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07 * (1 + (len(order) - 1) // 6) / len(POLLUTANTS), 1, 0.98))
    return fig


def seed_predictions(cfg, pollutant, horizon, kind, lambdas, seeds):
    """Test predictions of one configuration across seeds: mean, min and max per day."""
    name = model_name(kind, lambdas)
    runs = [pd.read_csv(prediction_path(cfg, pollutant, horizon, name, lambdas, s), parse_dates=["Target_Date"])
            for s in seeds]
    pred = np.column_stack([r["Predicted_AQI"].values for r in runs])
    return pd.DataFrame({"Target_Date": runs[0]["Target_Date"], "True_Future_AQI": runs[0]["True_Future_AQI"],
                         "Mean": pred.mean(axis=1), "Min": pred.min(axis=1), "Max": pred.max(axis=1)}), name


def plot_test_predictions(cfg, pollutant, model, horizons, seeds):
    """Observed vs seed-mean predicted test-year AQI with the seed range (min–max), one panel per horizon."""
    fig, axes = plt.subplots(len(horizons), 1, figsize=(12, 2.6 * len(horizons)), sharex=True, squeeze=False)
    for ax, h in zip(axes[:, 0], horizons):
        df, _ = seed_predictions(cfg, pollutant, h, model, None, seeds)
        ax.plot(df["Target_Date"], df["True_Future_AQI"], lw=1.1, color="0.25", label="Observed AQI")
        ax.fill_between(df["Target_Date"], df["Min"], df["Max"], color="tab:blue", alpha=0.25, lw=0,
                        label="Seed range (min to max)")
        ax.plot(df["Target_Date"], df["Mean"], lw=1.1, color="tab:blue", label="Predicted AQI (seed mean)")
        ax.set_ylabel("AQI")
        ax.set_title(f"{model} for {LABEL[pollutant]}, LAG {h} ({len(seeds)} seeds)", fontsize=10, loc="left")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def kind_title(kind):
    """'MLP and MLP+KG' for figure titles."""
    return f"{kind} and {kind}+KG"


def _plot_lambda_lines(ax, cfg, pollutant, horizon, family, seeds, last_days=None, lw=1.0, alpha=1.0):
    """Observed AQI and the seed-mean prediction of every (λ_data, λ_KG) pair."""
    lams = list(map(tuple, cfg["lambda_grid"]))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(lams)))
    for i, (lam, color) in enumerate(zip(lams, colors)):
        df, name = seed_predictions(cfg, pollutant, horizon, family, lam, seeds)
        df = df.tail(last_days) if last_days else df
        if i == 0:
            ax.plot(df["Target_Date"], df["True_Future_AQI"], lw=1.2, color="0.25", label="Observed AQI",
                    zorder=3 if alpha < 1 else None)  # observed on top when the forecasts are translucent
        ax.plot(df["Target_Date"], df["Mean"], lw=lw, alpha=alpha, color=color, label=f"{name} {lam}")
    ax.set_ylabel("AQI")


def plot_lambda_predictions(cfg, pollutant, family, horizons, seeds):
    """Observed vs seed-mean predicted test-year AQI for every λ pair, one panel per horizon."""
    fig, axes = plt.subplots(len(horizons), 1, figsize=(12, 2.6 * len(horizons)), sharex=True, squeeze=False)
    for ax, h in zip(axes[:, 0], horizons):
        _plot_lambda_lines(ax, cfg, pollutant, h, family, seeds)
        ax.set_title(f"{kind_title(family)} for {LABEL[pollutant]}, LAG {h} (mean of {len(seeds)} seeds)",
                     fontsize=10, loc="left")
    axes[0, 0].legend(loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def plot_pm_o3_series(cfg, family, horizon, seeds, last_days=None):
    """(a) PM2.5 and (b) O3: observed vs seed-mean prediction of every λ pair over the test year."""
    fig, axes = plt.subplots(2, 1, figsize=(18, 7))
    for ax, (letter, p) in zip(axes, (("(a)", "PM25"), ("(b)", "O3"))):
        _plot_lambda_lines(ax, cfg, p, horizon, family, seeds, last_days, lw=0.8, alpha=0.75)
        ax.set_title(f"{letter} {kind_title(family)} for {LABEL[p]}, LAG {horizon} (mean of {len(seeds)} seeds)",
                     fontsize=10, loc="left")
        ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    return fig


def load_history(cfg, family, pollutant, horizon, lambdas, seed):
    name = model_name(family, lambdas)
    path = result_path(cfg, "logs", FAMILY_DIR[family], f"{pollutant}_LAG{horizon}_{model_tag(name, lambdas, seed)}.json")
    return json.loads(path.read_text())["history"]


def plot_validation_curves(cfg, family, pollutant, seeds):
    """Validation MSE per epoch for every λ pair (colour) and every seed (thin line)."""
    lams = list(map(tuple, cfg["lambda_grid"]))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(lams)))
    fig, axes = plt.subplots(1, len(cfg["horizons"]), figsize=(16, 3.2))
    for ax, h in zip(axes, cfg["horizons"]):
        for lam, color in zip(lams, colors):
            for i, s in enumerate(seeds):
                val = load_history(cfg, family, pollutant, h, lam, s)["val_data"]
                ax.plot(range(1, len(val) + 1), val, lw=0.7, alpha=0.7, color=color, label=str(lam) if i == 0 else None)
        ax.set_title(f"{kind_title(family)} for {LABEL[pollutant]}, LAG {h} ({len(seeds)} seeds)", fontsize=8)
        ax.set_xlabel("epoch")
        ax.set_yscale("log")
    axes[0].set_ylabel("validation MSE")
    axes[-1].legend(fontsize=7, title="(λ_data, λ_KG)")
    fig.tight_layout()
    return fig


def plot_training_curves(cfg, kind, pollutant, seed):
    """Training and validation loss per epoch for every λ pair (one seed); rows = horizons.

    Columns: data term and KG term of the training loss, and the validation data loss, all as MSE in AQI².
    Dotted vertical lines mark the epoch whose weights were kept (lowest validation loss). The y-axis covers the
    losses after the initial drop (from epoch 4 or 2 % of the run, whichever is later).
    """
    lams = sorted(map(tuple, cfg["lambda_grid"]), key=lambda lam: lam[1])
    colors = plt.cm.tab10(np.arange(len(lams)))
    markers = ["s", "o", "^", "D", "v", "P", "X"]
    panels = [("train_data", "Training loss (data term)"), ("train_kg", "Training loss (KG term)"),
              ("val_data", "Validation loss")]
    horizons = cfg["horizons"]
    fig, axes = plt.subplots(len(horizons), len(panels), figsize=(18, 3.6 * len(horizons)), squeeze=False)
    for r, h in enumerate(horizons):
        settled = {key: [] for key, _ in panels}  # losses after the first epochs, used for the y-range
        for lam, color, marker in zip(lams, colors, markers):
            hist = load_history(cfg, kind, pollutant, h, lam, seed)
            for key in settled:
                settled[key] += hist[key][max(3, len(hist[key]) // 50):] or hist[key]
            epochs = np.arange(1, len(hist["val_data"]) + 1)
            style = dict(color=color, marker=marker, ms=5, lw=2, markevery=max(1, len(epochs) // 10),
                         ls="--" if lam[1] == 0 else "-")
            for c, (key, _) in enumerate(panels):
                ax = axes[r, c]
                ax.plot(epochs, hist[key], label=f"{model_name(kind, lam)} {lam}" if lam[1] else model_name(kind), **style)
                ax.axvline(hist["best_epoch"], color=color, ls=":", lw=1.5, alpha=0.8)
        for c, (key, title) in enumerate(panels):
            ax = axes[r, c]
            lo, hi = min(settled[key]), max(settled[key])
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.25 * (hi - lo))  # the first-epoch drop runs off the top
            ax.set_title(f"{title}, LAG {h}", fontsize=12, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
            ax.set_ylabel("MSE (AQI²)", fontsize=11, fontweight="bold")
            ax.grid(True, ls="--", alpha=0.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(lams), fontsize=11, frameon=True, edgecolor="black",
               title=f"{kind_title(kind)} for {LABEL[pollutant]} (seed {seed}; dotted line = epoch kept)",
               title_fontproperties={"weight": "bold", "size": 13}, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (3.6 * len(horizons))))
    return fig
