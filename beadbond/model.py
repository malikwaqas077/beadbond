"""Fit a bead-geometry and cooling model on training prints only.

The rule it is compared with uses commanded flow / speed and one cooling
time constant, and it ignores preheat and pellet lag. The fitted model
estimates those terms from the earlier prints. Nothing here is a measured
polymer property.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beadbond.plant import (
    T_BOND_HI_C,
    T_BOND_LO_C,
    TARGET_WIDTH_MM,
    WIDTH_HI_MM,
    WIDTH_LO_MM,
)


def rule_width(df: pd.DataFrame) -> np.ndarray:
    area = df["flow_mm3_s"].to_numpy() / np.clip(df["speed_mm_s"].to_numpy(), 1.0, None)
    return area / 6.0


def rule_interface_c(df: pd.DataFrame) -> np.ndarray:
    t_dep = df["nozzle_c"].to_numpy() - 14.0
    ambient = df["ambient_c"].to_numpy()
    layer_time = df["layer_time_s"].to_numpy()
    return ambient + (t_dep - ambient) * np.exp(-layer_time / 260.0)


def rule_fail(df: pd.DataFrame) -> np.ndarray:
    width = rule_width(df)
    temp = rule_interface_c(df)
    ok = (
        (width >= WIDTH_LO_MM)
        & (width <= WIDTH_HI_MM)
        & (temp >= T_BOND_LO_C)
        & (temp <= T_BOND_HI_C)
    )
    return (~ok).astype(int)


def split_mask(df: pd.DataFrame, train_frac: float = 0.7) -> np.ndarray:
    n_jobs = int(df["job_index"].max()) + 1
    cut = max(1, int(n_jobs * train_frac))
    cut = min(cut, n_jobs - 2)
    return (df["job_index"] < cut).to_numpy()


def _rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def _fit_width(df: pd.DataFrame) -> np.ndarray:
    """width ≈ (b0 * flow + b1 * lagged flow) / speed + b2 * fast-and-starved."""
    speed = df["speed_mm_s"].to_numpy()
    flow = df["flow_mm3_s"].to_numpy()
    lag = df["flow_lag_mm3_s"].to_numpy()
    area_cmd = flow / np.clip(speed, 1.0, None)
    starved = np.maximum(speed - 75.0, 0.0) * np.maximum(58.0 - area_cmd, 0.0)
    X = np.column_stack([flow / speed, lag / speed, starved, np.ones(len(df))])
    coef, _, _, _ = np.linalg.lstsq(X, df["width_mm"].to_numpy(), rcond=None)
    return coef


def _predict_width(df: pd.DataFrame, coef: np.ndarray) -> np.ndarray:
    speed = df["speed_mm_s"].to_numpy()
    flow = df["flow_mm3_s"].to_numpy()
    lag = df["flow_lag_mm3_s"].to_numpy()
    area_cmd = flow / np.clip(speed, 1.0, None)
    starved = np.maximum(speed - 75.0, 0.0) * np.maximum(58.0 - area_cmd, 0.0)
    X = np.column_stack([flow / speed, lag / speed, starved, np.ones(len(df))])
    return X @ coef


def _fit_temp(df: pd.DataFrame) -> dict:
    """Grid the time constant, then fit deposit loss and preheat gain."""
    y = df["t_interface_c"].to_numpy()
    amb = df["ambient_c"].to_numpy()
    nozzle = df["nozzle_c"].to_numpy()
    speed = df["speed_mm_s"].to_numpy()
    pre = df["preheat_pct"].to_numpy()
    layer_time = df["layer_time_s"].to_numpy()
    best = None
    for tau in np.linspace(160.0, 400.0, 25):
        e = np.exp(-layer_time / tau)
        # T - amb - e*(nozzle - amb) = e*a + e*(speed-50)*b + preheat*g
        target = y - amb - e * (nozzle - amb)
        X = np.column_stack([e, e * (speed - 50.0), pre])
        coef, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
        pred = amb + e * (nozzle - amb) + X @ coef
        rmse = _rmse(y, pred)
        if best is None or rmse < best["train_rmse"]:
            best = {"tau_s": float(tau), "coef": coef, "train_rmse": rmse}
    assert best is not None
    best["coef"] = best["coef"].tolist()
    return best


def _predict_temp(df: pd.DataFrame, temp: dict) -> np.ndarray:
    amb = df["ambient_c"].to_numpy()
    nozzle = df["nozzle_c"].to_numpy()
    speed = df["speed_mm_s"].to_numpy()
    pre = df["preheat_pct"].to_numpy()
    e = np.exp(-df["layer_time_s"].to_numpy() / temp["tau_s"])
    coef = np.asarray(temp["coef"])
    X = np.column_stack([e, e * (speed - 50.0), pre])
    return amb + e * (nozzle - amb) + X @ coef


def _fail_from(width: np.ndarray, temp: np.ndarray) -> np.ndarray:
    ok = (
        (width >= WIDTH_LO_MM)
        & (width <= WIDTH_HI_MM)
        & (temp >= T_BOND_LO_C)
        & (temp <= T_BOND_HI_C)
    )
    return (~ok).astype(int)


def train_models(df: pd.DataFrame, fast: bool = False) -> dict:
    train = split_mask(df)
    part = df.loc[train]
    return {
        "width_coef": _fit_width(part).tolist(),
        "temp": _fit_temp(part),
        "fast": fast,
    }


def predict(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    out = df.copy()
    out["width_hat_mm"] = _predict_width(out, np.asarray(bundle["width_coef"]))
    out["t_hat_c"] = _predict_temp(out, bundle["temp"])
    out["fail_hat"] = _fail_from(out["width_hat_mm"].to_numpy(), out["t_hat_c"].to_numpy())
    # Distance outside the window, used as a chance-like score on the dashboard.
    width_out = np.maximum(WIDTH_LO_MM - out["width_hat_mm"], 0) + np.maximum(
        out["width_hat_mm"] - WIDTH_HI_MM, 0
    )
    temp_out = np.maximum(T_BOND_LO_C - out["t_hat_c"], 0) + np.maximum(
        out["t_hat_c"] - T_BOND_HI_C, 0
    )
    out["p_fail"] = 1.0 - np.exp(-(width_out / 1.5 + temp_out / 12.0))
    out["width_rule_mm"] = rule_width(out)
    out["fail_rule"] = rule_fail(out)
    return out


def metrics_for(df: pd.DataFrame, bundle: dict) -> dict:
    scored = predict(df, bundle)
    test = ~split_mask(scored)
    hold = scored.loc[test]
    width_rmse = _rmse(hold["width_mm"], hold["width_hat_mm"])
    width_rmse_rule = _rmse(hold["width_mm"], hold["width_rule_mm"])
    temp_rmse = _rmse(hold["t_interface_c"], hold["t_hat_c"])
    temp_rmse_rule = _rmse(hold["t_interface_c"], rule_interface_c(hold))
    fail_f1 = _f1(hold["fail"].to_numpy(), hold["fail_hat"].to_numpy())
    fail_f1_rule = _f1(hold["fail"].to_numpy(), hold["fail_rule"].to_numpy())
    return {
        "n_layers": int(len(df)),
        "n_jobs": int(df["job_id"].nunique()),
        "n_test_layers": int(test.sum()),
        "fail_rate": float(df["fail"].mean()),
        "test_fail_rate": float(hold["fail"].mean()),
        "width_rmse_mm": round(width_rmse, 3),
        "width_rmse_rule_mm": round(width_rmse_rule, 3),
        "temp_rmse_c": round(temp_rmse, 2),
        "temp_rmse_rule_c": round(temp_rmse_rule, 2),
        "fail_f1": round(fail_f1, 3),
        "fail_f1_rule": round(fail_f1_rule, 3),
        "tau_s": round(bundle["temp"]["tau_s"], 1),
        "target_width_mm": TARGET_WIDTH_MM,
        "bond_window_c": [T_BOND_LO_C, T_BOND_HI_C],
        "synthetic": True,
    }


def _f1(y, yhat) -> float:
    y = np.asarray(y).astype(int)
    yhat = np.asarray(yhat).astype(int)
    tp = int(((y == 1) & (yhat == 1)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)
