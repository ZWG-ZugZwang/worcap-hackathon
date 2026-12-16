from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr


def get_target_month(month: int) -> int:
    """Return the 1-indexed target month (1..12) for a 1-month-ahead forecast."""
    if not 1 <= month <= 12:
        raise ValueError(f"Month must be between 1 and 12, got {month}.")
    return (month % 12) + 1


def align_next_month_target(
    tp: xr.DataArray,
    target: xr.DataArray | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Align predictor field at month M with target field at month M+1.

    Drops the final observation because no M+1 observation exists at the end of
    the series. If an explicit target DataArray is provided (such as
    `treino_tp_alvo`), its final element is also trimmed to match.
    """
    if "time" not in tp.dims or tp.sizes["time"] < 2:
        raise ValueError("`tp` must have a `time` dimension with at least 2 steps.")

    x_m = tp.isel(time=slice(0, -1))
    if target is not None:
        if "time" not in target.dims or target.sizes["time"] != tp.sizes["time"]:
            raise ValueError("`target` must share the `time` dimension and length of `tp`.")
        y_next = target.isel(time=slice(0, -1))
    else:
        y_next = tp.isel(time=slice(1, None))

    return x_m, y_next


def compute_monthly_climatology(
    da: xr.DataArray,
    start_date: str | None = None,
    end_date: str | None = None,
) -> xr.DataArray:
    """Compute monthly climatology strictly within an optional date slice."""
    subset = da.sel(time=slice(start_date, end_date))
    if subset.sizes.get("time", 0) == 0:
        raise ValueError(f"No observations found in slice [{start_date}, {end_date}].")
    return subset.groupby("time.month").mean(dim="time", skipna=True)


def rmse(y_true: np.ndarray | xr.DataArray, y_pred: np.ndarray | xr.DataArray) -> float:
    """Compute Root Mean Squared Error ignoring NaNs."""
    true_arr = np.asarray(y_true.values if isinstance(y_true, xr.DataArray) else y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred.values if isinstance(y_pred, xr.DataArray) else y_pred, dtype=np.float64)

    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Shape mismatch: y_true {true_arr.shape} vs y_pred {pred_arr.shape}.")

    mask = np.isfinite(true_arr) & np.isfinite(pred_arr)
    if not np.any(mask):
        raise ValueError("No finite paired values available to compute RMSE.")

    diff = true_arr[mask] - pred_arr[mask]
    return float(np.sqrt(np.mean(diff ** 2)))


def validate_submission(
    submission_df: pd.DataFrame,
    sample_submission_df: pd.DataFrame,
    id_col: str = "id",
    pred_col: str = "tp_mm_day",
) -> None:
    """Validate submission schema, row order, finiteness, and non-negativity."""
    expected_cols = [id_col, pred_col]
    if list(submission_df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(submission_df.columns)}.")

    if len(submission_df) != len(sample_submission_df):
        raise ValueError(
            f"Row count mismatch: expected {len(sample_submission_df)}, got {len(submission_df)}."
        )

    if not submission_df[id_col].equals(sample_submission_df[id_col]):
        raise ValueError("Submission `id` values or ordering do not match `sample_submission`.")

    preds = submission_df[pred_col].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(preds)):
        raise ValueError("Submission predictions contain NaN or infinite values.")

    if np.any(preds < 0.0):
        raise ValueError("Precipitation predictions (`tp_mm_day`) must be non-negative.")
