import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.core import (
    align_next_month_target,
    compute_monthly_climatology,
    get_target_month,
    rmse,
    validate_submission,
)


def test_get_target_month_wraps_december_to_january():
    assert get_target_month(1) == 2
    assert get_target_month(11) == 12
    assert get_target_month(12) == 1


def test_align_next_month_target_matches_m_plus_1_and_explicit_target():
    times = pd.date_range("2020-01-01", periods=4, freq="MS")
    tp = xr.DataArray(
        np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32),
        dims=["time"],
        coords={"time": times},
    )
    # Explicit target where last step is NaN (as in treino_tp_alvo.nc)
    explicit_target = xr.DataArray(
        np.array([2.0, 4.0, 8.0, np.nan], dtype=np.float32),
        dims=["time"],
        coords={"time": times},
    )

    x_m, y_next = align_next_month_target(tp)
    x_m_exp, y_next_exp = align_next_month_target(tp, target=explicit_target)

    assert len(x_m["time"]) == 3
    np.testing.assert_allclose(y_next.values, tp.isel(time=slice(1, None)).values)
    np.testing.assert_allclose(x_m_exp.values, x_m.values)
    np.testing.assert_allclose(y_next_exp.values, np.array([2.0, 4.0, 8.0], dtype=np.float32))


def test_compute_monthly_climatology_uses_only_training_window():
    times = pd.date_range("2020-01-01", periods=6, freq="MS")
    # Jan/Feb/Mar in train (2020) = 10, 20, 30
    # Jan/Feb/Mar in post-window (2020-04..06) = 999
    da = xr.DataArray(
        np.array([10.0, 20.0, 30.0, 999.0, 999.0, 999.0], dtype=np.float32),
        dims=["time"],
        coords={"time": times},
    )

    clim = compute_monthly_climatology(da, start_date="2020-01-01", end_date="2020-03-31")

    assert float(clim.sel(month=1).values) == pytest.approx(10.0)
    assert float(clim.sel(month=2).values) == pytest.approx(20.0)
    assert float(clim.sel(month=3).values) == pytest.approx(30.0)
    assert rmse(np.array([2.0, 4.0]), np.array([0.0, 4.0])) == pytest.approx(np.sqrt(2.0))


def test_validate_submission_accepts_valid_and_rejects_mismatched_ids():
    sample = pd.DataFrame(
        {
            "id": ["2023_01_-60.00_-90.00", "2023_01_-60.00_-89.75"],
            "tp_mm_day": [0.0, 0.0],
        }
    )
    valid_sub = pd.DataFrame(
        {
            "id": ["2023_01_-60.00_-90.00", "2023_01_-60.00_-89.75"],
            "tp_mm_day": [1.25, 0.0],
        }
    )
    bad_order_sub = pd.DataFrame(
        {
            "id": ["2023_01_-60.00_-89.75", "2023_01_-60.00_-90.00"],
            "tp_mm_day": [0.0, 1.25],
        }
    )

    validate_submission(valid_sub, sample)

    with pytest.raises(ValueError, match="do not match"):
        validate_submission(bad_order_sub, sample)
