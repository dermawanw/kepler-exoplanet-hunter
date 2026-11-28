import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from kepler_exoplanet_hunter.models.baseline_lgbm import (
    FEATURE_COLS,
    prepare_tabular_data,
)


def _sample_koi_df() -> pd.DataFrame:
    stars = [
        (101, "CONFIRMED"),
        (101, "CONFIRMED"),
        (102, "CONFIRMED"),
        (103, "CONFIRMED"),
        (201, "FALSE POSITIVE"),
        (201, "FALSE POSITIVE"),
        (202, "FALSE POSITIVE"),
        (203, "FALSE POSITIVE"),
        (301, "CANDIDATE"),
    ]
    rows = []
    for kepid, disp in stars:
        row = {col: 1.0 for col in FEATURE_COLS}
        row.update({"kepid": kepid, "koi_time0bk": 135.0, "koi_disposition": disp})
        rows.append(row)
    return pd.DataFrame(rows)


def test_prepare_tabular_data_filters_candidates_and_excludes_epoch():
    X, y, groups = prepare_tabular_data(_sample_koi_df())
    assert len(X) == 8
    assert set(y.unique()) == {0, 1}
    assert "koi_time0bk" not in X.columns
    assert "kepid" not in X.columns
    assert len(groups) == 8


def test_stratified_group_kfold_has_no_star_leakage():
    X, y, groups = prepare_tabular_data(_sample_koi_df())
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    for train_idx, val_idx in cv.split(X, y, groups):
        assert set(groups.iloc[train_idx]).isdisjoint(set(groups.iloc[val_idx]))