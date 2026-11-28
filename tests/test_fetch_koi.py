import pandas as pd
import pytest

from kepler_exoplanet_hunter.data.fetch_koi import REQUIRED_COLS, validate_koi_df


def _valid_df() -> pd.DataFrame:
    return pd.DataFrame([{col: 1 for col in REQUIRED_COLS}])


def test_validate_koi_df_accepts_valid_schema():
    df = _valid_df()
    assert len(validate_koi_df(df)) == 1


def test_validate_koi_df_rejects_missing_column():
    df = _valid_df().drop(columns=["koi_period"])
    with pytest.raises(ValueError, match="Kolom wajib hilang"):
        validate_koi_df(df)


@pytest.mark.parametrize("bad_col", ["koi_score", "koi_pdisposition", "koi_fpflag_nt"])
def test_validate_koi_df_rejects_leakage_columns(bad_col: str):
    df = _valid_df()
    df[bad_col] = 0.9
    with pytest.raises(ValueError, match="data leakage"):
        validate_koi_df(df)