from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

# shortcut: hardcoded TAP URL & timeout; pindahkan ke config jika nanti tambah misi lain (mis. TESS)
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
TIMEOUT_SECONDS = 30

REQUIRED_COLS = (
    "kepid",
    "kepoi_name",
    "koi_disposition",
    "koi_period",
    "koi_time0bk",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_steff",
    "koi_srad",
    "koi_slogg",
    "koi_model_snr",
)
LEAKAGE_COLS = {"koi_score", "koi_pdisposition"}


def validate_koi_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Dataset KOI kosong.")

    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib hilang: {sorted(missing)}")

    leaked = [c for c in df.columns if c in LEAKAGE_COLS or c.startswith("koi_fpflag_")]
    if leaked:
        raise ValueError(f"Terdeteksi kolom data leakage: {sorted(leaked)}")

    return df


def fetch_koi(output_path: Path = Path("data/raw/koi.parquet")) -> pd.DataFrame:
    query = f"SELECT {', '.join(REQUIRED_COLS)} FROM cumulative"
    url = f"{TAP_URL}?{urlencode({'query': query, 'format': 'csv'})}"

    with urlopen(url, timeout=TIMEOUT_SECONDS) as resp:
        if resp.status != 200:
            raise RuntimeError(f"NASA TAP API error: HTTP {resp.status}")
        df = pd.read_csv(BytesIO(resp.read()))

    validate_koi_df(df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return df


if __name__ == "__main__":
    koi_df = fetch_koi()
    print(f"Tersimpan: {len(koi_df)} baris")
    print(koi_df["koi_disposition"].value_counts(dropna=False))