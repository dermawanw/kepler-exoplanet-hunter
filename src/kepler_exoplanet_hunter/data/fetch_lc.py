import argparse
import re
import signal
from contextlib import contextmanager
from pathlib import Path

import lightkurve as lk
import numpy as np
import pandas as pd

from kepler_exoplanet_hunter.data.preprocess import process_lightcurve

LABEL_MAP = {"FALSE POSITIVE": 0, "CONFIRMED": 1}
SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@contextmanager
def target_timeout(seconds: int):
    # shortcut: memakai SIGALRM (khusus Linux/WSL); ganti ke subprocess jika nanti perlu jalan di Windows native
    def _handle_timeout(signum, frame):
        raise TimeoutError(f"Timeout melebihi {seconds} detik")

    old_handler = signal.signal(signal.SIGALRM, _handle_timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def safe_item_path(items_dir: Path, kepoi_name: str) -> Path:
    if not SAFE_NAME_RE.fullmatch(kepoi_name):
        raise ValueError(f"Nama target tidak valid untuk nama file: {kepoi_name!r}")
    return items_dir / f"{kepoi_name}.npz"


def select_targets(df: pd.DataFrame, limit: int, seed: int = 42) -> pd.DataFrame:
    valid = df[df["koi_disposition"].isin(LABEL_MAP)].dropna(
        subset=["kepid", "kepoi_name", "koi_period", "koi_time0bk", "koi_duration"]
    )
    valid = valid[(valid["koi_period"] > 0) & (valid["koi_duration"] > 0)]

    if limit <= 0 or limit >= len(valid):
        return valid.reset_index(drop=True)

    half = limit // 2
    pos = valid[valid["koi_disposition"] == "CONFIRMED"].sample(
        n=min(half, (valid["koi_disposition"] == "CONFIRMED").sum()), random_state=seed
    )
    neg = valid[valid["koi_disposition"] == "FALSE POSITIVE"].sample(
        n=min(limit - len(pos), (valid["koi_disposition"] == "FALSE POSITIVE").sum()),
        random_state=seed,
    )
    return pd.concat([pos, neg], ignore_index=True)


def build_lightcurve_dataset(
    koi_path: Path = Path("data/raw/koi.parquet"),
    output_path: Path = Path("data/processed/kepler_views.npz"),
    cache_dir: Path = Path("data/raw/mast_cache"),
    limit: int = 40,
    timeout_seconds: int = 90,
) -> Path:
    df = pd.read_parquet(koi_path)
    targets = select_targets(df, limit=limit)
    cache_dir.mkdir(parents=True, exist_ok=True)
    items_dir = output_path.parent / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    global_views, local_views, labels, kepids, kepoi_names = [], [], [], [], []
    failed = 0

    for idx, row in targets.iterrows():
        kepid = int(row["kepid"])
        name = str(row["kepoi_name"])
        item_path = safe_item_path(items_dir, name)

        if item_path.exists():
            cached = np.load(item_path)
            global_views.append(cached["global_view"])
            local_views.append(cached["local_view"])
            labels.append(LABEL_MAP[row["koi_disposition"]])
            kepids.append(kepid)
            kepoi_names.append(name)
            print(f"[{idx + 1}/{len(targets)}] {name} (KIC {kepid}) -> CACHED")
            continue

        print(f"[{idx + 1}/{len(targets)}] {name} (KIC {kepid})...", end=" ", flush=True)
        try:
            with target_timeout(timeout_seconds):
                search = lk.search_lightcurve(
                    f"KIC {kepid}", mission="Kepler", author="Kepler", exptime="long"
                )
                if len(search) == 0:
                    raise RuntimeError("Light curve tidak ditemukan di MAST")

                lc_col = search.download_all(download_dir=str(cache_dir))
                if lc_col is None or len(lc_col) == 0:
                    raise RuntimeError("Gagal mengunduh file FITS")

                lc = lc_col.stitch()
                g_view, l_view = process_lightcurve(
                    lc=lc,
                    period_days=float(row["koi_period"]),
                    epoch_bkjd=float(row["koi_time0bk"]),
                    duration_hours=float(row["koi_duration"]),
                )

            np.savez_compressed(item_path, global_view=g_view, local_view=l_view)
            global_views.append(g_view)
            local_views.append(l_view)
            labels.append(LABEL_MAP[row["koi_disposition"]])
            kepids.append(kepid)
            kepoi_names.append(name)
            print("OK")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"SKIP ({exc})")

    if not global_views:
        raise RuntimeError("Tidak ada light curve yang berhasil diproses.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        global_views=np.stack(global_views),
        local_views=np.stack(local_views),
        labels=np.asarray(labels, dtype=np.int64),
        kepids=np.asarray(kepids, dtype=np.int64),
        kepoi_names=np.asarray(kepoi_names),
    )
    print(f"\nSelesai: {len(global_views)} berhasil, {failed} gagal -> {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=40, help="Jumlah target (0 = semua)")
    parser.add_argument("--timeout", type=int, default=90, help="Batas detik per target")
    args = parser.parse_args()
    build_lightcurve_dataset(limit=args.limit, timeout_seconds=args.timeout)