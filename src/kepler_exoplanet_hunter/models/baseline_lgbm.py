from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

FEATURE_COLS = [
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_steff",
    "koi_srad",
    "koi_slogg",
    "koi_model_snr",
]
LABEL_MAP = {"FALSE POSITIVE": 0, "CONFIRMED": 1}


def prepare_tabular_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    required = set(FEATURE_COLS) | {"kepid", "koi_disposition"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib hilang: {sorted(missing)}")

    labeled = df[df["koi_disposition"].isin(LABEL_MAP)].reset_index(drop=True)
    if labeled.empty:
        raise ValueError("Tidak ada baris berlabel CONFIRMED / FALSE POSITIVE.")

    X = labeled[FEATURE_COLS]
    y = labeled["koi_disposition"].map(LABEL_MAP).astype(int)
    groups = labeled["kepid"]
    return X, y, groups


def evaluate_baseline(
    data_path: Path = Path("data/raw/koi.parquet"),
    n_splits: int = 5,
) -> dict[str, float]:
    df = pd.read_parquet(data_path)
    X, y, groups = prepare_tabular_data(df)

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(y), dtype=float)
    importances = np.zeros(len(FEATURE_COLS), dtype=float)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), start=1):
        # shortcut: hyperparameter tetap & model belum disimpan ke disk; cukup untuk benchmark Stage 1
        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42 + fold,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])

        val_probs = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof_probs[val_idx] = val_probs
        importances += model.booster_.feature_importance(importance_type="gain") / n_splits

        fold_pr = average_precision_score(y.iloc[val_idx], val_probs)
        print(f"Fold {fold} | PR-AUC: {fold_pr:.4f}")

    metrics = {
        "pr_auc": float(average_precision_score(y, oof_probs)),
        "roc_auc": float(roc_auc_score(y, oof_probs)),
        "f1_at_0.5": float(f1_score(y, (oof_probs >= 0.5).astype(int))),
    }

    print("\n=== OOF Baseline LightGBM ===")
    for name, value in metrics.items():
        print(f"{name:10s}: {value:.4f}")

    print("\n=== Feature Importance (Gain) ===")
    for feat, imp in sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True):
        print(f"{feat:15s}: {imp:.1f}")

    return metrics


if __name__ == "__main__":
    evaluate_baseline()