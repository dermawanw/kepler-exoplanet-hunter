import argparse
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from kepler_exoplanet_hunter.models.astronet_1d import AstroNet1D
from kepler_exoplanet_hunter.models.baseline_lgbm import FEATURE_COLS
from kepler_exoplanet_hunter.train import KeplerViewDataset, split_by_kepid

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def select_error_indices(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    max_examples: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    fp_idx = np.where((y_true == 0) & (y_prob >= threshold))[0]
    fn_idx = np.where((y_true == 1) & (y_prob < threshold))[0]

    fp_sorted = fp_idx[np.argsort(-y_prob[fp_idx])][:max_examples]
    fn_sorted = fn_idx[np.argsort(y_prob[fn_idx])][:max_examples]
    return fp_sorted, fn_sorted


@torch.no_grad()
def predict_astronet(
    checkpoint_path: Path,
    g_views: np.ndarray,
    l_views: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 64,
) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model = AstroNet1D().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    ds = KeplerViewDataset(g_views, l_views, labels, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    probs = []
    for g, l, _ in loader:
        g, l = g.to(device), l.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(g, l)
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
    return np.concatenate(probs)


def predict_matched_lgbm(
    koi_path: Path,
    kepoi_names: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
) -> np.ndarray:
    koi_df = pd.read_parquet(koi_path).drop_duplicates(subset="kepoi_name").set_index("kepoi_name")
    missing = set(kepoi_names) - set(koi_df.index)
    if missing:
        raise ValueError(f"Target tidak ditemukan di koi.parquet: {sorted(missing)[:5]}")

    X = koi_df.loc[kepoi_names, FEATURE_COLS]
    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X.iloc[train_idx], labels[train_idx])
    return model.predict_proba(X.iloc[val_idx])[:, 1]


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


def plot_pr_curves(
    y_true: np.ndarray,
    cnn_prob: np.ndarray,
    lgb_prob: np.ndarray,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, prob in [("AstroNet-1D (Light Curve)", cnn_prob), ("LightGBM (Tabular)", lgb_prob)]:
        prec, rec, _ = precision_recall_curve(y_true, prob)
        ap = average_precision_score(y_true, prob)
        ax.plot(rec, prec, lw=2, label=f"{name} | PR-AUC={ap:.4f}")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Matched Validation Stars)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_analysis(
    g_val: np.ndarray,
    l_val: np.ndarray,
    names_val: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
    threshold: float = 0.5,
    max_examples: int = 3,
) -> None:
    fp_idx, fn_idx = select_error_indices(y_true, y_prob, threshold=threshold, max_examples=max_examples)
    rows = [(i, "FP") for i in fp_idx] + [(i, "FN") for i in fn_idx]
    if not rows:
        print(f"Tidak ada kesalahan FP/FN pada threshold {threshold:.2f}; plot dilewati.")
        return

    fig, axes = plt.subplots(len(rows), 2, figsize=(11, 2.6 * len(rows)), squeeze=False)
    for r, (idx, err_type) in enumerate(rows):
        axes[r, 0].plot(g_val[idx], lw=0.8, color="#1f77b4")
        axes[r, 0].set_title(f"[{err_type}] {names_val[idx]} | p={y_prob[idx]:.3f} — Global View")
        axes[r, 0].grid(alpha=0.25)

        axes[r, 1].plot(l_val[idx], lw=1.2, color="#d62728")
        axes[r, 1].set_title("Local View (Centered on Transit)")
        axes[r, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation(
    data_path: Path = Path("data/processed/kepler_views.npz"),
    koi_path: Path = Path("data/raw/koi.parquet"),
    checkpoint_path: Path = Path("artifacts/astronet_best.pt"),
    reports_dir: Path = Path("reports"),
    threshold: float = 0.5,
    seed: int = 42,
) -> None:
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {data_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint model tidak ditemukan: {checkpoint_path}")

    data = np.load(data_path)
    g_views, l_views = data["global_views"], data["local_views"]
    labels, kepids, names = data["labels"], data["kepids"], data["kepoi_names"]

    # shortcut: pakai threshold default 0.5; tambah optimasi threshold pada split terpisah jika nanti butuh skor operasional
    train_idx, val_idx = split_by_kepid(labels, kepids, seed=seed)
    y_val = labels[val_idx]

    cnn_prob = predict_astronet(checkpoint_path, g_views[val_idx], l_views[val_idx], y_val)
    lgb_prob = predict_matched_lgbm(koi_path, names, labels, train_idx, val_idx)

    cnn_m = compute_metrics(y_val, cnn_prob, threshold)
    lgb_m = compute_metrics(y_val, lgb_prob, threshold)

    print(f"=== Matched Validation ({len(y_val)} targets | threshold={threshold:.2f}) ===")
    print(f"{'Model':28s} | {'PR-AUC':>7s} | {'ROC-AUC':>7s} | {'F1':>7s}")
    print("-" * 58)
    print(f"{'LightGBM (Tabular)':28s} | {lgb_m['pr_auc']:7.4f} | {lgb_m['roc_auc']:7.4f} | {lgb_m['f1']:7.4f}")
    print(f"{'AstroNet-1D (Light Curve)':28s} | {cnn_m['pr_auc']:7.4f} | {cnn_m['roc_auc']:7.4f} | {cnn_m['f1']:7.4f}")
    print(f"\nConfusion Matrix AstroNet-1D [[TN, FP], [FN, TP]]:\n{cnn_m['cm']}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    plot_pr_curves(y_val, cnn_prob, lgb_prob, reports_dir / "pr_curve.png")
    plot_error_analysis(
        g_views[val_idx],
        l_views[val_idx],
        names[val_idx],
        y_val,
        cnn_prob,
        reports_dir / "error_analysis.png",
        threshold=threshold,
    )
    print(f"\nGrafik tersimpan di: {reports_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    run_evaluation(threshold=args.threshold)