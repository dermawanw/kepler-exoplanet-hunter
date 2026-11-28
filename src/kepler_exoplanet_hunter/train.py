import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset

from kepler_exoplanet_hunter.models.astronet_1d import AstroNet1D


class KeplerViewDataset(Dataset):
    def __init__(
        self,
        global_views: np.ndarray,
        local_views: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.global_views = torch.from_numpy(global_views).float()
        self.local_views = torch.from_numpy(local_views).float()
        self.labels = torch.from_numpy(labels).float()
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = self.global_views[idx]
        l = self.local_views[idx]
        if self.augment and torch.rand(1).item() < 0.5:
            g = torch.flip(g, dims=[-1])
            l = torch.flip(l, dims=[-1])
        return g, l, self.labels[idx]


def split_by_kepid(
    labels: np.ndarray, kepids: np.ndarray, n_splits: int = 5, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    if len(np.unique(kepids)) < n_splits:
        raise ValueError(f"Jumlah bintang unik ({len(np.unique(kepids))}) < n_splits ({n_splits}).")
    # shortcut: pakai fold pertama (80/20 group split) dulu; ekspansi ke full 5-fold CV setelah skala dataset >1000
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(cv.split(np.zeros(len(labels)), labels, kepids))
    return train_idx, val_idx


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, use_amp: bool
) -> tuple[float, float]:
    model.eval()
    probs, targets = [], []
    for g, l, y in loader:
        g, l = g.to(device, non_blocking=True), l.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(g, l)
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        targets.append(y.numpy())

    y_prob = np.concatenate(probs)
    y_true = np.concatenate(targets)
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return pr_auc, roc_auc


def train(
    data_path: Path = Path("data/processed/kepler_views.npz"),
    checkpoint_path: Path = Path("artifacts/astronet_best.pt"),
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(data_path)
    g_views, l_views = data["global_views"], data["local_views"]
    labels, kepids = data["labels"], data["kepids"]

    if np.isnan(g_views).any() or np.isnan(l_views).any():
        raise ValueError("Dataset mengandung NaN.")

    train_idx, val_idx = split_by_kepid(labels, kepids, seed=seed)
    train_ds = KeplerViewDataset(g_views[train_idx], l_views[train_idx], labels[train_idx], augment=True)
    val_ds = KeplerViewDataset(g_views[val_idx], l_views[val_idx], labels[val_idx], augment=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    model = AstroNet1D().to(device)
    n_pos = int((labels[train_idx] == 1).sum())
    n_neg = int((labels[train_idx] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_pr_auc = -1.0

    print(f"Device: {device} | bfloat16 AMP: {use_amp} | Train: {len(train_ds)} | Val: {len(val_ds)}")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for g, l, y in train_loader:
            g = g.to(device, non_blocking=True)
            l = l.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(g, l)
                loss = criterion(logits, y)

            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y)

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        val_pr, val_roc = evaluate(model, val_loader, device, use_amp)

        marker = ""
        if val_pr > best_pr_auc:
            best_pr_auc = val_pr
            torch.save(model.state_dict(), checkpoint_path)
            marker = " *"

        print(
            f"Epoch {epoch:02d}/{epochs} | loss: {train_loss:.4f} | "
            f"val PR-AUC: {val_pr:.4f} | val ROC-AUC: {val_roc:.4f}{marker}"
        )

    print(f"\nBest Val PR-AUC: {best_pr_auc:.4f} -> {checkpoint_path}")
    return checkpoint_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)