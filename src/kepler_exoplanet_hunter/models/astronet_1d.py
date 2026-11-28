import torch
from torch import nn


def _conv_block(in_ch: int, out_ch: int, kernel_size: int, pool_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=kernel_size // 2),
        nn.GroupNorm(num_groups=8, num_channels=out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(kernel_size=pool_size),
    )


class AstroNet1D(nn.Module):
    def __init__(self, dropout: float = 0.3) -> None:
        super().__init__()
        self.global_branch = nn.Sequential(
            _conv_block(1, 16, kernel_size=7, pool_size=4),
            _conv_block(16, 32, kernel_size=5, pool_size=4),
            _conv_block(32, 64, kernel_size=5, pool_size=4),
            _conv_block(64, 64, kernel_size=3, pool_size=4),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.local_branch = nn.Sequential(
            _conv_block(1, 16, kernel_size=5, pool_size=2),
            _conv_block(16, 32, kernel_size=5, pool_size=2),
            _conv_block(32, 64, kernel_size=3, pool_size=2),
            nn.AdaptiveAvgPool1d(4),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, global_view: torch.Tensor, local_view: torch.Tensor) -> torch.Tensor:
        if global_view.ndim == 2:
            global_view = global_view.unsqueeze(1)
        if local_view.ndim == 2:
            local_view = local_view.unsqueeze(1)

        g_feat = self.global_branch(global_view)
        l_feat = self.local_branch(local_view)
        logits = self.head(torch.cat([g_feat, l_feat], dim=1))
        return logits.squeeze(-1)