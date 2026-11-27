"""PyTorch highlight importance scorer trained on MR.HiSum Most Replayed labels."""

import torch
import torch.nn as nn

FEATURE_NAMES = [
    "rms_norm",
    "rms_delta",
    "rms_local_contrast",
    "onset_norm",
    "centroid_norm",
    "zcr_norm",
    "motion_norm",
    "face_presence",
    "speech_density",
    "hook_density",
]


class MRHiSumHighlightNet(nn.Module):
    """MLP highlight importance predictor modeled after MRHiSum SimpleMLP."""

    def __init__(self, in_dim: int = len(FEATURE_NAMES), hidden_dims: tuple[int, ...] = (64, 32)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.LayerNorm(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dims[1], 1),
            nn.Sigmoid(),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
