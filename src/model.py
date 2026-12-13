"""URLDetectorANN and the unregularized baseline (PyTorch).

Architecture (as specified):
    Linear(24,128) -> BatchNorm1d(128) -> GELU -> Dropout(0.3)
    Linear(128, 64) -> BatchNorm1d(64)  -> GELU -> Dropout(0.2)
    Linear(64, 32)  -> GELU
    Linear(32, 1)                        # raw logit, sigmoid applied outside

The Soft Computing fuzzy risk mapper is implemented in :mod:`src.explain` so
that the Streamlit app can use it without importing PyTorch. Its public names
are re-exported below for convenience.
"""

from __future__ import annotations

import torch
from torch import nn

from src.explain import (  # noqa: F401  (re-exported soft-computing layer)
    FUZZY_BANDWIDTH,
    FUZZY_BOUNDARIES,
    FUZZY_CENTROIDS,
    FUZZY_TIERS,
    TIER_COLORS,
    FuzzyRisk,
    crisp_tier,
    defuzzified_risk_index,
    fuzzy_memberships,
    fuzzy_risk,
    fuzzy_risk_batch,
)

N_FEATURES = 24


class URLDetectorANN(nn.Module):
    """Regularised MLP: BatchNorm + GELU + Dropout, single-logit output."""

    def __init__(
        self,
        input_dim: int = N_FEATURES,
        hidden: tuple[int, ...] = (128, 64, 32),
        dropout: tuple[float, float] = (0.3, 0.2),
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden = tuple(hidden)
        self.dropout_rates = tuple(dropout)

        h1, h2, h3 = hidden
        self.fc1 = nn.Linear(input_dim, h1)
        self.bn1 = nn.BatchNorm1d(h1)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout[0])

        self.fc2 = nn.Linear(h1, h2)
        self.bn2 = nn.BatchNorm1d(h2)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout[1])

        self.fc3 = nn.Linear(h2, h3)
        self.act3 = nn.GELU()
        self.head = nn.Linear(h3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act1(self.bn1(self.fc1(x))))
        x = self.drop2(self.act2(self.bn2(self.fc2(x))))
        x = self.act3(self.fc3(x))
        return self.head(x).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Probability of the malicious class (eval-mode, no gradient)."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.forward(x))
        self.train(was_training)
        return probs


class UnregularizedANN(nn.Module):
    """Ablation baseline: identical capacity, no BatchNorm and no Dropout."""

    def __init__(self, input_dim: int = N_FEATURES, hidden: tuple[int, int, int] = (128, 64, 32)) -> None:
        super().__init__()
        self.input_dim = input_dim
        h1, h2, h3 = hidden
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.GELU(),
            nn.Linear(h1, h2),
            nn.GELU(),
            nn.Linear(h2, h3),
            nn.GELU(),
            nn.Linear(h3, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.forward(x))
        self.train(was_training)
        return probs


__all__ = [
    "FUZZY_BANDWIDTH",
    "FUZZY_BOUNDARIES",
    "FUZZY_CENTROIDS",
    "FUZZY_TIERS",
    "FuzzyRisk",
    "N_FEATURES",
    "TIER_COLORS",
    "URLDetectorANN",
    "UnregularizedANN",
    "crisp_tier",
    "defuzzified_risk_index",
    "fuzzy_memberships",
    "fuzzy_risk",
    "fuzzy_risk_batch",
]
