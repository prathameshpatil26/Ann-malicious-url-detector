"""Fast occlusion-based feature attribution using pure NumPy + onnxruntime.

No PyTorch import anywhere in this module, so the Streamlit app stays inside
Community Cloud's ~1 GB RAM budget.

Method: for a standardized vector ``x`` (mean 0, std 1 under the *training*
scaler), the training mean corresponds exactly to ``0.0``. We therefore build a
24-row perturbed batch where row ``i`` replaces ``x_i`` with ``0.0``, run a
single batched ONNX pass, and define the attribution as

    delta_i = p(x) - p(x^(-i))

A positive ``delta_i`` means removing feature ``i`` *lowers* the malicious
probability, i.e. that feature was pushing the URL toward **Malicious**. A
negative ``delta_i`` means it was pushing toward **Benign**.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.features import FEATURE_NAMES, N_FEATURES, extract_features, extract_features_batch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX = REPO_ROOT / "artifacts" / "url_ann.onnx"
DEFAULT_PARAMS = REPO_ROOT / "artifacts" / "scaler_params.json"

TOP_K = 6
MEAN_BASELINE = 0.0  # standardized training mean


# ---------------------------------------------------------------------------
# Soft Computing: fuzzy risk membership mapper (torch-free by design)
# ---------------------------------------------------------------------------
#
# This layer lives here rather than in src/model.py so that importing it never
# drags PyTorch into the Streamlit runtime. src/model.py re-exports these names.

#: Tier boundaries from the specification.
FUZZY_BOUNDARIES = (0.25, 0.50, 0.80)
#: Half-width of each fuzzy transition band.
FUZZY_BANDWIDTH = 0.05
FUZZY_TIERS = ("Safe", "Guarded", "Suspicious", "Critical")
#: Representative centroid of each tier, used for defuzzification.
FUZZY_CENTROIDS = (0.125, 0.375, 0.650, 0.900)
TIER_COLORS = {"Safe": "#2ecc71", "Guarded": "#f1c40f", "Suspicious": "#e67e22", "Critical": "#e74c3c"}


def _ramp(p: np.ndarray, left: float, right: float) -> np.ndarray:
    """Linear 0 -> 1 ramp on [left, right], clipped outside."""
    if right <= left:
        return (p >= right).astype(np.float64)
    return np.clip((p - left) / (right - left), 0.0, 1.0)


def fuzzy_memberships(probabilities: np.ndarray | float) -> np.ndarray:
    """Return an ``(N, 4)`` matrix of tier memberships that sums to 1 per row.

    Columns follow :data:`FUZZY_TIERS` = Safe, Guarded, Suspicious, Critical.
    """
    p = np.atleast_1d(np.asarray(probabilities, dtype=np.float64)).clip(0.0, 1.0)
    b1, b2, b3 = FUZZY_BOUNDARIES
    w = FUZZY_BANDWIDTH

    safe = 1.0 - _ramp(p, b1 - w, b1 + w)
    guarded = np.minimum(_ramp(p, b1 - w, b1 + w), 1.0 - _ramp(p, b2 - w, b2 + w))
    suspicious = np.minimum(_ramp(p, b2 - w, b2 + w), 1.0 - _ramp(p, b3 - w, b3 + w))
    critical = _ramp(p, b3 - w, b3 + w)

    mu = np.stack([safe, guarded, suspicious, critical], axis=1)
    totals = mu.sum(axis=1, keepdims=True)
    totals = np.where(totals < 1e-12, 1.0, totals)
    return mu / totals


def defuzzified_risk_index(probabilities: np.ndarray | float) -> np.ndarray:
    """Centroid defuzzification: a single continuous risk index in [0, 1]."""
    return fuzzy_memberships(probabilities) @ np.asarray(FUZZY_CENTROIDS, dtype=np.float64)


def crisp_tier(probability: float) -> str:
    """Hard tier label using the specified crisp boundaries."""
    p = float(np.clip(probability, 0.0, 1.0))
    if p < FUZZY_BOUNDARIES[0]:
        return "Safe"
    if p < FUZZY_BOUNDARIES[1]:
        return "Guarded"
    if p < FUZZY_BOUNDARIES[2]:
        return "Suspicious"
    return "Critical"


@dataclass
class FuzzyRisk:
    """Human-readable fuzzy risk verdict for one URL."""

    probability: float
    tier: str
    memberships: dict[str, float]
    risk_index: float
    color: str

    def as_dict(self) -> dict:
        return {
            "probability": float(self.probability),
            "tier": self.tier,
            "memberships": {k: float(v) for k, v in self.memberships.items()},
            "risk_index": float(self.risk_index),
            "color": self.color,
        }


def fuzzy_risk(probability: float) -> FuzzyRisk:
    """Map a malicious-class probability onto the fuzzy risk tier layer."""
    mu = fuzzy_memberships(probability)[0]
    tier = crisp_tier(probability)
    return FuzzyRisk(
        probability=float(np.clip(probability, 0.0, 1.0)),
        tier=tier,
        memberships=dict(zip(FUZZY_TIERS, (float(v) for v in mu))),
        risk_index=float(defuzzified_risk_index(probability)[0]),
        color=TIER_COLORS[tier],
    )


def fuzzy_risk_batch(probabilities: np.ndarray) -> list[FuzzyRisk]:
    """Vectorised :func:`fuzzy_risk` over an array of probabilities."""
    return [fuzzy_risk(float(p)) for p in np.atleast_1d(probabilities)]



def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    z = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


@dataclass
class Attribution:
    """One occluded feature and its signed contribution."""

    feature: str
    index: int
    delta: float
    value: float
    direction: str  # "malicious" | "benign"


@dataclass
class ScanResult:
    """Full verdict for a single URL."""

    url: str
    probability: float
    is_malicious: bool
    threshold: float
    tier: str
    risk_index: float
    memberships: dict
    color: str
    toward_malicious: list[Attribution] = field(default_factory=list)
    toward_benign: list[Attribution] = field(default_factory=list)
    features: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def as_dict(self) -> dict:
        return {
            "url": self.url,
            "probability": self.probability,
            "is_malicious": self.is_malicious,
            "threshold": self.threshold,
            "tier": self.tier,
            "risk_index": self.risk_index,
            "memberships": self.memberships,
            "color": self.color,
            "latency_ms": self.latency_ms,
            "toward_malicious": [a.__dict__ for a in self.toward_malicious],
            "toward_benign": [a.__dict__ for a in self.toward_benign],
        }


class OnnxUrlScorer:
    """Torch-free scorer: standardize -> ONNX inference -> fuzzy risk + attribution."""

    def __init__(
        self,
        onnx_path: str | Path = DEFAULT_ONNX,
        params_path: str | Path = DEFAULT_PARAMS,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.params_path = Path(params_path)
        self.params = json.loads(self.params_path.read_text(encoding="utf-8"))

        self.feature_names: list[str] = list(self.params["feature_names"])
        self.threshold: float = float(self.params.get("optimal_threshold", 0.5))
        self.mean = np.asarray(self.params["mean"], dtype=np.float64)
        self.std = np.asarray(self.params["std"], dtype=np.float64)
        self.std = np.where(self.std < 1e-12, 1.0, self.std)

        if len(self.feature_names) != N_FEATURES:
            raise ValueError(f"expected {N_FEATURES} features, got {len(self.feature_names)}")

        self.session = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    # -- preprocessing ------------------------------------------------------

    def standardize(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply the persisted training mean/std (identical to the fitted scaler)."""
        return ((np.asarray(X_raw, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    # -- inference ----------------------------------------------------------

    def logits(self, X_std: np.ndarray) -> np.ndarray:
        X_std = np.atleast_2d(np.ascontiguousarray(X_std, dtype=np.float32))
        return np.asarray(self.session.run(None, {self.input_name: X_std})[0]).ravel()

    def probabilities(self, X_std: np.ndarray) -> np.ndarray:
        return sigmoid(self.logits(X_std))

    def probability_from_raw(self, X_raw: np.ndarray) -> np.ndarray:
        return self.probabilities(self.standardize(X_raw))

    # -- explainability -----------------------------------------------------

    def explain_vector(self, x_std: np.ndarray) -> tuple[list[Attribution], list[Attribution]]:
        """Single-feature occlusion against the standardized mean baseline.

        Performs exactly ONE batched ONNX pass over a ``(1 + 24, 24)`` matrix.
        """
        x_std = np.asarray(x_std, dtype=np.float32).reshape(1, N_FEATURES)

        perturbed = np.tile(x_std, (N_FEATURES, 1))
        perturbed[np.arange(N_FEATURES), np.arange(N_FEATURES)] = MEAN_BASELINE
        batch = np.vstack([x_std, perturbed])

        probs = self.probabilities(batch)
        p_full = float(probs[0])
        deltas = p_full - probs[1:]

        malicious, benign = [], []
        for idx in range(N_FEATURES):
            delta = float(deltas[idx])
            record = Attribution(
                feature=self.feature_names[idx],
                index=idx,
                delta=delta,
                value=float(x_std[0, idx]),
                direction="malicious" if delta >= 0 else "benign",
            )
            (malicious if delta >= 0 else benign).append(record)

        malicious.sort(key=lambda a: a.delta, reverse=True)
        benign.sort(key=lambda a: a.delta)
        return malicious[:TOP_K], benign[:TOP_K]

    # -- public scanning API ------------------------------------------------

    def scan(self, url: str, with_attribution: bool = True) -> ScanResult:
        """Score one URL end-to-end and attach the fuzzy risk verdict."""
        started = time.perf_counter()
        raw = np.asarray(list(extract_features(url).values()), dtype=np.float64)
        x_std = self.standardize(raw.reshape(1, -1))[0]
        probability = float(self.probabilities(x_std.reshape(1, -1))[0])

        toward_malicious: list[Attribution] = []
        toward_benign: list[Attribution] = []
        if with_attribution:
            toward_malicious, toward_benign = self.explain_vector(x_std)

        risk = fuzzy_risk(probability)
        latency_ms = (time.perf_counter() - started) * 1000.0

        return ScanResult(
            url=url,
            probability=probability,
            is_malicious=probability >= self.threshold,
            threshold=self.threshold,
            tier=risk.tier,
            risk_index=risk.risk_index,
            memberships=risk.memberships,
            color=risk.color,
            toward_malicious=toward_malicious,
            toward_benign=toward_benign,
            features=dict(zip(FEATURE_NAMES, (float(v) for v in raw))),
            latency_ms=latency_ms,
        )

    def scan_batch(self, urls: list[str]) -> np.ndarray:
        """Vectorised probabilities for a list of raw URLs (no attribution)."""
        if not len(urls):
            return np.zeros(0, dtype=np.float64)
        return self.probability_from_raw(extract_features_batch(list(urls)))


def self_latency_check(scorer: OnnxUrlScorer, url: str, repeats: int = 20) -> float:
    """Median end-to-end scan latency in ms (budget: < 15 ms with attribution)."""
    scorer.scan(url)  # warm up
    samples = sorted(scorer.scan(url).latency_ms for _ in range(repeats))
    return float(samples[len(samples) // 2])


__all__ = [
    "Attribution",
    "DEFAULT_ONNX",
    "DEFAULT_PARAMS",
    "MEAN_BASELINE",
    "OnnxUrlScorer",
    "ScanResult",
    "TOP_K",
    "self_latency_check",
    "sigmoid",
]
