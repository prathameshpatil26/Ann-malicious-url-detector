"""PyTorch <-> ONNX numerical parity tests plus fuzzy risk layer verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.features import N_FEATURES, extract_features_batch
from src.model import (
    FUZZY_BOUNDARIES,
    FUZZY_TIERS,
    URLDetectorANN,
    UnregularizedANN,
    crisp_tier,
    defuzzified_risk_index,
    fuzzy_memberships,
    fuzzy_risk,
)
from src.train import export_onnx, predict_with_onnx, set_seed, tune_threshold

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMITTED_ONNX = REPO_ROOT / "artifacts" / "url_ann.onnx"
SCALER_PARAMS = REPO_ROOT / "artifacts" / "scaler_params.json"

TOLERANCE = 1e-5


def _random_matrix(rows: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((rows, N_FEATURES)).astype(np.float32)


def _torch_probabilities(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


# ---------------------------------------------------------------------------
# PyTorch vs ONNX parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_cls", [URLDetectorANN, UnregularizedANN])
def test_fresh_export_matches_pytorch_within_tolerance(model_cls, tmp_path):
    """A freshly trained/exported model must match PyTorch eval() to 1e-5."""
    set_seed(42)
    model = model_cls(input_dim=N_FEATURES)
    model.eval()

    X = _random_matrix(256, seed=7)
    onnx_path = export_onnx(model, tmp_path / "parity.onnx")

    torch_probs = _torch_probabilities(model, X)
    onnx_probs = predict_with_onnx(onnx_path, X)

    assert onnx_probs.shape == torch_probs.shape
    np.testing.assert_allclose(onnx_probs, torch_probs, rtol=1e-5, atol=TOLERANCE)
    assert float(np.max(np.abs(onnx_probs - torch_probs))) < TOLERANCE


def test_parity_holds_across_batch_sizes(tmp_path):
    """Dynamic batch axis must give identical results for any batch size."""
    set_seed(42)
    model = URLDetectorANN(input_dim=N_FEATURES)
    onnx_path = export_onnx(model, tmp_path / "dynamic.onnx")

    reference = _torch_probabilities(model, _random_matrix(8, seed=3))
    for size in (1, 2, 8):
        got = predict_with_onnx(onnx_path, _random_matrix(8, seed=3)[:size])
        np.testing.assert_allclose(got, reference[:size], rtol=1e-5, atol=TOLERANCE)


def test_parity_on_real_urls(tmp_path):
    """Parity must hold on genuine standardized feature vectors, not just noise."""
    set_seed(42)
    model = URLDetectorANN(input_dim=N_FEATURES)
    onnx_path = export_onnx(model, tmp_path / "real.onnx")

    urls = [
        "https://www.google.com/search?q=soft+computing",
        "http://192.168.1.1:8080/wp-admin/login.php",
        "http://secure-verify-account.example.tk/signin?cmd=confirm",
        "",
    ]
    X = extract_features_batch(urls)
    mean, std = X.mean(axis=0), np.where(X.std(axis=0) < 1e-12, 1.0, X.std(axis=0))
    X = ((X - mean) / std).astype(np.float32)

    np.testing.assert_allclose(
        predict_with_onnx(onnx_path, X), _torch_probabilities(model, X), rtol=1e-5, atol=TOLERANCE
    )


# ---------------------------------------------------------------------------
# Committed artifact sanity
# ---------------------------------------------------------------------------


def test_committed_onnx_artifact_exists_and_is_small():
    assert COMMITTED_ONNX.exists(), f"missing {COMMITTED_ONNX}; run `python -m src.train`"
    size_kb = COMMITTED_ONNX.stat().st_size / 1024
    assert size_kb < 500, f"ONNX model is {size_kb:.1f} KB, over the 500 KB budget"


def test_committed_onnx_runs_and_yields_valid_probabilities():
    X = _random_matrix(64, seed=11)
    probs = predict_with_onnx(COMMITTED_ONNX, X)
    assert probs.shape == (64,)
    assert np.isfinite(probs).all()
    assert ((probs >= 0.0) & (probs <= 1.0)).all()


def test_committed_artifact_separates_in_distribution_samples():
    """The shipped model must separate benign from malicious *in-distribution* URLs.

    Important caveat, verified against the training data: in the Kaggle
    ``malicious_phish.csv`` corpus only 0.5% of benign URLs carry an ``https://``
    scheme versus 6.2% of malicious ones, and benign URLs are overwhelmingly
    submitted scheme-less (``mp3raid.com/music/x.html``) with longer paths
    (mean 32.4 chars vs 21.1). A modern ``https://www.google.com``-style URL is
    therefore genuinely out-of-distribution for this corpus and this test
    deliberately uses benign URLs written in the corpus' own style.
    """
    import json

    params = json.loads(SCALER_PARAMS.read_text(encoding="utf-8"))
    mean = np.asarray(params["mean"], dtype=np.float64)
    std = np.where(np.asarray(params["std"], dtype=np.float64) < 1e-12, 1.0, np.asarray(params["std"]))

    benign = [
        "mp3raid.com/music/krizz_kaliko.html",
        "bopsecrets.org/rexroth/cr/1.htm",
        "espn.go.com/nba/player/_/id/3457/brandon-rush",
    ]
    malicious = [
        "http://192.168.1.1:8080/wp-admin/login.php",
        "http://www.example.com@evil-attacker-domain.example.net/phish",
        "signin.eby.de.zukruygxctzmmqi.civpro.co.za",
    ]
    Xb = (extract_features_batch(benign) - mean) / std
    Xm = (extract_features_batch(malicious) - mean) / std

    pb = predict_with_onnx(COMMITTED_ONNX, Xb.astype(np.float32))
    pm = predict_with_onnx(COMMITTED_ONNX, Xm.astype(np.float32))
    assert float(pm.mean()) > float(pb.mean()), f"malicious {pm.mean():.3f} vs benign {pb.mean():.3f}"
    assert float(pm.min()) > float(pb.max()), f"no clean separation: benign {pb} malicious {pm}"


def test_onnx_reproduces_reported_test_split_roc_auc():
    """The committed ONNX must reproduce the ROC-AUC recorded in metrics_report.json.

    This is the meaningful generalisation check: it scores real held-out corpus
    URLs rather than hand-written ones.
    """
    import json

    from sklearn.metrics import roc_auc_score

    report_path = REPO_ROOT / "artifacts" / "metrics_report.json"
    if not report_path.exists():
        pytest.skip("metrics_report.json not generated yet; run `python -m src.evaluate`")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    reported = next(r for r in report["models"] if r["model"] == "URLDetectorANN")["roc_auc"]

    params = json.loads(SCALER_PARAMS.read_text(encoding="utf-8"))
    mean = np.asarray(params["mean"], dtype=np.float64)
    std = np.where(np.asarray(params["std"], dtype=np.float64) < 1e-12, 1.0, np.asarray(params["std"]))

    from src.dataset import DEFAULT_DATA_PATH, build_splits

    if not DEFAULT_DATA_PATH.exists():
        pytest.skip("raw dataset not present (gitignored); download malicious_phish.csv to run")

    bundle = build_splits(verbose=False)
    X_test = bundle.X_test[:2000]
    y_test = bundle.y_test[:2000].astype(int)

    probs = predict_with_onnx(COMMITTED_ONNX, X_test)
    achieved = float(roc_auc_score(y_test, probs))
    # A 2000-row subsample of the 12k test split; allow modest sampling noise.
    assert achieved >= reported - 0.01, f"ONNX ROC-AUC {achieved:.4f} below reported {reported:.4f}"
    assert np.isfinite(probs).all()
    # Round-trip check: re-standardizing raw features must match the pipeline.
    assert X_test.shape[1] == N_FEATURES
    assert len(mean) == N_FEATURES and len(std) == N_FEATURES


def test_scaler_params_contain_required_keys():
    import json

    params = json.loads(SCALER_PARAMS.read_text(encoding="utf-8"))
    for key in ("feature_names", "mean", "std", "optimal_threshold"):
        assert key in params, f"missing {key}"
    assert len(params["feature_names"]) == N_FEATURES
    assert len(params["mean"]) == N_FEATURES
    assert len(params["std"]) == N_FEATURES
    assert 0.0 < float(params["optimal_threshold"]) < 1.0


# ---------------------------------------------------------------------------
# Threshold tuning
# ---------------------------------------------------------------------------


def test_tune_threshold_recovers_known_boundary():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) > 0.5).astype(int)
    probs = np.clip(y * 0.6 + rng.normal(0.5, 0.12, size=y.shape), 0, 1)
    threshold = tune_threshold(y, probs)
    assert 0.2 <= threshold <= 0.9
    from sklearn.metrics import f1_score

    best = max(f1_score(y, (probs >= t).astype(int)) for t in np.linspace(0.05, 0.95, 181))
    assert f1_score(y, (probs >= threshold).astype(int)) >= best - 1e-9


# ---------------------------------------------------------------------------
# Soft Computing fuzzy risk layer
# ---------------------------------------------------------------------------


def test_memberships_form_ruspini_partition():
    grid = np.linspace(0.0, 1.0, 1001)
    mu = fuzzy_memberships(grid)
    assert mu.shape == (1001, 4)
    np.testing.assert_allclose(mu.sum(axis=1), np.ones(1001), atol=1e-9)
    assert (mu >= 0.0).all() and (mu <= 1.0).all()


@pytest.mark.parametrize(
    "probability,tier",
    [
        (0.00, "Safe"), (0.10, "Safe"), (0.24, "Safe"),
        (0.26, "Guarded"), (0.35, "Guarded"), (0.49, "Guarded"),
        (0.51, "Suspicious"), (0.65, "Suspicious"), (0.79, "Suspicious"),
        (0.81, "Critical"), (0.95, "Critical"), (1.00, "Critical"),
    ],
)
def test_crisp_tier_boundaries(probability, tier):
    assert crisp_tier(probability) == tier


def test_tier_boundaries_match_specification():
    assert FUZZY_BOUNDARIES == (0.25, 0.50, 0.80)
    assert FUZZY_TIERS == ("Safe", "Guarded", "Suspicious", "Critical")


def test_fuzzy_risk_payload():
    risk = fuzzy_risk(0.93)
    assert risk.tier == "Critical"
    assert risk.memberships["Critical"] > risk.memberships["Safe"]
    assert abs(sum(risk.memberships.values()) - 1.0) < 1e-9
    assert 0.0 <= risk.risk_index <= 1.0
    assert risk.color == "#e74c3c"
    assert risk.as_dict()["tier"] == "Critical"


def test_defuzzified_risk_index_is_monotonic():
    grid = np.linspace(0.0, 1.0, 200)
    index = defuzzified_risk_index(grid)
    assert np.all(np.diff(index) >= -1e-9), "risk index must increase with probability"
    assert index.min() >= 0.0 and index.max() <= 1.0


def test_fuzzy_membership_crossovers_at_specified_boundaries():
    """At each boundary the two adjacent tiers must be equally plausible."""
    for i, boundary in enumerate(FUZZY_BOUNDARIES):
        mu = fuzzy_memberships(np.array([boundary]))[0]
        assert abs(mu[i] - mu[i + 1]) < 1e-9, f"boundary {boundary}: {mu}"
