"""Baselines, feature-group ablation, publication figures and metrics_report.json.

Everything here is measured on the untouched 15% TEST split. Decision thresholds
for every model are tuned on the VALIDATION split only, so no test information
ever influences a reported number.

Run:
    python -m src.evaluate [--data-path PATH] [--skip-ablation]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless figure rendering

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.dataset import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_PATH,
    DEFAULT_DATA_PATH,
    SAMPLE_SIZE,
    SEED,
    build_splits,
)
from src.features import FEATURE_GROUPS, FEATURE_NAMES, indices_without_group
from src.model import URLDetectorANN, UnregularizedANN
from src.train import export_onnx, predict_with_onnx, set_seed, train_ann, tune_threshold

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
LATENCY_SAMPLE = 500

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fp / (fp + tn)) if (fp + tn) else 0.0


def score_classifier(
    name: str,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    threshold: float,
    y_pred_fn=None,
    latency_ms: float = 0.0,
) -> dict:
    """Assemble the full metric dictionary for one model."""
    preds = (test_probs >= threshold).astype(int) if y_pred_fn is None else y_pred_fn()
    y_test = np.asarray(y_test).astype(int)
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, preds)), 6),
        "precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
        "recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_test, preds, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, test_probs)), 6),
        "pr_auc": round(float(average_precision_score(y_test, test_probs)), 6),
        "false_positive_rate": round(_fpr(y_test, preds), 6),
        "threshold": round(float(threshold), 6),
        "latency_ms_per_url": round(float(latency_ms), 6),
        "confusion_matrix": confusion_matrix(y_test, preds, labels=[0, 1]).tolist(),
    }


def measure_latency(predict_fn, X: np.ndarray, sample: int = LATENCY_SAMPLE) -> float:
    """Mean single-URL inference latency in milliseconds."""
    subset = X[:sample]
    predict_fn(subset[:8])  # warm up
    started = time.perf_counter()
    for row in subset:
        predict_fn(row.reshape(1, -1))
    return (time.perf_counter() - started) / len(subset) * 1000.0


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def run_sklearn_baselines(bundle, verbose: bool = True) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Logistic Regression and Random Forest, threshold tuned on validation."""
    results, prob_cache = [], {}
    specs = [
        ("LogisticRegression", LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)),
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=300, max_depth=None, min_samples_leaf=1,
                n_jobs=-1, random_state=SEED,
            ),
        ),
    ]

    for name, model in specs:
        started = time.perf_counter()
        model.fit(bundle.X_train, bundle.y_train.astype(int))
        val_probs = model.predict_proba(bundle.X_val)[:, 1]
        test_probs = model.predict_proba(bundle.X_test)[:, 1]
        threshold = tune_threshold(bundle.y_val.astype(int), val_probs)
        latency = measure_latency(lambda z: model.predict_proba(z)[:, 1], bundle.X_test)
        results.append(score_classifier(name, bundle.y_test, test_probs, threshold, latency_ms=latency))
        prob_cache[name] = test_probs
        if verbose:
            print(
                f"  {name:24s} F1 {results[-1]['f1_score']:.4f} | ROC-AUC {results[-1]['roc_auc']:.4f} | "
                f"({time.perf_counter() - started:.1f}s)"
            )
    return results, prob_cache


def run_ann_baselines(bundle, verbose: bool = True) -> tuple[list[dict], dict[str, np.ndarray], dict]:
    """URLDetectorANN (regularised) and UnregularizedANN ablation baseline."""
    import torch

    results, prob_cache, main_history = [], {}, {}

    for name, model_cls in (("URLDetectorANN", URLDetectorANN), ("UnregularizedANN", UnregularizedANN)):
        started = time.perf_counter()
        trained = train_ann(
            bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
            input_dim=len(FEATURE_NAMES), model_cls=model_cls, seed=SEED, verbose=False,
        )
        model = trained.model
        with torch.no_grad():
            val_probs = model.predict_proba(torch.from_numpy(bundle.X_val)).numpy()
            test_probs = model.predict_proba(torch.from_numpy(bundle.X_test)).numpy()

        threshold = tune_threshold(bundle.y_val.astype(int), val_probs)
        latency = measure_latency(
            lambda z: model.predict_proba(torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32))).numpy(),
            bundle.X_test,
        )
        results.append(score_classifier(name, bundle.y_test, test_probs, threshold, latency_ms=latency))
        prob_cache[name] = test_probs

        if name == "URLDetectorANN":
            main_history = trained.history
            onnx_path = export_onnx(model, FIGURES_DIR.parent.parent / "artifacts" / "_eval_parity.onnx")
            onnx_probs = predict_with_onnx(onnx_path, bundle.X_test)
            max_drift = float(np.max(np.abs(onnx_probs - test_probs)))
            results[-1]["onnx_max_abs_drift"] = round(max_drift, 9)
            onnx_path.unlink(missing_ok=True)
            if verbose:
                print(f"  PyTorch<->ONNX max |drift| on test split: {max_drift:.3e}")

        if verbose:
            print(
                f"  {name:24s} F1 {results[-1]['f1_score']:.4f} | ROC-AUC {results[-1]['roc_auc']:.4f} | "
                f"best epoch {trained.best_epoch} | ({time.perf_counter() - started:.1f}s)"
            )

    return results, prob_cache, main_history


# ---------------------------------------------------------------------------
# Feature-group ablation
# ---------------------------------------------------------------------------


def run_ablation(bundle, baseline_f1: float, baseline_roc: float, verbose: bool = True) -> list[dict]:
    """Retrain URLDetectorANN once per dropped feature group (4 runs)."""
    import torch

    rows = []
    for group in FEATURE_GROUPS:
        keep = indices_without_group(group)
        X_train = bundle.X_train[:, keep]
        X_val = bundle.X_val[:, keep]
        X_test = bundle.X_test[:, keep]

        started = time.perf_counter()
        trained = train_ann(X_train, bundle.y_train, X_val, bundle.y_val,
                            input_dim=len(keep), seed=SEED, verbose=False)
        with torch.no_grad():
            val_probs = trained.model.predict_proba(torch.from_numpy(X_val)).numpy()
            test_probs = trained.model.predict_proba(torch.from_numpy(X_test)).numpy()

        threshold = tune_threshold(bundle.y_val.astype(int), val_probs)
        preds = (test_probs >= threshold).astype(int)
        y_test = bundle.y_test.astype(int)
        f1 = float(f1_score(y_test, preds, zero_division=0))
        roc = float(roc_auc_score(y_test, test_probs))

        rows.append({
            "dropped_group": group,
            "features_dropped": FEATURE_GROUPS[group],
            "n_features_dropped": len(FEATURE_GROUPS[group]),
            "n_features_remaining": len(keep),
            "accuracy": round(float(accuracy_score(y_test, preds)), 6),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
            "f1_score": round(f1, 6),
            "roc_auc": round(roc, 6),
            "pr_auc": round(float(average_precision_score(y_test, test_probs)), 6),
            "false_positive_rate": round(_fpr(y_test, preds), 6),
            "threshold": round(float(threshold), 6),
            "delta_f1": round(f1 - baseline_f1, 6),
            "delta_roc_auc": round(roc - baseline_roc, 6),
            "best_epoch": int(trained.best_epoch),
            "train_seconds": round(trained.train_seconds, 2),
        })
        if verbose:
            print(
                f"  -{group:14s} F1 {f1:.4f} (dF1 {f1 - baseline_f1:+.4f}) | "
                f"ROC-AUC {roc:.4f} (dAUC {roc - baseline_roc:+.4f})"
            )
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def plot_training_curves(history: dict, path: Path) -> None:
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, history["train_loss"], label="Train loss", color="#2c7fb8", lw=2)
    axes[0].plot(epochs, history["val_loss"], label="Val loss", color="#d95f0e", lw=2, ls="--")
    axes[0].set_title("Loss (class-weighted BCE)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend()

    axes[1].plot(epochs, history["val_pr_auc"], label="Val PR-AUC", color="#238b45", lw=2)
    axes[1].plot(epochs, history["val_roc_auc"], label="Val ROC-AUC", color="#6a51a3", lw=2, ls="--")
    axes[1].set_title("Validation ranking quality (early-stopping metric = PR-AUC)")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("AUC"); axes[1].legend()

    axes[2].plot(epochs, history["lr"], color="#c51b8a", lw=2)
    axes[2].set_title("CosineAnnealingLR schedule")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Learning rate")

    fig.suptitle("URLDetectorANN training dynamics", fontsize=13, y=1.03)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_roc_pr(model_results: list[dict], prob_cache: dict, y_test: np.ndarray, path: Path) -> None:
    y_test = np.asarray(y_test).astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"URLDetectorANN": "#d62728", "UnregularizedANN": "#ff9896",
              "RandomForestClassifier": "#2ca02c", "LogisticRegression": "#1f77b4"}

    for res in model_results:
        name = res["model"]
        probs = prob_cache.get(name)
        if probs is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, probs)
        axes[0].plot(fpr, tpr, lw=2, color=colors.get(name, None),
                     label=f"{name} (AUC = {res['roc_auc']:.4f})")
        precision, recall, _ = precision_recall_curve(y_test, probs)
        axes[1].plot(recall, precision, lw=2, color=colors.get(name, None),
                     label=f"{name} (AP = {res['pr_auc']:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="Random chance")
    axes[0].set_title("ROC curves - test split"); axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate"); axes[0].legend(loc="lower right", fontsize=8)

    axes[1].axhline(float(y_test.mean()), color="grey", ls=":", lw=1, label="Prevalence baseline")
    axes[1].set_title("Precision-Recall curves - test split"); axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision"); axes[1].legend(loc="lower left", fontsize=8)

    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_confusion_matrix(ann_result: dict, y_test: np.ndarray, path: Path) -> None:
    y_test = np.asarray(y_test).astype(int)
    cm = np.asarray(ann_result["confusion_matrix"], dtype=int)
    norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Benign", "Malicious"], yticklabels=["Benign", "Malicious"])
    axes[0].set_title(f"URLDetectorANN - counts\n(threshold = {ann_result['threshold']:.3f})")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("Actual")

    sns.heatmap(norm, annot=True, fmt=".3f", cmap="OrRd", cbar=False, ax=axes[1], vmin=0, vmax=1,
                xticklabels=["Benign", "Malicious"], yticklabels=["Benign", "Malicious"])
    axes[1].set_title("URLDetectorANN - row-normalised rates")
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("Actual")

    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def _ablation_panel(ax, y: np.ndarray, values: list[float], groups: list[str],
                    metric: str, baseline: float) -> None:
    """One horizontal-bar panel with padded limits so labels never touch the axis."""
    colors = ["#c0392b" if v < 0 else "#27ae60" for v in values]
    ax.barh(y, values, color=colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([f"-{g}" for g in groups])
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel(rf"$\Delta$ {metric} vs. full 24-feature ANN")
    ax.set_title(f"Feature-group impact on {metric} (full model = {baseline:.4f})")

    # 28% headroom on the negative side keeps the bar-end text clear of the
    # y-axis tick labels, and a small positive stub gives the value labels room.
    low = min(values + [0.0])
    high = max(values + [0.0])
    span = max(abs(low), abs(high), 1e-6)
    left = low * 1.28 if low < 0 else -0.15 * span
    right = high * 1.28 if high > 0 else 0.45 * span
    ax.set_xlim(left, right)

    for row, value in zip(y, values):
        ax.text(value, row, f" {value:+.4f}", va="center",
                ha="left" if value >= 0 else "right", fontsize=9, clip_on=False)


def plot_ablation(ablation: list[dict], baseline_f1: float, baseline_roc: float, path: Path) -> None:
    order = sorted(ablation, key=lambda r: r["delta_f1"])
    groups = [r["dropped_group"] for r in order]
    d_f1 = [r["delta_f1"] for r in order]
    d_roc = [r["delta_roc_auc"] for r in order]
    y = np.arange(len(groups))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), constrained_layout=True)
    _ablation_panel(axes[0], y, d_f1, groups, "F1", baseline_f1)
    _ablation_panel(axes[1], y, d_roc, groups, "ROC-AUC", baseline_roc)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ANN vs baselines + ablation study.")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    bundle = build_splits(
        data_path=args.data_path, sample_size=args.sample_size, seed=args.seed,
        cache_path=Path(args.cache_path), use_cache=not args.no_cache,
    )

    print("[evaluate] running classical + ANN baselines on the untouched test split")
    sk_results, prob_cache = run_sklearn_baselines(bundle)
    ann_results, ann_probs, history = run_ann_baselines(bundle)

    model_results = ann_results + sk_results
    prob_cache.update(ann_probs)
    ann_main = next(r for r in model_results if r["model"] == "URLDetectorANN")
    baseline_f1, baseline_roc = ann_main["f1_score"], ann_main["roc_auc"]

    ablation: list[dict] = []
    if not args.skip_ablation:
        print("[evaluate] feature-group ablation (4 retrainings)")
        ablation = run_ablation(bundle, baseline_f1, baseline_roc)

    print("[evaluate] rendering figures")
    plot_training_curves(history, FIGURES_DIR / "training_curves.png")
    plot_roc_pr(model_results, prob_cache, bundle.y_test, FIGURES_DIR / "roc_pr_curves.png")
    plot_confusion_matrix(ann_main, bundle.y_test, FIGURES_DIR / "confusion_matrix.png")
    if ablation:
        plot_ablation(ablation, baseline_f1, baseline_roc, FIGURES_DIR / "ablation_study.png")

    # ONNX end-to-end latency is what the deployed app actually pays.
    from src.explain import OnnxUrlScorer, self_latency_check

    scorer = OnnxUrlScorer(artifacts / "url_ann.onnx", artifacts / "scaler_params.json")
    onnx_scan_latency = self_latency_check(scorer, "http://192.168.1.1:8080/wp-admin/login.php?u=a&p=b")
    onnx_probs = scorer.probability_from_raw(np.zeros((1, len(FEATURE_NAMES))))
    assert onnx_probs.shape == (1,)

    report = {
        "meta": {
            "task": "Binary URL classification (0 = benign, 1 = malicious)",
            "dataset": "Kaggle sid321axn/malicious-urls-dataset (malicious_phish.csv)",
            "raw_rows": 651191,
            "sample_size": int(len(bundle.y_train) + len(bundle.y_val) + len(bundle.y_test)),
            "split": {"train": int(len(bundle.y_train)), "val": int(len(bundle.y_val)),
                      "test": int(len(bundle.y_test))},
            "split_ratio": "70 / 15 / 15 stratified",
            "seed": args.seed,
            "test_positive_rate": round(float(np.mean(bundle.y_test)), 6),
            "pos_weight": round(float(bundle.pos_weight), 6),
            "threshold_tuning_split": "validation (F1-maximising grid search)",
            "scaler_fit_split": "train only",
            "n_features": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "python": platform.python_version(),
            "onnx_end_to_end_latency_ms_per_url": round(onnx_scan_latency, 4),
            "latency_budget_ms_per_url": 15.0,
        },
        "models": model_results,
        "ablation": ablation,
        "figures": [
            "reports/figures/training_curves.png",
            "reports/figures/roc_pr_curves.png",
            "reports/figures/confusion_matrix.png",
            "reports/figures/ablation_study.png",
        ],
    }

    out = artifacts / "metrics_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[evaluate] wrote {out}")

    print("\n=== Test-split summary ===")
    print(f"{'model':24s} {'acc':>7s} {'prec':>7s} {'rec':>7s} {'F1':>7s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'FPR':>7s} {'ms/url':>8s}")
    for res in sorted(model_results, key=lambda r: -r["f1_score"]):
        print(f"{res['model']:24s} {res['accuracy']:7.4f} {res['precision']:7.4f} {res['recall']:7.4f} "
              f"{res['f1_score']:7.4f} {res['roc_auc']:8.4f} {res['pr_auc']:8.4f} "
              f"{res['false_positive_rate']:7.4f} {res['latency_ms_per_url']:8.4f}")
    if ablation:
        print("\n=== Ablation (drop one feature group) ===")
        for row in sorted(ablation, key=lambda r: r["delta_f1"]):
            print(f"  -{row['dropped_group']:14s} F1 {row['f1_score']:.4f} ({row['delta_f1']:+.4f})  "
                  f"ROC-AUC {row['roc_auc']:.4f} ({row['delta_roc_auc']:+.4f})")
    print(f"\n[evaluate] ONNX end-to-end scan latency: {onnx_scan_latency:.3f} ms/URL (budget 15 ms)")


if __name__ == "__main__":
    main()
