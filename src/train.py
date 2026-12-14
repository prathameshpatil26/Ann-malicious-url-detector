"""ANN training loop with early stopping, threshold tuning and ONNX export.

Run:
    python -m src.train [--data-path PATH] [--epochs 40] [--batch-size 256]
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import (
    DEFAULT_ARTIFACTS,
    DEFAULT_CACHE_PATH,
    DEFAULT_DATA_PATH,
    SAMPLE_SIZE,
    SEED,
    SplitBundle,
    build_splits,
    save_scaler_params,
)
from src.model import N_FEATURES, URLDetectorANN

EPOCHS = 40
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 6


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainResult:
    """Everything evaluate.py needs to reproduce figures without retraining."""

    model: nn.Module
    best_epoch: int
    threshold: float
    history: dict = field(default_factory=dict)
    val_pr_auc: float = 0.0
    val_roc_auc: float = 0.0
    train_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Core training routine (reused by the ablation study)
# ---------------------------------------------------------------------------


def train_ann(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    input_dim: int = N_FEATURES,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = PATIENCE,
    seed: int = SEED,
    model_cls: type[nn.Module] = URLDetectorANN,
    verbose: bool = True,
) -> TrainResult:
    """Train with class-weighted BCEWithLogitsLoss + early stopping on val PR-AUC."""
    set_seed(seed)

    if model_cls is URLDetectorANN:
        model = URLDetectorANN(input_dim=input_dim)
    else:
        model = model_cls(input_dim=input_dim)

    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    pos_weight_value = neg / pos if pos > 0 else 1.0
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    X_val_t = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32))
    y_val_np = np.asarray(y_val, dtype=np.float32)

    history = {
        "epoch": [], "train_loss": [], "val_loss": [],
        "val_pr_auc": [], "val_roc_auc": [], "lr": [],
    }
    best_pr_auc = -1.0
    best_state = None
    best_epoch = 0
    stalls = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running, batches = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            batches += 1
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            # Same criterion as the training loss (class-weighted BCEWithLogitsLoss),
            # so train_loss and val_loss are directly comparable. Dropout and
            # BatchNorm are in eval() mode here, which is why the validation curve
            # sits above the training curve rather than below it.
            val_loss = float(criterion(val_logits, torch.from_numpy(y_val_np)))
            val_probs = torch.sigmoid(val_logits).numpy()

        val_pr = float(average_precision_score(y_val_np, val_probs))
        val_roc = float(roc_auc_score(y_val_np, val_probs))
        current_lr = float(optimizer.param_groups[0]["lr"])

        history["epoch"].append(epoch)
        history["train_loss"].append(running / max(batches, 1))
        history["val_loss"].append(val_loss)
        history["val_pr_auc"].append(val_pr)
        history["val_roc_auc"].append(val_roc)
        history["lr"].append(current_lr)

        if verbose:
            print(
                f"  epoch {epoch:03d}/{epochs} | loss {running / max(batches, 1):.4f} | "
                f"val_loss {val_loss:.4f} | val_PR-AUC {val_pr:.4f} | val_ROC-AUC {val_roc:.4f}"
            )

        if val_pr > best_pr_auc + 1e-5:
            best_pr_auc = val_pr
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stalls = 0
        else:
            stalls += 1
            if stalls >= patience:
                if verbose:
                    print(f"  early stopping at epoch {epoch} (best epoch {best_epoch}, PR-AUC {best_pr_auc:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).numpy()

    threshold = tune_threshold(y_val_np, val_probs)
    elapsed = time.perf_counter() - started

    return TrainResult(
        model=model,
        best_epoch=best_epoch,
        threshold=float(threshold),
        history=history,
        val_pr_auc=float(average_precision_score(y_val_np, val_probs)),
        val_roc_auc=float(roc_auc_score(y_val_np, val_probs)),
        train_seconds=elapsed,
    )


def tune_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Grid-search the decision threshold on the VALIDATION split to maximise F1."""
    grid = np.linspace(0.05, 0.95, 181)
    best_threshold, best_f1 = 0.5, -1.0
    for candidate in grid:
        preds = (probabilities >= candidate).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1, best_threshold = score, float(candidate)
    return best_threshold


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------


def export_onnx(
    model: nn.Module,
    path: str | Path,
    input_dim: int = N_FEATURES,
    opset: int = 17,
) -> Path:
    """Export eval-mode weights to ONNX with a dynamic batch axis (opset 17)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()

    dummy = torch.zeros(1, input_dim, dtype=torch.float32)
    kwargs = dict(
        input_names=["features"],
        output_names=["logit"],
        dynamic_axes={"features": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=opset,
    )
    # Newer torch releases expose a `dynamo` flag; keep the stable TorchScript
    # exporter so BatchNorm folds predictably and opset 17 is honoured.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, (dummy,), str(path), **kwargs)

    import onnx

    onnx.checker.check_model(onnx.load(str(path)))
    return path


def predict_with_onnx(onnx_path: str | Path, X: np.ndarray) -> np.ndarray:
    """Probability of the malicious class via onnxruntime (no torch required)."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits = session.run(["logit"], {"features": np.ascontiguousarray(X, dtype=np.float32)})[0]
    return 1.0 / (1.0 + np.exp(-np.asarray(logits).ravel()))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the URL ANN and export ONNX.")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH))
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--artifacts-dir", default=str(DEFAULT_ARTIFACTS))
    args = parser.parse_args()

    artifacts = Path(args.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    bundle: SplitBundle = build_splits(
        data_path=args.data_path,
        sample_size=args.sample_size,
        seed=args.seed,
        cache_path=Path(args.cache_path),
        use_cache=not args.no_cache,
    )

    print(f"[train] pos_weight={bundle.pos_weight:.4f} | epochs<={args.epochs} patience={args.patience}")
    result = train_ann(
        bundle.X_train, bundle.y_train, bundle.X_val, bundle.y_val,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience, seed=args.seed,
    )
    print(
        f"[train] best epoch {result.best_epoch} | val PR-AUC {result.val_pr_auc:.4f} | "
        f"val ROC-AUC {result.val_roc_auc:.4f} | threshold {result.threshold:.4f} | "
        f"{result.train_seconds:.1f}s"
    )

    onnx_path = export_onnx(result.model, artifacts / "url_ann.onnx")
    size_kb = onnx_path.stat().st_size / 1024
    print(f"[train] exported {onnx_path} ({size_kb:.1f} KB)")
    if size_kb >= 500:
        raise SystemExit(f"ONNX model is {size_kb:.1f} KB, exceeding the 500 KB budget")

    save_scaler_params(
        bundle,
        artifacts / "scaler_params.json",
        optimal_threshold=result.threshold,
        extra={
            "model": {
                "architecture": "24 -> 128 -> 64 -> 32 -> 1",
                "activation": "GELU",
                "normalisation": "BatchNorm1d",
                "dropout": [0.3, 0.2],
                "optimizer": "AdamW",
                "learning_rate": args.lr,
                "weight_decay": args.weight_decay,
                "scheduler": "CosineAnnealingLR",
                "loss": "BCEWithLogitsLoss(pos_weight)",
                "pos_weight": float(bundle.pos_weight),
                "batch_size": args.batch_size,
                "max_epochs": args.epochs,
                "early_stopping_patience": args.patience,
                "early_stopping_metric": "val_pr_auc",
                "best_epoch": int(result.best_epoch),
                "onnx_opset": 17,
                "onnx_size_kb": round(size_kb, 2),
            },
            "validation": {
                "pr_auc": round(result.val_pr_auc, 6),
                "roc_auc": round(result.val_roc_auc, 6),
                "threshold_metric": "f1",
            },
        },
    )
    print(f"[train] wrote {artifacts / 'scaler_params.json'}")

    (artifacts / "training_history.json").write_text(
        json.dumps({"history": result.history, "best_epoch": result.best_epoch,
                    "threshold": result.threshold, "train_seconds": result.train_seconds}, indent=2),
        encoding="utf-8",
    )
    print(f"[train] wrote {artifacts / 'training_history.json'}")


if __name__ == "__main__":
    main()
