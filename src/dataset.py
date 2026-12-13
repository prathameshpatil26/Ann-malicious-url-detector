"""Leakage-safe dataset loading, cleaning, stratified splitting and scaling.

The pipeline order is deliberate and must not be rearranged:

    load -> clean/dedup -> label map -> stratified subsample -> extract features
         -> stratified 70/15/15 split -> fit StandardScaler on TRAIN ONLY

Deduplicating *before* splitting is what prevents the same URL string from
appearing in both train and test, and fitting the scaler on ``X_train`` alone is
what prevents validation/test statistics from leaking into preprocessing.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_NAMES, N_FEATURES, extract_features_batch

SEED = 42
SAMPLE_SIZE = 80_000
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

LABEL_MAP = {"benign": 0, "phishing": 1, "defacement": 1, "malware": 1}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "raw" / "malicious_phish.csv"
DEFAULT_CACHE_PATH = REPO_ROOT / "data" / "cache" / "features.npz"
DEFAULT_ARTIFACTS = REPO_ROOT / "artifacts"


@dataclass
class SplitBundle:
    """Standardised train/val/test matrices plus the raw URLs and labels."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    urls_train: np.ndarray
    urls_val: np.ndarray
    urls_test: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    feature_names: list[str]

    @property
    def pos_weight(self) -> float:
        """``neg/pos`` class ratio of the TRAIN split, for BCEWithLogitsLoss."""
        pos = float(self.y_train.sum())
        neg = float(len(self.y_train) - pos)
        return neg / pos if pos > 0 else 1.0


# ---------------------------------------------------------------------------
# Loading & cleaning
# ---------------------------------------------------------------------------


def load_raw_dataframe(data_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the raw ``url,type`` CSV."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Download the Kaggle dataset "
            f"'sid321axn/malicious-urls-dataset' and place malicious_phish.csv in data/raw/."
        )
    return pd.read_csv(path)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace/quotes, drop nulls, map labels and drop duplicate URLs."""
    out = df.copy()
    out.columns = [str(c).strip().lower() for c in out.columns]

    url_col = "url" if "url" in out.columns else out.columns[0]
    type_col = "type" if "type" in out.columns else out.columns[-1]

    out[url_col] = out[url_col].astype(str).str.strip().str.strip("'\"").str.strip()
    out[type_col] = out[type_col].astype(str).str.strip().str.strip("'\"").str.lower()

    out = out[[url_col, type_col]].rename(columns={url_col: "url", type_col: "type"})
    out = out.dropna()
    out = out[(out["url"] != "") & (out["url"].str.lower() != "nan")]
    out = out[out["type"].isin(LABEL_MAP)]

    # Deduplicate BEFORE any split to guarantee zero leakage.
    out = out.drop_duplicates(subset="url", keep="first")
    out["label"] = out["type"].map(LABEL_MAP).astype(np.int64)
    return out.reset_index(drop=True)


def stratified_subsample(df: pd.DataFrame, sample_size: int = SAMPLE_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Stratified subsample down to exactly ``sample_size`` rows on the binary label.

    Per-class quotas are allocated proportionally, with the rounding remainder
    assigned to the final class so the total is exact.
    """
    if len(df) <= sample_size:
        return df.reset_index(drop=True)

    counts = df["label"].value_counts().sort_index()
    total = int(counts.sum())
    parts: list[pd.DataFrame] = []
    allocated = 0
    labels = list(counts.items())

    for position, (label, count) in enumerate(labels):
        if position == len(labels) - 1:
            quota = sample_size - allocated
        else:
            quota = int(round(sample_size * count / total))
        quota = max(0, min(quota, int(count)))
        allocated += quota
        block = df[df["label"] == label]
        parts.append(block.sample(n=quota, random_state=seed))

    return pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature extraction (with an on-disk cache)
# ---------------------------------------------------------------------------


def compute_features(urls: list[str], cache_path: Path | None = None, use_cache: bool = True) -> np.ndarray:
    """Extract the (N, 24) matrix, caching to disk so repeated runs are instant."""
    if cache_path is not None and use_cache and Path(cache_path).exists():
        with np.load(cache_path, allow_pickle=False) as data:
            cached_urls = data["urls"]
            if cached_urls.shape[0] == len(urls) and cached_urls.tolist() == list(urls):
                return data["X"]

    X = extract_features_batch(urls)

    if cache_path is not None and use_cache:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Unicode (not object) dtype so the cache reloads with allow_pickle=False.
        np.savez_compressed(
            cache_path,
            X=X,
            urls=np.array(list(urls), dtype=np.str_),
            names=np.array(FEATURE_NAMES, dtype=np.str_),
        )
    return X


# ---------------------------------------------------------------------------
# Splitting & scaling
# ---------------------------------------------------------------------------


def split_and_scale(
    X: np.ndarray,
    y: np.ndarray,
    urls: np.ndarray,
    seed: int = SEED,
) -> SplitBundle:
    """Stratified 70/15/15 split; StandardScaler fitted on the train split only."""
    X_train, X_holdout, y_train, y_holdout, u_train, u_holdout = train_test_split(
        X, y, urls, test_size=(VAL_FRAC + TEST_FRAC), random_state=seed, stratify=y
    )
    relative_test = TEST_FRAC / (VAL_FRAC + TEST_FRAC)
    X_val, X_test, y_val, y_test, u_val, u_test = train_test_split(
        X_holdout, y_holdout, u_holdout, test_size=relative_test, random_state=seed, stratify=y_holdout
    )

    scaler = StandardScaler().fit(X_train)  # <-- train split ONLY
    return SplitBundle(
        X_train=scaler.transform(X_train).astype(np.float32),
        X_val=scaler.transform(X_val).astype(np.float32),
        X_test=scaler.transform(X_test).astype(np.float32),
        y_train=y_train.astype(np.float32),
        y_val=y_val.astype(np.float32),
        y_test=y_test.astype(np.float32),
        urls_train=u_train,
        urls_val=u_val,
        urls_test=u_test,
        mean=scaler.mean_.astype(np.float64),
        std=scaler.scale_.astype(np.float64),
        feature_names=list(FEATURE_NAMES),
    )


# ---------------------------------------------------------------------------
# Scaler parameter persistence
# ---------------------------------------------------------------------------


def save_scaler_params(
    bundle: SplitBundle,
    path: str | Path = DEFAULT_ARTIFACTS / "scaler_params.json",
    optimal_threshold: float | None = None,
    extra: dict | None = None,
) -> Path:
    """Write mean / std / feature_names (+ threshold) for the torch-free app."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict = {
        "feature_names": bundle.feature_names,
        "n_features": N_FEATURES,
        "mean": [float(v) for v in bundle.mean],
        "std": [float(v) for v in bundle.std],
        "seed": SEED,
        "train_size": int(len(bundle.y_train)),
        "val_size": int(len(bundle.y_val)),
        "test_size": int(len(bundle.y_test)),
    }
    if optimal_threshold is not None:
        payload["optimal_threshold"] = float(optimal_threshold)
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_scaler_params(path: str | Path = DEFAULT_ARTIFACTS / "scaler_params.json") -> dict:
    """Load the persisted scaler parameters (used by app.py without torch)."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def standardize(X_raw: np.ndarray, params: dict) -> np.ndarray:
    """Apply persisted mean/std — the torch-free equivalent of the fitted scaler."""
    mean = np.asarray(params["mean"], dtype=np.float64)
    std = np.asarray(params["std"], dtype=np.float64)
    std = np.where(std < 1e-12, 1.0, std)
    return ((np.asarray(X_raw, dtype=np.float64) - mean) / std).astype(np.float32)


# ---------------------------------------------------------------------------
# End-to-end builder
# ---------------------------------------------------------------------------


def build_splits(
    data_path: str | Path = DEFAULT_DATA_PATH,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SEED,
    cache_path: Path | None = DEFAULT_CACHE_PATH,
    use_cache: bool = True,
    verbose: bool = True,
) -> SplitBundle:
    """Run the full leakage-safe pipeline and return the standardised splits."""
    raw = load_raw_dataframe(data_path)
    if verbose:
        print(f"[dataset] loaded {len(raw):,} raw rows from {data_path}")

    cleaned = clean_dataframe(raw)
    if verbose:
        print(f"[dataset] after cleaning/dedup: {len(cleaned):,} rows")

    sampled = stratified_subsample(cleaned, sample_size=sample_size, seed=seed)
    if verbose:
        counts = sampled["label"].value_counts().to_dict()
        print(f"[dataset] stratified subsample: {len(sampled):,} rows | labels {counts}")

    urls = sampled["url"].to_numpy()
    y = sampled["label"].to_numpy()
    X = compute_features(list(urls), cache_path=cache_path, use_cache=use_cache)
    if verbose:
        print(f"[dataset] feature matrix {X.shape}, finite={bool(np.isfinite(X).all())}")

    bundle = split_and_scale(X, y, urls, seed=seed)
    if verbose:
        print(
            f"[dataset] split -> train {bundle.X_train.shape} / "
            f"val {bundle.X_val.shape} / test {bundle.X_test.shape} | "
            f"pos_weight={bundle.pos_weight:.4f}"
        )
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-safe train/val/test splits.")
    parser.add_argument("--data-path", default=str(DEFAULT_DATA_PATH), help="Path to malicious_phish.csv")
    parser.add_argument("--sample-size", type=int, default=SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument(
        "--out",
        default=str(DEFAULT_ARTIFACTS / "scaler_params.json"),
        help="Where to write mean/std/feature_names",
    )
    args = parser.parse_args()

    bundle = build_splits(
        data_path=args.data_path,
        sample_size=args.sample_size,
        seed=args.seed,
        cache_path=Path(args.cache_path),
        use_cache=not args.no_cache,
    )
    out = save_scaler_params(bundle, args.out)
    print(f"[dataset] wrote scaler parameters to {out}")


if __name__ == "__main__":
    main()
