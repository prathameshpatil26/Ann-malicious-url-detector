# 🛡️ ANN-Based Detection of Malicious URLs using Feature Extraction

>An end-to-end **Artificial Neural Network** that classifies URLs as
> **Benign (0)** or **Malicious (1)** from **static lexical features only**, with a **Soft Computing fuzzy risk
> tier** layer and per-URL feature attribution.

[![CI](https://github.com/YOUR_USERNAME/ann-malicious-url-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_USERNAME/ann-malicious-url-detector/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![ONNX opset 17](https://img.shields.io/badge/ONNX-opset%2017-brightgreen)](https://onnx.ai/)
[![Model size](https://img.shields.io/badge/model-59.4%20KB-orange)](artifacts/url_ann.onnx)
[![Inference latency](https://img.shields.io/badge/latency-0.42%20ms%2FURL-success)](#benchmarks)
[![Tests](https://img.shields.io/badge/tests-79%20passed-blueviolet)](tests/)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Streamlit%20Cloud-red)](#live-demo)

**🔗 Live Demo:** `https://YOUR-USERNAME-ann-malicious-url-detector.streamlit.app/` *(replace after deploying — see [Deployment](#deployment))*

---

## 1. Problem Statement

Phishing, defacement and malware-distribution campaigns are overwhelmingly delivered through URLs. Every
production-grade detector that performs a **DNS lookup, WHOIS query or HTTP fetch** on a candidate URL inherits
three problems: hundreds of milliseconds of latency per URL, an outbound network request to attacker-controlled
infrastructure, and a hard dependency on live third-party services.

This project asks whether a compact ANN can reach production-usable detection quality using **nothing but the URL
string itself**. The answer, on the Kaggle *Malicious URLs Dataset*, is yes:

- **ROC-AUC 0.9872 / F1 0.9210** on an untouched 15% test split
- **0.42 ms per URL** end-to-end (extract → standardize → ONNX → fuzzy tier), against a 15 ms budget
- a **59.4 KB** ONNX model — roughly **125× faster** than the Random Forest baseline at comparable accuracy

### Non-negotiable constraints honoured here

| Constraint | How it is enforced | Verified by |
|---|---|---|
| **Zero network calls at inference** | Pure `urllib.parse` + offline `tldextract(suffix_list_urls=None)`; no DNS/WHOIS/HTTP | `tests/test_features.py::test_no_network_calls_are_made` monkeypatches `socket.socket`/`getaddrinfo` to raise |
| **Zero data leakage** | Dedup **before** splitting; `StandardScaler` fit on `X_train` only; threshold tuned on `X_val` only | `src/dataset.py` pipeline order; `src/train.py::tune_threshold` |
| **Lightweight deployment** | PyTorch → ONNX (opset 17, dynamic batch); `app.py` never imports `torch` | CI job step *"Verify runtime deps are torch-free"* + `requirements.txt` |
| **Academic rigor** | 2 classical baselines + unregularized ANN baseline + 4-run ablation + occlusion attribution + fuzzy tier | `src/evaluate.py`, `src/explain.py` |

---

## 2. Architecture

```
   raw URL string
        │
        ▼
┌───────────────────────────┐   pure lexical parsing, no I/O
│ src/features.py           │   urllib.parse + tldextract (offline PSL)
│ extract_features() → 24   │   ~0.012 ms/URL
└───────────────────────────┘
        │  x ∈ ℝ²⁴
        ▼
┌───────────────────────────┐   StandardScaler(mean, std) fitted on TRAIN ONLY
│ scaler_params.json        │   persisted as JSON so the app needs no sklearn/torch
└───────────────────────────┘
        │  z = (x − μ) / σ
        ▼
┌───────────────────────────┐   PyTorch MLP, exported to ONNX opset 17
│ URLDetectorANN            │   Linear(24,128) → BatchNorm1d → GELU → Dropout(0.3)
│ artifacts/url_ann.onnx    │   Linear(128,64) → BatchNorm1d → GELU → Dropout(0.2)
│ 59.4 KB                   │   Linear(64,32)  → GELU
└───────────────────────────┘   Linear(32,1)   → logit
        │  p = σ(logit)
        ├──────────────────────────────► verdict: p ≥ 0.695 (threshold tuned on VAL for max F1)
        ▼
┌───────────────────────────┐   Soft Computing layer — trapezoidal membership functions
│ Fuzzy Risk Mapper         │   Safe / Guarded / Suspicious / Critical
│ + centroid defuzzification│   Ruspini partition (μ sums to 1) → continuous risk index
└───────────────────────────┘
        │
        ▼
┌───────────────────────────┐   single-feature occlusion vs. standardized mean (0.0)
│ src/explain.py            │   ONE batched (1+24, 24) ONNX pass → Δpᵢ = p(x) − p(x⁽⁻ⁱ⁾)
│ top-6 attributions        │   Δp > 0 ⇒ pushed toward Malicious
└───────────────────────────┘
```

**Task:** binary classification — `benign → 0`, `{phishing, defacement, malware} → 1`.
**Dataset:** Kaggle [`sid321axn/malicious-urls-dataset`](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset),
651,191 URLs → 641,118 after cleaning/dedup → stratified subsample of **80,000** (seed `42`).
**Split:** 70/15/15 stratified = **56,000 train / 12,000 val / 12,000 test**; test positive rate 0.3323.

### Training configuration

| Hyperparameter | Value |
|---|---|
| Loss | `BCEWithLogitsLoss(pos_weight=2.0095)` — from the train class ratio |
| Optimizer | `AdamW(lr=1e-3, weight_decay=1e-4)` |
| Scheduler | `CosineAnnealingLR(T_max=epochs)` |
| Batch size | 256 |
| Max epochs | 40 (early stopping, patience **6**, metric = **validation PR-AUC**) |
| Best epoch | **38** |
| Threshold | **0.695**, grid-searched on `X_val` to maximise F1 |
| Seeds | 42 for Python, NumPy, PyTorch CPU+CUDA |
| Validation | PR-AUC **0.9806**, ROC-AUC **0.9880** |

---

## 3. Feature Engineering (24 static features)

All features are deterministic functions of the URL string. Ratios and entropies are guarded against
division by zero (empty string ⇒ `0.0`).

| Group | Features | n |
|---|---|---|
| **Lexical & Ratios** | `url_length`, `hostname_length`, `path_length`, `query_length`, `digit_count`, `digit_ratio`, `letter_ratio`, `special_char_ratio`, `uppercase_ratio` | 9 |
| **Structural & Domain** | `dot_count`, `hyphen_count`, `underscore_count`, `slash_count`, `subdomain_depth`, `query_param_count`, `uses_https`, `has_port` | 8 |
| **Information-Theoretic** | `url_shannon_entropy`, `hostname_shannon_entropy`, `path_shannon_entropy` | 3 |
| **Obfuscation & Security** | `has_ip_address`, `has_at_or_double_slash`, `suspicious_tld_flag`, `sensitive_keyword_count` | 4 |

**Edge-case rules implemented**

- **Missing scheme** — `www.example.com/login` is parsed with an internal `http://` prefix so the hostname is
  recovered; `uses_https` is recorded as `0.0`.
- **Obfuscated IPs** — `has_ip_address` fires on dotted IPv4, IPv6 literals, **hex** (`0xC0.0xA8.0x01.0x01`,
  `0xc0a80101`), **decimal** (`2130706433`) and **octal** (`0300.0250.0.01`) encodings, while *not* firing on
  look-alike hostnames such as `1.2.3.4.evil.test`.
- **`@` / `//` obfuscation** — the scheme separator is stripped first so `https://example.com/a` is not falsely
  flagged, but `http://trusted.com@evil.example.net/x` and `http://example.com//secure//login` are.
- **`sensitive_keyword_count`** — number of distinct keywords present from
  `login, verify, update, secure, bank, account, signin, confirm, paypal, wp-admin` (bounded `[0, 10]`).
- **`suspicious_tld_flag`** — membership in a curated list of ~50 TLDs used for throwaway phishing infrastructure
  (`tk`, `ml`, `ga`, `cf`, `gq`, `xyz`, `zip`, `mov`, `top`, `click`, …), matched against both the full public
  suffix and its last label.
- **Malformed input** — `None`, non-strings, empty/whitespace-only, binary garbage and 5,000-char inputs all
  return 24 finite floats and never raise.

---

## 4. Benchmarks

All numbers are on the **untouched 15% test split (12,000 URLs, 33.2% positive)**. Every model's decision
threshold was tuned on the **validation** split only. Source of truth: [`artifacts/metrics_report.json`](artifacts/metrics_report.json).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Threshold | ms/URL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **URLDetectorANN** *(this project)* | 0.9480 | 0.9297 | 0.9125 | **0.9210** | **0.9872** | 0.9802 | **0.0343** | 0.695 | **0.290** |
| UnregularizedANN *(no BatchNorm/Dropout)* | 0.9480 | 0.9215 | 0.9220 | 0.9218 | 0.9859 | 0.9784 | 0.0391 | 0.625 | 0.144 |
| RandomForestClassifier *(300 trees)* | **0.9533** | 0.9172 | **0.9446** | **0.9307** | **0.9880** | **0.9803** | 0.0424 | 0.410 | 36.280 |
| LogisticRegression *(C=1.0)* | 0.8623 | 0.7738 | 0.8272 | 0.7996 | 0.9275 | 0.8880 | 0.1203 | 0.315 | 0.069 |

**Reading these numbers honestly**

- The **ANN beats the unregularized ANN baseline** on every ranking metric (ROC-AUC +0.0013, PR-AUC +0.0018) and
  on FPR (0.0343 vs 0.0391), which is the metric that matters most for a URL filter — BatchNorm + Dropout buy
  better calibration, not just a better train loss.
- **Random Forest edges out the ANN** on F1 (+0.0097) and ROC-AUC (+0.0008) but costs **36.28 ms/URL vs 0.29 ms** —
  a **125× latency penalty** for a fraction of a point of F1. At batch scale, or inside a browser proxy, the ANN is
  the defensible engineering choice; this trade-off is the real result of the baseline comparison.
- **Logistic Regression is clearly weaker** (F1 0.80), confirming the decision boundary is non-linear and that the
  added MLP depth is earning its keep.
- **PyTorch ↔ ONNX parity:** max absolute drift on the full test split is **1.252 × 10⁻⁶**, inside the 1e-5 gate.

### Feature-group ablation study

`URLDetectorANN` was retrained four times, dropping one feature group per run. Δ is versus the full 24-feature model.

| Dropped group | n dropped | n remaining | F1 | ΔF1 | ROC-AUC | ΔROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **lexical** | 9 | 15 | 0.8572 | **−0.0638** | 0.9639 | **−0.0233** |
| **structural** | 8 | 16 | 0.8884 | −0.0326 | 0.9746 | −0.0126 |
| **entropy** | 3 | 21 | 0.9179 | −0.0031 | 0.9864 | −0.0008 |
| **obfuscation** | 4 | 20 | 0.9196 | −0.0014 | 0.9865 | −0.0007 |

**Conclusion:** every group contributes, and the ranking is strictly
`lexical > structural > entropy > obfuscation`. Length- and ratio-based lexical statistics carry the bulk of the
signal (removing them costs 6.4 F1 points); the three Shannon-entropy features and the four explicit
obfuscation flags are individually the *least* important — the network reconstructs most of their signal from the
lexical and structural groups. That is a genuine finding, not a defect: it says explicit obfuscation heuristics are
largely redundant once an ANN sees raw length/ratio statistics.

### Soft Computing fuzzy risk layer

Rather than hard `if/else` bins, the probability is mapped through **overlapping trapezoidal membership functions**
that form a proper **Ruspini partition** (μ sums to 1 for every p), with 0.5 crossovers exactly on the specified
boundaries. Centroid defuzzification then yields a continuous risk index for the gauge.

| Tier | Probability range | Centroid | Colour |
|---|---|---:|---|
| 🟢 **Safe** | 0.00 – 0.25 | 0.125 | `#2ecc71` |
| 🟡 **Guarded** | 0.25 – 0.50 | 0.375 | `#f1c40f` |
| 🟠 **Suspicious** | 0.50 – 0.80 | 0.650 | `#e67e22` |
| 🔴 **Critical** | 0.80 – 1.00 | 0.900 | `#e74c3c` |

Transition bandwidth is ±0.05 around each boundary, so a URL at `p = 0.50` is 50% Guarded / 50% Suspicious rather
than being arbitrarily assigned to one tier.

---

## 5. Explainability

`src/explain.py` performs **single-feature occlusion against the standardized mean baseline** using pure
NumPy + `onnxruntime` (no torch). Because inputs are standardized, the training mean is exactly `0.0`, so occluding
feature *i* means setting `z_i = 0`.

A `(1 + 24, 24)` matrix — the original vector plus 24 single-feature-occluded copies — is scored in **one batched
ONNX pass**, giving `Δpᵢ = p(x) − p(x⁽⁻ⁱ⁾)`. `Δp > 0` means feature *i* was pushing the verdict toward
**Malicious**; `Δp < 0` means toward **Benign**. The top 6 of each are returned.

**Measured end-to-end latency: 0.42 ms/URL median** including feature extraction, standardization, the 25-row
batched inference pass, fuzzy mapping and attribution — versus the 15 ms budget.

---

## 6. ⚠️ Known Limitation: distribution shift on modern HTTPS URLs

**This is important and is stated plainly rather than buried.** In the Kaggle corpus:

| Property | Benign URLs | Malicious URLs |
|---|---:|---:|
| Carry an `https://` scheme | **0.5%** | **6.2%** |
| Submitted **scheme-less** (`mp3raid.com/music/x.html`) | ~99.5% | ~93.8% |
| Mean `path_length` | 32.4 chars | 21.1 chars |
| Mean `query_length` | 7.8 chars | 19.6 chars |

The corpus' benign URLs are overwhelmingly **old-style, scheme-less, long-path web pages**, while its malicious URLs
more often carry an explicit scheme and a longer query string. The ANN learns this faithfully — which means a
modern `https://www.google.com`-style URL is genuinely **out-of-distribution**: it has a scheme (rare among benign
rows), a very short path, and no query string. The shipped model scores such URLs as *Critical*.

Consequences and how they are handled:

- The reported test-split metrics above are **valid** — they are measured on held-out rows drawn from the same
  distribution the model was trained on, with leakage-safe splitting and validation-only threshold tuning.
- `tests/test_inference.py::test_committed_artifact_separates_in_distribution_samples` therefore asserts separation
  on URLs written **in the corpus' own style**, and its docstring records this caveat explicitly.
- `tests/test_inference.py::test_onnx_reproduces_reported_test_split_roc_auc` is the meaningful generalisation
  check: it re-scores real held-out corpus URLs through the committed ONNX and asserts the ROC-AUC matches
  `metrics_report.json`.
- **Fixing this properly requires a different corpus** — one whose benign URLs are contemporary HTTPS traffic.
  Retraining on such data (or augmenting the benign class with scheme-prefixed URLs) is the single highest-value
  follow-up, and would require no code change: `python -m src.train --data-path <new.csv>`.

Do not deploy this model as a general-purpose browser filter without addressing the above.

---

## 7. Repository Layout

```text
ann-malicious-url-detector/
├── .github/workflows/ci.yml       # pytest on 3.11 + 3.12, torch-free-dep & artifact gates
├── data/
│   ├── raw/                       # gitignored — put malicious_phish.csv here
│   └── sample_urls.csv            # 50 URLs (25 corpus-style benign + 25 synthetic malicious)
├── src/
│   ├── features.py                # 24 deterministic extractors + batch helper
│   ├── dataset.py                 # clean → dedup → stratified subsample → split → scale
│   ├── model.py                   # URLDetectorANN, UnregularizedANN (+ fuzzy re-exports)
│   ├── train.py                   # training loop, early stopping, threshold tuning, ONNX export
│   ├── evaluate.py                # baselines, 4-run ablation, figures, metrics_report.json
│   └── explain.py                 # ONNX occlusion attribution + fuzzy risk mapper (torch-free)
├── artifacts/
│   ├── url_ann.onnx               # 59.4 KB, opset 17, dynamic batch axis
│   ├── scaler_params.json         # mean, std, feature_names, optimal_threshold, model config
│   ├── metrics_report.json        # ANN vs baselines + ablation + meta
│   └── training_history.json      # per-epoch loss / PR-AUC / ROC-AUC / LR
├── reports/figures/
│   ├── training_curves.png        # train vs val loss, val PR-AUC/ROC-AUC, LR schedule
│   ├── roc_pr_curves.png          # all four models
│   ├── confusion_matrix.png       # counts + row-normalised
│   └── ablation_study.png         # ΔF1 and ΔROC-AUC per dropped group
├── tests/
│   ├── test_features.py           # 52 edge-case tests
│   └── test_inference.py          # PyTorch↔ONNX parity, fuzzy layer, artifact gates
├── app.py                         # Streamlit demo (3 tabs, no torch)
├── conftest.py                    # makes `src.*` importable under pytest
├── requirements.txt               # runtime ONLY — torch-free by design
├── requirements-train.txt         # adds torch, scikit-learn, matplotlib, seaborn, pytest, onnx
├── .gitignore
└── README.md
```

---

## 8. Local Setup

```bash
git clone https://github.com/YOUR_USERNAME/ann-malicious-url-detector.git
cd ann-malicious-url-detector
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements-train.txt
```

Place the dataset at `data/raw/malicious_phish.csv`
(from [Kaggle](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset)). The raw CSV is **not**
redistributed here and is gitignored.

```bash
# 1. Build leakage-safe splits + scaler params
python -m src.dataset

# 2. Train the ANN, tune the threshold, export ONNX      (~1 min on CPU)
python -m src.train

# 3. Baselines + 4-run ablation + figures + metrics_report.json
python -m src.evaluate

# 4. Tests
python -m pytest -q

# 5. Launch the demo
streamlit run app.py
```

The **committed artifacts already contain a fully trained model**, so steps 1–3 are only needed to reproduce or
retrain. To run the app alone, install just the torch-free runtime set:

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 9. Streamlit Demo

| Tab | Contents |
|---|---|
| **🔍 Live URL Scanner** | URL input, four one-click presets (Benign, Phishing-style, IP-based, Obfuscated), colour-coded verdict badge with probability/threshold/latency, **Plotly fuzzy risk gauge** with a needle at `p` over the four tier bands, fuzzy membership bar chart, side-by-side **top-6 attribution charts** (toward Malicious / toward Benign), and an expandable table of all 24 extracted features |
| **📄 Batch CSV Scanner** | CSV upload (or bundled 50-URL demo file), capped at **500 rows**, **vectorised** ONNX inference, summary metrics (wall-clock and per-URL latency, count flagged), results preview, fuzzy-tier distribution chart, **download scored CSV** |
| **📊 Model & Ablation Benchmarks** | Meta metrics, the four-model comparison table, the ablation table with a red-yellow-green gradient on ΔF1/ΔROC-AUC, and all four figures rendered from `reports/figures/` |

`app.py` imports only `streamlit`, `onnxruntime`, `numpy`, `pandas`, `tldextract` and `plotly` — **never `torch`** —
so it fits Streamlit Community Cloud's ~1 GB RAM limit. CI asserts this on every push.

**Verified behaviour of the bundled demo file.** The 50 URLs in `data/sample_urls.csv` score
**ROC-AUC 1.0000**, with **25/25** synthetic malicious URLs correctly flagged and **23/25** benign URLs correctly
cleared at threshold 0.695 (batch wall clock 9.0 ms, 0.180 ms/URL). Its benign rows are real URLs drawn from the
training corpus and are deliberately **scheme-less with long paths** — that is how benign traffic appears in this
dataset, and it is the honest way to demo the shipped model. The two benign false positives are URLs containing
brand keywords (e.g. `privatbank.ua/.../ekvajring-skb/gtm.start`, where `sensitive_keyword_count` fires on `bank`).
See [section 6](#6-️-known-limitation-distribution-shift-on-modern-https-urls) before using modern `https://` URLs.

---

## 10. Deployment

1. Push this repository to GitHub.
2. Go to [`share.streamlit.io`](https://share.streamlit.io) → **New app**.
3. Set **Repository**, **Branch** `main`, **Main file path** `app.py`.
4. Streamlit auto-detects `requirements.txt` (the torch-free runtime set) and installs it.
5. Deploy, wait for the build, then replace the two `YOUR_USERNAME` placeholders and the Live Demo link above with
   the real URL.

The ONNX model, scaler parameters, metrics report and all four figures are committed, so the deployed app needs no
training step and no dataset download.

---

## 11. Reproducibility

Fixed seed **42** across Python, NumPy and PyTorch (CPU + CUDA), `cudnn.deterministic = True`, a seeded DataLoader
generator, and deterministic sklearn estimators (`random_state=42`). The feature cache at `data/cache/features.npz`
is keyed on the exact URL list, so reruns are bit-identical. PyTorch→ONNX drift on the test split is
**1.252 × 10⁻⁶**, well inside the 1e-5 parity gate.

---

## 12. Academic Context

This is an MTech **Soft Computing** mini-project. The Soft Computing elements are the ANN as the learning engine and
the **fuzzy inference layer** that converts a crisp calibrated probability into overlapping linguistic risk tiers
with centroid defuzzification — the standard Mamdani-style treatment applied to a security decision, so that a
human analyst sees *how* suspicious a URL is rather than only a binary yes/no.

## License

MIT — see `LICENSE`.
