"""Streamlit live demo for the ANN-based malicious URL detector.

Runtime dependencies come from requirements.txt ONLY - PyTorch is never
imported here, which keeps the app inside Streamlit Community Cloud's ~1 GB
RAM budget. Inference runs through onnxruntime against artifacts/url_ann.onnx.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explain import FUZZY_TIERS, OnnxUrlScorer, fuzzy_risk_batch
from src.features import FEATURE_GROUPS, FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "reports" / "figures"
SAMPLE_CSV = ROOT / "data" / "sample_urls.csv"

MAX_BATCH_ROWS = 500

PRESETS = {
    # Benign preset uses a scheme-less, long-path URL because that is how benign
    # URLs appear in the training corpus (see README section 6 on distribution
    # shift). A modern `https://www.google.com`-style URL is out-of-distribution.
    "Benign": "en.wikipedia.org/wiki/Artificial_neural_network",
    "Phishing-style": "http://secure-paypal-login.verify-account-billing.example.tk/webscr?cmd=signin",
    "IP-based": "http://192.168.1.1:8080/wp-admin/login.php",
    "Obfuscated": "http://www.example.com@evil-attacker-domain.example.net//secure//login//verify",
}

TIER_EMOJI = {"Safe": "🟢", "Guarded": "🟡", "Suspicious": "🟠", "Critical": "🔴"}


# ---------------------------------------------------------------------------
# Cached model loading
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading ONNX model and scaler parameters...")
def get_scorer() -> OnnxUrlScorer:
    return OnnxUrlScorer(ARTIFACTS / "url_ann.onnx", ARTIFACTS / "scaler_params.json")


@st.cache_data(show_spinner=False)
def get_report() -> dict:
    import json

    path = ARTIFACTS / "metrics_report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Plot builders
# ---------------------------------------------------------------------------


def risk_gauge(probability: float, tier: str, risk_index: float) -> go.Figure:
    """Plotly gauge showing the defuzzified soft-computing risk index."""
    boundaries = (0.25, 0.50, 0.80)
    colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    starts = (0.0,) + boundaries
    steps = [
        {"range": [starts[i], boundaries[i] if i < 3 else 1.0], "color": colors[i]}
        for i in range(4)
    ]
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_index * 100,
            number={"suffix": " / 100", "font": {"size": 34}},
            title={"text": f"Fuzzy risk index &nbsp;|&nbsp; tier: <b>{tier}</b>", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#2c3e50", "thickness": 0.28},
                "steps": steps,
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": probability * 100,
                },
            },
        )
    )
    figure.update_layout(height=290, margin=dict(l=25, r=25, t=55, b=10))
    return figure


def membership_bars(memberships: dict[str, float]) -> go.Figure:
    """Fuzzy membership degrees across the four risk tiers."""
    colors = {"Safe": "#2ecc71", "Guarded": "#f1c40f", "Suspicious": "#e67e22", "Critical": "#e74c3c"}
    figure = go.Figure(
        go.Bar(
            x=list(memberships.values()),
            y=list(memberships.keys()),
            orientation="h",
            marker_color=[colors.get(k, "#95a5a6") for k in memberships],
            text=[f"{v:.3f}" for v in memberships.values()],
            textposition="outside",
        )
    )
    figure.update_layout(
        height=230,
        margin=dict(l=10, r=20, t=30, b=10),
        title="Fuzzy membership degrees (Ruspini partition, sums to 1)",
        xaxis=dict(range=[0, 1.15], title="membership μ"),
        yaxis=dict(autorange="reversed"),
    )
    return figure


def attribution_chart(attributions: list, title: str, color: str) -> go.Figure:
    """Horizontal bar chart of occlusion attributions Δp."""
    if not attributions:
        figure = go.Figure()
        figure.update_layout(title=title, height=260, margin=dict(l=10, r=10, t=40, b=10))
        figure.add_annotation(text="no contributing features", showarrow=False)
        return figure

    labels = [a.feature for a in attributions][::-1]
    values = [a.delta for a in attributions][::-1]
    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=color,
            text=[f"{v:+.4f}" for v in values],
            textposition="outside",
        )
    )
    figure.update_layout(
        title=title,
        height=280,
        margin=dict(l=10, r=60, t=45, b=10),
        xaxis=dict(title="Δp = p(x) − p(x⁽⁻ⁱ⁾)", zeroline=True, zerolinewidth=2),
    )
    return figure


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Malicious URL Detector — ANN",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🛡️ ANN-Based Detection of Malicious URLs")
st.caption(
    "Static lexical feature extraction only — **zero DNS, WHOIS or HTTP calls**. "
    "24 features → PyTorch MLP (24‑128‑64‑32‑1) → ONNX Runtime → Soft Computing fuzzy risk tier."
)

scorer = get_scorer()

with st.sidebar:
    st.header("Model")
    st.metric("Decision threshold", f"{scorer.threshold:.3f}")
    st.metric("Input features", str(len(FEATURE_NAMES)))
    onnx_kb = (ARTIFACTS / "url_ann.onnx").stat().st_size / 1024 if (ARTIFACTS / "url_ann.onnx").exists() else 0
    st.metric("ONNX size", f"{onnx_kb:.1f} KB")
    st.divider()
    st.subheader("Fuzzy risk tiers")
    for tier, bounds in zip(FUZZY_TIERS, ["0.00 – 0.25", "0.25 – 0.50", "0.50 – 0.80", "0.80 – 1.00"]):
        st.markdown(f"{TIER_EMOJI[tier]} **{tier}** &nbsp; `p ∈ {bounds}`")
    st.divider()
    st.subheader("Feature groups")
    for group, names in FEATURE_GROUPS.items():
        st.markdown(f"- **{group}** ({len(names)}): {', '.join(names)}")

tab_scan, tab_batch, tab_bench = st.tabs(
    ["🔍 Live URL Scanner", "📄 Batch CSV Scanner", "📊 Model & Ablation Benchmarks"]
)

# ---------------------------------------------------------------------------
# Tab 1 - Live URL scanner
# ---------------------------------------------------------------------------

with tab_scan:
    st.subheader("Scan a single URL")

    st.markdown("**One-click presets**")
    preset_columns = st.columns(len(PRESETS))
    if "scan_url" not in st.session_state:
        st.session_state.scan_url = PRESETS["Benign"]
    for column, (label, url) in zip(preset_columns, PRESETS.items()):
        if column.button(label, width="stretch"):
            st.session_state.scan_url = url

    url = st.text_input(
        "URL",
        value=st.session_state.scan_url,
        key="url_input",
        placeholder="https://example.com/path?query=1",
        help="Paste any URL. It is analysed purely as a string — nothing is ever fetched.",
    )
    st.session_state.scan_url = url

    if st.button("🔎 Analyse URL", type="primary"):
        st.session_state.run_scan = True

    if url.strip() and st.session_state.get("run_scan"):
        result = scorer.scan(url)
        verdict = "MALICIOUS" if result.is_malicious else "BENIGN"
        badge_color = "#e74c3c" if result.is_malicious else "#2ecc71"

        st.markdown(
            f"""
            <div style="border-left:6px solid {badge_color}; background:{badge_color}18;
                        padding:14px 18px; border-radius:8px; margin:6px 0 14px 0;">
              <span style="font-size:1.5rem; font-weight:700; color:{badge_color};">{verdict}</span>
              &nbsp;&nbsp;<span style="font-size:1.05rem;">
                {TIER_EMOJI[result.tier]} fuzzy tier <b>{result.tier}</b> ·
                P(malicious) = <b>{result.probability:.4f}</b> ·
                threshold {result.threshold:.3f} ·
                {result.latency_ms:.2f} ms end-to-end
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        gauge_column, membership_column = st.columns([3, 2])
        with gauge_column:
            st.plotly_chart(risk_gauge(result.probability, result.tier, result.risk_index), width="stretch")
        with membership_column:
            st.plotly_chart(membership_bars(result.memberships), width="stretch")

        st.subheader("Top-6 feature attributions (single-feature occlusion)")
        st.caption(
            "Each feature is replaced by the standardized training mean (0.0) and the URL is re-scored "
            "in one batched ONNX pass. Δp > 0 means the feature pushed the verdict toward Malicious."
        )
        malicious_column, benign_column = st.columns(2)
        with malicious_column:
            st.plotly_chart(
                attribution_chart(result.toward_malicious, "Pushing toward MALICIOUS", "#e74c3c"),
                width="stretch",
            )
        with benign_column:
            st.plotly_chart(
                attribution_chart(result.toward_benign, "Pushing toward BENIGN", "#2ecc71"),
                width="stretch",
            )

        with st.expander(f"🧮 All {len(FEATURE_NAMES)} extracted features", expanded=False):
            feature_frame = pd.DataFrame(
                {
                    "feature": FEATURE_NAMES,
                    "value": [result.features[name] for name in FEATURE_NAMES],
                    "group": [
                        group for group, names in FEATURE_GROUPS.items() for _ in names
                    ],
                }
            )
            st.dataframe(feature_frame, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2 - Batch CSV scanner
# ---------------------------------------------------------------------------

with tab_batch:
    st.subheader("Batch CSV scanner")
    st.caption(f"Upload a CSV with a `url` column (max {MAX_BATCH_ROWS} rows). Inference is fully vectorised.")

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
    use_sample = st.checkbox("Use the bundled 50-URL demo file (data/sample_urls.csv)") if SAMPLE_CSV.exists() else False

    frame: pd.DataFrame | None = None
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded)
        except Exception as error:  # noqa: BLE001 - surface parse errors to the user
            st.error(f"Could not parse CSV: {error}")
    elif use_sample:
        frame = pd.read_csv(SAMPLE_CSV)

    if frame is not None:
        url_column = "url" if "url" in frame.columns else frame.columns[0]
        frame = frame[[url_column]].rename(columns={url_column: "url"})
        frame["url"] = frame["url"].astype(str).str.strip()
        frame = frame[frame["url"] != ""].head(MAX_BATCH_ROWS).reset_index(drop=True)

        st.info(f"Scoring {len(frame):,} URLs (capped at {MAX_BATCH_ROWS}).")

        if st.button("⚡ Run batch inference", type="primary"):
            with st.spinner("Running vectorised ONNX inference..."):
                import time

                started = time.perf_counter()
                probabilities = scorer.scan_batch(frame["url"].tolist())
                elapsed = time.perf_counter() - started

            risks = fuzzy_risk_batch(probabilities)
            scored = frame.copy()
            scored["p_malicious"] = np.round(probabilities, 6)
            scored["prediction"] = np.where(probabilities >= scorer.threshold, "malicious", "benign")
            scored["fuzzy_tier"] = [r.tier for r in risks]
            scored["risk_index"] = [round(r.risk_index, 4) for r in risks]

            total_ms = elapsed * 1000
            summary = st.columns(4)
            summary[0].metric("URLs scored", f"{len(scored):,}")
            summary[1].metric("Wall clock", f"{total_ms:.1f} ms")
            summary[2].metric("Per URL", f"{total_ms / max(len(scored), 1):.3f} ms")
            summary[3].metric("Flagged malicious", f"{int((scored['prediction'] == 'malicious').sum()):,}")

            st.dataframe(scored, width="stretch", hide_index=True)

            tier_counts = scored["fuzzy_tier"].value_counts().reindex(FUZZY_TIERS).fillna(0)
            tier_figure = go.Figure(
                go.Bar(
                    x=list(tier_counts.index),
                    y=list(tier_counts.values),
                    marker_color=["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"],
                    text=[str(int(v)) for v in tier_counts.values],
                    textposition="outside",
                )
            )
            tier_figure.update_layout(height=280, title="Fuzzy tier distribution", yaxis=dict(title="URLs"))
            st.plotly_chart(tier_figure, width="stretch")

            st.download_button(
                "⬇️ Download scored CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="scored_urls.csv",
                mime="text/csv",
            )

# ---------------------------------------------------------------------------
# Tab 3 - Benchmarks
# ---------------------------------------------------------------------------

with tab_bench:
    st.subheader("Model & ablation benchmarks")
    report = get_report()

    if not report:
        st.warning(
            "`artifacts/metrics_report.json` not found. Run `python -m src.train` then "
            "`python -m src.evaluate` to generate benchmarks and figures."
        )
    else:
        meta = report.get("meta", {})
        meta_columns = st.columns(5)
        meta_columns[0].metric("Test split", f"{meta.get('split', {}).get('test', 0):,}")
        meta_columns[1].metric("Positive rate", f"{float(meta.get('test_positive_rate', 0)):.3f}")
        meta_columns[2].metric("Seed", str(meta.get("seed", 42)))
        meta_columns[3].metric("Features", str(meta.get("n_features", 24)))
        meta_columns[4].metric(
            "ONNX latency", f"{float(meta.get('onnx_end_to_end_latency_ms_per_url', 0)):.2f} ms/URL"
        )

        st.markdown("### Model comparison (15% untouched test split)")
        metric_columns = [
            "model", "accuracy", "precision", "recall", "f1_score",
            "roc_auc", "pr_auc", "false_positive_rate", "threshold", "latency_ms_per_url",
        ]
        models_frame = pd.DataFrame(report.get("models", []))
        if not models_frame.empty:
            available = [c for c in metric_columns if c in models_frame.columns]
            display = models_frame[available].sort_values("f1_score", ascending=False).reset_index(drop=True)
            st.dataframe(
                display.style.format(
                    {c: "{:.4f}" for c in available if c not in ("model", "threshold", "latency_ms_per_url")}
                ).format({"threshold": "{:.3f}", "latency_ms_per_url": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

        ablation_rows = report.get("ablation", [])
        if ablation_rows:
            st.markdown("### Feature-group ablation study")
            st.caption(
                "URLDetectorANN retrained four times, dropping one feature group per run. "
                "Δ values are relative to the full 24-feature model."
            )
            ablation_frame = pd.DataFrame(ablation_rows)[
                [
                    "dropped_group", "n_features_dropped", "n_features_remaining",
                    "accuracy", "precision", "recall", "f1_score",
                    "roc_auc", "pr_auc", "false_positive_rate",
                    "delta_f1", "delta_roc_auc",
                ]
            ]
            st.dataframe(
                ablation_frame.style.format(
                    {
                        "accuracy": "{:.4f}", "precision": "{:.4f}", "recall": "{:.4f}",
                        "f1_score": "{:.4f}", "roc_auc": "{:.4f}", "pr_auc": "{:.4f}",
                        "false_positive_rate": "{:.4f}",
                        "delta_f1": "{:+.4f}", "delta_roc_auc": "{:+.4f}",
                    }
                ).background_gradient(subset=["delta_f1", "delta_roc_auc"], cmap="RdYlGn"),
                width="stretch",
                hide_index=True,
            )

        st.markdown("### Evaluation figures")
        figure_titles = {
            "training_curves.png": "Training curves — train vs. validation loss and PR-AUC",
            "roc_pr_curves.png": "ROC & Precision-Recall curves — ANN vs. baselines",
            "confusion_matrix.png": "Confusion matrix at the tuned threshold",
            "ablation_study.png": "Feature-group ablation impact",
        }
        for filename, title in figure_titles.items():
            path = FIGURES / filename
            if path.exists():
                st.markdown(f"**{title}**")
                st.image(str(path), width="stretch")
            else:
                st.info(f"`reports/figures/{filename}` not generated yet.")

st.divider()
st.caption(
    "MTech Soft Computing mini-project · zero-network static URL features · "
    "PyTorch → ONNX · Soft Computing fuzzy risk layer"
)
