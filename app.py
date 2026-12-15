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

# Three-colour identity: warm paper, deep ink, one green accent. The alert
# colour is the single semantic contrast (malicious); the tier colours stay
# reserved for the fuzzy bands.
INK = "#16222E"
MUTED = "#5A6A78"
PAPER = "#F6F3EC"
CARD = "#FFFDF8"
ACCENT = "#2F6B5E"
ALERT = "#A8452F"

TIER_COLORS = {"Safe": ACCENT, "Guarded": "#C9A227", "Suspicious": "#C07A2C", "Critical": ALERT}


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


def delta_background(value: float) -> str:
    # Styler.background_gradient needs matplotlib, which is not a runtime
    # dependency; thresholded CSS keeps the ablation table coloured without it.
    if value <= -0.05:
        return "background-color: #f5b7b1"
    if value <= -0.01:
        return "background-color: #fad7a0"
    return "background-color: #a9dfbf"


def risk_gauge(probability: float, tier: str, risk_index: float, threshold: float) -> go.Figure:
    """Plotly gauge showing the defuzzified soft-computing risk index.

    The gauge axis, the tier bands and the threshold marker all live on the same
    0-100 scale, so the four coloured bands fill the arc instead of collapsing
    into a sliver near 0.
    """
    boundaries = (0.25, 0.50, 0.80)
    colors = [TIER_COLORS[tier] for tier in FUZZY_TIERS]
    edges = (0.0, *boundaries, 1.0)
    steps = [
        {"range": [edges[i] * 100, edges[i + 1] * 100], "color": colors[i]}
        for i in range(4)
    ]
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_index * 100,
            number={"suffix": " / 100", "font": {"size": 34, "color": INK}},
            title={"text": f"Fuzzy risk index &nbsp;|&nbsp; tier: <b>{tier}</b>",
                   "font": {"size": 16, "color": INK}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": MUTED},
                "bar": {"color": INK, "thickness": 0.28},
                "steps": steps,
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    figure.update_layout(
        height=290,
        margin=dict(l=25, r=25, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Inter, sans-serif", color=INK),
    )
    return figure


def membership_bars(memberships: dict[str, float]) -> go.Figure:
    """Fuzzy membership degrees across the four risk tiers."""
    figure = go.Figure(
        go.Bar(
            x=list(memberships.values()),
            y=list(memberships.keys()),
            orientation="h",
            marker_color=[TIER_COLORS.get(k, MUTED) for k in memberships],
            text=[f"{v:.3f}" for v in memberships.values()],
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        height=230,
        margin=dict(l=10, r=35, t=30, b=10),
        title=dict(text="Fuzzy tier scores (sum to 1)",
                   font=dict(size=14, color=INK)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Inter, sans-serif", color=INK),
        xaxis=dict(range=[0, 1.18], title="Membership score", gridcolor="rgba(22,34,46,0.08)"),
        yaxis=dict(autorange="reversed"),
    )
    return figure


def attribution_chart(attributions: list, title: str, color: str) -> go.Figure:
    """Horizontal bar chart of occlusion attributions Δp."""
    if not attributions:
        figure = go.Figure()
        figure.update_layout(title=dict(text=title, font=dict(size=14, color=INK)), height=260,
                             margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
        figure.add_annotation(text="no contributing features", showarrow=False)
        return figure

    labels = [a.feature for a in attributions][::-1]
    values = [a.delta for a in attributions][::-1]
    # 25% headroom on both ends of the axis so the outside text labels of the
    # longest bar are never clipped at the plot border. A minimum span of 0.01
    # keeps negligible attributions from collapsing the axis into micro-units.
    span = max((abs(v) for v in values), default=0.0) or 1.0
    padding = max(0.25 * span, 0.01)

    def label(value: float) -> str:
        return f"{value:+.4f}" if abs(value) >= 5e-4 else f"{value:+.2e}"

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=color,
            text=[label(v) for v in values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        title=dict(text=title, font=dict(size=14, color=INK)),
        height=280,
        margin=dict(l=10, r=95, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Segoe UI, Inter, sans-serif", color=INK),
        xaxis=dict(
            title="Impact on malicious score",
            zeroline=True,
            zerolinewidth=2,
            gridcolor="rgba(22,34,46,0.08)",
            range=[min(values + [0.0]) - padding, max(values + [0.0]) + padding],
        ),
        yaxis=dict(automargin=True),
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

st.markdown(
    f"""
    <style>
      :root {{ --ink:{INK}; --muted:{MUTED}; --paper:{PAPER}; --card:{CARD}; --accent:{ACCENT}; }}
      .stApp {{
        background-color: var(--paper);
        background-image:
          repeating-linear-gradient(135deg, rgba(22,34,46,0.030) 0 1px, transparent 1px 9px),
          radial-gradient(circle at 8% -10%, rgba(47,107,94,0.13), transparent 52%),
          radial-gradient(circle at 92% 4%, rgba(168,69,47,0.07), transparent 46%);
        color: var(--ink);
      }}
      [data-testid="stHeader"] {{ background: transparent; }}
      /* Text colour is forced here as well as in .streamlit/config.toml, so a
         dark browser or OS theme can never leave light text on the paper. */
      [data-testid="stMarkdownContainer"] :where(p, li, h1, h2, h3, h4, strong, em),
      [data-testid="stWidgetLabel"] p,
      [data-testid="stCaptionContainer"],
      [data-testid="stExpander"] summary,
      [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: var(--ink); }}
      [data-testid="stCaptionContainer"] p {{ color: var(--muted); }}
      /* No deploy affordance and no chrome: the demo is a finished artifact. */
      [data-testid="stAppDeployButton"], [data-testid="stToolbar"], [data-testid="stStatusWidget"],
      [data-testid="stDecoration"], #MainMenu, footer {{ display: none !important; }}
      html, body, [data-testid="stAppViewContainer"] p, li, label, span, div {{
        font-family: "Segoe UI", Inter, system-ui, sans-serif;
      }}
      .masthead {{
        border-left: 4px solid var(--accent);
        background: var(--card);
        border-radius: 4px;
        padding: 20px 26px 18px 24px;
        margin: 4px 0 18px 0;
        box-shadow: 0 1px 0 rgba(22,34,46,0.06);
      }}
      .masthead h1 {{
        font-family: Georgia, "Times New Roman", serif; font-size: 2.05rem; line-height: 1.2;
        color: var(--ink); margin: 0 0 8px 0; font-weight: 600; letter-spacing: -0.01em;
      }}
      .masthead p {{ color: var(--muted); margin: 0; font-size: 0.94rem; line-height: 1.55; }}
      .masthead b {{ color: var(--ink); font-weight: 600; }}
      h2, h3 {{ font-family: Georgia, "Times New Roman", serif; color: var(--ink); letter-spacing: -0.005em; }}
      [data-testid="stSidebar"] {{ background: var(--card); border-right: 1px solid rgba(22,34,46,0.10); }}
      [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ font-size: 1rem; }}
      [data-testid="stMetric"] {{
        background: var(--card); border: 1px solid rgba(22,34,46,0.10); border-radius: 6px;
        padding: 10px 14px; box-shadow: none;
      }}
      [data-testid="stMetricValue"] {{ color: var(--ink); font-size: 1.35rem; font-weight: 600; }}
      [data-testid="stMetricLabel"] {{ color: var(--muted); font-size: 0.78rem; letter-spacing: 0.02em; }}
      .stButton > button, .stDownloadButton > button {{
        border-radius: 4px; border: 1px solid rgba(22,34,46,0.20); background: var(--card);
        color: var(--ink); font-weight: 500; transition: none;
      }}
      .stButton > button:hover, .stDownloadButton > button:hover {{
        border-color: var(--accent); color: var(--accent);
      }}
      .stButton > button[kind="primary"],
      .stDownloadButton > button[kind="primary"] {{
        background: var(--accent); border-color: var(--accent);
      }}
      /* Streamlit colours the label with its own rule, so force the light ink. */
      .stButton > button[kind="primary"] :where(p, div, span, svg),
      .stDownloadButton > button[kind="primary"] :where(p, div, span, svg) {{ color: {CARD} !important; fill: {CARD} !important; }}
      .stButton > button[kind="primary"]:hover {{ background: #275A4F; border-color: #275A4F; }}
      .stTabs [data-baseweb="tab-list"] {{ gap: 0.4rem; border-bottom: 1px solid rgba(22,34,46,0.12); }}
      .stTabs [data-baseweb="tab"] {{
        background: transparent; color: var(--muted); padding: 8px 14px; font-weight: 500;
      }}
      .stTabs [aria-selected="true"] {{
        color: var(--accent); border-bottom: 2px solid var(--accent); font-weight: 600;
      }}
      [data-testid="stDataFrame"], [data-testid="stFileUploaderDropzone"] {{
        border: 1px solid rgba(22,34,46,0.12) !important; border-radius: 4px;
      }}
      hr {{ border-color: rgba(22,34,46,0.12); }}
    </style>
    <div class="masthead">
      <h1>ANN-Based Detection of Malicious URLs</h1>
      <p>Static lexical analysis only &mdash; <b>zero DNS, WHOIS or HTTP calls</b>. 24 features &rarr; PyTorch MLP
      (24-128-64-32-1) &rarr; ONNX Runtime &rarr; fuzzy risk tier.</p>
    </div>
    """,
    unsafe_allow_html=True,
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
        st.markdown(
            f"<span style='display:inline-block;width:9px;height:9px;border-radius:50%;"
            f"background:{TIER_COLORS[tier]};margin-right:8px;'></span>"
            f"**{tier}** &nbsp; `({bounds})`",
            unsafe_allow_html=True,
        )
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

    if "url_input" not in st.session_state:
        st.session_state.url_input = PRESETS["Benign"]

    def apply_preset(preset_url: str) -> None:
        """on_click callback: runs before the widget is rebuilt, so writing the
        widget key here is allowed and the input box shows the preset URL."""
        st.session_state.url_input = preset_url
        st.session_state.run_scan = True

    st.markdown("**One-click presets** — each button loads its URL and scores it immediately")
    preset_columns = st.columns(len(PRESETS))
    for column, (label, url) in zip(preset_columns, PRESETS.items()):
        column.button(
            label,
            width="stretch",
            key=f"preset_{label}",
            on_click=apply_preset,
            args=(url,),
        )

    url = st.text_input(
        "URL",
        key="url_input",
        placeholder="https://example.com/path?query=1",
        help="Paste any URL. It is analysed purely as a string — nothing is ever fetched.",
    )

    if st.button("Analyse URL", type="primary"):
        st.session_state.run_scan = True

    if url.strip() and st.session_state.get("run_scan"):
        result = scorer.scan(url)
        verdict = "MALICIOUS" if result.is_malicious else "BENIGN"
        badge_color = ALERT if result.is_malicious else ACCENT

        st.markdown(
            f"""
            <div style="border-left:6px solid {badge_color}; background:{badge_color}18;
                        padding:14px 18px; border-radius:8px; margin:6px 0 14px 0;">
              <span style="font-size:1.5rem; font-weight:700; color:{badge_color};">{verdict}</span>
              &nbsp;&nbsp;<span style="font-size:1.05rem;">
                {TIER_EMOJI[result.tier]} fuzzy tier <b>{result.tier}</b> ·
                malicious score <b>{result.probability:.4f}</b> ·
                threshold {result.threshold:.3f} ·
                {result.latency_ms:.2f} ms end-to-end
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        gauge_column, membership_column = st.columns([3, 2])
        with gauge_column:
            st.plotly_chart(
                risk_gauge(result.probability, result.tier, result.risk_index, result.threshold),
                width="stretch",
            )
        with membership_column:
            st.plotly_chart(membership_bars(result.memberships), width="stretch")

        st.subheader("Top-6 feature attributions (single-feature occlusion)")
        st.caption(
            "Each feature is neutralized to its training average and the URL is re-scored "
            "in one pass. Positive values push the verdict toward Malicious; negative values push toward Benign."
        )
        malicious_column, benign_column = st.columns(2)
        with malicious_column:
            st.plotly_chart(
                attribution_chart(result.toward_malicious, "Pushing toward MALICIOUS", ALERT),
                width="stretch",
            )
        with benign_column:
            st.plotly_chart(
                attribution_chart(result.toward_benign, "Pushing toward BENIGN", ACCENT),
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
    st.caption(
        "**How to read the table:** `prediction` uses the tuned decision threshold "
        f"**{scorer.threshold:.3f}** on the malicious score to produce the binary verdict. "
        "`fuzzy_tier` groups the raw score into four overlapping risk bands "
        "(Safe: under 0.25, Guarded: 0.25–0.50, Suspicious: 0.50–0.80, Critical: 0.80 and above). "
        "A score around 0.55 is therefore *benign* under the binary cutoff but *Suspicious* in fuzzy terms — "
        "this is intended to highlight borderline cases."
    )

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

        if st.button("Run batch inference", type="primary"):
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
            scored["risk_index (0–100)"] = [round(r.risk_index * 100, 2) for r in risks]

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
                    marker_color=[TIER_COLORS[tier] for tier in tier_counts.index],
                    text=[str(int(v)) for v in tier_counts.values],
                    textposition="outside",
                )
            )
            tier_figure.update_layout(
                height=280,
                title=dict(text="Fuzzy tier distribution", font=dict(size=14, color=INK)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Segoe UI, Inter, sans-serif", color=INK),
                yaxis=dict(title="URLs", gridcolor="rgba(22,34,46,0.08)"),
            )
            st.plotly_chart(tier_figure, width="stretch")

            st.download_button(
                "Download scored CSV",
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
            "ONNX scan latency",
            f"{float(meta.get('onnx_end_to_end_latency_ms_per_url', 0)):.2f} ms/URL",
            help="Full single-URL scan through ONNX: feature extraction + standardise + inference + fuzzy tier + attribution.",
        )

        st.markdown("### Model comparison (15% untouched test split)")
        st.caption(
            "Two different timings are reported on purpose. The metric card above is the **full "
            "ONNX scan** of the deployed app (string features + standardisation + inference + fuzzy "
            "tier + occlusion attribution). The table column below is the **model forward pass only**, "
            "measured single-URL in a Python loop, so the ANN / Random Forest / Logistic Regression "
            "numbers are directly comparable with each other."
        )
        metric_columns = [
            "model", "accuracy", "precision", "recall", "f1_score",
            "roc_auc", "pr_auc", "false_positive_rate", "threshold", "latency_ms_per_url",
        ]
        models_frame = pd.DataFrame(report.get("models", []))
        if not models_frame.empty:
            available = [c for c in metric_columns if c in models_frame.columns]
            display = (
                models_frame[available]
                .sort_values("f1_score", ascending=False)
                .reset_index(drop=True)
                .rename(columns={"latency_ms_per_url": "latency_ms_per_url (single pass)"})
            )
            st.dataframe(
                display.style.format(
                    {c: "{:.4f}" for c in available if c not in ("model", "threshold", "latency_ms_per_url")},
                    na_rep="—",
                ).format({"threshold": "{:.3f}", "latency_ms_per_url (single pass)": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

        ablation_rows = report.get("ablation", [])
        if ablation_rows:
            st.markdown("### Feature-group ablation study")
            st.caption(
                "URLDetectorANN retrained four times, dropping one feature group per run. "
                "Change columns show the difference relative to the full 24-feature model."
            )
            ablation_frame = pd.DataFrame(ablation_rows)[
                [
                    "dropped_group", "n_features_dropped", "n_features_remaining",
                    "accuracy", "precision", "recall", "f1_score",
                    "roc_auc", "pr_auc", "false_positive_rate",
                    "delta_f1", "delta_roc_auc",
                ]
            ].rename(
                columns={
                    "dropped_group": "dropped",
                    "n_features_dropped": "dropped_n",
                    "n_features_remaining": "kept_n",
                    "accuracy": "acc",
                    "precision": "prec",
                    "recall": "rec",
                    "f1_score": "f1",
                    "roc_auc": "roc_auc",
                    "pr_auc": "pr_auc",
                    "false_positive_rate": "fpr",
                    "delta_f1": "F1 change",
                    "delta_roc_auc": "ROC-AUC change",
                }
            )
            st.dataframe(
                ablation_frame.style.format(
                    {
                        "acc": "{:.4f}", "prec": "{:.4f}", "rec": "{:.4f}",
                        "f1": "{:.4f}", "roc_auc": "{:.4f}", "pr_auc": "{:.4f}",
                        "fpr": "{:.4f}",
                        "F1 change": "{:+.4f}", "ROC-AUC change": "{:+.4f}",
                    }
                ).map(delta_background, subset=["F1 change", "ROC-AUC change"]),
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

st.markdown(
    f"<div style='border-top:1px solid rgba(22,34,46,0.12);margin-top:26px;padding-top:10px;"
    f"font-size:0.76rem;letter-spacing:0.04em;color:{MUTED};'>"
    "ZERO-NETWORK STATIC URL FEATURES &nbsp;&middot;&nbsp; PYTORCH &rarr; ONNX "
    "&nbsp;&middot;&nbsp; FUZZY RISK LAYER</div>",
    unsafe_allow_html=True,
)
