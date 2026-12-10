"""Shared helpers of the Streamlit app: paths, cached loaders and chart styling.
The app only reads aggregated results (results/, figures/); it never retrains a model.
Written with the help of AI tools (Claude, ChatGPT), as declared in the report."""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
TEXT, MUTED, GRID, SURFACE = "#191919", "#666666", "#e8e8e8", "#ffffff"

MODEL_LABELS = {"naive": "Naive baseline", "logit_size": "Logit (size only)", "logit_no_shape": "Logit (no shape)",
                "logit_full": "Logit (full)", "rf_full": "Random forest", "rf_no_shape": "Random forest (no shape)",
                "logit_oriented": "Logit (oriented, exploratory)"}


def page(title, subtitle):
    st.set_page_config(page_title=f"{title} · Sector Dislocations", layout="wide")
    st.title(title)
    st.caption(subtitle)


@st.cache_data
def load(name, **kwargs):
    path = RESULTS / name
    return pd.read_csv(path, **kwargs) if path.exists() else None


def load_series(name):
    frame = load(name, index_col=0)
    return None if frame is None else frame.iloc[:, 0]


def missing(name):
    st.info(f"`{name}` not found. Run the corresponding notebook and commit its results.")


def show_figure(name, caption):
    path = FIGURES / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        missing(f"figures/{name}")


def table(frame, digits=3, **kwargs):
    st.dataframe(frame.round(digits) if frame is not None else frame, width="stretch", **kwargs)


def style(fig, title, height=380, xtitle=None, ytitle=None):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT), x=0, xanchor="left"),
        height=height, margin=dict(l=10, r=20, t=50, b=40), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=TEXT, size=13), hoverlabel=dict(bgcolor=SURFACE, font_color=TEXT, bordercolor=GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(color=MUTED)))
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def plot(fig):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def ci_chart(labels, series, ref, title, xtitle, height=None):
    """Estimates with 95% CIs as dots and whiskers, one row per label.
    series: list of (name, estimates, lows, highs, color); a reference line marks the null value."""
    fig = go.Figure()
    for name, est, lo, hi, color in series:
        est, lo, hi = (np.asarray(v, dtype=float) for v in (est, lo, hi))
        fig.add_trace(go.Scatter(
            x=est, y=labels, mode="markers", name=name, marker=dict(size=11, color=color, line=dict(width=2, color=SURFACE)),
            error_x=dict(type="data", symmetric=False, array=hi - est, arrayminus=est - lo, color=color, thickness=2, width=0),
            customdata=np.stack([lo, hi], axis=1),
            hovertemplate=f"<b>%{{y}}</b><br>{name}: %{{x:.3f}}<br>95% CI [%{{customdata[0]:.3f}}; %{{customdata[1]:.3f}}]<extra></extra>"))
    fig.add_vline(x=ref, line=dict(color=MUTED, width=1, dash="dash"))
    fig.update_layout(scattermode="group", showlegend=len(series) > 1)
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height or 110 + 55 * len(labels), xtitle=xtitle)


def bar_chart(x, series, title, xtitle=None, ytitle=None, horizontal=False, height=380, fmt=".3f"):
    """Grouped bars; series: list of (name, values, color)."""
    fig = go.Figure()
    for name, values, color in series:
        kwargs = dict(x=values, y=x, orientation="h") if horizontal else dict(x=x, y=values)
        fig.add_trace(go.Bar(name=name, marker=dict(color=color, cornerradius=4, line=dict(width=2, color=SURFACE)),
                             hovertemplate=f"<b>%{{{'y' if horizontal else 'x'}}}</b><br>{name}: "
                                           f"%{{{'x' if horizontal else 'y'}:{fmt}}}<extra></extra>", **kwargs))
    fig.update_layout(barmode="group", showlegend=len(series) > 1, bargap=0.3)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return style(fig, title, height, xtitle=xtitle, ytitle=ytitle)


def line_chart(x, series, title, xtitle=None, ytitle=None, ref=None, height=380):
    """Lines with markers; series: list of (name, values, color); crosshair hover."""
    fig = go.Figure()
    for name, values, color in series:
        fig.add_trace(go.Scatter(x=x, y=values, name=name, mode="lines+markers", line=dict(width=2, color=color),
                                 marker=dict(size=8, color=color), hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>"))
    if ref is not None:
        fig.add_hline(y=ref, line=dict(color=MUTED, width=1, dash="dash"))
    fig.update_layout(hovermode="x unified")
    return style(fig, title, height, xtitle=xtitle, ytitle=ytitle)


def regime_names(k):
    return {2: ["Lower VIX", "Higher VIX"], 3: ["Lower VIX", "Intermediate VIX", "Higher VIX"],
            4: ["Low VIX", "Moderate VIX", "Elevated VIX", "High VIX"]}.get(k, [f"Regime {i}" for i in range(k)])
