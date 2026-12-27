
"""
Centralized visual theme for Ask Himanshu.

Provides:
- Application color palette
- Plotly chart configuration
- Reusable Streamlit CSS
- Consistent styling across application pages
"""

from typing import Any

import streamlit as st

APP_NAME = "Ask Himanshu"

APP_VERSION = "1.0.0"

APP_TAGLINE = (
    "Data Science | Artificial Intelligence | Forecasting"
)

# ==========================================================
# APPLICATION COLORS
# ==========================================================

COLORS = {
    "background": "#0B1120",
    "surface": "#131D2E",
    "surface_hover": "#1B2940",
    "primary": "#3B82F6",
    "primary_light": "#60A5FA",
    "primary_dark": "#2563EB",
    "text": "#E2E8F0",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "border": "#263449",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "error": "#EF4444",
    "info": "#38BDF8",
    "purple": "#A78BFA",
    "cyan": "#22D3EE",
    "pink": "#F472B6",
    "transparent": "rgba(0,0,0,0)",
}

# ==========================================================
# CHART COLORS
# ==========================================================

CHART_COLORS = {
    "actual": "#94A3B8",
    "training": "#94A3B8",
    "holdout": "#F59E0B",
    "forecast": "#60A5FA",
    "champion": "#22C55E",
    "challenger": "#A78BFA",
    "trend": "#38BDF8",
    "seasonal": "#A78BFA",
    "residual": "#F472B6",
    "positive_error": "#EF4444",
    "negative_error": "#38BDF8",
    "interval_80": "rgba(96,165,250,0.20)",
    "interval_95": "rgba(96,165,250,0.10)",
}

MODEL_COLORS = {
    "naive": "#94A3B8",
    "seasonal_naive": "#38BDF8",
    "recursive_6ma": "#F59E0B",
    "auto_ets": "#22C55E",
    "auto_arima": "#A78BFA",
    "croston": "#F472B6",
    "tsb": "#FB923C",
    "chronos_bolt_tiny": "#3B82F6",
    "chronos_bolt_mini": "#2563EB",
    "lightgbm": "#14B8A6",
    "ibm_ttm": "#818CF8",
    "timesfm": "#E879F9",
}

DEMAND_PATTERN_COLORS = {
    "smooth": "#22C55E",
    "erratic": "#F59E0B",
    "intermittent": "#38BDF8",
    "lumpy": "#EF4444",
    "all_zero": "#64748B",
    "insufficient_history": "#94A3B8",
    "negative_demand": "#F472B6",
}

CHART_COLOR_SEQUENCE = [
    "#60A5FA",
    "#22C55E",
    "#F59E0B",
    "#A78BFA",
    "#22D3EE",
    "#F472B6",
    "#FB923C",
    "#94A3B8",
    "#818CF8",
    "#14B8A6",
    "#E879F9",
    "#EF4444",
]

# ==========================================================
# GLOBAL STREAMLIT CSS
# ==========================================================

GLOBAL_CSS = """
<style>

/* Application content */

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    border-right: 1px solid #263449;
}

/* Headings */

h1, h2, h3 {
    letter-spacing: -0.025em;
}

h1 {
    font-weight: 700;
}

h2, h3 {
    font-weight: 600;
}

/* Metric cards */

[data-testid="stMetric"] {
    background-color: #131D2E;
    border: 1px solid #263449;
    border-radius: 12px;
    padding: 16px;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

[data-testid="stMetricValue"] {
    font-weight: 650;
}

/* Bordered containers */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    border-radius: 8px;
    font-weight: 500;
    min-height: 40px;
    transition: border-color 0.15s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #60A5FA;
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 500;
    padding: 10px 14px;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    border-radius: 10px;
}

/* File uploader */

[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed #334155;
    border-radius: 12px;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    border-radius: 12px;
}

/* Expanders */

[data-testid="stExpander"] {
    border-radius: 10px;
}

/* Custom page header */

.ah-page-header {
    margin-bottom: 1.5rem;
}

.ah-page-title {
    font-size: 2rem;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 0.35rem;
}

.ah-page-description {
    font-size: 0.95rem;
    line-height: 1.6;
    color: #94A3B8;
}

/* Custom information cards */

.ah-card {
    background-color: #131D2E;
    border: 1px solid #263449;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}

.ah-card-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #E2E8F0;
    margin-bottom: 8px;
}

.ah-card-description {
    font-size: 0.9rem;
    color: #94A3B8;
    line-height: 1.6;
}

/* Sidebar branding */

.ah-brand {
    font-size: 1.4rem;
    font-weight: 700;
    color: #E2E8F0;
    letter-spacing: -0.03em;
}

.ah-brand-subtitle {
    font-size: 0.8rem;
    color: #94A3B8;
    line-height: 1.5;
}

/* Footer */

.ah-footer {
    color: #94A3B8;
    font-size: 0.8rem;
    text-align: center;
    padding: 20px 0;
    border-top: 1px solid #263449;
    margin-top: 30px;
}

/* Responsive layout */

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1.5rem;
    }

    .ah-page-title {
        font-size: 1.6rem;
    }

    [data-testid="stMetric"] {
        padding: 12px;
    }
}

/* Accessibility */

@media (prefers-reduced-motion: reduce) {
    .stButton > button,
    .stDownloadButton > button {
        transition: none;
    }
}

</style>
"""

# ==========================================================
# THEME FUNCTIONS
# ==========================================================

def apply_theme() -> None:
    """Apply application-wide Streamlit CSS."""

    st.markdown(
        GLOBAL_CSS,
        unsafe_allow_html=True,
    )

def get_model_color(model_name: str) -> str:
    """Return the assigned color for a forecasting model."""

    return MODEL_COLORS.get(
        model_name,
        COLORS["text_secondary"],
    )

def get_demand_pattern_color(pattern: str) -> str:
    """Return the assigned color for a demand pattern."""

    return DEMAND_PATTERN_COLORS.get(
        pattern,
        COLORS["text_secondary"],
    )

def get_plotly_layout(
    height: int = 420,
    show_legend: bool = True,
) -> dict[str, Any]:
    """
    Return a fresh Plotly layout configuration.

    A new dictionary is returned on every call to avoid
    accidental mutation across charts or sessions.
    """

    return {
        "template": "plotly_dark",
        "height": height,
        "autosize": True,
        "paper_bgcolor": COLORS["transparent"],
        "plot_bgcolor": COLORS["transparent"],
        "colorway": CHART_COLOR_SEQUENCE.copy(),
        "font": {
            "family": "Arial, sans-serif",
            "size": 13,
            "color": COLORS["text"],
        },
        "margin": {
            "l": 45,
            "r": 25,
            "t": 45,
            "b": 65,
        },
        "showlegend": show_legend,
        "legend": {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.15,
            "xanchor": "center",
            "x": 0.5,
            "font": {
                "size": 11,
            },
            "bgcolor": COLORS["transparent"],
        },
        "hoverlabel": {
            "bgcolor": COLORS["surface"],
            "bordercolor": COLORS["border"],
            "font": {
                "color": COLORS["text"],
                "size": 12,
            },
        },
        "xaxis": {
            "showgrid": False,
            "zeroline": False,
            "linecolor": COLORS["border"],
            "tickfont": {
                "color": COLORS["text_secondary"],
            },
            "automargin": True,
        },
        "yaxis": {
            "showgrid": True,
            "gridcolor": COLORS["border"],
            "zeroline": False,
            "linecolor": COLORS["border"],
            "tickfont": {
                "color": COLORS["text_secondary"],
            },
            "automargin": True,
        },
    }

def get_plotly_config() -> dict[str, Any]:
    """Return reusable Plotly interaction settings."""

    return {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": False,
        "displayModeBar": True,
        "modeBarButtonsToRemove": [
            "lasso2d",
            "select2d",
        ],
        "toImageButtonOptions": {
            "format": "png",
            "filename": "ask_himanshu_chart",
            "scale": 2,
        },
    }

def style_plotly_figure(
    figure: Any,
    height: int = 420,
    show_legend: bool = True,
) -> Any:
    """
    Apply the application theme to a Plotly figure.

    The supplied figure is modified and returned.
    """

    figure.update_layout(
        **get_plotly_layout(
            height=height,
            show_legend=show_legend,
        )
    )

    return figure