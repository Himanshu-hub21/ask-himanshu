
"""
Ask Himanshu — Interactive Data Science Portfolio.

Main application entry point.

Responsibilities:
- Application configuration
- Theme initialization
- Session initialization
- Multipage navigation
- Shared sidebar and footer
"""

# Import PyTorch before other scientific libraries.
import torch

import logging

import streamlit as st

from src.ui.theme import (
    APP_NAME,
    apply_theme,
)

from src.ui.session import (
    initialize_session_state,
)

from src.ui.components import (
    render_sidebar_brand,
    render_sidebar_footer,
    render_footer,
)


# ==========================================================
# APPLICATION CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "Ask Himanshu — An interactive portfolio "
            "showcasing Data Science, Artificial "
            "Intelligence and Forecasting."
        ),
    },
)


logger = logging.getLogger(__name__)


# ==========================================================
# APPLICATION INITIALIZATION
# ==========================================================

apply_theme()

initialize_session_state()


# ==========================================================
# PAGE DEFINITIONS
# ==========================================================

home_page = st.Page(
    "pages/home.py",
    title="Home",
    icon=":material/home:",
    default=True,
)

portfolio_page = st.Page(
    "pages/professional_portfolio.py",
    title="Professional Portfolio",
    icon=":material/work:",
    url_path="portfolio",
)

assistant_page = st.Page(
    "pages/ai_assistant.py",
    title="AI Assistant",
    icon=":material/smart_toy:",
    url_path="assistant",
)

forecasting_page = st.Page(
    "pages/forecasting_studio.py",
    title="Forecasting Studio",
    icon=":material/monitoring:",
    url_path="forecasting",
)

model_arena_page = st.Page(
    "pages/model_arena.py",
    title="Model Arena",
    icon=":material/emoji_events:",
    url_path="model-arena",
)

time_series_page = st.Page(
    "pages/time_series_lab.py",
    title="Time Series Lab",
    icon=":material/analytics:",
    url_path="time-series",
)

knowledge_page = st.Page(
    "pages/knowledge_hub.py",
    title="Knowledge Hub",
    icon=":material/menu_book:",
    url_path="knowledge",
)


# ==========================================================
# SIDEBAR AND NAVIGATION
# ==========================================================

render_sidebar_brand()


navigation = st.navigation(
    {
        "Overview": [
            home_page,
            portfolio_page,
        ],
        "Artificial Intelligence": [
            assistant_page,
        ],
        "Forecasting & Analytics": [
            forecasting_page,
            model_arena_page,
            time_series_page,
        ],
        "Resources": [
            knowledge_page,
        ],
    },
    position="sidebar",
    expanded=True,
)


render_sidebar_footer()


# ==========================================================
# PAGE EXECUTION
# ==========================================================

try:

    navigation.run()

except Exception:

    logger.exception(
        "Application page execution failed."
    )

    st.error(
        "This page encountered an unexpected error. "
        "Please try again or navigate to another page."
    )

    st.caption(
        "Technical details are available in the server logs."
    )


render_footer()
