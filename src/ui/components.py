
"""
Reusable Streamlit UI components for Ask Himanshu.
"""

import math
from html import escape
from typing import Any

import streamlit as st
from src.ui.safe_display import safe_dataframe

from src.ui.theme import APP_NAME, APP_VERSION


def format_number(
    value: Any,
    decimals: int = 2,
    suffix: str = "",
) -> str:
    """Format numeric values safely for display."""

    if value is None:
        return "N/A"

    try:
        number = float(value)

        if not math.isfinite(number):
            return "N/A"

        return f"{number:,.{decimals}f}{suffix}"

    except (TypeError, ValueError, OverflowError):
        return "N/A"


def format_percentage(
    value: Any,
    decimals: int = 2,
) -> str:
    """Format a value already expressed as a percentage."""

    return format_number(
        value,
        decimals=decimals,
        suffix="%",
    )


def page_header(
    title: str,
    description: str = "",
    icon: str = "",
) -> None:
    """Render a consistent page header."""

    heading = escape(f"{icon} {title}".strip())
    description = escape(description)

    st.markdown(
        f"""
        <div class="ah-page-header">
            <div class="ah-page-title">
                {heading}
            </div>
            <div class="ah-page-description">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(
    title: str,
    description: str = "",
) -> None:
    """Render a section heading."""

    st.subheader(title)

    if description:
        st.caption(description)


def metric_cards(
    metrics: list[dict[str, Any]],
    columns: int = 4,
) -> None:
    """Render responsive rows of metric cards."""

    if not metrics:
        return

    if columns < 1:
        raise ValueError("columns must be positive.")

    for start in range(0, len(metrics), columns):

        batch = metrics[start:start + columns]

        containers = st.columns(len(batch))

        for container, metric in zip(containers, batch):

            with container:

                st.metric(
                    label=metric["label"],
                    value=metric.get("value", "N/A"),
                    delta=metric.get("delta"),
                    delta_color=metric.get(
                        "delta_color",
                        "normal",
                    ),
                    help=metric.get("help"),
                )


def information_card(
    title: str,
    description: str,
    icon: str = "",
) -> None:
    """Render a reusable informational card."""

    heading = escape(f"{icon} {title}".strip())
    description = escape(description)

    st.markdown(
        f"""
        <div class="ah-card">
            <div class="ah-card-title">
                {heading}
            </div>
            <div class="ah-card-description">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(
    title: str = "No results available",
    description: str = "",
) -> None:
    """Display an empty state."""

    with st.container(border=True):

        st.markdown(f"**{title}**")

        if description:
            st.caption(description)


def status_message(
    message: str,
    status: str = "info",
) -> None:
    """Render a status message."""

    renderers = {
        "success": st.success,
        "warning": st.warning,
        "error": st.error,
        "info": st.info,
    }

    renderer = renderers.get(status, st.info)

    renderer(message)


def render_dataframe(
    dataframe: Any,
    height: int = 350,
    column_config: dict | None = None,
) -> None:
    """Render a dataframe with empty-state handling."""

    if dataframe is None or dataframe.empty:

        empty_state(
            "No records available",
            "There is no data to display.",
        )

        return

    safe_dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True,
        height=height,
        column_config=column_config,
    )


def render_sidebar_brand() -> None:
    """Render application branding in the sidebar."""

    with st.sidebar:

        st.markdown(
            """
            <div class="ah-brand">
                Ask Himanshu
            </div>
            <div class="ah-brand-subtitle">
                Interactive Data Science Portfolio
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()


def render_sidebar_footer() -> None:
    """Render sidebar contact links."""

    with st.sidebar:

        st.divider()

        st.markdown(
            "[GitHub](https://github.com/Himanshu-hub21)"
            " Â· "
            "[LinkedIn](https://www.linkedin.com/in/"
            "himanshuramtekehr21/)"
        )

        st.markdown(
            "[Contact](mailto:hsramteke21@gmail.com)"
        )

        st.caption(f"Version {APP_VERSION}")


def render_footer() -> None:
    """Render a consistent application footer."""

    st.markdown(
        f"""
        <div class="ah-footer">
            {escape(APP_NAME)} Â· Version {escape(APP_VERSION)}
            <br>
            Built with Python, Streamlit and Machine Learning
        </div>
        """,
        unsafe_allow_html=True,
    )

