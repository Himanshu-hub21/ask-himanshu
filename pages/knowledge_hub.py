
"""
Ask Himanshu — Knowledge Hub.

Interactive educational resources for forecasting,
time series analysis and supply chain analytics.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.components import (
    page_header,
    section_header,
    metric_cards,
    format_number,
    format_percentage,
)

from src.ui.safe_display import safe_dataframe

from src.ui.theme import (
    style_plotly_figure,
    get_plotly_config,
)

from src.forecasting.metrics import ForecastMetrics

from src.ui.knowledge_content import (
    MODEL_ARTICLES,
    METRIC_ARTICLES,
    CONCEPT_ARTICLES,
    DEMAND_ARTICLES,
    SUPPLY_CHAIN_ARTICLES,
    METHODOLOGY_STEPS,
    REFERENCES,
    search_articles,
    get_knowledge_summary,
)


# ==========================================================
# UTILITIES
# ==========================================================

def render_chart(figure, key, height=400):

    figure = style_plotly_figure(
        figure,
        height=height,
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config=get_plotly_config(),
        key=key,
    )


def parse_numeric_values(text):

    values = [
        value.strip()
        for value in text.split(",")
    ]

    if not values or any(
        not value for value in values
    ):
        raise ValueError(
            "Enter comma-separated numeric values."
        )

    if len(values) > 100:
        raise ValueError(
            "Maximum 100 values are supported."
        )

    try:

        result = np.asarray(
            values,
            dtype=float,
        )

    except ValueError:

        raise ValueError(
            "All values must be numeric."
        )

    if not np.isfinite(result).all():

        raise ValueError(
            "Values must be finite."
        )

    return result


def calculate_recursive_ma(
    history,
    horizon,
    window=6,
):

    values = np.asarray(
        history,
        dtype=float,
    )

    if values.ndim != 1:
        raise ValueError(
            "History must be one-dimensional."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "History must contain finite values."
        )

    if (
        not isinstance(window, (int, np.integer))
        or window < 1
    ):
        raise ValueError(
            "Window must be a positive integer."
        )

    if (
        not isinstance(horizon, (int, np.integer))
        or not 1 <= horizon <= 100
    ):
        raise ValueError(
            "Horizon must be between 1 and 100."
        )

    if len(values) < window:
        raise ValueError(
            f"At least {window} values are required."
        )

    working = values.tolist()

    predictions = []
    records = []

    for step in range(1, horizon + 1):

        current_window = working[-window:]

        prediction = float(
            np.mean(current_window)
        )

        predictions.append(prediction)

        records.append({
            "forecast_step": step,
            "window_values": ", ".join(
                f"{value:.4f}"
                for value in current_window
            ),
            "forecast": prediction,
        })

        working.append(prediction)

    return (
        np.asarray(predictions),
        pd.DataFrame(records),
    )


# ==========================================================
# ARTICLE RENDERING
# ==========================================================

def render_article(article):

    with st.expander(article["title"]):

        st.write(
            article["description"]
        )

        if article.get("formula"):

            st.latex(
                article["formula"]
            )

        if article.get("formula_note"):

            st.caption(
                article["formula_note"]
            )

        if article.get("application"):

            st.markdown(
                "**Practical application**"
            )

            st.write(
                article["application"]
            )


def render_model_article(article):

    with st.expander(
        article["title"]
    ):

        st.caption(
            f"{article['category']} · "
            f"{article['implementation']}"
        )

        st.write(
            article["description"]
        )

        st.latex(
            article["formula"]
        )

        if article.get("formula_note"):

            st.caption(
                article["formula_note"]
            )

        st.markdown(
            "**Minimum history**"
        )

        st.write(
            article["minimum_history"]
        )

        st.markdown(
            "**Suitable use cases**"
        )

        for item in article["best_for"]:

            st.write("• " + item)

        left, right = st.columns(2)

        with left:

            st.markdown("**Advantages**")

            for item in article["advantages"]:

                st.write("• " + item)

        with right:

            st.markdown("**Limitations**")

            for item in article["limitations"]:

                st.write("• " + item)

        if article.get("url"):

            st.markdown(
                f"[{article['reference']}]"
                f"({article['url']})"
            )


# ==========================================================
# MODEL ENCYCLOPEDIA
# ==========================================================

def render_recursive_ma_demo():

    section_header(
        "Recursive moving average demonstration",
        (
            "Explore how forecasted values "
            "are reused in subsequent predictions."
        ),
    )

    history_text = st.text_input(
        "Historical values",
        value="100,120,140,160,180,200",
        max_chars=2000,
        key="knowledge_ma_history",
    )

    horizon = st.slider(
        "Forecast horizon",
        min_value=1,
        max_value=24,
        value=6,
        key="knowledge_ma_horizon",
    )

    try:

        history = parse_numeric_values(
            history_text
        )

        predictions, calculations = (
            calculate_recursive_ma(
                history,
                horizon=horizon,
                window=6,
            )
        )

    except ValueError as error:

        st.warning(str(error))

        return

    metric_cards(
        [
            {
                "label": "First forecast",
                "value": format_number(
                    predictions[0]
                ),
            },
            {
                "label": "Final forecast",
                "value": format_number(
                    predictions[-1]
                ),
            },
            {
                "label": "Moving average window",
                "value": 6,
            },
        ],
        columns=3,
    )

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=np.arange(
                1,
                len(history) + 1,
            ),
            y=history,
            mode="lines+markers",
            name="Historical",
            line={"color": "#3B82F6"},
        )
    )

    figure.add_trace(
        go.Scatter(
            x=np.arange(
                len(history),
                len(history) + horizon + 1,
            ),
            y=np.concatenate(
                [history[-1:], predictions]
            ),
            mode="lines+markers",
            name="Recursive 6MA",
            line={
                "color": "#10B981",
                "dash": "dash",
            },
        )
    )

    figure.update_layout(
        xaxis_title="Period",
        yaxis_title="Value",
    )

    render_chart(
        figure,
        key="knowledge_ma_chart",
    )

    safe_dataframe(
        calculations,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Each new forecast is appended to "
        "the working history. No future actual "
        "observations are used."
    )


def render_model_encyclopedia():

    section_header(
        "Forecasting model encyclopedia",
        (
            "Mathematical foundations, use cases "
            "and limitations of implemented models."
        ),
    )

    left, right = st.columns([2, 1])

    with left:

        query = st.text_input(
            "Search forecasting models",
            placeholder="Search ARIMA, seasonal, demand...",
            key="knowledge_model_search",
        )

    with right:

        category = st.selectbox(
            "Model category",
            options=[
                "All",
                "Baseline",
                "Statistical",
                "Foundation",
            ],
            key="knowledge_model_category",
        )

    articles = search_articles(
        MODEL_ARTICLES,
        query,
    )

    if category != "All":

        articles = [
            article
            for article in articles
            if article["category"] == category
        ]

    st.caption(
        f"{len(articles)} models found"
    )

    if not articles:

        st.info(
            "No matching models found."
        )

    for article in articles:

        render_model_article(article)

    st.divider()

    render_recursive_ma_demo()


# ==========================================================
# METRIC CALCULATOR
# ==========================================================

def render_metric_calculator():

    section_header(
        "Interactive forecast accuracy calculator",
        (
            "Compare actual and predicted values "
            "using the application's forecasting metrics."
        ),
    )

    left, right = st.columns(2)

    with left:

        actual_text = st.text_input(
            "Actual values",
            value="100,120,80,150,200",
            max_chars=2000,
            key="knowledge_actual",
        )

    with right:

        predicted_text = st.text_input(
            "Forecast values",
            value="110,115,90,140,190",
            max_chars=2000,
            key="knowledge_predicted",
        )

    with st.expander(
        "MASE configuration"
    ):

        history_text = st.text_input(
            "Training history",
            value="80,90,100,110,120,130",
            max_chars=2000,
            key="knowledge_metric_history",
        )

        season_length = st.number_input(
            "Seasonal scaling period",
            min_value=1,
            max_value=366,
            value=1,
            step=1,
            key="knowledge_metric_season",
        )

    try:

        actual = parse_numeric_values(
            actual_text
        )

        predicted = parse_numeric_values(
            predicted_text
        )

        history = parse_numeric_values(
            history_text
        )

        if len(actual) != len(predicted):

            raise ValueError(
                "Actual and forecast values "
                "must have equal lengths."
            )

        metrics = ForecastMetrics.calculate(
            actual=actual,
            predicted=predicted,
            training_history=history,
            season_length=int(season_length),
        )

    except ValueError as error:

        st.warning(str(error))

        return

    metric_cards(
        [
            {
                "label": "MAE",
                "value": format_number(
                    metrics["mae"]
                ),
            },
            {
                "label": "MAPE",
                "value": format_percentage(
                    metrics["mape"]
                ),
            },
            {
                "label": "WMAPE",
                "value": format_percentage(
                    metrics["wmape"]
                ),
            },
        ],
        columns=3,
    )

    metric_cards(
        [
            {
                "label": "RMSE",
                "value": format_number(
                    metrics["rmse"]
                ),
            },
            {
                "label": "MASE",
                "value": format_number(
                    metrics["mase"]
                ),
            },
            {
                "label": "Bias",
                "value": format_number(
                    metrics["bias"]
                ),
            },
        ],
        columns=3,
    )

    if np.any(actual == 0):

        st.warning(
            "Zero actuals are excluded from MAPE. "
            "They remain included in MAE and RMSE."
        )

    if np.sum(np.abs(actual)) == 0:

        st.warning(
            "WMAPE is undefined because total "
            "absolute actual demand is zero."
        )

    data = pd.DataFrame({
        "period": np.arange(
            1,
            len(actual) + 1,
        ),
        "actual": actual,
        "forecast": predicted,
        "error": predicted - actual,
        "absolute_error": np.abs(
            predicted - actual
        ),
    })

    figure = go.Figure()

    for column, color in [
        ("actual", "#3B82F6"),
        ("forecast", "#10B981"),
    ]:

        figure.add_trace(
            go.Scatter(
                x=data["period"],
                y=data[column],
                name=column.title(),
                mode="lines+markers",
                line={"color": color},
            )
        )

    figure.update_layout(
        xaxis_title="Period",
        yaxis_title="Value",
    )

    render_chart(
        figure,
        key="knowledge_metric_chart",
    )

    safe_dataframe(
        data,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Bias is calculated as forecast minus actual. "
        "Undefined metrics are displayed as N/A."
    )


def render_evaluation_metrics():

    section_header(
        "Forecast evaluation metrics"
    )

    for article in METRIC_ARTICLES:

        with st.expander(
            article["title"]
        ):

            st.write(
                article["description"]
            )

            st.latex(
                article["formula"]
            )

            st.write(
                "**Interpretation:** "
                + article["interpretation"]
            )

            st.write(
                "**Unit:** "
                + article["unit"]
            )

            st.write(
                "**Advantages:** "
                + article["advantages"]
            )

            st.write(
                "**Limitations:** "
                + article["limitations"]
            )

    st.divider()

    render_metric_calculator()


# ==========================================================
# TIME SERIES CONCEPTS
# ==========================================================

def render_time_series_concepts():

    section_header(
        "Time series fundamentals"
    )

    query = st.text_input(
        "Search time series concepts",
        placeholder="Search ACF, trend, stationarity...",
        key="knowledge_concept_search",
    )

    articles = search_articles(
        CONCEPT_ARTICLES,
        query,
    )

    st.caption(
        f"{len(articles)} concepts found"
    )

    if not articles:

        st.info(
            "No matching concepts found."
        )

    for article in articles:

        render_article(article)

    st.divider()

    section_header(
        "Interactive time series components"
    )

    left, middle, right = st.columns(3)

    with left:

        trend = st.slider(
            "Trend strength (slope)",
            min_value=-2.0,
            max_value=3.0,
            value=0.8,
            step=0.1,
            key="knowledge_trend",
        )

    with middle:

        amplitude = st.slider(
            "Seasonal amplitude",
            min_value=0,
            max_value=50,
            value=20,
            key="knowledge_seasonality",
        )

    with right:

        noise = st.slider(
            "Noise standard deviation",
            min_value=0,
            max_value=30,
            value=5,
            key="knowledge_noise",
        )

    periods = np.arange(60)

    rng = np.random.default_rng(42)

    trend_component = (
        100 + trend * periods
    )

    seasonal_component = (
        amplitude
        * np.sin(
            2 * np.pi * periods / 12
        )
    )

    residual_component = (
        rng.normal(0, 1, len(periods))
        * noise
    )

    observed = (
        trend_component
        + seasonal_component
        + residual_component
    )

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=periods,
            y=observed,
            name="Observed",
            line={"color": "#3B82F6"},
        )
    )

    figure.add_trace(
        go.Scatter(
            x=periods,
            y=trend_component,
            name="Underlying trend",
            line={
                "color": "#10B981",
                "dash": "dash",
            },
        )
    )

    figure.update_layout(
        xaxis_title="Period",
        yaxis_title="Synthetic demand",
    )

    render_chart(
        figure,
        key="knowledge_components_chart",
    )

    st.caption(
        "This demonstration uses synthetic "
        "additive components and a fixed random seed. "
        "It is not a fitted decomposition."
    )


# ==========================================================
# DEMAND CLASSIFICATION
# ==========================================================

def render_demand_classification():

    section_header(
        "Demand classification",
        (
            "Understand the relationship between "
            "demand occurrence and demand variability."
        ),
    )

    st.latex(
        r"ADI=\frac{N}{N_{positive}}"
    )

    st.latex(
        r"CV^2="
        r"\left(\frac{\sigma_{positive}}"
        r"{\mu_{positive}}\right)^2"
    )

    safe_dataframe(
        pd.DataFrame(DEMAND_ARTICLES),
        use_container_width=True,
        hide_index=True,
    )

    left, right = st.columns(2)

    with left:

        adi = st.slider(
            "Average demand interval",
            min_value=1.0,
            max_value=10.0,
            value=2.5,
            step=0.01,
            key="knowledge_adi",
        )

    with right:

        cv2 = st.slider(
            "Squared coefficient of variation",
            min_value=0.0,
            max_value=3.0,
            value=0.25,
            step=0.01,
            key="knowledge_cv2",
        )

    if adi < 1.32:

        pattern = (
            "Smooth"
            if cv2 < 0.49
            else "Erratic"
        )

    else:

        pattern = (
            "Intermittent"
            if cv2 < 0.49
            else "Lumpy"
        )

    selected = next(
        article
        for article in DEMAND_ARTICLES
        if article["title"] == pattern
    )

    metric_cards(
        [
            {
                "label": "Demand pattern",
                "value": pattern,
            },
            {
                "label": "ADI",
                "value": format_number(adi),
            },
            {
                "label": "CV²",
                "value": format_number(cv2),
            },
        ],
        columns=3,
    )

    from src.ui.time_series_demand import (
        build_classification_chart,
    )

    figure = build_classification_chart(
        adi,
        cv2,
    )

    if figure is not None:

        render_chart(
            figure,
            key="knowledge_demand_chart",
        )

    st.write(
        selected["description"]
    )

    st.markdown(
        "**Candidate models:** "
        + selected["candidates"]
    )

    st.caption(
        "ADI and CV² thresholds are diagnostic "
        "heuristics. Backtesting determines "
        "which model performs best."
    )


# ==========================================================
# SUPPLY CHAIN ANALYTICS
# ==========================================================

def render_supply_chain():

    section_header(
        "Supply chain analytics",
        (
            "Connect forecasting concepts "
            "with operational planning decisions."
        ),
    )

    query = st.text_input(
        "Search supply chain concepts",
        placeholder="Search inventory, lead time, planning...",
        key="knowledge_supply_search",
    )

    articles = search_articles(
        SUPPLY_CHAIN_ARTICLES,
        query,
    )

    st.caption(
        f"{len(articles)} concepts found"
    )

    if not articles:

        st.info(
            "No matching concepts found."
        )

    for article in articles:

        render_article(article)

    st.divider()

    section_header(
        "Illustrative inventory planning calculator"
    )

    left, right = st.columns(2)

    with left:

        daily_demand = st.number_input(
            "Average daily demand",
            min_value=0.0,
            max_value=1_000_000.0,
            value=100.0,
            key="knowledge_daily_demand",
        )

        demand_sd = st.number_input(
            "Daily demand standard deviation",
            min_value=0.0,
            max_value=1_000_000.0,
            value=20.0,
            key="knowledge_demand_sd",
        )

    with right:

        lead_time = st.number_input(
            "Lead time (days)",
            min_value=1,
            max_value=365,
            value=7,
            key="knowledge_lead_time",
        )

        service_level = st.selectbox(
            "Target cycle service level",
            options=[90, 95, 97.5, 99],
            index=1,
            key="knowledge_service_level",
        )

    from scipy.stats import norm

    z_score = norm.ppf(
        service_level / 100
    )

    safety_stock = (
        z_score
        * demand_sd
        * np.sqrt(lead_time)
    )

    expected_demand = (
        daily_demand * lead_time
    )

    reorder_point = (
        expected_demand + safety_stock
    )

    metric_cards(
        [
            {
                "label": "Lead-time demand",
                "value": format_number(
                    expected_demand
                ),
            },
            {
                "label": "Safety stock",
                "value": format_number(
                    safety_stock
                ),
            },
            {
                "label": "Reorder point",
                "value": format_number(
                    reorder_point
                ),
            },
        ],
        columns=3,
    )

    st.warning(
        "Educational calculation only. Assumes "
        "constant lead time, independent daily "
        "demand and normally distributed lead-time "
        "demand. Cycle service level is not fill rate."
    )


# ==========================================================
# FORECASTING METHODOLOGY
# ==========================================================

def render_methodology():

    section_header(
        "End-to-end forecasting methodology",
        (
            "The workflow implemented in "
            "our Forecasting Studio."
        ),
    )

    for index, step in enumerate(
        METHODOLOGY_STEPS,
        start=1,
    ):

        with st.container(border=True):

            st.markdown(
                f"**{index:02d}. {step['title']}**"
            )

            st.write(
                step["description"]
            )

    st.divider()

    section_header(
        "Chronological evaluation"
    )

    figure = go.Figure()

    folds = [
        ("Fold 1", 1, 24, 25, 30),
        ("Fold 2", 1, 30, 31, 36),
        ("Fold 3", 1, 36, 37, 42),
    ]

    for index, (
        name,
        train_start,
        train_end,
        valid_start,
        valid_end,
    ) in enumerate(folds):

        figure.add_trace(
            go.Bar(
                y=[name],
                x=[
                    train_end
                    - train_start
                    + 1
                ],
                base=[train_start - 1],
                orientation="h",
                name="Training",
                marker_color="#3B82F6",
                showlegend=index == 0,
            )
        )

        figure.add_trace(
            go.Bar(
                y=[name],
                x=[
                    valid_end
                    - valid_start
                    + 1
                ],
                base=[valid_start - 1],
                orientation="h",
                name="Validation",
                marker_color="#F59E0B",
                showlegend=index == 0,
            )
        )

    figure.add_trace(
        go.Bar(
            y=["Independent holdout"],
            x=[42],
            base=[0],
            orientation="h",
            name="Available training",
            marker_color="#3B82F6",
            showlegend=False,
        )
    )

    figure.add_trace(
        go.Bar(
            y=["Independent holdout"],
            x=[6],
            base=[42],
            orientation="h",
            name="Reserved holdout",
            marker_color="#10B981",
        )
    )

    figure.update_layout(
        barmode="overlay",
        xaxis_title="Historical periods",
        yaxis={
            "autorange": "reversed",
        },
    )

    render_chart(
        figure,
        key="knowledge_backtesting_chart",
    )

    st.caption(
        "Illustrative expanding-window backtesting. "
        "The independent holdout is not used "
        "for champion selection."
    )

    st.info(
        "After holdout evaluation, the selected "
        "champion is refitted using the complete "
        "available history for future forecasting."
    )


# ==========================================================
# REFERENCES
# ==========================================================

def render_references():

    section_header(
        "Learning resources"
    )

    for reference in REFERENCES:

        with st.container(border=True):

            st.markdown(
                f"**{reference['title']}**"
            )

            st.write(
                reference["description"]
            )

            st.markdown(
                f"[Open resource]"
                f"({reference['url']})"
            )


# ==========================================================
# MAIN PAGE
# ==========================================================

page_header(
    title="Knowledge Hub",
    description=(
        "Explore forecasting models, mathematical "
        "foundations, time series diagnostics "
        "and supply chain analytics."
    ),
    icon="📚",
)

summary = get_knowledge_summary()

metric_cards(
    [
        {
            "label": "Forecasting models",
            "value": summary["models"],
        },
        {
            "label": "Evaluation metrics",
            "value": summary["metrics"],
        },
        {
            "label": "Time series concepts",
            "value": summary[
                "time_series_concepts"
            ],
        },
        {
            "label": "Supply chain concepts",
            "value": summary[
                "supply_chain_concepts"
            ],
        },
    ],
    columns=4,
)

selected_view = st.radio(
    "Explore knowledge",
    options=[
        "Model encyclopedia",
        "Evaluation metrics",
        "Time series concepts",
        "Demand classification",
        "Supply chain analytics",
        "Forecasting methodology",
        "Learning resources",
    ],
    horizontal=True,
    key="knowledge_selected_view",
)

st.divider()

if selected_view == "Model encyclopedia":

    render_model_encyclopedia()

elif selected_view == "Evaluation metrics":

    render_evaluation_metrics()

elif selected_view == "Time series concepts":

    render_time_series_concepts()

elif selected_view == "Demand classification":

    render_demand_classification()

elif selected_view == "Supply chain analytics":

    render_supply_chain()

elif selected_view == "Forecasting methodology":

    render_methodology()

else:

    render_references()

st.divider()

st.caption(
    "Knowledge Hub v"
    + summary["version"]
    + " · Curated educational content · "
    "No external AI inference required."
)
