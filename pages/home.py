
"""
Ask Himanshu — Professional landing page.
"""

import streamlit as st

from src.ui.components import (
    metric_cards,
    section_header,
    information_card,
)

from src.ui.services import get_backend_information


# ==========================================================
# HERO SECTION
# ==========================================================

st.html(
    """
    <div style="padding: 24px 0 20px 0;">

        <div style="
            color: #60A5FA;
            font-size: 13px;
            font-weight: 600;
            letter-spacing: 2px;
            margin-bottom: 18px;
        ">
            DATA SCIENCE · MACHINE LEARNING · AI
        </div>

        <div style="
            font-size: clamp(30px, 4vw, 52px);
            font-weight: 750;
            letter-spacing: -1.5px;
            line-height: 1.2;
            color: #E2E8F0;
        ">
            Hi, I'm Himanshu Ramteke.
        </div>

        <div style="
            font-size: 24px;
            color: #60A5FA;
            font-weight: 600;
            margin-top: 12px;
        ">
            Associate Data Scientist
        </div>

        <div style="
            font-size: 16px;
            color: #94A3B8;
            line-height: 1.8;
            max-width: 850px;
            margin-top: 18px;
        ">
            Building intelligent forecasting solutions,
            machine learning systems and data-driven
            applications for real-world business problems.
            <br><br>
            Currently working at Aera Technology,
            focusing on forecasting, supply chain analytics
            and customer-facing data science solutions.
        </div>

    </div>
    """
)


col1, col2, col3, col4 = st.columns(4)

with col1:

    if st.button(
        "Explore my portfolio",
        type="primary",
        use_container_width=True,
        key="home_portfolio",
    ):

        st.switch_page(
            "pages/professional_portfolio.py"
        )


with col2:

    if st.button(
        "Ask my AI Assistant",
        use_container_width=True,
        key="home_assistant",
    ):

        st.switch_page(
            "pages/ai_assistant.py"
        )


with col3:

    st.link_button(
        "GitHub",
        "https://github.com/Himanshu-hub21",
        use_container_width=True,
    )


with col4:

    st.link_button(
        "LinkedIn",
        "https://www.linkedin.com/in/himanshuramtekehr21/",
        use_container_width=True,
    )


st.divider()


# ==========================================================
# PROFESSIONAL HIGHLIGHTS
# ==========================================================

backend = get_backend_information()


metric_cards(
    [
        {
            "label": "Professional experience",
            "value": "2+ years",
        },
        {
            "label": "Forecasting models",
            "value": backend["available_models"],
        },
        {
            "label": "Forecasting project scale",
            "value": "80M+ rows",
            "help": (
                "Historical logistics forecasting "
                "project experience."
            ),
        },
        {
            "label": "Location",
            "value": "Pune, India",
        },
    ],
    columns=4,
)


st.divider()


# ==========================================================
# ABOUT ME
# ==========================================================

section_header("About me")


st.markdown(
    """
I am a Data Scientist with a background in Artificial
Intelligence and Data Science, combining experience in
machine learning, statistical forecasting, business
analytics and logistics.

My professional interests include developing reliable
forecasting solutions, automating analytical workflows,
understanding business problems and translating data
into actionable insights.

This portfolio brings together my professional experience,
research, technical projects and interactive demonstrations
of applied data science.
"""
)


col1, col2, col3 = st.columns(3)


with col1:

    information_card(
        title="Machine Learning",
        description=(
            "Predictive modeling, feature engineering, "
            "model evaluation and practical ML applications."
        ),
        icon="🧠",
    )


with col2:

    information_card(
        title="Time Series Forecasting",
        description=(
            "Statistical forecasting, foundation models, "
            "backtesting and demand analysis."
        ),
        icon="📈",
    )


with col3:

    information_card(
        title="Supply Chain Analytics",
        description=(
            "Logistics, demand forecasting, operational "
            "analytics and data-driven decision-making."
        ),
        icon="🚚",
    )


st.divider()


# ==========================================================
# PROFESSIONAL JOURNEY
# ==========================================================

section_header(
    "Professional journey",
    "Experience across data science and analytics.",
)


experience = [
    {
        "company": "Aera Technology",
        "role": "Associate Data Scientist",
        "period": "June 2026 — Present",
        "description": (
            "Customer-facing data science, forecasting "
            "solutions and supply chain analytics."
        ),
        "current": True,
    },
    {
        "company": "Xpressbees",
        "role": "Data Analyst",
        "period": "June 2024 — May 2026",
        "description": (
            "Logistics analytics, machine learning, "
            "forecasting, business intelligence "
            "and workflow automation."
        ),
        "current": False,
    },
    {
        "company": "Elliot Systems",
        "role": "Internship",
        "period": "October 2023 — May 2024",
        "description": (
            "Early professional experience in "
            "data science and analytics."
        ),
        "current": False,
    },
]


for item in experience:

    with st.container(border=True):

        left, right = st.columns([3, 1])

        with left:

            st.markdown(
                f"### {item['company']}"
            )

            st.markdown(
                f"**{item['role']}**"
            )

        with right:

            st.caption(item["period"])

            if item["current"]:

                st.markdown(
                    ":green[● Current role]"
                )

        st.markdown(
            item["description"]
        )


st.page_link(
    "pages/professional_portfolio.py",
    label="View complete professional portfolio",
    icon=":material/arrow_forward:",
)


st.divider()


# ==========================================================
# INTERACTIVE APPLICATIONS
# ==========================================================

section_header(
    "Explore my interactive applications",
    (
        "Practical demonstrations of machine learning, "
        "artificial intelligence and forecasting."
    ),
)


modules = [
    {
        "title": "AI Assistant",
        "icon": "🤖",
        "description": (
            "A retrieval-augmented generation assistant "
            "that answers questions about my professional "
            "experience, technical skills and research."
        ),
        "technology": (
            "RAG · Pinecone · FastEmbed · Groq"
        ),
        "page": "pages/ai_assistant.py",
    },
    {
        "title": "Forecasting Studio",
        "icon": "📈",
        "description": (
            "An end-to-end forecasting platform supporting "
            "multiple time series, configurable models, "
            "rolling backtesting and downloadable forecasts."
        ),
        "technology": (
            "StatsForecast · Chronos · Python"
        ),
        "page": "pages/forecasting_studio.py",
    },
    {
        "title": "Model Arena",
        "icon": "🏆",
        "description": (
            "Compare forecasting algorithms, evaluate "
            "accuracy, inspect model rankings and "
            "understand champion selection."
        ),
        "technology": (
            "Backtesting · WMAPE · MAE · RMSE · MASE"
        ),
        "page": "pages/model_arena.py",
    },
    {
        "title": "Time Series Lab",
        "icon": "📊",
        "description": (
            "Analyze demand patterns, trends, seasonality, "
            "stationarity and forecasting errors through "
            "interactive visualizations."
        ),
        "technology": (
            "STL · ACF · ADF · ADI · CV²"
        ),
        "page": "pages/time_series_lab.py",
    },
    {
        "title": "Professional Portfolio",
        "icon": "💼",
        "description": (
            "Explore my professional experience, "
            "technical skills, education, projects "
            "and research contributions."
        ),
        "technology": (
            "Experience · Projects · Research"
        ),
        "page": "pages/professional_portfolio.py",
    },
    {
        "title": "Knowledge Hub",
        "icon": "📚",
        "description": (
            "Explore forecasting concepts, model "
            "methodologies, evaluation metrics and "
            "applied machine learning techniques."
        ),
        "technology": (
            "Forecasting · Machine Learning · Analytics"
        ),
        "page": "pages/knowledge_hub.py",
    },
]


for start in range(0, len(modules), 2):

    columns = st.columns(2)

    for column, module in zip(
        columns,
        modules[start:start + 2],
    ):

        with column:

            with st.container(border=True):

                st.markdown(
                    f"### {module['icon']} "
                    f"{module['title']}"
                )

                st.markdown(
                    module["description"]
                )

                st.caption(
                    module["technology"]
                )

                st.page_link(
                    module["page"],
                    label=f"Explore {module['title']}",
                    icon=":material/arrow_forward:",
                )


st.divider()


# ==========================================================
# TECHNOLOGY STACK
# ==========================================================

section_header(
    "Technology stack",
    "Technologies powering this portfolio application.",
)


stack = {
    "Programming & Data": [
        "Python",
        "Pandas",
        "NumPy",
    ],
    "Forecasting & Analytics": [
        "StatsForecast",
        "Statsmodels",
        "Chronos-Bolt",
        "PyTorch",
    ],
    "Generative AI & Retrieval": [
        "Groq",
        "Pinecone",
        "FastEmbed",
        "BGE Embeddings",
    ],
    "Application & Visualization": [
        "Streamlit",
        "Plotly",
        "Pydantic",
        "uv",
    ],
}


columns = st.columns(4)


for column, (category, technologies) in zip(
    columns,
    stack.items(),
):

    with column:

        with st.container(border=True):

            st.markdown(
                f"**{category}**"
            )

            for technology in technologies:

                st.markdown(
                    f":blue-background[{technology}]"
                )


st.divider()


# ==========================================================
# ENGINEERING HIGHLIGHTS
# ==========================================================

section_header(
    "Engineering behind the platform",
    (
        "Designed around modularity, reproducibility "
        "and reliable model evaluation."
    ),
)


col1, col2 = st.columns(2)


with col1:

    information_card(
        title="Reliable model evaluation",
        description=(
            "Rolling-origin backtesting, independent "
            "holdout evaluation and per-series "
            "champion model selection."
        ),
    )

    information_card(
        title="Resource-aware architecture",
        description=(
            "Lazy model loading, CPU-compatible inference "
            "and configurable workload limits."
        ),
    )


with col2:

    information_card(
        title="Privacy-conscious design",
        description=(
            "Session-isolated forecasting datasets "
            "and restricted personal information "
            "in professional knowledge retrieval."
        ),
    )

    information_card(
        title="Modular engineering",
        description=(
            "Separate forecasting, analytics, retrieval, "
            "validation, export and presentation layers."
        ),
    )


with st.expander("Development validation"):

    metric_cards(
        [
            {
                "label": "Backend integration checks",
                "value": "109/109",
            },
            {
                "label": "UI foundation checks",
                "value": "46/46",
            },
            {
                "label": "Implemented model categories",
                "value": 3,
            },
        ],
        columns=3,
    )

    st.caption(
        "Results from local development tests. "
        "These checks do not represent a production "
        "security or reliability certification."
    )


st.divider()


# ==========================================================
# CONTACT
# ==========================================================

section_header(
    "Let's connect",
    (
        "Interested in data science, machine learning, "
        "forecasting or professional collaboration?"
    ),
)


col1, col2, col3 = st.columns(3)


with col1:

    st.link_button(
        "Connect on LinkedIn",
        "https://www.linkedin.com/in/himanshuramtekehr21/",
        use_container_width=True,
    )


with col2:

    st.link_button(
        "Explore GitHub",
        "https://github.com/Himanshu-hub21",
        use_container_width=True,
    )


with col3:

    st.markdown("**Email**")

    st.markdown(
        "[hsramteke21@gmail.com]"
        "(mailto:hsramteke21@gmail.com)"
    )


st.caption(
    "This is an independent personal portfolio "
    "and is not an official product of my employers."
)
