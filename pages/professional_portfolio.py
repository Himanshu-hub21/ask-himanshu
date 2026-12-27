
"""
Ask Himanshu — Professional Portfolio.

Recruiter-facing professional experience, projects,
technical skills, research, education and achievements.
"""

from html import escape

import streamlit as st

from src.ui.components import (
    page_header,
    metric_cards,
    section_header,
)


# ==========================================================
# PROFESSIONAL PROFILE
# ==========================================================

page_header(
    title="Professional Portfolio",
    description=(
        "Professional experience, technical expertise, "
        "projects and research contributions."
    ),
    icon="💼",
)


st.html(
    """
    <div style="
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 24px;
        padding: 24px;
        background: #131D2E;
        border: 1px solid #263449;
        border-radius: 14px;
        margin-bottom: 20px;
    ">
        <div style="
            width: 90px;
            height: 90px;
            border-radius: 16px;
            background: #203758;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 34px;
            font-weight: 700;
            color: #60A5FA;
        ">
            HR
        </div>

        <div>
            <div style="
                font-size: 30px;
                font-weight: 700;
                color: #E2E8F0;
            ">
                Himanshu Ramteke
            </div>

            <div style="
                font-size: 19px;
                color: #60A5FA;
                margin-top: 6px;
            ">
                Associate Data Scientist
            </div>

            <div style="
                color: #94A3B8;
                margin-top: 8px;
            ">
                Aera Technology · Pune, India
            </div>

            <div style="
                color: #94A3B8;
                margin-top: 6px;
            ">
                Machine Learning · Forecasting ·
                Supply Chain Analytics · Generative AI
            </div>
        </div>
    </div>
    """
)


col1, col2, col3 = st.columns(3)

with col1:

    st.link_button(
        "LinkedIn",
        "https://www.linkedin.com/in/himanshuramtekehr21/",
        use_container_width=True,
    )

with col2:

    st.link_button(
        "GitHub",
        "https://github.com/Himanshu-hub21",
        use_container_width=True,
    )

with col3:

    if st.button(
        "Ask about my experience",
        type="primary",
        use_container_width=True,
    ):

        st.switch_page("pages/ai_assistant.py")


st.divider()


metric_cards(
    [
        {
            "label": "Professional experience",
            "value": "3+ years",
        },
        {
            "label": "Forecasting project",
            "value": "Univariate and Multivariate",
        },
        {
            "label": "BI dashboards",
            "value": "80+ Quicksight",
        },
        {
            "label": "Current domain",
            "value": "Time Series Forecasting",
        },
    ],
    columns=4,
)


st.divider()


# ==========================================================
# REUSABLE LOCAL COMPONENTS
# ==========================================================

def render_tags(tags: list[str]) -> None:
    """Render escaped technology tags."""

    elements = []

    for tag in tags:

        elements.append(
            f"""
            <span style="
                display: inline-block;
                background: #1E3554;
                color: #93C5FD;
                border: 1px solid #29476B;
                padding: 5px 11px;
                border-radius: 6px;
                font-size: 12px;
                margin: 3px;
            ">
                {escape(tag)}
            </span>
            """
        )

    st.html(
        "<div style='margin: 8px 0;'>"
        + "".join(elements)
        + "</div>"
    )


def render_bullets(items: list[str]) -> None:
    """Render a list of professional highlights."""

    st.markdown(
        "\n".join(
            f"- {item}"
            for item in items
        )
    )


def render_experience(
    company: str,
    role: str,
    period: str,
    description: str,
    responsibilities: list[str],
    technologies: list[str],
    current: bool = False,
) -> None:
    """Render a professional experience card."""

    with st.container(border=True):

        left, right = st.columns([3, 1])

        with left:

            st.markdown(f"### {company}")
            st.markdown(f"**{role}**")

        with right:

            st.caption(period)

            if current:

                st.markdown(
                    ":green[● Current role]"
                )

        st.markdown(description)

        if responsibilities:

            st.markdown(
                "**Responsibilities and contributions**"
            )

            render_bullets(responsibilities)

        if technologies:

            render_tags(technologies)


def render_project(
    title: str,
    category: str,
    description: str,
    contributions: list[str],
    technologies: list[str],
    highlights: list[dict] | None = None,
) -> None:
    """Render a detailed project card."""

    with st.container(border=True):

        st.markdown(f"### {title}")

        st.caption(category)

        st.markdown(description)

        if highlights:

            metric_cards(
                highlights,
                columns=min(len(highlights), 3),
            )

        if contributions:

            st.markdown("**Key contributions**")

            render_bullets(contributions)

        render_tags(technologies)


# ==========================================================
# PORTFOLIO NAVIGATION
# ==========================================================

(
    experience_tab,
    projects_tab,
    skills_tab,
    research_tab,
    education_tab,
    achievements_tab,
) = st.tabs(
    [
        "💼 Experience",
        "🚀 Projects",
        "🛠️ Technical Skills",
        "📄 Research",
        "🎓 Education",
        "🏆 Achievements",
    ]
)


# ==========================================================
# EXPERIENCE TAB
# ==========================================================

with experience_tab:

    section_header(
        "Professional experience",
        "My journey across data science and analytics.",
    )

    render_experience(
        company="Aera Technology",
        role="Associate Data Scientist",
        period="June 2026 — Present",
        description=(
            "Working in a customer-facing data science "
            "role focused on forecasting and intelligent "
            "decision-making for supply chain applications."
        ),
        responsibilities=[
            (
                "Contribute to forecasting solutions "
                "aligned with customer business requirements."
            ),
            (
                "Work with data ingestion, preprocessing "
                "and forecasting pipelines."
            ),
            (
                "Evaluate statistical, machine learning "
                "and deep learning forecasting approaches."
            ),
            (
                "Support configurable training, testing "
                "and holdout evaluation workflows."
            ),
            (
                "Analyze forecast accuracy, model ranking "
                "and forecasting behavior."
            ),
            (
                "Translate technical forecasting concepts "
                "into business-oriented insights."
            ),
        ],
        technologies=[
            "Python",
            "Time Series Forecasting",
            "Machine Learning",
            "Statistical Modeling",
            "Supply Chain Analytics",
            "Model Evaluation",
        ],
        current=True,
    )

    render_experience(
        company="Xpressbees",
        role="Data Analyst",
        period="June 2024 — May 2026",
        description=(
            "Worked on large-scale logistics analytics, "
            "predictive modeling, business intelligence "
            "and analytical workflow automation."
        ),
        responsibilities=[
            (
                "Developed machine learning forecasting "
                "solutions for logistics operations."
            ),
            (
                "Worked with large-scale historical "
                "logistics datasets."
            ),
            (
                "Built analytical dashboards and "
                "operational KPI reports."
            ),
            (
                "Automated recurring analytical reports "
                "and presentation workflows."
            ),
            (
                "Contributed to logistics resource "
                "optimization and last-mile analytics."
            ),
            (
                "Supported data-driven operational "
                "decision-making."
            ),
        ],
        technologies=[
            "Python",
            "R",
            "SQL",
            "LightGBM",
            "XGBoost",
            "AWS QuickSight",
            "Forecasting",
            "Business Intelligence",
        ],
    )

    render_experience(
        company="Elliot Systems",
        role="Internship",
        period="October 2023 — May 2024",
        description=(
            "Early professional experience during "
            "my engineering education."
        ),
        responsibilities=[],
        technologies=[],
    )


# ==========================================================
# PROJECTS TAB
# ==========================================================

with projects_tab:

    section_header(
        "Selected projects",
        (
            "Applied machine learning, forecasting, "
            "optimization and artificial intelligence."
        ),
    )

    render_project(
        title="RAD Forecasting",
        category="Professional Project · Logistics Forecasting",
        description=(
            "Large-scale logistics forecasting focused "
            "on predicting operational demand and "
            "supporting resource planning."
        ),
        highlights=[
            {
                "label": "Historical data scale",
                "value": "80M+ rows",
            },
            {
                "label": "Domain",
                "value": "Logistics",
            },
        ],
        contributions=[
            (
                "Worked with large-scale historical "
                "operational data."
            ),
            (
                "Developed machine learning-based "
                "forecasting approaches."
            ),
            (
                "Explored LightGBM and XGBoost "
                "for demand prediction."
            ),
            (
                "Evaluated forecast performance using "
                "percentage-based error metrics."
            ),
        ],
        technologies=[
            "Python",
            "LightGBM",
            "XGBoost",
            "Time Series",
            "Feature Engineering",
            "MAPE",
            "WMAPE",
        ],
    )

    render_project(
        title="Last-Mile Route Optimization",
        category="Professional Project · Optimization",
        description=(
            "Optimization-focused work addressing "
            "last-mile logistics efficiency and "
            "computational scalability."
        ),
        contributions=[
            (
                "Analyzed last-mile logistics and "
                "delivery optimization challenges."
            ),
            (
                "Explored approaches to reduce "
                "unnecessary distance calculations."
            ),
            (
                "Focused on computational efficiency "
                "and operational resource utilization."
            ),
        ],
        technologies=[
            "Python",
            "Optimization",
            "Geospatial Analytics",
            "Logistics",
            "Algorithm Design",
        ],
    )

    render_project(
        title="Ask Himanshu — AI Portfolio",
        category="Personal Project · Generative AI",
        description=(
            "A retrieval-augmented generation application "
            "that enables natural-language interaction "
            "with my professional knowledge base."
        ),
        highlights=[
            {
                "label": "Embedding dimensions",
                "value": "384",
            },
            {
                "label": "Vector database",
                "value": "Pinecone",
            },
            {
                "label": "Retrieval",
                "value": "Semantic",
            },
        ],
        contributions=[
            (
                "Built document ingestion and "
                "token-aware chunking workflows."
            ),
            (
                "Implemented semantic retrieval "
                "using dense embeddings."
            ),
            (
                "Integrated structured LLM responses "
                "and source attribution."
            ),
            (
                "Implemented privacy filtering, "
                "relevance thresholds and fallback handling."
            ),
        ],
        technologies=[
            "Python",
            "RAG",
            "Pinecone",
            "FastEmbed",
            "BGE",
            "Groq",
            "Pydantic",
            "Streamlit",
        ],
    )

    st.page_link(
        "pages/ai_assistant.py",
        label="Explore AI Assistant",
        icon=":material/arrow_forward:",
    )

    render_project(
        title="Forecasting Studio",
        category="Personal Project · Time Series Platform",
        description=(
            "An end-to-end forecasting platform combining "
            "baseline, statistical and foundation models "
            "with systematic model evaluation."
        ),
        highlights=[
            {
                "label": "Implemented models",
                "value": "10+",
            },
            {
                "label": "Model categories",
                "value": "3",
            },
            {
                "label": "Integration checks",
                "value": "109/109",
            },
        ],
        contributions=[
            (
                "Developed configurable forecasting "
                "and preprocessing pipelines."
            ),
            (
                "Implemented rolling-origin backtesting "
                "and independent holdout evaluation."
            ),
            (
                "Built per-series champion model "
                "selection with metric fallback."
            ),
            (
                "Integrated demand classification, "
                "seasonality analysis and prediction intervals."
            ),
            (
                "Implemented CSV, Excel, JSON and ZIP "
                "result exports."
            ),
        ],
        technologies=[
            "StatsForecast",
            "Statsmodels",
            "Chronos-Bolt",
            "PyTorch",
            "Plotly",
            "Pandas",
            "NumPy",
        ],
    )

    st.page_link(
        "pages/forecasting_studio.py",
        label="Explore Forecasting Studio",
        icon=":material/arrow_forward:",
    )

    render_project(
        title="Symptoms-Based Disease Prediction",
        category="Research Project · Healthcare AI",
        description=(
            "Machine learning-based disease prediction "
            "using symptom information."
        ),
        contributions=[
            (
                "Explored supervised machine learning "
                "for symptom-based disease classification."
            ),
            (
                "Worked with structured symptom "
                "and disease information."
            ),
            (
                "Evaluated predictive modeling "
                "approaches for healthcare research."
            ),
        ],
        technologies=[
            "Python",
            "Machine Learning",
            "Classification",
            "Healthcare Analytics",
        ],
    )

    render_project(
        title="Automated Minutes of Meetings",
        category="Research Project · NLP",
        description=(
            "Automated generation of meeting summaries "
            "using speech recognition and natural "
            "language processing techniques."
        ),
        contributions=[
            (
                "Explored speech-to-text conversion "
                "for online meeting recordings."
            ),
            (
                "Applied text summarization models "
                "to meeting transcripts."
            ),
            (
                "Worked toward automated generation "
                "of concise meeting minutes."
            ),
        ],
        technologies=[
            "Python",
            "NLP",
            "Whisper",
            "BART",
            "PEGASUS",
            "Transformers",
        ],
    )

    render_project(
        title="Hospital Waiting Time Analytics",
        category="Academic Project · Business Intelligence",
        description=(
            "Healthcare analytics project focused "
            "on understanding patient waiting times "
            "and operational performance."
        ),
        contributions=[
            (
                "Analyzed patient waiting time "
                "and operational patterns."
            ),
            (
                "Created interactive visualizations "
                "to communicate analytical findings."
            ),
        ],
        technologies=[
            "Power BI",
            "Data Visualization",
            "Healthcare Analytics",
        ],
    )


# ==========================================================
# TECHNICAL SKILLS TAB
# ==========================================================

with skills_tab:

    section_header(
        "Technical expertise",
        "Technologies, methodologies and analytical capabilities.",
    )

    skill_groups = [
        (
            "Programming & Query Languages",
            [
                "Python",
                "R",
                "SQL",
            ],
        ),
        (
            "Machine Learning",
            [
                "Scikit-learn",
                "LightGBM",
                "XGBoost",
                "Regression",
                "Classification",
                "Feature Engineering",
                "Ensemble Learning",
                "Model Evaluation",
            ],
        ),
        (
            "Time Series Forecasting",
            [
                "Naive Forecasting",
                "Seasonal Naive",
                "Recursive Moving Average",
                "AutoETS",
                "AutoARIMA",
                "Croston",
                "TSB",
                "Chronos-Bolt",
                "Rolling-Origin Backtesting",
                "Champion Model Selection",
            ],
        ),
        (
            "Generative AI & NLP",
            [
                "Retrieval-Augmented Generation",
                "Vector Embeddings",
                "Semantic Search",
                "Pinecone",
                "FastEmbed",
                "Groq",
                "Transformers",
                "Whisper",
                "Text Summarization",
            ],
        ),
        (
            "Data Processing & Engineering",
            [
                "Pandas",
                "NumPy",
                "Data Cleaning",
                "Data Validation",
                "Data Preprocessing",
                "Pydantic",
                "Workflow Automation",
            ],
        ),
        (
            "Business Intelligence & Visualization",
            [
                "AWS QuickSight",
                "Power BI",
                "Plotly",
                "Streamlit",
                "KPI Reporting",
                "Dashboard Development",
            ],
        ),
        (
            "Supply Chain & Logistics",
            [
                "Demand Forecasting",
                "Resource Planning",
                "Last-Mile Analytics",
                "Route Optimization",
                "Operational Analytics",
                "Demand Classification",
            ],
        ),
        (
            "Development Tools",
            [
                "Git",
                "GitHub",
                "Jupyter",
                "uv",
                "PyTorch",
                "StatsForecast",
                "Statsmodels",
            ],
        ),
    ]

    for start in range(0, len(skill_groups), 2):

        columns = st.columns(2)

        for column, (title, skills) in zip(
            columns,
            skill_groups[start:start + 2],
        ):

            with column:

                with st.container(border=True):

                    st.markdown(f"### {title}")

                    render_tags(skills)

    st.caption(
        "Skills reflect professional, academic and "
        "personal project exposure. They are not "
        "presented as formal proficiency ratings."
    )


# ==========================================================
# RESEARCH TAB
# ==========================================================

with research_tab:

    section_header(
        "Research contributions",
        (
            "Research interests across machine learning, "
            "natural language processing and optimization."
        ),
    )

    research = [
        {
            "title": (
                "Enhancing Disease Prediction through "
                "Symptoms based Machine Learning"
            ),
            "domain": "Healthcare AI · Machine Learning",
            "description": (
                "Research exploring machine learning "
                "approaches for predicting diseases "
                "from symptom information."
            ),
            "topics": [
                "Disease Prediction",
                "Classification",
                "Supervised Learning",
            ],
        },
        {
            "title": (
                "Minutes of Meetings Generation for "
                "Online Meets Using NLP & ML Techniques"
            ),
            "domain": "Natural Language Processing",
            "description": (
                "Research exploring automated meeting "
                "minutes generation through speech "
                "recognition and text summarization."
            ),
            "topics": [
                "Speech Recognition",
                "NLP",
                "Text Summarization",
            ],
        },
        {
            "title": "Route Optimization for Last Mile",
            "domain": "Logistics · Optimization",
            "description": (
                "Work exploring computational and "
                "operational efficiency in last-mile "
                "logistics optimization."
            ),
            "topics": [
                "Route Optimization",
                "Logistics",
                "Computational Efficiency",
            ],
        },
    ]

    for item in research:

        with st.container(border=True):

            st.markdown(
                f"### {item['title']}"
            )

            st.caption(item["domain"])

            st.markdown(item["description"])

            render_tags(item["topics"])

    st.info(
        "Research summaries are provided for professional "
        "reference. Publication identifiers, official "
        "links and document access will be added after "
        "verification."
    )


# ==========================================================
# EDUCATION TAB
# ==========================================================

with education_tab:

    section_header(
        "Education",
        "Academic background and continuous learning.",
    )

    with st.container(border=True):

        st.markdown(
            "### MBA — Business Analytics"
        )

        st.markdown("**NMIMS**")

        st.markdown(":blue[Currently pursuing]")

        st.markdown(
            "Developing business, management and "
            "analytical knowledge alongside my "
            "professional data science experience."
        )

        render_tags(
            [
                "Business Analytics",
                "Management",
                "Business Decision-Making",
            ]
        )

    with st.container(border=True):

        st.markdown(
            "### B.Tech — Artificial Intelligence "
            "and Data Science"
        )

        st.markdown(
            "**Vishwakarma Institute of Information "
            "Technology, Pune**"
        )

        st.markdown(
            "Academic foundation in artificial "
            "intelligence, machine learning, "
            "programming and data science."
        )

        render_tags(
            [
                "Artificial Intelligence",
                "Machine Learning",
                "Data Science",
                "Computer Science",
            ]
        )

    st.divider()

    section_header(
        "Courses and professional learning"
    )

    with st.container(border=True):

        st.markdown(
            "### AWS QuickSight SPICE"
        )

        st.markdown(
            "Professional learning focused on "
            "business intelligence, analytical "
            "datasets and dashboard performance."
        )

        render_tags(
            [
                "AWS QuickSight",
                "SPICE",
                "Business Intelligence",
            ]
        )

    with st.container(border=True):

        st.markdown(
            "### Continuous technical development"
        )

        render_bullets(
            [
                "Advanced time series forecasting",
                "Supply chain planning concepts",
                "Forecasting foundation models",
                "Generative AI and retrieval systems",
                "Optimization methodologies",
                "Customer-facing data science",
            ]
        )


# ==========================================================
# ACHIEVEMENTS TAB
# ==========================================================

with achievements_tab:

    section_header(
        "Professional achievements",
        "Selected recognition and engineering milestones.",
    )

    with st.container(border=True):

        st.markdown(
            "### 🏆 Innovator's EDGE"
        )

        st.caption("Xpressbees · Q1 FY 2025–26")

        st.markdown(
            "Professional recognition received "
            "during my tenure at Xpressbees."
        )

    with st.container(border=True):

        st.markdown(
            "### Large-scale forecasting experience"
        )

        metric_cards(
            [
                {
                    "label": "Historical data scale",
                    "value": "80M+ rows",
                },
                {
                    "label": "Application",
                    "value": "Logistics",
                },
            ],
            columns=2,
        )

        st.markdown(
            "Experience applying machine learning "
            "forecasting techniques to large-scale "
            "operational data."
        )

    with st.container(border=True):

        st.markdown(
            "### Business intelligence development"
        )

        metric_cards(
            [
                {
                    "label": "Dashboards",
                    "value": "80+",
                },
                {
                    "label": "Platform",
                    "value": "QuickSight",
                },
            ],
            columns=2,
        )

        st.markdown(
            "Dashboard development and analytical "
            "reporting for operational decision-making."
        )

    with st.container(border=True):

        st.markdown(
            "### Forecasting platform engineering"
        )

        metric_cards(
            [
                {
                    "label": "Forecasting models",
                    "value": "8",
                },
                {
                    "label": "Backend integration checks",
                    "value": "109/109",
                },
                {
                    "label": "UI foundation checks",
                    "value": "46/46",
                },
            ],
            columns=3,
        )

        st.markdown(
            "Designed and developed a modular forecasting "
            "platform with validation, backtesting, "
            "model selection, diagnostics and exports."
        )

        st.caption(
            "Test results reflect local development "
            "validation, not production certification."
        )

    with st.container(border=True):

        st.markdown(
            "### Research and applied innovation"
        )

        render_bullets(
            [
                (
                    "Machine learning-based healthcare "
                    "prediction research."
                ),
                (
                    "Natural language processing for "
                    "automated meeting minutes."
                ),
                (
                    "Last-mile logistics optimization "
                    "and computational efficiency."
                ),
            ]
        )


# ==========================================================
# CONTACT
# ==========================================================

st.divider()

section_header(
    "Interested in connecting?",
    (
        "Explore my professional background further "
        "or contact me directly."
    ),
)

col1, col2, col3 = st.columns(3)

with col1:

    st.page_link(
        "pages/ai_assistant.py",
        label="Ask my AI Assistant",
        icon=":material/smart_toy:",
    )

with col2:

    st.link_button(
        "Connect on LinkedIn",
        "https://www.linkedin.com/in/himanshuramtekehr21/",
        use_container_width=True,
    )

with col3:

    st.markdown(
        "[hsramteke21@gmail.com]"
        "(mailto:hsramteke21@gmail.com)"
    )

st.caption(
    "Independent personal portfolio. "
    "No confidential employer or customer datasets "
    "are included in this presentation."
)
