
"""
Ask Himanshu — Knowledge Hub content.

Curated educational material for forecasting,
time series analysis and supply chain analytics.
"""

KNOWLEDGE_VERSION = "1.0.0"


MODEL_ARTICLES = [
    {
        "id": "naive",
        "title": "Naive Forecast",
        "category": "Baseline",
        "description": (
            "Uses the most recent observed value "
            "as the forecast for every future period."
        ),
        "formula": r"\hat{y}_{T+h}=y_T",
        "minimum_history": "1 observation",
        "best_for": [
            "Benchmarking",
            "Stable demand",
            "Random-walk-like series",
        ],
        "advantages": [
            "Extremely fast",
            "Easy to interpret",
            "Strong baseline for model comparison",
        ],
        "limitations": [
            "Does not explicitly model trend",
            "Does not capture seasonality",
            "Sensitive to the last observation",
        ],
        "implementation": "Implemented",
        "reference": "Forecasting: Principles and Practice",
        "url": "https://otexts.com/fpp3/simple-methods.html",
    },
    {
        "id": "seasonal_naive",
        "title": "Seasonal Naive",
        "category": "Baseline",
        "description": (
            "Repeats the most recently observed "
            "seasonal cycle into the forecast horizon."
        ),
        "formula": (
            r"\hat{y}_{T+h}="
            r"y_{T+h-m(\lfloor(h-1)/m\rfloor+1)}"
        ),
        "minimum_history": "One complete seasonal cycle",
        "best_for": [
            "Seasonal demand",
            "Recurring annual patterns",
            "Seasonal benchmarking",
        ],
        "advantages": [
            "Preserves historical seasonal patterns",
            "Computationally inexpensive",
            "Highly interpretable",
        ],
        "limitations": [
            "Does not extrapolate trend",
            "Assumes stable seasonal patterns",
            "Requires a known seasonal period",
        ],
        "implementation": "Implemented",
        "reference": "Forecasting: Principles and Practice",
        "url": "https://otexts.com/fpp3/simple-methods.html",
    },
    {
        "id": "recursive_6ma",
        "title": "Recursive 6-Period Moving Average",
        "category": "Baseline",
        "description": (
            "Forecasts the next period using the "
            "mean of the latest six values. Each "
            "forecast is appended to the history "
            "before calculating the next forecast."
        ),
        "formula": (
            r"\hat{y}_{T+h}="
            r"\frac{1}{6}\sum_{j=1}^{6}z_{T+h-j}"
        ),
        "minimum_history": "6 observations",
        "best_for": [
            "Stable demand",
            "Short-term forecasting",
            "Noise smoothing",
        ],
        "advantages": [
            "Simple and transparent",
            "Reduces short-term fluctuations",
            "Requires no model fitting",
        ],
        "limitations": [
            "Lags changing demand levels",
            "Does not explicitly capture seasonality",
            "Long-horizon forecasts tend to flatten",
        ],
        "implementation": "Implemented",
        "reference": "Custom recursive baseline",
        "url": None,
    },
    {
        "id": "auto_ets",
        "title": "AutoETS",
        "category": "Statistical",
        "description": (
            "Automatically selects an exponential "
            "smoothing state-space model using "
            "error, trend and seasonal components."
        ),
        "formula": (
            r"\ell_t=\alpha y_t+"
            r"(1-\alpha)\ell_{t-1}"
        ),
        "formula_note": (
            "The equation illustrates simple "
            "exponential smoothing, one member "
            "of the ETS model family."
        ),
        "minimum_history": (
            "Maximum of 3 observations or "
            "two seasonal cycles in this application"
        ),
        "best_for": [
            "Level and trend",
            "Seasonal demand",
            "Smooth demand patterns",
        ],
        "advantages": [
            "Automatic model selection",
            "Adapts to recent observations",
            "Supports multiple trend and seasonal forms",
        ],
        "limitations": [
            "Sensitive to structural changes",
            "Some multiplicative forms require positive data",
            "May perform poorly on highly intermittent demand",
        ],
        "implementation": "Implemented",
        "reference": "Forecasting: Principles and Practice",
        "url": "https://otexts.com/fpp3/expsmooth.html",
    },
    {
        "id": "auto_arima",
        "title": "AutoARIMA",
        "category": "Statistical",
        "description": (
            "Automatically searches autoregressive, "
            "differencing and moving-average orders "
            "to identify a suitable ARIMA model."
        ),
        "formula": (
            r"\phi(B)(1-B)^d y_t="
            r"c+\theta(B)\varepsilon_t"
        ),
        "minimum_history": (
            "Maximum of 10 observations or "
            "two seasonal cycles in this application"
        ),
        "best_for": [
            "Autocorrelated demand",
            "Nonstationary series",
            "Seasonal time series",
        ],
        "advantages": [
            "Models temporal dependence",
            "Supports differencing",
            "Automatic order selection",
        ],
        "limitations": [
            "More computationally expensive than baselines",
            "Can encounter numerical fitting problems",
            "Structural breaks can reduce accuracy",
        ],
        "implementation": "Implemented",
        "reference": "Forecasting: Principles and Practice",
        "url": "https://otexts.com/fpp3/arima.html",
    },
    {
        "id": "croston",
        "title": "Croston's Method",
        "category": "Statistical",
        "description": (
            "Separately smooths positive demand "
            "quantities and intervals between "
            "positive demand events."
        ),
        "formula": r"\hat{y}_t=\frac{\hat{z}_t}{\hat{p}_t}",
        "minimum_history": "2 observations in this application",
        "best_for": [
            "Intermittent demand",
            "Spare parts forecasting",
            "Slow-moving inventory",
        ],
        "advantages": [
            "Designed for intermittent demand",
            "Separates demand size and occurrence",
            "Computationally inexpensive",
        ],
        "limitations": [
            "Classic Croston can be biased",
            "Does not decay during prolonged zero demand",
            "Does not explicitly model seasonality",
        ],
        "implementation": "Implemented",
        "reference": "Forecasting: Principles and Practice",
        "url": "https://otexts.com/fpp3/counts.html",
    },
    {
        "id": "tsb",
        "title": "Teunter-Syntetos-Babai (TSB)",
        "category": "Statistical",
        "description": (
            "Estimates demand occurrence probability "
            "and positive demand size separately. "
            "Occurrence probability is updated "
            "during both zero and nonzero periods."
        ),
        "formula": (
            r"\hat{y}_t=\hat{p}_t\hat{z}_t"
        ),
        "minimum_history": "2 observations in this application",
        "best_for": [
            "Intermittent demand",
            "Declining demand",
            "Potential product obsolescence",
        ],
        "advantages": [
            "Responds to prolonged zero-demand periods",
            "Separates occurrence and demand size",
            "Suitable for slow-moving inventory",
        ],
        "limitations": [
            "Sensitive to smoothing parameters",
            "Does not explicitly capture seasonality",
            "Zero demand may reflect stockouts",
        ],
        "implementation": "Implemented",
        "reference": "StatsForecast documentation",
        "url": "https://nixtlaverse.nixtla.io/statsforecast/",
    },
    {
        "id": "chronos_bolt_tiny",
        "title": "Chronos-Bolt Tiny",
        "category": "Foundation",
        "description": (
            "A pretrained time series foundation "
            "model that produces multi-step "
            "quantile forecasts from historical context."
        ),
        "formula": (
            r"\hat{q}_{\tau,h}="
            r"f_{\theta}(y_{1:T},h,\tau)"
        ),
        "minimum_history": (
            "8 observations in this application"
        ),
        "best_for": [
            "Zero-shot forecasting",
            "Heterogeneous time series",
            "Foundation model benchmarking",
        ],
        "advantages": [
            "No dataset-specific training required",
            "Produces quantile forecasts",
            "CPU-compatible lightweight model",
        ],
        "limitations": [
            "Higher resource usage than simple baselines",
            "Pretrained models may not generalize everywhere",
            "Prediction intervals require calibration checks",
        ],
        "implementation": "Implemented",
        "reference": "Amazon Chronos",
        "url": "https://github.com/amazon-science/chronos-forecasting",
    },
]


METRIC_ARTICLES = [
    {
        "id": "mae",
        "title": "Mean Absolute Error (MAE)",
        "description": (
            "Average absolute difference between "
            "actual and predicted values."
        ),
        "formula": (
            r"MAE=\frac{1}{n}"
            r"\sum_{t=1}^{n}|y_t-\hat{y}_t|"
        ),
        "interpretation": "Lower is better.",
        "unit": "Original target units",
        "advantages": "Easy to interpret and handles zero actuals.",
        "limitations": "Not scale-independent.",
    },
    {
        "id": "mape",
        "title": "Mean Absolute Percentage Error (MAPE)",
        "description": (
            "Average absolute percentage error "
            "over observations with nonzero actuals."
        ),
        "formula": (
            r"MAPE=\frac{100}{n_+}"
            r"\sum_{t:y_t\ne0}"
            r"\left|\frac{y_t-\hat{y}_t}{y_t}\right|"
        ),
        "interpretation": "Lower is better.",
        "unit": "Percentage",
        "advantages": "Scale-independent and widely understood.",
        "limitations": (
            "Undefined at zero actuals and unstable "
            "for actual values close to zero. "
            "Our implementation excludes zero actuals."
        ),
    },
    {
        "id": "wmape",
        "title": "Weighted MAPE (WMAPE)",
        "description": (
            "Total absolute forecast error divided "
            "by total absolute actual demand."
        ),
        "formula": (
            r"WMAPE=100\times"
            r"\frac{\sum|y_t-\hat{y}_t|}"
            r"{\sum|y_t|}"
        ),
        "interpretation": "Lower is better.",
        "unit": "Percentage",
        "advantages": (
            "Useful for aggregated demand accuracy "
            "and volume-weighted evaluation."
        ),
        "limitations": (
            "Undefined when all actuals are zero. "
            "High-volume series dominate pooled WMAPE."
        ),
    },
    {
        "id": "rmse",
        "title": "Root Mean Squared Error (RMSE)",
        "description": (
            "Square root of the average squared "
            "forecast error."
        ),
        "formula": (
            r"RMSE=\sqrt{\frac{1}{n}"
            r"\sum_{t=1}^{n}(y_t-\hat{y}_t)^2}"
        ),
        "interpretation": "Lower is better.",
        "unit": "Original target units",
        "advantages": "Penalizes large forecast errors.",
        "limitations": "Sensitive to extreme observations.",
    },
    {
        "id": "mase",
        "title": "Mean Absolute Scaled Error (MASE)",
        "description": (
            "Scales forecast MAE by the in-sample "
            "seasonal naive error."
        ),
        "formula": (
            r"MASE=\frac{MAE}"
            r"{\frac{1}{T-m}"
            r"\sum_{t=m+1}^{T}|y_t-y_{t-m}|}"
        ),
        "interpretation": (
            "Below 1 means forecast MAE is below "
            "the in-sample naive scaling error."
        ),
        "unit": "Dimensionless",
        "advantages": "Allows comparison across different scales.",
        "limitations": (
            "Undefined when the scaling denominator "
            "is zero or training history is insufficient."
        ),
    },
    {
        "id": "bias",
        "title": "Forecast Bias",
        "description": (
            "Measures systematic overforecasting "
            "or underforecasting."
        ),
        "formula": (
            r"Bias=\frac{1}{n}"
            r"\sum_{t=1}^{n}(\hat{y}_t-y_t)"
        ),
        "interpretation": (
            "Positive indicates overforecasting; "
            "negative indicates underforecasting."
        ),
        "unit": "Original target units",
        "advantages": "Identifies directional forecast errors.",
        "limitations": (
            "Positive and negative errors can cancel. "
            "Evaluate alongside absolute error metrics."
        ),
    },
]


CONCEPT_ARTICLES = [
    {
        "id": "trend",
        "title": "Trend",
        "description": (
            "A sustained increase or decrease in "
            "the underlying level of a time series."
        ),
        "formula": r"y_t=\beta_0+\beta_1t+\varepsilon_t",
        "application": (
            "Identify long-term growth, decline "
            "or structural changes in demand."
        ),
    },
    {
        "id": "seasonality",
        "title": "Seasonality",
        "description": (
            "A recurring pattern with a known "
            "and approximately fixed calendar period."
        ),
        "formula": r"S_t=S_{t-m}",
        "application": (
            "Annual monthly demand patterns, "
            "weekly shopping cycles and recurring peaks."
        ),
    },
    {
        "id": "stl",
        "title": "STL Decomposition",
        "description": (
            "Seasonal-Trend decomposition using "
            "LOESS separates a series into trend, "
            "seasonal and residual components."
        ),
        "formula": r"y_t=T_t+S_t+R_t",
        "application": (
            "Diagnose trend, seasonality and "
            "unexplained historical variation."
        ),
    },
    {
        "id": "acf",
        "title": "Autocorrelation Function (ACF)",
        "description": (
            "Measures the correlation between "
            "observations separated by a given lag."
        ),
        "formula": (
            r"\rho_k="
            r"\frac{\operatorname{Cov}(y_t,y_{t-k})}"
            r"{\operatorname{Var}(y_t)}"
        ),
        "application": (
            "Identify persistence, seasonal lags "
            "and temporal dependence."
        ),
    },
    {
        "id": "pacf",
        "title": "Partial Autocorrelation Function (PACF)",
        "description": (
            "Measures lag-specific linear association "
            "after accounting for intervening lags."
        ),
        "formula": None,
        "application": (
            "Supports identification of "
            "autoregressive model orders."
        ),
    },
    {
        "id": "stationarity",
        "title": "Weak Stationarity",
        "description": (
            "A series has a constant mean, constant "
            "finite variance and autocovariance "
            "that depends only on lag."
        ),
        "formula": (
            r"E[y_t]=\mu,\quad"
            r"Var(y_t)=\sigma^2"
        ),
        "application": (
            "Important for classical time series "
            "modeling and statistical inference."
        ),
    },
    {
        "id": "adf",
        "title": "Augmented Dickey-Fuller Test",
        "description": (
            "Tests the null hypothesis that "
            "a time series contains a unit root."
        ),
        "formula": None,
        "application": (
            "A small p-value provides evidence "
            "against the unit-root null. It does "
            "not prove every form of stationarity."
        ),
    },
    {
        "id": "kpss",
        "title": "KPSS Test",
        "description": (
            "Tests a null hypothesis of level "
            "or trend stationarity, depending "
            "on the test specification."
        ),
        "formula": None,
        "application": (
            "Complements ADF. Conflicting test "
            "results require further investigation."
        ),
    },
    {
        "id": "differencing",
        "title": "Differencing",
        "description": (
            "Transforms a series by subtracting "
            "previous observations."
        ),
        "formula": r"\Delta y_t=y_t-y_{t-1}",
        "application": (
            "Can remove stochastic trends. "
            "Excessive differencing may introduce noise."
        ),
    },
    {
        "id": "outliers",
        "title": "Outlier Detection",
        "description": (
            "Identifies observations that differ "
            "substantially from expected behavior."
        ),
        "formula": (
            r"IQR=Q_3-Q_1"
        ),
        "application": (
            "Investigate promotions, stockouts, "
            "data errors and unusual demand. "
            "Do not automatically remove genuine events."
        ),
    },
    {
        "id": "intervals",
        "title": "Prediction Intervals",
        "description": (
            "Quantify uncertainty about future "
            "observations rather than only providing "
            "a single point forecast."
        ),
        "formula": (
            r"[q_{\alpha/2},q_{1-\alpha/2}]"
        ),
        "application": (
            "Risk-aware planning, inventory decisions "
            "and uncertainty communication. "
            "Evaluate empirical interval coverage."
        ),
    },
]


DEMAND_ARTICLES = [
    {
        "title": "Smooth",
        "adi": "Below 1.32",
        "cv2": "Below 0.49",
        "description": "Frequent demand with stable positive quantities.",
        "candidates": "Naive, Recursive 6MA, AutoETS, AutoARIMA",
    },
    {
        "title": "Erratic",
        "adi": "Below 1.32",
        "cv2": "At least 0.49",
        "description": "Frequent demand with variable positive quantities.",
        "candidates": "AutoETS, AutoARIMA, Chronos",
    },
    {
        "title": "Intermittent",
        "adi": "At least 1.32",
        "cv2": "Below 0.49",
        "description": "Infrequent demand with stable positive quantities.",
        "candidates": "Croston, TSB, Chronos",
    },
    {
        "title": "Lumpy",
        "adi": "At least 1.32",
        "cv2": "At least 0.49",
        "description": "Infrequent demand with variable positive quantities.",
        "candidates": "Croston, TSB, Chronos",
    },
]


SUPPLY_CHAIN_ARTICLES = [
    {
        "id": "demand_planning",
        "title": "Demand Planning",
        "description": (
            "Estimates future customer demand "
            "to support procurement, production "
            "and inventory decisions."
        ),
        "formula": None,
        "application": (
            "Forecast at an appropriate product, "
            "location and time aggregation level."
        ),
    },
    {
        "id": "forecast_grain",
        "title": "Forecasting Grain",
        "description": (
            "The combination of dimensions "
            "defining an individual time series."
        ),
        "formula": None,
        "application": (
            "For example: SKU × warehouse × month. "
            "Accuracy and intermittency can change "
            "substantially with aggregation."
        ),
    },
    {
        "id": "lead_time",
        "title": "Lead Time",
        "description": (
            "Elapsed time between placing an "
            "order and receiving replenishment."
        ),
        "formula": None,
        "application": (
            "Forecast horizons should cover the "
            "relevant replenishment and planning periods."
        ),
    },
    {
        "id": "safety_stock",
        "title": "Safety Stock",
        "description": (
            "Additional inventory held to protect "
            "against demand and supply uncertainty."
        ),
        "formula": (
            r"SS=z\sigma_d\sqrt{L}"
        ),
        "application": (
            "This simplified formula assumes "
            "constant lead time, independent demand "
            "increments and a normal approximation."
        ),
    },
    {
        "id": "reorder_point",
        "title": "Reorder Point",
        "description": (
            "Inventory position at which a "
            "replenishment order is triggered."
        ),
        "formula": r"ROP=\bar{d}L+SS",
        "application": (
            "Under constant lead time and average "
            "demand assumptions, combine expected "
            "lead-time demand with safety stock."
        ),
    },
    {
        "id": "stockout",
        "title": "Stockouts and Censored Demand",
        "description": (
            "Recorded sales may understate actual "
            "customer demand when inventory is unavailable."
        ),
        "formula": None,
        "application": (
            "Use availability and lost-sales information "
            "before treating zero sales as zero demand."
        ),
    },
    {
        "id": "bullwhip",
        "title": "Bullwhip Effect",
        "description": (
            "Demand variability can become amplified "
            "as orders move upstream through a supply chain."
        ),
        "formula": None,
        "application": (
            "Improve information sharing, replenishment "
            "policies and demand visibility."
        ),
    },
    {
        "id": "hierarchical",
        "title": "Hierarchical Forecasting",
        "description": (
            "Forecasts related series across product "
            "and geographical aggregation levels."
        ),
        "formula": r"\mathbf{y}_t=\mathbf{S}\mathbf{b}_t",
        "application": (
            "Forecast reconciliation helps ensure "
            "consistency between detailed and "
            "aggregated forecasts."
        ),
    },
    {
        "id": "fva",
        "title": "Forecast Value Added (FVA)",
        "description": (
            "Measures whether a forecasting process "
            "step improves accuracy relative to a baseline."
        ),
        "formula": (
            r"FVA=Error_{baseline}-Error_{new}"
        ),
        "application": (
            "Positive FVA indicates improvement "
            "when comparing the same lower-is-better "
            "metric on identical observations."
        ),
    },
    {
        "id": "sop",
        "title": "Sales and Operations Planning",
        "description": (
            "A cross-functional planning process "
            "that aligns demand, supply and financial plans."
        ),
        "formula": None,
        "application": (
            "Statistical forecasts provide inputs "
            "to business review, capacity planning "
            "and consensus demand planning."
        ),
    },
]


METHODOLOGY_STEPS = [
    {
        "title": "Data validation",
        "description": (
            "Validate dates, target values, grain, "
            "duplicates, missing observations and frequency."
        ),
    },
    {
        "title": "Historical diagnostics",
        "description": (
            "Investigate trend, seasonality, "
            "intermittency and unusual observations."
        ),
    },
    {
        "title": "Independent holdout reservation",
        "description": (
            "Reserve the final chronological periods "
            "before model selection."
        ),
    },
    {
        "title": "Rolling-origin backtesting",
        "description": (
            "Evaluate candidate models across multiple "
            "historical forecast origins without "
            "using future observations for training."
        ),
    },
    {
        "title": "Champion selection",
        "description": (
            "Rank eligible models using comparable "
            "validation observations and the selected "
            "forecast accuracy metric."
        ),
    },
    {
        "title": "Independent holdout evaluation",
        "description": (
            "Evaluate the selected champion on "
            "the previously reserved holdout periods."
        ),
    },
    {
        "title": "Final model refitting",
        "description": (
            "Refit the selected model using all "
            "available historical observations."
        ),
    },
    {
        "title": "Future forecast generation",
        "description": (
            "Produce forecasts and supported prediction "
            "intervals for the requested future horizon."
        ),
    },
    {
        "title": "Monitoring and reporting",
        "description": (
            "Track forecast errors, bias, model failures, "
            "data changes and forecast performance over time."
        ),
    },
]


REFERENCES = [
    {
        "title": "Forecasting: Principles and Practice",
        "description": (
            "Open textbook by Rob J. Hyndman "
            "and George Athanasopoulos."
        ),
        "url": "https://otexts.com/fpp3/",
    },
    {
        "title": "StatsForecast",
        "description": "Statistical forecasting model documentation.",
        "url": "https://nixtlaverse.nixtla.io/statsforecast/",
    },
    {
        "title": "Amazon Chronos",
        "description": "Time series foundation model repository.",
        "url": "https://github.com/amazon-science/chronos-forecasting",
    },
    {
        "title": "Statsmodels",
        "description": "Statistical modeling and time series documentation.",
        "url": "https://www.statsmodels.org/",
    },
    {
        "title": "Forecasting Research",
        "description": "International Institute of Forecasters.",
        "url": "https://forecasters.org/",
    },
]


def search_articles(articles, query):

    query = str(query or "").strip().lower()

    if not query:
        return list(articles)

    terms = query.split()

    results = []

    for article in articles:

        searchable = " ".join(
            str(value)
            for value in article.values()
        ).lower()

        if all(
            term in searchable
            for term in terms
        ):
            results.append(article)

    return results


def get_knowledge_summary():

    return {
        "version": KNOWLEDGE_VERSION,
        "models": len(MODEL_ARTICLES),
        "metrics": len(METRIC_ARTICLES),
        "time_series_concepts": len(CONCEPT_ARTICLES),
        "demand_patterns": len(DEMAND_ARTICLES),
        "supply_chain_concepts": len(SUPPLY_CHAIN_ARTICLES),
        "methodology_steps": len(METHODOLOGY_STEPS),
        "references": len(REFERENCES),
    }
