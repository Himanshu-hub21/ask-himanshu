
"""
Independent tests for ModelBenchmarkAnalyzer.

No API calls, model downloads or forecasting
executions are required.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.analytics.model_benchmark import (
    ModelBenchmarkAnalyzer,
)


analyzer = ModelBenchmarkAnalyzer()

passed = 0


def check(condition, description):

    global passed

    assert condition, description

    passed += 1

    print(f"PASS: {description}")


# ==========================================================
# SYNTHETIC BENCHMARK RESULTS
# ==========================================================

records = []

for series_id in ["SKU_A", "SKU_B"]:

    for fold_id in [1, 2]:

        for period in range(3):

            actual = 100 + period * 10

            for model, error in [
                ("naive", 20),
                ("auto_ets", 5),
                ("chronos_bolt_tiny", 10),
            ]:

                records.append({
                    "unique_id": series_id,
                    "fold_id": fold_id,
                    "model": model,
                    "ds": pd.Timestamp(
                        "2025-01-01"
                    ) + pd.DateOffset(
                        months=period
                    ),
                    "actual": actual,
                    "prediction": actual + error,
                    "actual_observed": True,
                })


predictions = pd.DataFrame(records)


fold_results = pd.DataFrame([
    {
        "unique_id": series_id,
        "fold_id": fold_id,
        "model": model,
        "execution_seconds": seconds,
    }

    for series_id in ["SKU_A", "SKU_B"]

    for fold_id in [1, 2]

    for model, seconds in [
        ("naive", 0.001),
        ("auto_ets", 0.05),
        ("chronos_bolt_tiny", 0.1),
    ]
])


rankings = pd.DataFrame([
    {
        "unique_id": series_id,
        "model": model,
        "is_champion": model == "auto_ets",
    }

    for series_id in ["SKU_A", "SKU_B"]

    for model in [
        "naive",
        "auto_ets",
        "chronos_bolt_tiny",
    ]
])


diagnostics = pd.DataFrame({
    "unique_id": ["SKU_A", "SKU_B"],
    "demand_pattern": ["smooth", "erratic"],
})


result = SimpleNamespace(
    backtesting=SimpleNamespace(
        predictions=predictions,
        fold_results=fold_results,
        failures=pd.DataFrame(),
        skipped=pd.DataFrame(),
    ),
    selection=SimpleNamespace(
        rankings=rankings,
    ),
    demand_diagnostics=diagnostics,
)


# ==========================================================
# COMPARABLE PREDICTIONS
# ==========================================================

comparable = analyzer.get_comparable_predictions(
    predictions
)

check(
    len(comparable) == 36,
    "All common predictions retained",
)

subset = analyzer.get_comparable_predictions(
    predictions,
    models=["naive", "auto_ets"],
)

check(
    len(subset) == 24,
    "Selected model filtering",
)

incomplete = predictions.drop(
    index=predictions.index[0]
)

common = analyzer.get_comparable_predictions(
    incomplete
)

check(
    len(common) == 33,
    "Incomplete validation point excluded for all models",
)

missing_actual = predictions.copy()

missing_actual.loc[
    missing_actual.index[0],
    "actual_observed",
] = False

common = analyzer.get_comparable_predictions(
    missing_actual
)

check(
    len(common) == 33,
    "Unobserved validation point excluded",
)

check(
    len(predictions) == 36,
    "Original predictions preserved",
)


# ==========================================================
# ACCURACY METRICS
# ==========================================================

metrics = analyzer.calculate_metrics(
    predictions.loc[
        predictions["model"] == "auto_ets"
    ]
)

check(
    np.isclose(metrics["mae"], 5),
    "MAE calculation",
)

check(
    np.isclose(metrics["rmse"], 5),
    "RMSE calculation",
)

check(
    np.isclose(
        metrics["wmape"],
        100 * 5 / 110,
    ),
    "Pooled WMAPE calculation",
)

check(
    np.isclose(metrics["bias"], 5),
    "Positive forecast bias",
)

zero_data = pd.DataFrame({
    "actual": [0, 0, 0],
    "prediction": [1, 2, 3],
})

zero_metrics = analyzer.calculate_metrics(
    zero_data
)

check(
    np.isnan(zero_metrics["wmape"]),
    "Zero-demand WMAPE remains undefined",
)

check(
    np.isclose(zero_metrics["mae"], 2),
    "Zero-demand MAE remains valid",
)


# ==========================================================
# LEADERBOARD
# ==========================================================

leaderboard = analyzer.build_leaderboard(
    result
)

check(
    len(leaderboard) == 3,
    "All candidate models included",
)

check(
    leaderboard.iloc[0]["model"] == "auto_ets",
    "Correct best model",
)

check(
    leaderboard.iloc[0]["rank"] == 1,
    "Correct leaderboard ranking",
)

check(
    leaderboard["observations"].nunique() == 1,
    "Equal comparison observation counts",
)

check(
    leaderboard.iloc[0]["category"]
    == "Statistical",
    "Model category mapping",
)


# ==========================================================
# RELIABILITY
# ==========================================================

reliability = analyzer.build_reliability_report(
    result
)

check(
    reliability["successful"].sum() == 12,
    "Successful execution count",
)

check(
    (
        reliability["success_rate_pct"] == 100
    ).all(),
    "Successful execution rate",
)

result.backtesting.failures = pd.DataFrame({
    "model": ["naive"],
})

result.backtesting.skipped = pd.DataFrame({
    "model": ["naive"],
})

reliability = analyzer.build_reliability_report(
    result
)

naive = reliability.loc[
    reliability["model"] == "naive"
].iloc[0]

check(
    np.isclose(
        naive["success_rate_pct"],
        80,
    ),
    "Failed runs included in success rate",
)

check(
    np.isclose(
        naive["completion_rate_pct"],
        100 * 4 / 6,
    ),
    "Skipped runs included in completion rate",
)


# ==========================================================
# CHAMPION WIN RATES
# ==========================================================

wins = analyzer.build_win_rate_report(
    result
)

ets = wins.loc[
    wins["model"] == "auto_ets"
].iloc[0]

check(
    ets["champion_wins"] == 2,
    "Champion win count",
)

check(
    ets["win_rate_pct"] == 100,
    "Champion win rate",
)


# ==========================================================
# EXECUTION TIME
# ==========================================================

execution = analyzer.build_execution_report(
    result
)

ets = execution.loc[
    execution["model"] == "auto_ets"
].iloc[0]

check(
    np.isclose(
        ets["mean_execution_seconds"],
        0.05,
    ),
    "Mean execution time",
)

check(
    np.isclose(
        ets["total_execution_seconds"],
        0.2,
    ),
    "Total execution time",
)


# ==========================================================
# DEMAND PATTERN ANALYSIS
# ==========================================================

patterns = analyzer.build_demand_pattern_report(
    result
)

check(
    len(patterns) == 6,
    "Demand-pattern performance report",
)

check(
    patterns["demand_pattern"].nunique() == 2,
    "Demand-pattern coverage",
)


# ==========================================================
# MODEL CATEGORY ANALYSIS
# ==========================================================

categories = analyzer.build_category_report(
    leaderboard
)

check(
    len(categories) == 3,
    "Model-category report",
)


# ==========================================================
# HEAD-TO-HEAD ANALYSIS
# ==========================================================

comparison = analyzer.compare_models(
    result,
    model_a="auto_ets",
    model_b="naive",
)

check(
    comparison["compared_series"] == 2,
    "Head-to-head series coverage",
)

check(
    comparison["wins_a"] == 2,
    "Correct head-to-head winner",
)

check(
    comparison["wins_b"] == 0,
    "Correct head-to-head losses",
)

check(
    comparison["win_rate_a_pct"] == 100,
    "Head-to-head win rate",
)


# ==========================================================
# EDGE CASES
# ==========================================================

empty = analyzer.get_comparable_predictions(
    pd.DataFrame()
)

check(
    empty.empty,
    "Empty predictions handled",
)

empty_comparison = analyzer.compare_models(
    result,
    model_a="auto_ets",
    model_b="unavailable_model",
)

check(
    empty_comparison["compared_series"] == 0,
    "Unavailable comparison model handled",
)

check(
    np.isnan(
        empty_comparison["win_rate_a_pct"]
    ),
    "Undefined win rate handled",
)

try:

    analyzer.compare_models(
        result,
        model_a="naive",
        model_b="naive",
    )

except ValueError:

    check(
        True,
        "Identical model comparison rejected",
    )

else:

    raise AssertionError(
        "Identical models should be rejected."
    )


duplicate = pd.concat(
    [
        predictions,
        predictions.iloc[[0]],
    ],
    ignore_index=True,
)

try:

    analyzer.get_comparable_predictions(
        duplicate
    )

except ValueError:

    check(
        True,
        "Duplicate predictions rejected",
    )

else:

    raise AssertionError(
        "Duplicate predictions should be rejected."
    )


print("=" * 60)

print(
    f"ALL MODEL BENCHMARK TESTS PASSED: {passed}"
)

print("=" * 60)

print(
    leaderboard[
        [
            "rank",
            "model",
            "category",
            "wmape",
            "mae",
            "champion_wins",
        ]
    ].to_string(index=False)
)
