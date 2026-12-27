
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from src.forecasting.selection import (
    ChampionSelector,
    SelectionConfig,
    SelectionAggregation
)


def expect_error(
    function,
    exception_type=ValueError
):

    try:
        function()

    except exception_type:
        return

    raise AssertionError(
        f"Expected {exception_type.__name__}."
    )


def make_candidate(
    model,
    score=10.0,
    series_id="SKU_001",
    **updates
):

    record = {

        "unique_id": series_id,

        "model": model,

        "completed_folds": 3,

        "required_folds": 3,

        "complete": True,

        "rank_eligible": True,

        "ranking_metric": "wmape",

        "ranking_score": score,

        "ranking_metric_std": 2.0,

        "mae": score,

        "rmse": score * 1.2,

        "wmape": score,

        "bias": 1.0,

        "observations": 18,

        "total_execution_seconds": 0.1
    }

    record.update(updates)

    return record


def main():

    print("=" * 75)
    print("CHAMPION MODEL SELECTION TEST")
    print("=" * 75)

    start = time.perf_counter()

    selector = ChampionSelector()

    basic = pd.DataFrame([

        make_candidate("naive", 15.0),

        make_candidate("auto_ets", 5.0),

        make_candidate("auto_arima", 7.0)
    ])

    # 1. Default configuration

    config = SelectionConfig()

    assert (
        config.aggregation
        == SelectionAggregation.MEAN_FOLD
    )

    assert config.enable_metric_fallback

    print("[PASS] Default configuration")

    # 2. Invalid configuration

    expect_error(
        lambda: SelectionConfig(
            aggregation="invalid"
        )
    )

    for invalid in [
        -1,
        np.nan,
        np.inf,
        True
    ]:

        expect_error(
            lambda: SelectionConfig(
                tie_tolerance=invalid
            )
        )

    print("[PASS] Configuration validation")

    # 3. Champion selection

    result = selector.select(basic)

    assert len(result.champions) == 1

    assert (
        result.champions.iloc[0]["model"]
        == "auto_ets"
    )

    print("[PASS] Lowest-error champion selection")

    # 4. Challenger selection

    assert (
        result.challengers.iloc[0]["model"]
        == "auto_arima"
    )

    print("[PASS] Challenger selection")

    # 5. Complete model ranking

    assert (
        result.rankings["selection_rank"]
        .tolist()
        == [1, 2, 3]
    )

    print("[PASS] Complete candidate ranking")

    # 6. Multiple series

    multiple = pd.concat([

        basic,

        pd.DataFrame([

            make_candidate(
                "naive",
                3.0,
                "SKU_002"
            ),

            make_candidate(
                "auto_ets",
                8.0,
                "SKU_002"
            )
        ])

    ], ignore_index=True)

    result = selector.select(multiple)

    champions = result.champions.set_index(
        "unique_id"
    )["model"].to_dict()

    assert champions == {
        "SKU_001": "auto_ets",
        "SKU_002": "naive"
    }

    print("[PASS] Independent selection per series")

    # 7. Incomplete candidate exclusion

    incomplete = pd.concat([

        basic,

        pd.DataFrame([

            make_candidate(
                "chronos_bolt_tiny",
                1.0,
                completed_folds=2,
                complete=False,
                rank_eligible=False,
                observations=12
            )
        ])

    ], ignore_index=True)

    result = selector.select(incomplete)

    assert (
        result.champions.iloc[0]["model"]
        == "auto_ets"
    )

    assert (
        result.summary[
            "excluded_incomplete_candidates"
        ] == 1
    )

    print("[PASS] Incomplete candidate exclusion")

    # 8. No complete candidates

    only_incomplete = incomplete.loc[
        ~incomplete["complete"]
    ]

    result = selector.select(
        only_incomplete
    )

    assert result.champions.empty

    assert len(
        result.unselected_series
    ) == 1

    print("[PASS] No complete candidates")

    # 9. Consistency tie-breaker

    tied = pd.DataFrame([

        make_candidate(
            "naive",
            5.0,
            ranking_metric_std=4.0
        ),

        make_candidate(
            "auto_ets",
            5.0,
            ranking_metric_std=1.0
        )
    ])

    result = selector.select(tied)

    assert (
        result.champions.iloc[0]["model"]
        == "auto_ets"
    )

    assert result.summary["tied_champions"] == 1

    print("[PASS] Consistency tie-breaker")

    # 10. Absolute bias tie-breaker

    tied = pd.DataFrame([

        make_candidate(
            "naive",
            5.0,
            bias=-8.0
        ),

        make_candidate(
            "auto_ets",
            5.0,
            bias=1.0
        )
    ])

    result = selector.select(tied)

    assert (
        result.champions.iloc[0]["model"]
        == "auto_ets"
    )

    print("[PASS] Absolute bias tie-breaker")

    # 11. Deterministic final tie-breaker

    tied = pd.DataFrame([

        make_candidate(
            "naive",
            5.0,
            total_execution_seconds=0.001
        ),

        make_candidate(
            "auto_ets",
            5.0,
            total_execution_seconds=5.0
        )
    ])

    result = selector.select(tied)

    assert (
        result.champions.iloc[0]["model"]
        == "auto_ets"
    )

    print("[PASS] Deterministic final tie-breaker")

    # 12. Numerical tie tolerance

    near_tie = pd.DataFrame([

        make_candidate(
            "naive",
            5.0,
            ranking_metric_std=3.0
        ),

        make_candidate(
            "auto_ets",
            5.000000001,
            ranking_metric_std=1.0
        )
    ])

    result = selector.select(near_tie)

    assert (
        result.champions.iloc[0]["model"]
        == "auto_ets"
    )

    print("[PASS] Numerical tie tolerance")

    # 13. Accuracy remains the primary criterion

    different = pd.DataFrame([

        make_candidate(
            "naive",
            4.0,
            ranking_metric_std=10.0
        ),

        make_candidate(
            "auto_ets",
            5.0,
            ranking_metric_std=0.1
        )
    ])

    result = selector.select(different)

    assert (
        result.champions.iloc[0]["model"]
        == "naive"
    )

    print("[PASS] Accuracy priority")

    # 14. Pooled WMAPE fallback

    sparse = pd.DataFrame([

        make_candidate(
            "naive",
            np.nan,
            rank_eligible=False,
            wmape=100.0,
            mae=10.0
        ),

        make_candidate(
            "croston",
            np.nan,
            rank_eligible=False,
            wmape=65.0,
            mae=6.5
        ),

        make_candidate(
            "tsb",
            np.nan,
            rank_eligible=False,
            wmape=70.0,
            mae=7.0
        )
    ])

    result = selector.select(sparse)

    champion = result.champions.iloc[0]

    assert champion["model"] == "croston"

    assert champion["selection_metric"] == "wmape"

    assert (
        champion["selection_aggregation"]
        == "pooled"
    )

    assert bool(champion["fallback_used"])

    print("[PASS] Pooled WMAPE fallback")

    # 15. All-zero demand MAE fallback

    all_zero = pd.DataFrame([

        make_candidate(
            "naive",
            np.nan,
            rank_eligible=False,
            wmape=np.nan,
            mae=0.0,
            bias=0.0
        ),

        make_candidate(
            "auto_ets",
            np.nan,
            rank_eligible=False,
            wmape=np.nan,
            mae=2.0,
            bias=2.0
        )
    ])

    result = selector.select(all_zero)

    champion = result.champions.iloc[0]

    assert champion["model"] == "naive"

    assert champion["selection_metric"] == "mae"

    assert champion["selection_score"] == 0.0

    print("[PASS] All-zero demand MAE fallback")

    # 16. Common metric enforcement

    mixed = pd.DataFrame([

        make_candidate(
            "naive",
            10.0,
            wmape=40.0
        ),

        make_candidate(
            "croston",
            np.nan,
            rank_eligible=False,
            wmape=20.0
        )
    ])

    result = selector.select(mixed)

    assert (
        result.rankings[
            "selection_aggregation"
        ].nunique() == 1
    )

    assert (
        result.champions.iloc[0]["model"]
        == "croston"
    )

    print("[PASS] Common metric enforcement")

    # 17. Disable fallback

    result = selector.select(

        sparse,

        SelectionConfig(
            enable_metric_fallback=False
        )
    )

    assert result.champions.empty

    assert len(
        result.unselected_series
    ) == 1

    print("[PASS] Optional fallback disabling")

    # 18. Explicit pooled ranking

    pooled = pd.DataFrame([

        make_candidate(
            "naive",
            5.0,
            wmape=12.0
        ),

        make_candidate(
            "auto_ets",
            8.0,
            wmape=6.0
        )
    ])

    result = selector.select(

        pooled,

        SelectionConfig(
            aggregation="pooled"
        )
    )

    champion = result.champions.iloc[0]

    assert champion["model"] == "auto_ets"

    assert not bool(champion["fallback_used"])

    print("[PASS] Explicit pooled ranking")

    # 19. Undefined MASE fallback

    mase = pd.DataFrame([

        make_candidate(
            "naive",
            np.nan,
            ranking_metric="mase",
            rank_eligible=False,
            mae=4.0
        ),

        make_candidate(
            "auto_ets",
            np.nan,
            ranking_metric="mase",
            rank_eligible=False,
            mae=2.0
        )
    ])

    result = selector.select(mase)

    assert (
        result.champions.iloc[0][
            "selection_metric"
        ] == "mae"
    )

    print("[PASS] Undefined MASE fallback")

    # 20. Inconsistent coverage

    inconsistent = basic.copy()

    inconsistent.loc[
        0,
        "observations"
    ] = 15

    result = selector.select(inconsistent)

    assert result.champions.empty

    print("[PASS] Inconsistent coverage rejection")

    # 21. Missing expected series

    result = selector.select(

        basic,

        expected_series=[
            "SKU_001",
            "SKU_MISSING"
        ]
    )

    assert result.summary["total_series"] == 2

    assert (
        result.unselected_series.iloc[0][
            "unique_id"
        ] == "SKU_MISSING"
    )

    print("[PASS] Missing expected series handling")

    # 22. Empty backtesting results

    result = selector.select(

        pd.DataFrame(),

        expected_series=[
            "SKU_001",
            "SKU_002"
        ]
    )

    assert result.champions.empty

    assert len(
        result.unselected_series
    ) == 2

    print("[PASS] Empty result handling")

    # 23. Single eligible model

    result = selector.select(
        basic.iloc[[0]]
    )

    assert len(result.champions) == 1

    assert result.challengers.empty

    print("[PASS] Single eligible model")

    # 24. Duplicate candidate detection

    duplicate = pd.concat([

        basic,

        basic.iloc[[0]]

    ], ignore_index=True)

    expect_error(
        lambda: selector.select(duplicate)
    )

    print("[PASS] Duplicate candidate detection")

    # 25. Required columns

    expect_error(

        lambda: selector.select(
            basic.drop(columns=["mae"])
        )
    )

    print("[PASS] Required column validation")

    # 26. Inconsistent requested metrics

    inconsistent_metric = basic.copy()

    inconsistent_metric.loc[
        0,
        "ranking_metric"
    ] = "mae"

    expect_error(

        lambda: selector.select(
            inconsistent_metric
        )
    )

    print("[PASS] Inconsistent metric detection")

    # 27. Original DataFrame preservation

    original = basic.copy(deep=True)

    selector.select(basic)

    pd.testing.assert_frame_equal(
        original,
        basic
    )

    print("[PASS] Original DataFrame preservation")

    # 28. Deterministic selection

    first = selector.select(basic)

    second = selector.select(

        basic.sample(
            frac=1,
            random_state=42
        )
    )

    pd.testing.assert_frame_equal(

        first.rankings.reset_index(drop=True),

        second.rankings.reset_index(drop=True)
    )

    print("[PASS] Deterministic selection")

    # 29. JSON serialization

    assert json.dumps(
        first.summary,
        allow_nan=False
    )

    print("[PASS] Summary serialization")

    # =============================================
    # INTEGRATION WITH PREVIOUS BENCHMARK
    # =============================================

    benchmark_path = Path(

        "data/processed/"
        "rolling_backtest_benchmark/"
        "model_summary.csv"
    )

    if not benchmark_path.exists():

        raise FileNotFoundError(
            f"Benchmark results not found: "
            f"{benchmark_path}"
        )

    benchmark = pd.read_csv(
        benchmark_path
    )

    expected_series = [

        f"SKU_{index:03d}"

        for index in range(1, 9)
    ]

    integration = selector.select(

        benchmark,

        expected_series=expected_series
    )

    # 30. All eight SKUs receive champions

    assert len(
        integration.champions
    ) == 8

    assert (
        integration.champions[
            "unique_id"
        ].nunique() == 8
    )

    assert (
        integration.unselected_series.empty
    )

    print("[PASS] All eight benchmark SKUs selected")

    # 31. Sparse demand recovery

    sparse_champions = (
        integration.champions.loc[

            integration.champions[
                "unique_id"
            ].isin([
                "SKU_005",
                "SKU_006"
            ])
        ]
    )

    assert len(sparse_champions) == 2

    assert (
        sparse_champions["fallback_used"]
        .all()
    )

    assert (
        sparse_champions[
            "selection_aggregation"
        ] == "pooled"
    ).all()

    print("[PASS] Sparse demand champion recovery")

    # 32. Preserve previously valid champions

    expected_champions = {

        "SKU_001": "recursive_6ma",

        "SKU_002": "auto_ets",

        "SKU_003": "auto_ets",

        "SKU_004": "auto_ets",

        "SKU_007": "auto_arima",

        "SKU_008": "recursive_6ma"
    }

    selected_models = (
        integration.champions
        .set_index("unique_id")["model"]
        .to_dict()
    )

    for series_id, model in (
        expected_champions.items()
    ):

        assert selected_models[series_id] == model

    print("[PASS] Existing champion preservation")

    # 33. All candidates evaluated fairly

    assert len(
        integration.rankings
    ) == 64

    assert len(
        integration.challengers
    ) == 8

    assert (
        integration.rankings
        .groupby("unique_id")[
            "selection_metric"
        ]
        .nunique() == 1
    ).all()

    print("[PASS] Complete candidate comparison")

    # =============================================
    # DISPLAY RESULTS
    # =============================================

    print("\n" + "=" * 75)
    print("FINAL CHAMPION MODELS")
    print("=" * 75)

    display_columns = [

        "unique_id",

        "model",

        "requested_metric",

        "selection_metric",

        "selection_aggregation",

        "selection_score",

        "fallback_used",

        "candidate_count"
    ]

    print(

        integration.champions[
            display_columns
        ]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("CHALLENGER MODELS")
    print("=" * 75)

    print(

        integration.challengers[
            display_columns
        ]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("SPARSE DEMAND FALLBACK RESULTS")
    print("=" * 75)

    print(

        sparse_champions[[

            "unique_id",

            "model",

            "selection_metric",

            "selection_score",

            "wmape",

            "mae",

            "bias",

            "selection_reason"
        ]]

        .round(4)

        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("MODEL SELECTION SUMMARY")
    print("=" * 75)

    print(

        json.dumps(

            integration.summary,

            indent=2,

            allow_nan=False
        )
    )

    # =============================================
    # EXPORT REPORTS
    # =============================================

    output_dir = Path(

        "data/processed/model_selection"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    reports = {

        "champions.csv":
            integration.champions,

        "challengers.csv":
            integration.challengers,

        "model_rankings.csv":
            integration.rankings,

        "unselected_series.csv":
            integration.unselected_series
    }

    for filename, dataframe in reports.items():

        dataframe.to_csv(

            output_dir / filename,

            index=False
        )

    with open(

        output_dir / "selection_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            integration.summary,

            file,

            indent=2,

            allow_nan=False
        )

    print(

        f"\nReports saved to: {output_dir}"
    )

    print(

        f"\nTotal test time: "

        f"{time.perf_counter() - start:.4f}s"
    )

    print(
        "\nAll 33 model selection tests passed."
    )


if __name__ == "__main__":

    main()
