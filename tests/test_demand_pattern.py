
import json
import time


import numpy as np
import pandas as pd

from src.analytics.demand_pattern import (
    DemandPatternClassifier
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


def main():

    print("=" * 65)
    print("DEMAND PATTERN CLASSIFICATION TEST")
    print("=" * 65)

    start = time.perf_counter()

    classifier = DemandPatternClassifier()

    # 1. Smooth demand

    smooth = np.full(24, 100.0)

    result = classifier.classify(smooth)

    assert result.demand_pattern == "smooth"
    assert result.adi == 1.0
    assert result.cv2 == 0.0

    print("[PASS] Smooth demand")

    # 2. Erratic demand

    erratic = np.tile(
        [10.0, 190.0],
        12
    )

    result = classifier.classify(erratic)

    assert result.demand_pattern == "erratic"
    assert result.adi == 1.0
    assert np.isclose(result.cv2, 0.81)

    print("[PASS] Erratic demand")

    # 3. Intermittent demand

    intermittent = np.tile(
        [0.0, 100.0],
        12
    )

    result = classifier.classify(
        intermittent
    )

    assert (
        result.demand_pattern
        == "intermittent"
    )

    assert result.adi == 2.0
    assert result.cv2 == 0.0
    assert result.zero_demand_pct == 50.0

    print("[PASS] Intermittent demand")

    # 4. Lumpy demand

    lumpy = np.tile(
        [0.0, 10.0, 0.0, 190.0],
        6
    )

    result = classifier.classify(lumpy)

    assert result.demand_pattern == "lumpy"
    assert result.adi == 2.0
    assert np.isclose(result.cv2, 0.81)

    print("[PASS] Lumpy demand")

    # 5. All-zero demand

    result = classifier.classify(
        np.zeros(24)
    )

    assert result.demand_pattern == "all_zero"
    assert result.adi is None
    assert result.cv2 is None
    assert result.zero_demand_pct == 100.0
    assert result.trailing_zero_periods == 24

    print("[PASS] All-zero demand")

    # 6. Insufficient history

    result = classifier.classify(
        [10, 20, 30]
    )

    assert (
        result.demand_pattern
        == "insufficient_history"
    )

    print("[PASS] Insufficient history")

    # 7. Single nonzero observation

    result = classifier.classify(
        [0] * 23 + [100]
    )

    assert (
        result.demand_pattern
        == "insufficient_history"
    )

    assert result.adi == 24.0
    assert result.cv2 is None

    print("[PASS] Single nonzero observation")

    # 8. Negative demand

    result = classifier.classify(
        [-10, 20, 30, 40] * 6
    )

    assert (
        result.demand_pattern
        == "negative_demand"
    )

    assert result.adi is None
    assert result.cv2 is None

    assert (
        "croston"
        not in result.recommended_models
    )

    print("[PASS] Negative demand handling")

    # 9. ADI threshold boundary
    # 33 periods / 25 nonzero periods = 1.32

    history = [100] * 25 + [0] * 8

    result = classifier.classify(history)

    assert np.isclose(result.adi, 1.32)

    assert (
        result.demand_pattern
        == "intermittent"
    )

    print("[PASS] ADI threshold boundary")

    # 10. CV2 threshold boundary

    result = classifier.classify(
        [31.0, 169.0] * 12
    )

    assert result.cv2 < 0.49
    assert result.demand_pattern == "smooth"

    result = classifier.classify(
        [30.0, 170.0] * 12
    )

    assert np.isclose(result.cv2, 0.49)
    assert result.demand_pattern == "erratic"

    result = classifier.classify(
        [29.0, 171.0] * 12
    )

    assert result.cv2 > 0.49
    assert result.demand_pattern == "erratic"

    print("[PASS] CV2 threshold boundary")

    # 11. Trailing zero periods

    result = classifier.classify(
        [10, 20, 30, 40, 50, 0, 0, 0]
    )

    assert result.trailing_zero_periods == 3

    print("[PASS] Trailing zero periods")

    # 12. Longest zero-demand run

    result = classifier.classify(
        [10, 0, 0, 0, 0, 20, 0, 0]
    )

    assert result.longest_zero_run == 4
    assert result.trailing_zero_periods == 2

    print("[PASS] Longest zero-demand run")

    # 13. Invalid historical values

    expect_error(
        lambda: classifier.classify(
            [10, np.nan, 20]
        )
    )

    expect_error(
        lambda: classifier.classify(
            [10, np.inf, 20]
        )
    )

    print("[PASS] Invalid history detection")

    # 14. Empty history

    expect_error(
        lambda: classifier.classify([])
    )

    print("[PASS] Empty history detection")

    # 15. Invalid dimensions

    expect_error(
        lambda: classifier.classify(
            [[10, 20], [30, 40]]
        )
    )

    print("[PASS] History dimension validation")

    # 16. Original history preservation

    original = smooth.copy()

    classifier.classify(smooth)

    np.testing.assert_array_equal(
        smooth,
        original
    )

    print("[PASS] Original history preservation")

    # 17. Multiple series classification

    histories = {
        "SKU_SMOOTH": smooth,
        "SKU_ERRATIC": erratic,
        "SKU_INTERMITTENT": intermittent,
        "SKU_LUMPY": lumpy
    }

    frames = []

    for series_id, history in histories.items():

        frames.append(
            pd.DataFrame({
                "unique_id": series_id,
                "ds": pd.date_range(
                    "2023-01-01",
                    periods=len(history),
                    freq="MS"
                ),
                "y": history
            })
        )

    df = pd.concat(
        frames,
        ignore_index=True
    )

    classified = classifier.classify_dataframe(
        df
    )

    assert len(classified) == 4

    expected = {
        "SKU_SMOOTH": "smooth",
        "SKU_ERRATIC": "erratic",
        "SKU_INTERMITTENT": "intermittent",
        "SKU_LUMPY": "lumpy"
    }

    actual = classified.set_index(
        "unique_id"
    )["demand_pattern"].to_dict()

    assert actual == expected

    print("[PASS] Multiple series classification")

    # 18. Custom column mapping

    custom = df.rename(columns={
        "unique_id": "product",
        "ds": "date",
        "y": "demand"
    })

    classified_custom = (
        classifier.classify_dataframe(
            custom,
            id_column="product",
            date_column="date",
            target_column="demand"
        )
    )

    assert len(classified_custom) == 4

    print("[PASS] Custom column mapping")

    # 19. Chronological sorting

    shuffled = df.sample(
        frac=1,
        random_state=42
    )

    shuffled_result = (
        classifier.classify_dataframe(
            shuffled
        )
    )

    pd.testing.assert_frame_equal(
        classified.sort_values(
            "unique_id"
        ).reset_index(drop=True),
        shuffled_result.sort_values(
            "unique_id"
        ).reset_index(drop=True)
    )

    print("[PASS] Chronological sorting")

    # 20. Required columns

    expect_error(
        lambda: classifier.classify_dataframe(
            df.drop(columns=["y"])
        )
    )

    print("[PASS] Required column validation")

    # 21. Duplicate observation handling

    duplicated = pd.concat(
        [df, df.iloc[[0]]],
        ignore_index=True
    )

    expect_error(
        lambda: classifier.classify_dataframe(
            duplicated
        )
    )

    print("[PASS] Duplicate observation detection")

    # 22. JSON serialization

    for history in [
        smooth,
        erratic,
        intermittent,
        lumpy,
        np.zeros(24)
    ]:

        result = classifier.classify(history)

        serialized = json.dumps(
            result.to_dict(),
            allow_nan=False
        )

        assert serialized

    print("[PASS] JSON serialization")

    # 23. Model recommendations

    result = classifier.classify(
        intermittent
    )

    assert "croston" in result.recommended_models
    assert "tsb" in result.recommended_models

    print("[PASS] Model recommendations")

    # 24. DataFrame preservation

    original_df = df.copy(deep=True)

    classifier.classify_dataframe(df)

    pd.testing.assert_frame_equal(
        df,
        original_df
    )

    print("[PASS] Original DataFrame preservation")

    print("\n" + "=" * 65)
    print("DEMAND CLASSIFICATION SUMMARY")
    print("=" * 65)

    print(
        classified[[
            "unique_id",
            "demand_pattern",
            "adi",
            "cv2",
            "zero_demand_pct",
            "trailing_zero_periods"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nSample classification report:")

    print(
        json.dumps(
            classifier.classify(
                intermittent
            ).to_dict(),
            indent=2,
            allow_nan=False
        )
    )

    print(
        f"\nTotal test time: "
        f"{time.perf_counter() - start:.4f}s"
    )

    print(
        "\nAll 24 demand pattern tests passed."
    )


if __name__ == "__main__":
    main()
