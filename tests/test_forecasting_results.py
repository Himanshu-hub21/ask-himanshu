
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import json
import time

# Windows DLL compatibility.
import torch

import numpy as np
import pandas as pd

from openpyxl import load_workbook

from src.forecasting.schemas import ForecastConfig

from src.forecasting.backtesting import BacktestConfig

from src.forecasting.selection import SelectionConfig

from src.forecasting.pipeline import ForecastingPipeline

from src.forecasting.results import (
    ForecastResultService,
    ExportFile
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

    start = time.perf_counter()

    print("=" * 75)

    print("FORECASTING RESULT AND EXPORT SERVICE TEST")

    print("=" * 75)

    data = pd.read_csv(
        "data/sample_datasets/monthly_demand.csv"
    )

    forecast_config = ForecastConfig(

        date_column="date",

        target_column="demand",

        id_column="sku",

        frequency="MS",

        horizon=6,

        holdout_periods=6,

        ranking_metric="wmape",

        models=[

            "naive",

            "seasonal_naive",

            "recursive_6ma"
        ],

        confidence_levels=[80]
    )

    backtest_config = BacktestConfig(

        mode="rolling_origin",

        n_folds=3,

        validation_horizon=6,

        step_size=6,

        reserve_final_holdout=True
    )

    selection_config = SelectionConfig()

    pipeline = ForecastingPipeline()

    result = pipeline.run(

        data=data,

        forecast_config=forecast_config,

        backtest_config=backtest_config,

        selection_config=selection_config
    )

    service = ForecastResultService(

        result=result,

        forecast_config=forecast_config,

        backtest_config=backtest_config,

        selection_config=selection_config
    )

    # 1. Service initialization

    assert isinstance(
        service,
        ForecastResultService
    )

    print("[PASS] Service initialization")

    # 2. Summary retrieval

    summary = service.get_summary()

    assert summary["status"] == "success"

    assert summary["total_series"] == 8

    print("[PASS] Summary retrieval")

    # 3. Report catalog

    catalog = service.get_report_catalog()

    assert len(catalog) == 21

    assert catalog["report"].is_unique

    print("[PASS] Complete report catalog")

    # 4. Future forecast report

    forecasts = service.get_report(
        "future_forecasts"
    )

    assert len(forecasts) == 48

    print("[PASS] Future forecast report")

    # 5. Historical data report

    assert len(

        service.get_report("historical_data")

    ) == 480

    print("[PASS] Historical data report")

    # 6. Holdout prediction report

    assert len(

        service.get_report("holdout_predictions")

    ) == 48

    print("[PASS] Holdout prediction report")

    # 7. Champion report

    assert len(

        service.get_report("champions")

    ) == 8

    print("[PASS] Champion report")

    # 8. Model ranking report

    assert len(

        service.get_report("model_rankings")

    ) == 24

    print("[PASS] Model ranking report")

    # 9. Backtest report

    assert len(

        service.get_report("backtest_fold_results")

    ) == 72

    print("[PASS] Backtest fold report")

    # 10. Configuration report

    configuration = service.get_report(
        "run_configuration"
    )

    assert set(configuration["section"]) == {

        "forecast",

        "backtest",

        "selection"
    }

    print("[PASS] Configuration report")

    # 11. Invalid report name

    expect_error(

        lambda: service.get_report(
            "unknown_report"
        )
    )

    print("[PASS] Unknown report rejection")

    # 12. Original DataFrame preservation

    original = result.future_forecasts.copy(
        deep=True
    )

    copied = service.get_report(
        "future_forecasts"
    )

    copied.loc[
        copied.index[0],
        "prediction"
    ] = -99999

    pd.testing.assert_frame_equal(

        original,

        result.future_forecasts
    )

    pd.testing.assert_frame_equal(

        original,

        service.get_report("future_forecasts")
    )

    print("[PASS] Report copy isolation")

    # 13. Empty report handling

    assert service.get_report(
        "failures"
    ).empty

    assert "failures" not in service.get_reports()

    assert "failures" in service.get_reports(
        include_empty=True
    )

    print("[PASS] Empty report handling")

    # 14. Report filtering

    selected = service.get_reports([

        "champions",

        "future_forecasts"
    ])

    assert set(selected) == {

        "champions",

        "future_forecasts"
    }

    print("[PASS] Selective report retrieval")

    # 15. JSON-safe numerical conversion

    safe = service.json_safe({

        "nan": np.nan,

        "positive_inf": np.inf,

        "negative_inf": -np.inf,

        "integer": np.int64(10),

        "float": np.float64(2.5),

        "boolean": np.bool_(True),

        "missing": pd.NA
    })

    assert safe["nan"] is None

    assert safe["positive_inf"] is None

    assert safe["negative_inf"] is None

    assert safe["integer"] == 10

    assert safe["float"] == 2.5

    assert safe["boolean"] is True

    assert safe["missing"] is None

    json.dumps(safe, allow_nan=False)

    print("[PASS] JSON-safe numerical conversion")

    # 16. Timestamp serialization

    assert service.json_safe(

        pd.Timestamp("2026-01-01")

    ) == "2026-01-01T00:00:00"

    print("[PASS] Timestamp serialization")

    # 17. Nested data serialization

    nested = service.json_safe({

        "values": np.array([1, 2, 3]),

        "tuple": (1, 2),

        "missing_date": pd.NaT
    })

    assert nested["values"] == [1, 2, 3]

    assert nested["tuple"] == [1, 2]

    assert nested["missing_date"] is None

    print("[PASS] Nested data serialization")

    # 18. Formula injection protection

    malicious_values = [

        "=1+1",

        "+SUM(A1:A2)",

        "-1+2",

        "@SUM(A1:A2)",

        "   =1+1",

        "\t=1+1"
    ]

    for value in malicious_values:

        assert service.sanitize_cell(
            value
        ).startswith("'")

    assert service.sanitize_cell(-100) == -100

    assert service.sanitize_cell(
        "SKU_001"
    ) == "SKU_001"

    print("[PASS] Spreadsheet formula protection")

    # 19. CSV export type

    csv_export = service.export_csv(
        "future_forecasts"
    )

    assert isinstance(csv_export, ExportFile)

    assert csv_export.filename.endswith(".csv")

    assert csv_export.mime_type == "text/csv"

    assert csv_export.size_bytes > 0

    print("[PASS] CSV export metadata")

    # 20. CSV round-trip

    csv_data = pd.read_csv(
        BytesIO(csv_export.content)
    )

    assert len(csv_data) == 48

    np.testing.assert_allclose(

        csv_data["prediction"],

        forecasts["prediction"]
    )

    print("[PASS] CSV round-trip validation")

    # 21. CSV Unicode encoding

    assert csv_export.content.startswith(
        b"\xef\xbb\xbf"
    )

    print("[PASS] CSV UTF-8 BOM encoding")

    # 22. JSON export

    json_export = service.export_json()

    payload = json.loads(
        json_export.content.decode("utf-8")
    )

    assert payload["schema_version"] == "1.0.0"

    assert payload["summary"]["total_series"] == 8

    assert len(

        payload["reports"]["future_forecasts"]

    ) == 48

    print("[PASS] Complete JSON export")

    # 23. Summary-only JSON

    summary_export = service.export_json(
        include_reports=False
    )

    summary_payload = json.loads(
        summary_export.content
    )

    assert "reports" not in summary_payload

    assert "summary" in summary_payload

    print("[PASS] Summary-only JSON export")

    # 24. Excel export

    excel_export = service.export_excel()

    assert excel_export.filename.endswith(".xlsx")

    assert excel_export.size_bytes > 0

    workbook = load_workbook(
        BytesIO(excel_export.content)
    )

    assert "future_forecasts" in workbook.sheetnames

    assert "executive_summary" in workbook.sheetnames

    print("[PASS] Excel workbook export")

    # 25. Excel round-trip

    excel_data = pd.read_excel(

        BytesIO(excel_export.content),

        sheet_name="future_forecasts"
    )

    assert len(excel_data) == 48

    np.testing.assert_allclose(

        excel_data["prediction"],

        forecasts["prediction"]
    )

    print("[PASS] Excel round-trip validation")

    # 26. Excel formatting

    worksheet = workbook["future_forecasts"]

    assert worksheet.freeze_panes == "A2"

    assert worksheet.auto_filter.ref is not None

    assert worksheet["A1"].font.bold

    assert worksheet.max_row == 49

    print("[PASS] Excel worksheet formatting")

    # 27. Excel selective export

    selective_excel = service.export_excel([

        "champions",

        "future_forecasts"
    ])

    selective_workbook = load_workbook(

        BytesIO(selective_excel.content)
    )

    assert selective_workbook.sheetnames == [

        "champions",

        "future_forecasts"
    ]

    print("[PASS] Selective Excel export")

    # 28. Empty Excel export rejection

    expect_error(

        lambda: service.export_excel(
            ["failures"]
        )
    )

    print("[PASS] Empty Excel export rejection")

    # 29. Excel sheet name safety

    used_names = set()

    first = service.get_sheet_name(

        "A" * 40,

        used_names
    )

    second = service.get_sheet_name(

        "A" * 40,

        used_names
    )

    assert len(first) <= 31

    assert len(second) <= 31

    assert first != second

    print("[PASS] Excel sheet name safety")

    # 30. ZIP export

    zip_export = service.export_zip()

    with ZipFile(
        BytesIO(zip_export.content)
    ) as archive:

        assert archive.testzip() is None

        names = archive.namelist()

        assert "future_forecasts.csv" in names

        assert "summary.json" in names

        assert "manifest.json" in names

    print("[PASS] ZIP archive integrity")

    # 31. ZIP manifest

    with ZipFile(
        BytesIO(zip_export.content)
    ) as archive:

        manifest = json.loads(

            archive.read("manifest.json")
        )

        for report in manifest["reports"]:

            assert report["filename"] in (
                archive.namelist()
            )

            assert report["size_bytes"] == len(

                archive.read(report["filename"])
            )

    print("[PASS] ZIP manifest validation")

    # 32. ZIP CSV round-trip

    with ZipFile(
        BytesIO(zip_export.content)
    ) as archive:

        zip_forecasts = pd.read_csv(

            BytesIO(

                archive.read(
                    "future_forecasts.csv"
                )
            )
        )

    assert len(zip_forecasts) == 48

    np.testing.assert_allclose(

        zip_forecasts["prediction"],

        forecasts["prediction"]
    )

    print("[PASS] ZIP CSV round-trip")

    # 33. Empty prediction interval report

    assert service.get_report(
        "prediction_intervals"
    ).empty

    print("[PASS] Unsupported interval handling")

    # 34. Prediction interval transformation

    original_future = result.future_forecasts

    original_holdout = result.holdout_predictions

    try:

        result.future_forecasts = pd.DataFrame({

            "unique_id": ["TEST_SKU"],

            "model": ["chronos_bolt_tiny"],

            "ds": [pd.Timestamp("2026-01-01")],

            "prediction": [100.0],

            "lower_80": [80.0],

            "upper_80": [120.0]
        })

        result.holdout_predictions = pd.DataFrame({

            "unique_id": ["TEST_SKU"],

            "model": ["chronos_bolt_tiny"],

            "ds": [pd.Timestamp("2025-12-01")],

            "prediction": [100.0],

            "actual": [110.0],

            "lower_80": [80.0],

            "upper_80": [120.0]
        })

        interval_service = ForecastResultService(
            result
        )

        intervals = interval_service.get_report(
            "prediction_intervals"
        )

        assert len(intervals) == 2

        assert set(intervals["stage"]) == {

            "future",

            "holdout"
        }

        assert (
            intervals["interval_width"] == 40
        ).all()

        holdout_interval = intervals.loc[

            intervals["stage"] == "holdout"

        ].iloc[0]

        assert bool(
            holdout_interval["covered"]
        )

        future_interval = intervals.loc[

            intervals["stage"] == "future"

        ].iloc[0]

        assert pd.isna(
            future_interval["covered"]
        )

    finally:

        result.future_forecasts = original_future

        result.holdout_predictions = original_holdout

    print("[PASS] Prediction interval transformation")

    # 35. Filename safety

    filename = service.safe_filename(
        "../../forecast report"
    )

    assert "/" not in filename

    assert "\\" not in filename

    print("[PASS] Filename safety")

    # 36. In-memory export content

    for exported in [

        csv_export,

        json_export,

        excel_export,

        zip_export
    ]:

        assert isinstance(
            exported.content,
            bytes
        )

        assert exported.size_bytes == len(
            exported.content
        )

    print("[PASS] In-memory export content")

    # =============================================
    # DISPLAY REPORT CATALOG
    # =============================================

    print("\n" + "=" * 75)

    print("REPORT CATALOG")

    print("=" * 75)

    print(

        catalog[[

            "report",

            "rows",

            "columns",

            "available",

            "included_by_default"

        ]].to_string(index=False)
    )

    # =============================================
    # DISPLAY EXPORT SUMMARY
    # =============================================

    exports = [

        csv_export,

        json_export,

        excel_export,

        zip_export
    ]

    export_summary = pd.DataFrame([

        {

            "filename": exported.filename,

            "size_bytes": exported.size_bytes,

            "size_kb": exported.size_bytes / 1024,

            "mime_type": exported.mime_type
        }

        for exported in exports
    ])

    print("\n" + "=" * 75)

    print("EXPORT SUMMARY")

    print("=" * 75)

    print(

        export_summary[[

            "filename",

            "size_bytes",

            "size_kb"

        ]].round(2).to_string(index=False)
    )

    # =============================================
    # SAVE SYNTHETIC TEST ARTIFACTS ONLY
    # =============================================

    output_dir = Path(

        "data/processed/forecasting_exports"
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    for exported in exports:

        path = output_dir / exported.filename

        path.write_bytes(exported.content)

    catalog.to_csv(

        output_dir / "report_catalog.csv",

        index=False
    )

    print(f"\nReports saved to: {output_dir}")

    print(

        f"\nTotal test time: "

        f"{time.perf_counter() - start:.4f}s"
    )

    print(

        "\nAll 36 forecasting result tests passed."
    )


if __name__ == "__main__":

    main()
