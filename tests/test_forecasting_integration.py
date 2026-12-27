
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile

import json
import time
import warnings

# Windows DLL compatibility
import torch

import numpy as np
import pandas as pd

from openpyxl import load_workbook

from src.forecasting.schemas import ForecastConfig

from src.forecasting.backtesting import BacktestConfig

from src.forecasting.selection import SelectionConfig

from src.forecasting.pipeline import ForecastingPipeline

from src.forecasting.results import ForecastResultService

from src.forecasting.registry import ModelRegistry

from src.forecasting.models.chronos import ChronosModelCache


DATA_DIR = Path("data/sample_datasets")

OUTPUT_DIR = Path(
    "data/processed/final_forecasting_integration"
)

BASELINE_MODELS = [
    "naive",
    "seasonal_naive",
    "recursive_6ma"
]


class IntegrationTester:

    def __init__(self):

        self.passed = 0
        self.failed = 0
        self.checks = []
        self.benchmarks = []

        self.pipeline = ForecastingPipeline()

    # =============================================
    # TEST UTILITIES
    # =============================================

    def check(self, condition, name):

        passed = bool(condition)

        self.checks.append({
            "test": name,
            "passed": passed
        })

        if passed:

            self.passed += 1

            print(f"[PASS] {name}")

        else:

            self.failed += 1

            print(f"[FAIL] {name}")

    @staticmethod
    def section(title):

        print("\n" + "=" * 85)

        print(title)

        print("=" * 85)

    @staticmethod
    def load_dataset(filename):

        path = DATA_DIR / filename

        if not path.exists():

            raise FileNotFoundError(
                f"Missing sample dataset: {path}"
            )

        return pd.read_csv(path)

    @staticmethod
    def progress_callback(
        stage,
        progress,
        message
    ):

        print(
            f"[{progress * 100:6.1f}%] "
            f"{stage.upper():15s} | "
            f"{message}"
        )

    # =============================================
    # CONFIGURATION
    # =============================================

    @staticmethod
    def create_forecast_config(
        frequency="MS",
        horizon=6,
        holdout_periods=6,
        id_column="sku",
        models=None,
        missing_strategy="error",
        duplicate_strategy="error"
    ):

        if models is None:

            models = BASELINE_MODELS

        return ForecastConfig(

            date_column="date",

            target_column="demand",

            id_column=id_column,

            frequency=frequency,

            horizon=horizon,

            holdout_periods=holdout_periods,

            ranking_metric="wmape",

            models=models,

            confidence_levels=[80],

            missing_strategy=missing_strategy,

            duplicate_strategy=duplicate_strategy,

            non_negative=True
        )

    @staticmethod
    def create_backtest_config(
        validation_horizon=6,
        minimum_training_periods=12
    ):

        return BacktestConfig(

            mode="rolling_origin",

            n_folds=3,

            validation_horizon=validation_horizon,

            step_size=validation_horizon,

            minimum_training_periods=(
                minimum_training_periods
            ),

            reserve_final_holdout=True,

            max_model_runs=1000
        )

    # =============================================
    # PIPELINE EXECUTION
    # =============================================

    def run_pipeline(
        self,
        name,
        data,
        forecast_config,
        backtest_config,
        show_progress=False
    ):

        start = time.perf_counter()

        original = data.copy(deep=True)

        with warnings.catch_warnings(
            record=True
        ) as captured:

            warnings.simplefilter("always")

            result = self.pipeline.run(

                data=data,

                forecast_config=forecast_config,

                backtest_config=backtest_config,

                selection_config=SelectionConfig(),

                progress_callback=(

                    self.progress_callback

                    if show_progress

                    else None
                )
            )

        elapsed = time.perf_counter() - start

        pd.testing.assert_frame_equal(
            data,
            original
        )

        self.benchmarks.append({

            "dataset": name,

            "frequency": (
                forecast_config.frequency.value
            ),

            "input_rows": len(data),

            "models": len(
                forecast_config.models
            ),

            "series": result.summary[
                "total_series"
            ],

            "successful_series": result.summary[
                "fully_successful_series"
            ],

            "backtest_runs": result.summary[
                "backtest_model_runs"
            ],

            "future_rows": len(
                result.future_forecasts
            ),

            "holdout_wmape": result.summary[
                "holdout_pooled_wmape"
            ],

            "holdout_mae": result.summary[
                "holdout_pooled_mae"
            ],

            "quality_warnings": len(
                result.quality_warnings
            ),

            "runtime_warnings": len(captured),

            "execution_seconds": elapsed
        })

        if captured:

            warning_messages = sorted({

                str(item.message)

                for item in captured
            })

            print("\nRuntime warnings:")

            for message in warning_messages[:5]:

                print(f"  - {message}")

        return result

    # =============================================
    # COMMON RESULT VALIDATION
    # =============================================

    def validate_result(
        self,
        name,
        result,
        expected_series,
        config
    ):

        self.check(

            result.summary["status"] == "success",

            f"{name}: pipeline execution"
        )

        self.check(

            len(result.selection.champions)
            == expected_series,

            f"{name}: champion coverage"
        )

        self.check(

            len(result.holdout_predictions)
            == expected_series
            * config.holdout_periods,

            f"{name}: holdout coverage"
        )

        self.check(

            len(result.future_forecasts)
            == expected_series * config.horizon,

            f"{name}: future forecast coverage"
        )

        self.check(

            result.failures.empty,

            f"{name}: no pipeline failures"
        )

        self.check(

            len(result.demand_diagnostics)
            == expected_series,

            f"{name}: demand diagnostics"
        )

        self.check(

            len(result.seasonality_diagnostics)
            == expected_series,

            f"{name}: seasonality diagnostics"
        )

        predictions = result.future_forecasts

        valid_predictions = (

            not predictions.empty

            and np.isfinite(

                predictions[
                    "prediction"
                ].to_numpy(dtype=float)

            ).all()
        )

        self.check(

            valid_predictions,

            f"{name}: finite predictions"
        )

        self.check(

            not predictions.empty

            and (

                predictions["prediction"] >= 0

            ).all(),

            f"{name}: nonnegative forecasts"
        )

        self.check(

            not predictions.empty

            and not predictions.duplicated(

                subset=["unique_id", "ds"]

            ).any(),

            f"{name}: unique forecast dates"
        )

        # Validate forecast frequency and
        # historical/future date isolation.

        valid_dates = not predictions.empty

        for series_id, group in predictions.groupby(
            "unique_id"
        ):

            historical = (

                result.preprocessing.historical_data
            )

            historical = historical.loc[

                historical["unique_id"] == series_id
            ]

            last_date = historical["ds"].max()

            offset = pd.tseries.frequencies.to_offset(
                config.frequency.value
            )

            expected_dates = pd.date_range(

                start=last_date + offset,

                periods=config.horizon,

                freq=config.frequency.value
            )

            actual_dates = pd.DatetimeIndex(

                group.sort_values("ds")["ds"]
            )

            if not actual_dates.equals(
                expected_dates
            ):

                valid_dates = False

        self.check(

            valid_dates,

            f"{name}: forecast frequency alignment"
        )

    # =============================================
    # MONTHLY DATASET
    # =============================================

    def test_monthly(self):

        self.section("MONTHLY DATASET INTEGRATION")

        data = self.load_dataset(
            "monthly_demand.csv"
        )

        config = self.create_forecast_config()

        backtest = self.create_backtest_config()

        result = self.run_pipeline(

            "monthly_baseline",

            data,

            config,

            backtest
        )

        self.validate_result(

            "Monthly",

            result,

            8,

            config
        )

        diagnostics = (
            result.seasonality_diagnostics
        )

        self.check(

            (

                diagnostics["total_periods"] == 54

            ).all(),

            "Monthly: diagnostics use training only"
        )

        self.check(

            (

                diagnostics["season_length"] == 12

            ).all(),

            "Monthly: seasonal period correctness"
        )

        self.check(

            "seasonal_strength"
            in diagnostics.columns,

            "Monthly: seasonal strength available"
        )

        self.check(

            "trend_strength"
            in diagnostics.columns,

            "Monthly: trend strength available"
        )

        return data, config, backtest, result

    # =============================================
    # DIAGNOSTIC LEAKAGE PREVENTION
    # =============================================

    def test_diagnostic_isolation(
        self,
        data,
        config,
        backtest,
        original_result
    ):

        self.section("DIAGNOSTIC LEAKAGE PREVENTION")

        modified = data.copy(deep=True)

        modified["date"] = pd.to_datetime(
            modified["date"]
        )

        holdout_start = (

            original_result
            .preprocessing
            .holdout_data["ds"]
            .min()
        )

        modified.loc[

            modified["date"] >= holdout_start,

            "demand"

        ] = 10000.0

        modified_result = self.pipeline.run(

            modified,

            config,

            backtest
        )

        try:

            pd.testing.assert_frame_equal(

                original_result.demand_diagnostics,

                modified_result.demand_diagnostics
            )

            demand_isolated = True

        except AssertionError:

            demand_isolated = False

        self.check(

            demand_isolated,

            "Demand diagnostics holdout isolation"
        )

        try:

            pd.testing.assert_frame_equal(

                original_result.seasonality_diagnostics,

                modified_result.seasonality_diagnostics
            )

            seasonality_isolated = True

        except AssertionError:

            seasonality_isolated = False

        self.check(

            seasonality_isolated,

            "Seasonality diagnostics holdout isolation"
        )

        original_champions = (

            original_result.selection.champions

            .set_index("unique_id")["model"]

            .sort_index()
        )

        modified_champions = (

            modified_result.selection.champions

            .set_index("unique_id")["model"]

            .sort_index()
        )

        self.check(

            original_champions.equals(
                modified_champions
            ),

            "Champion selection holdout isolation"
        )

    # =============================================
    # WEEKLY DATASET
    # =============================================

    def test_weekly(self):

        self.section("WEEKLY DATASET INTEGRATION")

        data = self.load_dataset(
            "weekly_demand.csv"
        )

        config = self.create_forecast_config(

            frequency="W-MON",

            horizon=8,

            holdout_periods=8
        )

        backtest = self.create_backtest_config(

            validation_horizon=8,

            minimum_training_periods=52
        )

        result = self.run_pipeline(

            "weekly_baseline",

            data,

            config,

            backtest
        )

        self.validate_result(

            "Weekly",

            result,

            8,

            config
        )

        self.check(

            (

                result.seasonality_diagnostics[
                    "season_length"
                ] == 52

            ).all(),

            "Weekly: seasonal period correctness"
        )

        self.check(

            (

                result.future_forecasts["ds"]
                .dt.dayofweek == 0

            ).all(),

            "Weekly: Monday alignment"
        )

    # =============================================
    # DAILY DATASET
    # =============================================

    def test_daily(self):

        self.section("DAILY DATASET INTEGRATION")

        data = self.load_dataset(
            "daily_demand.csv"
        )

        config = self.create_forecast_config(

            frequency="D",

            horizon=14,

            holdout_periods=14
        )

        backtest = self.create_backtest_config(

            validation_horizon=14,

            minimum_training_periods=28
        )

        result = self.run_pipeline(

            "daily_baseline",

            data,

            config,

            backtest
        )

        self.validate_result(

            "Daily",

            result,

            8,

            config
        )

        self.check(

            (

                result.seasonality_diagnostics[
                    "season_length"
                ] == 7

            ).all(),

            "Daily: seasonal period correctness"
        )

    # =============================================
    # SINGLE SERIES DATASET
    # =============================================

    def test_single_series(self):

        self.section("SINGLE SERIES INTEGRATION")

        # Construct single-series input from
        # our existing monthly sample.

        data = self.load_dataset(
            "monthly_demand.csv"
        )

        data = (

            data.loc[
                data["sku"] == "SKU_004",
                ["date", "demand"]
            ]

            .reset_index(drop=True)
        )

        config = self.create_forecast_config(

            id_column=None
        )

        backtest = self.create_backtest_config()

        result = self.run_pipeline(

            "single_series",

            data,

            config,

            backtest
        )

        self.validate_result(

            "Single series",

            result,

            1,

            config
        )

        self.check(

            set(

                result.future_forecasts["unique_id"]

            ) == {"series_1"},

            "Single series: generated identifier"
        )

    # =============================================
    # DIRTY DATASET
    # =============================================

    def test_dirty_data(self):

        self.section("DIRTY DATA INTEGRATION")

        data = self.load_dataset(
            "monthly_demand.csv"
        )

        # Introduce deterministic data quality
        # problems in the training history.

        data.loc[
            [5, 15, 25, 35, 45],
            "demand"
        ] = np.nan

        data = data.drop(

            index=[6, 16, 26, 36, 46]
        )

        duplicates = data.iloc[
            [0, 1, 2, 3, 4]
        ].copy()

        data = pd.concat(

            [data, duplicates],

            ignore_index=True
        )

        config = self.create_forecast_config(

            missing_strategy="zero",

            duplicate_strategy="mean"
        )

        backtest = self.create_backtest_config()

        result = self.run_pipeline(

            "dirty_monthly",

            data,

            config,

            backtest
        )

        self.validate_result(

            "Dirty monthly",

            result,

            8,

            config
        )

        summary = result.preprocessing.summary

        self.check(

            summary["duplicates_removed"] == 5,

            "Dirty data: duplicate repair"
        )

        self.check(

            summary["inserted_periods"] == 5,

            "Dirty data: missing period repair"
        )

        self.check(

            summary["training_imputed_values"] == 10,

            "Dirty data: missing value imputation"
        )

        self.check(

            len(

                result.preprocessing.historical_data

            ) == 480,

            "Dirty data: restored historical coverage"
        )

        strict_config = (
            self.create_forecast_config()
        )

        rejected = False

        try:

            self.pipeline.run(

                data,

                strict_config,

                backtest
            )

        except ValueError:

            rejected = True

        self.check(

            rejected,

            "Dirty data: strict validation rejection"
        )

    # =============================================
    # ALL EIGHT FORECASTING MODELS
    # =============================================

    def test_full_model_pipeline(self):

        self.section("FULL MODEL PIPELINE INTEGRATION")

        data = self.load_dataset(
            "monthly_demand.csv"
        )

        registry = ModelRegistry()

        models = [

            spec.name

            for spec in registry.list_models(
                available_only=True
            )
        ]

        config = self.create_forecast_config(

            models=models
        )

        backtest = self.create_backtest_config()

        result = self.run_pipeline(

            "monthly_full_models",

            data,

            config,

            backtest,

            show_progress=True
        )

        self.validate_result(

            "Full models",

            result,

            8,

            config
        )

        self.check(

            len(models) == 8,

            "Full models: eight available models"
        )

        self.check(

            result.summary["backtest_model_runs"]
            == 192,

            "Full models: 192 backtest executions"
        )

        self.check(

            result.summary["backtest_failed_runs"]
            == 0,

            "Full models: no backtest failures"
        )

        self.check(

            len(result.selection.rankings) == 64,

            "Full models: complete rankings"
        )

        cache = ChronosModelCache.cache_info()

        self.check(

            cache["loaded_models"] >= 1,

            "Full models: Chronos model cache"
        )

        return result, config, backtest

    # =============================================
    # REPORT AND EXPORT INTEGRATION
    # =============================================

    def test_exports(
        self,
        result,
        config,
        backtest
    ):

        self.section("FINAL REPORT EXPORT INTEGRATION")

        service = ForecastResultService(

            result=result,

            forecast_config=config,

            backtest_config=backtest,

            selection_config=SelectionConfig()
        )

        catalog = service.get_report_catalog()

        self.check(

            len(catalog) == 21,

            "Exports: complete report catalog"
        )

        self.check(

            len(

                service.get_report(
                    "seasonality_diagnostics"
                )

            ) == 8,

            "Exports: seasonality report integration"
        )

        self.check(

            "seasonality_diagnostics"

            in service.get_reports(),

            "Exports: default seasonality report"
        )

        intervals = service.get_report(
            "prediction_intervals"
        )

        if intervals.empty:

            # Chronos is not guaranteed to win.
            # An empty champion interval report
            # is therefore a valid outcome.

            chronos_selected = (

                result.selection.champions["model"]

                == "chronos_bolt_tiny"

            ).any()

            self.check(

                not chronos_selected,

                "Exports: no interval-capable champion"
            )

        else:

            self.check(

                (

                    intervals["lower_bound"]

                    <= intervals["upper_bound"]

                ).all(),

                "Exports: valid prediction intervals"
            )

            self.check(

                (

                    intervals["interval_width"] >= 0

                ).all(),

                "Exports: nonnegative interval widths"
            )

            self.check(

                set(intervals["stage"])

                == {"holdout", "future"},

                "Exports: holdout and future intervals"
            )

        # CSV export

        csv_file = service.export_csv(
            "future_forecasts"
        )

        csv_data = pd.read_csv(
            BytesIO(csv_file.content)
        )

        self.check(

            len(csv_data) == 48,

            "Exports: CSV round-trip"
        )

        # JSON export

        json_file = service.export_json()

        payload = json.loads(
            json_file.content
        )

        self.check(

            len(

                payload["reports"][
                    "seasonality_diagnostics"
                ]

            ) == 8,

            "Exports: JSON seasonality integration"
        )

        self.check(

            len(

                payload["reports"][
                    "future_forecasts"
                ]

            ) == 48,

            "Exports: JSON forecast integration"
        )

        # Excel export

        excel_file = service.export_excel()

        workbook = load_workbook(

            BytesIO(excel_file.content),

            read_only=True
        )

        try:

            self.check(

                "seasonality_diagnostics"
                in workbook.sheetnames,

                "Exports: Excel seasonality worksheet"
            )

            self.check(

                "future_forecasts"
                in workbook.sheetnames,

                "Exports: Excel forecast worksheet"
            )

            if not intervals.empty:

                self.check(

                    "prediction_intervals"
                    in workbook.sheetnames,

                    "Exports: Excel prediction intervals"
                )

        finally:

            workbook.close()

        # ZIP export

        zip_file = service.export_zip()

        with ZipFile(

            BytesIO(zip_file.content)

        ) as archive:

            self.check(

                archive.testzip() is None,

                "Exports: ZIP integrity"
            )

            self.check(

                "seasonality_diagnostics.csv"

                in archive.namelist(),

                "Exports: ZIP seasonality integration"
            )

            self.check(

                "manifest.json"

                in archive.namelist(),

                "Exports: ZIP manifest"
            )

        # Save synthetic test artifacts only.

        OUTPUT_DIR.mkdir(

            parents=True,

            exist_ok=True
        )

        for exported in [

            csv_file,

            json_file,

            excel_file,

            zip_file
        ]:

            path = OUTPUT_DIR / exported.filename

            path.write_bytes(
                exported.content
            )

        catalog.to_csv(

            OUTPUT_DIR / "report_catalog.csv",

            index=False
        )

        result.seasonality_diagnostics.to_csv(

            OUTPUT_DIR / "seasonality_diagnostics.csv",

            index=False
        )

        result.demand_diagnostics.to_csv(

            OUTPUT_DIR / "demand_diagnostics.csv",

            index=False
        )

        return service

    # =============================================
    # RUNTIME COMPATIBILITY
    # =============================================

    def test_embedding_compatibility(self):

        self.section("FORECASTING AND RAG COMPATIBILITY")

        try:

            from src.embeddings import (
                EmbeddingGenerator
            )

            generator = EmbeddingGenerator()

            vector = generator.embed_query(

                "What forecasting models "
                "does Himanshu use?"
            )

            vector = np.asarray(

                vector,

                dtype=float
            )

            self.check(

                vector.shape == (384,),

                "Runtime: FastEmbed dimension"
            )

            self.check(

                np.isfinite(vector).all(),

                "Runtime: finite embedding values"
            )

            self.check(

                np.linalg.norm(vector) > 0,

                "Runtime: nonzero embedding"
            )

            self.check(

                torch.isfinite(

                    torch.tensor([1.0, 2.0])

                ).all().item(),

                "Runtime: PyTorch after FastEmbed"
            )

            from src.rag_pipeline import RAGPipeline

            self.check(

                callable(RAGPipeline),

                "Runtime: RAG pipeline import"
            )

        except Exception as error:

            self.check(

                False,

                "Runtime compatibility: "
                f"{type(error).__name__}: {error}"
            )

    # =============================================
    # RESOURCE PROTECTION
    # =============================================

    def test_resource_protection(self):

        self.section("RESOURCE PROTECTION")

        data = self.load_dataset(
            "monthly_demand.csv"
        )

        config = self.create_forecast_config()

        backtest = BacktestConfig(

            n_folds=3,

            validation_horizon=6,

            step_size=6,

            max_model_runs=10
        )

        rejected = False

        try:

            self.pipeline.run(

                data,

                config,

                backtest
            )

        except ValueError:

            rejected = True

        self.check(

            rejected,

            "Resource protection: excessive model runs"
        )

        oversized = pd.concat(

            [data] * 110,

            ignore_index=True
        )

        rejected = False

        try:

            self.pipeline.run(

                oversized,

                config
            )

        except ValueError:

            rejected = True

        self.check(

            rejected,

            "Resource protection: excessive input rows"
        )

    # =============================================
    # FINAL SUMMARY
    # =============================================

    def finish(self, elapsed):

        self.section("DATASET BENCHMARK SUMMARY")

        benchmark = pd.DataFrame(
            self.benchmarks
        )

        print(

            benchmark.round(4)
            .to_string(index=False)
        )

        self.section("FINAL INTEGRATION SUMMARY")

        summary = {

            "status": (

                "success"

                if self.failed == 0

                else "failed"
            ),

            "total_checks": (

                self.passed + self.failed
            ),

            "passed_checks": self.passed,

            "failed_checks": self.failed,

            "dataset_benchmarks": len(
                self.benchmarks
            ),

            "execution_seconds": elapsed,

            "chronos_cache": (
                ChronosModelCache.cache_info()
            )
        }

        print(

            json.dumps(

                summary,

                indent=2,

                allow_nan=False
            )
        )

        OUTPUT_DIR.mkdir(

            parents=True,

            exist_ok=True
        )

        benchmark.to_csv(

            OUTPUT_DIR / "dataset_benchmarks.csv",

            index=False
        )

        pd.DataFrame(self.checks).to_csv(

            OUTPUT_DIR / "integration_checks.csv",

            index=False
        )

        with open(

            OUTPUT_DIR / "integration_summary.json",

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                summary,

                file,

                indent=2,

                allow_nan=False
            )

        print(

            f"\nReports saved to: {OUTPUT_DIR}"
        )

        if self.failed:

            raise AssertionError(

                f"{self.failed} integration "
                "checks failed."
            )

        print(

            f"\nAll {self.passed} final "
            "integration checks passed."
        )


def main():

    start = time.perf_counter()

    tester = IntegrationTester()

    tester.section(
        "FINAL FORECASTING BACKEND INTEGRATION"
    )

    print(
        f"PyTorch version: {torch.__version__}"
    )

    print(
        f"NumPy version: {np.__version__}"
    )

    print(
        f"Pandas version: {pd.__version__}"
    )

    # 1. Monthly integration

    (
        data,
        config,
        backtest,
        monthly_result

    ) = tester.test_monthly()

    # 2. Leakage prevention

    tester.test_diagnostic_isolation(

        data,

        config,

        backtest,

        monthly_result
    )

    # 3. Weekly integration

    tester.test_weekly()

    # 4. Daily integration

    tester.test_daily()

    # 5. Single-series integration

    tester.test_single_series()

    # 6. Dirty data integration

    tester.test_dirty_data()

    # 7. Full forecasting model integration

    (
        full_result,
        full_config,
        full_backtest

    ) = tester.test_full_model_pipeline()

    # 8. Final report integration

    tester.test_exports(

        full_result,

        full_config,

        full_backtest
    )

    # 9. Forecasting and RAG compatibility

    tester.test_embedding_compatibility()

    # 10. Resource protection

    tester.test_resource_protection()

    # 11. Final summary

    tester.finish(

        time.perf_counter() - start
    )


if __name__ == "__main__":

    main()
