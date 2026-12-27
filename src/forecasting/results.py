
from dataclasses import dataclass, asdict, is_dataclass
from datetime import datetime, date, timezone
from enum import Enum
from io import BytesIO
from typing import Any
from zipfile import ZipFile, ZIP_DEFLATED

import json
import math
import re

import numpy as np
import pandas as pd

from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter


@dataclass(frozen=True)
class ExportFile:

    filename: str
    content: bytes
    mime_type: str

    @property
    def size_bytes(self) -> int:
        return len(self.content)


class ForecastResultService:

    SCHEMA_VERSION = "1.0.0"

    REPORT_DESCRIPTIONS = {
        "executive_summary": "Overall forecasting performance.",
        "future_forecasts": "Future champion model predictions.",
        "historical_data": "Historical data and imputation indicators.",
        "training_data": "Training observations.",
        "holdout_data": "Reserved independent holdout actuals.",
        "holdout_predictions": "Independent actual versus predicted values.",
        "holdout_metrics": "Independent forecast accuracy metrics.",
        "champions": "Selected champion models.",
        "challengers": "Alternative forecasting models.",
        "model_rankings": "Complete model candidate rankings.",
        "demand_diagnostics": "Demand classification and ADI/CV2.",
        "seasonality_diagnostics": "Seasonality and trend diagnostics.",
        "backtest_summary": "Aggregated backtesting performance.",
        "backtest_folds": "Rolling-origin fold definitions.",
        "backtest_fold_results": "Individual fold performance.",
        "backtest_predictions": "Historical validation predictions.",
        "prediction_intervals": "Available forecast uncertainty bounds.",
        "quality_warnings": "Forecast reliability warnings.",
        "series_status": "Execution status per series.",
        "failures": "Pipeline execution failures.",
        "run_configuration": "Forecasting configuration and settings."
    }

    DEFAULT_REPORTS = (
        "executive_summary",
        "future_forecasts",
        "holdout_predictions",
        "holdout_metrics",
        "champions",
        "challengers",
        "model_rankings",
        "demand_diagnostics",
        "seasonality_diagnostics",
        "prediction_intervals",
        "quality_warnings",
        "series_status",
        "failures",
        "run_configuration"
    )

    # =================================================
    # INITIALIZATION
    # =================================================

    def __init__(
        self,
        result,
        forecast_config=None,
        backtest_config=None,
        selection_config=None
    ):

        self.result = result

        self.forecast_config = forecast_config
        self.backtest_config = backtest_config
        self.selection_config = selection_config

        self.generated_at = datetime.now(
            timezone.utc
        ).isoformat()

        self._reports = self.build_reports()

    # =================================================
    # JSON SERIALIZATION
    # =================================================

    @classmethod
    
    @classmethod
    def json_safe(cls, value: Any):

        if value is None or value is pd.NA:
            return None

        if value is pd.NaT:
            return None

        if isinstance(value, Enum):
            return cls.json_safe(value.value)

        if isinstance(value, np.ndarray):
            return cls.json_safe(value.tolist())

        if isinstance(value, np.generic):
            return cls.json_safe(value.item())

        if isinstance(value, bool):
            return value

        if isinstance(value, float):

            if not math.isfinite(value):
                return None

            return value

        if isinstance(value, (datetime, date, pd.Timestamp)):
            return value.isoformat()

        if isinstance(value, dict):

            return {
                str(key): cls.json_safe(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):

            return [
                cls.json_safe(item)
                for item in value
            ]

        if isinstance(value, (str, int)):
            return value

        # Pydantic model support
        if hasattr(value, "model_dump"):

            return cls.json_safe(
                value.model_dump()
            )

        # Python dataclass support
        if is_dataclass(value) and not isinstance(value, type):

            return cls.json_safe(
                asdict(value)
            )

        raise TypeError(
            f"Unsupported serialization type: "
            f"{type(value).__name__}"
        )


    @classmethod
    def dataframe_to_records(cls, dataframe):

        return cls.json_safe(
            dataframe.to_dict("records")
        )

    # =================================================
    # SPREADSHEET SAFETY
    # =================================================

    @staticmethod
    def sanitize_cell(value):

        if not isinstance(value, str):
            return value

        # Prevent spreadsheet formula injection.
        stripped = value.lstrip()

        if (
            stripped.startswith(
                ("=", "+", "-", "@")
            )
            or value.startswith(
                ("\t", "\r", "\n")
            )
        ):

            return "'" + value

        return value

    @classmethod
    def prepare_export_dataframe(cls, dataframe):

        output = dataframe.copy(deep=True)

        def prepare_value(value):

            if isinstance(
                value,
                (list, tuple, dict, np.ndarray)
            ):

                value = json.dumps(
                    cls.json_safe(value),
                    ensure_ascii=False,
                    allow_nan=False
                )

            if isinstance(value, Enum):
                value = value.value

            if isinstance(value, pd.Timestamp):

                if value.tzinfo is not None:
                    value = value.isoformat()

            if isinstance(value, (float, np.floating)):

                if not np.isfinite(value):
                    return None

            return cls.sanitize_cell(value)

        for column in output.columns:

            output[column] = (
                output[column].map(prepare_value)
            )

        output.columns = [
            cls.sanitize_cell(str(column))
            for column in output.columns
        ]

        return output

    # =================================================
    # SUMMARY REPORT
    # =================================================

    def build_executive_summary(self):

        records = []

        metadata = {

            "schema_version": self.SCHEMA_VERSION,

            "generated_at_utc": self.generated_at,

            **self.result.summary
        }

        for metric, value in metadata.items():

            records.append({

                "metric": metric,

                "value": self.json_safe(value)
            })

        return pd.DataFrame(records)

    # =================================================
    # CONFIGURATION REPORT
    # =================================================

    def build_configuration_report(self):

        records = []

        configurations = {

            "forecast": self.forecast_config,

            "backtest": self.backtest_config,

            "selection": self.selection_config
        }

        for section, config in configurations.items():

            if config is None:
                continue

            settings = self.json_safe(config)

            for parameter, value in settings.items():

                records.append({

                    "section": section,

                    "parameter": parameter,

                    "value": value
                })

        return pd.DataFrame(

            records,

            columns=[
                "section",
                "parameter",
                "value"
            ]
        )

    # =================================================
    # PREDICTION INTERVAL REPORT
    # =================================================

    def build_interval_report(self):

        columns = [

            "unique_id",
            "model",
            "ds",
            "stage",
            "confidence_level",
            "prediction",
            "lower_bound",
            "upper_bound",
            "interval_width",
            "actual",
            "covered"
        ]

        records = []

        datasets = {

            "holdout": self.result.holdout_predictions,

            "future": self.result.future_forecasts
        }

        for stage, dataframe in datasets.items():

            if dataframe.empty:
                continue

            levels = []

            for column in dataframe.columns:

                if not column.startswith("lower_"):
                    continue

                level = column.removeprefix("lower_")

                if f"upper_{level}" in dataframe.columns:
                    levels.append(level)

            for level in levels:

                lower_column = f"lower_{level}"
                upper_column = f"upper_{level}"

                valid = dataframe.loc[

                    dataframe[lower_column].notna()

                    & dataframe[upper_column].notna()
                ]

                for row in valid.to_dict("records"):

                    lower = float(row[lower_column])
                    upper = float(row[upper_column])

                    if not (
                        np.isfinite(lower)
                        and np.isfinite(upper)
                        and lower <= upper
                    ):

                        raise ValueError(
                            "Invalid prediction interval."
                        )

                    actual = row.get("actual")

                    observed = (
                        actual is not None
                        and pd.notna(actual)
                        and np.isfinite(actual)
                    )

                    covered = (

                        bool(lower <= actual <= upper)

                        if observed

                        else None
                    )

                    records.append({

                        "unique_id": row["unique_id"],

                        "model": row["model"],

                        "ds": row["ds"],

                        "stage": stage,

                        "confidence_level": float(level),

                        "prediction": row["prediction"],

                        "lower_bound": lower,

                        "upper_bound": upper,

                        "interval_width": upper - lower,

                        "actual": actual if observed else None,

                        "covered": covered
                    })

        return pd.DataFrame(
            records,
            columns=columns
        )

    # =================================================
    # REPORT REGISTRY
    # =================================================

    def build_reports(self):

        result = self.result

        reports = {

            "executive_summary":
                self.build_executive_summary(),

            "future_forecasts":
                result.future_forecasts,

            "historical_data":
                result.preprocessing.historical_data,

            "training_data":
                result.preprocessing.training_data,

            "holdout_data":
                result.preprocessing.holdout_data,

            "holdout_predictions":
                result.holdout_predictions,

            "holdout_metrics":
                result.holdout_metrics,

            "champions":
                result.selection.champions,

            "challengers":
                result.selection.challengers,

            "model_rankings":
                result.selection.rankings,

            "demand_diagnostics":
                result.demand_diagnostics,

            "seasonality_diagnostics":
                getattr(
                    result,
                    "seasonality_diagnostics",
                    pd.DataFrame()
                ),

            "backtest_summary":
                result.backtesting.model_summary,

            "backtest_folds":
                result.backtesting.fold_definitions,

            "backtest_fold_results":
                result.backtesting.fold_results,

            "backtest_predictions":
                result.backtesting.predictions,

            "prediction_intervals":
                self.build_interval_report(),

            "quality_warnings":
                result.quality_warnings,

            "series_status":
                result.series_status,

            "failures":
                result.failures,

            "run_configuration":
                self.build_configuration_report()
        }

        return {

            name: dataframe.copy(deep=True)

            for name, dataframe in reports.items()
        }

    def get_report(self, name):

        if name not in self._reports:

            raise ValueError(
                f"Unknown report: {name}"
            )

        return self._reports[name].copy(deep=True)

    def get_reports(
        self,
        report_names=None,
        include_empty=False
    ):

        if report_names is None:
            report_names = self.DEFAULT_REPORTS

        if isinstance(report_names, str):
            report_names = [report_names]

        reports = {}

        for name in report_names:

            dataframe = self.get_report(name)

            if not include_empty and dataframe.empty:
                continue

            reports[name] = dataframe

        return reports

    def get_report_catalog(self):

        records = []

        for name, dataframe in self._reports.items():

            records.append({

                "report": name,

                "description":
                    self.REPORT_DESCRIPTIONS[name],

                "rows": len(dataframe),

                "columns": len(dataframe.columns),

                "available": not dataframe.empty,

                "included_by_default":
                    name in self.DEFAULT_REPORTS
            })

        return pd.DataFrame(records)

    # =================================================
    # SUMMARY ACCESS
    # =================================================

    def get_summary(self):

        return self.json_safe(
            self.result.summary
        )

    # =================================================
    # FILENAME SAFETY
    # =================================================

    @staticmethod
    def safe_filename(name):

        name = re.sub(
            r"[^a-zA-Z0-9_.-]+",
            "_",
            str(name)
        )

        name = name.strip("._")

        return name[:100] or "forecast_report"

    # =================================================
    # CSV EXPORT
    # =================================================

    def export_csv(self, report_name):

        dataframe = self.prepare_export_dataframe(
            self.get_report(report_name)
        )

        content = dataframe.to_csv(
            index=False,
            na_rep=""
        ).encode("utf-8-sig")

        return ExportFile(

            filename=(
                self.safe_filename(report_name)
                + ".csv"
            ),

            content=content,

            mime_type="text/csv"
        )

    # =================================================
    # JSON EXPORT
    # =================================================

    def export_json(
        self,
        report_names=None,
        include_reports=True
    ):

        payload = {

            "schema_version": self.SCHEMA_VERSION,

            "generated_at_utc": self.generated_at,

            "summary": self.get_summary()
        }

        if include_reports:

            reports = self.get_reports(
                report_names,
                include_empty=True
            )

            payload["reports"] = {

                name: self.dataframe_to_records(dataframe)

                for name, dataframe in reports.items()
            }

        content = json.dumps(

            self.json_safe(payload),

            indent=2,

            ensure_ascii=False,

            allow_nan=False

        ).encode("utf-8")

        return ExportFile(

            filename="forecast_results.json",

            content=content,

            mime_type="application/json"
        )

    # =================================================
    # EXCEL SHEET NAME
    # =================================================

    @staticmethod
    def get_sheet_name(name, used_names):

        cleaned = re.sub(
            r"[\[\]:*?/\\]",
            "_",
            name
        )

        cleaned = cleaned.strip("'")

        base = cleaned[:31] or "Report"

        candidate = base
        counter = 1

        while candidate.lower() in used_names:

            suffix = f"_{counter}"

            candidate = (
                base[:31 - len(suffix)]
                + suffix
            )

            counter += 1

        used_names.add(candidate.lower())

        return candidate

    # =================================================
    # EXCEL FORMATTING
    # =================================================

    @staticmethod
    def format_worksheet(worksheet):

        header_fill = PatternFill(

            fill_type="solid",

            fgColor="17365D"
        )

        for cell in worksheet[1]:

            cell.fill = header_fill

            cell.font = Font(

                bold=True,

                color="FFFFFF"
            )

            cell.alignment = Alignment(

                vertical="center",

                wrap_text=True
            )

        worksheet.row_dimensions[1].height = 30

        worksheet.freeze_panes = "A2"

        if worksheet.max_row > 1:

            worksheet.auto_filter.ref = (
                worksheet.dimensions
            )

        for column_index in range(
            1,
            worksheet.max_column + 1
        ):

            max_length = 0

            # Limit width calculation to 200 rows.
            for row_index in range(

                1,

                min(worksheet.max_row, 200) + 1
            ):

                cell = worksheet.cell(
                    row=row_index,
                    column=column_index
                )

                value = cell.value

                if value is not None:

                    max_length = max(

                        max_length,

                        len(str(value))
                    )

            worksheet.column_dimensions[

                get_column_letter(column_index)

            ].width = min(

                max(max_length + 3, 12),

                45
            )

        # Preserve full numerical precision.
        # Only change the displayed formatting.
        for row in worksheet.iter_rows(min_row=2):

            for cell in row:

                if isinstance(cell.value, float):

                    cell.number_format = "0.0000"

    # =================================================
    # EXCEL EXPORT
    # =================================================

    def export_excel(
        self,
        report_names=None,
        include_empty=False
    ):

        reports = self.get_reports(

            report_names,

            include_empty=include_empty
        )

        if not reports:

            raise ValueError(
                "No reports available for Excel export."
            )

        buffer = BytesIO()

        used_names = set()

        with pd.ExcelWriter(

            buffer,

            engine="openpyxl",

            datetime_format="yyyy-mm-dd hh:mm:ss",

            date_format="yyyy-mm-dd"

        ) as writer:

            for name, dataframe in reports.items():

                if len(dataframe) > 1048575:

                    raise ValueError(
                        f"Report {name} exceeds "
                        "Excel's row limit."
                    )

                if len(dataframe.columns) > 16384:

                    raise ValueError(
                        f"Report {name} exceeds "
                        "Excel's column limit."
                    )

                sheet_name = self.get_sheet_name(

                    name,

                    used_names
                )

                export_data = (
                    self.prepare_export_dataframe(
                        dataframe
                    )
                )

                export_data.to_excel(

                    writer,

                    sheet_name=sheet_name,

                    index=False
                )

                self.format_worksheet(
                    writer.sheets[sheet_name]
                )

        return ExportFile(

            filename="forecast_results.xlsx",

            content=buffer.getvalue(),

            mime_type=(
                "application/vnd.openxmlformats-"
                "officedocument.spreadsheetml.sheet"
            )
        )

    # =================================================
    # ZIP EXPORT
    # =================================================

    def export_zip(
        self,
        report_names=None,
        include_empty=False
    ):

        reports = self.get_reports(

            report_names,

            include_empty=include_empty
        )

        buffer = BytesIO()

        with ZipFile(

            buffer,

            mode="w",

            compression=ZIP_DEFLATED

        ) as archive:

            manifest = {

                "schema_version": self.SCHEMA_VERSION,

                "generated_at_utc": self.generated_at,

                "reports": []
            }

            for name, dataframe in reports.items():

                exported = self.export_csv(name)

                archive.writestr(

                    exported.filename,

                    exported.content
                )

                manifest["reports"].append({

                    "report": name,

                    "filename": exported.filename,

                    "rows": len(dataframe),

                    "columns": len(dataframe.columns),

                    "size_bytes": exported.size_bytes
                })

            summary = self.export_json(
                include_reports=False
            )

            archive.writestr(

                "summary.json",

                summary.content
            )

            archive.writestr(

                "manifest.json",

                json.dumps(

                    manifest,

                    indent=2,

                    allow_nan=False
                )
            )

        return ExportFile(

            filename="forecast_reports.zip",

            content=buffer.getvalue(),

            mime_type="application/zip"
        )
