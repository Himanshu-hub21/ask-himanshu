
"""
Ask Himanshu — Model benchmarking analytics.

Analyze existing forecasting experiments without
executing additional forecasting models.

Features:
- Comparable model leaderboards
- Pooled WMAPE, MAE and RMSE
- Execution-time analysis
- Model reliability
- Champion win rates
- Demand-pattern performance
- Model-category comparisons
- Head-to-head analysis
"""

import numpy as np
import pandas as pd


MODEL_CATEGORIES = {
    "naive": "Baseline",
    "seasonal_naive": "Baseline",
    "recursive_6ma": "Baseline",
    "auto_ets": "Statistical",
    "auto_arima": "Statistical",
    "croston": "Statistical",
    "tsb": "Statistical",
    "chronos_bolt_tiny": "Foundation",
    "chronos_bolt_mini": "Foundation",
    "ibm_ttm": "Foundation",
    "timesfm": "Foundation",
    "lightgbm": "Machine Learning",
}


class ModelBenchmarkAnalyzer:
    """Analyze previously executed forecasting experiments."""

    @staticmethod
    def safe_divide(numerator, denominator):

        if denominator == 0:
            return np.nan

        return float(numerator / denominator)

    @staticmethod
    def model_category(model):

        if hasattr(model, "value"):
            model = model.value

        return MODEL_CATEGORIES.get(
            str(model),
            "Other",
        )

    # ======================================================
    # COMPARABLE VALIDATION PREDICTIONS
    # ======================================================

    def get_comparable_predictions(
        self,
        predictions: pd.DataFrame,
        models=None,
    ) -> pd.DataFrame:
        """
        Restrict comparison to observed validation
        points shared by all selected models.

        A model that failed on a difficult series
        should not gain an unfair accuracy advantage.
        """

        if predictions.empty:
            return predictions.copy()

        required = {
            "unique_id",
            "fold_id",
            "model",
            "ds",
            "actual",
            "prediction",
        }

        missing = required.difference(
            predictions.columns
        )

        if missing:
            raise ValueError(
                f"Missing prediction columns: {sorted(missing)}"
            )

        data = predictions.copy()

        data["model"] = data["model"].astype(str)

        if models is None:

            models = sorted(
                data["model"].unique()
            )

        else:

            models = list(
                dict.fromkeys(
                    str(getattr(model, "value", model))
                    for model in models
                )
            )

        if not models:
            return data.iloc[0:0].copy()

        data = data.loc[
            data["model"].isin(models)
        ].copy()

        data["actual"] = pd.to_numeric(
            data["actual"],
            errors="coerce",
        )

        data["prediction"] = pd.to_numeric(
            data["prediction"],
            errors="coerce",
        )

        data = data.loc[
            np.isfinite(data["actual"])
            & np.isfinite(data["prediction"])
        ].copy()

        if "actual_observed" in data.columns:

            data = data.loc[
                data["actual_observed"]
                .fillna(False)
                .astype(bool)
            ].copy()

        keys = [
            "unique_id",
            "fold_id",
            "ds",
        ]

        if data.duplicated(
            subset=keys + ["model"]
        ).any():

            raise ValueError(
                "Duplicate model validation predictions."
            )

        if data.empty:
            return data

        grouped = data.groupby(
            keys,
            dropna=False,
        )

        coverage = grouped["model"].nunique()

        actual_consistency = (
            grouped["actual"].nunique()
        )

        if (actual_consistency > 1).any():

            raise ValueError(
                "Inconsistent actuals across models."
            )

        common_keys = (
            coverage.loc[
                coverage == len(models)
            ]
            .reset_index()[keys]
        )

        comparable = data.merge(
            common_keys,
            on=keys,
            how="inner",
        )

        return comparable.reset_index(
            drop=True
        )

    # ======================================================
    # ACCURACY AGGREGATION
    # ======================================================

    def calculate_metrics(
        self,
        data: pd.DataFrame,
    ) -> dict:

        if data.empty:

            return {
                "observations": 0,
                "mae": np.nan,
                "rmse": np.nan,
                "wmape": np.nan,
                "mape": np.nan,
                "bias": np.nan,
                "bias_pct": np.nan,
            }

        actual = data["actual"].to_numpy(
            dtype=float
        )

        predicted = data["prediction"].to_numpy(
            dtype=float
        )

        valid = (
            np.isfinite(actual)
            & np.isfinite(predicted)
        )

        actual = actual[valid]

        predicted = predicted[valid]

        if len(actual) == 0:

            return self.calculate_metrics(
                data.iloc[0:0]
            )

        errors = predicted - actual

        absolute_errors = np.abs(errors)

        absolute_actuals = np.abs(actual)

        nonzero = actual != 0

        denominator = absolute_actuals.sum()

        return {
            "observations": len(actual),

            "mae": float(
                absolute_errors.mean()
            ),

            "rmse": float(
                np.sqrt(
                    np.mean(errors ** 2)
                )
            ),

            "wmape": 100 * self.safe_divide(
                absolute_errors.sum(),
                denominator,
            ),

            "mape": (
                float(
                    np.mean(
                        absolute_errors[nonzero]
                        / absolute_actuals[nonzero]
                    ) * 100
                )
                if nonzero.any()
                else np.nan
            ),

            "bias": float(
                errors.mean()
            ),

            "bias_pct": 100 * self.safe_divide(
                errors.sum(),
                denominator,
            ),
        }

    # ======================================================
    # MODEL RELIABILITY
    # ======================================================

    def build_reliability_report(
        self,
        result,
    ) -> pd.DataFrame:

        tables = []

        sources = [
            (
                result.backtesting.fold_results,
                "successful",
            ),
            (
                result.backtesting.failures,
                "failed",
            ),
            (
                result.backtesting.skipped,
                "skipped",
            ),
        ]

        for dataframe, status in sources:

            if (
                dataframe.empty
                or "model" not in dataframe.columns
            ):
                continue

            counts = (
                dataframe.groupby("model")
                .size()
                .reset_index(name="runs")
            )

            counts["status"] = status

            tables.append(counts)

        if not tables:
            return pd.DataFrame()

        combined = pd.concat(
            tables,
            ignore_index=True,
        )

        report = combined.pivot_table(
            index="model",
            columns="status",
            values="runs",
            aggfunc="sum",
            fill_value=0,
        ).reset_index()

        report.columns.name = None

        for column in [
            "successful",
            "failed",
            "skipped",
        ]:

            if column not in report.columns:
                report[column] = 0

            report[column] = (
                report[column].astype(int)
            )

        report["attempted_runs"] = (
            report["successful"]
            + report["failed"]
        )

        report["recorded_runs"] = (
            report["attempted_runs"]
            + report["skipped"]
        )

        report["success_rate_pct"] = (
            100
            * report["successful"]
            / report["attempted_runs"].replace(
                0, np.nan
            )
        )

        report["completion_rate_pct"] = (
            100
            * report["successful"]
            / report["recorded_runs"].replace(
                0, np.nan
            )
        )

        return report

    # ======================================================
    # CHAMPION WIN RATES
    # ======================================================

    def build_win_rate_report(
        self,
        result,
    ) -> pd.DataFrame:

        rankings = result.selection.rankings

        if rankings.empty:
            return pd.DataFrame()

        required = {
            "model",
            "unique_id",
            "is_champion",
        }

        if not required.issubset(
            rankings.columns
        ):
            raise ValueError(
                "Invalid model rankings schema."
            )

        data = rankings.copy()

        data["is_champion"] = (
            data["is_champion"]
            .fillna(False)
            .astype(bool)
        )

        records = []

        for model, group in data.groupby("model"):

            eligible_series = (
                group["unique_id"].nunique()
            )

            wins = group.loc[
                group["is_champion"],
                "unique_id",
            ].nunique()

            records.append({
                "model": model,
                "eligible_series": eligible_series,
                "champion_wins": wins,
                "win_rate_pct": (
                    100 * self.safe_divide(
                        wins,
                        eligible_series,
                    )
                ),
            })

        return pd.DataFrame(records)

    # ======================================================
    # EXECUTION TIME
    # ======================================================

    def build_execution_report(
        self,
        result,
    ) -> pd.DataFrame:

        data = result.backtesting.fold_results

        if (
            data.empty
            or "execution_seconds" not in data.columns
        ):
            return pd.DataFrame()

        data = data.copy()

        data["execution_seconds"] = pd.to_numeric(
            data["execution_seconds"],
            errors="coerce",
        )

        data = data.loc[
            np.isfinite(
                data["execution_seconds"]
            )
            & (data["execution_seconds"] >= 0)
        ]

        if data.empty:
            return pd.DataFrame()

        report = (
            data.groupby("model")[
                "execution_seconds"
            ]
            .agg(
                total_execution_seconds="sum",
                mean_execution_seconds="mean",
                median_execution_seconds="median",
                max_execution_seconds="max",
            )
            .reset_index()
        )

        return report

    # ======================================================
    # MODEL LEADERBOARD
    # ======================================================

    def build_leaderboard(
        self,
        result,
        ranking_metric="wmape",
        models=None,
    ) -> pd.DataFrame:

        allowed_metrics = {
            "wmape",
            "mae",
            "rmse",
            "mape",
        }

        ranking_metric = str(
            getattr(
                ranking_metric,
                "value",
                ranking_metric,
            )
        ).lower()

        if ranking_metric not in allowed_metrics:

            raise ValueError(
                "Unsupported benchmark ranking metric."
            )

        predictions = (
            result.backtesting.predictions
        )

        reliability = (
            self.build_reliability_report(result)
        )

        if models is None:

            if not reliability.empty:

                models = sorted(
                    reliability["model"]
                    .astype(str)
                    .unique()
                )

            elif not predictions.empty:

                models = sorted(
                    predictions["model"]
                    .astype(str)
                    .unique()
                )

            else:
                return pd.DataFrame()

        models = list(
            dict.fromkeys(
                str(getattr(model, "value", model))
                for model in models
            )
        )

        comparable = (
            self.get_comparable_predictions(
                predictions,
                models=models,
            )
        )

        records = []

        for model in models:

            if comparable.empty:

                group = comparable.copy()

            else:

                group = comparable.loc[
                    comparable["model"] == model
                ]

            metrics = self.calculate_metrics(
                group
            )

            records.append({
                "model": model,
                "category": self.model_category(
                    model
                ),
                "comparable_series": (
                    group["unique_id"].nunique()
                    if "unique_id" in group.columns
                    else 0
                ),
                **metrics,
            })

        leaderboard = pd.DataFrame(records)

        if leaderboard.empty:
            return leaderboard

        reports = [
            reliability,
            self.build_win_rate_report(result),
            self.build_execution_report(result),
        ]

        for report in reports:

            if not report.empty:

                leaderboard = leaderboard.merge(
                    report,
                    on="model",
                    how="left",
                    validate="one_to_one",
                )

        leaderboard["ranking_metric"] = (
            ranking_metric
        )

        leaderboard["ranking_score"] = (
            leaderboard[ranking_metric]
        )

        leaderboard["rank"] = (
            leaderboard["ranking_score"]
            .rank(
                method="min",
                ascending=True,
            )
            .astype("Int64")
        )

        return leaderboard.sort_values(
            ["rank", "model"],
            na_position="last",
        ).reset_index(drop=True)

    # ======================================================
    # DEMAND PATTERN ANALYSIS
    # ======================================================

    def build_demand_pattern_report(
        self,
        result,
        models=None,
    ) -> pd.DataFrame:

        diagnostics = result.demand_diagnostics

        if diagnostics.empty:
            return pd.DataFrame()

        comparable = (
            self.get_comparable_predictions(
                result.backtesting.predictions,
                models=models,
            )
        )

        if comparable.empty:
            return pd.DataFrame()

        patterns = diagnostics[
            [
                "unique_id",
                "demand_pattern",
            ]
        ].copy()

        data = comparable.merge(
            patterns,
            on="unique_id",
            how="left",
            validate="many_to_one",
        )

        data["demand_pattern"] = (
            data["demand_pattern"]
            .fillna("unknown")
        )

        records = []

        for (
            pattern,
            model,
        ), group in data.groupby(
            ["demand_pattern", "model"]
        ):

            records.append({
                "demand_pattern": pattern,
                "model": model,
                "category": self.model_category(
                    model
                ),
                "series_count": (
                    group["unique_id"].nunique()
                ),
                **self.calculate_metrics(group),
            })

        report = pd.DataFrame(records)

        if report.empty:
            return report

        return report.sort_values(
            ["demand_pattern", "wmape"],
            na_position="last",
        ).reset_index(drop=True)

    # ======================================================
    # MODEL CATEGORY ANALYSIS
    # ======================================================

    def build_category_report(
        self,
        leaderboard: pd.DataFrame,
    ) -> pd.DataFrame:

        if leaderboard.empty:
            return pd.DataFrame()

        records = []

        for category, group in leaderboard.groupby(
            "category"
        ):

            valid = group.loc[
                group["ranking_score"].notna()
            ].sort_values(
                ["ranking_score", "model"]
            )

            best_model = (
                valid.iloc[0]["model"]
                if not valid.empty
                else None
            )

            records.append({
                "category": category,

                "model_count": len(group),

                "ranked_models": len(valid),

                "best_model": best_model,

                "best_ranking_score": (
                    valid.iloc[0]["ranking_score"]
                    if not valid.empty
                    else np.nan
                ),

                "mean_model_wmape": (
                    group["wmape"].mean()
                ),

                "mean_model_mae": (
                    group["mae"].mean()
                ),

                "champion_wins": (
                    group["champion_wins"].sum(
                        min_count=1
                    )
                    if "champion_wins" in group
                    else np.nan
                ),

                "mean_execution_seconds": (
                    group[
                        "mean_execution_seconds"
                    ].mean()
                    if "mean_execution_seconds"
                    in group
                    else np.nan
                ),
            })

        return pd.DataFrame(records)

    # ======================================================
    # HEAD-TO-HEAD COMPARISON
    # ======================================================

    def compare_models(
        self,
        result,
        model_a: str,
        model_b: str,
        metric="mae",
        tie_tolerance=1e-8,
    ) -> dict:

        if model_a == model_b:

            raise ValueError(
                "Select two different models."
            )

        if metric not in {
            "mae",
            "wmape",
            "rmse",
            "mape",
        }:

            raise ValueError(
                "Unsupported comparison metric."
            )

        if (
            not np.isfinite(tie_tolerance)
            or tie_tolerance < 0
        ):

            raise ValueError(
                "Invalid tie tolerance."
            )

        data = self.get_comparable_predictions(
            result.backtesting.predictions,
            models=[model_a, model_b],
        )

        records = []

        if not data.empty:

            for series_id, group in data.groupby(
                "unique_id"
            ):

                metrics_a = self.calculate_metrics(
                    group.loc[
                        group["model"] == model_a
                    ]
                )

                metrics_b = self.calculate_metrics(
                    group.loc[
                        group["model"] == model_b
                    ]
                )

                score_a = metrics_a[metric]

                score_b = metrics_b[metric]

                if not (
                    np.isfinite(score_a)
                    and np.isfinite(score_b)
                ):

                    winner = "undefined"

                elif abs(
                    score_a - score_b
                ) <= tie_tolerance:

                    winner = "tie"

                elif score_a < score_b:

                    winner = model_a

                else:

                    winner = model_b

                records.append({
                    "unique_id": series_id,
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "score_a": score_a,
                    "score_b": score_b,
                    "difference": score_a - score_b,
                    "winner": winner,
                    "observations": (
                        metrics_a["observations"]
                    ),
                })

        comparison = pd.DataFrame(
            records,
            columns=[
                "unique_id",
                "model_a",
                "model_b",
                "metric",
                "score_a",
                "score_b",
                "difference",
                "winner",
                "observations",
            ],
        )

        winners = comparison["winner"]

        wins_a = int(
            (winners == model_a).sum()
        )

        wins_b = int(
            (winners == model_b).sum()
        )

        ties = int(
            (winners == "tie").sum()
        )

        undefined = int(
            (winners == "undefined").sum()
        )

        decided = wins_a + wins_b

        return {
            "model_a": model_a,
            "model_b": model_b,
            "metric": metric,
            "compared_series": len(comparison),
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "undefined": undefined,
            "win_rate_a_pct": (
                100 * self.safe_divide(
                    wins_a,
                    decided,
                )
            ),
            "win_rate_b_pct": (
                100 * self.safe_divide(
                    wins_b,
                    decided,
                )
            ),
            "comparison": comparison,
        }
