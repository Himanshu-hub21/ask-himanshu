
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
import time

import numpy as np
import pandas as pd


class SelectionAggregation(str, Enum):

    MEAN_FOLD = "mean_fold"
    POOLED = "pooled"


@dataclass(frozen=True)
class SelectionConfig:

    aggregation: SelectionAggregation = (
        SelectionAggregation.MEAN_FOLD
    )

    enable_metric_fallback: bool = True

    tie_tolerance: float = 1e-8

    def __post_init__(self):

        object.__setattr__(
            self,
            "aggregation",
            SelectionAggregation(self.aggregation)
        )

        if not isinstance(
            self.enable_metric_fallback,
            bool
        ):
            raise ValueError(
                "enable_metric_fallback must be boolean."
            )

        if (
            isinstance(self.tie_tolerance, bool)
            or not isinstance(self.tie_tolerance, Real)
            or not np.isfinite(self.tie_tolerance)
            or self.tie_tolerance < 0
        ):
            raise ValueError(
                "tie_tolerance must be finite "
                "and non-negative."
            )


@dataclass
class SelectionResult:

    champions: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    challengers: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    rankings: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    unselected_series: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    summary: dict = field(
        default_factory=dict
    )


class ChampionSelector:

    SUPPORTED_METRICS = {
        "mae",
        "mape",
        "wmape",
        "rmse",
        "mase"
    }

    POOLED_METRICS = {
        "mae",
        "wmape",
        "rmse"
    }

    REQUIRED_COLUMNS = {
        "unique_id",
        "model",
        "completed_folds",
        "required_folds",
        "complete",
        "rank_eligible",
        "ranking_metric",
        "ranking_score",
        "ranking_metric_std",
        "mae",
        "rmse",
        "wmape",
        "bias",
        "observations",
        "total_execution_seconds"
    }

    @classmethod
    def validate_summary(
        cls,
        model_summary: pd.DataFrame
    ) -> pd.DataFrame:

        if not isinstance(
            model_summary,
            pd.DataFrame
        ):
            raise TypeError(
                "Model summary must be a DataFrame."
            )

        if model_summary.empty:
            return model_summary.copy()

        missing = (
            cls.REQUIRED_COLUMNS
            - set(model_summary.columns)
        )

        if missing:
            raise ValueError(
                f"Missing required columns: "
                f"{sorted(missing)}"
            )

        working = model_summary.copy(deep=True)

        if working[
            ["unique_id", "model"]
        ].isna().any().any():
            raise ValueError(
                "Series and model identifiers "
                "cannot be missing."
            )

        if working.duplicated(
            subset=["unique_id", "model"]
        ).any():
            raise ValueError(
                "Duplicate series-model records."
            )

        numeric_columns = [
            "completed_folds",
            "required_folds",
            "ranking_score",
            "ranking_metric_std",
            "mae",
            "rmse",
            "wmape",
            "bias",
            "observations",
            "total_execution_seconds"
        ]

        for column in numeric_columns:

            working[column] = pd.to_numeric(
                working[column],
                errors="raise"
            )

        for column in [
            "complete",
            "rank_eligible"
        ]:

            if not pd.api.types.is_bool_dtype(
                working[column]
            ):
                raise ValueError(
                    f"{column} must contain "
                    f"boolean values."
                )

            if working[column].isna().any():
                raise ValueError(
                    f"{column} cannot contain "
                    f"missing values."
                )

        count_columns = [
            "completed_folds",
            "required_folds",
            "observations"
        ]

        for column in count_columns:

            values = working[column].to_numpy(
                dtype=float
            )

            if (
                not np.isfinite(values).all()
                or np.any(values < 0)
                or np.any(values != np.floor(values))
            ):
                raise ValueError(
                    f"Invalid counts in {column}."
                )

        if (
            working["required_folds"] < 1
        ).any():
            raise ValueError(
                "Required folds must be positive."
            )

        if (
            working["completed_folds"]
            > working["required_folds"]
        ).any():
            raise ValueError(
                "Completed folds cannot exceed "
                "required folds."
            )

        expected_complete = (
            working["completed_folds"]
            == working["required_folds"]
        )

        if not (
            working["complete"]
            == expected_complete
        ).all():
            raise ValueError(
                "Inconsistent model completion flags."
            )

        metrics = set(
            working["ranking_metric"]
            .astype(str)
        )

        if not metrics.issubset(
            cls.SUPPORTED_METRICS
        ):
            raise ValueError(
                f"Unsupported ranking metrics: "
                f"{sorted(metrics)}"
            )

        return working

    @staticmethod
    def valid_scores(values) -> bool:

        values = np.asarray(
            values,
            dtype=float
        )

        return bool(
            len(values) > 0
            and np.isfinite(values).all()
            and np.all(values >= 0)
        )

    @classmethod
    def choose_metric(
        cls,
        candidates: pd.DataFrame,
        requested_metric: str,
        config: SelectionConfig
    ) -> dict | None:

        # =========================================
        # REQUESTED MEAN FOLD METRIC
        # =========================================

        if (
            config.aggregation
            == SelectionAggregation.MEAN_FOLD
        ):

            if (
                candidates["rank_eligible"].all()
                and cls.valid_scores(
                    candidates["ranking_score"]
                )
            ):

                return {
                    "metric": requested_metric,
                    "aggregation": "mean_fold",
                    "score_column": "ranking_score",
                    "fallback_used": False,
                    "reason": (
                        "Requested mean fold metric "
                        "is defined for all candidates."
                    )
                }

        # =========================================
        # REQUESTED POOLED METRIC
        # =========================================

        elif (
            requested_metric
            in cls.POOLED_METRICS
        ):

            if cls.valid_scores(
                candidates[requested_metric]
            ):

                return {
                    "metric": requested_metric,
                    "aggregation": "pooled",
                    "score_column": requested_metric,
                    "fallback_used": False,
                    "reason": (
                        "Requested pooled metric "
                        "is defined for all candidates."
                    )
                }

        if not config.enable_metric_fallback:
            return None

        # =========================================
        # FALLBACK TO POOLED WMAPE
        # =========================================

        if requested_metric == "wmape":

            if cls.valid_scores(
                candidates["wmape"]
            ):

                return {
                    "metric": "wmape",
                    "aggregation": "pooled",
                    "score_column": "wmape",
                    "fallback_used": True,
                    "reason": (
                        "Mean fold WMAPE is undefined "
                        "for at least one candidate. "
                        "Using pooled WMAPE."
                    )
                }

        # =========================================
        # FALLBACK TO POOLED MAE
        # =========================================

        if cls.valid_scores(
            candidates["mae"]
        ):

            return {
                "metric": "mae",
                "aggregation": "pooled",
                "score_column": "mae",
                "fallback_used": True,
                "reason": (
                    "Requested ranking metric "
                    "cannot be compared fairly. "
                    "Using pooled MAE."
                )
            }

        return None

    @classmethod
    def rank_candidates(
        cls,
        candidates: pd.DataFrame,
        metric_info: dict,
        config: SelectionConfig
    ) -> pd.DataFrame:

        ranked = candidates.copy()

        ranked["selection_score"] = (
            ranked[
                metric_info["score_column"]
            ].astype(float)
        )

        ranked["selection_metric"] = (
            metric_info["metric"]
        )

        ranked["selection_aggregation"] = (
            metric_info["aggregation"]
        )

        ranked["fallback_used"] = (
            metric_info["fallback_used"]
        )

        ranked["selection_reason"] = (
            metric_info["reason"]
        )

        # Consistency is only comparable when
        # the original fold metric is the metric
        # being used for mean-fold selection.

        if (
            metric_info["aggregation"] == "mean_fold"
            and metric_info["metric"]
            == ranked["ranking_metric"].iloc[0]
        ):

            consistency = ranked[
                "ranking_metric_std"
            ].to_numpy(dtype=float)

            ranked["_consistency"] = np.where(
                np.isfinite(consistency)
                & (consistency >= 0),
                consistency,
                np.inf
            )

        else:

            ranked["_consistency"] = np.inf

        bias = ranked["bias"].to_numpy(
            dtype=float
        )

        ranked["_absolute_bias"] = np.where(
            np.isfinite(bias),
            np.abs(bias),
            np.inf
        )

        ranked = ranked.sort_values(
            ["selection_score", "model"],
            kind="mergesort"
        )

        # Form accuracy tie groups relative to
        # the best score in each group.
        # Avoid transitive/chained near-ties.

        tie_groups = []

        group_id = 0
        group_best = None

        for score in ranked["selection_score"]:

            score = float(score)

            if (
                group_best is None
                or not np.isclose(
                    score,
                    group_best,
                    rtol=0.0,
                    atol=config.tie_tolerance
                )
            ):

                group_id += 1
                group_best = score

            tie_groups.append(group_id)

        ranked["accuracy_rank"] = tie_groups

        # Execution time is deliberately excluded
        # from tie-breaking because it can vary
        # between cold and warm model runs.

        ranked = ranked.sort_values(
            [
                "accuracy_rank",
                "_consistency",
                "_absolute_bias",
                "model"
            ],
            kind="mergesort"
        ).reset_index(drop=True)

        ranked["selection_rank"] = np.arange(
            1,
            len(ranked) + 1
        )

        ranked["is_champion"] = (
            ranked["selection_rank"] == 1
        )

        ranked["is_challenger"] = (
            ranked["selection_rank"] == 2
        )

        ranked["accuracy_tie"] = (
            ranked.groupby("accuracy_rank")[
                "model"
            ].transform("size") > 1
        )

        ranked = ranked.drop(
            columns=[
                "_consistency",
                "_absolute_bias"
            ]
        )

        return ranked

    @classmethod
    def select(
        cls,
        model_summary: pd.DataFrame,
        config: SelectionConfig | None = None,
        expected_series=None
    ) -> SelectionResult:

        start = time.perf_counter()

        if config is None:
            config = SelectionConfig()

        working = cls.validate_summary(
            model_summary
        )

        series_ids = []

        if expected_series is not None:

            series_ids.extend(
                list(expected_series)
            )

        if not working.empty:

            series_ids.extend(
                working["unique_id"].unique()
            )

        series_ids = list(
            dict.fromkeys(series_ids)
        )

        ranking_frames = []
        unselected_records = []

        incomplete_candidates = 0

        for series_id in series_ids:

            if working.empty:

                group = pd.DataFrame()

            else:

                group = working.loc[
                    working["unique_id"]
                    == series_id
                ].copy()

            if group.empty:

                unselected_records.append({
                    "unique_id": series_id,
                    "reason": (
                        "No successful model evaluations."
                    )
                })

                continue

            requested_metrics = (
                group["ranking_metric"].unique()
            )

            if len(requested_metrics) != 1:
                raise ValueError(
                    f"Series {series_id} contains "
                    f"inconsistent ranking metrics."
                )

            requested_metric = str(
                requested_metrics[0]
            )

            # Only models evaluated on every
            # required fold can be selected.

            candidates = group.loc[

                group["complete"]

                & (
                    group["completed_folds"]
                    == group["required_folds"]
                )

                & (
                    group["observations"] > 0
                )

            ].copy()

            incomplete_candidates += (
                len(group) - len(candidates)
            )

            if candidates.empty:

                unselected_records.append({
                    "unique_id": series_id,
                    "reason": (
                        "No model completed every "
                        "required validation fold."
                    )
                })

                continue

            # Confirm equal fold and observation
            # counts before comparing candidates.

            if (
                candidates["required_folds"]
                .nunique() != 1
                or candidates["observations"]
                .nunique() != 1
            ):

                unselected_records.append({
                    "unique_id": series_id,
                    "reason": (
                        "Candidate evaluation "
                        "coverage is inconsistent."
                    )
                })

                continue

            metric_info = cls.choose_metric(
                candidates,
                requested_metric,
                config
            )

            if metric_info is None:

                unselected_records.append({
                    "unique_id": series_id,
                    "reason": (
                        "No common valid ranking "
                        "metric is available."
                    )
                })

                continue

            ranked = cls.rank_candidates(
                candidates,
                metric_info,
                config
            )

            ranked["requested_metric"] = (
                requested_metric
            )

            ranked["candidate_count"] = (
                len(candidates)
            )

            ranking_frames.append(ranked)

        if ranking_frames:

            rankings = pd.concat(
                ranking_frames,
                ignore_index=True
            )

            champions = rankings.loc[
                rankings["is_champion"]
            ].copy().reset_index(drop=True)

            challengers = rankings.loc[
                rankings["is_challenger"]
            ].copy().reset_index(drop=True)

        else:

            rankings = pd.DataFrame()
            champions = pd.DataFrame()
            challengers = pd.DataFrame()

        unselected_series = pd.DataFrame(
            unselected_records,
            columns=["unique_id", "reason"]
        )

        if champions.empty:

            fallback_count = 0
            tied_champions = 0
            model_counts = {}
            metric_counts = {}

        else:

            fallback_count = int(
                champions["fallback_used"].sum()
            )

            tied_champions = int(
                champions["accuracy_tie"].sum()
            )

            model_counts = {
                str(key): int(value)
                for key, value in (
                    champions["model"]
                    .value_counts()
                    .items()
                )
            }

            metric_counts = {
                str(key): int(value)
                for key, value in (
                    champions[
                        "selection_metric"
                    ]
                    .value_counts()
                    .items()
                )
            }

        summary = {

            "total_series": len(series_ids),

            "selected_series": len(champions),

            "unselected_series": len(
                unselected_series
            ),

            "challenger_count": len(
                challengers
            ),

            "ranked_candidates": len(
                rankings
            ),

            "excluded_incomplete_candidates": (
                incomplete_candidates
            ),

            "fallback_series": fallback_count,

            "tied_champions": tied_champions,

            "requested_aggregation": (
                config.aggregation.value
            ),

            "metric_fallback_enabled": (
                config.enable_metric_fallback
            ),

            "champion_model_counts": (
                model_counts
            ),

            "selection_metric_counts": (
                metric_counts
            ),

            "execution_seconds": (
                time.perf_counter() - start
            )
        }

        return SelectionResult(

            champions=champions,

            challengers=challengers,

            rankings=rankings,

            unselected_series=unselected_series,

            summary=summary
        )
