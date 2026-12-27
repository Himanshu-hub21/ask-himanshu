
from dataclasses import dataclass, asdict
from enum import Enum

import numpy as np
import pandas as pd


class DemandPattern(str, Enum):

    SMOOTH = "smooth"
    ERRATIC = "erratic"
    INTERMITTENT = "intermittent"
    LUMPY = "lumpy"

    ALL_ZERO = "all_zero"
    INSUFFICIENT_HISTORY = "insufficient_history"
    NEGATIVE_DEMAND = "negative_demand"


@dataclass(frozen=True)
class DemandPatternResult:

    demand_pattern: str

    total_periods: int
    nonzero_periods: int
    zero_periods: int
    zero_demand_pct: float

    adi: float | None
    cv2: float | None

    mean_demand: float
    std_demand: float

    mean_nonzero_demand: float | None
    std_nonzero_demand: float | None

    total_demand: float

    trailing_zero_periods: int
    longest_zero_run: int

    recommended_models: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict:

        result = asdict(self)

        result["recommended_models"] = list(
            self.recommended_models
        )

        return result


class DemandPatternClassifier:

    ADI_THRESHOLD = 1.32
    CV2_THRESHOLD = 0.49

    MINIMUM_HISTORY = 8
    MINIMUM_NONZERO_PERIODS = 2

    NUMERICAL_TOLERANCE = 1e-12

    MODEL_RECOMMENDATIONS = {

        DemandPattern.SMOOTH: (
            "naive",
            "recursive_6ma",
            "auto_ets",
            "auto_arima",
            "chronos_bolt_tiny"
        ),

        DemandPattern.ERRATIC: (
            "recursive_6ma",
            "auto_ets",
            "auto_arima",
            "chronos_bolt_tiny"
        ),

        DemandPattern.INTERMITTENT: (
            "naive",
            "croston",
            "tsb",
            "chronos_bolt_tiny"
        ),

        DemandPattern.LUMPY: (
            "naive",
            "croston",
            "tsb",
            "chronos_bolt_tiny"
        ),

        DemandPattern.ALL_ZERO: (
            "naive",
            "croston",
            "tsb"
        ),

        DemandPattern.INSUFFICIENT_HISTORY: (
            "naive",
        ),

        DemandPattern.NEGATIVE_DEMAND: (
            "naive",
            "recursive_6ma",
            "auto_ets",
            "auto_arima",
            "chronos_bolt_tiny"
        )
    }

    @staticmethod
    def validate_history(history) -> np.ndarray:

        values = np.asarray(
            history,
            dtype=np.float64
        )

        if values.ndim != 1:

            raise ValueError(
                "Demand history must be "
                "one-dimensional."
            )

        if len(values) == 0:

            raise ValueError(
                "Demand history cannot be empty."
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "Demand history contains "
                "NaN or infinite values."
            )

        return values.copy()

    @classmethod
    def normalize_threshold(
        cls,
        value: float | None,
        threshold: float
    ) -> float | None:

        # Undefined statistics must remain undefined.
        # Never pass None to NumPy numerical functions.

        if value is None:

            return None

        # Correct floating-point precision errors
        # near classification boundaries.

        if np.isclose(
            value,
            threshold,
            rtol=0.0,
            atol=cls.NUMERICAL_TOLERANCE
        ):

            return float(threshold)

        return float(value)

    @staticmethod
    def calculate_zero_runs(
        values: np.ndarray
    ) -> tuple[int, int]:

        current_run = 0
        longest_run = 0

        for value in values:

            if value == 0:

                current_run += 1

                longest_run = max(
                    longest_run,
                    current_run
                )

            else:

                current_run = 0

        trailing_run = current_run

        return trailing_run, longest_run

    @classmethod
    def classify(
        cls,
        history
    ) -> DemandPatternResult:

        values = cls.validate_history(
            history
        )

        total_periods = len(values)

        nonzero = values[values != 0]

        nonzero_periods = len(nonzero)

        zero_periods = (
            total_periods - nonzero_periods
        )

        zero_demand_pct = (
            zero_periods / total_periods * 100
        )

        mean_demand = float(
            np.mean(values)
        )

        std_demand = float(
            np.std(values, ddof=0)
        )

        total_demand = float(
            np.sum(values)
        )

        trailing_zeros, longest_zero_run = (
            cls.calculate_zero_runs(values)
        )

        has_negative_demand = bool(
            np.any(values < 0)
        )

        adi = None
        cv2 = None

        mean_nonzero = None
        std_nonzero = None

        # =================================================
        # CALCULATE ADI AND CV2
        # =================================================

        # Standard ADI-CV2 classification assumes
        # non-negative demand quantities.

        if not has_negative_demand:

            if nonzero_periods > 0:

                adi = float(
                    total_periods
                    / nonzero_periods
                )

                mean_nonzero = float(
                    np.mean(nonzero)
                )

                std_nonzero = float(
                    np.std(nonzero, ddof=0)
                )

                if (
                    nonzero_periods
                    >= cls.MINIMUM_NONZERO_PERIODS
                    and mean_nonzero > 0
                ):

                    cv2 = float(
                        (
                            std_nonzero
                            / mean_nonzero
                        ) ** 2
                    )

        # =================================================
        # NORMALIZE NUMERICAL BOUNDARIES
        # =================================================

        # The helper safely handles None values.
        # This prevents errors for all-zero demand,
        # negative demand and single observations.

        adi = cls.normalize_threshold(
            adi,
            cls.ADI_THRESHOLD
        )

        cv2 = cls.normalize_threshold(
            cv2,
            cls.CV2_THRESHOLD
        )

        # =================================================
        # SPECIAL DEMAND CASES
        # =================================================

        if has_negative_demand:

            pattern = DemandPattern.NEGATIVE_DEMAND

            reason = (
                "ADI-CV2 demand classification "
                "requires non-negative demand."
            )

        elif nonzero_periods == 0:

            pattern = DemandPattern.ALL_ZERO

            reason = (
                "All historical demand "
                "observations are zero."
            )

        elif (
            total_periods < cls.MINIMUM_HISTORY
            or nonzero_periods
            < cls.MINIMUM_NONZERO_PERIODS
            or adi is None
            or cv2 is None
        ):

            pattern = (
                DemandPattern.INSUFFICIENT_HISTORY
            )

            reason = (
                "Insufficient history for reliable "
                "ADI-CV2 classification."
            )

        # =================================================
        # STANDARD DEMAND CLASSIFICATION
        # =================================================

        elif (
            adi < cls.ADI_THRESHOLD
            and cv2 < cls.CV2_THRESHOLD
        ):

            pattern = DemandPattern.SMOOTH

            reason = (
                "Frequent demand with relatively "
                "consistent demand quantities."
            )

        elif (
            adi < cls.ADI_THRESHOLD
            and cv2 >= cls.CV2_THRESHOLD
        ):

            pattern = DemandPattern.ERRATIC

            reason = (
                "Frequent demand with highly "
                "variable demand quantities."
            )

        elif (
            adi >= cls.ADI_THRESHOLD
            and cv2 < cls.CV2_THRESHOLD
        ):

            pattern = DemandPattern.INTERMITTENT

            reason = (
                "Infrequent demand with relatively "
                "consistent nonzero quantities."
            )

        else:

            pattern = DemandPattern.LUMPY

            reason = (
                "Infrequent demand with highly "
                "variable nonzero quantities."
            )

        # =================================================
        # BUILD CLASSIFICATION RESULT
        # =================================================

        return DemandPatternResult(

            demand_pattern=pattern.value,

            total_periods=total_periods,

            nonzero_periods=nonzero_periods,

            zero_periods=zero_periods,

            zero_demand_pct=float(
                zero_demand_pct
            ),

            adi=adi,

            cv2=cv2,

            mean_demand=mean_demand,

            std_demand=std_demand,

            mean_nonzero_demand=mean_nonzero,

            std_nonzero_demand=std_nonzero,

            total_demand=total_demand,

            trailing_zero_periods=trailing_zeros,

            longest_zero_run=longest_zero_run,

            recommended_models=(
                cls.MODEL_RECOMMENDATIONS[pattern]
            ),

            reason=reason
        )

    @classmethod
    def classify_dataframe(
        cls,
        data: pd.DataFrame,
        id_column: str = "unique_id",
        date_column: str = "ds",
        target_column: str = "y"
    ) -> pd.DataFrame:

        # =================================================
        # INPUT VALIDATION
        # =================================================

        if not isinstance(data, pd.DataFrame):

            raise TypeError(
                "Input must be a Pandas DataFrame."
            )

        if data.empty:

            raise ValueError(
                "Input dataset cannot be empty."
            )

        required_columns = {
            id_column,
            date_column,
            target_column
        }

        missing_columns = (
            required_columns - set(data.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing required columns: "
                f"{sorted(missing_columns)}"
            )

        working = data.copy(deep=True)

        if working[id_column].isna().any():

            raise ValueError(
                "Series identifiers cannot be missing."
            )

        working[date_column] = pd.to_datetime(
            working[date_column],
            errors="raise"
        )

        if working[date_column].isna().any():

            raise ValueError(
                "Dates cannot be missing."
            )

        if working.duplicated(
            subset=[id_column, date_column]
        ).any():

            raise ValueError(
                "Duplicate series-date observations "
                "are not supported."
            )

        # =================================================
        # CLASSIFY INDIVIDUAL TIME SERIES
        # =================================================

        records = []

        for series_id, group in working.groupby(
            id_column,
            sort=False
        ):

            group = group.sort_values(
                date_column
            )

            history = group[
                target_column
            ].to_numpy(dtype=float)

            result = cls.classify(history)

            records.append({
                "unique_id": series_id,
                **result.to_dict()
            })

        return pd.DataFrame(records)
