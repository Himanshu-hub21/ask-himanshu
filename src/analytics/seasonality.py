
from dataclasses import dataclass, asdict
from numbers import Integral
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller


@dataclass(frozen=True)
class SeasonalityResult:

    total_periods: int
    season_length: int

    decomposition_available: bool

    trend_strength: float | None
    seasonal_strength: float | None

    trend_strength_label: str
    seasonal_strength_label: str

    has_trend: bool | None
    has_seasonality: bool | None

    trend_direction: str
    trend_slope: float | None
    trend_change_pct: float | None

    lag_1_autocorrelation: float | None
    seasonal_autocorrelation: float | None

    dominant_acf_lag: int | None
    dominant_acf_value: float | None

    adf_statistic: float | None
    adf_pvalue: float | None
    adf_reject_unit_root: bool | None
    stationarity_status: str

    is_constant: bool

    recommended_models: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:

        result = asdict(self)

        result["recommended_models"] = list(
            self.recommended_models
        )

        result["warnings"] = list(
            self.warnings
        )

        return result


class SeasonalityAnalyzer:

    MINIMUM_HISTORY = 8

    STRENGTH_THRESHOLD = 0.60

    ADF_SIGNIFICANCE_LEVEL = 0.05

    MAX_ACF_LAGS = 366

    TREND_CHANGE_THRESHOLD = 5.0

    NUMERICAL_TOLERANCE = 1e-12

    @staticmethod
    def validate_history(history) -> np.ndarray:

        values = np.asarray(
            history,
            dtype=np.float64
        )

        if values.ndim != 1:

            raise ValueError(
                "History must be one-dimensional."
            )

        if len(values) == 0:

            raise ValueError(
                "History cannot be empty."
            )

        if not np.isfinite(values).all():

            raise ValueError(
                "History contains NaN or "
                "infinite values."
            )

        return values.copy()

    @staticmethod
    def validate_season_length(
        season_length
    ) -> int:

        if (
            isinstance(season_length, bool)
            or not isinstance(
                season_length,
                Integral
            )
            or not 1 <= season_length <= 366
        ):

            raise ValueError(
                "Season length must be an "
                "integer between 1 and 366."
            )

        return int(season_length)

    @classmethod
    def calculate_strength(
        cls,
        component,
        residual
    ) -> float:

        component = np.asarray(
            component,
            dtype=float
        )

        residual = np.asarray(
            residual,
            dtype=float
        )

        denominator = float(
            np.var(component + residual)
        )

        numerator = float(
            np.var(residual)
        )

        if denominator <= 0:

            return 0.0

        strength = (
            1.0 - numerator / denominator
        )

        return float(
            np.clip(strength, 0.0, 1.0)
        )

    @staticmethod
    def strength_label(
        strength: float | None
    ) -> str:

        if strength is None:

            return "unavailable"

        if strength < 0.30:

            return "weak"

        if strength < 0.60:

            return "moderate"

        if strength < 0.80:

            return "strong"

        return "very_strong"

    @classmethod
    def calculate_trend(
        cls,
        values,
        reference_scale
    ) -> tuple[str, float, float | None]:

        values = np.asarray(
            values,
            dtype=float
        )

        if len(values) < 2:

            return "unavailable", 0.0, None

        x = np.arange(
            len(values),
            dtype=float
        )

        slope = float(
            np.polyfit(x, values, 1)[0]
        )

        estimated_change = (
            slope * (len(values) - 1)
        )

        if reference_scale <= 0:

            return "stable", slope, None

        change_pct = float(
            estimated_change
            / reference_scale
            * 100
        )

        if (
            change_pct
            >= cls.TREND_CHANGE_THRESHOLD
        ):

            direction = "increasing"

        elif (
            change_pct
            <= -cls.TREND_CHANGE_THRESHOLD
        ):

            direction = "decreasing"

        else:

            direction = "stable"

        return direction, slope, change_pct

    @classmethod
    def calculate_autocorrelation(
        cls,
        values,
        season_length
    ) -> dict:

        result = {
            "lag_1": None,
            "seasonal_lag": None,
            "dominant_lag": None,
            "dominant_value": None
        }

        if len(values) < cls.MINIMUM_HISTORY:

            return result

        if np.all(values == values[0]):

            return result

        max_lag = min(
            max(
                season_length * 2,
                10
            ),
            len(values) // 2,
            cls.MAX_ACF_LAGS
        )

        correlations = acf(
            values,
            nlags=max_lag,
            fft=True,
            adjusted=False,
            missing="raise"
        , result_object=False)

        if len(correlations) > 1:

            if np.isfinite(correlations[1]):

                result["lag_1"] = float(
                    correlations[1]
                )

        if (
            season_length > 1
            and season_length < len(correlations)
        ):

            value = correlations[
                season_length
            ]

            if np.isfinite(value):

                result["seasonal_lag"] = float(
                    value
                )

        # Exclude lag zero and lag one.
        # This is a descriptive ACF diagnostic,
        # not an automatic seasonal-period detector.

        candidates = [

            (lag, float(correlations[lag]))

            for lag in range(
                2,
                len(correlations)
            )

            if np.isfinite(
                correlations[lag]
            )
            and correlations[lag] > 0
        ]

        if candidates:

            dominant_lag, dominant_value = max(
                candidates,
                key=lambda item: item[1]
            )

            result["dominant_lag"] = (
                dominant_lag
            )

            result["dominant_value"] = (
                dominant_value
            )

        return result

    @classmethod
    def calculate_adf(
        cls,
        values
    ) -> dict:

        result = {
            "statistic": None,
            "pvalue": None,
            "reject_unit_root": None,
            "status": "unavailable",
            "warning": None
        }

        if len(values) < cls.MINIMUM_HISTORY:

            result["warning"] = (
                "Insufficient history for ADF test."
            )

            return result

        if np.all(values == values[0]):

            result["status"] = "constant"

            return result

        try:

            max_lag = min(
                12,
                len(values) // 2 - 2
            )

            # Index-based access works with
            # tuple-like ADF results.
            # Explicit result_object=False avoids
            # the new statsmodels result API.

            with warnings.catch_warnings():

                warnings.simplefilter(
                    "ignore",
                    FutureWarning
                )

                try:

                    adf_result = adfuller(
                        values,
                        maxlag=max_lag,
                        regression="c",
                        autolag="AIC",
                        result_object=False
                    )

                except TypeError:

                    # Compatibility with older
                    # statsmodels versions.

                    adf_result = adfuller(
                        values,
                        maxlag=max_lag,
                        regression="c",
                        autolag="AIC"
                    )

            statistic = float(
                adf_result[0]
            )

            pvalue = float(
                adf_result[1]
            )

            if not (
                np.isfinite(statistic)
                and np.isfinite(pvalue)
            ):

                raise ValueError(
                    "ADF returned non-finite results."
                )

            reject_unit_root = bool(
                pvalue
                < cls.ADF_SIGNIFICANCE_LEVEL
            )

            result.update({
                "statistic": statistic,
                "pvalue": pvalue,
                "reject_unit_root": (
                    reject_unit_root
                ),
                "status": (
                    "unit_root_rejected"
                    if reject_unit_root
                    else "unit_root_not_rejected"
                )
            })

        except (
            ValueError,
            np.linalg.LinAlgError,
            FloatingPointError
        ) as error:

            result["warning"] = (
                f"ADF test unavailable: {error}"
            )

        return result

    @classmethod
    def decompose(
        cls,
        history,
        season_length
    ) -> pd.DataFrame:

        values = cls.validate_history(
            history
        )

        season_length = (
            cls.validate_season_length(
                season_length
            )
        )

        if season_length < 2:

            raise ValueError(
                "STL requires a season length "
                "of at least two."
            )

        minimum_history = max(
            cls.MINIMUM_HISTORY,
            season_length * 2
        )

        if len(values) < minimum_history:

            raise ValueError(
                f"STL requires at least "
                f"{minimum_history} observations."
            )

        if np.all(values == values[0]):

            return pd.DataFrame({
                "observed": values,
                "trend": values.copy(),
                "seasonal": np.zeros(
                    len(values)
                ),
                "residual": np.zeros(
                    len(values)
                )
            })

        fitted = STL(
            values,
            period=season_length,
            robust=True
        ).fit()

        components = pd.DataFrame({
            "observed": values,
            "trend": fitted.trend,
            "seasonal": fitted.seasonal,
            "residual": fitted.resid
        })

        if not np.isfinite(
            components.to_numpy()
        ).all():

            raise ValueError(
                "STL generated non-finite components."
            )

        return components

    @classmethod
    def analyze(
        cls,
        history,
        season_length: int = 12
    ) -> SeasonalityResult:

        values = cls.validate_history(
            history
        )

        season_length = (
            cls.validate_season_length(
                season_length
            )
        )

        total_periods = len(values)

        is_constant = bool(
            np.all(values == values[0])
        )

        diagnostic_warnings = []

        decomposition_available = False

        trend_strength = None
        seasonal_strength = None

        has_trend = None
        has_seasonality = None

        trend_direction = "unavailable"
        trend_slope = None
        trend_change_pct = None

        reference_scale = float(
            np.mean(np.abs(values))
        )

        minimum_stl_history = max(
            cls.MINIMUM_HISTORY,
            season_length * 2
        )

        # =========================================
        # CONSTANT SERIES
        # =========================================

        if is_constant:

            trend_strength = 0.0
            seasonal_strength = 0.0

            has_trend = False
            has_seasonality = False

            trend_direction = "stable"
            trend_slope = 0.0
            trend_change_pct = 0.0

            decomposition_available = bool(
                season_length >= 2
                and total_periods
                >= minimum_stl_history
            )

        # =========================================
        # STL DECOMPOSITION
        # =========================================

        elif (
            season_length >= 2
            and total_periods
            >= minimum_stl_history
        ):

            try:

                components = cls.decompose(
                    values,
                    season_length
                )

                trend = components[
                    "trend"
                ].to_numpy()

                seasonal = components[
                    "seasonal"
                ].to_numpy()

                residual = components[
                    "residual"
                ].to_numpy()

                trend_strength = (
                    cls.calculate_strength(
                        trend,
                        residual
                    )
                )

                seasonal_strength = (
                    cls.calculate_strength(
                        seasonal,
                        residual
                    )
                )

                # Avoid interpreting numerical
                # noise as meaningful components.

                scale = float(
                    np.max(np.abs(values))
                )

                tolerance = (
                    scale
                    * cls.NUMERICAL_TOLERANCE
                )

                if np.std(trend) <= tolerance:

                    trend_strength = 0.0

                if np.std(seasonal) <= tolerance:

                    seasonal_strength = 0.0

                has_trend = bool(
                    trend_strength
                    >= cls.STRENGTH_THRESHOLD
                )

                has_seasonality = bool(
                    seasonal_strength
                    >= cls.STRENGTH_THRESHOLD
                )

                (
                    trend_direction,
                    trend_slope,
                    trend_change_pct
                ) = cls.calculate_trend(
                    trend,
                    reference_scale
                )

                decomposition_available = True

            except (
                ValueError,
                np.linalg.LinAlgError,
                FloatingPointError
            ) as error:

                diagnostic_warnings.append(
                    f"STL decomposition failed: "
                    f"{error}"
                )

        elif season_length == 1:

            diagnostic_warnings.append(
                "Season length is one. "
                "STL seasonality is not applicable."
            )

            has_seasonality = False

        else:

            diagnostic_warnings.append(
                f"Insufficient history for STL. "
                f"Required: {minimum_stl_history}; "
                f"available: {total_periods}."
            )

        # =========================================
        # FALLBACK LINEAR TREND DIAGNOSTIC
        # =========================================

        if (
            not is_constant
            and not decomposition_available
            and total_periods
            >= cls.MINIMUM_HISTORY
        ):

            (
                trend_direction,
                trend_slope,
                trend_change_pct
            ) = cls.calculate_trend(
                values,
                reference_scale
            )

            diagnostic_warnings.append(
                "Trend direction estimated using "
                "linear regression on raw history."
            )

        # =========================================
        # AUTOCORRELATION
        # =========================================

        correlations = (
            cls.calculate_autocorrelation(
                values,
                season_length
            )
        )

        # =========================================
        # STATIONARITY
        # =========================================

        adf_result = cls.calculate_adf(
            values
        )

        if adf_result["warning"]:

            diagnostic_warnings.append(
                adf_result["warning"]
            )

        # =========================================
        # ADVISORY MODEL RECOMMENDATIONS
        # =========================================

        recommendations = ["naive"]

        if is_constant:

            recommendations.extend([
                "recursive_6ma"
            ])

        elif (
            total_periods
            >= cls.MINIMUM_HISTORY
        ):

            recommendations.extend([
                "recursive_6ma",
                "auto_ets",
                "auto_arima",
                "chronos_bolt_tiny"
            ])

            if has_seasonality:

                recommendations.insert(
                    1,
                    "seasonal_naive"
                )

        return SeasonalityResult(

            total_periods=total_periods,

            season_length=season_length,

            decomposition_available=(
                decomposition_available
            ),

            trend_strength=trend_strength,

            seasonal_strength=seasonal_strength,

            trend_strength_label=(
                cls.strength_label(
                    trend_strength
                )
            ),

            seasonal_strength_label=(
                cls.strength_label(
                    seasonal_strength
                )
            ),

            has_trend=has_trend,

            has_seasonality=has_seasonality,

            trend_direction=trend_direction,

            trend_slope=trend_slope,

            trend_change_pct=trend_change_pct,

            lag_1_autocorrelation=(
                correlations["lag_1"]
            ),

            seasonal_autocorrelation=(
                correlations["seasonal_lag"]
            ),

            dominant_acf_lag=(
                correlations["dominant_lag"]
            ),

            dominant_acf_value=(
                correlations["dominant_value"]
            ),

            adf_statistic=(
                adf_result["statistic"]
            ),

            adf_pvalue=(
                adf_result["pvalue"]
            ),

            adf_reject_unit_root=(
                adf_result["reject_unit_root"]
            ),

            stationarity_status=(
                adf_result["status"]
            ),

            is_constant=is_constant,

            recommended_models=tuple(
                recommendations
            ),

            warnings=tuple(
                diagnostic_warnings
            )
        )

    @classmethod
    def analyze_dataframe(
        cls,
        data: pd.DataFrame,
        season_length: int = 12,
        id_column: str = "unique_id",
        date_column: str = "ds",
        target_column: str = "y"
    ) -> pd.DataFrame:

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

            result = cls.analyze(
                history,
                season_length
            )

            records.append({
                "unique_id": series_id,
                **result.to_dict()
            })

        return pd.DataFrame(records)
