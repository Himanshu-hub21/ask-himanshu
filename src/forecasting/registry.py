
from dataclasses import dataclass

# Initialize PyTorch before numerical libraries on Windows.
import torch

from src.forecasting.schemas import (
    ForecastConfig,
    ModelName
)

from src.forecasting.models.base import (
    BaseForecastModel
)

from src.forecasting.models.baseline import (
    NaiveModel,
    SeasonalNaiveModel,
    Recursive6MAModel
)

from src.forecasting.models.statistical import (
    AutoETSModel,
    AutoARIMAModel,
    CrostonModel,
    TSBModel
)

from src.forecasting.models.chronos import (
    ChronosBoltTinyModel
)


@dataclass(frozen=True)
class ModelSpec:

    name: ModelName

    display_name: str

    category: str

    description: str

    recommended_for: tuple[str, ...]

    model_class: type[BaseForecastModel] | None = None

    supports_intervals: bool = False

    @property
    def available(self) -> bool:

        return self.model_class is not None


class ModelRegistry:

    def __init__(self):

        self._models: dict[
            ModelName, ModelSpec
        ] = {}

        self._register_default_models()

    def register(
        self,
        spec: ModelSpec
    ) -> None:

        if spec.name in self._models:

            raise ValueError(
                f"Model already registered: "
                f"{spec.name.value}"
            )

        if spec.model_class is not None:

            if not issubclass(
                spec.model_class,
                BaseForecastModel
            ):

                raise TypeError(
                    "Model must inherit "
                    "BaseForecastModel."
                )

            if (
                spec.model_class.name
                != spec.name.value
            ):

                raise ValueError(
                    "Model name does not match "
                    "registry identifier."
                )

        self._models[spec.name] = spec

    def _register_default_models(self):

        specifications = [

            ModelSpec(
                name=ModelName.NAIVE,
                display_name="Naive",
                category="baseline",
                description=(
                    "Repeats the last observed value."
                ),
                recommended_for=(
                    "stable",
                    "benchmark"
                ),
                model_class=NaiveModel
            ),

            ModelSpec(
                name=ModelName.SEASONAL_NAIVE,
                display_name="Seasonal Naive",
                category="baseline",
                description=(
                    "Repeats the latest seasonal cycle."
                ),
                recommended_for=(
                    "seasonal",
                    "benchmark"
                ),
                model_class=SeasonalNaiveModel
            ),

            ModelSpec(
                name=ModelName.RECURSIVE_6MA,
                display_name="Recursive 6MA",
                category="baseline",
                description=(
                    "Recursive six-period moving "
                    "average forecasting."
                ),
                recommended_for=(
                    "stable",
                    "benchmark",
                    "noisy"
                ),
                model_class=Recursive6MAModel
            ),

            ModelSpec(
                name=ModelName.AUTO_ETS,
                display_name="AutoETS",
                category="statistical",
                description=(
                    "Automatic exponential smoothing "
                    "model selection."
                ),
                recommended_for=(
                    "stable",
                    "trend",
                    "seasonal",
                    "trend_seasonal"
                ),
                model_class=AutoETSModel
            ),

            ModelSpec(
                name=ModelName.AUTO_ARIMA,
                display_name="AutoARIMA",
                category="statistical",
                description=(
                    "Automatic ARIMA model selection "
                    "with numerical recovery."
                ),
                recommended_for=(
                    "trend",
                    "seasonal",
                    "autocorrelated"
                ),
                model_class=AutoARIMAModel
            ),

            ModelSpec(
                name=ModelName.CROSTON,
                display_name="Croston Classic",
                category="statistical",
                description=(
                    "Forecasts non-zero demand sizes "
                    "and occurrence intervals."
                ),
                recommended_for=(
                    "intermittent",
                    "lumpy"
                ),
                model_class=CrostonModel
            ),

            ModelSpec(
                name=ModelName.TSB,
                display_name="TSB",
                category="statistical",
                description=(
                    "Estimates demand occurrence "
                    "probability and demand size."
                ),
                recommended_for=(
                    "intermittent",
                    "lumpy",
                    "obsolescence"
                ),
                model_class=TSBModel
            ),

            ModelSpec(
            name=ModelName.CHRONOS_BOLT_TINY,
            display_name="Chronos-Bolt Tiny",
            category="foundation",
            description=(
                "Pretrained zero-shot time series "
                "foundation model with probabilistic "
                "forecasting and CPU inference."
            ),
            recommended_for=(
                "stable",
                "trend",
                "seasonal",
                "trend_seasonal",
                "general"
            ),
            model_class=ChronosBoltTinyModel,
            supports_intervals=True
            ),

            ModelSpec(
                name=ModelName.CHRONOS_BOLT_MINI,
                display_name="Chronos-Bolt Mini",
                category="foundation",
                description=(
                    "Pretrained time-series "
                    "foundation model."
                ),
                recommended_for=("general",)
            ),

            ModelSpec(
                name=ModelName.LIGHTGBM,
                display_name="LightGBM",
                category="machine_learning",
                description=(
                    "Gradient boosting with "
                    "time-series features."
                ),
                recommended_for=(
                    "nonlinear",
                    "multiple_series"
                )
            ),

            ModelSpec(
                name=ModelName.IBM_TTM,
                display_name="IBM Tiny Time Mixer",
                category="foundation",
                description=(
                    "Pretrained lightweight "
                    "time-series model."
                ),
                recommended_for=("general",)
            ),

            ModelSpec(
                name=ModelName.TIMESFM,
                display_name="TimesFM",
                category="foundation",
                description=(
                    "Pretrained time-series "
                    "foundation model."
                ),
                recommended_for=("general",)
            )
        ]

        for spec in specifications:

            self.register(spec)

    def get_spec(
        self,
        model_name: ModelName | str
    ) -> ModelSpec:

        try:

            model_name = ModelName(model_name)

        except ValueError as error:

            raise ValueError(
                f"Unknown model: {model_name}"
            ) from error

        if model_name not in self._models:

            raise ValueError(
                f"Model is not registered: "
                f"{model_name.value}"
            )

        return self._models[model_name]

    def list_models(
        self,
        available_only: bool = True,
        category: str | None = None
    ) -> list[ModelSpec]:

        models = list(
            self._models.values()
        )

        if available_only:

            models = [
                spec for spec in models
                if spec.available
            ]

        if category is not None:

            models = [
                spec for spec in models
                if spec.category == category
            ]

        return models

    def is_available(
        self,
        model_name: ModelName | str
    ) -> bool:

        return self.get_spec(
            model_name
        ).available


    def create_model(
        self,
        model_name,
        config: ForecastConfig
    ) -> BaseForecastModel:

        spec = self.get_spec(model_name)

        if not spec.available:
            raise NotImplementedError(
                f"{spec.display_name} "
                "is not implemented yet."
            )

        model_kwargs = {
            "season_length": config.season_length,
            "non_negative": config.non_negative
        }

        if spec.name == ModelName.CHRONOS_BOLT_TINY:

            if config.horizon > 64 or config.holdout_periods > 64:

                raise ValueError(
                    "Chronos-Bolt Tiny supports "
                    "a maximum forecast horizon and "
                    "holdout length of 64 periods."
                )

            supported_levels = [
                level
                for level in config.confidence_levels
                if 0 < level <= 80
            ]

            unsupported_levels = [
                level
                for level in config.confidence_levels
                if level > 80
            ]

            if unsupported_levels:

                import warnings

                warnings.warn(
                    "Chronos-Bolt Tiny does not "
                    "support the requested confidence "
                    f"levels: {unsupported_levels}. "
                    f"Supported requested levels: "
                    f"{supported_levels}.",
                    UserWarning,
                    stacklevel=2
                )

            model_kwargs["confidence_levels"] = (
                supported_levels
            )

        return spec.model_class(
            **model_kwargs
        )


    def create_selected_models(
        self,
        config: ForecastConfig,
        strict: bool = True
    ) -> dict[str, BaseForecastModel]:

        models = {}

        for model_name in config.models:

            if not self.is_available(
                model_name
            ):

                if strict:

                    raise NotImplementedError(
                        f"{model_name.value} is "
                        "not implemented yet."
                    )

                continue

            models[model_name.value] = (
                self.create_model(
                    model_name,
                    config
                )
            )

        if not models:

            raise ValueError(
                "No available models selected."
            )

        return models

    def get_model_catalog(
        self,
        config: ForecastConfig,
        available_only: bool = False
    ) -> list[dict]:

        catalog = []

        for spec in self.list_models(
            available_only=available_only
        ):

            minimum_history = None

            if spec.available:

                minimum_history = spec.model_class(
                    season_length=config.season_length,
                    non_negative=config.non_negative
                ).minimum_history

            catalog.append({
                "name": spec.name.value,
                "display_name": spec.display_name,
                "category": spec.category,
                "description": spec.description,
                "maximum_horizon": (
                    64
                    if spec.name == ModelName.CHRONOS_BOLT_TINY
                    else None
                ),

                "maximum_confidence_level": (
                    80
                    if spec.name == ModelName.CHRONOS_BOLT_TINY
                    else None
                ),
                "recommended_for": list(
                    spec.recommended_for
                ),
                "available": spec.available,
                "supports_intervals": (
                    spec.supports_intervals
                ),
                "minimum_history": minimum_history
            })

        return catalog
