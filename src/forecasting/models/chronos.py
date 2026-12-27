
import os
import time
from pathlib import Path
from threading import RLock

# Windows DLL initialization workaround.
import torch

import numpy as np

from dotenv import load_dotenv

from src.forecasting.models.base import (
    BaseForecastModel,
    ForecastResult
)


load_dotenv()


class ChronosModelCache:

    _pipelines = {}
    _lock = RLock()

    @classmethod
    def get_pipeline(
        cls,
        model_id,
        cache_dir,
        cpu_threads
    ):

        cache_dir = str(
            Path(cache_dir).resolve()
        )

        key = (
            model_id,
            cache_dir,
            "cpu",
            "float32"
        )

        with cls._lock:

            if key in cls._pipelines:

                return (
                    cls._pipelines[key],
                    True,
                    0.0
                )

            # Import only when Chronos is selected.
            from chronos import BaseChronosPipeline

            torch.set_num_threads(cpu_threads)

            Path(cache_dir).mkdir(
                parents=True,
                exist_ok=True
            )

            start = time.perf_counter()

            pipeline = (
                BaseChronosPipeline.from_pretrained(
                    model_id,
                    device_map="cpu",
                    torch_dtype=torch.float32,
                    cache_dir=cache_dir
                )
            )

            elapsed = time.perf_counter() - start

            cls._pipelines[key] = pipeline

            return pipeline, False, elapsed

    @classmethod
    def cache_info(cls):

        with cls._lock:

            return {
                "loaded_models": len(cls._pipelines),
                "model_ids": [
                    key[0]
                    for key in cls._pipelines
                ]
            }

    @classmethod
    def clear(cls):

        with cls._lock:
            cls._pipelines.clear()


class ChronosBoltTinyModel(BaseForecastModel):

    name = "chronos_bolt_tiny"

    category = "foundation"

    supports_intervals = True

    native_prediction_length = 64

    def __init__(
        self,
        season_length=1,
        non_negative=True,
        confidence_levels=None
    ):

        super().__init__(
            season_length=season_length,
            non_negative=non_negative
        )

        self.model_id = os.getenv(
            "CHRONOS_MODEL_ID",
            "amazon/chronos-bolt-tiny"
        )

        self.cache_dir = os.getenv(
            "CHRONOS_CACHE_DIR",
            ".cache/chronos"
        )

        self.cpu_threads = int(
            os.getenv(
                "CHRONOS_CPU_THREADS",
                "4"
            )
        )

        self.max_context_length = int(
            os.getenv(
                "CHRONOS_MAX_CONTEXT_LENGTH",
                "2048"
            )
        )

        if self.cpu_threads < 1:
            raise ValueError(
                "CPU threads must be positive."
            )

        if not (
            8 <= self.max_context_length <= 2048
        ):
            raise ValueError(
                "Context length must be between "
                "8 and 2048."
            )

        if confidence_levels is None:
            confidence_levels = [80]

        self.confidence_levels = sorted(
            set(confidence_levels)
        )

        # Native Chronos-Bolt quantiles:
        # P10, P20, ..., P90.
        # Initially support intervals within this range.

        if any(
            not 0 < level <= 80
            for level in self.confidence_levels
        ):
            raise ValueError(
                "Chronos intervals must be "
                "between 0 and 80 percent."
            )

        self._last_intervals = {}

    @property
    def minimum_history(self):

        # Application-level eligibility policy.
        return 8

    def _get_quantile_levels(self):

        levels = {0.5}

        for confidence in self.confidence_levels:

            alpha = (
                1 - confidence / 100
            ) / 2

            levels.add(round(alpha, 6))

            levels.add(
                round(1 - alpha, 6)
            )

        return sorted(levels)

    def _forecast(self, history, horizon):

        if horizon > self.native_prediction_length:

            raise ValueError(
                "Chronos-Bolt Tiny currently supports "
                "a maximum horizon of 64 periods."
            )

        pipeline, cache_hit, load_seconds = (
            ChronosModelCache.get_pipeline(
                model_id=self.model_id,
                cache_dir=self.cache_dir,
                cpu_threads=self.cpu_threads
            )
        )

        context_values = history[
            -self.max_context_length:
        ]

        context = torch.tensor(
            context_values,
            dtype=torch.float32
        )

        levels = self._get_quantile_levels()

        start = time.perf_counter()

        with torch.inference_mode():

            quantiles, _ = (
                pipeline.predict_quantiles(
                    context=context,
                    prediction_length=horizon,
                    quantile_levels=levels
                )
            )

        inference_seconds = (
            time.perf_counter() - start
        )

        quantiles = (
            quantiles.detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )

        expected_shape = (
            1,
            horizon,
            len(levels)
        )

        if quantiles.shape != expected_shape:

            raise ValueError(
                "Unexpected Chronos output shape: "
                f"{quantiles.shape}"
            )

        if not np.isfinite(quantiles).all():

            raise ValueError(
                "Chronos returned non-finite forecasts."
            )

        # Repair quantile crossing if encountered.

        crossing_count = int(
            np.sum(
                np.diff(
                    quantiles,
                    axis=-1
                ) < 0
            )
        )

        if crossing_count:

            quantiles = np.sort(
                quantiles,
                axis=-1
            )

        if self.non_negative:

            quantiles = np.maximum(
                quantiles,
                0.0
            )

        predictions = quantiles[
            0, :, levels.index(0.5)
        ].copy()

        self._last_intervals = {}

        for confidence in self.confidence_levels:

            alpha = round(
                (1 - confidence / 100) / 2,
                6
            )

            upper_level = round(
                1 - alpha,
                6
            )

            lower = quantiles[
                0, :, levels.index(alpha)
            ].copy()

            upper = quantiles[
                0, :, levels.index(upper_level)
            ].copy()

            self._last_intervals[
                confidence
            ] = {
                "lower": lower,
                "upper": upper
            }

        self._execution_metadata.update({

            "model_id": self.model_id,

            "device": "cpu",

            "dtype": "float32",

            "cache_hit": cache_hit,

            "model_loading_seconds": load_seconds,

            "inference_seconds": inference_seconds,

            "context_length": len(context_values),

            "context_truncated": (
                len(history) > len(context_values)
            ),

            "quantile_levels": levels,

            "point_forecast": "median",

            "quantile_crossing_count": crossing_count,

            "confidence_levels": (
                self.confidence_levels.copy()
            )

        })

        return predictions

    def forecast(
        self,
        history,
        horizon
    ) -> ForecastResult:

        self._last_intervals = {}

        result = super().forecast(
            history,
            horizon
        )

        result.intervals = {
            level: {
                "lower": bounds["lower"].copy(),
                "upper": bounds["upper"].copy()
            }
            for level, bounds
            in self._last_intervals.items()
        }

        return result
