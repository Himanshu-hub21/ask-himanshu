
import json
import warnings
from unittest.mock import patch

import torch  # Must precede NumPy on Windows.
import numpy as np

from src.forecasting.registry import ModelRegistry, ModelSpec
from src.forecasting.schemas import ForecastConfig, ModelName
from src.forecasting.models.base import BaseForecastModel
from src.forecasting.models.chronos import ChronosModelCache


def expect_error(function, exception_type):
    try:
        function()
    except exception_type:
        return
    raise AssertionError(f'Expected {exception_type.__name__}')


def main():
    registry = ModelRegistry()
    config = ForecastConfig()
    available = registry.list_models()
    assert len(available) == 8
    print('[PASS] Available model discovery')
    assert len(registry.list_models(available_only=False)) == 12
    print('[PASS] Complete model discovery')
    for category, count in [('baseline', 3), ('statistical', 4), ('foundation', 1)]:
        assert len(registry.list_models(category=category)) == count
    print('[PASS] Category filtering')
    assert registry.is_available('recursive_6ma')
    assert registry.is_available('chronos_bolt_tiny')
    assert not registry.is_available('chronos_bolt_mini')
    print('[PASS] Model availability')
    for spec in available:
        model = registry.create_model(spec.name, config)
        assert isinstance(model, BaseForecastModel)
        assert model.name == spec.name.value
        assert model.season_length == 12
        assert model.non_negative is True
    print('[PASS] Dynamic model creation')
    model = registry.create_model('seasonal_naive', ForecastConfig(frequency='D', season_length=7, non_negative=False))
    assert model.season_length == 7 and model.non_negative is False and model.minimum_history == 7
    print('[PASS] Configuration propagation')
    assert list(registry.create_selected_models(config)) == ['naive', 'seasonal_naive', 'recursive_6ma', 'auto_ets']
    print('[PASS] Default model selection')
    assert list(registry.create_selected_models(ForecastConfig(models=['recursive_6ma', 'croston', 'tsb']))) == ['recursive_6ma', 'croston', 'tsb']
    print('[PASS] Custom model selection')
    expect_error(lambda: registry.create_model('chronos_bolt_mini', config), NotImplementedError)
    print('[PASS] Unimplemented model handling')
    expect_error(lambda: registry.get_spec('unknown_model'), ValueError)
    print('[PASS] Unknown model handling')
    mixed = ForecastConfig(models=['naive', 'chronos_bolt_mini'])
    expect_error(lambda: registry.create_selected_models(mixed, strict=True), NotImplementedError)
    print('[PASS] Strict model selection')
    assert list(registry.create_selected_models(mixed, strict=False)) == ['naive']
    print('[PASS] Non-strict model selection')
    expect_error(lambda: registry.create_selected_models(ForecastConfig(models=['chronos_bolt_mini']), strict=False), ValueError)
    print('[PASS] No available model handling')
    expect_error(lambda: registry.register(registry.get_spec('naive')), ValueError)
    print('[PASS] Duplicate registration prevention')
    assert registry.create_model('naive', config) is not registry.create_model('naive', config)
    print('[PASS] Independent model instances')
    catalog = registry.get_model_catalog(config)
    assert len(catalog) == 12 and json.dumps(catalog)
    print('[PASS] Model catalog serialization')
    by_name = {item['name']: item for item in catalog}
    assert by_name['recursive_6ma']['minimum_history'] == 6
    assert by_name['auto_ets']['minimum_history'] == 24
    assert by_name['chronos_bolt_mini']['minimum_history'] is None
    tiny = by_name['chronos_bolt_tiny']
    assert tiny['minimum_history'] == 8
    assert tiny['maximum_horizon'] == 64
    assert tiny['maximum_confidence_level'] == 80
    assert tiny['supports_intervals'] is True
    print('[PASS] Minimum history consistency')
    t = np.arange(60)
    history = 100 + 2*t + 20*np.sin(2*np.pi*t/12)
    for name, model in registry.create_selected_models(config).items():
        result = model.forecast(history, config.horizon)
        assert result.model_name == name
        assert result.predictions.shape == (config.horizon,)
        assert np.isfinite(result.predictions).all()
    print('[PASS] Registry-based forecasting')
    result = registry.create_model('naive', config).forecast(history, 6)
    assert result.metadata['retry_used'] is False
    assert result.metadata['attempt_count'] == 1
    assert result.metadata['warning_count'] == 0
    assert result.metadata['warnings'] == []
    print('[PASS] Diagnostic metadata')
    model = registry.create_model('auto_arima', config)
    with patch.object(model, '_build_model', side_effect=np.linalg.LinAlgError('Simulated numerical failure')):
        with patch.object(model, '_build_retry_model') as retry:
            retry.return_value.forecast.return_value = {'mean': np.full(6, 100.0)}
            result = model.forecast(history, 6)
    assert result.metadata['retry_used'] and result.metadata['attempt_count'] == 2
    assert result.metadata['estimation_strategy'] == 'constrained'
    with patch.object(model, '_build_model') as primary:
        primary.return_value.forecast.return_value = {'mean': np.full(6, 100.0)}
        result = model.forecast(history, 6)
    assert not result.metadata['retry_used'] and result.metadata['attempt_count'] == 1
    print('[PASS] Numerical recovery metadata')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = registry.create_model('chronos_bolt_tiny', config)
    assert model.confidence_levels == [80]
    assert any('95' in str(w.message) for w in caught)
    print('[PASS] Chronos interval compatibility')
    for kwargs in [{'horizon': 65}, {'holdout_periods': 65}]:
        expect_error(lambda: registry.create_model('chronos_bolt_tiny', ForecastConfig(**kwargs)), ValueError)
    print('[PASS] Chronos horizon and holdout restrictions')
    assert ChronosModelCache.cache_info()['loaded_models'] == 0
    print('[PASS] Registry preserves lazy loading')
    for item in catalog:
        print(f"{item['display_name']:25} {item['category']:18} {'AVAILABLE' if item['available'] else 'UPCOMING'}")
    print('\nAll 23 model registry tests passed.')


if __name__ == '__main__':
    main()
