"""Frequency-specific season lengths for opt-in StatsForecast models."""

from importlib.resources import files

import pytest
from omegaconf import OmegaConf

from mmf_sa.models import ModelRegistry


@pytest.mark.parametrize("freq, expected", [("hourly", 24), ("daily", 7), ("weekly", 4), ("monthly", 12)])
@pytest.mark.parametrize("model", ["StatsForecastAutoTbats", "StatsForecastAutoMfles"])
def test_season_length_by_frequency(freq, expected, model):
    conf = OmegaConf.create(files("mmf_sa").joinpath(f"forecasting_conf_{freq}.yaml").read_text())
    conf.active_models = [model]

    # Require an explicit override even for daily data, where the registry default also happens to be 7.
    assert conf.models[model].model_spec.season_length == expected
    assert ModelRegistry(conf).get_model_conf(model).model_spec.season_length == expected
