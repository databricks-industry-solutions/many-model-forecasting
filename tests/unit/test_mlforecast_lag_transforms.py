"""Check MLForecastLGBM lag transforms after merging the frequency and registry defaults."""

from importlib.resources import files

import pytest
from omegaconf import OmegaConf

from mmf_sa.models import ModelRegistry


def _lag_transforms(freq, overrides=None):
    conf = OmegaConf.create(files("mmf_sa").joinpath(f"forecasting_conf_{freq}.yaml").read_text())
    if overrides is not None:
        conf = OmegaConf.merge(conf, {"models": {"MLForecastLGBM": {"features": {"lag_transforms": overrides}}}})
    return ModelRegistry(conf).get_model_conf("MLForecastLGBM").features.lag_transforms


@pytest.mark.parametrize("freq, expected", [
    ("hourly", {1: ["rolling_mean_24"]}),
    ("daily", {1: ["rolling_mean_7", "rolling_mean_28"], 7: ["rolling_mean_28"]}),
    ("weekly", {1: ["rolling_mean_4", "rolling_mean_13"]}),
    ("monthly", {1: ["rolling_mean_3", "rolling_mean_12"]}),
])
def test_lag_transforms_by_frequency(freq, expected):
    assert _lag_transforms(freq) == expected


def test_explicit_lag_seven_is_supported_outside_daily():
    assert _lag_transforms("monthly", {7: ["rolling_mean_3"]}) == {
        1: ["rolling_mean_3", "rolling_mean_12"],
        7: ["rolling_mean_3"],
    }
