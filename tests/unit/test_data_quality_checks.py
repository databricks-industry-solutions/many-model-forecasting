"""Tests for data quality configuration, metrics and the Forecaster lifecycle."""

from unittest.mock import Mock, patch

import pandas as pd
import pytest
from omegaconf import OmegaConf

from mmf_sa.data_quality_checks import (
    DEFAULT_MIN_TRAIN_PREDICT_RATIO,
    DEFAULT_MISSING_DATA_THRESHOLD,
    DEFAULT_NEGATIVE_DATA_THRESHOLD,
    DataQualityChecks,
    DataQualityMetrics,
    DataQualityThresholds,
    ExternalRegressorTypes,
    ExternalRegressorValidator,
    SupportedFrequencies,
)
from mmf_sa.exceptions import InvalidConfigurationError, ParameterValidationError
from mmf_sa.Forecaster import Forecaster


class TestDataQualityThresholds:
    """Test suite for DataQualityThresholds class."""

    def test_default_values(self):
        """Test default threshold values."""
        thresholds = DataQualityThresholds()
        assert thresholds.missing_data_threshold == DEFAULT_MISSING_DATA_THRESHOLD
        assert thresholds.negative_data_threshold == DEFAULT_NEGATIVE_DATA_THRESHOLD
        assert thresholds.min_train_predict_ratio == DEFAULT_MIN_TRAIN_PREDICT_RATIO

    def test_custom_values(self):
        """Test custom threshold values."""
        thresholds = DataQualityThresholds(
            missing_data_threshold=0.1,
            negative_data_threshold=0.15,
            min_train_predict_ratio=2.0,
        )
        assert thresholds.missing_data_threshold == 0.1
        assert thresholds.negative_data_threshold == 0.15
        assert thresholds.min_train_predict_ratio == 2.0

    def test_invalid_missing_data_threshold(self):
        """Test invalid missing data threshold values."""
        with pytest.raises(ParameterValidationError) as exc_info:
            DataQualityThresholds(missing_data_threshold=1.5)
        assert "missing_data_threshold must be between 0 and 1" in str(exc_info.value)
        assert "1.5" in str(exc_info.value)

    def test_invalid_negative_data_threshold(self):
        """Test invalid negative data threshold values."""
        with pytest.raises(ParameterValidationError) as exc_info:
            DataQualityThresholds(negative_data_threshold=-0.1)
        assert "negative_data_threshold must be between 0 and 1" in str(exc_info.value)
        assert "-0.1" in str(exc_info.value)

    def test_invalid_train_predict_ratio(self):
        """Test invalid train predict ratio values."""
        with pytest.raises(ParameterValidationError) as exc_info:
            DataQualityThresholds(min_train_predict_ratio=-1.0)
        assert "min_train_predict_ratio must be non-negative" in str(exc_info.value)
        assert "-1.0" in str(exc_info.value)


class TestDataQualityMetrics:
    """Test suite for DataQualityMetrics class."""

    def test_default_initialization(self):
        """Test default initialization of metrics."""
        metrics = DataQualityMetrics()
        assert metrics.total_groups == 0
        assert metrics.removed_groups == 0
        assert metrics.removal_reasons == {}

    def test_add_removal_reason(self):
        """Test adding removal reasons."""
        metrics = DataQualityMetrics()
        metrics.add_removal_reason("test_reason", 2)
        assert metrics.removal_reasons["test_reason"] == 2

        # Add more of the same reason
        metrics.add_removal_reason("test_reason", 3)
        assert metrics.removal_reasons["test_reason"] == 5

        # Add different reason
        metrics.add_removal_reason("another_reason", 1)
        assert metrics.removal_reasons["another_reason"] == 1
        assert len(metrics.removal_reasons) == 2

    def test_get_removal_rate(self):
        """Test removal rate calculation."""
        metrics = DataQualityMetrics()

        # Test with zero total groups
        assert metrics.get_removal_rate() == 0.0

        # Test with normal values
        metrics.total_groups = 10
        metrics.removed_groups = 2
        assert metrics.get_removal_rate() == 20.0

        # Test with all groups removed
        metrics.removed_groups = 10
        assert metrics.get_removal_rate() == 100.0


class TestSupportedFrequencies:
    """Test suite for SupportedFrequencies enum."""

    def test_enum_values(self):
        """Test enum values are correct."""
        assert SupportedFrequencies.HOURLY.value == "H"
        assert SupportedFrequencies.DAILY.value == "D"
        assert SupportedFrequencies.WEEKLY.value == "W"
        assert SupportedFrequencies.MONTHLY.value == "M"

    def test_enum_validation(self):
        """Test enum validation."""
        valid_values = [freq.value for freq in SupportedFrequencies]
        assert "H" in valid_values
        assert "D" in valid_values
        assert "W" in valid_values
        assert "M" in valid_values
        assert "INVALID" not in valid_values


class TestExternalRegressorTypes:
    """Test suite for ExternalRegressorTypes enum."""

    def test_enum_values(self):
        """Test enum values are correct."""
        assert ExternalRegressorTypes.STATIC_FEATURES.value == "static_features"
        assert (
            ExternalRegressorTypes.DYNAMIC_FUTURE_NUMERICAL.value
            == "dynamic_future_numerical"
        )
        assert (
            ExternalRegressorTypes.DYNAMIC_FUTURE_CATEGORICAL.value
            == "dynamic_future_categorical"
        )
        assert (
            ExternalRegressorTypes.DYNAMIC_HISTORICAL_NUMERICAL.value
            == "dynamic_historical_numerical"
        )
        assert (
            ExternalRegressorTypes.DYNAMIC_HISTORICAL_CATEGORICAL.value
            == "dynamic_historical_categorical"
        )


class TestExternalRegressorValidator:
    """Test suite for ExternalRegressorValidator class."""

    def test_no_external_regressors(self):
        """Test validator with no external regressors."""
        conf = OmegaConf.create(
            {"group_id": "group_id", "date_col": "date_col", "target": "target"}
        )
        validator = ExternalRegressorValidator(conf)

        assert not validator.has_external_regressors()
        assert validator.get_external_regressors() == {}

    def test_with_external_regressors(self):
        """Test validator with external regressors."""
        conf = OmegaConf.create(
            {
                "group_id": "group_id",
                "date_col": "date_col",
                "target": "target",
                "static_features": ["feature1", "feature2"],
                "dynamic_future_numerical": ["feature3"],
            }
        )
        validator = ExternalRegressorValidator(conf)

        assert validator.has_external_regressors()
        external_regressors = validator.get_external_regressors()
        assert "static_features" in external_regressors
        assert "dynamic_future_numerical" in external_regressors
        assert external_regressors["static_features"] == ["feature1", "feature2"]
        assert external_regressors["dynamic_future_numerical"] == ["feature3"]

    def test_resampling_compatibility_valid(self):
        """Test valid resampling compatibility."""
        # No external regressors, resampling enabled - should pass
        conf = OmegaConf.create({"group_id": "group_id", "resample": True})
        validator = ExternalRegressorValidator(conf)
        validator.validate_resampling_compatibility()  # Should not raise

        # External regressors, resampling disabled - should pass
        conf = OmegaConf.create(
            {"group_id": "group_id", "static_features": ["feature1"], "resample": False}
        )
        validator = ExternalRegressorValidator(conf)
        validator.validate_resampling_compatibility()  # Should not raise

    def test_resampling_compatibility_invalid(self):
        """Test invalid resampling compatibility."""
        conf = OmegaConf.create(
            {"group_id": "group_id", "static_features": ["feature1"], "resample": True}
        )
        validator = ExternalRegressorValidator(conf)

        with pytest.raises(InvalidConfigurationError) as exc_info:
            validator.validate_resampling_compatibility()
        assert (
            "Resampling must be disabled when external regressors are provided"
            in str(exc_info.value)
        )


@pytest.mark.parametrize("fail_scoring", [False, True])
def test_forecaster_reuses_and_releases_checks(fail_scoring):
    forecaster = Forecaster.__new__(Forecaster)
    forecaster._data_quality = None
    forecaster.conf = {}
    forecaster.spark = Mock()
    forecaster.resolve_source = Mock()
    forecaster.run_id = "test"

    with patch("mmf_sa.Forecaster.DataQualityChecks") as checks:
        checker = checks.return_value
        checker.run.return_value = (Mock(), ["B"])

        def evaluate():
            assert forecaster.run_data_quality_checks() is checker.run.return_value
            return set()

        def score(failed_models):
            assert forecaster.run_data_quality_checks() is checker.run.return_value
            if fail_scoring:
                raise RuntimeError("scoring failed")

        forecaster.evaluate_models = evaluate
        forecaster.score_models = score
        if fail_scoring:
            with pytest.raises(RuntimeError, match="scoring failed"):
                forecaster.evaluate_score()
        else:
            assert forecaster.evaluate_score() == "test"
        checker.run.assert_called_once_with(verbose=True)
        checker.unpersist.assert_called_once_with()
        assert forecaster._data_quality is None


class TestDataQualityChecksIntegration:
    """Integration tests for DataQualityChecks."""

    def test_full_pipeline_success(self, spark_session):
        """Test full pipeline with successful data quality checks."""
        # Create good quality data
        sample_data = pd.DataFrame(
            {
                "group_id": [
                    "A",
                    "A",
                    "A",
                    "A",
                    "A",
                    "A",
                    "B",
                    "B",
                    "B",
                    "B",
                    "B",
                    "B",
                ],
                # Both series cover the same dates: groups are reindexed to the global
                # max date, so series ending earlier would have missing entries.
                "date_col": list(pd.date_range("2023-01-01", periods=6, freq="D")) * 2,
                "target": [10, 20, 30, 40, 50, 60, 15, 25, 35, 45, 55, 65],
            }
        )

        conf = OmegaConf.create(
            {
                "group_id": "group_id",
                "date_col": "date_col",
                "target": "target",
                "freq": "D",
                "backtest_length": 3,
                "prediction_length": 2,
                "train_predict_ratio": 1.0,
                "data_quality_check": True,
                "resample": False,
            }
        )

        checker = DataQualityChecks(
            spark_session.createDataFrame(sample_data), conf, spark_session
        )
        try:
            clean_df, removed_groups = checker.run()
            assert removed_groups == []
            assert (
                clean_df.orderBy("group_id", "date_col").collect()
                == checker.df.orderBy("group_id", "date_col").collect()
            )
            assert checker.get_quality_metrics() == DataQualityMetrics(total_groups=2)
        finally:
            checker.unpersist()

    def test_full_pipeline_with_removals(self, spark_session):
        """Test full pipeline with some groups removed."""
        # Create mixed quality data - Group A good, Group B mostly negative, Group C insufficient data
        sample_data = pd.DataFrame(
            {
                "group_id": [
                    "A",
                    "A",
                    "A",
                    "A",
                    "A",
                    "A",
                    "B",
                    "B",
                    "B",
                    "B",
                    "C",
                    "C",
                ],
                # All series end on the same date (the global max date used for reindexing)
                "date_col": (
                    list(pd.date_range(end="2023-01-06", periods=6, freq="D"))
                    + list(pd.date_range(end="2023-01-06", periods=4, freq="D"))
                    + list(pd.date_range(end="2023-01-06", periods=2, freq="D"))
                ),
                "target": [
                    10,
                    20,
                    30,
                    40,
                    50,
                    60,
                    -15,
                    -25,
                    -35,
                    -45,
                    1,
                    2,
                ],  # Group A good, Group B all negative, Group C insufficient
            }
        )

        conf = OmegaConf.create(
            {
                "group_id": "group_id",
                "date_col": "date_col",
                "target": "target",
                "freq": "D",
                "backtest_length": 2,
                "prediction_length": 1,
                "train_predict_ratio": 1.0,
                "data_quality_check": True,
                "resample": False,
            }
        )

        checker = DataQualityChecks(
            spark_session.createDataFrame(sample_data), conf, spark_session
        )
        try:
            clean_df, removed_groups = checker.run()
            assert removed_groups == ["B", "C"]
            assert (
                clean_df.orderBy("date_col").collect()
                == checker.df.where("group_id = 'A'").orderBy("date_col").collect()
            )
            assert checker.get_quality_metrics() == DataQualityMetrics(
                3, 2, {"insufficient training data": 2}
            )
        finally:
            checker.unpersist()
