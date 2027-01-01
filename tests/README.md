# Data quality tests

Run all three modules from the repository root with the `tests` and `local` extras installed.
The Spark tests require Spark 4.0+ with `GroupedData.applyInArrow`. The project's test
extra selects PySpark 4.1.1, which requires PyArrow 15.0.0 or newer for Spark SQL.

```bash
pytest tests/unit/test_data_quality_*.py
```

- `test_data_quality_checks.py` covers configuration, thresholds, metrics, mixed-quality
  series and reuse and release of the checked data by `Forecaster`.
- `test_data_quality_checks_arrow.py` checks cleaned rows, schemas, removal reasons,
  calendar boundaries, time zones, regressors and cache cleanup. The tests use small
  pandas fixtures for expected values, not a second implementation of the checker.
- `test_data_quality_forecaster.py` runs two StatsForecast models through evaluation
  and scoring with in-memory results. It checks cross-model reuse, filtering of
  rejected series, cache release and repeated invocations with new training data.
  These tests skip if the optional `statsforecast` package is absent.
- `test_worker_does_not_import_mmf_or_driver_dependencies` checks that Spark can
  deserialize the worker function without resolving MMF, MLflow, OmegaConf or ANTLR.
  Keep worker helpers inside `build_group_checker` so Spark sends their code by value.

For coverage, append `--cov=mmf_sa.data_quality_checks --cov-report=html`.
To run only the worker isolation regression, append `-k worker_does_not_import`.

## Configuration

Test configuration is managed through:

- `pytest.ini`: Main pytest configuration
- `tests/conftest.py`: Common fixtures and setup
- `tests/unit/fixtures.py`: Existing project fixtures
- `tests/unit/calibration_reference.py`: Test oracle and drivers of the prediction-interval calibration: the pool order statistics by a sort and a rank (the oracle of the Spark ones), the production fit on them for the golden tests, and a driver of the Spark calibration on backtest arrays
