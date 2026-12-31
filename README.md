# Many Model Forecasting by Databricks

## Introduction

Bootstrap your large-scale forecasting solutions on Databricks with the Many Models Forecasting (MMF) Solution Accelerator.

MMF accelerates the development of forecasting solutions on Databricks, including critical phases of data preparation, training, backtesting, evaluation, scoring, and deployment. Adopting a configuration-over-code approach, MMF minimizes the need for extensive coding. But with its open and extensible architecture, MMF allows technically proficient users to incorporate new models and features. We recommend users to read through the source code, and modify it to their specific requirements.

MMF integrates a variety of well-established and cutting-edge algorithms, including [local statistical models](https://github.com/databricks-industry-solutions/many-model-forecasting?tab=readme-ov-file#local-models), [global machine learning / deep learning models](https://github.com/databricks-industry-solutions/many-model-forecasting?tab=readme-ov-file#global-models), and [foundation time series models](https://github.com/databricks-industry-solutions/many-model-forecasting?tab=readme-ov-file#foundation-models). MMF enables parallel modeling of hundreds or thousands of time series leveraging Spark's distributed compute. Users can apply multiple models at once and select the best performing one for each time series based on their custom metrics.

Get started now!

## What's New

Use a cluster with [Databricks Runtime 18 for ML](https://docs.databricks.com/aws/en/release-notes/runtime/18ml) or later for all model classes (local, global, and foundation).

- Dec 2026: Added support for all five **Chronos-3** models (Tiny to Large) via [foundationforecast](https://github.com/TimeCopilot/foundationforecast). See the [example notebooks](examples/foundationforecast/). ([Isidora Stojanac](https://github.com/isidora-stojanac-db))
- Dec 2026: Added **calibrated prediction intervals** (`calibrate_intervals`) for every model, including those without native intervals. See [Calibrated intervals](#calibrated-intervals). [MMF Agent](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills/) supports it too. ([lbruand-db](https://github.com/lbruand-db))
- Nov 2026: Added **prediction intervals** (`prediction_intervals={"enabled": True}`) for the models that support them natively: statsforecast, Chronos, TimesFM, Moirai, SKTimeProphet and the FoundationForecast models. See [Prediction Intervals](#prediction-intervals) and try the [notebook](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/prediction_intervals/prediction_intervals.ipynb). [MMF Agent](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills/) supports them too, and reports their coverage. ([lbruand-db](https://github.com/lbruand-db))
- Oct 2026: Added 19 foundation models through [foundationforecast](https://github.com/TimeCopilot/foundationforecast) (`FF*` models): Chronos-2, TimesFM 2.5 and 3.0, TiRex 2, Toto and Toto 2, FlowState, PatchTST-FM, Tafsut, T0 and Timestral. They run on a single-GPU classic cluster or on serverless GPU (AI v6). Try the [daily](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/foundationforecast/foundationforecast_daily.ipynb), [weekly](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/foundationforecast/foundationforecast_weekly.ipynb) and [monthly](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/foundationforecast/foundationforecast_monthly.ipynb) notebooks, and see [FoundationForecast models](#foundationforecast-models) for licenses and limitations. [MMF Agent](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills/) supports them too, and now recommends serverless GPU for all GPU model classes.
- Jun 2026: Added **Hierarchical Reconciliation** — make forecasts coherent across hierarchy levels. Available as a standalone API (`run_reconciliation_multilevel`) and as [MMF Agent Skill 6](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills/). See the [Hierarchical Reconciliation](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/README.md#hierarchical-reconciliation) docs. ([lourdesmartinezma](https://github.com/lourdesmartinezma))
- May 2026: Added MLForecast for LightGBM support. Try it out [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/global_daily_ml.ipynb) or with [MMF Agent](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills/).
- May 2026: All model classes (local, global and foundation) run on serverless. Try it out [here](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/examples/serverless).
- Mar 2026: Introduced **MMF Agent**: a set of skills that guide users through an end-to-end forecasting project (preprocess, profile, provision resources, forecast, evaluate). MMF Agent runs on Genie Code, Claude Code, Cursor and GitHub Copilot. Try it out [here](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills/). ([lbruand-db](https://github.com/lbruand-db), [lourdesmartinezma](https://github.com/lourdesmartinezma), [puneet-jain159](https://github.com/puneet-jain159))



## Getting started

To run this solution on a public [M4](https://www.kaggle.com/datasets/yogesh94/m4-forecasting-competition-dataset) dataset, clone this MMF repo into your [Databricks Repos](https://www.databricks.com/product/repos).

### Installing mmf_sa without cloning the repository

If you want to use `mmf_sa` as a package without cloning the entire repository, you can install it directly from GitHub using `pip`:

```bash
pip install "mmf_sa @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git"
```

MMF provides optional dependency groups for different model types. Install them as needed:

```bash
# Local statistical models (statsforecast, prophet)
pip install "mmf_sa[local] @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git"

# Global deep learning models (neuralforecast)
pip install "mmf_sa[global] @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git"

# Foundation models (chronos, timesfm)
pip install "mmf_sa[foundation] @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git"

# Foundation models from foundationforecast (FF* models)
pip install "mmf_sa[foundationforecast] @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git" --extra-index-url https://download.pytorch.org/whl/cu128
```

The `--extra-index-url` installs PyTorch's CUDA 12.8 build, which works with NVIDIA drivers that support CUDA 12.8 or newer. Without it, pip installs the PyPI build, which needs a CUDA 13 driver (580 or newer) and fails on older drivers with "The NVIDIA driver on your system is too old". [requirements-foundationforecast.txt](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/requirements-foundationforecast.txt) already includes the index.

Install `foundation` and `foundationforecast` in separate environments. They pin different versions of `chronos-forecasting` (2.2.2 and 3.0.0) and different builds of TimesFM, so the second install replaces the first one's Chronos library.

To pin to a specific version, you can use a commit hash or a tag:

```bash
pip install "mmf_sa @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git@v0.1.5"
```

On Databricks, use `%pip` in a notebook cell:

```python
%pip install "mmf_sa[local] @ git+https://github.com/databricks-industry-solutions/many-model-forecasting.git" --quiet
dbutils.library.restartPython()
```



### Using MMF with AI Coding Assistants (MMF Agent)

MMF is available as **skills** for AI coding assistants such as [Genie Code](https://docs.databricks.com/aws/en/genie-code/), [Claude Code](https://docs.anthropic.com/en/docs/claude-code/overview) and [Cursor](https://www.cursor.com/). The MMF skills are a focused development kit that teaches AI assistants how to prepare and clean time series data, profile and classify series, provision the right Databricks compute (classic clusters, or serverless GPU for the GPU model classes), execute forecasting pipelines, and evaluate results — all through natural language commands. For installation instructions and full details, see the [skills README](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/skills).

### Local Models

Local models are used to model individual time series. They could be advantageous over other types of model for their capabilities to tailor fit to individual series, offer greater interpretability, and require lower data requirements. We support models from [statsforecast](https://github.com/Nixtla/statsforecast), and [sktime](https://www.sktime.net/en/stable/). Covariates (i.e. exogenous regressors) are currently only supported for some models from statsforecast. 

To get started, attach the [examples/daily/local_univariate_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/local_univariate_daily.ipynb) notebook to a cluster running [DBR 18 for ML](https://docs.databricks.com/aws/en/release-notes/runtime/18ml) or later versions. The cluster can be either a single-node or multi-node CPU cluster. Make sure to set the following [Spark configurations](https://spark.apache.org/docs/latest/configuration.html) on the cluster before you start using MMF: `spark.sql.execution.arrow.enabled true` and `spark.sql.adaptive.enabled false` (more detailed explanation can be found [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/local_univariate_daily.ipynb)). 

In this notebook, we will apply 20+ models to 100 time series. You can specify the models to use in a list:

```python
active_models = [
    "StatsForecastBaselineWindowAverage",
    "StatsForecastBaselineSeasonalWindowAverage",
    "StatsForecastBaselineNaive",
    "StatsForecastBaselineSeasonalNaive",
    "StatsForecastAutoArima",
    "StatsForecastAutoETS",
    "StatsForecastAutoCES",
    "StatsForecastAutoTheta",
    "StatsForecastAutoTbats",
    "StatsForecastAutoMfles",
    "StatsForecastTSB",
    "StatsForecastADIDA",
    "StatsForecastIMAPA",
    "StatsForecastCrostonClassic",
    "StatsForecastCrostonOptimized",
    "StatsForecastCrostonSBA",
    "SKTimeProphet",
]
```

A comprehensive list of local models currently supported by MMF is available [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/README.md). 

Now, run the forecasting using `run_forecast` function with the `active_models` list specified above:

```python

catalog = "your_catalog_name"
db = "your_db_name"

run_forecast(
    spark=spark,
    train_data=f"{catalog}.{db}.m4_daily_train",
    scoring_data=f"{catalog}.{db}.m4_daily_train",
    scoring_output=f"{catalog}.{db}.daily_scoring_output",
    evaluation_output=f"{catalog}.{db}.daily_evaluation_output",
    group_id="unique_id",
    date_col="ds",
    target="y",
    freq="D",
    prediction_length=10,
    backtest_length=30,
    stride=10,
    metric="smape",
    train_predict_ratio=2,
    data_quality_check=True,
    resample=False,
    active_models=active_models,
    experiment_path="/Shared/mmf_experiment",
    use_case_name="m4_daily",
)
```



#### Parameters description:

- `train_data` is a delta table name that stores the input dataset.
- `scoring_data` is a delta table name that stores the [dynamic future regressors](https://nixtlaverse.nixtla.io/statsforecast/docs/how-to-guides/exogenous.html). If not provided or if the same name as `train_data` is provided, the models will ignore the future dynamical regressors. 
- `scoring_output` is a delta table where you write your forecasting output. This table will be created if does not exist
- `evaluation_output` is the Delta table where MMF appends backtest results. MMF creates it if needed. Local models read the current run's results to compute MLflow metrics without fitting twice, so the job needs `SELECT` as well as write access to this table.
- `group_id` is a column storing the unique id that groups your dataset to each time series.
- `date_col` is your time column name.
- `target` is your target column name.
- `freq` is your prediction frequency. "H" for hourly, "D" for daily, "W" for weekly and "M" for monthly are supported. Note that `freq` supported is as per the model basis, hence check the model documentation carefully. See the **Timestamp Alignment Requirements** section below for frequency-specific date formatting rules.
- `prediction_length` is your forecasting horizon in the number of steps.
- `backtest_length` specifies how many historical time points you use for backtesting. 
- `stride` is the number of steps in which you update your backtesting trial start date when going from one trial to the next.
- `metric` is the metric to log in the evaluation table and MLFlow. Supported metrics are mae, mse, rmse, mape and smape. Default is smape.
- `train_predict_ratio` specifies the minimum length required for your training dataset with respect to `prediction_length`. If `train_predict_ratio`=2, you need to have training dataset that is at least twice as long as `prediciton_length`.
- `data_quality_check` checks the quality of the input data if set to True (default False). See [data_quality_checks.py](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/data_quality_checks.py) for the full details of the checks. 
- `resample` backfills skipped entries with 0 if set to True. Only relevant when data_quality_check is True. Default is False. If data_quality_check is True and resample is False, the check removes all time series with skipped dates.
- `active_models` is a list of models you want to use.
- `experiment_path` to keep metrics under the MLFlow.
- `use_case_name` a new column will be created under the delta Table, in case you save multiple trials under 1 table.
- `prediction_intervals` (optional) enables and configures the prediction intervals, e.g. `{"enabled": True, "levels": [80, 95]}`. Disabled by default. See [Prediction Intervals](#prediction-intervals).



#### Timestamp Alignment Requirements

The `ds` (timestamp) column in `train_data` and `scoring_data` **must** be aligned to specific boundary dates depending on the frequency. Misaligned timestamps will produce incorrect backtesting windows and forecasts.


| Frequency     | Timestamp requirement        | Example                    |
| ------------- | ---------------------------- | -------------------------- |
| `H` (hourly)  | Any valid timestamp          | `2024-01-15 08:00:00`      |
| `D` (daily)   | Any valid date               | `2024-01-15`               |
| `W` (weekly)  | **Sunday** (end of ISO week) | `2024-01-14` (a Sunday)    |
| `M` (monthly) | **Last day of the month**    | `2024-01-31`, `2024-02-29` |


This is required because the backtesting engine uses `pd.offsets.MonthEnd` for monthly offsets and `pd.DateOffset(weeks=...)` for weekly offsets. If your source data uses different conventions (e.g. first-of-month or Monday-anchored weeks), align the dates during data preparation:

```sql
-- Weekly: align to Sunday (end of ISO week)
CAST(DATE_TRUNC('week', date_col) + INTERVAL 6 DAY AS TIMESTAMP) AS ds

-- Monthly: align to month-end
CAST(LAST_DAY(date_col) AS TIMESTAMP) AS ds
```

To modify the model hyperparameters, change the values in [mmf_sa/models/models_conf.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/models_conf.yaml) or overwrite these values, for example, in [mmf_sa/forecasting_conf_daily.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/forecasting_conf_daily.yaml) if your frequency is `D`. 

MMF is fully integrated with MLflow, so once the training kicks off, the experiments will be visible in the MLflow Tracking UI with the corresponding metrics and parameters (note that we do not log all local models in MLFlow, but we store the binaries in the tables `evaluation_output` and `scoring_output`). The metric you see in the MLflow Tracking UI is a simple mean over backtesting trials over all time series. Refer to the [notebook](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/post-evaluation-analysis.ipynb) for guidance on performing fine-grained model selection after running `run_forecast`.

We encourage you to read through [examples/daily/local_univariate_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/local_univariate_daily.ipynb) notebook to better understand how local models can be applied to your time series using MMF. An example notebook for forecasting with exogenous regressors can be found in [examples/external_regressors/local_univariate_external_regressors_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/external_regressors/local_univariate_external_regressors_daily.ipynb). See how to define the backtesting parameters [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/README.md#how-backtesting-works).

### Global Models

Global models leverage patterns across multiple time series, enabling shared learning and improved predictions for each series. You train one model for many or all time series. They can often deliver better performance and robustness for forecasting large and similar datasets. We support machine learning models with [mlforecast](https://nixtlaverse.nixtla.io/mlforecast/index.html) and deep learning based models with [neuralforecast](https://nixtlaverse.nixtla.io/neuralforecast/index.html). Covariates (i.e. exogenous regressors) and hyperparameter tuning are both supported for some models. 

To get started, attach the [examples/daily/global_daily_dl.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/global_daily_dl.ipynb) notebook to a cluster running [DBR 18 for ML](https://docs.databricks.com/aws/en/release-notes/runtime/18ml) or later version. We recommend using a GPU cluster such as [g5.12xlarge [A10G]](https://aws.amazon.com/ec2/instance-types/g5/) on AWS or [Standard_NC4as_T4_v3](https://learn.microsoft.com/en-us/azure/virtual-machines/nct4-v3-series) (T4) or [Standard_NV36ads_A10_v5](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nvadsa10v5-series) (A10) on Azure. Both single-node multi-GPU and multi-node multi-GPU clusters are supported. When using a multi-node cluster, set `num_nodes` to the number of worker nodes (see below). NeuralForecast models also run on [serverless GPU](https://docs.databricks.com/aws/en/compute/serverless/gpu) (one A10, AI v6 environment); see [examples/serverless/global_serverless_dl.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/serverless/global_serverless_dl.ipynb). Serverless GPU trains on a single GPU, so use a classic cluster for multi-GPU training.

You can choose the models to train and put them in a list:

```python
active_models = [
    "NeuralForecastRNN",
    "NeuralForecastLSTM",
    "NeuralForecastNBEATSx",
    "NeuralForecastNHITS",
    "NeuralForecastAutoRNN",
    "NeuralForecastAutoLSTM",
    "NeuralForecastAutoNBEATSx",
    "NeuralForecastAutoNHITS",
    "NeuralForecastAutoTiDE",
    "NeuralForecastAutoPatchTST",
]
```

The models prefixed with "Auto" perform hyperparameter optimization within a specified range (see below for more detail). A comprehensive list of models currently supported by MMF is available [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/README.md).

Now, with the following command, we run the [examples/run_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/run_daily.ipynb) notebook that will in turn call `run_forecast` function and loop through the `active_models` list. 

```python
# Number of nodes for distributed training. Use 1 for single-node multi-GPU,
# or set to the number of worker nodes for multi-node multi-GPU clusters.
num_nodes = 1

for model in active_models:
  dbutils.notebook.run(
    "run_daily",
    timeout_seconds=0, 
    arguments={"catalog": catalog, "db": db, "model": model, "run_id": run_id, "num_nodes": str(num_nodes)})
```

Inside the [examples/run_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/run_daily.ipynb), we have the `run_forecast` function specified as:

```python
run_forecast(
    spark=spark,
    train_data=f"{catalog}.{db}.m4_daily_train",
    scoring_data=f"{catalog}.{db}.m4_daily_train",
    scoring_output=f"{catalog}.{db}.daily_scoring_output",
    evaluation_output=f"{catalog}.{db}.daily_evaluation_output",
    model_output=f"{catalog}.{db}",
    group_id="unique_id",
    date_col="ds",
    target="y",
    freq="D",
    prediction_length=10,
    backtest_length=30,
    stride=10,
    metric="smape",
    train_predict_ratio=2,
    data_quality_check=True,
    resample=False,
    active_models=[model],
    experiment_path="/Shared/mmf_experiment",
    use_case_name="m4_daily",
    run_id=run_id,
    accelerator="gpu",
    num_nodes=num_nodes,
)
```



#### Parameters description:

The parameters are all the same except:

- `model_output` is where you store your model.
- `use_case_name` will be used to suffix the model name when registered to Unity Catalog.
- `register_models` (default: `True`) registers the final models in Unity Catalog under `model_output`. With `False`, the models are only logged to the MLflow experiment, and scoring loads the final models from there.
- `log_training_curves` (default: `True`) logs the loss curves of the global models to their MLflow run (see below). Set it to `False` to train and log the models without them.
- `accelerator` tells MMF to use GPU instead of CPU.
- `num_nodes` specifies the number of nodes for distributed training (default: `1`). Use `1` for single-node multi-GPU clusters. For multi-node clusters, set this to the number of **worker** nodes. When `num_nodes > 1`, training data is shared across nodes via the DBFS FUSE mount. Autoscaling must be disabled on multi-node GPU clusters to prevent workers from being removed mid-training.

To modify the model hyperparameters or reset the range of the hyperparameter search, change the values in [mmf_sa/models/models_conf.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/models_conf.yaml) or overwrite these values, for example, in [mmf_sa/forecasting_conf_daily.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/forecasting_conf_daily.yaml) if your frequency is `D`. Different loss functions (e.g. `smape`, `mae`, `mse`, `rmse`, `mape`, `mase`) are supported for training and evaluating global models and can be configured via the `loss` field in [mmf_sa/models/models_conf.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/models_conf.yaml).

MMF is fully integrated with MLflow and so once the training kicks off, the experiments will be visible in the MLflow Tracking UI with the corresponding metrics and parameters. Once the training is complete the models will be logged to MLFlow and registered to Unity Catalog. Each evaluation logs two models in its MLflow run: the final model (`model`), trained on the entire history and used for scoring, and the backtest model (`backtest_model`), trained without the backtest region, which produced the logged metrics. Only the final model is registered. The `model_uri` column of `evaluation_output` points to the backtest model, and the one of `scoring_output` to the final model; the two models reference each other with the `mmf_final_model_id` and `mmf_backtest_model_id` tags. To deploy the best model, load the `model_uri` of `scoring_output`.

With `log_training_curves`, MMF logs loss curves for the MLForecast and NeuralForecast models. For the models with hyperparameter tuning, they are the curves of the model trained with the best configuration. They are metrics of the MLflow run, attached to the logged models:

- `final/train_loss` and `backtest/train_loss`: the training loss of the final model and of the backtest model.
- `backtest/val_loss`: the loss of the backtest model on the backtest period, which it does not train on. The NeuralForecast `Auto` models don't log it: they hold back the end of the training data to tune, then retrain on all of it, so they have no data left to validate on.

Logging the curves does not change the models. If `backtest/val_loss` still falls at the last step, the model can train longer. If it rises again while the training loss keeps falling, the model overfits, and its lowest point shows how long to train.

The curves use each model's own training loss, so their values differ from the backtest metric. Compare their shapes:

- LightGBM: one point per boosting round, with LightGBM's metric on the target after `target_transforms`. The validation loss is the squared error, so there is no validation curve when LightGBM's metric is not `l2`, the default. The backtest period is scored from the actual values before each day, not from forecasts.
- NeuralForecast: the training loss at every step, on scaled data, and the validation loss every `val_check_steps` steps (100 by default), on the original scale. There is no validation curve when a series has no value at some date of the backtest period.

We encourage you to read through [examples/daily/global_daily_dl.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/global_daily_dl.ipynb) notebook to better understand how global models can be applied to your time series using MMF. An example notebook for forecasting with exogenous regressors can be found in [examples/external_regressors/global_external_regressors_daily_dl.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/external_regressors/global_external_regressors_daily_dl.ipynb). Refer to the [notebook](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/post-evaluation-analysis.ipynb) for guidance on performing fine-grained model selection after running `run_forecast`. See how to define the backtesting parameters [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/README.md#how-backtesting-works).

### Foundation Models

Foundation time series models are mostly transformer based models pretrained on millions or billions of time points. These models can perform analysis (i.e. forecasting, anomaly detection, classification) on a previously unseen time series without training or tuning. We support open source models from multiple sources: [chronos](https://github.com/amazon-science/chronos-forecasting) (Chronos-Bolt and Chronos-2), [timesfm](https://github.com/google-research/timesfm), and [foundationforecast](https://github.com/TimeCopilot/foundationforecast) (see [FoundationForecast models](#foundationforecast-models) below). This is a rapidly changing field, and we are working on updating the supported models and new features as the field evolves.

To get started, attach the [examples/daily/foundation_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/foundation_daily.ipynb) notebook to a cluster running [DBR 18 for ML](https://docs.databricks.com/aws/en/release-notes/runtime/18ml) or later. We recommend using a single-node cluster with multiple GPU instances such as [g5.12xlarge [A10G]](https://aws.amazon.com/ec2/instance-types/g5/) on AWS or [Standard_NC4as_T4_v3](https://learn.microsoft.com/en-us/azure/virtual-machines/nct4-v3-series) (T4) or [Standard_NV36ads_A10_v5](https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nvadsa10v5-series) (A10) on Azure. Multi-node setup is currently not supported. 

Alternatively, you can run foundation models on [serverless GPU](https://docs.databricks.com/aws/en/compute/serverless/gpu) compute by passing `serverless=True` to `run_forecast`. This routes Chronos and TimesFM inference through a driver-only predict path instead of Spark Pandas UDFs. Required on serverless GPU because Spark Connect Python workers are CPU-only; the trade-off vs the classic-cluster path is no multi-GPU data parallelism. See [examples/serverless/foundation_serverless.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/serverless/foundation_serverless.ipynb) for a runnable example. FoundationForecast models always use the driver-only path, on classic clusters and serverless alike.

You can choose the models you want to evaluate and forecast by specifying them in a list:

```python
active_models = [
    "ChronosBoltTiny",
    "ChronosBoltMini",
    "ChronosBoltSmall",
    "ChronosBoltBase",
    "Chronos2",
    "Chronos2Small",
    "Chronos2Synth",
    "TimesFM_2_5_200m",
]
```

A comprehensive list of models currently supported by MMF is available [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/README.md). 

Now, with the following command, we run [examples/run_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/run_daily.ipynb) notebook that will in turn run `run_forecast` function. We loop through the `active_models` list for the same reason mentioned above (see the global model section).

```python
for model in active_models:
  dbutils.notebook.run(
    "run_daily",
    timeout_seconds=0, 
    arguments={"catalog": catalog, "db": db, "model": model, "run_id": run_id})
```

Inside the [examples/run_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/run_daily.ipynb), we have the same `run_forecast` function as above. 

To modify the model hyperparameters, change the values in [mmf_sa/models/models_conf.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/models_conf.yaml) or overwrite these values, for example, in [mmf_sa/forecasting_conf_daily.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/forecasting_conf_daily.yaml) if your frequency is `D`. 

MMF is fully integrated with MLflow and so once the training kicks off, the experiments will be visible in the MLflow Tracking UI with the corresponding metrics and parameters. During the evaluation, the models are logged and registered to Unity Catalog.

We encourage you to read through [examples/daily/foundation_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/daily/foundation_daily.ipynb) notebook to better understand how foundation models can be applied to your time series using MMF. An example notebook for forecasting with exogenous regressors can be found in [examples/external_regressors/foundation_external_regressors_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/external_regressors/foundation_external_regressors_daily.ipynb). Refer to the [notebook](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/post-evaluation-analysis.ipynb) for guidance on performing fine-grained model selection after running `run_forecast`. See how to define the backtesting parameters [here](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/README.md#how-backtesting-works).

#### FoundationForecast models

MMF also runs 24 foundation models through [foundationforecast](https://github.com/TimeCopilot/foundationforecast) 0.1.26. Their names start with `FF`:

```python
active_models = [
    "FFChronos2",
    "FFChronos2Small",
    "FFChronos3Tiny",
    "FFChronos3Mini",
    "FFChronos3Small",
    "FFChronos3Base",
    "FFChronos3Large",
    "FFTimesFM_2_5_200m",
    "FFTimesFM_3_0",
    "FFTiRex2",
    "FFToto",
    "FFToto2_22m",
    "FFToto2_313m",
    "FFToto2_1B",
    "FFFlowState",
    "FFPatchTSTFM_R2",
    "FFPatchTSTFM_R1",
    "FFTafsutBase",
    "FFT0Beta",
    "FFT0Gamma",
    "FFTimestral_5M",
    "FFTimestral_28M",
    "FFTimestral_123M",
    "FFTimestral_209M",
]
```

Install [requirements-foundationforecast.txt](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/requirements-foundationforecast.txt) or the `foundationforecast` extra instead of `requirements-foundation.txt`, then call `run_forecast` exactly as for the other foundation models. Use a single-node A10G cluster on [DBR 18 for ML](https://docs.databricks.com/aws/en/release-notes/runtime/18ml), or serverless GPU (A10, AI v6 environment) with `serverless=True`. Inference runs on one GPU on the driver, so extra GPUs or worker nodes are not used.

`FFChronos2`, `FFChronos2Small`, the `FFChronos3*` models, `FFTimesFM_3_0`, `FFTiRex2`, `FFT0Beta`, `FFT0Gamma` and the `FFTimestral_*` models use known-future covariates (`dynamic_future_numerical`, `dynamic_future_categorical`), which need values for the whole forecast horizon in `scoring_data`. They ignore `static_features` and `dynamic_historical_*`, and the other `FF` models ignore all covariates, each with a warning. Monthly data must use month-end timestamps. `FFTimesFM_3_0` and `FFPatchTSTFM_R1` have non-commercial licenses, and the `FFTimestral_*` checkpoints use Mistral's Modified MIT license, which requires a commercial license from Mistral for companies above USD 20M monthly revenue. See [mmf_sa/models/README.md](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/models/README.md#foundationforecast) for the full model list, licenses and hyperparameters, and the runnable examples, which forecast M5 (Walmart) sales with price, SNAP and event covariates and compare each covariate model with and without them, for [daily](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/foundationforecast/foundationforecast_daily.ipynb), [weekly](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/foundationforecast/foundationforecast_weekly.ipynb) and [monthly](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/foundationforecast/foundationforecast_monthly.ipynb) data.

## Prediction Intervals

MMF can add prediction intervals (lower and upper bounds at given coverage levels) to the forecasts of the models that produce them. They are disabled by default; enable them with one argument:

```python
run_forecast(
    ...,  # the usual arguments
    prediction_intervals={"enabled": True, "levels": [80, 95]},
)
```

The models with **prediction intervals** are statsforecast `Naive`, `SeasonalNaive`, `AutoArima`, `AutoETS`, `AutoCES`, `AutoTheta` and `AutoTbats`; the Chronos, TimesFM and Moirai models; `SKTimeProphet`; and the FoundationForecast `FF*` models. They return their quantiles in every backtest window and at scoring. The intervals are the models' own bands, and their coverage can differ from their level (on a sample of M5 sales, the 80% bands of AutoETS covered 88% of the actuals, those of SKTimeProphet 86%, those of Chronos-2 79%, and Chronos-Bolt's widest band is its 80% one). Measure it on the backtest before relying on it (see the [notebook](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/prediction_intervals/prediction_intervals.ipynb)). Other models (e.g. CrostonSBA, MLForecast, NeuralForecast) get NULL interval columns, with one warning per model.

**Outputs**

- `evaluation_output` gets a nullable `forecast_quantiles` column, `MAP<STRING, ARRAY<DOUBLE>>`: the native quantiles of each backtest window, keyed by quantile level (`"0.025"`, `"0.1"`, `"0.5"`, `"0.9"`, `"0.975"` for levels 80 and 95), each an array over the horizon aligned with `forecast`. Its rows are unchanged otherwise.
- `scoring_output` gets the interval columns, per `output_format`: `<target>_quantiles`, the same map for the forecast (default); and/or `<target>_lo_<L>` / `<target>_hi_<L>` arrays such as `y_lo_80` and `y_hi_95` (`output_format: lo_hi` or `both`; level 97.5 gives `_97_5`).
- The quantiles of each step are sorted, so they never cross and wider intervals contain narrower ones.
- Both tables are appended with `mergeSchema`, so existing tables gain the new columns.

**Settings** (the block is in [forecasting_conf_daily.yaml](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/forecasting_conf_daily.yaml)):

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turns the intervals on. |
| `levels` | `[80, 95]` | Central interval levels in percent. Or set `quantiles`, e.g. `[0.1, 0.5, 0.9]` (in central pairs). |
| `output_format` | `quantile_map` | `quantile_map`, `lo_hi` or `both`. |

Notes and limitations:

- Some models only have quantiles from 10% to 90% (Chronos-Bolt, TimesFM, and several FoundationForecast models). Levels that need quantiles outside a model's range get NULL bounds, with a warning, rather than a clamped band that would be labeled 95% but cover like an 80% band. Chronos reads its range from the loaded checkpoint, so this is decided at prediction time.
- FoundationForecast only accepts quantile levels with at most 3 decimals: other levels (e.g. the 1.25% of a 97.5% interval) are rounded outward, to 1.2%.
- Moirai's and `FFToto`'s quantiles come from sample paths: with their default `num_samples` (10 and 32) the tails are coarse (a warning is logged under 100 samples), so raise `num_samples` for better bands. `FFToto`'s point forecast, the median of its samples, also changes slightly from run to run.
- `SKTimeProphet` bands come from Prophet's `predict_interval`. Without `mcmc_samples` they leave out the uncertainty of the seasonality, and they come from random draws, so they vary slightly between runs.
- The bands are not clipped: lower bounds can be negative for a non-negative target, even when the point forecast is clipped at 0 (statsforecast).
- Requesting quantiles does not change a model's point forecast, except for `FFToto`, which samples. The Chronos models keep their point forecast (Chronos-Bolt the median of the quantiles it was trained on, Chronos-2 its 0.5 quantile), and interpolate the requested levels between the trained quantiles.

### Calibrated intervals

`calibrate_intervals` turns the models' own bands into calibrated ones, and gives intervals to the models that have none, from the tables `run_forecast` wrote. Run it after the forecast jobs, on CPU compute: it does not use the models.

```python
from mmf_sa import calibrate_intervals

calibrate_intervals(
    spark=spark,
    train_data="cat.sch.uc_train_data",
    evaluation_output="cat.sch.uc_evaluation_output",   # backtest rows with the models' quantiles
    scoring_output="cat.sch.uc_scoring_output",         # forecasts with their quantile maps
    freq="D", settings={"levels": [80, 95], "output_format": "both"},
)
```

- Models with prediction intervals get their bands corrected by conformalized quantile regression (CQR), so that they reach the requested coverage on the backtest. The other models, and the levels a model has no quantiles for (e.g. 95% for Chronos-Bolt), get conformal intervals from their backtest errors.
- The CQR corrections are pooled over all series, per horizon step (one pool, without per-series shrinkage). The conformal intervals pool their scores the same way, and shrink each series' own tail toward that pool. `settings={"pool": "group", "group_col": ...}` pools per group instead (a column of the training data, or `"auto"` for MMF's ABC x XYZ volume and volatility classes). ABC x XYZ is recommended for intermittent sales and demand data: on M5, Car Parts and Online Retail it lowers the coverage gap of the worst-covered series and the interval score, mostly for models without native intervals. Do not use it for rates or prices, where it loses coverage; with `group_col="auto"`, `calibrate_intervals` warns when the target looks like one (negative values, or every value in [0, 1]).
- It writes `<prefix>_scoring_output_intervals` (the calibrated interval columns), `<prefix>_evaluation_output_calibration` (the corrections) and `<prefix>_evaluation_output_interval_metrics` (out-of-sample coverage, miss rates, MSIS and WIS per series and backtest window), with `<prefix>` the evaluation table's name without `_evaluation_output`. The forecast tables are not modified, so recalibrating never reruns the models.
- It calibrates each model's latest run; pass `models` or `run_ids` to choose, and `use_case` when the tables are shared by several use cases. More backtest windows give more accurate per-series intervals: 3 work with the defaults.

The method, the settings and the validation are described in [mmf_sa/README.md](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/mmf_sa/README.md#calibrated-intervals-calibrate_intervals).

## Hierarchical Reconciliation

MMF supports hierarchical reconciliation as an optional post-forecasting step. After generating base forecasts, reconciliation adjusts them so that they are mathematically coherent across all hierarchy levels — meaning forecasts at each level are consistent with those above and below them in the hierarchy (e.g., store-level forecasts sum to the region forecast, which sums to the country forecast).

The multi-level approach in MMF is to run the full pipeline (`run_forecast`) once per hierarchy level. This gives you complete flexibility: each level can use its own training data, exogenous variables, and model selection — a store-level forecast might use promotion flags and local pricing, while a region-level forecast uses regional campaign data. Crucially, all levels can run in parallel, so the total compute time is bounded by the slowest level rather than the sum of all levels. Skill 6 then reconciles all outputs into a single coherent set of forecasts across the full hierarchy.

### How to use it

1. Provide training data for each hierarchy level — including the appropriate exogenous variables for each level — and a membership table as a Delta table describing the parent–child relationships across all series (see Skill 6 for the required schema).
2. Run Skills 1–5 once per level to produce `best_models` and `evaluation_output` tables. These runs are independent and can be parallelized.
3. Run Skill 6 to reconcile all levels.



### Workflow

```
Skills 1–5  (Level: Store)   →  store_best_models   + store_evaluation_output   ─┐
Skills 1–5  (Level: Region)  →  region_best_models  + region_evaluation_output  ─┤ (run in parallel)
Skills 1–5  (Level: Country) →  country_best_models + country_evaluation_output ─┘
                                          +
                               membership_table (user-provided Delta table)
                                          ↓
                                       Skill 6
                              (run_reconciliation_multilevel)
                                          ↓
                               reconciliation_output
```



### Membership table

The membership table is an adjacency list provided by the user as a Delta table:


| Column             | Type              | Description                                                        |
| ------------------ | ----------------- | ------------------------------------------------------------------ |
| `unique_id`        | string            | Series identifier — must match exactly the IDs in the level tables |
| `level_name`       | string            | Level this series belongs to (e.g. `store`, `region`, `country`)   |
| `parent_unique_id` | string (nullable) | Parent series ID; `NULL` only for the single root                  |




### Installation

Hierarchical reconciliation requires the `[hierarchical]` extra:

```bash
pip install mmf_sa[hierarchical]
```



### API

```python
from mmf_sa import run_reconciliation_multilevel

run_reconciliation_multilevel(
    spark=spark,
    levels=[
        {"name": "store",   "best_models_table": "catalog.schema.store_best_models",   "evaluation_table": "catalog.schema.store_evaluation_output"},
        {"name": "region",  "best_models_table": "catalog.schema.region_best_models",  "evaluation_table": "catalog.schema.region_evaluation_output"},
        {"name": "country", "best_models_table": "catalog.schema.country_best_models", "evaluation_table": "catalog.schema.country_evaluation_output"},
    ],
    hierarchy_table="catalog.schema.membership_table",
    reconciliation_output="catalog.schema.reconciliation_output",
    freq="D",                    # H | D | W | M
    method="MinTrace",           # MinTrace | BottomUp | TopDown | MiddleOut | ERM
    mintrace_method="mint_shrink",  # only for MinTrace: mint_shrink (default) | wls_struct | wls_var | mint_cov
    middle_level=None,           # required when method="MiddleOut" — e.g. "region"
)
```

The output table has columns: `unique_id`, `ds`, `y_base` (original forecast), `y_reconciled` (coherent forecast), `hierarchy_level`, `reconciliation_method`.

> **Note:** Reconciliation requires classic compute (Single Node, DBR ML). `toArrow()` and scipy sparse are not supported on Spark Connect / serverless. See Skill 6 for the cluster configuration.



## [Vector Lab](https://www.youtube.com/@VectorLab) - Many Model Forecasting

[![Vector Lab — Many Model Forecasting](https://img.youtube.com/vi/wYeuPxtap-8/0.jpg)](https://www.youtube.com/watch?v=wYeuPxtap-8)

## Authors

[ryuta.yoshimatsu@databricks.com](mailto:ryuta.yoshimatsu@databricks.com), [lucas.bruand@databricks.com](mailto:lucas.bruand@databricks.com), [lourdes.martinez@databricks.com](mailto:lourdes.martinez@databricks.com), [rohan.parikh@databricks.com](mailto:rohan.parikh@databricks.com), [isidora.stojanac@databricks.com](mailto:isidora.stojanac@databricks.com), [gidion.bijl@databricks.com](mailto:gidion.bijl@databricks.com)

## Project support

Please note the code in this project is provided for your exploration only, and are not formally supported by Databricks with Service Level Agreements (SLAs). They are provided AS-IS and we do not make any guarantees of any kind. Please do not submit a support ticket relating to any issues arising from the use of these projects. The source in this project is provided subject to the Databricks License. All included or referenced third party libraries are subject to the licenses set forth below.

Any issues discovered through the use of this project should be filed as GitHub Issues on the Repo. They will be reviewed as time permits, but there are no formal SLAs for support.


| library              | description                                                                                        | license      | source                                                                                                         |
| -------------------- | -------------------------------------------------------------------------------------------------- | ------------ | -------------------------------------------------------------------------------------------------------------- |
| omegaconf            | A flexible configuration library                                                                   | BSD          | [https://pypi.org/project/omegaconf/](https://pypi.org/project/omegaconf/)                                     |
| datasetsforecast     | Datasets for Time series forecasting                                                               | MIT          | [https://pypi.org/project/datasetsforecast/](https://pypi.org/project/datasetsforecast/)                       |
| statsforecast        | Time series forecasting suite using statistical models                                             | Apache 2.0   | [https://pypi.org/project/statsforecast/](https://pypi.org/project/statsforecast/)                             |
| mlforecast           | Time series forecasting suite using machine learning models                                        | Apache 2.0   | [https://pypi.org/project/mlforecast/](https://pypi.org/project/mlforecast/)                                   |
| neuralforecast       | Time series forecasting suite using deep learning models                                           | Apache 2.0   | [https://pypi.org/project/neuralforecast/](https://pypi.org/project/neuralforecast/)                           |
| sktime               | A unified framework for machine learning with time series                                          | BSD 3-Clause | [https://pypi.org/project/sktime/](https://pypi.org/project/sktime/)                                           |
| Chronos              | Pretrained (Language) Models for Probabilistic Time Series Forecasting                             | Apache 2.0   | [https://github.com/amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting) |
| Moirai               | Unified Training of Universal Time Series Forecasting Transformers                                 | Apache 2.0   | [https://github.com/SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts)               |
| TimesFM              | A pretrained time-series foundation model developed by Google Research for time-series forecasting | Apache 2.0   | [https://github.com/google-research/timesfm](https://github.com/google-research/timesfm)                       |
| foundationforecast   | Foundation time series forecasting models (TimeCopilot)                                            | Apache 2.0   | [https://github.com/TimeCopilot/foundationforecast](https://github.com/TimeCopilot/foundationforecast)                   |
| granite-tsfm         | IBM time series foundation model utilities (FlowState, PatchTST-FM)                                | Apache 2.0   | [https://pypi.org/project/granite-tsfm/](https://pypi.org/project/granite-tsfm/)                               |
| tfc-t0               | T0 time series foundation model from The Forecasting Company                                       | Apache 2.0   | [https://github.com/theforecastingcompany/tfc-t0](https://github.com/theforecastingcompany/tfc-t0)             |
| timecopilot-timestral | Inference code for Mistral's Timestral time series foundation models                              | Apache 2.0   | [https://github.com/TimeCopilot/timestral](https://github.com/TimeCopilot/timestral)                           |
| hierarchicalforecast | Hierarchical forecast reconciliation methods                                                       | Apache 2.0   | [https://pypi.org/project/hierarchicalforecast/](https://pypi.org/project/hierarchicalforecast/)               |
| polars               | Fast multi-threaded DataFrame library                                                              | MIT          | [https://pypi.org/project/polars/](https://pypi.org/project/polars/)                                           |


