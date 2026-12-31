import os
import functools
import logging
import pathlib
import posixpath
from datetime import datetime
import uuid
import yaml
from typing import Dict, Any, Tuple, Union
import pandas as pd
import numpy as np
import cloudpickle
import mlflow
from mlflow.entities import Metric
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf
from omegaconf.basecontainer import BaseContainer
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DateType,
    DoubleType,
    TimestampType,
    BinaryType,
    ArrayType,
    IntegerType,
    LongType,
)
from pyspark.sql.functions import lit, col, posexplode, to_date, countDistinct
from mmf_sa.models.abstract_model import ForecastingRegressor, collect_sorted, warn_once
from mmf_sa.models import ModelRegistry
from mmf_sa.data_quality_checks import DataQualityChecks
from mmf_sa.intervals.config import interval_levels, requested_quantiles, resolve_prediction_intervals_conf
from mmf_sa.intervals.quantiles import quantile_columns, quantile_maps
from mmf_sa.intervals.scoring import QUANTILE_MAP_TYPE, QUANTILES_FIELD, add_interval_columns
from mmf_sa.exceptions import (
    ConfigurationError,
    ExperimentError,
    ModelError,
    EvaluationError,
    ScoringError,
    ModelRegistryError,
    SparkError,
    DataError,
    UnsupportedFrequencyError
)
_logger = logging.getLogger(__name__)
os.environ['NIXTLA_ID_AS_COL'] = '1'
mlflow.set_registry_uri("databricks-uc")


def ensure_workspace_parent_dir(path: str) -> None:
    """
    Creates the workspace folder that will hold an MLflow experiment, e.g. /Users/me/mmf for /Users/me/mmf/exp.
    Uses the Workspace API (databricks-sdk, a dependency of mlflow), which works on classic and serverless compute;
    os.makedirs on /Workspace does not create workspace folders on serverless. Falls back to os.makedirs.
    """
    parent = posixpath.dirname(path[len("/Workspace"):] if path.startswith("/Workspace/") else path)
    if parent in ("", "/"):
        return
    try:
        from databricks.sdk import WorkspaceClient
        WorkspaceClient().workspace.mkdirs(parent)
        return
    except Exception as err:
        _logger.debug(f"Could not create {parent} with the Workspace API ({err}); trying /Workspace{parent}.")
    try:
        os.makedirs(f"/Workspace{parent}", exist_ok=True)
    except OSError as err:
        _logger.warning(f"Could not create the experiment folder {parent} ({err}); mlflow.set_experiment may fail "
                        "if it does not exist.")


class Forecaster:
    def __init__(
        self,
        conf: Union[str, Dict[str, Any]],
        data_conf: Dict[str, Any],
        spark: SparkSession,
        experiment_id: str = None,
        run_id: str = None,
    ):
        if isinstance(conf, BaseContainer):
            self.conf = conf
        elif isinstance(conf, dict):
            self.conf = OmegaConf.create(conf)
        elif isinstance(conf, str):
            _yaml_conf = yaml.safe_load(pathlib.Path(conf).read_text())
            self.conf = OmegaConf.create(_yaml_conf)
        else:
            raise ConfigurationError("No configuration provided!")
        if run_id:
            self.run_id = run_id
        else:
            self.run_id = str(uuid.uuid4())
        self.data_conf = data_conf
        self.conf["prediction_intervals"] = resolve_prediction_intervals_conf(
            self.conf.get("prediction_intervals"))
        self.model_registry = ModelRegistry(self.conf)
        self.spark = spark
        self.serverless = bool(self.conf.get("serverless", False))
        self.register_models = bool(self.conf.get("register_models", True))
        self.log_training_curves = bool(self.conf.get("log_training_curves", True))
        # URIs of the final models logged by this Forecaster's evaluation, by model name; scoring loads these.
        self.logged_model_uris = {}
        if experiment_id:
            self.experiment_id = experiment_id
        elif self.conf.get("experiment_path"):
            self.experiment_id = self.set_mlflow_experiment()
        else:
            raise ExperimentError(
                "Set 'experiment_path' parameter in the configuration file!"
            )
        if self.conf["freq"] == "H":
            self.backtest_offset = pd.DateOffset(hours=self.conf["backtest_length"])
        elif self.conf["freq"] == "D":
            self.backtest_offset = pd.DateOffset(days=self.conf["backtest_length"])
        elif self.conf["freq"] == "W":
            self.backtest_offset = pd.DateOffset(weeks=self.conf["backtest_length"])
        elif self.conf["freq"] == "M":
            self.backtest_offset = pd.DateOffset(months=self.conf["backtest_length"])
        else:
            self.backtest_offset =  None
        self.run_date = datetime.now()

    def set_mlflow_experiment(self):
        """
        Sets the MLflow experiment using the provided experiment path and returns the experiment id.
        Parameters: self (Forecaster): A Forecaster object.
        Returns: experiment_id (str): A string specifying the experiment id.
        """
        ensure_workspace_parent_dir(self.conf["experiment_path"])
        mlflow.set_experiment(self.conf["experiment_path"])
        experiment_id = (
            MlflowClient()
            .get_experiment_by_name(self.conf["experiment_path"])
            .experiment_id
        )
        return experiment_id

    def resolve_source(self, key: str) -> DataFrame:
        """
        Resolve a data source using the provided key and return Spark DataFrame.
        Parameters: self (Forecaster): A Forecaster object. key (str): A string specifying the key.
        Returns: DataFrame: A Spark DataFrame object.
        """
        # A source is a DataFrame in data_conf, or a table name in conf; the two kinds can be mixed
        # (e.g. train_data as a DataFrame and scoring_data as a table).
        df_val = (self.data_conf or {}).get(key)
        if isinstance(df_val, pd.DataFrame):
            return self.spark.createDataFrame(df_val)
        if isinstance(df_val, DataFrame):
            return df_val
        return self.spark.read.table(self.conf[key])

    def data_source(self, key: str):
        """The DataFrame (data_conf) or table name (conf) given for a data source, or None."""
        value = (self.data_conf or {}).get(key)
        return value if value is not None else self.conf.get(key)

    def has_separate_scoring_data(self) -> bool:
        """Whether scoring_data is given and is not the training data itself (same table or same DataFrame)."""
        scoring, train = self.data_source("scoring_data"), self.data_source("train_data")
        if scoring is None:
            return False
        if isinstance(scoring, str) and isinstance(train, str):
            return scoring != train
        if scoring is train:
            return False
        if isinstance(scoring, DataFrame) and isinstance(train, DataFrame):
            return not scoring.sameSemantics(train)
        if isinstance(scoring, pd.DataFrame) and isinstance(train, pd.DataFrame):
            return not scoring.equals(train)
        return True

    def prepare_data_for_global_model(self, mode: str = None):
        """
        Prepares data for a global model by resolving the training data source, performing data quality checks,
        optionally merging scoring data, and converting the DataFrame to a pandas DataFrame.
        Parameters:
            self (Forecaster): A Forecaster object.
            mode (str, optional): A string specifying the mode. Default is None.
        Returns:
            src_df (pd.DataFrame): A pandas DataFrame.
            removed (List[str]): A list of strings specifying the removed groups.
        """
        src_df = self.resolve_source("train_data")
        src_df, removed = DataQualityChecks(src_df, self.conf, self.spark).run()

        # This block runs when preparing data for scoring
        if (mode == "scoring") and self.has_separate_scoring_data():
            score_df = self.resolve_source("scoring_data")
            score_df = score_df.where(~col(self.conf["group_id"]).isin(removed))
            src_df = src_df.unionByName(score_df, allowMissingColumns=True)

        src_df = src_df.toPandas()
        return src_df, removed

    def split_df_train_val(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Splits df into train and validation data, based on backtest months and prediction length.
        Data before backtest will be "train", and data after the backtest (at most prediction length days) will be "val".
        Parameters:
            self (Forecaster): A Forecaster object.
            df (pd.DataFrame): A pandas DataFrame.
        Returns:
            train_df (pd.DataFrame): A pandas DataFrame.
            val_df (pd.DataFrame): A pandas DataFrame.
        """
        # Train with data before the backtest months in conf
        train_df = df[
            df[self.conf["date_col"]]
            <= df[self.conf["date_col"]].max() - self.backtest_offset
        ]
        # Validate with data after the backtest months cutoff...
        val_df = df[
            df[self.conf["date_col"]]
            > df[self.conf["date_col"]].max() - self.backtest_offset
        ]
        return train_df, val_df

    def evaluate_score(
            self, evaluate: bool = True, score: bool = True) -> str:
        """
        Evaluates and scores the models using the provided configuration.
        Parameters:
            self (Forecaster): A Forecaster object.
            evaluate (bool, optional): A boolean specifying whether to evaluate the models. Default is True.
            score (bool, optional): A boolean specifying whether to score the models. Default is True.
        Returns: run_id (str): A string specifying the run id.
        """
        print("Run quality checks")
        src_df = self.resolve_source("train_data")
        clean_df, removed = DataQualityChecks(src_df, self.conf, self.spark).run(verbose=True)
        print("Finished quality checks")
        print("Starting evaluate_score")
        failed_models = set()
        if evaluate:
            failed_models = self.evaluate_models()
        if score:
            self.score_models(failed_models)
        print("Finished evaluate_score")
        return self.run_id

    @property
    def intervals_enabled(self) -> bool:
        return bool(self.conf.prediction_intervals.enabled)

    def native_quantiles(self, model_conf) -> list:
        """
        Quantile levels a model must return (native intervals), or None when intervals are disabled or the model
        has none; such a model gets NULL interval columns, which is logged once.
        """
        if not self.intervals_enabled:
            return None
        if not model_conf.get("native_intervals", False):
            warn_once(f"no_native_intervals:{model_conf['name']}",
                      f"{model_conf['name']} has no native prediction intervals; its interval columns are NULL.")
            return None
        return requested_quantiles(self.conf.prediction_intervals)

    def get_model_with_native_quantiles(self, model_conf) -> ForecastingRegressor:
        """Instantiates a model for evaluation or scoring, passing it native_quantiles when it must return them."""
        quantiles = self.native_quantiles(model_conf)
        override = OmegaConf.create({"native_quantiles": quantiles}) if quantiles else None
        return self.model_registry.get_model(model_conf["name"], override_conf=override)

    def evaluation_quantile_fields(self) -> list:
        """The forecast_quantiles field of evaluation rows, present only when intervals are enabled."""
        return [StructField(QUANTILES_FIELD, QUANTILE_MAP_TYPE)] if self.intervals_enabled else []

    def registered_model_name(self, model_conf) -> str:
        """The UC name a model is registered under, or None when register_models is False."""
        if not self.register_models:
            return None
        return f"{self.conf['model_output']}.{model_conf['name']}_{self.conf['use_case_name']}"

    def logged_model_tags(self, model_conf, role: str) -> dict:
        """Tags of a logged model. role is "final" (used for scoring) or "backtest" (produced the backtest metrics)."""
        return {
            "mmf_model_name": model_conf["name"],
            "mmf_use_case": str(self.conf.get("use_case_name", "")),
            "mmf_run_id": self.run_id,
            "mmf_model_role": role,
        }

    def evaluation_writer(self, sdf: DataFrame):
        """Append writer for evaluation_output. With intervals enabled, existing tables gain forecast_quantiles."""
        writer = sdf.write.mode("append")
        if self.intervals_enabled:
            writer = writer.option("mergeSchema", "true")
        return writer

    def evaluate_models(self) -> set:
        """
        Trains and evaluates all models from the active models list.
        Parameters: self (Forecaster): A Forecaster object.
        Returns: failed_models (set): A set of model names that failed evaluation.
            Only global and foundation models are tracked because they register
            to the model registry during evaluation; scoring would fail if the
            registered model does not exist.
        """
        print("Starting evaluate_models")
        failed_models = set()
        for model_name in self.model_registry.get_active_model_keys():
            print(f"Started evaluating {model_name}")
            try:
                model_conf = self.model_registry.get_model_conf(model_name)
                if model_conf["model_type"] == "local":
                    self.evaluate_local_model(model_conf)
                elif model_conf["model_type"] == "global":
                    self.evaluate_global_model(model_conf)
                elif model_conf["model_type"] == "foundation":
                    self.evaluate_foundation_model(model_conf)
            except (ModelError, EvaluationError, DataError, ConfigurationError) as err:
                _logger.error(
                    f"Error has occurred while evaluating model {model_name}: {repr(err)}",
                    exc_info=err,
                )
                if model_conf["model_type"] in ("global", "foundation"):
                    failed_models.add(model_name)
            except Exception as err:
                _logger.error(
                    f"Unexpected error while evaluating model {model_name}: {repr(err)}",
                    exc_info=err,
                )
                if model_conf["model_type"] in ("global", "foundation"):
                    failed_models.add(model_name)
            print(f"Finished evaluating {model_name}")
        print("Finished evaluate_models")
        return failed_models

    def evaluate_local_model(self, model_conf):
        """
        Evaluates a local model using the provided model configuration. It applies the Pandas UDF to the training data.
        It then logs the aggregated metrics and a few tags to MLflow.
        Parameters:
            self (Forecaster): A Forecaster object.
            model_conf (dict): A dictionary specifying the model configuration.
        """
        with mlflow.start_run(experiment_id=self.experiment_id):
            src_df = self.resolve_source("train_data")
            src_df, removed = DataQualityChecks(src_df, self.conf, self.spark).run()

            # Specifying the output schema for Pandas UDF
            output_schema = StructType(
                [
                    StructField(
                        self.conf["group_id"], src_df.schema[self.conf["group_id"]].dataType
                    ),
                    StructField("backtest_window_start_date", TimestampType()),
                    StructField("metric_name", StringType()),
                    StructField("metric_value", DoubleType()),
                    StructField("forecast", ArrayType(DoubleType())),
                    StructField("actual", ArrayType(DoubleType())),
                    StructField("model_pickle", BinaryType()),
                ]
                + self.evaluation_quantile_fields()
            )

            model = self.get_model_with_native_quantiles(model_conf)

            # Use Pandas UDF to forecast individual group
            evaluate_one_local_model_fn = functools.partial(
                Forecaster.evaluate_one_local_model, model=model,
                with_quantiles=self.intervals_enabled,
            )

            res_sdf = (
                src_df.groupby(self.conf["group_id"])
                .applyInPandas(evaluate_one_local_model_fn, schema=output_schema)
            )
        
            evaluation_output = self.conf.get("evaluation_output")
            if evaluation_output is not None:
                self.evaluation_writer(
                    res_sdf.withColumn(self.conf["group_id"], col(self.conf["group_id"]).cast(StringType()))
                    .withColumn("run_id", lit(self.run_id))
                    .withColumn("run_date", lit(self.run_date))
                    .withColumn("model", lit(model_conf["name"]))
                    .withColumn("use_case", lit(self.conf["use_case_name"]))
                    .withColumn("model_uri", lit(""))
                ).saveAsTable(evaluation_output)

                # A second action on res_sdf would repeat every fit. Read only this
                # append: a new Forecaster can reuse a run_id but has its own run_date.
                res_sdf = self.spark.table(evaluation_output).where(
                    (col("run_id") == self.run_id)
                    & (col("run_date") == lit(self.run_date))
                    & (col("model") == model_conf["name"])
                    & col("use_case").eqNullSafe(self.conf["use_case_name"])
                ).select("metric_name", "metric_value")

            # Compute aggregated metrics
            res_df = (
                res_sdf.groupby(["metric_name"])
                .mean("metric_value")
                .withColumnRenamed("avg(metric_value)", "metric_value")
                .toPandas()
            )
            # Print out aggregated metrics
            print(res_df)

            # Log aggregated metrics to MLflow
            for rec in res_df.values:
                metric_name, metric_value = rec
                mlflow.log_metric(metric_name, metric_value)
                mlflow.set_tag("model_name", model_conf["name"])
                mlflow.set_tag("run_id", self.run_id)

    @staticmethod
    def evaluate_one_local_model(
        pdf: pd.DataFrame, model: ForecastingRegressor, with_quantiles: bool = False
    ) -> pd.DataFrame:
        """
        A static method that evaluates a single local model using the provided pandas DataFrame and model.
        If the evaluation for a single group fails, it returns an empty DataFrame without failing the entire process.
        Parameters:
            pdf (pd.DataFrame): A pandas DataFrame.
            model (ForecastingRegressor): A ForecastingRegressor object.
            with_quantiles (bool): Whether to return the forecast_quantiles column (prediction intervals enabled).
        Returns: metrics_df (pd.DataFrame): A pandas DataFrame.
        """
        pdf[model.params["date_col"]] = pd.to_datetime(pdf[model.params["date_col"]])
        pdf.sort_values(by=model.params["date_col"], inplace=True)
        if model.params["freq"] == "H":
            backtest_offset = pd.DateOffset(hours=model.params["backtest_length"])
        elif model.params["freq"] == "D":
            backtest_offset = pd.DateOffset(days=model.params["backtest_length"])
        elif model.params["freq"] == "W":
            backtest_offset = pd.DateOffset(weeks=model.params["backtest_length"])
        elif model.params["freq"] == "M":
            backtest_offset = pd.DateOffset(months=model.params["backtest_length"])
        else:
            backtest_offset = None
        split_date = pdf[model.params["date_col"]].max() - backtest_offset
        group_id = pdf[model.params["group_id"]].iloc[0]
        empty_result = pd.DataFrame(
            columns=[
                model.params["group_id"],
                "backtest_window_start_date",
                "metric_name",
                "metric_value",
                "forecast",
                "actual",
                "model_pickle",
            ] + (["forecast_quantiles"] if with_quantiles else [])
        )
        try:
            pdf = pdf.fillna(0)
            pdf[model.params["target"]] = pdf[model.params["target"]].clip(0)
            metrics_df = model.backtest(pdf, start=split_date, group_id=group_id)
            if not with_quantiles:
                metrics_df = metrics_df.drop(columns="forecast_quantiles")
            return metrics_df
        except (ModelError, EvaluationError, DataError) as err:
            _logger.error(
                f"Error evaluating group {group_id} using model {repr(model)}: {err}",
                exc_info=err,
                stack_info=True,
            )
            return empty_result
        except Exception as err:
            _logger.error(
                f"Unexpected error evaluating group {group_id} using model {repr(model)}: {err}",
                exc_info=err,
                stack_info=True,
            )
            return empty_result

    def fit_global_model(self, model: ForecastingRegressor, df: pd.DataFrame, val_df: pd.DataFrame = None):
        """
        Trains a global model on df. With log_training_curves, a model that supports it also records its loss curves;
        with val_df (data after df, which the model does not train on), the loss on val_df too.
        """
        if self.log_training_curves and getattr(model, "training_curves_supported", False):
            model.fit(df, record_curves=True, val_df=val_df)
        else:
            model.fit(df)

    def log_loss_curves(self, model: ForecastingRegressor, role: str, run_id: str, model_id: str):
        """
        Logs the loss curves the model recorded in its last fit as metrics of the run, linked to its logged model:
        <role>/train_loss and <role>/val_loss, one value per training step (boosting round for LightGBM).
        role is "final" or "backtest", as in logged_model_tags.
        """
        curves = getattr(model, "training_curves", None)
        if not curves:
            return
        timestamp = int(datetime.now().timestamp() * 1000)
        metrics = [
            Metric(key=f"{role}/{name}", value=value, timestamp=timestamp, step=step, model_id=model_id)
            for name, points in curves.items() for step, value in points
        ]
        try:
            MlflowClient().log_batch(run_id, metrics=metrics)
        except Exception as err:
            # The curves are a diagnostic: failing to log them must not fail the evaluation.
            _logger.warning(f"Could not log the {role} loss curves of {model.params.get('name')}: {err}")

    def evaluate_global_model(self, model_conf):
        """
        Evaluate a global model using the provided model configuration. Trains and registers the model.
        Parameters:
            self (Forecaster): A Forecaster object.
            model_conf (dict): A dictionary specifying the model configuration.
        """
        mlflow.autolog(disable=True)
        with mlflow.start_run(experiment_id=self.experiment_id) as run:
            model_name = model_conf["name"]
            hist_df, removed = self.prepare_data_for_global_model("evaluating")
            train_df, val_df = self.split_df_train_val(hist_df)

            # First, we train the model on the entire history (train_df, val_df).
            # Then, we log this model as our final model, and register it in Unity Catalog if register_models is set.
            final_model = self.model_registry.get_model(model_name)
            self.fit_global_model(final_model, pd.concat([train_df, val_df]))
            input_example = train_df[train_df[self.conf['group_id']] == train_df[self.conf['group_id']] \
                        .unique()[0]].sort_values(by=[self.conf['date_col']])
            model_info = final_model.register(
                model=final_model,
                registered_model_name=self.registered_model_name(model_conf),
                input_example=input_example,
                tags=self.logged_model_tags(model_conf, "final"),
            )
            self.log_loss_curves(final_model, "final", run.info.run_id, model_info.model_id)
            # Next, we train the model only with train_df, log it as the backtest model and run detailed backtesting.
            # The backtest region (val_df) is its validation data for the loss curves: it does not train on it.
            model = self.model_registry.get_model(model_name)
            self.fit_global_model(model, pd.concat([train_df]), val_df=val_df)
            backtest_model_info = model.register(
                model=model,
                registered_model_name=None,
                input_example=input_example,
                name="backtest_model",
                tags=self.logged_model_tags(model_conf, "backtest"),
                log_params=False,  # the final model, logged to the same run, already logged them
            )
            self.log_loss_curves(model, "backtest", run.info.run_id, backtest_model_info.model_id)
            mlflow.set_logged_model_tags(
                model_info.model_id, {"mmf_backtest_model_id": backtest_model_info.model_id})
            mlflow.set_logged_model_tags(
                backtest_model_info.model_id, {"mmf_final_model_id": model_info.model_id})
            # The evaluation rows point to the backtest model, which produced them; scoring uses the final model.
            metrics = self.backtest_global_model(
                model=model,
                train_df=train_df,
                val_df=val_df,
                model_uri=backtest_model_info.model_uri,
                write=True,
                model_id=backtest_model_info.model_id,
            )
            self.logged_model_uris[model_name] = model_info.model_uri
            mlflow.set_tag("run_id", self.run_id)
            mlflow.set_tag("model_name", model.params["name"])

    def backtest_global_model(
        self,
        model: ForecastingRegressor,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        model_uri: str,
        write: bool = True,
        serverless_predict: bool = False,
        model_id: str = None,
    ):
        """
        Performs detailed backtesting of a global model using the provided model, training DataFrame,
        validation DataFrame, model URI, and write parameter.
        Parameters:
            self (Forecaster): A Forecaster object.
            model (ForecastingRegressor): A ForecastingRegressor object.
            train_df (pd.DataFrame): A pandas DataFrame.
            val_df (pd.DataFrame): A pandas DataFrame.
            model_uri (str): A string specifying the model URI.
            write (bool, optional): A boolean specifying whether to write the results to a table. Default is True.
            serverless_predict (bool, optional): When True, dispatch model.backtest with spark=None so the
                model's driver-only predict path is used. There is no multi-GPU data parallelism across Spark workers. 
                Required on serverless GPU compute, where Pandas UDF workers are CPU-only. Default is False.
            model_id (str, optional): The MLflow logged model the metrics are also logged to. Default is None.
        Returns: metric_value (float): A float specifying the mean metric value.
        """
        model_spark = None if serverless_predict else self.spark
        res_pdf = (
            model.backtest(
                pd.concat([train_df, val_df]),
                start=train_df[self.conf["date_col"]].max(),
                spark=model_spark,
                # backtest_retrain=self.conf["backtest_retrain"],
            ))
        group_id_dtype = IntegerType() \
            if train_df[self.conf["group_id"]].dtype == 'int' else StringType()

        schema = StructType(
            [
                StructField(self.conf["group_id"], group_id_dtype),
                StructField("backtest_window_start_date", TimestampType()),
                StructField("metric_name", StringType()),
                StructField("metric_value", DoubleType()),
                StructField("forecast", ArrayType(DoubleType())),
                StructField("actual", ArrayType(DoubleType())),
                StructField("model_pickle", BinaryType()),
            ]
            + self.evaluation_quantile_fields()
        )
        # Covert to Python-native types before converting to pyspark dataframe
        res_pdf['forecast'] = res_pdf['forecast'].apply(lambda x: [float(i) for i in x])
        res_pdf['actual'] = res_pdf['actual'].apply(lambda x: [float(i) for i in x])
        if self.intervals_enabled:
            res_pdf['forecast_quantiles'] = res_pdf['forecast_quantiles'].apply(
                lambda m: None if m is None else {k: [float(i) for i in v] for k, v in m.items()})
        else:
            res_pdf = res_pdf.drop(columns="forecast_quantiles")
        res_sdf = self.spark.createDataFrame(res_pdf, schema)
        # Write evaluation results to a delta table
        if write:
            if self.conf.get("evaluation_output", None):
                self.evaluation_writer(
                    res_sdf.withColumn(self.conf["group_id"], col(self.conf["group_id"]).cast(StringType()))
                    .withColumn("run_id", lit(self.run_id))
                    .withColumn("run_date", lit(self.run_date))
                    .withColumn("model", lit(model.params.name))
                    .withColumn("use_case", lit(self.conf["use_case_name"]))
                    .withColumn("model_uri", lit(model_uri))
                ).saveAsTable(self.conf.get("evaluation_output"))
        # Compute aggregated metrics
        res_df = (
            res_sdf.groupby(["metric_name"])
            .mean("metric_value")
            .withColumnRenamed("avg(metric_value)", "metric_value")
            .toPandas()
        )
        metric_name = None
        metric_value = None

        # Log metrics to MLFlow
        for rec in res_df.values:
            metric_name, metric_value = rec
            if write:
                mlflow.log_metric(metric_name, metric_value, model_id=model_id)
                print(res_df)
        return metric_value

    def evaluate_foundation_model(self, model_conf):
        """
        Evaluates a foundation model using the provided model configuration. Registers the model.
        Parameters:
            self (Forecaster): A Forecaster object.
            model_conf (dict): A dictionary specifying the model configuration.
        """
        if self.serverless and model_conf.get("framework") == "Moirai":
            raise ModelError(
                "Moirai does not support serverless=True because it has no driver-only "
                "single-GPU predict path. Use Chronos, TimesFM or FoundationForecast models on serverless GPU, "
                "or run Moirai on a classic GPU cluster."
            )
        with mlflow.start_run(experiment_id=self.experiment_id) as run:
            model = self.get_model_with_native_quantiles(model_conf)
            hist_df, removed = self.prepare_data_for_global_model("evaluating")  # Reuse the same as global
            train_df, val_df = self.split_df_train_val(hist_df)
            input_example = train_df[train_df[self.conf['group_id']] == train_df[self.conf['group_id']] \
                .unique()[0]].sort_values(by=[self.conf['date_col']])
            registered_model_name = self.registered_model_name(model_conf)
            tags = self.logged_model_tags(model_conf, "final")
            if model_conf["framework"] == "FoundationForecast":
                model_info = model.register(
                    registered_model_name=registered_model_name, input_example=input_example, tags=tags)
            elif model_conf["framework"] in ["Chronos", "Moirai", "TimesFM"]:
                model_info = model.register(registered_model_name=registered_model_name, tags=tags)
            else:
                raise ModelError(f"Unsupported foundation framework: {model_conf['framework']}")
            model_uri = model_info.model_uri
            self.backtest_global_model(  # Reuse the same as global
                model=model,
                train_df=train_df,
                val_df=val_df,
                model_uri=model_uri,
                write=True,
                serverless_predict=self.serverless,
                model_id=model_info.model_id,
            )  # with write=True, it logs the backtest metrics to the logged model
            self.logged_model_uris[model_conf["name"]] = model_uri
            mlflow.set_tag("model_name", model.params["name"])
            mlflow.set_tag("run_id", self.run_id)
            mlflow.log_params(model.get_params())

    def score_models(self, failed_models: set = None):
        """
        Scores the models using the provided model configuration.
        Models whose evaluation failed are skipped to avoid "resource does not
        exist" errors when retrieving from the model registry.
        Parameters:
            self (Forecaster): A Forecaster object.
            failed_models (set, optional): Model names that failed evaluation and
                should be skipped during scoring. Default is None.
        """
        print("Starting run_scoring")
        if failed_models is None:
            failed_models = set()
        for model_name in self.model_registry.get_active_model_keys():
            if model_name in failed_models:
                _logger.warning(f"Skipping scoring for {model_name}: evaluation failed")
                print(f"Skipping scoring for {model_name}: evaluation failed")
                continue
            model_conf = self.model_registry.get_model_conf(model_name)
            print(f"Started scoring with {model_name}")
            if model_conf["model_type"] == "global":
                self.score_global_model(model_conf)
            elif model_conf["model_type"] == "local":
                self.score_local_model(model_conf)
            elif model_conf["model_type"] == "foundation":
                self.score_foundation_model(model_conf)
            print(f"Finished scoring with {model_name}")
        print("Finished run_scoring")

    def score_local_model(self, model_conf):
        """
        Scores a local model using the provided model configuration and writes the results to a delta table.
        Parameters:
            self (Forecaster): A Forecaster object.
            model_conf (dict): A dictionary specifying the model configuration.
        """
        src_df = self.resolve_source("train_data")
        src_df, removed = DataQualityChecks(src_df, self.conf, self.spark).run()
        # Check if external regressors are provided and if the framework is statsforecast.
        # External regressors are supported only with statsforecast models.
        if self.has_separate_scoring_data() and (model_conf["framework"] == "StatsForecast"):
            score_df = self.resolve_source("scoring_data")
            score_df = score_df.where(~col(self.conf["group_id"]).isin(removed))
            src_df = src_df.unionByName(score_df, allowMissingColumns=True)

        # Specify output schema for Pandas UDF
        output_schema = StructType(
            [
                StructField(
                    self.conf["group_id"], src_df.schema[self.conf["group_id"]].dataType
                ),
                StructField(self.conf["date_col"], ArrayType(TimestampType())),
                StructField(self.conf["target"], ArrayType(DoubleType())),
                StructField("model_pickle", BinaryType()),
            ]
            + self.evaluation_quantile_fields()
        )
        model = self.get_model_with_native_quantiles(model_conf)

        # Use Pandas UDF to distribute scoring
        score_one_local_model_fn = functools.partial(
            Forecaster.score_one_local_model, model=model, with_quantiles=self.intervals_enabled)
        res_sdf = (
            src_df.groupby(self.conf["group_id"])
            .applyInPandas(score_one_local_model_fn, schema=output_schema)
        )

        # Write the results to a delta table
        self.write_scoring_output(
            res_sdf.withColumn(self.conf["group_id"], col(self.conf["group_id"]).cast(StringType()))
            .withColumn("run_id", lit(self.run_id))
            .withColumn("run_date", lit(self.run_date))
            .withColumn("use_case", lit(self.conf["use_case_name"]))
            .withColumn("model", lit(model_conf["name"]))
            .withColumn("model_uri", lit(""))
        )

    @staticmethod
    def score_one_local_model(
        pdf: pd.DataFrame, model: ForecastingRegressor, with_quantiles: bool = False
    ) -> pd.DataFrame:
        """
        A static method that scores a single local model using the provided pandas DataFrame and model.
        If the scoring for one time series fails, it returns an empty DataFrame instead of failing the
        entire process.
        Parameters:
            pdf (pd.DataFrame): A pandas DataFrame.
            model (ForecastingRegressor): A ForecastingRegressor object.
            with_quantiles (bool): Whether to return the forecast_quantiles column (prediction intervals enabled).
        Returns: res_df (pd.DataFrame): A pandas DataFrame.
        """
        pdf[model.params["date_col"]] = pd.to_datetime(pdf[model.params["date_col"]])
        pdf.sort_values(by=model.params["date_col"], inplace=True)
        group_id = pdf[model.params["group_id"]].iloc[0]
        res_df, model_fitted = model.forecast(pdf)
        try:
            data = [
                group_id,
                res_df[model.params["date_col"]].to_numpy(),
                res_df[model.params["target"]].to_numpy(),
                cloudpickle.dumps(model_fitted)]
            if with_quantiles:
                data.append(ForecastingRegressor.forecast_quantiles(res_df))
        except (ModelError, ScoringError, DataError) as err:
            _logger.error(
                f"Error scoring group {group_id} using model {repr(model)}: {err}",
                exc_info=err,
                stack_info=True,
            )
            data = [group_id, None, None, None] + ([None] if with_quantiles else [])
        except Exception as err:
            _logger.error(
                f"Unexpected error scoring group {group_id} using model {repr(model)}: {err}",
                exc_info=err,
                stack_info=True,
            )
            data = [group_id, None, None, None] + ([None] if with_quantiles else [])
        res_df = pd.DataFrame(
            columns=[
                model.params["group_id"],
                model.params["date_col"],
                model.params["target"],
                "model_pickle"] + (["forecast_quantiles"] if with_quantiles else []), data=[data]
        )
        return res_df

    def score_global_model(self, model_conf):
        print(f"Running scoring for {model_conf['name']}...")
        model, model_uri = self.get_model_for_scoring(model_conf)
        score_df, removed = self.prepare_data_for_global_model("scoring")
        prediction_df = model.predict(score_df)
        if prediction_df[self.conf["date_col"]].dtype.type != np.datetime64:
            prediction_df[self.conf["date_col"]] = prediction_df[
                self.conf["date_col"]
            ].dt.to_timestamp()
        sdf = self.spark.createDataFrame(prediction_df)\
            .drop('index')\
            .withColumn(self.conf["target"], col(self.conf["target"]).cast(DoubleType()))
        sdf = collect_sorted(sdf, self.conf["group_id"], self.conf["date_col"], [self.conf["target"]])
        # Defensive: align with score_local_model's explicit ArrayType(TimestampType())
        # so the scoring_output table schema stays consistent across all writers,
        # even if a future global model wrapper changes its predict() return shape.
        sdf = sdf.withColumn(
            self.conf["date_col"],
            sdf[self.conf["date_col"]].cast(ArrayType(TimestampType())),
        )
        self.write_scoring_output(
            sdf.withColumn(self.conf["group_id"], col(self.conf["group_id"]).cast(StringType()))
            .withColumn("model", lit(model_conf["name"]))
            .withColumn("run_id", lit(self.run_id))
            .withColumn("run_date", lit(self.run_date))
            .withColumn("use_case", lit(self.conf["use_case_name"]))
            .withColumn("model_pickle", lit(b""))
            .withColumn("model_uri", lit(model_uri))
        )

    def score_foundation_model(self, model_conf):
        """
        Scores a global model using the provided model configuration. Writes the results to a delta table.
        Parameters:
            self (Forecaster): A Forecaster object.
            model_conf (dict): A dictionary specifying the model configuration.
        """
        if self.serverless and model_conf.get("framework") == "Moirai":
            raise ModelError(
                "Moirai does not support serverless=True because it has no driver-only "
                "single-GPU predict path. Use Chronos, TimesFM or FoundationForecast models on serverless GPU, "
                "or run Moirai on a classic GPU cluster."
            )
        print(f"Running scoring for {model_conf['name']}...")
        _, model_uri = self.get_model_for_scoring(model_conf)
        model = self.get_model_with_native_quantiles(model_conf)
        score_df, removed = self.prepare_data_for_global_model("scoring")
        forecast_spark = None if self.serverless else self.spark
        prediction_df, model_pretrained = model.forecast(score_df, spark=forecast_spark)
        q_cols = list(quantile_columns(prediction_df).values())
        if self.intervals_enabled:
            maps = quantile_maps(prediction_df, self.conf["group_id"])
            prediction_df = prediction_df.drop(columns=q_cols)
            prediction_df["forecast_quantiles"] = [maps.get(k) for k in prediction_df[self.conf["group_id"]]]
            prediction_df[self.conf["group_id"]] = prediction_df[self.conf["group_id"]].astype(str)
        elif q_cols:
            prediction_df = prediction_df.drop(columns=q_cols)
        # Driver-only single-GPU predict paths build ds arrays as numpy
        # datetime64[ns]; Spark Connect (serverless) Arrow rejects nanosecond
        # timestamps. Coerce to microsecond precision before createDataFrame.
        date_col = self.conf["date_col"]
        if date_col in prediction_df.columns and len(prediction_df) > 0:
            sample = prediction_df[date_col].iloc[0]
            if isinstance(sample, np.ndarray) and np.issubdtype(sample.dtype, np.datetime64):
                prediction_df = prediction_df.copy()
                prediction_df[date_col] = prediction_df[date_col].apply(
                    lambda arr: np.asarray(arr, dtype="datetime64[us]")
                )
        sdf = self.spark.createDataFrame(
            prediction_df,
            schema=self.foundation_scoring_schema(prediction_df) if self.intervals_enabled else None,
        ).drop('index')
        # Normalize the date column to TIMESTAMP (LTZ) so the schema matches the
        # table created by score_local_model (which uses ArrayType(TimestampType())).
        # No-op on classic compute (already LTZ); applies NTZ -> LTZ on Spark Connect,
        # where Arrow inference of object-dtype columns containing numpy datetime64
        # arrays produces array<timestamp_ntz> and would otherwise fail Delta merge.
        sdf = sdf.withColumn(date_col, sdf[date_col].cast(ArrayType(TimestampType())))
        self.write_scoring_output(
            sdf.withColumn(self.conf["group_id"], col(self.conf["group_id"]).cast(StringType()))
            .withColumn("model", lit(model_conf["name"]))
            .withColumn("run_id", lit(self.run_id))
            .withColumn("run_date", lit(self.run_date))
            .withColumn("use_case", lit(self.conf["use_case_name"]))
            .withColumn("model_pickle", lit(b""))
            .withColumn("model_uri", lit(model_uri))
        )

    def write_scoring_output(self, sdf: DataFrame):
        """
        Appends one model's forecasts to scoring_output. With prediction intervals enabled, the model's native
        quantile map (forecast_quantiles, if any) is replaced by the interval columns of output_format.
        """
        if not self.intervals_enabled:
            sdf.write.mode("append").saveAsTable(self.conf["scoring_output"])
            return
        pi = self.conf.prediction_intervals
        (
            add_interval_columns(sdf, self.conf["target"], interval_levels(pi), pi.output_format)
            .write.mode("append").option("mergeSchema", "true")
            .saveAsTable(self.conf["scoring_output"])
        )

    def foundation_scoring_schema(self, prediction_df: pd.DataFrame) -> StructType:
        """Explicit schema of a foundation model's predictions with forecast_quantiles (map inference is unreliable)."""
        fields = []
        for c in prediction_df.columns:
            if c == QUANTILES_FIELD:
                fields.append(StructField(c, QUANTILE_MAP_TYPE))
            elif c == self.conf["date_col"]:
                fields.append(StructField(c, ArrayType(TimestampType())))
            elif c == self.conf["target"]:
                fields.append(StructField(c, ArrayType(DoubleType())))
            elif c == "index":
                fields.append(StructField(c, LongType()))
            else:
                fields.append(StructField(c, StringType()))
        return StructType(fields)

    def get_model_for_scoring(self, model_conf):
        """
        Gets a model for scoring using the provided model configuration. Global and foundation models use the final
        model logged by this Forecaster's evaluation. Without an evaluation in this Forecaster, they use the latest
        registered version, or the latest final model logged in the experiment when register_models is False.
        Parameters:
            self (Forecaster): A Forecaster object.
            model_conf (dict): A dictionary specifying the model configuration.
        Returns: model (Model): A model object. model_uri (str): A string specifying the model URI.
        """
        model_type = model_conf.get("model_type", None)
        if model_type not in ("global", "foundation"):
            return self.model_registry.get_model(model_conf["name"]), None
        model_uri = self.logged_model_uris.get(model_conf["name"])
        if model_uri is None:
            model_uri = self.find_final_model_uri(model_conf)
        self.check_final_model(model_uri)
        if model_type == "global":
            return mlflow.pyfunc.load_model(model_uri), model_uri
        return None, model_uri

    def find_final_model_uri(self, model_conf) -> str:
        """URI of the final model to score with when this Forecaster has not evaluated the model."""
        if self.register_models:
            registered_name = self.registered_model_name(model_conf)
            model_version = self.get_latest_model_info(MlflowClient(), registered_name)
            if getattr(model_version, "model_id", None):
                return f"models:/{model_version.model_id}"
            return f"models:/{registered_name}/{model_version.version}"
        tags = self.logged_model_tags(model_conf, "final")
        filter_string = " AND ".join(
            f"tags.{key} = '{tags[key]}'" for key in ("mmf_model_name", "mmf_use_case", "mmf_model_role"))
        logged_models = mlflow.search_logged_models(
            experiment_ids=[self.experiment_id],
            filter_string=filter_string,
            order_by=[{"field_name": "creation_time", "ascending": False}],
            max_results=1,
            output_format="list",
        )
        if not logged_models:
            raise ModelRegistryError(
                f"No final model of {model_conf['name']} for use case {tags['mmf_use_case']!r} is logged in "
                f"experiment {self.experiment_id}; run the evaluation first.")
        logged_model = logged_models[0]
        _logger.warning(
            f"Scoring {model_conf['name']} with the latest logged final model {logged_model.model_id} "
            f"(MMF run {logged_model.tags.get('mmf_run_id')}), as this Forecaster did not evaluate it.")
        return f"models:/{logged_model.model_id}"

    @staticmethod
    def check_final_model(model_uri: str):
        """
        Raises ModelRegistryError when model_uri is a logged model that is not a final model, e.g. a backtest model.
        Registered versions and models logged before the role tag existed are accepted.
        """
        path = model_uri[len("models:/"):] if model_uri.startswith("models:/") else ""
        if not path or "/" in path or "@" in path:
            return
        role = mlflow.get_logged_model(path).tags.get("mmf_model_role")
        if role not in (None, "final"):
            raise ModelRegistryError(f"{model_uri} is a {role} model; only final models are used for scoring.")

    @staticmethod
    def get_latest_model_info(client, registered_name):
        """
         Gets the latest model info using the provided MLflow client and registered name.
        Parameters:
            client (MlflowClient): An MLflowClient object.
            registered_name (str): A string specifying the registered name.
        Returns: model_info (ModelVersion): A ModelVersion object.
        """
        latest_version = 1
        for mv in client.search_model_versions(f"name='{registered_name}'"):
            version_int = int(mv.version)
            if version_int > latest_version:
                latest_version = version_int
        return client.get_model_version(registered_name, str(latest_version))
