import pandas as pd
import numpy as np
import logging
import mlflow
from mlflow.models import ModelSignature, infer_signature
from mlflow.types.schema import Schema, ColSpec
from neuralforecast import NeuralForecast
from neuralforecast.common._base_auto import BaseAuto
from mmf_sa.models.abstract_model import ForecastingRegressor, MODEL_PIP_REQUIREMENTS
from neuralforecast.auto import (
    RNN,
    LSTM,
    NBEATSx,
    NHITS,
    AutoRNN,
    AutoLSTM,
    AutoNBEATSx,
    AutoNHITS,
    AutoTiDE,
    AutoPatchTST,
)
from neuralforecast.losses.pytorch import (
    MAE, MSE, RMSE, MAPE, SMAPE, MASE,
)
from mmf_sa.exceptions import (
    MissingFeatureError,
    UnsupportedMetricError
)

_logger = logging.getLogger(__name__)


class NeuralFcForecaster(ForecastingRegressor):
    # All record the training loss; only the models without hyperparameter tuning also validate on val_df (fit).
    training_curves_supported = True

    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.model = None

    def register(self, model, registered_model_name: str, input_example, name: str = "model", tags: dict = None,
                 log_params: bool = True):
        """
        Log the model to the active MLflow run; registered to UC when registered_model_name is set. log_params=False
        skips logging the model's params to the run, e.g. for a second model of the same run (the backtest model).
        """
        pipeline = NeuralForecastModel(model)
        # Prepare model signature for model registry
        input_schema = infer_signature(model_input=input_example).inputs
        output_schema = Schema(
            [
                ColSpec("integer", "index"),
                ColSpec("string", self.params.group_id),
                ColSpec("datetime", self.params.date_col),
                ColSpec("float", self.params.target),
            ]
        )
        signature = ModelSignature(inputs=input_schema, outputs=output_schema)
        model_info = mlflow.pyfunc.log_model(
            name=name,
            python_model=pipeline,
            registered_model_name=registered_model_name,
            #input_example=input_example,
            signature=signature,
            pip_requirements=MODEL_PIP_REQUIREMENTS["neuralforecast"],
            tags=tags,
        )
        if log_params:
            mlflow.log_params(model.get_params())
        if registered_model_name:
            print(f"Model registered: {registered_model_name}")
        return model_info

    def prepare_data(self, df: pd.DataFrame, future: bool = False) -> pd.DataFrame:
        if not future:
            # Prepare historical dataframe with or without exogenous regressors for training
            df[self.params.target] = df[self.params.target].clip(0)
            features = [self.params.group_id, self.params.date_col, self.params.target]
            if 'dynamic_future_numerical' in self.params.keys():
                try:
                    features = features + self.params.dynamic_future_numerical
                except Exception as e:
                    raise MissingFeatureError(f"Dynamic future numerical missing: {e}")
            if 'dynamic_future_categorical' in self.params.keys():
                try:
                    features = features + self.params.dynamic_future_categorical
                except Exception as e:
                    raise MissingFeatureError(f"Dynamic future categorical missing: {e}")
            if 'dynamic_historical_numerical' in self.params.keys():
                try:
                    features = features + self.params.dynamic_historical_numerical
                except Exception as e:
                    raise MissingFeatureError(f"Dynamic historical numerical missing: {e}")
            if 'dynamic_historical_categorical' in self.params.keys():
                try:
                    features = features + self.params.dynamic_historical_categorical
                except Exception as e:
                    raise MissingFeatureError(f"Dynamic historical categorical missing: {e}")
            _df = df[features]
            _df = (
                _df.rename(
                    columns={
                        self.params.group_id: "unique_id",
                        self.params.date_col: "ds",
                        self.params.target: "y",
                    }
                )
            )
        else:
            # Prepare future dataframe with exogenous regressors for forecasting
            features = [self.params.group_id, self.params.date_col]
            if 'dynamic_future_numerical' in self.params.keys():
                try:
                    features = features + self.params.dynamic_future_numerical
                except Exception as e:
                    raise MissingFeatureError(f"Dynamic future numerical missing: {e}")
            if 'dynamic_future_categorical' in self.params.keys():
                try:
                    features = features + self.params.dynamic_future_categorical
                except Exception as e:
                    raise MissingFeatureError(f"Dynamic future categorical missing: {e}")
            _df = df[features]
            _df = (
                _df.rename(
                    columns={
                        self.params.group_id: "unique_id",
                        self.params.date_col: "ds",
                    }
                )
            )
        return _df

    def prepare_static_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if 'static_features' in self.params.keys():
            static_features = df[[self.params.group_id] + self.params.static_features].drop_duplicates()
            static_features = (
                static_features.rename(
                    columns={
                        self.params.group_id: "unique_id",
                    }
                )
            )
            # categorical encoding of columns that are in object
            for col in static_features.columns:
                if (col != "unique_id") and (static_features[col].dtype == object):
                    static_features[col] = static_features[col].astype('category')
                    static_features[col] = static_features[col].cat.codes
            return static_features
        else:
            return None

    @staticmethod
    def _patch_function_pickler():
        """Monkey-patch PySpark's FunctionPickler to write output only on rank 0.

        PySpark's ``FunctionPickler.create_fn_run_script`` generates a Python
        script that **every** ``torchrun`` process executes — including the
        final step that writes the trained model to ``output.pickle``.  When
        multiple GPU ranks write to the same file concurrently the file gets
        corrupted, producing ``_pickle.UnpicklingError: invalid load key``.

        This patch injects a ``LOCAL_RANK == 0`` guard so that only the first
        rank writes the result.  All ranks still participate fully in DDP
        training (forward, backward, allreduce); the guard only controls who
        serializes the (identical) output to disk.

        The patch is idempotent — calling it multiple times is safe.
        """
        import textwrap
        from pyspark.ml.dl_util import FunctionPickler

        # Skip if already patched.
        if getattr(FunctionPickler, "_mmf_patched", False):
            return

        @staticmethod
        def _patched_create_fn_run_script(
            pickled_fn_path,
            fn_output_path,
            script_path,
            prefix_code="",
            suffix_code="",
        ):
            # Identical to the original except for the LOCAL_RANK guard
            # around the output write.
            code_snippet = textwrap.dedent(
                f"""
                from pyspark import cloudpickle
                import os

                if __name__ == "__main__":
                    with open("{pickled_fn_path}", "rb") as f:
                        fn, args, kwargs = cloudpickle.load(f)
                    output = fn(*args, **kwargs)
                    # --- MMF patch: only rank 0 writes output to avoid file
                    # corruption when multiple torchrun processes write to the
                    # same file concurrently. ---
                    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
                        with open("{fn_output_path}", "wb") as f:
                            cloudpickle.dump(output, f)
                """
            )
            with open(script_path, "w") as f:
                if prefix_code != "":
                    f.write(prefix_code)
                f.write(code_snippet)
                if suffix_code != "":
                    f.write(suffix_code)
            return script_path

        FunctionPickler.create_fn_run_script = _patched_create_fn_run_script
        FunctionPickler._mmf_patched = True

    def _get_distributed_config(self):
        """Create a DistributedConfig for multi-GPU training via TorchDistributor.

        When the accelerator is 'gpu' and multiple GPUs are available, returns a
        DistributedConfig that routes training through Spark's TorchDistributor.
        TorchDistributor launches each training run as a fresh ``torchrun``
        subprocess, so DDP process-group init/teardown is fully isolated per
        call.  Supports both single-node and multi-node clusters.

        The ``num_nodes`` parameter is read from ``self.params`` (default 1).
        When ``num_nodes > 1``, the partitions path is placed on DBFS
        (``/dbfs/tmp/...``) so that all nodes can access the training data
        via the FUSE mount.  For single-node clusters the local filesystem
        (``/tmp/...``) is used for faster I/O.

        Returns None when distributed training is not applicable (CPU mode or
        single GPU on a single-node cluster), in which case the caller should
        fall back to local single-GPU training.

        Before returning, applies ``_patch_function_pickler()`` to fix a race
        condition in PySpark's ``FunctionPickler`` where all ``torchrun``
        ranks write to the same output file concurrently, corrupting it.
        The patch ensures only rank 0 writes the result.
        """
        if self.params.get("accelerator") != "gpu":
            return None

        import torch
        if not torch.cuda.is_available():
            return None

        num_nodes = int(self.params.get("num_nodes", 1))
        num_devices = torch.cuda.device_count()

        # Distributed training requires either multiple GPUs on the driver
        # (single-node) or multiple nodes.  A single GPU on a single node
        # does not benefit from DDP.
        if num_devices <= 1 and num_nodes <= 1:
            return None

        import uuid
        from neuralforecast import DistributedConfig

        # Fix the multi-rank output-file race condition before any
        # TorchDistributor usage.
        self._patch_function_pickler()

        # For multi-node clusters, use DBFS (accessible from all nodes via
        # FUSE mount).  For single-node, use local /tmp for faster I/O.
        if num_nodes > 1:
            partitions_path = f"file:///dbfs/tmp/mmf_nf_distributed/{uuid.uuid4()}"
        else:
            partitions_path = f"file:///tmp/mmf_nf_distributed/{uuid.uuid4()}"

        return DistributedConfig(
            partitions_path=partitions_path,
            num_nodes=num_nodes,
            devices=num_devices,
        )

    def _set_devices_for_local_inference(self):
        """Pin all fitted models to a single GPU for local inference.

        After distributed training via TorchDistributor the model objects are
        returned to the driver process.  Their ``trainer_kwargs`` may still
        contain ``devices=-1`` (all GPUs), which would trigger DDP when
        ``predict()`` or ``forecast()`` creates a Trainer internally.  Setting
        ``devices=1`` ensures inference runs on a single GPU without DDP.
        """
        if not isinstance(self.model, NeuralForecast):
            return
        for model_list in [self.model.models]:
            for m in model_list:
                if hasattr(m, "trainer_kwargs"):
                    m.trainer_kwargs["devices"] = 1

    def _disable_lightning_logger(self):
        """Disable the TensorBoard logger and checkpointing.

        PyTorch Lightning's default ``TensorBoardLogger`` tries to create a
        ``lightning_logs/`` directory relative to the CWD.  On Databricks this
        fails when the CWD is a Workspace FUSE path (e.g.
        ``/Workspace/Users/.../lightning_logs/``) because the FUSE filesystem
        does not reliably support the random-write I/O that TensorBoard's
        event-file writer performs, resulting in ``UnknownError: Input/output
        error``.  The same issue occurs on read-only filesystems used by
        ``TorchDistributor`` worker nodes.

        Disabling the logger and checkpointing avoids this error without
        affecting training quality — metrics are tracked via MLflow instead.
        """
        if not isinstance(self.model, NeuralForecast):
            return
        for model_list in [self.model.models]:
            for m in model_list:
                if hasattr(m, "trainer_kwargs"):
                    m.trainer_kwargs["logger"] = False
                    m.trainer_kwargs["enable_checkpointing"] = False

    def _validation_size(self, x: pd.DataFrame, val_df: pd.DataFrame) -> int:
        """
        Number of time steps of val_df NeuralForecast can hold back as validation data when it trains on x and
        val_df, or 0. NeuralForecast holds back the last val_size steps of every series, so this is only the same
        training data as x alone when every series of x has a value at each date of val_df.
        """
        if val_df is None or val_df.empty:
            return 0
        group_id, date_col = self.params.group_id, self.params.date_col
        size = val_df[date_col].nunique()
        dates_per_series = val_df.groupby(group_id)[date_col].nunique()
        if (size < self.params.prediction_length
                or set(dates_per_series.index) != set(x[group_id].unique())
                or (dates_per_series != size).any()):
            _logger.warning(
                f"{self.model_name()}: no validation loss curve, because not every series has a value at each of the "
                f"{size} dates after the training data (or there are fewer than prediction_length="
                f"{self.params.prediction_length}). The training loss curve is still recorded."
            )
            return 0
        return int(size)

    def _skip_sanity_check(self):
        """
        Turns off Lightning's sanity check, which scores two validation batches before training: the validation loss
        curve then only holds scores of all of the validation data, every val_check_steps.
        """
        for m in self.model.models:
            if hasattr(m, "trainer_kwargs"):
                m.trainer_kwargs["num_sanity_val_steps"] = 0

    def _loss_curves(self) -> dict:
        """
        The training (and validation) loss NeuralForecast recorded during the last fit. Steps count from 1, like the
        validation steps; MLflow would also copy metrics of step 0 to the models logged after them in the run.
        """
        m = self.model.models[0]
        if isinstance(m, BaseAuto):
            m = m.model  # the model retrained with the best configuration, without validation data
        curves = {"train_loss": [(int(step) + 1, float(loss)) for step, loss in m.train_trajectories]}
        if m.valid_trajectories:
            curves["val_loss"] = [(int(step), float(loss)) for step, loss in m.valid_trajectories]
        return curves

    def fit(self, x, y=None, record_curves: bool = False, val_df: pd.DataFrame = None):
        """
        Trains on x. With record_curves, records the loss curves in training_curves; with val_df too (the data after
        x, which the model does not train on), NeuralForecast also scores val_df every val_check_steps.

        The Auto models only record the training loss: they hold back the last window of x to tune, then retrain on
        all of x, and holding back val_df too would tune and retrain them on it.
        """
        if isinstance(self.model, NeuralForecast):
            tuned = isinstance(self.model.models[0], BaseAuto)
            val_size = self._validation_size(x, val_df) if record_curves and not tuned else 0
            static_pdf = self.prepare_static_features(x)
            if val_size:
                # NeuralForecast trains on all but the last val_size steps of each series, i.e. on x, and scores those.
                x = pd.concat([x, val_df])
                self._skip_sanity_check()
            pdf = self.prepare_data(x)

            dc = self._get_distributed_config()
            if dc is not None:
                # Multi-GPU: convert to Spark DataFrames and train via
                # TorchDistributor, which launches a fresh ``torchrun``
                # process per training call (clean DDP lifecycle).
                from pyspark.sql import SparkSession
                spark = SparkSession.getActiveSession()
                sdf = spark.createDataFrame(pdf)
                static_sdf = (
                    spark.createDataFrame(static_pdf)
                    if static_pdf is not None
                    else None
                )
                self._disable_lightning_logger()
                self.model.fit(
                    df=sdf, static_df=static_sdf, distributed_config=dc, val_size=val_size,
                )
                # After distributed fit, pin models to single GPU so that
                # predict/forecast do not attempt DDP.
                self._set_devices_for_local_inference()
            else:
                self._disable_lightning_logger()
                self.model.fit(df=pdf, static_df=static_pdf, val_size=val_size)
            self.training_curves = self._loss_curves() if record_curves else {}

    def _has_future_covariates(self) -> bool:
        return bool(
            self.params.get("dynamic_future_numerical")
            or self.params.get("dynamic_future_categorical")
        )

    def predict(self,
                hist_df: pd.DataFrame,
                val_df: pd.DataFrame = None):
        df = self.prepare_data(hist_df)
        if self._has_future_covariates():
            dynamic_covariates = self.prepare_data(val_df, future=True)
            if dynamic_covariates.empty:
                dynamic_covariates = None
        else:
            dynamic_covariates = None
        static_df = self.prepare_static_features(hist_df)
        forecast_df = self.model.predict(
            df=df,
            static_df=static_df,
            futr_df=dynamic_covariates
        )
        target = [col for col in forecast_df.columns.to_list()
                  if col not in ["unique_id", "ds"]][0]
        forecast_df = forecast_df.reset_index(drop=False).rename(
            columns={
                "unique_id": self.params.group_id,
                "ds": self.params.date_col,
                target: self.params.target,
            }
        )
        forecast_df[self.params.target] = forecast_df[self.params.target].clip(0)
        return forecast_df, self.model

    def forecast(self, df: pd.DataFrame, spark=None):
        hist_df = df[df[self.params.target].notnull()]
        hist_df = self.prepare_data(hist_df)
        last_date = hist_df["ds"].max()
        future_df = df[
            (df[self.params["date_col"]] > np.datetime64(last_date))
            & (df[self.params["date_col"]]
               <= np.datetime64(last_date + self.prediction_length_offset))
        ]
        if self._has_future_covariates():
            dynamic_future = self.prepare_data(future_df, future=True)
            dynamic_future = None if dynamic_future.empty else dynamic_future
        else:
            dynamic_future = None
        static_df = self.prepare_static_features(future_df)

        if (dynamic_future is not None) and \
                (not set(hist_df["unique_id"].unique().flatten())
                        .issubset(set(dynamic_future["unique_id"].unique().flatten()))):
            hist_df = hist_df[hist_df["unique_id"].isin(list(dynamic_future["unique_id"].unique()))]
        forecast_df = self.model.predict(df=hist_df, static_df=static_df, futr_df=dynamic_future)
        target = [col for col in forecast_df.columns.to_list()
                  if col not in ["unique_id", "ds"]][0]
        forecast_df = forecast_df.reset_index(drop=False).rename(
            columns={
                "unique_id": self.params.group_id,
                "ds": self.params.date_col,
                target: self.params.target,
            }
        )
        forecast_df[self.params.target] = forecast_df[self.params.target].clip(0)
        return forecast_df, self.model

    def calculate_metrics(
        self, hist_df: pd.DataFrame, val_df: pd.DataFrame, curr_date, spark=None
    ) -> list:
        pred_df, _ = self.predict(hist_df, val_df)
        return self.series_metrics(pred_df, val_df, curr_date, long_format=True)


def get_loss_function(loss):
    if loss == "smape":
        return SMAPE()
    elif loss == "mae":
        return MAE()
    elif loss == "mse":
        return MSE()
    elif loss == "rmse":
        return RMSE()
    elif loss == "mape":
        return MAPE()
    elif loss == "mase":
        return MASE()
    else:
        raise UnsupportedMetricError(
            f"Provided loss {loss} not supported!"
        )


class NeuralFcRNN(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.accelerator = 'gpu' if self.params.accelerator == 'gpu' else 'cpu'
        self.devices = -1 if self.params.accelerator == 'gpu' else 1
        self.model = NeuralForecast(
            models=[
                RNN(
                    h=self.params.prediction_length,
                    input_size=self.params.input_size_factor*self.params.prediction_length,
                    loss=self.loss,
                    max_steps=self.params.max_steps,
                    scaler_type='robust',
                    batch_size=self.params.batch_size,
                    encoder_n_layers=self.params.encoder_n_layers,
                    encoder_hidden_size=self.params.encoder_hidden_size,
                    encoder_activation=self.params.encoder_activation,
                    decoder_hidden_size=self.params.decoder_hidden_size,
                    decoder_layers=self.params.decoder_layers,
                    learning_rate=self.params.learning_rate,
                    stat_exog_list=list(self.params.get("static_features", [])),
                    futr_exog_list=list(
                        self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
                    ),
                    hist_exog_list=list(
                        self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
                    ),
                    accelerator=self.params.accelerator,
                    devices=self.devices,
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcLSTM(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.accelerator = 'gpu' if self.params.accelerator == 'gpu' else 'cpu'
        self.devices = -1 if self.params.accelerator == 'gpu' else 1
        self.model = NeuralForecast(
            models=[
                LSTM(
                    h=self.params.prediction_length,
                    input_size=self.params.input_size_factor*self.params.prediction_length,
                    loss=self.loss,
                    max_steps=self.params.max_steps,
                    scaler_type='robust',
                    batch_size=self.params.batch_size,
                    encoder_n_layers=self.params.encoder_n_layers,
                    encoder_hidden_size=self.params.encoder_hidden_size,
                    decoder_hidden_size=self.params.decoder_hidden_size,
                    decoder_layers=self.params.decoder_layers,
                    learning_rate=self.params.learning_rate,
                    stat_exog_list=list(self.params.get("static_features", [])),
                    futr_exog_list=list(
                        self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
                    ),
                    hist_exog_list=list(
                        self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
                    ),
                    accelerator=self.params.accelerator,
                    devices=self.devices,
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcNBEATSx(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.accelerator = 'gpu' if self.params.accelerator == 'gpu' else 'cpu'
        self.devices = -1 if self.params.accelerator == 'gpu' else 1
        self.model = NeuralForecast(
            models=[
                NBEATSx(
                    h=self.params.prediction_length,
                    input_size=self.params.input_size_factor*self.params.prediction_length,
                    loss=self.loss,
                    max_steps=self.params.max_steps,
                    scaler_type='robust',
                    batch_size=self.params.batch_size,
                    n_harmonics=self.params.n_harmonics,
                    n_polynomials=self.params.n_polynomials,
                    dropout_prob_theta=self.params.dropout_prob_theta,
                    stat_exog_list=list(self.params.get("static_features", [])),
                    futr_exog_list=list(
                        self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
                    ),
                    hist_exog_list=list(
                        self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
                    ),
                    accelerator=self.params.accelerator,
                    devices=self.devices,
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcNHITS(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.accelerator = 'gpu' if self.params.accelerator == 'gpu' else 'cpu'
        self.devices = -1 if self.params.accelerator == 'gpu' else 1
        self.model = NeuralForecast(
            models=[
                NHITS(
                    h=self.params.prediction_length,
                    input_size=self.params.input_size_factor*self.params.prediction_length,
                    loss=self.loss,
                    max_steps=self.params.max_steps,
                    scaler_type='robust',
                    batch_size=self.params.batch_size,
                    dropout_prob_theta=self.params.dropout_prob_theta,
                    stack_types=list(self.params.stack_types),
                    n_blocks=list(self.params.n_blocks),
                    n_pool_kernel_size=list(self.params.n_pool_kernel_size),
                    n_freq_downsample=list(self.params.n_freq_downsample),
                    interpolation_mode=self.params.interpolation_mode,
                    pooling_mode=self.params.pooling_mode,
                    stat_exog_list=list(self.params.get("static_features", [])),
                    futr_exog_list=list(
                        self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
                    ),
                    hist_exog_list=list(
                        self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
                    ),
                    accelerator=self.params.accelerator,
                    devices=self.devices,
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcAutoRNN(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.cpus = 0 if self.params.accelerator == 'gpu' else -1
        self.gpus = -1 if self.params.accelerator == 'gpu' else 0
        self.distributed_kwargs = dict(
            accelerator=self.params.accelerator,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        self.exogs = {
            'stat_exog_list': list(self.params.get("static_features", [])),
            'futr_exog_list': list(
                self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
            ),
            'hist_exog_list': list(
                self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
            ),
        }

        input_size = int(
            self.params.input_size_factor * self.params.prediction_length
        )

        def config(trial):
            return dict(
                input_size=input_size,
                learning_rate=trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True),
                batch_size=trial.suggest_int("batch_size", 16, 32, step=8),
                max_steps=self.params.max_steps,
                scaler_type='robust',
                encoder_hidden_size=trial.suggest_categorical(
                    'encoder_hidden_size', list(self.params.encoder_hidden_size)),
                encoder_n_layers=trial.suggest_categorical(
                    'encoder_n_layers', list(self.params.encoder_n_layers)),
                decoder_hidden_size=trial.suggest_categorical(
                    'decoder_hidden_size', list(self.params.decoder_hidden_size)),
                **self.exogs,
                **self.distributed_kwargs,
            )

        self.model = NeuralForecast(
            models=[
                AutoRNN(
                    h=int(self.params["prediction_length"]),
                    loss=self.loss,
                    config=config,
                    backend='optuna',
                    cpus=self.cpus,
                    gpus=self.gpus,
                    num_samples=int(self.params["num_samples"]),
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcAutoLSTM(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.cpus = 0 if self.params.accelerator == 'gpu' else -1
        self.gpus = -1 if self.params.accelerator == 'gpu' else 0
        self.distributed_kwargs = dict(
            accelerator=self.params.accelerator,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        self.exogs = {
            'stat_exog_list': list(self.params.get("static_features", [])),
            'futr_exog_list': list(
                self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
            ),
            'hist_exog_list': list(
                self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
            ),
        }

        input_size = int(
            self.params.input_size_factor * self.params.prediction_length
        )

        def config(trial):
            return dict(
                input_size=input_size,
                learning_rate=trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True),
                batch_size=trial.suggest_int("batch_size", 16, 32, step=8),
                max_steps=self.params.max_steps,
                encoder_hidden_size=trial.suggest_categorical(
                    'encoder_hidden_size', list(self.params.encoder_hidden_size)),
                encoder_n_layers=trial.suggest_categorical(
                    'encoder_n_layers', list(self.params.encoder_n_layers)),
                decoder_hidden_size=trial.suggest_categorical(
                    'decoder_hidden_size', list(self.params.decoder_hidden_size)),
                **self.exogs,
                **self.distributed_kwargs,
            )

        self.model = NeuralForecast(
            models=[
                AutoLSTM(
                    h=int(self.params["prediction_length"]),
                    loss=self.loss,
                    config=config,
                    backend='optuna',
                    cpus=self.cpus,
                    gpus=self.gpus,
                    num_samples=int(self.params["num_samples"]),
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcAutoNBEATSx(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.cpus = 0 if self.params.accelerator == 'gpu' else -1
        self.gpus = -1 if self.params.accelerator == 'gpu' else 0
        self.distributed_kwargs = dict(
            accelerator=self.params.accelerator,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        self.exogs = {
            'stat_exog_list': list(self.params.get("static_features", [])),
            'futr_exog_list': list(
                self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
            ),
            'hist_exog_list': list(
                self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
            ),
        }

        def config(trial):
            return dict(
                learning_rate=trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True),
                batch_size=trial.suggest_int("batch_size", 16, 32, step=8),
                max_steps=self.params.max_steps,
                input_size=self.params.input_size,
                scaler_type=trial.suggest_categorical(
                    'scaler_type', list(self.params.scaler_type)),
                **self.exogs,
                **self.distributed_kwargs,
            )

        self.model = NeuralForecast(
            models=[
                AutoNBEATSx(
                    h=int(self.params["prediction_length"]),
                    config=config,
                    loss=self.loss,
                    backend='optuna',
                    cpus=self.cpus,
                    gpus=self.gpus,
                    num_samples=int(self.params["num_samples"]),
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcAutoNHITS(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.cpus = 0 if self.params.accelerator == 'gpu' else -1
        self.gpus = -1 if self.params.accelerator == 'gpu' else 0
        self.distributed_kwargs = dict(
            accelerator=self.params.accelerator,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        self.exogs = {
            'stat_exog_list': list(self.params.get("static_features", [])),
            'futr_exog_list': list(
                self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
            ),
            'hist_exog_list': list(
                self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
            ),
        }

        def config(trial):
            return dict(
                learning_rate=trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True),
                batch_size=trial.suggest_int("batch_size", 16, 32, step=8),
                max_steps=self.params.max_steps,
                input_size=self.params.input_size,
                n_pool_kernel_size=trial.suggest_categorical(
                    'n_pool_kernel_size', list(self.params.n_pool_kernel_size)),
                n_freq_downsample=trial.suggest_categorical(
                    'n_freq_downsample', list(self.params.n_freq_downsample)),
                scaler_type=trial.suggest_categorical(
                    'scaler_type', list(self.params.scaler_type)),
                **self.exogs,
                **self.distributed_kwargs,
            )
        self.model = NeuralForecast(
            models=[
                AutoNHITS(
                    h=int(self.params["prediction_length"]),
                    config=config,
                    loss=self.loss,
                    backend='optuna',
                    cpus=self.cpus,
                    gpus=self.gpus,
                    num_samples=int(self.params["num_samples"]),
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcAutoTiDE(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.cpus = 0 if self.params.accelerator == 'gpu' else -1
        self.gpus = -1 if self.params.accelerator == 'gpu' else 0
        self.distributed_kwargs = dict(
            accelerator=self.params.accelerator,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        self.exogs = {
            'stat_exog_list': list(self.params.get("static_features", [])),
            'futr_exog_list': list(
                self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
            ),
            'hist_exog_list': list(
                self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
            ),
        }

        def config(trial):
            return dict(
                learning_rate=trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True),
                batch_size=trial.suggest_int("batch_size", 16, 32, step=8),
                max_steps=self.params.max_steps,
                scaler_type='robust',
                input_size=self.params.input_size,
                hidden_size=trial.suggest_categorical(
                    'hidden_size', list(self.params.hidden_size)),
                decoder_output_dim=trial.suggest_categorical(
                    'decoder_output_dim', list(self.params.decoder_output_dim)),
                temporal_decoder_dim=trial.suggest_categorical(
                    'temporal_decoder_dim', list(self.params.temporal_decoder_dim)),
                num_encoder_layers=trial.suggest_categorical(
                    'num_encoder_layers', list(self.params.num_encoder_layers)),
                num_decoder_layers=trial.suggest_categorical(
                    'num_decoder_layers', list(self.params.num_decoder_layers)),
                temporal_width=trial.suggest_categorical(
                    'temporal_width', list(self.params.temporal_width)),
                dropout=trial.suggest_categorical(
                    'dropout', list(self.params.dropout)),
                layernorm=trial.suggest_categorical(
                    'layernorm', list(self.params.layernorm)),
                #**self.exogs, #exogenous regressors not yet supported
                **self.distributed_kwargs,
            )
        self.model = NeuralForecast(
            models=[
                AutoTiDE(
                    h=int(self.params["prediction_length"]),
                    config=config,
                    loss=self.loss,
                    backend='optuna',
                    cpus=self.cpus,
                    gpus=self.gpus,
                    num_samples=int(self.params["num_samples"]),
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralFcAutoPatchTST(NeuralFcForecaster):
    def __init__(self, params):
        super().__init__(params)
        self.params = params
        self.loss = get_loss_function(self.params.loss)
        self.cpus = 0 if self.params.accelerator == 'gpu' else -1
        self.gpus = -1 if self.params.accelerator == 'gpu' else 0
        self.distributed_kwargs = dict(
            accelerator=self.params.accelerator,
            enable_progress_bar=False,
            logger=False,
            enable_checkpointing=False,
        )
        self.exogs = {
            'stat_exog_list': list(self.params.get("static_features", [])),
            'futr_exog_list': list(
                self.params.get("dynamic_future_numerical", []) + self.params.get("dynamic_future_categorical", [])
            ),
            'hist_exog_list': list(
                self.params.get("dynamic_historical_numerical", []) + self.params.get("dynamic_historical_categorical", [])
            ),
        }

        def config(trial):
            return dict(
                learning_rate=trial.suggest_float('learning_rate', 1e-4, 1e-1, log=True),
                batch_size=trial.suggest_int("batch_size", 16, 32, step=8),
                max_steps=self.params.max_steps,
                input_size=self.params.input_size,
                hidden_size=trial.suggest_categorical(
                    'hidden_size', list(self.params.hidden_size)),
                n_heads=trial.suggest_categorical(
                    'n_heads', list(self.params.n_heads)),
                patch_len=trial.suggest_categorical(
                    'patch_len', list(self.params.patch_len)),
                scaler_type=trial.suggest_categorical(
                    'scaler_type', list(self.params.scaler_type)),
                revin=trial.suggest_categorical(
                    'revin', list(self.params.revin)),
                #**self.exogs, #exogenous regressors not yet supported
                **self.distributed_kwargs,
            )
        self.model = NeuralForecast(
            models=[
                AutoPatchTST(
                    h=int(self.params["prediction_length"]),
                    config=config,
                    loss=self.loss,
                    backend='optuna',
                    cpus=self.cpus,
                    gpus=self.gpus,
                    num_samples=int(self.params["num_samples"]),
                ),
            ],
            freq=self.params["freq"]
        )


class NeuralForecastModel(mlflow.pyfunc.PythonModel):
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, context, input_data, params=None):
        forecast, model = self.pipeline.forecast(input_data)
        return forecast
