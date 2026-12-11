"""Template (MMF Skill 7, 7-plug-custom-model.md): a custom MMF *global* model, pluggable without forking MMF.

Save as ``{package}/pipeline.py`` (with an empty ``{package}/__init__.py``), rename ``MyGlobalModel`` and replace the
parts marked ``# CUSTOMIZE``. The plumbing (predict / forecast / calculate_metrics / register / pyfunc) follows the
contract table of Skill 7 Step 3 and is covered by ``mmf_custom_model_tests_template.py``.

Example model shipped here: a direct multi-horizon regressor. One scikit-learn ``HistGradientBoostingRegressor`` per
horizon step k, trained on features known at the forecast origin:
- history features of the target (last value, rolling mean),
- calendar features of the target period,
- static attributes of the series,
- optional *model-private* inputs ``{name}__LAG{k}``: a value for period t that was known k periods before t
  (e.g. a forecast from an external system, issued at t - k). See Skill 7 Step 2.
"""

from __future__ import annotations

import copy
import logging
import os
from typing import Any, Dict, List, Optional

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature, infer_signature
from mlflow.types.schema import ColSpec, Schema
from omegaconf import DictConfig, ListConfig, OmegaConf
from pandas.tseries.offsets import BaseOffset
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

from mmf_sa.exceptions import ConfigurationError, MissingFeatureError, ModelPredictionError, ModelTrainingError
from mmf_sa.models.abstract_model import MMF_PACKAGE, ForecastingRegressor

_logger = logging.getLogger(__name__)

_POS = "_pos"  # position of the row in its series (regular, gap-free grid: see the data contract)
_ORIGIN = "_origin_pos"


def _plain(value: Any) -> Any:
    """OmegaConf containers to plain Python."""
    if isinstance(value, (DictConfig, ListConfig)):
        return OmegaConf.to_container(value, resolve=True)
    return value


class MyGlobalModel(ForecastingRegressor):
    """Direct multi-horizon model: the step-k estimator serves MMF horizon step k."""

    def __init__(self, params):
        super().__init__(params)
        if self.one_ts_offset is None:
            raise ConfigurationError(f"{self.model_name()}: unsupported freq {params['freq']!r}.")
        self.step: BaseOffset = self.one_ts_offset  # non-optional from here on
        self.group_col, self.date_col, self.target_col = params["group_id"], params["date_col"], params["target"]
        self.horizon = int(params["prediction_length"])
        # Model-level keys (from the model entry in the conf, not from run_forecast arguments).
        self.private_inputs: List[str] = list(_plain(params.get("private_inputs")) or [])
        self.private_template: str = params.get("private_col_template", "{name}__LAG{lag}")
        self.static_num: List[str] = list(_plain(params.get("static_num")) or [])
        self.static_cat: List[str] = list(_plain(params.get("static_cat")) or [])
        self.window = int(params.get("rolling_window", 12))
        self.min_train_rows = int(params.get("min_train_rows", 20))
        self.estimator_params: Dict[str, Any] = dict(_plain(params.get("estimator_params")) or {})
        self.models_: Dict[int, HistGradientBoostingRegressor] = {}
        self.categories_: Dict[str, List[Any]] = {}

    # -- Columns ---------------------------------------------------------------------------------------------------

    def private_cols(self, lag: int) -> List[str]:
        return [self.private_template.format(name=n, lag=lag) for n in self.private_inputs]

    def feature_names(self) -> List[str]:
        return [
            "last_y",
            f"mean_y_{self.window}",
            "target_month",
            *self.static_num,
            *self.static_cat,
            *self.private_inputs,
        ]

    def _check_columns(self, df: pd.DataFrame) -> None:
        required = [self.group_col, self.date_col, self.target_col, *self.static_num, *self.static_cat]
        for k in range(1, self.horizon + 1):
            required += self.private_cols(k)
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise MissingFeatureError(f"{self.model_name()}: missing input columns {missing[:10]}")

    # -- Features known at the origin (CUSTOMIZE) ------------------------------------------------------------------

    def _history(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rows with a known target, sorted, with their position and origin features (data up to and incl. the row)."""
        hist = df[df[self.target_col].notna()].copy()
        hist[self.date_col] = pd.to_datetime(hist[self.date_col])
        hist = hist.sort_values([self.group_col, self.date_col], kind="stable").reset_index(drop=True)
        g = hist.groupby(self.group_col, sort=False)[self.target_col]
        hist[_POS] = hist.groupby(self.group_col, sort=False).cumcount()
        hist["last_y"] = hist[self.target_col]
        hist[f"mean_y_{self.window}"] = g.transform(lambda s: s.rolling(self.window, min_periods=1).mean())
        return hist

    def _statics(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = self.static_num + self.static_cat
        ordered = df.sort_values(self.date_col, kind="stable")
        return (
            ordered.groupby(self.group_col, sort=False)[cols].last().reset_index()
            if cols
            else df[[self.group_col]].drop_duplicates()
        )

    def _encode(self, frame: pd.DataFrame, fit: bool) -> pd.DataFrame:
        x = frame[self.feature_names()].copy()
        for c in self.static_cat:
            if fit:
                self.categories_[c] = sorted(x[c].dropna().unique().tolist())
            x[c] = pd.Categorical(x[c], categories=self.categories_[c]).codes.astype("float64")
            x.loc[x[c] < 0, c] = np.nan  # unseen category -> missing
        return x.astype("float64")

    # -- Training --------------------------------------------------------------------------------------------------

    def training_frame(self, df: pd.DataFrame, lag: int) -> pd.DataFrame:
        """Rows (series, t) with a known target; features from the origin t - lag; private inputs __LAG{lag} at t."""
        hist = self._history(df)
        origin = hist[[self.group_col, _POS, "last_y", f"mean_y_{self.window}"]].rename(columns={_POS: _ORIGIN})
        rows = hist[[self.group_col, self.date_col, self.target_col, _POS, *self.private_cols(lag)]].copy()
        rows = rows.rename(columns=dict(zip(self.private_cols(lag), self.private_inputs)))
        rows[_ORIGIN] = rows[_POS] - lag
        rows = rows.merge(origin, on=[self.group_col, _ORIGIN], how="inner")
        rows["target_month"] = rows[self.date_col].dt.month
        return rows.merge(self._statics(df), on=self.group_col, how="left")

    def fit(self, x: pd.DataFrame, y=None):
        self._check_columns(x)
        self.categories_ = {}
        models = {}
        for lag in range(1, self.horizon + 1):
            rows = self.training_frame(x, lag)
            if len(rows) < self.min_train_rows:
                raise ModelTrainingError(f"{self.model_name()}: {len(rows)} training rows for step {lag}.")
            features = self._encode(rows, fit=(lag == 1))
            est = HistGradientBoostingRegressor(random_state=0, **self.estimator_params)  # CUSTOMIZE
            models[lag] = est.fit(features, rows[self.target_col].to_numpy(dtype="float64"))
        self.models_ = models
        return self

    # -- Inference -------------------------------------------------------------------------------------------------

    def _predict(self, history: pd.DataFrame, future: Optional[pd.DataFrame]) -> pd.DataFrame:
        """
        Steps 1..H after the last period of ``history``, the same origin for every series: MMF cuts ``hist_df`` at the
        window start and matches forecasts to actuals by position. Private inputs are read from ``future``.
        """
        if not self.models_:
            raise ModelPredictionError(f"{self.model_name()}: call fit() first.")
        hist = self._history(history)
        if hist.empty:
            raise ModelPredictionError(f"{self.model_name()}: no history to forecast from.")
        # Each series' origin features come from its last actual up to the origin (CUSTOMIZE with your features).
        origins = hist.groupby(self.group_col, sort=False).tail(1)
        origins = origins[[self.group_col, "last_y", f"mean_y_{self.window}"]].copy()
        origins[self.date_col] = pd.to_datetime(history[self.date_col]).max()
        future = future if future is not None else history.iloc[0:0]
        fut = future.copy()
        fut[self.date_col] = pd.to_datetime(fut[self.date_col])
        statics = self._statics(pd.concat([history, future], ignore_index=True))
        out = []
        for lag in range(1, self.horizon + 1):
            rows = origins.copy()
            # Offsets compound exactly (e.g. MonthEnd), unlike adding a timedelta.
            rows[self.date_col] = rows[self.date_col] + lag * self.step
            present = [c for c in self.private_cols(lag) if c in fut.columns]
            rows = rows.merge(
                fut[[self.group_col, self.date_col, *present]], on=[self.group_col, self.date_col], how="left"
            )
            rows = rows.rename(columns=dict(zip(self.private_cols(lag), self.private_inputs)))
            for name in self.private_inputs:
                if name not in rows.columns:
                    rows[name] = np.nan
            rows["target_month"] = rows[self.date_col].dt.month
            rows = rows.merge(statics, on=self.group_col, how="left")
            rows[self.target_col] = self.models_[lag].predict(self._encode(rows, fit=False))
            out.append(rows[[self.group_col, self.date_col, self.target_col]])
        pred = pd.concat(out, ignore_index=True).sort_values([self.group_col, self.date_col], kind="stable")
        pred[self.target_col] = pred[self.target_col].clip(lower=0)  # CUSTOMIZE: drop if negatives are valid
        return pred.reset_index(drop=True)

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def predict(self, x: pd.DataFrame, y: Optional[pd.DataFrame] = None):
        """Backtest. ``x`` = history before the window, ``y`` = the window's rows (MMF's hist_df / val_df): ``y``
        supplies future inputs only; its target column is dropped, never read. Names follow the base class."""
        future = None if y is None else y.drop(columns=[self.target_col], errors="ignore")
        return self._predict(x, future), self

    def forecast(self, x: pd.DataFrame, spark=None):
        """Scoring: history rows (target set) plus future rows (target NULL) carrying the future inputs. The origin is
        the last period with an actual, for every series; earlier NULL actuals stay in the history."""
        df = x.copy()
        df[self.date_col] = pd.to_datetime(df[self.date_col])
        observed = df[self.target_col].notna()
        if not observed.any():
            raise ModelPredictionError(f"{self.model_name()}: no history to forecast from.")
        last = df.loc[observed, self.date_col].max()
        return self._predict(df[df[self.date_col] <= last], df[df[self.date_col] > last]), self

    def calculate_metrics(  # ty: ignore[invalid-method-override]
        self, hist_df: pd.DataFrame, val_df: pd.DataFrame, curr_date, spark=None
    ) -> list:
        # MMF's base class annotates a dict, but its backtest() also accepts a list of EvaluationRow,
        # which is what MMF's own MLForecast adapter returns.
        pred_df, _ = self.predict(hist_df, val_df)
        return self.series_metrics(pred_df, val_df, curr_date, long_format=True)

    # -- MLflow ----------------------------------------------------------------------------------------------------

    def register(
        self,
        model,
        registered_model_name: Optional[str],
        input_example,
        name: str = "model",
        tags: Optional[dict] = None,
    ):
        """Pyfunc with this package shipped via code_paths, so a fresh scoring cluster can unpickle it."""
        import sklearn

        package_dir = os.path.dirname(os.path.abspath(__file__))
        info = mlflow.pyfunc.log_model(
            name=name,
            python_model=MyGlobalModelPyfunc(model),
            registered_model_name=registered_model_name,
            signature=ModelSignature(
                inputs=infer_signature(model_input=input_example).inputs,
                outputs=Schema(
                    [
                        ColSpec("string", self.group_col),
                        ColSpec("datetime", self.date_col),
                        ColSpec("float", self.target_col),
                    ]
                ),
            ),
            code_paths=[package_dir],  # CUSTOMIZE: add any other local package the model imports
            pip_requirements=[f"scikit-learn=={sklearn.__version__}", "cloudpickle", MMF_PACKAGE],
            tags=tags,
        )
        mlflow.log_params(
            {k: v for k, v in dict(self.params).items() if isinstance(v, (str, int, float, bool)) or v is None}
        )
        return info


class MyGlobalModelPyfunc(mlflow.pyfunc.PythonModel):
    """Delegates to ``forecast``: this is what ``Forecaster.score_global_model`` calls after loading the model."""

    def __init__(self, pipeline: MyGlobalModel):
        self.pipeline = pipeline

    def predict(self, context, model_input, params=None):
        return self.pipeline.forecast(model_input)[0]


def load_models_conf(path: Optional[str] = None, **overrides) -> Dict[str, Dict[str, Any]]:
    """Entries of ``models_conf.yaml`` (next to this file) for ``run_forecast(conf={"models": ...})``.

    Keyword overrides apply to every entry.
    """
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "models_conf.yaml")
    with open(path) as fh:
        # Deep-copy each entry on its own: YAML aliases (&x / *x) share one object between entries.
        models = {name: copy.deepcopy(entry) for name, entry in yaml.safe_load(fh).items()}
    for entry in models.values():
        entry.update(copy.deepcopy(overrides))  # entries must not share mutable overrides either
    return models
