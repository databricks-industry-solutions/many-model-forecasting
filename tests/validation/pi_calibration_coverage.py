# Databricks notebook source
# MAGIC %md
# MAGIC # Held-out coverage of calibrated prediction intervals, per pooling
# MAGIC
# MAGIC The pooling study of `POOLING_VALIDATION.md`. For one dataset of the registry below: holds out the last horizon of
# MAGIC each series, runs `run_forecast` with native prediction intervals on the rest, calibrates the intervals with
# MAGIC `calibrate_intervals` in each pooling configuration, and scores every configuration on the held-out horizon:
# MAGIC
# MAGIC * `native`: the models' raw bands (models with native intervals only);
# MAGIC * `default`: one marginal pool per horizon step, each series' tail quantiles shrunk toward it;
# MAGIC * `abc_xyz`: the same, pooled per ABC x XYZ class (`pool="group", group_col="auto"`);
# MAGIC * `sb_class`: pooled per Syntetos-Boylan class (smooth, erratic, intermittent, lumpy);
# MAGIC * `keys`: pooled per the dataset's natural keys, for datasets that have them;
# MAGIC * `ff_error`, `ff_dist` (and `_w2`, with the last 2 windows only): FoundationForecast's `ConformalIntervals`
# MAGIC   (`conformal_error`, `conformal_distribution`), rebuilt in numpy from the same backtest: each series' own absolute
# MAGIC   errors per horizon step, `np.quantile` without finite-sample correction, symmetric around the point forecast,
# MAGIC   no clipping. A baseline without pooling, for comparison.
# MAGIC * `profile_ratio`, `profile_floor`, `profile_additive`: the default conformal fit for every model, with three
# MAGIC   forms of the pool's step profile (`profile_quantiles`): the former ratio, the ratio with a floored
# MAGIC   denominator and clipped at 0, and the additive form of CQR. Their triggers are in `step_profile`.
# MAGIC * `floor_0p01`, `floor_0p03`, `floor_0p05`: the default with each series' scale smoothly floored,
# MAGIC   sigma = sqrt(MAE^2 + (epsilon level)^2) (`coverage.scale_floor`); the distribution of MAE / level is in
# MAGIC   `scale_ratio`.
# MAGIC * `bt_floor`, `bt_floor_0p03`: the default with each series' scale also floored at its own backtest MAE
# MAGIC   (`coverage.backtest_scale_floor` 1), without and with the 0.03 level floor; `bt_0p5`, `bt_0p75`: floored at
# MAGIC   0.5 and 0.75 times the backtest MAE.
# MAGIC
# MAGIC With `reuse` set, the forecasts and calibrations of an earlier run with the same dataset, windows and seed are
# MAGIC read from their tables instead of being recomputed.
# MAGIC
# MAGIC For each model and level: held-out coverage, MSIS (scaled by each series' seasonal-naive error), width and WIS;
# MAGIC per grouping (ABC x XYZ class, series-scale decile, Syntetos-Boylan class, natural keys), the worst-group shortfall
# MAGIC below nominal over groups of at least 30 series, and the share of series more than 10 points below nominal; the
# MAGIC share of series merged into the "other" pool; and bootstrap intervals (over series) of the paired differences with
# MAGIC `default`. Results are returned with `dbutils.notebook.exit(json)`.

# COMMAND ----------

dbutils.widgets.text("requirements", "")
dbutils.widgets.text("dataset", "m5")
dbutils.widgets.text("n_series", "2000")
dbutils.widgets.text("windows", "3")
dbutils.widgets.text("seed", "7")
dbutils.widgets.text("bootstrap", "1000")
dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "mmf_pi_validation")
dbutils.widgets.text("reuse", "false")
with open("/tmp/pi_cov_requirements.txt", "w") as f:
    f.write("\n".join(line.strip() for line in dbutils.widgets.get("requirements").split("|") if line.strip()) + "\n")

# COMMAND ----------

# MAGIC %pip install -r /tmp/pi_cov_requirements.txt datasetsforecast==0.0.8 openpyxl --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import io
import json
import pathlib
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

from mmf_sa import calibrate_intervals, run_forecast
from mmf_sa.intervals import conformal
from mmf_sa.intervals import spark as calibration_spark
from mmf_sa.intervals.features import FEATURE_PERIODS, SEASON_LENGTH

DATASET = dbutils.widgets.get("dataset")
N_SERIES, W = int(dbutils.widgets.get("n_series")), int(dbutils.widgets.get("windows"))
SEED, N_BOOT = int(dbutils.widgets.get("seed")), int(dbutils.widgets.get("bootstrap"))
CATALOG, SCHEMA = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")
REUSE = dbutils.widgets.get("reuse").strip().lower() == "true"


def backtest_arrays(rows):
    """
    Series ids (N,), actuals and forecasts (N, W, H) of one model's evaluation_output rows (one metric), aligned by
    spark.long_backtest as calibrate_intervals aligns them: each series' last W windows, incomplete or non-finite
    series dropped.
    """
    rows = rows.withColumn("unique_id", F.col("unique_id").cast("string"))
    long, w, h, _, _ = calibration_spark.long_backtest(rows, "unique_id", (), False)
    pdf = long.select("unique_id", "window", "step", "y", "yhat").toPandas()
    pdf = pdf.sort_values(["unique_id", "window", "step"])
    ids = pdf["unique_id"].drop_duplicates().to_numpy(dtype=object)
    y, yhat = (pdf[c].to_numpy(dtype=float).reshape(len(ids), w, h) for c in ("y", "yhat"))
    return ids, y, yhat
PREFIX = f"{CATALOG}.{SCHEMA}.pi_cov_{DATASET}_w{W}_s{SEED}"
USER = spark.sql("select current_user() as user").collect()[0]["user"]
LEVELS = [80, 95]
MIN_GROUP = 30
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

# MAGIC %md ## Loaders

# COMMAND ----------


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (mmf-validation)"})
    with urllib.request.urlopen(request, timeout=600) as r:
        return r.read()


TSF_FREQ = {"yearly": "YS", "quarterly": "QS", "monthly": "MS", "weekly": "W", "daily": "D", "hourly": "h",
            "half_hourly": "30min", "minutely": "min", "10_minutes": "10min", "4_seconds": "4s"}


def _tsf_time(value):
    """Monash start timestamps look like '2015-01-01 00-00-01'."""
    if value is None:
        return pd.Timestamp("2000-01-01")
    date, _, clock = value.partition(" ")
    return pd.Timestamp(f"{date} {clock.replace('-', ':')}" if clock else date)


def read_tsf(url: str, sample: int = None, rng=None) -> pd.DataFrame:
    """
    A Monash .tsf file (zipped on Zenodo) as a long frame unique_id, ds, y (plus the series' other attributes);
    '?' values are NaN. With sample, only that many series, drawn at random, are expanded.
    """
    raw = download(url)
    if raw[:2] == b"PK":  # a zip (Zenodo file URLs end in /content)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            raw = z.read([n for n in z.namelist() if n.endswith(".tsf")][0])
    attributes, freq, data = [], None, []
    lines = raw.decode("utf-8", errors="replace").splitlines()
    del raw
    for i, line in enumerate(lines):
        low = line.strip().lower()
        if low.startswith("@attribute"):
            attributes.append(line.split()[1])
        elif low.startswith("@frequency"):
            freq = TSF_FREQ[line.split()[1].lower()]
        elif low.startswith("@data"):
            data = [ln for ln in lines[i + 1:] if ln.strip() and not ln.startswith("#")]
            break
    del lines
    if sample is not None and len(data) > sample:
        data = [data[j] for j in sorted(np.random.default_rng(rng).choice(len(data), sample, replace=False))]
    rows = []
    for line in data:
        parts = line.strip().split(":")
        meta = dict(zip(attributes, parts[:len(attributes)]))
        y = np.array([np.nan if v == "?" else float(v) for v in parts[len(attributes)].split(",")])
        frame = pd.DataFrame({"unique_id": meta.get("series_name", f"T{len(rows)}"),
                              "ds": pd.date_range(_tsf_time(meta.get("start_timestamp")), periods=len(y),
                                                  freq=freq or "D"), "y": y})
        for a in attributes:
            if a not in ("series_name", "start_timestamp"):
                frame[a] = meta.get(a)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


ZENODO = "https://zenodo.org/api/records/{record}/files/{name}.zip/content"


def monash(record, name, sample=None, rng=None, month_end=False, floor=None):
    df = read_tsf(ZENODO.format(record=record, name=name), sample, rng)
    if month_end:
        df["ds"] = df["ds"] + pd.offsets.MonthEnd(0)  # MMF's monthly data uses month-end timestamps
    if floor:
        df["ds"] = df["ds"].dt.floor(floor)  # Monash hourly series start at 00:00:01
    return df


def load_car_parts(rng):
    return monash(4656021, "car_parts_dataset_without_missing_values", month_end=True)


def load_hospital(rng):
    return monash(4656014, "hospital_dataset", month_end=True)


def load_web_traffic(rng):
    return monash(4656075, "kaggle_web_traffic_dataset_without_missing_values", sample=int(1.5 * N_SERIES), rng=rng)


def load_london_smart_meters(rng):
    df = monash(4656091, "london_smart_meters_dataset_without_missing_values", sample=int(1.2 * N_SERIES), rng=rng)
    df["ds"] = df["ds"].dt.normalize()
    return df.groupby(["unique_id", "ds"], as_index=False)["y"].sum()  # half-hourly kWh -> daily kWh


def load_electricity(rng):
    return monash(4656140, "electricity_hourly_dataset", floor="h")


def load_traffic(rng):
    return monash(4656132, "traffic_hourly_dataset", floor="h")


def load_online_retail(rng):
    raw = download("https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        xlsx = z.read([n for n in z.namelist() if n.endswith(".xlsx")][0])
    sheets = pd.read_excel(io.BytesIO(xlsx), sheet_name=None, dtype={"Invoice": str, "StockCode": str},
                           engine="openpyxl")
    df = pd.concat(sheets.values(), ignore_index=True).drop_duplicates()  # the two sheets overlap
    df = df[~df["Invoice"].str.startswith("C") & (df["Quantity"] > 0)]  # no returns
    df = df[df["StockCode"].str.match(r"^\d{5}")]  # products only (not POST, BANK CHARGES, AMAZONFEE...)
    daily = (df.assign(ds=df["InvoiceDate"].dt.normalize()).groupby(["StockCode", "ds"], as_index=False)["Quantity"]
             .sum().rename(columns={"StockCode": "unique_id", "Quantity": "y"}))
    # A dense daily grid from each product's first sale to the last day of the data, zeros on days without sales.
    end = daily["ds"].max()
    frames = []
    for uid, g in daily.groupby("unique_id"):
        days = pd.date_range(g["ds"].min(), end, freq="D")
        frames.append(pd.DataFrame({"unique_id": uid, "ds": days,
                                    "y": g.set_index("ds")["y"].reindex(days, fill_value=0).to_numpy(dtype=float)}))
    out = pd.concat(frames, ignore_index=True)
    sold_days = out[out["y"] > 0].groupby("unique_id").size()
    return out[out["unique_id"].isin(sold_days[sold_days >= 60].index)]  # at least 60 days with sales


def load_tourism(rng):
    from datasetsforecast.hierarchical import HierarchicalData
    Y_df, S_df, _ = HierarchicalData.load("/tmp/hier", "TourismLarge")
    bottom = Y_df[Y_df["unique_id"].isin(S_df.columns)].copy()  # the 304 region x purpose series
    bottom["ds"] = pd.to_datetime(bottom["ds"]) + pd.offsets.MonthEnd(0)
    # Bottom ids are positional: state letter, zone letter, region letter, then the purpose (Hol, Vis, Bus, Oth).
    bottom["state"] = bottom["unique_id"].str[0]
    bottom["zone"] = bottom["unique_id"].str[:2]
    bottom["purpose"] = bottom["unique_id"].str[3:]
    return bottom


def load_epf(rng):
    frames = []
    for market in ("NP", "PJM", "BE", "FR", "DE"):
        df = pd.read_csv(io.BytesIO(download(f"https://zenodo.org/api/records/4624805/files/{market}.csv/content")))
        df = df.iloc[:, :2]  # the timestamp, then the price, in every file (DE's timestamp column has no header)
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])
        # One daily series per market and hour of the day.
        df["market"], df["hour"] = market, df["ds"].dt.hour.map("{:02d}".format)
        df["unique_id"] = market + "_h" + df["hour"]
        df["ds"] = df["ds"].dt.normalize()
        frames.append(df[["unique_id", "ds", "y", "market", "hour"]])
    return pd.concat(frames, ignore_index=True)


def load_fred_md(rng):
    raw = pd.read_csv(io.BytesIO(download(
        "https://files.stlouisfed.org/files/htdocs/fred-md/monthly/current.csv")))
    df = raw.iloc[1:].copy()  # row 0 holds the transformation codes; the values are raw levels
    df["ds"] = pd.to_datetime(df["sasdate"], format="%m/%d/%Y") + pd.offsets.MonthEnd(0)
    long = df.drop(columns="sasdate").melt(id_vars="ds", var_name="unique_id", value_name="y")
    long["y"] = pd.to_numeric(long["y"], errors="coerce")
    return long


def load_m5(rng):
    from datasetsforecast.m5 import M5
    M5.download(directory="/tmp/m5")
    path = "/tmp/m5/m5/datasets"
    calendar = pd.read_csv(f"{path}/calendar.csv", usecols=["date"], parse_dates=["date"])
    calendar["d"] = [f"d_{i + 1}" for i in range(len(calendar))]
    wide = pd.read_csv(f"{path}/sales_train_evaluation.csv")
    wide["unique_id"] = wide["item_id"] + "_" + wide["store_id"]
    wide = wide.sample(n=min(N_SERIES, len(wide)), random_state=rng)
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    keys = wide[["unique_id", "store_id", "cat_id"]]
    Y = wide.melt(id_vars=["unique_id"], value_vars=day_cols, var_name="d", value_name="y")
    Y = Y.merge(calendar, on="d").rename(columns={"date": "ds"}).drop(columns="d")
    Y["y"] = Y["y"].astype(float)
    Y = Y.sort_values(["unique_id", "ds"])
    Y = Y[Y.groupby("unique_id")["y"].cumsum() > 0]  # drop leading zeros
    return Y.merge(keys, on="unique_id")


def load_m4_monthly(rng):
    from datasetsforecast.m4 import M4
    raw, _, _ = M4.load(directory=str(pathlib.Path.home()), group="Monthly")
    lengths = raw.groupby("unique_id").size()
    ids = lengths[lengths >= 96].sample(n=N_SERIES, random_state=rng).index
    frames = []
    for uid, g in raw[raw["unique_id"].isin(ids)].groupby("unique_id"):
        g = g.sort_values("ds")
        frames.append(pd.DataFrame({"unique_id": uid, "y": g["y"].to_numpy(dtype=float),
                                    "ds": pd.date_range(end="2019-12-31", periods=len(g), freq="ME")}))
    return pd.concat(frames, ignore_index=True)


# Each entry: loader(random_state) -> long frame (unique_id, ds, y, natural key columns); freq; horizon h; stride;
# history cap in periods (the last max_len are kept); natural keys; volume (True: sales, counts, demand); the model
# without native intervals (calibrated with conformal intervals).
CROSTON, WINDOW_AVERAGE = "StatsForecastCrostonSBA", "StatsForecastBaselineWindowAverage"
REGISTRY = {
    # Volume targets
    "m5": {"load": load_m5, "freq": "D", "h": 28, "stride": 28, "max_len": 730, "keys": ["store_id", "cat_id"],
           "volume": True, "conformal_model": CROSTON},
    "car_parts": {"load": load_car_parts, "freq": "M", "h": 6, "stride": 3, "max_len": 51, "keys": [],
                  "volume": True, "conformal_model": CROSTON},
    "hospital": {"load": load_hospital, "freq": "M", "h": 12, "stride": 6, "max_len": 84, "keys": [],
                 "volume": True, "conformal_model": WINDOW_AVERAGE},
    "web_traffic": {"load": load_web_traffic, "freq": "D", "h": 28, "stride": 28, "max_len": 365, "keys": [],
                    "volume": True, "conformal_model": WINDOW_AVERAGE},
    "london_smart_meters": {"load": load_london_smart_meters, "freq": "D", "h": 28, "stride": 28, "max_len": 365,
                            "keys": [], "volume": True, "conformal_model": WINDOW_AVERAGE},
    "electricity": {"load": load_electricity, "freq": "H", "h": 24, "stride": 24, "max_len": 24 * 7 * 8, "keys": [],
                    "volume": True, "conformal_model": WINDOW_AVERAGE},
    "online_retail": {"load": load_online_retail, "freq": "D", "h": 14, "stride": 14, "max_len": 730, "keys": [],
                      "volume": True, "conformal_model": CROSTON},
    "tourism": {"load": load_tourism, "freq": "M", "h": 12, "stride": 6, "max_len": 228,
                "keys": ["purpose"], "volume": True, "conformal_model": WINDOW_AVERAGE},
    # Targets that are not volumes
    "m4_monthly": {"load": load_m4_monthly, "freq": "M", "h": 18, "stride": 6, "max_len": 144, "keys": [],
                   "volume": False, "conformal_model": WINDOW_AVERAGE},
    "traffic": {"load": load_traffic, "freq": "H", "h": 24, "stride": 24, "max_len": 24 * 7 * 8, "keys": [],
                "volume": False, "conformal_model": WINDOW_AVERAGE},
    "epf_prices": {"load": load_epf, "freq": "D", "h": 7, "stride": 7, "max_len": 728, "keys": ["market"],
                   "volume": False, "conformal_model": WINDOW_AVERAGE},
    "fred_md": {"load": load_fred_md, "freq": "M", "h": 12, "stride": 6, "max_len": 240, "keys": [],
                "volume": False, "conformal_model": WINDOW_AVERAGE},
}
SET = REGISTRY[DATASET]
H, FREQ = SET["h"], SET["freq"]
MODELS = ["StatsForecastAutoETS", "StatsForecastBaselineSeasonalNaive", SET["conformal_model"]]

# COMMAND ----------

# MAGIC %md ## Data, with the last horizon of each series held out

# COMMAND ----------

Y = SET["load"](SEED)
Y = Y.dropna(subset=["y"]).sort_values(["unique_id", "ds"]).reset_index(drop=True)
Y = Y[Y.groupby("unique_id").cumcount(ascending=False) < SET["max_len"]]
need = H + (H + (W - 1) * SET["stride"]) + 2 * {"H": 24, "D": 7, "W": 52, "M": 12}[FREQ]
lengths = Y.groupby("unique_id").size()
Y = Y[Y["unique_id"].isin(lengths[lengths >= need].index)]
ids = pd.Series(Y["unique_id"].unique())
if len(ids) > N_SERIES:
    Y = Y[Y["unique_id"].isin(ids.sample(n=N_SERIES, random_state=SEED))]
step = Y.groupby("unique_id").cumcount(ascending=False)  # 0 for the last observation
train, test = Y[step >= H], Y[step < H]
keys = [k for k in SET["keys"] if k in Y.columns]
# run_forecast reads a three-column table; the calibration also gets the natural keys, as group columns.
spark.createDataFrame(train[["unique_id", "ds", "y"]]).write.mode("overwrite").option(
    "overwriteSchema", "true").saveAsTable(f"{PREFIX}_train")
calibration_train = spark.table(f"{PREFIX}_train")
if keys:
    key_table = Y.drop_duplicates("unique_id")[["unique_id", *keys]].astype(str)
    calibration_train = calibration_train.join(spark.createDataFrame(key_table), on="unique_id", how="left")
actual = {u: g.sort_values("ds")["y"].to_numpy() for u, g in test.groupby("unique_id")}
key_of = (Y.drop_duplicates("unique_id").set_index("unique_id")[keys].astype(str).agg("|".join, axis=1)
          if keys else None)
print(f"{DATASET}: {train['unique_id'].nunique()} series, horizon {H}, {W} backtest windows, keys {keys}")

# COMMAND ----------

# MAGIC %md ## Forecasts with native intervals

# COMMAND ----------

if REUSE:
    run_id = spark.table(f"{PREFIX}_evaluation_output").orderBy(F.col("run_date").desc()).first()["run_id"]
    timings = {}
for t in ("evaluation_output", "scoring_output") if not REUSE else ():
    spark.sql(f"DROP TABLE IF EXISTS {PREFIX}_{t}")
t0 = time.time()
run_id = run_id if REUSE else run_forecast(
    spark=spark, train_data=f"{PREFIX}_train", scoring_data=f"{PREFIX}_train",
    scoring_output=f"{PREFIX}_scoring_output", evaluation_output=f"{PREFIX}_evaluation_output",
    group_id="unique_id", date_col="ds", target="y", freq=FREQ, prediction_length=H,
    backtest_length=H + (W - 1) * SET["stride"], stride=SET["stride"], metric="smape",
    train_predict_ratio=1, active_models=MODELS,
    experiment_path=f"/Users/{USER}/mmf_pi_cov/{DATASET}", use_case_name=f"pi_cov_{DATASET}",
    prediction_intervals={"enabled": True, "levels": LEVELS, "output_format": "both"},
)
timings = timings if REUSE else {"run_forecast": round(time.time() - t0, 1)}

# COMMAND ----------

# MAGIC %md ## Calibration, one per pooling

# COMMAND ----------

CONFIGS = {"default": {}, "abc_xyz": {"pool": "group", "group_col": "auto"},
           "sb_class": {"pool": "group", "group_col": "sb_class"}}
if keys:
    CONFIGS["keys"] = {"pool": "group", "group_col": keys}
# The smooth floor of each series' scale, sigma = sqrt(MAE^2 + (epsilon level)^2) (coverage.scale_floor).
SCALE_FLOORS = (0.01, 0.03, 0.05)
for eps in SCALE_FLOORS:
    CONFIGS[f"floor_{str(eps).replace('.', 'p')}"] = {"coverage": {"scale_floor": eps}}
# The scale floored at each series' backtest MAE (coverage.backtest_scale_floor), without and with the 0.03 floor.
CONFIGS["bt_floor"] = {"coverage": {"scale_floor": 0.0, "backtest_scale_floor": 1.0}}
CONFIGS["bt_floor_0p03"] = {"coverage": {"scale_floor": 0.03, "backtest_scale_floor": 1.0}}
# A fraction c of the backtest MAE: the floor binds only where the backtest is 1 / c times rougher than the history.
for c in (0.5, 0.75):
    CONFIGS[f"bt_{str(c).replace('.', 'p')}"] = {"coverage": {"scale_floor": 0.03, "backtest_scale_floor": c}}
calibration, merged = {}, {}
for name, kwargs in CONFIGS.items():
    # With reuse, a configuration whose tables an earlier run wrote is read, not calibrated again.
    if REUSE and spark.catalog.tableExists(f"{PREFIX}_{name}_scoring_output_intervals"):
        pools = spark.table(f"{PREFIX}_{name}_evaluation_output_calibration").select("model", "unique_id", "pool_key") \
            .distinct().toPandas()
        merged[name] = {m: round(float((g["pool_key"] == "__other__").mean()), 3) for m, g in pools.groupby("model")}
        continue
    for t in ("evaluation_output_calibration", "evaluation_output_interval_metrics", "scoring_output_intervals"):
        spark.sql(f"DROP TABLE IF EXISTS {PREFIX}_{name}_{t}")
    t0 = time.time()
    out = calibrate_intervals(
        spark, train_data=calibration_train, evaluation_output=f"{PREFIX}_evaluation_output",
        scoring_output=f"{PREFIX}_scoring_output", output_prefix=f"{PREFIX}_{name}", freq=FREQ,
        settings={"levels": LEVELS, "output_format": "lo_hi", **kwargs})
    timings[f"calibrate_{name}"] = round(time.time() - t0, 1)
    calibration[name] = {m: {k: s.get(k) for k in ("methods", "coverage", "error")} for m, s in out["models"].items()}
    pools = spark.table(f"{PREFIX}_{name}_evaluation_output_calibration").select("model", "unique_id", "pool_key") \
        .distinct().toPandas()
    merged[name] = {m: round(float((g["pool_key"] == "__other__").mean()), 3) for m, g in pools.groupby("model")}
print(json.dumps(calibration, indent=1))

# COMMAND ----------

# MAGIC %md ## Held-out scores

# COMMAND ----------

# The abc_xyz run pools by the ABC x XYZ classes, so its rows carry them (the other runs leave them NULL). Its sigma
# is the default run's: the two differ only in their pools.
classes = (spark.table(f"{PREFIX}_abc_xyz_evaluation_output_calibration")
           .select("unique_id", "sigma", F.concat("abc_class", "xyz_class").alias("abc_xyz"), "sb_class")
           .distinct().toPandas().drop_duplicates("unique_id").set_index("unique_id"))
classes["sigma_decile"] = (pd.qcut(classes["sigma"].rank(method="first"), 10, labels=False) + 1).astype(str)
if keys:
    classes["keys"] = key_of.reindex(classes.index)
GROUPINGS = ["abc_xyz", "sigma_decile", "sb_class"] + (["keys"] if keys else [])
point = spark.table(f"{PREFIX}_scoring_output").filter(F.col("run_id") == run_id).select(
    "unique_id", "model", "y").toPandas().set_index(["model", "unique_id"])["y"]


def per_series(frame):
    """Per-series held-out coverage, MSIS and width of each level, the point forecast's scaled error, and WIS."""
    rows = []
    for r in frame.itertuples(index=False):
        y = actual.get(r.unique_id)
        if y is None or len(y) != H or r.unique_id not in classes.index:
            continue
        s = classes.at[r.unique_id, "sigma"]
        row, ok = {"unique_id": r.unique_id, "model": r.model}, True
        for lv in LEVELS:
            lo, hi = getattr(r, f"y_lo_{lv}"), getattr(r, f"y_hi_{lv}")
            if lo is None or hi is None:
                ok = False
                break
            lo, hi, a = np.asarray(lo), np.asarray(hi), 1 - lv / 100
            row[f"coverage_{lv}"] = np.mean((y >= lo) & (y <= hi))
            row[f"msis_{lv}"] = np.mean((hi - lo) + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - hi, 0)) / s
            row[f"width_{lv}"] = np.mean(hi - lo) / s
        if not ok:
            continue
        yhat = point.get((r.model, r.unique_id))
        row["scaled_ae"] = np.mean(np.abs(y - np.asarray(yhat))) / s if yhat is not None else np.nan
        row["wis"] = (0.5 * row["scaled_ae"] + sum((1 - lv / 100) / 2 * row[f"msis_{lv}"] for lv in LEVELS)) \
            / (len(LEVELS) + 0.5)
        rows.append(row)
    return pd.DataFrame(rows).join(classes, on="unique_id") if rows else pd.DataFrame()


def worst_gap(df, grouping, lv):
    """Largest shortfall of a group's coverage below nominal, over groups of at least MIN_GROUP series."""
    g = df.groupby(grouping)[f"coverage_{lv}"].agg(["mean", "size"])
    g = g[g["size"] >= MIN_GROUP]
    return round(float(max(0.0, lv / 100 - g["mean"].min())), 4) if len(g) else None


def summarize(df):
    out = {}
    if df.empty:
        return out
    for model, g in df.groupby("model"):
        res = {"series": int(len(g)), "wis": round(float(g["wis"].mean()), 4)}
        for lv in LEVELS:
            res[str(lv)] = {
                "coverage": round(float(g[f"coverage_{lv}"].mean()), 4),
                "msis": round(float(g[f"msis_{lv}"].mean()), 4),
                "width": round(float(g[f"width_{lv}"].mean()), 4),
                "share_below_nominal_by_10": round(float((g[f"coverage_{lv}"] < lv / 100 - 0.10).mean()), 4),
                "worst_gap": {gr: worst_gap(g, gr, lv) for gr in GROUPINGS},
                "by_group": {gr: {str(k): [round(float(v["mean"]), 3), int(v["size"])] for k, v in
                                  g.groupby(gr)[f"coverage_{lv}"].agg(["mean", "size"]).iterrows()}
                             for gr in GROUPINGS},
            }
        out[model] = res
    return out


def bootstrap(df, base, rng):
    """95% bootstrap intervals over series of the paired differences (configuration - default), per model."""
    out = {}
    if df.empty:
        return out
    for model, g in df.groupby("model"):
        b = base[base["model"] == model].set_index("unique_id")
        g = g.set_index("unique_id").join(b[[c for c in b.columns if c.startswith(("coverage_", "wis"))]],
                                          rsuffix="_base", how="inner")
        if g.empty:
            continue
        n = len(g)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        res = {}
        for metric in [f"coverage_{lv}" for lv in LEVELS] + ["wis"]:
            d = (g[metric] - g[f"{metric}_base"]).to_numpy()
            means = d[idx].mean(axis=1)
            res[metric] = [round(float(d.mean()), 4), round(float(np.quantile(means, 0.025)), 4),
                           round(float(np.quantile(means, 0.975)), 4)]
        for grouping in ("abc_xyz", "sigma_decile"):
            labels = g[grouping].to_numpy()
            for lv in LEVELS:
                cov, cov_b, gaps = g[f"coverage_{lv}"].to_numpy(), g[f"coverage_{lv}_base"].to_numpy(), []
                for row in idx[:200]:  # the worst-group gap is costlier: 200 resamples
                    agg = pd.DataFrame({"k": labels[row], "c": cov[row], "b": cov_b[row]}).groupby("k").agg(
                        c=("c", "mean"), b=("b", "mean"), n=("c", "size"))
                    agg = agg[agg["n"] >= MIN_GROUP]
                    if len(agg):
                        gaps.append(max(0.0, lv / 100 - agg["c"].min()) - max(0.0, lv / 100 - agg["b"].min()))
                if gaps:
                    res[f"worst_gap_{grouping}_{lv}"] = [round(float(np.mean(gaps)), 4),
                                                         round(float(np.quantile(gaps, 0.025)), 4),
                                                         round(float(np.quantile(gaps, 0.975)), 4)]
        out[model] = res
    return out


cols = ["unique_id", "model", *[f"y_{s}_{lv}" for lv in LEVELS for s in ("lo", "hi")]]
frames = {"native": per_series(spark.table(f"{PREFIX}_scoring_output").filter(F.col("run_id") == run_id)
                               .select(*cols).toPandas())}
for name in CONFIGS:
    frames[name] = per_series(spark.table(f"{PREFIX}_{name}_scoring_output_intervals").select(*cols).toPandas())


def ff_frames():
    """FoundationForecast's ConformalIntervals on the same backtest: per series and step, quantiles of its own
    absolute errors (conformal_error: yhat +- q_L; conformal_distribution: quantiles of yhat +- e), np.quantile."""
    ev = spark.table(f"{PREFIX}_evaluation_output").filter(
        (F.col("run_id") == run_id) & (F.col("metric_name") == "smape")).select(
        "unique_id", "model", "backtest_window_start_date", "forecast", "actual")
    out = {}
    for model in sorted(r["model"] for r in ev.select("model").distinct().collect()):
        cube_ids, cube_y, cube_yhat = backtest_arrays(ev.filter(F.col("model") == model))
        keep = [i for i, u in enumerate(cube_ids) if (model, u) in point.index]
        ids = cube_ids[keep]
        e = np.abs(cube_y[keep] - cube_yhat[keep])  # (N, W, H)
        yhat = np.stack([np.asarray(point.loc[(model, u)], dtype=float) for u in ids])
        for n_windows in sorted({2, e.shape[1]}):
            sub_e = e[:, -n_windows:, :]
            tag = "" if n_windows == e.shape[1] else "_w2"
            paths = np.concatenate([yhat[:, None, :] - sub_e, yhat[:, None, :] + sub_e], axis=1)
            for method in ("error", "dist"):
                bounds = {}
                for lv in LEVELS:
                    a = 1 - lv / 100
                    if method == "error":
                        q = np.quantile(sub_e, lv / 100, axis=1)
                        bounds[lv] = (yhat - q, yhat + q)
                    else:
                        bounds[lv] = (np.quantile(paths, a / 2, axis=1), np.quantile(paths, 1 - a / 2, axis=1))
                frame = pd.DataFrame({"unique_id": ids, "model": model})
                for lv, (lo, hi) in bounds.items():
                    frame[f"y_lo_{lv}"], frame[f"y_hi_{lv}"] = list(lo), list(hi)
                out.setdefault(f"ff_{method}{tag}", []).append(frame)
    return {name: per_series(pd.concat(parts, ignore_index=True)) for name, parts in out.items()}


PROFILE_FLOOR, KAPPA = 0.1, 10


def profile_quantiles(e, lv, lam):
    """
    q_lo, q_hi (N, H) of the default conformal fit (coverage.target "series", one pool) on scores e (N, W, H) at
    level lv, in three forms of the pool's step profile applied to each series' steps-pooled tail s: ratio, the
    former form, lam s g(k) / all + (1 - lam) g(k) (all guarded at |all| > 1e-9); floor, the same with all floored
    at PROFILE_FLOOR x the pool's spread (keeping its sign) and the ratio clipped at 0 (conformal.step_ratio since);
    additive, g(k) + lam (s - all), the form of CQR. g(k) is the pool's tail at step k and all its tail over all
    steps. Also returns how often the floor and the clip apply.
    """
    n, w, h = e.shape
    g_lo, g_hi, _ = conformal.tail_quantiles(e.reshape(-1, h), lv)          # (H,): the pool per step
    all_lo, all_hi, _ = conformal.tail_quantiles(e.reshape(-1), lv)        # the pool over all steps
    s_lo, s_hi, _ = conformal.tail_quantiles(e.reshape(n, -1).T, lv)        # (N,): each series over its steps
    all_lo, all_hi = float(all_lo), float(all_hi)
    q = {}
    r_lo = g_lo / all_lo if abs(all_lo) > 1e-9 else np.ones(h)
    r_hi = g_hi / all_hi if abs(all_hi) > 1e-9 else np.ones(h)
    q["ratio"] = (lam * s_lo[:, None] * r_lo + (1 - lam) * g_lo, lam * s_hi[:, None] * r_hi + (1 - lam) * g_hi)
    spread = max(all_hi - all_lo, 1e-9)
    den_lo = (np.sign(all_lo) or -1.0) * max(abs(all_lo), PROFILE_FLOOR * spread)
    den_hi = (np.sign(all_hi) or 1.0) * max(abs(all_hi), PROFILE_FLOOR * spread)
    f_lo, f_hi = np.clip(g_lo / den_lo, 0.0, None), np.clip(g_hi / den_hi, 0.0, None)
    q["floor"] = (lam * s_lo[:, None] * f_lo + (1 - lam) * g_lo, lam * s_hi[:, None] * f_hi + (1 - lam) * g_hi)
    q["additive"] = (g_lo + lam * (s_lo - all_lo)[:, None], g_hi + lam * (s_hi - all_hi)[:, None])
    triggers = {
        "all_lo": round(all_lo, 4), "all_hi": round(all_hi, 4),
        "floor_lo": bool(abs(all_lo) < PROFILE_FLOOR * spread), "floor_hi": bool(abs(all_hi) < PROFILE_FLOOR * spread),
        "negative_ratio_steps_lo": int((r_lo < 0).sum()), "negative_ratio_steps_hi": int((r_hi < 0).sum()),
        "ratio_range_lo": [round(float(r_lo.min()), 3), round(float(r_lo.max()), 3)],
        "ratio_range_hi": [round(float(r_hi.min()), 3), round(float(r_hi.max()), 3)],
    }
    return q, triggers


def profile_frames():
    """The forms of profile_quantiles for every model (method conformal), held out; and their triggers."""
    rows = spark.table(f"{PREFIX}_default_evaluation_output_calibration").filter(F.col("clip_lower").isNotNull()) \
        .select("clip_lower").limit(1).collect()
    clip = float(rows[0][0]) if rows else None
    ev = spark.table(f"{PREFIX}_evaluation_output").filter(
        (F.col("run_id") == run_id) & (F.col("metric_name") == "smape")).select(
        "unique_id", "model", "backtest_window_start_date", "forecast", "actual")
    out, triggers = {}, {}
    for model in sorted(r["model"] for r in ev.select("model").distinct().collect()):
        cube_ids, cube_y, cube_yhat = backtest_arrays(ev.filter(F.col("model") == model))
        keep = [i for i, u in enumerate(cube_ids) if (model, u) in point.index and u in classes.index]
        ids = cube_ids[keep]
        sigma = classes.loc[ids, "sigma"].to_numpy(dtype=float)
        e = (cube_y[keep] - cube_yhat[keep]) / sigma[:, None, None]
        lam = e.shape[1] / (e.shape[1] + KAPPA)
        yhat = np.stack([np.asarray(point.loc[(model, u)], dtype=float) for u in ids])
        bounds = {v: {} for v in ("ratio", "floor", "additive")}
        triggers[model] = {}
        for lv in LEVELS:
            q, triggers[model][str(lv)] = profile_quantiles(e, lv, lam)
            for v, (ql, qh) in q.items():
                bounds[v][lv] = conformal.finalize_bounds(yhat + sigma[:, None] * ql, yhat + sigma[:, None] * qh, clip)
        for v, by_level in bounds.items():
            frame = pd.DataFrame({"unique_id": ids, "model": model})
            for lv, (lo, hi) in by_level.items():
                frame[f"y_lo_{lv}"], frame[f"y_hi_{lv}"] = list(lo), list(hi)
            out.setdefault(f"profile_{v}", []).append(frame)
    return {name: per_series(pd.concat(parts, ignore_index=True)) for name, parts in out.items()}, triggers


frames.update(ff_frames())
profiles, step_profile = profile_frames()
frames.update(profiles)
rng = np.random.default_rng(SEED)
results = {name: summarize(df) for name, df in frames.items()}
paired = {name: bootstrap(df, frames["default"], rng) for name, df in frames.items() if name != "default"}
for name in ("profile_floor", "profile_additive"):
    paired[f"{name}_vs_ratio"] = bootstrap(frames[name], frames["profile_ratio"], rng)

def scale_ratios():
    """
    The distribution of each series' scale relative to its level, MAE / mean |y| over the history the calibration
    uses (coverage.scale_floor 0): which series a floor epsilon changes (by 5% or more below 3 epsilon).
    """
    train = spark.table(f"{PREFIX}_train").select(F.col("unique_id").cast("string").alias("unique_id"),
                                                  F.to_timestamp("ds").alias("ds"), F.col("y").cast("double"))
    first = (spark.table(f"{PREFIX}_evaluation_output").filter(F.col("run_id") == run_id)
             .groupBy("unique_id").agg(F.min("backtest_window_start_date").alias("_first_window")))
    feats = calibration_spark.series_features(train, first, "unique_id", "ds", "y", SEASON_LENGTH[FREQ],
                                              FEATURE_PERIODS[FREQ]).toPandas()
    feats = feats[feats["level"] > 0]
    ratio = (feats["sigma"] / feats["level"]).to_numpy(dtype=float)
    out = {"series": int(len(ratio)),
           "quantiles": {str(q): round(float(np.quantile(ratio, q)), 5) for q in (0.001, 0.01, 0.05, 0.25, 0.5)}}
    for eps in SCALE_FLOORS:
        out[f"share_changed_5pct_{eps}"] = round(float(np.mean(ratio < 3 * eps)), 4)
        out[f"share_below_{eps}"] = round(float(np.mean(ratio < eps)), 4)
    return out


scale_ratio = scale_ratios()
print(json.dumps(scale_ratio, indent=1))


for lv in LEVELS:
    print(f"--- level {lv}: coverage / msis / worst ABC x XYZ gap")
    for name, res in results.items():
        print(name.ljust(9), {m: (v[str(lv)]["coverage"], v[str(lv)]["msis"], v[str(lv)]["worst_gap"]["abc_xyz"])
                              for m, v in res.items()})

# COMMAND ----------

dbutils.notebook.exit(json.dumps({
    "dataset": DATASET, "volume": SET["volume"], "keys": keys, "series": int(train["unique_id"].nunique()), "h": H,
    "windows": W, "seed": SEED, "run_id": run_id, "timings": timings, "calibration": calibration,
    "merged_into_other": merged, "heldout": results, "paired_vs_default": paired, "step_profile": step_profile,
    "scale_ratio": scale_ratio},
    default=str))
