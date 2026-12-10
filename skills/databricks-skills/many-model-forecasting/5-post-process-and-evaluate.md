# Post-Process and Evaluate

> ⛔ **MANDATORY:** If you have not read [SKILL.md](SKILL.md) yet, read it now before proceeding. Do NOT take any action until you have read both SKILL.md and this file in full.

**Slash command:** `/post-process-and-evaluate`

Calculates multiple accuracy metrics, performs best-model selection per series,
and formats results for business consumption.

**Forecast problem brief (`{forecast_problem_brief}`):** Carry from Skill 1 / Skill 2. When narrating outcomes and **business-ready** summaries (Step 6), interpret metrics and recommendations in light of the brief — what `y` represents, the stated use case, and horizon — rather than generic accuracy language alone.

## Preconditions

> ⛔ **Verify before starting this skill.** If preconditions are missing, do NOT improvise — route the user back.

| Precondition | How to verify | If missing |
|---|---|---|
| `{catalog}.{schema}.{use_case}_evaluation_output` exists and is populated | `SELECT COUNT(*) FROM ...` | Go back to **Skill 4 (`/execute-mmf-forecast`)** — jobs must finish first |
| `{catalog}.{schema}.{use_case}_scoring_output` exists and is populated | `SELECT COUNT(*) FROM ...` | Go back to **Skill 4** |
| `{forecast_problem_brief}` is in conversation context | Check prior turns | Reconfirm with the user before generating the business summary |

If the Skill 4 jobs are still running, tell the user and wait — do not run partial post-processing.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `catalog` | Ask user | Unity Catalog name |
| `schema` | Ask user | Schema name |
| `use_case` | From Skill 1 | Use case name (prefixes all table names) |
| `metric` | `smape` | Primary evaluation metric |
| `evaluation_table` | `{use_case}_evaluation_output` | Evaluation output from Skill 4 |
| `scoring_table` | `{use_case}_scoring_output` | Scoring output from Skill 4 |

## Steps

### ⛔ STOP GATE — Step 0: Ask for catalog and schema

**Always ask the user for catalog and schema. Do NOT assume or reuse values.**

```
AskUserQuestion:
  "Which catalog and schema contain the forecast outputs?
   • Catalog: (e.g., main, ml_dev)
   • Schema:  (e.g., default, forecasting)
   • Use case name: (e.g., m4, rossmann)"
```

**Do NOT proceed until the user provides catalog, schema, and use case name.**

### Step 0a: Confirm project folder

Call `get_current_user()` to obtain `{full_email}`.

If `{project_folder}` and `{notebook_base_path}` were already confirmed in a previous skill, reuse them. If not known, ask:

```
AskUserQuestion:
  "Where are the project notebooks stored?

   (a) Use an existing folder — provide the folder name (e.g. 'my-project')
   (b) Use default — /Users/{full_email}/{use_case}/notebooks/

  Options: [free text — user picks (a) or (b)]"
```

**WAIT for the user to respond.**

Set:
- `{project_folder}` = user-provided name, or `{use_case}` if they pick (b)
- `{notebook_base_path}` = `/Users/{full_email}/{project_folder}/notebooks`

### Step 0b: Read non-forecastable strategy from pipeline config

Check if `{use_case}_pipeline_config` exists:

```sql
SELECT non_forecastable_strategy, fallback_method, non_forecastable_models,
       n_forecastable, n_non_forecastable
FROM {catalog}.{schema}.{use_case}_pipeline_config
WHERE use_case = '{use_case}'
```

If the table does not exist, treat strategy as `include`. The strategy determines which tables to look for and how to merge results.

### Step 1: Verify outputs exist

```sql
SELECT COUNT(*) AS eval_count FROM {catalog}.{schema}.{use_case}_evaluation_output
```
```sql
SELECT COUNT(*) AS score_count FROM {catalog}.{schema}.{use_case}_scoring_output
```

If either table is empty or missing, instruct the user to run `/execute-mmf-forecast` first.

If `separate_job` strategy, also verify non-forecastable outputs:
```sql
SELECT COUNT(*) AS nf_eval_count FROM {catalog}.{schema}.{use_case}_nf_evaluation_output
```
```sql
SELECT COUNT(*) AS nf_score_count FROM {catalog}.{schema}.{use_case}_nf_scoring_output
```

If `fallback` strategy, verify fallback outputs:
```sql
SELECT COUNT(*) AS fallback_count FROM {catalog}.{schema}.{use_case}_scoring_output_non_forecastable
```

### Step 2: Compute multi-metric evaluation

Calculate the primary metric and WAPE from the stored `forecast` and `actual` arrays. Use each model's latest `run_id`, the same runs Step 3 selects from (`evaluation_output` is append-mode and keeps older runs):

```sql
WITH latest_run_per_model AS (
  SELECT model, run_id
  FROM (
    SELECT model, run_id,
           ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC, run_id DESC) AS rn
    FROM (
      SELECT DISTINCT model, run_id, run_date
      FROM {catalog}.{schema}.{use_case}_evaluation_output
    )
  )
  WHERE rn = 1
)
SELECT
    e.unique_id,
    e.model,
    AVG(e.metric_value) AS avg_primary_metric,
    AVG(
      AGGREGATE(
        TRANSFORM(
          ARRAYS_ZIP(forecast, actual),
          x -> ABS(x.actual - x.forecast)
        ), CAST(0.0 AS DOUBLE), (acc, x) -> acc + x
      ) /
      NULLIF(AGGREGATE(
        TRANSFORM(actual, x -> ABS(x)),
        CAST(0.0 AS DOUBLE), (acc, x) -> acc + x
      ), 0)
    ) AS wape
FROM {catalog}.{schema}.{use_case}_evaluation_output AS e
INNER JOIN latest_run_per_model AS lr
  ON e.model = lr.model AND e.run_id = lr.run_id
GROUP BY e.unique_id, e.model
```

Step 5 uses the same WAPE formula for the summary table.

### Step 2b: Coverage of the prediction intervals (only if prediction intervals were enabled)

Check whether Skill 4 enabled prediction intervals (Step 1d): `{use_case}_evaluation_output` has a
`forecast_quantiles` column. If it does not, skip to Step 3.

A band can cover more or fewer actuals than its level says. Measure its coverage on the backtest, which is out of
sample (each window is forecast from the history before it): the share of backtest actuals inside each band, to
compare with its level (80% for the 80% band). Like Step 2, read each model's latest run only. The query below is for the default levels
80 and 95, whose quantile keys are `"0.1"`/`"0.9"` and `"0.025"`/`"0.975"`; for another level `L`, the keys are
`(100 - L) / 200` and `1 - (100 - L) / 200` (e.g. `"0.05"`/`"0.95"` for 90). Models without intervals have
NULL `forecast_quantiles` and are left out; a level the model has no quantiles for (e.g. 95% for Chronos-Bolt or
TimesFM) shows NULL coverage. Under `separate_job`, run it again on `{use_case}_nf_evaluation_output`.

```sql
WITH latest AS (
  SELECT model, run_id FROM (
    SELECT model, run_id, ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC, run_id DESC) AS rn
    FROM (SELECT DISTINCT model, run_id, run_date FROM {catalog}.{schema}.{use_case}_evaluation_output))
  WHERE rn = 1),
points AS (
  SELECT e.model, a,
         try_element_at(e.forecast_quantiles, '0.1')[k] AS lo_80, try_element_at(e.forecast_quantiles, '0.9')[k] AS hi_80,
         try_element_at(e.forecast_quantiles, '0.025')[k] AS lo_95, try_element_at(e.forecast_quantiles, '0.975')[k] AS hi_95
  FROM {catalog}.{schema}.{use_case}_evaluation_output e
  JOIN latest l ON e.model = l.model AND e.run_id = l.run_id
  LATERAL VIEW posexplode(e.actual) p AS k, a
  WHERE e.forecast_quantiles IS NOT NULL AND e.metric_name = '{metric}')
SELECT model,
       ROUND(AVG(CASE WHEN lo_80 IS NULL OR hi_80 IS NULL THEN NULL
                      WHEN a BETWEEN lo_80 AND hi_80 THEN 1.0 ELSE 0.0 END), 3) AS coverage_80,
       ROUND(AVG(CASE WHEN lo_95 IS NULL OR hi_95 IS NULL THEN NULL
                      WHEN a BETWEEN lo_95 AND hi_95 THEN 1.0 ELSE 0.0 END), 3) AS coverage_95,
       COUNT(*) AS points
FROM points
GROUP BY model
ORDER BY model
```

Report to the user, per model and level, the coverage next to the level. Tell them a gap is expected: bands that
cover more than their level are too wide, bands that cover less are too narrow. With few backtest windows, the
coverage itself is noisy.

### Step 2c: Coverage of the calibrated intervals (only if the calibration job ran)

Check whether Skill 4 calibrated the intervals (Step 1d option (d)): the table
`{use_case}_evaluation_output_interval_metrics` exists. If it does not, skip to Step 3.

**First, check that the calibration is current.** The calibration job calibrates the latest run of each model; if a
forecast job ran again after it, its intervals belong to an older run. List the models whose latest forecast run has
no calibration:

```sql
WITH latest_forecast AS (
  SELECT model, run_id FROM (
    SELECT model, run_id, ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC, run_id DESC) AS rn
    FROM (SELECT DISTINCT model, run_id, run_date FROM {catalog}.{schema}.{use_case}_evaluation_output))
  WHERE rn = 1),
calibrated AS (SELECT DISTINCT model, run_id FROM {catalog}.{schema}.{use_case}_evaluation_output_calibration)
SELECT f.model, f.run_id AS latest_forecast_run
FROM latest_forecast f
LEFT ANTI JOIN calibrated c ON f.model = c.model AND f.run_id = c.run_id
```

If it returns rows, tell the user and offer to run `{use_case}_calibrate_intervals_{username}` again (it does not
rerun the models) before reporting.

**Then report the metrics of each model's latest calibration.** They are **out of sample**: each backtest window is
scored with intervals calibrated on the other windows. Compare `coverage_<L>` with the level `L/100`, and with
the coverage of the models' own bands from Step 2b (`native_coverage_<L>` here). `miss_lo_<L>` and `miss_hi_<L>` are the shares of
actuals below the lower and above the upper bound (`coverage + miss_lo + miss_hi = 1`): when coverage falls short,
the larger one shows which tail misses. `msis_<L>` is the interval score scaled by the series' seasonal-naive error,
and `wis` the weighted interval score over all levels; lower is better at equal coverage, so compare models on `wis`.
Its point term uses the point forecast, not the median, so do not compare `wis` with published WIS values.
`native_wis` exists only when a model has quantiles for every level. Under `separate_job`, run the queries
again on the `{use_case}_nf_*` tables.

```sql
WITH latest AS (
  SELECT model, run_id, calibration_date FROM (
    SELECT model, run_id, calibration_date,
           ROW_NUMBER() OVER (PARTITION BY model ORDER BY calibration_date DESC, run_date DESC) AS rn
    FROM (SELECT DISTINCT model, run_id, run_date, calibration_date
          FROM {catalog}.{schema}.{use_case}_evaluation_output_interval_metrics))
  WHERE rn = 1)
SELECT m.model, m.metric_name, ROUND(AVG(m.metric_value), 3) AS value, COUNT(DISTINCT m.unique_id) AS series
FROM {catalog}.{schema}.{use_case}_evaluation_output_interval_metrics AS m
JOIN latest AS l ON m.model = l.model AND m.run_id = l.run_id AND m.calibration_date = l.calibration_date
WHERE m.metric_name RLIKE '^(native_)?(coverage|msis|miss_lo|miss_hi)_|^(native_)?wis$'
GROUP BY m.model, m.metric_name
ORDER BY m.model, m.metric_name
```

And the method used for each model and level (CQR on the models' own bands, or conformal from the backtest errors for
models, or levels, without quantiles):

```sql
WITH latest AS (
  SELECT model, run_id, calibration_date FROM (
    SELECT model, run_id, calibration_date,
           ROW_NUMBER() OVER (PARTITION BY model ORDER BY calibration_date DESC, run_date DESC) AS rn
    FROM (SELECT DISTINCT model, run_id, run_date, calibration_date
          FROM {catalog}.{schema}.{use_case}_evaluation_output_calibration))
  WHERE rn = 1)
SELECT c.model, c.level, c.method, c.score, c.coverage_target, COUNT(DISTINCT c.unique_id) AS series,
       MAX(c.n_windows) AS backtest_windows
FROM {catalog}.{schema}.{use_case}_evaluation_output_calibration AS c
JOIN latest AS l ON c.model = l.model AND c.run_id = l.run_id AND c.calibration_date = l.calibration_date
GROUP BY c.model, c.level, c.method, c.score, c.coverage_target
ORDER BY c.model, c.level
```

Report to the user, per model and level: the calibrated coverage next to the level and to the coverage of
Step 2b, the method, and the models ranked by `wis`. A model 5 or more points below its level usually has too few
backtest windows (suggest Step 1b option (b) or (c) of Skill 4); a few points off on its own is expected noise.
Report coverage per group (`pool_key` of the calibration table) only if the calibration pooled by group
(`pool="group"`).

### Step 2d: Compare one pool with ABC x XYZ (only if Skill 4 ran the comparison)

Skill 4 Step 3f can calibrate the same forecasts twice: with one pool (`{use_case}_*` tables) and with ABC x XYZ pools
(`{use_case}_abcxyz_*` tables). If `{use_case}_abcxyz_evaluation_output_interval_metrics` does not exist, skip this
step. Check that both calibrated the same forecast run of each model (`run_id`), as in Step 2c.

**Mean coverage at each level and mean WIS, per pooling and model** (each model's latest calibration):

```sql
WITH m AS (
  SELECT 'marginal' AS pooling, model, unique_id, metric_name, metric_value, run_id, calibration_date
  FROM {catalog}.{schema}.{use_case}_evaluation_output_interval_metrics
  UNION ALL
  SELECT 'abc_xyz' AS pooling, model, unique_id, metric_name, metric_value, run_id, calibration_date
  FROM {catalog}.{schema}.{use_case}_abcxyz_evaluation_output_interval_metrics),
latest AS (
  SELECT pooling, model, run_id, calibration_date FROM (
    SELECT pooling, model, run_id, calibration_date,
           ROW_NUMBER() OVER (PARTITION BY pooling, model ORDER BY calibration_date DESC) AS rn
    FROM (SELECT DISTINCT pooling, model, run_id, calibration_date FROM m))
  WHERE rn = 1)
SELECT m.pooling, m.model, m.metric_name, ROUND(AVG(m.metric_value), 4) AS value
FROM m JOIN latest AS l USING (pooling, model, run_id, calibration_date)
WHERE m.metric_name RLIKE '^coverage_|^wis$'
GROUP BY m.pooling, m.model, m.metric_name
ORDER BY m.model, m.metric_name, m.pooling
```

**The worst ABC x XYZ group of each pooling.** Both poolings are scored on the same groups: the ABC x XYZ class of each
series (`pool_key` of the `abcxyz` calibration; `__other__` holds the merged small classes). Only groups of 30 series or
more count:

```sql
WITH m AS (
  SELECT 'marginal' AS pooling, model, unique_id, metric_name, metric_value, run_id, calibration_date
  FROM {catalog}.{schema}.{use_case}_evaluation_output_interval_metrics
  UNION ALL
  SELECT 'abc_xyz' AS pooling, model, unique_id, metric_name, metric_value, run_id, calibration_date
  FROM {catalog}.{schema}.{use_case}_abcxyz_evaluation_output_interval_metrics),
latest AS (
  SELECT pooling, model, run_id, calibration_date FROM (
    SELECT pooling, model, run_id, calibration_date,
           ROW_NUMBER() OVER (PARTITION BY pooling, model ORDER BY calibration_date DESC) AS rn
    FROM (SELECT DISTINCT pooling, model, run_id, calibration_date FROM m))
  WHERE rn = 1),
classes AS (
  SELECT DISTINCT model, unique_id, pool_key
  FROM {catalog}.{schema}.{use_case}_abcxyz_evaluation_output_calibration),
by_group AS (
  SELECT m.pooling, m.model, m.metric_name, c.pool_key,
         AVG(m.metric_value) AS coverage, COUNT(DISTINCT m.unique_id) AS series
  FROM m JOIN latest AS l USING (pooling, model, run_id, calibration_date)
  JOIN classes AS c ON m.model = c.model AND m.unique_id = c.unique_id
  WHERE m.metric_name RLIKE '^coverage_'
  GROUP BY m.pooling, m.model, m.metric_name, c.pool_key
  HAVING COUNT(DISTINCT m.unique_id) >= 30)
SELECT pooling, model, metric_name,
       ROUND(MIN(coverage), 4) AS worst_group_coverage, MIN_BY(pool_key, coverage) AS worst_group
FROM by_group
GROUP BY pooling, model, metric_name
ORDER BY model, metric_name, pooling
```

**Recommend one pooling.** Average the coverage of each level and the WIS over the models. A pooling is acceptable when
its mean coverage is within 2 points of every level (e.g. 0.78-0.82 at 80%). Recommend the acceptable pooling with the
lower mean WIS; if neither is acceptable, keep one pool (`marginal`). Show the per-model numbers and the worst groups
next to the recommendation. Then ask the user which to keep:

```
AskUserQuestion:
  "Calibrated intervals, one pool vs ABC x XYZ pools (mean over the models):
   • Coverage {levels}: {marginal_coverage} vs {abcxyz_coverage}
   • WIS: {marginal_wis} vs {abcxyz_wis}
   • Worst ABC x XYZ class: {marginal_worst} vs {abcxyz_worst}
   I recommend {recommended}, because {reason}.
   (a) Keep one pool
   (b) Keep ABC x XYZ"
```

With (b), Step 3b reads the calibrated intervals from `{use_case}_abcxyz_scoring_output_intervals`, and future runs of the
calibration job can use `pool="group", group_col="auto"` directly (Skill 4 Step 3f).

### Step 3: Best model selection per series (forecastable)

Select the best-performing model for each forecastable time series based on the primary metric:

> ⚠️ **Why `latest_run_per_model` and not a single global latest run.** MMF launches
> **one job per model class** (local, global_ml, global, foundation, foundationforecast — see Skill 4 Step 5b),
> and each job's `run_forecast` call writes its **own** `run_id`. Pinning selection to a
> single global latest `run_id` (e.g. `ORDER BY run_date DESC LIMIT 1`) keeps only the
> **last job to finish** and silently drops every other model from the competition — the
> classic "foundation models won 100%" artifact. Instead, take the most recent `run_id`
> for **each model** so all models that were run compete head-to-head. This stays coherent
> for hierarchical reconciliation (Skill 6): a model's forecast (`scoring_output`) and its
> backtest residuals (`evaluation_output`) share the same `run_id`, and reconciliation joins
> residuals **per `(unique_id, model, run_id)`** — so per-model pinning is exactly the grain it needs.
>
> **Tie-break policy.** Selection uses `ROW_NUMBER()` (not `RANK()`) so exactly **one** model
> wins per series — no duplicate best-model rows that would inflate win counts and break
> reconciliation's one-forecast-per-series contract. On an exact metric tie, the **cheaper /
> simpler compute tier wins** (local → global ML → global DL → foundation and foundationforecast), with model name as
> a final deterministic fallback. This avoids letting an expensive GPU model win a break-even by
> alphabetical accident and matches the Step 8 guidance to prefer cheaper models when accuracy is comparable.

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models_forecastable AS
WITH latest_run_per_model AS (
  -- evaluation_output/scoring_output are append-mode and accumulate runs across the
  -- separate per-model-class jobs (and any re-runs). For EACH model, pick the run_id
  -- from its most recent run so every model competes on its latest results.
  SELECT model, run_id
  FROM (
    SELECT model, run_id,
           ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC, run_id DESC) AS rn
    FROM (
      SELECT DISTINCT model, run_id, run_date
      FROM {catalog}.{schema}.{use_case}_evaluation_output
    )
  )
  WHERE rn = 1
)
SELECT eval.unique_id, eval.model, eval.avg_metric, score.ds, score.y,
       'main_pipeline' AS forecast_source, eval.run_id
FROM (
  SELECT unique_id, model, run_id, avg_metric,
         ROW_NUMBER() OVER (
           PARTITION BY unique_id
           ORDER BY
             avg_metric ASC,
             -- Tie-break: prefer the cheaper/simpler model when metrics are equal, so a
             -- break-even never gets decided by an expensive GPU model (or by alphabetical
             -- accident). Lower rank = cheaper compute tier. ROW_NUMBER (not RANK) guarantees
             -- exactly ONE winning row per series — no duplicate best-model rows downstream.
             CASE
               WHEN model LIKE 'StatsForecast%' OR model LIKE 'SKTime%' THEN 1  -- local (CPU)
               WHEN model LIKE 'MLForecast%'                            THEN 2  -- global ML (CPU, LightGBM)
               WHEN model LIKE 'NeuralForecast%'                        THEN 3  -- global DL (GPU)
               WHEN model LIKE 'Chronos%' OR model LIKE 'TimesFM%'
                    OR model LIKE 'FF%'                                 THEN 4  -- foundation / foundationforecast (GPU)
               ELSE 5                                                          -- unknown/custom: least preferred on ties
             END ASC,
             model ASC  -- final deterministic fallback within the same cost tier
         ) AS rank
  FROM (
    SELECT e.unique_id, e.model, e.run_id, AVG(e.metric_value) AS avg_metric
    FROM {catalog}.{schema}.{use_case}_evaluation_output AS e
    INNER JOIN latest_run_per_model AS lr
      ON e.model = lr.model AND e.run_id = lr.run_id
    GROUP BY e.unique_id, e.model, e.run_id
    HAVING AVG(e.metric_value) IS NOT NULL
  )
) AS eval
INNER JOIN {catalog}.{schema}.{use_case}_scoring_output AS score
  ON eval.unique_id = score.unique_id AND eval.model = score.model AND eval.run_id = score.run_id
WHERE eval.rank = 1
```

### Step 3a: Incorporate non-forecastable series results

Based on the non-forecastable strategy from Step 0b:

#### If strategy is `include` (or config missing)

All series are already in the main evaluation/scoring tables. No merging needed:

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models AS
SELECT unique_id, model, avg_metric, ds, y, 'main_pipeline' AS forecast_source, run_id
FROM {catalog}.{schema}.{use_case}_best_models_forecastable
```

#### If strategy is `fallback`

Combine forecastable best models with fallback forecasts. Fallback series have no evaluation metrics (no backtest was run):

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models AS
SELECT unique_id, model, avg_metric, ds, y, forecast_source, run_id
FROM {catalog}.{schema}.{use_case}_best_models_forecastable

UNION ALL

SELECT unique_id, model, NULL AS avg_metric, NULL AS ds, y, 'fallback' AS forecast_source,
       NULL AS run_id
FROM {catalog}.{schema}.{use_case}_scoring_output_non_forecastable
```

#### If strategy is `separate_job`

Run best-model selection on the non-forecastable evaluation outputs, then merge:

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models AS
-- Forecastable best models
SELECT unique_id, model, avg_metric, ds, y, 'main_pipeline' AS forecast_source, run_id
FROM {catalog}.{schema}.{use_case}_best_models_forecastable

UNION ALL

-- Non-forecastable best models (from separate pipeline). Same per-model run_id logic as
-- Step 3: the non-forecastable models are also launched as separate per-class jobs, so pick
-- each model's latest run_id rather than a single global latest run.
SELECT nf_eval.unique_id, nf_eval.model, nf_eval.avg_metric, nf_score.ds, nf_score.y,
       'non_forecastable_pipeline' AS forecast_source, nf_eval.run_id
FROM (
  SELECT unique_id, model, run_id, avg_metric,
         ROW_NUMBER() OVER (
           PARTITION BY unique_id
           ORDER BY
             avg_metric ASC,
             -- Tie-break: prefer the cheaper/simpler model when metrics are equal, so a
             -- break-even never gets decided by an expensive GPU model (or by alphabetical
             -- accident). Lower rank = cheaper compute tier. ROW_NUMBER (not RANK) guarantees
             -- exactly ONE winning row per series — no duplicate best-model rows downstream.
             CASE
               WHEN model LIKE 'StatsForecast%' OR model LIKE 'SKTime%' THEN 1  -- local (CPU)
               WHEN model LIKE 'MLForecast%'                            THEN 2  -- global ML (CPU, LightGBM)
               WHEN model LIKE 'NeuralForecast%'                        THEN 3  -- global DL (GPU)
               WHEN model LIKE 'Chronos%' OR model LIKE 'TimesFM%'
                    OR model LIKE 'FF%'                                 THEN 4  -- foundation / foundationforecast (GPU)
               ELSE 5                                                          -- unknown/custom: least preferred on ties
             END ASC,
             model ASC  -- final deterministic fallback within the same cost tier
         ) AS rank
  FROM (
    SELECT e.unique_id, e.model, e.run_id, AVG(e.metric_value) AS avg_metric
    FROM {catalog}.{schema}.{use_case}_nf_evaluation_output AS e
    INNER JOIN (
      SELECT model, run_id
      FROM (
        SELECT model, run_id,
               ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC, run_id DESC) AS rn
        FROM (
          SELECT DISTINCT model, run_id, run_date
          FROM {catalog}.{schema}.{use_case}_nf_evaluation_output
        )
      )
      WHERE rn = 1
    ) AS nf_latest_run_per_model
      ON e.model = nf_latest_run_per_model.model AND e.run_id = nf_latest_run_per_model.run_id
    GROUP BY e.unique_id, e.model, e.run_id
    HAVING AVG(e.metric_value) IS NOT NULL
  )
) AS nf_eval
INNER JOIN {catalog}.{schema}.{use_case}_nf_scoring_output AS nf_score
  ON nf_eval.unique_id = nf_score.unique_id AND nf_eval.model = nf_score.model AND nf_eval.run_id = nf_score.run_id
WHERE nf_eval.rank = 1
```

Verify the combined result:
```sql
SELECT forecast_source, COUNT(*) AS series_count
FROM {catalog}.{schema}.{use_case}_best_models
GROUP BY forecast_source
```

### Step 3b: Keep the intervals of the best models (only if prediction intervals were enabled)

**With calibrated intervals (Step 2c ran),** keep the calibrated intervals of the selected model for each series, from
`{use_case}_scoring_output_intervals` (each model's latest calibration of the selected run; read
`{use_case}_abcxyz_scoring_output_intervals` instead if Step 2d kept ABC x XYZ). Every model has them,
including models without prediction intervals. Select the interval columns of Skill 4's `output_format` (`y_quantiles`
by default, and/or `y_lo_<L>` / `y_hi_<L>`):

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models_intervals AS
WITH cal AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY model, run_id, unique_id ORDER BY calibration_date DESC) AS rn
  FROM {catalog}.{schema}.{use_case}_scoring_output_intervals)
SELECT b.unique_id, b.model, b.run_id, s.ds, s.y, s.y_quantiles, s.calibration_date
FROM {catalog}.{schema}.{use_case}_best_models AS b
JOIN cal AS s ON b.unique_id = s.unique_id AND b.model = s.model AND b.run_id = s.run_id AND s.rn = 1
WHERE b.forecast_source = 'main_pipeline'
```

Under `separate_job`, add `UNION ALL` the same `SELECT` on `{use_case}_nf_scoring_output_intervals` with
`b.forecast_source = 'non_forecastable_pipeline'`. Report how many of the best models' series have no calibrated
intervals: their model's calibration failed, or is not current (Step 2c).

**Without calibration,** keep the intervals of the selected model for each series. The columns depend on Skill 4's `output_format`:
`y_quantiles` (default), and/or `y_lo_<L>` / `y_hi_<L>`. Under `separate_job`, the non-forecastable winners'
forecasts are in `{use_case}_nf_scoring_output` (Step 3a), so read both; with `include` every series is in the main
tables, and with `fallback` the non-forecastable series have no intervals.

With `include` or `fallback`, or if the non-forecastable jobs ran without intervals (`{use_case}_nf_scoring_output`
then has no `y_quantiles`):

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models_intervals AS
SELECT b.unique_id, b.model, b.run_id, s.ds, s.y, s.y_quantiles
FROM {catalog}.{schema}.{use_case}_best_models AS b
JOIN {catalog}.{schema}.{use_case}_scoring_output AS s
  ON b.unique_id = s.unique_id AND b.model = s.model AND b.run_id = s.run_id
WHERE b.forecast_source = 'main_pipeline'
```

With `separate_job` and intervals in the non-forecastable jobs, use this one instead (it reads both scoring tables):

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_best_models_intervals AS
SELECT b.unique_id, b.model, b.run_id, s.ds, s.y, s.y_quantiles
FROM {catalog}.{schema}.{use_case}_best_models AS b
JOIN {catalog}.{schema}.{use_case}_scoring_output AS s
  ON b.unique_id = s.unique_id AND b.model = s.model AND b.run_id = s.run_id
WHERE b.forecast_source = 'main_pipeline'
UNION ALL
SELECT b.unique_id, b.model, b.run_id, s.ds, s.y, s.y_quantiles
FROM {catalog}.{schema}.{use_case}_best_models AS b
JOIN {catalog}.{schema}.{use_case}_nf_scoring_output AS s
  ON b.unique_id = s.unique_id AND b.model = s.model AND b.run_id = s.run_id
WHERE b.forecast_source = 'non_forecastable_pipeline'
```

The intervals are those of the best model by the point metric: when it has no intervals (e.g. CrostonSBA), the
series' `y_quantiles` is NULL. Report how many of the best models' series have NULL intervals.

### Step 4: Model ranking (wins count)

Count how many series each model won:

```sql
SELECT model, COUNT(*) AS wins_count,
       ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS wins_pct
FROM {catalog}.{schema}.{use_case}_best_models
GROUP BY model
ORDER BY wins_count DESC
```

### Step 5: Create evaluation summary table

The primary-metric column is named after `{metric}` (for example `avg_smape`). WAPE is computed for each winning `(unique_id, model, run_id)` from the backtest arrays. Fallback series have no backtest, so their WAPE is NULL. Include the `nf_evaluation_output` branch only for the `separate_job` strategy:

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_evaluation_summary AS
WITH series_wape AS (
  SELECT 'main_pipeline' AS forecast_source, unique_id, model, run_id,
         AVG(
           AGGREGATE(
        TRANSFORM(
          ARRAYS_ZIP(forecast, actual),
          x -> ABS(x.actual - x.forecast)
        ), CAST(0.0 AS DOUBLE), (acc, x) -> acc + x
      ) /
      NULLIF(AGGREGATE(
        TRANSFORM(actual, x -> ABS(x)),
        CAST(0.0 AS DOUBLE), (acc, x) -> acc + x
      ), 0)
         ) AS wape
  FROM {catalog}.{schema}.{use_case}_evaluation_output
  GROUP BY unique_id, model, run_id

  -- separate_job strategy only:
  UNION ALL
  SELECT 'non_forecastable_pipeline' AS forecast_source, unique_id, model, run_id,
         AVG(
           AGGREGATE(
        TRANSFORM(
          ARRAYS_ZIP(forecast, actual),
          x -> ABS(x.actual - x.forecast)
        ), CAST(0.0 AS DOUBLE), (acc, x) -> acc + x
      ) /
      NULLIF(AGGREGATE(
        TRANSFORM(actual, x -> ABS(x)),
        CAST(0.0 AS DOUBLE), (acc, x) -> acc + x
      ), 0)
         ) AS wape
  FROM {catalog}.{schema}.{use_case}_nf_evaluation_output
  GROUP BY unique_id, model, run_id
)
SELECT
    b.model,
    COUNT(*) AS wins_count,
    ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS wins_pct,
    ROUND(AVG(b.avg_metric), 4) AS avg_{metric},
    ROUND(AVG(w.wape), 4) AS avg_wape
FROM {catalog}.{schema}.{use_case}_best_models AS b
LEFT JOIN series_wape AS w
  ON b.forecast_source = w.forecast_source AND b.unique_id = w.unique_id
     AND b.model = w.model AND b.run_id = w.run_id
GROUP BY b.model
ORDER BY wins_count DESC
```

### Step 6: Business-ready summary report

Present to the user:
- A **one-line anchor** from `{forecast_problem_brief}` (what success means for this forecast use case)
- Total series evaluated (broken down by forecast source)
- Number of distinct models that "won" at least one series
- Top 3 models by wins count
- Average metric across all series (overall forecast quality)
- Worst 10 series (potential data quality issues for re-investigation)

```sql
-- Overall forecast quality (combined)
SELECT
  COUNT(DISTINCT unique_id) AS total_series,
  COUNT(DISTINCT model) AS distinct_winning_models,
  ROUND(AVG(avg_metric), 4) AS overall_avg_metric
FROM {catalog}.{schema}.{use_case}_best_models
```

```sql
-- Breakdown by forecast source
SELECT
  forecast_source,
  COUNT(DISTINCT unique_id) AS series_count,
  COUNT(DISTINCT model) AS distinct_models,
  ROUND(AVG(avg_metric), 4) AS avg_metric
FROM {catalog}.{schema}.{use_case}_best_models
GROUP BY forecast_source
```

```sql
-- Worst-performing series (excluding fallback which has no metric)
SELECT unique_id, model, avg_metric, forecast_source
FROM {catalog}.{schema}.{use_case}_best_models
WHERE avg_metric IS NOT NULL
ORDER BY avg_metric DESC
LIMIT 10
```

If fallback series exist, report them separately:
```sql
SELECT COUNT(*) AS fallback_series, model AS fallback_method
FROM {catalog}.{schema}.{use_case}_best_models
WHERE forecast_source = 'fallback'
GROUP BY model
```

### Step 7: Cross-reference with profiling (if available)

If `{use_case}_series_profile` exists, join with best model results to analyze performance by forecastability class and forecast source:

```sql
SELECT
    b.model,
    b.forecast_source,
    p.forecastability_class,
    COUNT(*) AS series_count,
    ROUND(AVG(b.avg_metric), 4) AS avg_metric
FROM {catalog}.{schema}.{use_case}_best_models b
LEFT JOIN {catalog}.{schema}.{use_case}_series_profile p
  ON b.unique_id = p.unique_id
GROUP BY b.model, b.forecast_source, p.forecastability_class
ORDER BY p.forecastability_class, b.forecast_source, avg_metric
```

If the profile table does not exist, skip this step.

### Step 8: Suggest next steps

Based on results:
- If many series have high error: suggest re-running with different models or checking data quality
- If one model class won most series (local, global ML, global DL, foundation or foundationforecast): suggest using it for scoring
- If classes are close in accuracy: suggest the cheapest one (local → global ML → global DL → foundation / foundationforecast), the same order the Step 3 tie-break uses
- If future covariates were used: compare covariate models (MLForecast, NeuralForecast with `futr_exog_list`, covariate `FF*` models) against univariate ones to see whether the covariates helped
- If the user wants to iterate: allow re-running with different models or parameters

**Strategy-specific suggestions:**
- If `include` strategy and low_signal series have high error: suggest re-running with `fallback` or `separate_job` strategy to isolate them
- If `fallback` strategy: report that fallback series have no evaluation metrics — suggest upgrading to `separate_job` if the user wants backtested accuracy for those series
- If `separate_job` strategy and non-forecastable series still perform poorly: confirm they should be flagged in business outputs; consider switching to `fallback` to save compute
- If `separate_job` strategy and non-forecastable series perform well with specialized models: the separate pipeline was worthwhile — highlight which models recovered signal

### Step 9: Generate reproducibility notebook

After all evaluation queries have been run, generate a self-contained notebook that replays the entire post-processing and evaluation pipeline. This notebook allows the user (or a teammate) to re-run the exact same evaluation and best-model selection without going through the interactive session again.

**CRITICAL: Copy the template VERBATIM from `mmf_post_process_notebook_template.ipynb`, only replacing the `{placeholder}` tokens with actual values. Do NOT add, remove, or modify any other code.**

Replace these placeholders:
- `{catalog}` → user's catalog
- `{schema}` → user's schema
- `{use_case}` → use case name
- `{metric}` → primary evaluation metric (e.g., `smape`)

Save the generated notebook to the **local project directory** at:
- `notebooks/{use_case}/post_process.ipynb`

Then upload it to the Databricks workspace at `{notebook_base_path}/post_process`.

The notebook re-creates `{use_case}_best_models` and `{use_case}_evaluation_summary`; it does not rebuild
`{use_case}_best_models_intervals`, which Step 3b creates interactively only.

Use the template from:
- [mmf_post_process_notebook_template.ipynb](mmf_post_process_notebook_template.ipynb)

### ⛔ STOP GATE — Step 10: Final confirmation

```
AskUserQuestion:
  "✅ Post-processing and evaluation complete for use case '{use_case}'.

   Summary:
   • Total series: {total_series}
     {if strategy != 'include':
     — Forecastable (main pipeline): {n_forecastable}
     — Non-forecastable ({strategy}): {n_non_forecastable}
     }
   • Winning models: {n_winning_models}
   • Top model: {top_model} ({top_wins} wins, {top_pct}%)
   • Overall avg {metric}: {overall_avg} (forecastable series only)
   • Best models table: {catalog}.{schema}.{use_case}_best_models
   • Evaluation summary: {catalog}.{schema}.{use_case}_evaluation_summary
   {if prediction intervals: • Intervals of the best models: {catalog}.{schema}.{use_case}_best_models_intervals ({calibrated or the models' own}; coverage {coverage summary from Step 2c or 2b})}
   • Reproducibility notebook: {notebook_base_path}/post_process

   What would you like to do next?
   (a) Re-run forecasting with different models or parameters
   (b) Explore results further (drill into specific series or models)
   (c) Done — all outputs are ready for business use
   {if strategy == 'include': '(d) Re-run with non-forecastable series handled separately'}
   {if strategy == 'fallback': '(d) Upgrade non-forecastable series to a separate pipeline (for backtested metrics)'}"
```

## Outputs

**Table**: `<catalog>.<schema>.{use_case}_best_models`

Combined table of best forecasts for all series (forecastable + non-forecastable).

| Column | Type | Description |
|--------|------|-------------|
| `unique_id` | STRING | Series identifier |
| `model` | STRING | Best model name (or fallback method name) |
| `avg_metric` | DOUBLE | Average backtest metric (NULL for fallback series) |
| `ds` | ARRAY&lt;TIMESTAMP&gt; | Forecast dates (NULL for fallback series) |
| `y` | ARRAY&lt;DOUBLE&gt; | Forecast values |
| `forecast_source` | STRING | `main_pipeline`, `non_forecastable_pipeline`, or `fallback` |
| `run_id` | STRING | Run that produced the selected forecast (NULL for fallback). Used by Skill 6 to join residuals from the same run |

**Table**: `<catalog>.<schema>.{use_case}_evaluation_summary`

| Column | Type | Description |
|--------|------|-------------|
| `model` | STRING | Model name |
| `wins_count` | INT | Number of series where this model was best |
| `wins_pct` | DOUBLE | Percentage of total series |
| `avg_{metric}` | DOUBLE | Average primary metric over the series the model won; the name follows `{metric}` (e.g. `avg_smape`) |
| `avg_wape` | DOUBLE | Average WAPE over the series the model won (NULL for fallback series) |

**Table** (only if prediction intervals were enabled): `<catalog>.<schema>.{use_case}_best_models_intervals` — the best model's forecast and intervals per series (`y_quantiles`: map from quantile level to an array over the horizon). They are the calibrated intervals of `{use_case}_scoring_output_intervals` when the calibration job ran, and the models' own ones of `{use_case}_scoring_output` otherwise.

**Notebook**: `{notebook_base_path}/post_process` — reproducibility notebook that re-creates both output tables

---

## Deploy the Results Explorer App

The MMF repo contains a ready-to-deploy **Dash** application
("MMF Results Explorer") in the [`apps/` folder](https://github.com/databricks-industry-solutions/many-model-forecasting/tree/main/apps) that lets the user interactively browse evaluation and
scoring tables produced by the forecasting pipeline. It supports:

- Selecting catalog, schema, training/evaluation/scoring tables from dropdowns
- Filtering by run date, run ID, group IDs, and model(s)
- Auto-detecting column roles and best-model selection per series
- Plotting historical + forecast curves for selected time series
- Browsing backtest windows with forecast-vs-actual overlays
- A model ranking chart showing how often each model was chosen as best

### Prerequisites

1. A Databricks workspace with the **Apps** feature enabled.
2. A SQL warehouse the app can connect to.
3. The app's service principal needs `CAN USE` on the warehouse and `SELECT`
   on the evaluation, scoring, and training tables.

### Deploy Steps

First, download the app files from the MMF repo. If the user has the full repo cloned, the files are at `apps/` in the project root. Otherwise, download them:

```bash
# Download the app files from GitHub (skip if full repo is cloned)
mkdir -p apps
curl -sL https://raw.githubusercontent.com/databricks-industry-solutions/many-model-forecasting/main/apps/app.py -o apps/app.py
curl -sL https://raw.githubusercontent.com/databricks-industry-solutions/many-model-forecasting/main/apps/app.yaml -o apps/app.yaml
curl -sL https://raw.githubusercontent.com/databricks-industry-solutions/many-model-forecasting/main/apps/requirements.txt -o apps/requirements.txt
```

Then run the following CLI commands (replace `<your-email>` and `YOUR_PROFILE`):

```bash
# 1. Create the app resource
databricks apps create mmf-app --profile YOUR_PROFILE

# 2. Upload the app code to the workspace
databricks workspace import-dir apps \
  /Workspace/Users/<your-email>/apps/mmf-app --profile YOUR_PROFILE

# 3. Deploy the app
databricks apps deploy mmf-app \
  --source-code-path /Workspace/Users/<your-email>/apps/mmf-app --profile YOUR_PROFILE
```

After deploying, open the Databricks Apps UI and **add a SQL warehouse resource**
with the key `sql-warehouse` so the app can auto-detect the warehouse ID.
Alternatively, the user can paste a warehouse ID directly in the app's form.

### Redeploy After Changes

If the app code is updated, re-upload and redeploy:

```bash
databricks workspace delete /Workspace/Users/<your-email>/apps/mmf-app \
  --recursive --profile YOUR_PROFILE

databricks workspace import-dir apps \
  /Workspace/Users/<your-email>/apps/mmf-app --profile YOUR_PROFILE

databricks apps deploy mmf-app \
  --source-code-path /Workspace/Users/<your-email>/apps/mmf-app --profile YOUR_PROFILE
```

### What the App Contains

| File | Purpose |
|------|---------|
| [`apps/app.py`](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/apps/app.py) | Dash application — layout, callbacks, SQL queries against evaluation/scoring/training tables |
| [`apps/app.yaml`](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/apps/app.yaml) | Databricks Apps manifest — sets the run command and binds the `sql-warehouse` resource |
| [`apps/requirements.txt`](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/apps/requirements.txt) | Python dependencies (`dash-bootstrap-components`, `databricks-sql-connector`, `databricks-sdk`, `pandas`) |
| [`apps/README.md`](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/apps/README.md) | Detailed deploy/redeploy instructions and input reference |

### How It Works

The app connects to the SQL warehouse using `databricks-sql-connector` and the
workspace SDK for authentication. When the user enters a catalog and schema, it
lists available tables and auto-detects column roles (group ID, forecast arrays,
metric values, etc.). Clicking **Load** joins the evaluation and scoring tables
to show forecasts alongside historical training data. If backtest windows are
present in the evaluation table, the app renders tabbed backtest charts with
forecast-vs-actual overlays so the user can visually assess model performance
across different holdout periods.
