# Prep and Clean Data

> ⛔ **MANDATORY:** If you have not read [SKILL.md](SKILL.md) yet, read it now before proceeding. Do NOT take any action until you have read both SKILL.md and this file in full.

**Slash command:** `/prep-and-clean-data`

Asks the user for catalog, schema, use case name, and a **forecast problem brief** (`{forecast_problem_brief}`), connects to a Databricks workspace,
discovers time series tables, maps columns to the MMF schema (`unique_id`, `ds`, `y`),
asks the user how to impute missing data, generates an anomaly analysis report,
asks the user how to handle anomalies, and creates the `{use_case}_train_data` table
ready for forecasting.

## Preconditions and entry-point rule

> ⛔ **This is the entry point of the MMF workflow.** If the user said anything that triggered the MMF workflow (e.g. "use MMF", "let's forecast", "build a forecasting pipeline"), the agent MUST start here — even if the user used the word "forecast." Do not jump to Skill 4. See `SKILL.md` → "Workflow Entry Point" for the routing rules.

**Preconditions:** none beyond a Databricks workspace and a source time-series table the user can name.

**On completion this skill produces** (used as preconditions by later skills):
- `{catalog}.{schema}.{use_case}_train_data` — required by Skills 2, 3, 4
- `{forecast_problem_brief}` — carried in conversation through Skills 2, 3, 4, 5
- `{target_kind}` — `volume`, `rate`, `price` or `other`; carried in conversation, stored by Skill 2 in `{use_case}_pipeline_config`
- Optional `{use_case}_scoring_data` if the user opts into dynamic future regressors

## Steps

### Step 0: Collect use case name

Before any data exploration, ask the user for a short use case identifier:

```
AskUserQuestion:
  "Provide a short use case name (e.g., m4, rossmann, retail_sales).
   This will prefix all tables and assets created by the pipeline."
  Options: [free text]
```

Validation rules:

- Lowercase alphanumeric + underscores only (must be valid as a Delta table name component)
- 1-30 characters
- Cannot start with a number

Store as `{use_case}` and propagate to all downstream skills. All table names in the pipeline use the pattern `{use_case}_<asset_name>` (e.g., `m4_train_data`, `rossmann_cleaning_report`).

### ⛔ STOP GATE — Step 0a: Ask for catalog and schema

**Do NOT assume catalog or schema values. Do NOT reuse values from prior runs. Always ask.**

```
AskUserQuestion:
  "Which Unity Catalog catalog and schema should I use to discover your time series data?

   • Catalog: (e.g., main, ml_dev, my_catalog)
   • Schema:  (e.g., default, forecasting, my_schema)

   I'll search for time series tables in this location."
  Options: [free text — user provides catalog and schema]
```

**Do NOT proceed until the user provides both catalog and schema.**

Store as `{catalog}` and `{schema}`.

### ⛔ STOP GATE — Step 0b: Forecast problem brief

**Do NOT connect to the workspace or run discovery SQL until the user has provided a minimal forecast problem brief (or one clarifying round).**

```
AskUserQuestion:
  "What use case are we solving?

   In a few sentences, describe the forecasting problem — what are you trying
   to predict and why? For example:

     'We forecast weekly unit sales per SKU×store to drive replenishment
      orders. Demand is highly seasonal with many slow-moving items.
      We need a 13-week horizon. No external regressors — just historical sales.'

   Things that help me tailor every downstream decision:
   • What the target variable (y) represents, and whether it is a volume
     (sales, counts), a rate (occupancy, a percentage), a price, or other
   • How the forecast will be used (operations, finance, capacity, etc.)
   • Rough horizon you care about
   • Whether your series are smooth, seasonal, intermittent/sparse, or unknown
   • Univariate series vs. exogenous / covariate

   Reply in free text; I'll condense to a short brief for downstream steps."
  Options: [free text]
```

Store a normalized **3–6 line** summary as `{forecast_problem_brief}`. Carry it in the conversation through all downstream skills (reconfirm in Skill 2 if context is missing).

Also infer the kind of target from the reply as `{target_kind}`, without asking a separate question. Use `volume` when
the brief does not say:

| `{target_kind}` | The target is | Examples |
|---|---|---|
| `volume` | a quantity that adds up and is never negative | sales, orders, counts, demand, consumption |
| `rate` | a share or a ratio, usually between 0 and 1 | occupancy, a percentage, a conversion rate |
| `price` | a price or a cost per unit, which can be negative | electricity prices, unit costs |
| `other` | anything else | temperatures, balances, indexes |

Carry `{target_kind}` in the conversation with the brief. Skill 2 checks it against the data and stores it in
`{use_case}_pipeline_config`. Skill 4 uses it to recommend how the calibrated prediction intervals pool series (gate
`4.1d-pool`).

### ⛔ STOP GATE — Step 0c: Confirm project folder

Call `get_current_user()` to obtain `{full_email}`. Then ask:

```
AskUserQuestion:
  "Where would you like to store the notebooks for this project?

   (a) Use an existing folder — provide the folder name (e.g. 'my-project')
   (b) Create a new folder — provide a name and I will create /Users/{full_email}/{name}/notebooks/
   (c) Use default — I will create /Users/{full_email}/{use_case}/notebooks/

  Options: [free text — user picks (a), (b), or (c) and provides a name if needed]"
```

**WAIT for the user to respond. Do NOT create any folders or notebooks until the user answers.**

Set:
- `{project_folder}` = user-provided name, or `{use_case}` if they pick (c)
- `{notebook_base_path}` = `/Users/{full_email}/{project_folder}/notebooks`
- `{experiment_path}` = `/Users/{full_email}/{project_folder}/experiments/{use_case}` *(MLflow experiment — sibling of `notebooks/`, NEVER overlapping)*

> ⚠️ **MLflow path-collision rule.** `{experiment_path}` MUST be a disjoint sibling of `{notebook_base_path}`. The pattern above (`experiments/{use_case}` next to `notebooks/`) is the only safe default. Do NOT pick legacy patterns like `/Users/{full_email}/mmf/{use_case}` or any path that is equal to, contained in, or a parent of `{notebook_base_path}` — Databricks MLflow silently fails to create or look up an experiment whose path overlaps a notebook folder, and the failure surfaces only inside `run_forecast` as `AttributeError: 'NoneType' object has no attribute 'experiment_id'`. Skill 4 Step 1c re-validates this before launching jobs.

**Carry `{project_folder}`, `{notebook_base_path}`, and `{experiment_path}` through all subsequent skills.**

#### Optional research and deep documentation

Any **web search**, **Databricks documentation**, or **extended reasoning** beyond the scripted SQL in this skill is optional and must be **scoped** to `{forecast_problem_brief}` (domain, meaning of `y`, intermittency, horizon, exogenous intent). Do **not** run broad, generic "time series cleaning" research without tying conclusions to the brief. If the brief is too vague to scope research, ask **one clarifying question** before searching. When suggesting imputation, fill-zero vs interpolation, IQR capping, or exogenous regressors, **cite the brief** in one line (e.g. "Given intermittent retail demand …").

### Step 1: Connect to workspace

Use `connect_to_workspace` to connect to the user's Databricks workspace.

### Step 2: List tables

Run SQL to discover tables in the given catalog and schema:

```sql
SHOW TABLES IN {catalog}.{schema}
```

Present the table list to the user.

### Step 3: Identify time series candidates

For each table, run:

```sql
DESCRIBE TABLE {catalog}.{schema}.{table_name}
```

Identify time series candidates by checking column types:

- **Timestamp/date column (`ds`)**: columns with type `TIMESTAMP`, `DATE`, or `STRING` with date-like names (`ds`, `date`, `timestamp`, `time`, `datetime`)
- **Target numeric column (`y`)**: columns with type `DOUBLE`, `FLOAT`, `INT`, `BIGINT`, `DECIMAL` with names suggesting a metric (`y`, `value`, `target`, `amount`, `quantity`, `sales`, `count`)
- **Group identifier (`unique_id`)**: columns with type `STRING`, `INT`, or `BIGINT` that appear to be categorical identifiers (`unique_id`, `id`, `store_id`, `product_id`, `sku`, `series_id`)

A valid time series table MUST have all three: a date column, a numeric column, and a group column.

### Step 4: Profile candidates

For each candidate table, run these queries:

**Row count:**

```sql
SELECT COUNT(*) AS count FROM {catalog}.{schema}.{table_name}
```

**Date range:**

```sql
SELECT MIN({ds_col}) AS min_ds, MAX({ds_col}) AS max_ds FROM {catalog}.{schema}.{table_name}
```

**Number of distinct groups:**

```sql
SELECT COUNT(DISTINCT {unique_id_col}) AS unique_count FROM {catalog}.{schema}.{table_name}
```

Present the profiling results to the user and propose which table to use and which columns map to `unique_id`, `ds`, and `y`.

### Step 4a: Detect source frequency

Measure the average gap between consecutive timestamps to determine the source data frequency:

```sql
SELECT ROUND(AVG(diff_days), 1) AS avg_gap, MIN(diff_days) AS min_gap, MAX(diff_days) AS max_gap
FROM (
  SELECT DATEDIFF(DAY, LAG({ds_col}) OVER (PARTITION BY {unique_id_col} ORDER BY {ds_col}), {ds_col}) AS diff_days
  FROM {catalog}.{schema}.{table_name}
) sub WHERE diff_days IS NOT NULL
```

**Interpretation:**

- `avg_gap` ~1 = **Daily** (`freq=D`)
- `avg_gap` ~7 = **Weekly** (`freq=W`)
- `avg_gap` ~28-31 = **Monthly** (`freq=M`)
- `avg_gap` < 0.1 = **Hourly or sub-hourly**: run the median-gap query below. `DATEDIFF` counts whole days, so it cannot tell them apart.

**Hourly or sub-hourly (`avg_gap` < 0.1) — measure the median gap in minutes:**

```sql
SELECT PERCENTILE_APPROX(diff_min, 0.5) AS median_gap_min
FROM (
  SELECT (UNIX_SECONDS({ds_col}) - LAG(UNIX_SECONDS({ds_col})) OVER (PARTITION BY {unique_id_col} ORDER BY {ds_col})) / 60.0 AS diff_min
  FROM {catalog}.{schema}.{table_name}
) sub WHERE diff_min IS NOT NULL
```

- `median_gap_min` = 60 → **Hourly** (`freq=H`)
- `median_gap_min` = n, with n ∈ {1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30} → **Sub-hourly** (`freq={n}min`, e.g. `freq=15min`)
- Any other value (e.g. 7 or 45 minutes) → not supported. Ask the user to resample the data to one of the supported steps.

**Sub-hourly data must be UTC.** Run `SELECT current_timezone()`; it must return `UTC`, and `{ds_col}` must hold UTC wall-clock times. If the source stores local time, convert it before alignment (e.g. `CONVERT_TIMEZONE('Europe/Paris', 'UTC', {ds_col})`). Local time has 23- or 25-hour days at daylight-saving changes, which leave gaps or duplicate timestamps.

Report the detected frequency to the user.

**Persist the result as `{freq}` ∈ `{H, D, W, M}` or a sub-hourly code `{n}min` for the rest of the skill.** Every subsequent SQL block (Step 6 and its verification, Step 6a, and the imputation/anomaly steps) MUST be selected by `{freq}` — the agent does NOT pick a template freely. **For `{freq} == "M"` and `{freq} == "W"` the date-alignment rule in Step 6 is mandatory and is verified by the Step 6 verification — it is not optional and cannot be skipped. The same holds for a sub-hourly `{freq}`: the grid alignment in Step 6 is mandatory.**

### ⛔ STOP GATE — Step 5: Validate with user

**Do NOT proceed until the user explicitly confirms the table and column mapping.**

```
AskUserQuestion:
  "Based on the profiling above, here is my proposed setup:

   • Forecast brief: {forecast_problem_brief} (one-line check: does this still match your goal?)
   • Target kind:   {target_kind}
   • Source table:  {catalog}.{schema}.{table_name}
   • unique_id:     {unique_id_col}   (series identifier)
   • ds:            {ds_col}          (timestamp/date column)
   • y:             {y_col}           (target variable to forecast)
   • Frequency:     {detected_freq}
   {if detected_freq == "M"}:
   • Date alignment: All dates will be aligned to MONTH-END via LAST_DAY({ds_col}).
                     Values within the same month will be SUM-aggregated.
   {if detected_freq == "W"}:
   • Date alignment: All dates will be aligned to ISO-week-end (Sunday) via
                     DATE_TRUNC('week', {ds_col}) + INTERVAL 6 DAY. SUM-aggregated.
   {if detected_freq is sub-hourly, n min}:
   • Date alignment: All timestamps will be floored to the {n}-minute grid (UTC, kept as TIMESTAMP).
                     Values within the same {n}-minute step will be aggregated: AVG for a rate or
                     price, SUM for a volume (confirm which).

   ⚠️  The target variable (y) determines what will be forecasted.
   Please confirm or correct:
   (a) Confirm — use {y_col} as the target variable and proceed
   (b) Change target variable — specify a different column name
   (c) Change table — specify a different table to use
   (d) Change any column mapping — specify corrections"
```

**WAIT for the user to respond. Do NOT create any tables or run any further queries until the user confirms or corrects the mapping.**

If the user selects (b), (c), or (d), update the mapping accordingly and re-present this confirmation prompt before proceeding.

### ⛔ STOP GATE — Step 5a: Ask about exogenous regressors

**Only ask this after the user has confirmed the column mapping above. Ask one question at a time.**

```
AskUserQuestion:
  "Does your source table have any exogenous regressor columns you want to
   include alongside the target variable (y)?

   (1) Yes — I have additional columns to include
   (2) No — run in univariate mode (no exogenous regressors)"
```

**WAIT for the user to respond.**

If the user selects (2), set all regressor lists to `[]` and skip to Step 6.

If the user selects (1), ask which types they have:

```
AskUserQuestion:
  "Which types of regressors do you have? Select all that apply:

   (a) Static features — constant per series / group
       (e.g., store_state, dept_id, product_category)
   (b) Dynamic historical — past-only values, NOT needed at forecast time
       (e.g., lagged sales, rolling averages, past event flags)
   (c) Dynamic future — values known for BOTH past AND future dates
       (e.g., planned price, temperature forecast, promo flag, holiday indicator)

   Which types? (e.g., 'a and c', or just 'c')"
```

**WAIT for the user to respond.**

For each type the user selected, ask a separate follow-up question to collect the column names:

**If static features selected:**

```
AskUserQuestion:
  "List the static feature column names (constant per series):
   e.g., store_state, dept_id"
```

**WAIT for the user to respond.** Store as `{static_features}`.

**If dynamic historical selected:**

```
AskUserQuestion:
  "List the dynamic historical column names (past-only, not needed at forecast time).
   Separate numerical and categorical:
   • Numerical (e.g., lagged_sales, rolling_avg):
   • Categorical (e.g., past_event_type):"
```

**WAIT for the user to respond.** Store as `{dynamic_historical_numerical}` and `{dynamic_historical_categorical}`.

**If dynamic future selected:**

```
AskUserQuestion:
  "List the dynamic future column names (known for both past AND future dates).
   Separate numerical and categorical:
   • Numerical (e.g., planned_price, temperature_forecast):
   • Categorical (e.g., promo, day_of_week, holiday, open_closed):

   ⚠️  You MUST have known future values for every series × every future date
   in the forecast horizon. I will create a scoring table from this data.

   Note: The `global_ml` model class (MLForecastLGBM / MLForecastAutoLGBM) has
   end-to-end validated support for dynamic future regressors via its native
   X_df mechanism. If you supply these and a scoring table, global_ml is a
   strong default — see Skill 3 model selection.

   Ten zero-shot foundationforecast models (FFChronos2, FFTimesFM_3_0,
   FFTiRex2, FFT0*, FFTimestral_*, ...) also use these columns, with no
   training. They use only dynamic future columns and ignore static and
   dynamic historical ones."
```

**WAIT for the user to respond.** Store as `{dynamic_future_numerical}` and `{dynamic_future_categorical}`.

### ⛔ STOP GATE — Step 5b: Ask where future regressor values come from

**Only ask this if the user selected dynamic future regressors above.**

```
AskUserQuestion:
  "Where do the future values for {dynamic_future_columns} come from?

   (a) Same source table — rows beyond the last training date already contain
       the future regressor values (e.g., a calendar or schedule table that
       extends into the future)
   (b) Separate table — provide the table name containing future-dated rows
       with the regressor columns"
```

**WAIT for the user to respond.**

Store the answer as `{future_regressor_source}` (`same_table` or the name of the separate table). If the user selects (b), ask for the table name in a follow-up question before proceeding.

### Step 6: Create {use_case}_train_data

> ⛔ **MANDATORY frequency alignment — DO NOT IMPROVISE.**
> The CREATE TABLE statement MUST be selected by `{freq}` exactly as written below.
> The agent is FORBIDDEN from:
> - Using the Daily template (`CAST({ds_col} AS DATE)`) when `{freq} == "M"` or `{freq} == "W"`.
> - Omitting `SUM(...)` and `GROUP BY` for `{freq} ∈ {W, M}`.
> - Casting monthly dates to `TIMESTAMP` or to the raw source date.
> - Using the Hourly template (no grid floor, no aggregation) for a sub-hourly `{freq}`.
>
> For `{freq} == "M"`, every produced `ds` value MUST satisfy `ds = LAST_DAY(ds)`.
> For `{freq} == "W"`, every produced `ds` value MUST satisfy `ds = DATE_TRUNC('week', ds) + INTERVAL 6 DAY`.
> For a sub-hourly `{freq}` of n minutes, every produced `ds` value MUST satisfy `ds = TIMESTAMP_SECONDS(FLOOR(UNIX_SECONDS(ds) / (n * 60)) * (n * 60))`.
>
> **The Step 6 verification (immediately below) runs SQL assertions that abort and re-create the table if these rules are violated. The verification is not optional.**

Create the training table with the MMF-required schema. The SQL depends on the detected (or user-specified) frequency to ensure dates are properly aligned:

**Hourly (`freq=H`) — no date transformation needed:**

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
SELECT
    CAST({unique_id_col} AS STRING) AS unique_id,
    CAST({ds_col} AS TIMESTAMP) AS ds,
    CAST({y_col} AS DOUBLE) AS y
FROM {catalog}.{schema}.{table_name}
WHERE {y_col} IS NOT NULL
```

**Daily (`freq=D`) — no date transformation needed:**

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
SELECT
    CAST({unique_id_col} AS STRING) AS unique_id,
    CAST({ds_col} AS DATE) AS ds,
    CAST({y_col} AS DOUBLE) AS y
FROM {catalog}.{schema}.{table_name}
WHERE {y_col} IS NOT NULL
```

**Weekly (`freq=W`) — align dates to Sunday (end of ISO week) and aggregate:**

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
SELECT
    CAST({unique_id_col} AS STRING) AS unique_id,
    CAST(DATE_TRUNC('week', {ds_col}) + INTERVAL 6 DAY AS DATE) AS ds,
    SUM(CAST({y_col} AS DOUBLE)) AS y
FROM {catalog}.{schema}.{table_name}
WHERE {y_col} IS NOT NULL
GROUP BY {unique_id_col}, DATE_TRUNC('week', {ds_col}) + INTERVAL 6 DAY
```

**Monthly (`freq=M`) — align dates to month-end and aggregate:**

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
SELECT
    CAST({unique_id_col} AS STRING) AS unique_id,
    CAST(LAST_DAY({ds_col}) AS DATE) AS ds,
    SUM(CAST({y_col} AS DOUBLE)) AS y
FROM {catalog}.{schema}.{table_name}
WHERE {y_col} IS NOT NULL
GROUP BY {unique_id_col}, LAST_DAY({ds_col})
```

**Sub-hourly (`freq={n}min`, e.g. `freq=15min`) — floor timestamps to the n-minute grid and aggregate:**

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
SELECT
    CAST({unique_id_col} AS STRING) AS unique_id,
    CAST(TIMESTAMP_SECONDS(FLOOR(UNIX_SECONDS({ds_col}) / ({n} * 60)) * ({n} * 60)) AS TIMESTAMP) AS ds,
    AVG(CAST({y_col} AS DOUBLE)) AS y
FROM {catalog}.{schema}.{table_name}
WHERE {y_col} IS NOT NULL
GROUP BY {unique_id_col}, TIMESTAMP_SECONDS(FLOOR(UNIX_SECONDS({ds_col}) / ({n} * 60)) * ({n} * 60))
```

Use `AVG` for a rate or price and `SUM` for a volume (confirmed in Step 5). Duplicate timestamps that fall in the same step (e.g. 14:07:00 and 14:08:30 at 15min) are aggregated, not kept. For `freq=1min`, `DATE_TRUNC('MINUTE', {ds_col})` is an equivalent grid floor.

If exogenous regressors were selected, include them as additional columns (use `SUM` for numeric regressors when aggregating, and `FIRST` or `MAX` for categorical regressors when aggregating). For sub-hourly data, aggregate numeric regressors with the same function as the target.

Verify creation:

```sql
SELECT COUNT(*) AS count FROM {catalog}.{schema}.{use_case}_train_data
```

### Step 6 verification: Date alignment (MANDATORY)

> ⛔ **This step is not optional and cannot be skipped.** It exists to catch any case where Step 6 produced misaligned `ds` values (e.g. the Daily template was used for monthly data). Run the check matching `{freq}`. **If `misaligned_rows > 0`, abort, log the failure, and re-create `{use_case}_train_data` using the correct template from Step 6 — do NOT proceed to imputation, anomaly handling, or scoring data creation until this check passes.**

**Monthly (`freq=M`):**

```sql
SELECT COUNT(*) AS misaligned_rows
FROM {catalog}.{schema}.{use_case}_train_data
WHERE ds <> LAST_DAY(ds)
```

**Weekly (`freq=W`):**

```sql
SELECT COUNT(*) AS misaligned_rows
FROM {catalog}.{schema}.{use_case}_train_data
WHERE ds <> DATE_TRUNC('week', ds) + INTERVAL 6 DAY
```

**Sub-hourly (`freq={n}min`):** every `ds` must be on the n-minute grid (replace `{n}` with the step, e.g. `15`):

```sql
SELECT COUNT(*) AS misaligned_rows
FROM {catalog}.{schema}.{use_case}_train_data
WHERE ds <> TIMESTAMP_SECONDS(FLOOR(UNIX_SECONDS(ds) / ({n} * 60)) * ({n} * 60))
```

**Daily (`freq=D`) and Hourly (`freq=H`):** no alignment check required (any date / timestamp value is valid). Skip this step.

Report the verification result to the user as a single line:
- On success: `Date alignment check (freq={freq}): PASS (0 misaligned rows)`
- On failure: `Date alignment check (freq={freq}): FAIL (N misaligned rows) — re-creating the table.` Then re-run Step 6 with the correct template and re-run this check before proceeding.

### Step 6a: Create {use_case}_scoring_data (if dynamic future regressors)

**Only run this step if the user selected dynamic future regressors (`dynamic_future_numerical` or `dynamic_future_categorical`) in Step 5a.**

The scoring table must contain one row per `unique_id` × future `ds` for each date in the forecast horizon, with all dynamic future regressor columns populated. During scoring, `run_forecast` unions this table with `train_data` via `unionByName(score_df, allowMissingColumns=True)` — columns present in `train_data` but absent from the scoring table (such as `y`) are automatically filled with NULL.

**Required schema — must match the Rossmann example pattern** (see [local_univariate_external_regressors_daily.ipynb](https://github.com/databricks-industry-solutions/many-model-forecasting/blob/main/examples/external_regressors/local_univariate_external_regressors_daily.ipynb)):


| Column                                   | Type                                       | Description                                                            |
| ---------------------------------------- | ------------------------------------------ | ---------------------------------------------------------------------- |
| `unique_id`                              | STRING                                     | Series identifier (same column as in `train_data`)                     |
| `ds`                                     | DATE or TIMESTAMP                          | Future dates only — dates beyond the last training date                |
| Each `static_features` column            | DOUBLE (if label-encoded) or original type | Static feature values (constant per series — joined from `train_data`) |
| Each `dynamic_future_numerical` column   | DOUBLE / FLOAT / INT                       | Known future numerical regressor values                                |
| Each `dynamic_future_categorical` column | STRING / INT                               | Known future categorical regressor values                              |


**Do NOT include the target column (`y`).** The `allowMissingColumns=True` union fills it as NULL automatically. This matches the Rossmann example where `rossmann_daily_test` has `Store`, `Date`, and the regressor columns but no `Sales`.

**Do NOT include `dynamic_historical_`* columns.** These are past-only (not relevant for future dates) and have no meaningful values for the forecast horizon. The `allowMissingColumns=True` union fills them with NULL for scoring rows. Models that use dynamic historical features (NeuralForecast) only consume them from the historical context window, not from the future scoring rows.

**MUST include `static_features` columns.** When `run_forecast` unions `train_data` and `scoring_data` via `unionByName(..., allowMissingColumns=True)`, any columns missing from the scoring table are filled with NULL. Models that use static features at inference time (NeuralForecast, Chronos-2, TimesFM) would receive NaN instead of the actual category, degrading forecast quality. Populating the static feature columns in the scoring table by joining each `unique_id` against its static values from `train_data` avoids this.

**Every model that uses dynamic future columns needs a complete horizon.** Each series MUST have exactly one row for every future date in the forecast horizon, with no duplicate `(unique_id, ds)` rows and no NULL in any dynamic future column. Models handle gaps differently, and none of them well: foundationforecast (`FF*`) models and NeuralForecast raise errors, which fails the whole model; StatsForecast drops series with missing dates and returns NaN forecasts for NULL values; and MLForecast silently fills gaps (forward/back fill, then 0) and forecasts from made-up values. So the NULL handling below should fill values rather than drop rows, and the Step 6a validation must show `series_missing_scoring = 0` and full horizon coverage for every series.

#### Source: same table (option a)

If the future regressor values come from the **same source table** (rows beyond the training period's end date):

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_scoring_data AS
SELECT
    s.unique_id,
    s.ds,
    {for each static_feature col: t.{col},}
    {for each dynamic_future col: s.{col},}
FROM (
    SELECT
        CAST({unique_id_col} AS STRING) AS unique_id,
        CAST({ds_col} AS DATE) AS ds,
        {dynamic_future_columns}
    FROM {catalog}.{schema}.{table_name}
    WHERE {ds_col} > (SELECT MAX(ds) FROM {catalog}.{schema}.{use_case}_train_data)
) s
JOIN (
    SELECT DISTINCT unique_id, {static_feature_columns}
    FROM {catalog}.{schema}.{use_case}_train_data
) t ON s.unique_id = t.unique_id
```

Adjust the `CAST({ds_col} ...)` and date filtering to match the detected frequency (TIMESTAMP for hourly and sub-hourly, DATE for daily/weekly/monthly). For weekly/monthly frequencies, apply the same alignment logic as Step 6 (e.g., `DATE_TRUNC('week', ...) + INTERVAL 6 DAY` for weekly, `LAST_DAY(...)` for monthly) and aggregate regressors accordingly. For sub-hourly frequencies, floor `ds` to the n-minute grid and aggregate as in the sub-hourly template of Step 6 (`TIMESTAMP_SECONDS(FLOOR(UNIX_SECONDS(...) / (n * 60)) * (n * 60))`).

> ⛔ **The Step 6 verification applies to `{use_case}_scoring_data` as well.** After creating it, re-run the matching `misaligned_rows` check against `{use_case}_scoring_data`. If `misaligned_rows > 0`, abort and re-create the scoring table — `run_forecast` aligns scoring rows to training rows by exact `(unique_id, ds)` match, so any drift here silently breaks scoring.

If no `static_features` were selected, omit the `JOIN` and the static columns — the scoring table only needs `unique_id`, `ds`, and the dynamic future columns.

#### Source: separate table (option b)

If the future regressor values come from a **separate table**:

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_scoring_data AS
SELECT
    s.unique_id,
    s.ds,
    {for each static_feature col: t.{col},}
    {for each dynamic_future col: s.{col},}
FROM (
    SELECT
        CAST({future_unique_id_col} AS STRING) AS unique_id,
        CAST({future_ds_col} AS DATE) AS ds,
        {dynamic_future_columns}
    FROM {catalog}.{schema}.{future_regressor_table}
    WHERE {future_ds_col} > (SELECT MAX(ds) FROM {catalog}.{schema}.{use_case}_train_data)
) s
JOIN (
    SELECT DISTINCT unique_id, {static_feature_columns}
    FROM {catalog}.{schema}.{use_case}_train_data
) t ON s.unique_id = t.unique_id
```

If no `static_features` were selected, omit the `JOIN` and the static columns.

Ask the user to confirm the column mapping for `unique_id` and `ds` in the separate table if the column names differ from the source training table.

#### Validation

After creating the scoring table, verify coverage:

```sql
-- Check row count and date range
SELECT
    COUNT(*) AS scoring_rows,
    COUNT(DISTINCT unique_id) AS n_series,
    MIN(ds) AS min_future_ds,
    MAX(ds) AS max_future_ds
FROM {catalog}.{schema}.{use_case}_scoring_data
```

```sql
-- Check that every training series has scoring rows
SELECT COUNT(*) AS series_missing_scoring
FROM (
    SELECT DISTINCT unique_id FROM {catalog}.{schema}.{use_case}_train_data
    EXCEPT
    SELECT DISTINCT unique_id FROM {catalog}.{schema}.{use_case}_scoring_data
)
```

```sql
-- Check for NULL values in dynamic future regressor columns
SELECT
    {for each col in dynamic_future_columns:
    SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) AS {col}_nulls,}
    COUNT(*) AS total_rows
FROM {catalog}.{schema}.{use_case}_scoring_data
```

**If `series_missing_scoring > 0`**, warn the user:

> "⚠️ {series_missing_scoring} series in training data have no future regressor values in the scoring table. These series will be dropped from scoring. Would you like to (a) proceed anyway, (b) exclude those series from training too, or (c) provide a corrected scoring source?"

> ℹ️ **Note on the reverse direction.** This validation only detects series that are in training but missing from scoring. The opposite case — series present in scoring but later removed from training (e.g. excluded during imputation in Step 7c) — is the one that causes the empty-group `ValueError` at scoring time. Because exclusion happens *after* this step, that reconciliation is deferred to Step 8d, which runs once all training-table mutations are complete.

#### ⛔ STOP GATE — Scoring data NULL handling

**If any dynamic future columns have NULLs, always ask the user how to handle them. Do NOT proceed until the user confirms.**

Present the NULL summary and ask for a strategy:

```
AskUserQuestion:
  "The scoring table has NULL values in some dynamic future regressor columns:

   {for each column with nulls:
   • {col}: {n_nulls} NULLs out of {total_rows} rows ({null_pct}%)}

   NULL regressor values will cause errors or silently drop affected series
   during forecasting. How would you like to fill them?

   (a) Forward fill — carry the last known value from training data forward
       (good for slowly changing features like price or staffing level)
   (b) Fill with a specific value — enter a default per column
       (good for binary flags like promo=0, open=1)
   (c) Fill with the column's mode (most frequent value)
       (good for categorical columns like day_of_week or holiday)
   (d) Fill with the column's mean (numerical columns only)
       (good for continuous regressors like temperature)
   (e) Drop rows with NULLs — remove incomplete future dates
       (⚠️ leaves gaps in the forecast horizon, which breaks the same models as NULLs)
   (f) Proceed as-is — keep NULLs (⚠️ may cause pipeline errors)"
```

**WAIT for the user to respond. Do NOT apply any fill strategy until the user confirms.**

Apply the chosen strategy:

- **(a) Forward fill**: For each series, carry the last known value from the training table into the scoring rows:
  ```sql
  -- For each column with NULLs, get the last known value per series from train_data
  MERGE INTO {catalog}.{schema}.{use_case}_scoring_data AS s
  USING (
      SELECT unique_id, MAX_BY({col}, ds) AS v
      FROM {catalog}.{schema}.{use_case}_train_data
      WHERE {col} IS NOT NULL
      GROUP BY unique_id
  ) AS l
  ON s.unique_id = l.unique_id
  WHEN MATCHED AND s.{col} IS NULL THEN UPDATE SET {col} = l.v
  ```
- **(b) Fill with specific value**: Ask the user for a default value per column, then:
  ```sql
  UPDATE {catalog}.{schema}.{use_case}_scoring_data
  SET {col} = {user_specified_default}
  WHERE {col} IS NULL
  ```
- **(c) Fill with mode**:
  ```sql
  UPDATE {catalog}.{schema}.{use_case}_scoring_data
  SET {col} = (
      SELECT {col} FROM {catalog}.{schema}.{use_case}_train_data
      GROUP BY {col} ORDER BY COUNT(*) DESC LIMIT 1
  )
  WHERE {col} IS NULL
  ```
- **(d) Fill with mean** (numerical columns only):
  ```sql
  UPDATE {catalog}.{schema}.{use_case}_scoring_data
  SET {col} = (SELECT AVG({col}) FROM {catalog}.{schema}.{use_case}_train_data)
  WHERE {col} IS NULL
  ```
- **(e) Drop rows**: Remove incomplete rows from the scoring table:
  ```sql
  DELETE FROM {catalog}.{schema}.{use_case}_scoring_data
  WHERE {col_1} IS NULL OR {col_2} IS NULL OR ...
  ```
- **(f) Proceed as-is**: Skip — warn the user again that this may cause pipeline errors.

After applying the chosen strategy (unless option f), verify no NULLs remain:

```sql
SELECT
    {for each col in dynamic_future_columns:
    SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) AS {col}_nulls,}
    COUNT(*) AS total_rows
FROM {catalog}.{schema}.{use_case}_scoring_data
```

If NULLs still remain (e.g., forward fill had no non-NULL training value), warn the user and suggest a fallback strategy.

Present the final scoring table summary to the user before continuing.

### Step 6b: Encode and type-safe categorical covariates

**Run this step whenever categorical covariate columns are present** — i.e., any of `{static_features}`, `{dynamic_future_categorical}`, or `{dynamic_historical_categorical}` are listed, regardless of whether they are string-typed or already numeric.

#### Step 6b-i: Detect covariate columns that need encoding or type-casting

```sql
DESCRIBE TABLE {catalog}.{schema}.{use_case}_train_data
```

Inspect every column listed in `{static_features}`, `{dynamic_future_categorical}`, and `{dynamic_historical_categorical}`. Classify each into one of two buckets:

1. **Needs encoding** — data type is non-numerical (`STRING`, `BOOLEAN`, `BINARY`, etc.). These must be label-encoded and cast to DOUBLE (Steps 6b-ii through 6b-v).
2. **Needs type-cast only** — data type is an integer type (`INT`, `BIGINT`, `SMALLINT`, `TINYINT`) but not yet `DOUBLE` or `FLOAT`. These are already numeric (possibly pre-encoded from the source) and do not need label encoding, but **must be cast to DOUBLE** for compatibility with the forecasting pipeline.
3. **No action needed** — data type is already `DOUBLE`, `FLOAT`, or `DECIMAL`. Skip.

If **no columns need encoding** (bucket 1 is empty), skip the encoding steps (6b-ii through 6b-v) but still execute Step 6b-i-a below for type-casting, then skip to Step 6b-vi.

If **no columns need encoding or type-casting** (both bucket 1 and bucket 2 are empty), skip Step 6b entirely.

#### Step 6b-i-a: Cast pre-encoded integer covariate columns to DOUBLE

For each column in **bucket 2** (integer-typed, no encoding needed), cast to DOUBLE in `train_data`:

```sql
ALTER TABLE {catalog}.{schema}.{use_case}_train_data
    ALTER COLUMN {col} TYPE DOUBLE
```

If `{use_case}_scoring_data` exists and contains the same column, cast it there too:

```sql
ALTER TABLE {catalog}.{schema}.{use_case}_scoring_data
    ALTER COLUMN {col} TYPE DOUBLE
```

> **Note:** Delta tables reject `INT → DOUBLE` with `DELTA_UNSUPPORTED_ALTER_TABLE_CHANGE_COL_OP` unless type widening is enabled. If the `ALTER` fails, recreate the table with `CREATE OR REPLACE TABLE ... AS SELECT ..., CAST({col} AS DOUBLE) AS {col}, ...`.

This step runs **before** any label encoding and ensures that all categorical covariate columns — whether they arrived as strings or pre-encoded integers — end up as DOUBLE in both tables.

#### ⛔ STOP GATE — Step 6b-ii: Warn user and confirm encoding strategy

**Do NOT apply any encoding until the user confirms.**

```
AskUserQuestion:
  "⚠️  The following categorical covariate columns have non-numerical data types
   and need to be encoded before forecasting:

   {for each non-numerical column:
   • {col} (type: {data_type}, {n_unique} unique values) — in list: {which_list}}

   The default encoding strategy is LABEL ENCODING (ordinal):
   each unique string value is mapped to an integer (0, 1, 2, …) via
   alphabetical ordering. A lookup table is saved for decoding in post-processing.

   ⚠️  IMPORTANT TRADE-OFF: Label encoding implies a false ordinal relationship
   between categories (e.g., 'holiday'=0 < 'none'=1 < 'sale'=2). This is
   acceptable for neural network models (global/foundation/foundationforecast) which
   learn non-linear mappings, but is statistically inappropriate for linear models
   (StatsForecast). Of the foundationforecast models, only FFChronos2 and
   FFChronos2Small could read the raw strings; the others need numeric codes, so
   encoding keeps every FF* model usable.

   How would you like to proceed?
   (a) Apply label encoding (default — recommended for this pipeline)
   (b) Skip encoding — I'll handle encoding myself and come back
   (c) Drop these categorical columns entirely — run without them"
```

**WAIT for the user to respond.**

- If **(a)**: proceed with Step 6b-iii below.
- If **(b)**: stop the pipeline here. Inform the user they can re-run Skill 1 from this step after applying their own encoding to the `{use_case}_train_data` and `{use_case}_scoring_data` tables.
- If **(c)**: remove the listed columns from `{use_case}_train_data` and `{use_case}_scoring_data`, clear them from the covariate lists (`{static_features}`, `{dynamic_future_categorical}`, `{dynamic_historical_categorical}`), and skip to Step 7.

#### Step 6b-iii: Create encoding lookup table

For each string-typed categorical column, build a deterministic mapping from string values to integer codes:

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_label_encoding AS
SELECT '{col}' AS column_name, {col} AS original_value,
       DENSE_RANK() OVER (ORDER BY {col}) - 1 AS encoded_value
FROM (
    SELECT DISTINCT {col} FROM {catalog}.{schema}.{use_case}_train_data
    WHERE {col} IS NOT NULL
    UNION
    SELECT DISTINCT {col} FROM {catalog}.{schema}.{use_case}_scoring_data
    WHERE {col} IS NOT NULL
)
```

If multiple categorical columns need encoding, union the results for all columns into the same lookup table. Using `UNION` across both train and scoring tables ensures every category value gets a consistent code.

#### Step 6b-iv: Apply encoding to train_data

For each categorical column, replace string values with DOUBLE-typed encoded values:

```sql
MERGE INTO {catalog}.{schema}.{use_case}_train_data AS t
USING (
    SELECT original_value, encoded_value
    FROM {catalog}.{schema}.{use_case}_label_encoding
    WHERE column_name = '{col}'
) AS enc
ON t.{col} = enc.original_value
WHEN MATCHED THEN UPDATE SET {col} = CAST(enc.encoded_value AS STRING)
```

Then cast the column to DOUBLE type:

```sql
ALTER TABLE {catalog}.{schema}.{use_case}_train_data
    ALTER COLUMN {col} TYPE DOUBLE
```

> **Note:** Delta tables reject `STRING → DOUBLE` with `DELTA_UNSUPPORTED_ALTER_TABLE_CHANGE_COL_OP`, so on Delta skip the `MERGE` + `ALTER` pair and recreate the table in one pass instead: `CREATE OR REPLACE TABLE ... AS SELECT ..., CAST(enc_{col}.encoded_value AS DOUBLE) AS {col}, ... FROM {use_case}_train_data t LEFT JOIN (SELECT original_value, encoded_value FROM {use_case}_label_encoding WHERE column_name = '{col}') enc_{col} ON t.{col} = enc_{col}.original_value` (one `LEFT JOIN` per encoded column; integer columns from Step 6b-i-a can be cast in the same statement).

#### Step 6b-v: Apply the same encoding to scoring_data

**Only if `{use_case}_scoring_data` exists and contains the same categorical columns.**

Apply the identical `MERGE` and `ALTER COLUMN ... TYPE DOUBLE` steps from Step 6b-iv to `{use_case}_scoring_data`, using the same `{use_case}_label_encoding` lookup table. This ensures consistent encoding and type across training and scoring.

Because Step 6a now includes `static_features` in the scoring table, any string-typed static feature columns that were encoded in `train_data` must also be encoded in `scoring_data`. Apply encoding to **all** categorical columns present in the scoring table — both dynamic future categoricals and static feature columns. All encoded columns must be DOUBLE in both tables.

#### Step 6b-vi: Report encoding summary

Present the encoding summary to the user:

```
"Categorical columns encoded (label encoding):
 {for each encoded column:
 • {col}: {n_unique} unique values → codes 0.0..{max_code}.0
   (mapping saved to {catalog}.{schema}.{use_case}_label_encoding)}

 The lookup table can be used to decode values back to original labels
 in post-processing."
```

The covariate lists carried forward remain unchanged — columns stay in their original lists (`{dynamic_future_categorical}`, `{dynamic_historical_categorical}`, `{static_features}`). The encoding converts the storage type from string to DOUBLE, but the semantic classification as "categorical" is preserved for downstream model configuration.

### Step 7: Missing Data Assessment & Imputation

Missing data in time series comes in three forms, all of which must be detected:

- **Explicit NULLs**: Rows exist but `y` is NULL.
- **Interior gaps**: Entire rows are absent between the first and last timestamp of a series.
- **Trailing gaps**: A series ends before the global max date. For example, if most series run through Dec 2024 but three end at Nov 2024, those three have a one-month trailing gap. This is critical to detect because MMF expects all series to share the same end date.

#### Step 7a: Generate date spine and detect all gaps

Use each series' own `min_ds` (series may legitimately start at different times) but the **global** `max_ds` across all series (so trailing gaps are detected):

```sql
WITH global_max AS (
  SELECT MAX(ds) AS max_ds
  FROM {catalog}.{schema}.{use_case}_train_data
),
series_bounds AS (
  SELECT unique_id, MIN(ds) AS min_ds
  FROM {catalog}.{schema}.{use_case}_train_data
  GROUP BY unique_id
),
date_spine AS (
  SELECT s.unique_id, EXPLODE(SEQUENCE(s.min_ds, g.max_ds, INTERVAL 1 DAY)) AS expected_ds
  FROM series_bounds s
  CROSS JOIN global_max g
),
spine_joined AS (
  SELECT
    sp.unique_id,
    sp.expected_ds AS ds,
    t.y
  FROM date_spine sp
  LEFT JOIN {catalog}.{schema}.{use_case}_train_data t
    ON sp.unique_id = t.unique_id AND sp.expected_ds = t.ds
)
SELECT
  unique_id,
  COUNT(*) AS expected_count,
  SUM(CASE WHEN y IS NOT NULL THEN 1 ELSE 0 END) AS actual_count,
  SUM(CASE WHEN y IS NULL THEN 1 ELSE 0 END) AS missing_count,
  ROUND(SUM(CASE WHEN y IS NULL THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS missing_pct
FROM spine_joined
GROUP BY unique_id
ORDER BY missing_pct DESC
```

The `SEQUENCE` interval changes by frequency:

- Hourly (`freq=H`): `INTERVAL 1 HOUR`
- Daily (`freq=D`): `INTERVAL 1 DAY`
- Weekly (`freq=W`): `INTERVAL 7 DAY`
- Sub-hourly (`freq={n}min`): `INTERVAL {n} MINUTE` (e.g. `INTERVAL 15 MINUTE`)
- Monthly (`freq=M`): see the drift-safe pattern below — do NOT sequence directly on month-end dates.

> ⛔ **MANDATORY for `freq=M` — drift-safe month spine.** For monthly data, `{use_case}_train_data.ds` values are month-END dates (`LAST_DAY`). You MUST NOT build the spine as `SEQUENCE(min_ds, max_ds, INTERVAL 1 MONTH)` directly: `SEQUENCE` computes `start + i·months`, so a start on the 30th/28th (a short-month end) lands on the 30th/28th of every later month, which is **not** the true last day of 31-day months. The `LEFT JOIN ... ON sp.expected_ds = t.ds` then misses every 31-day month and reports ~58% phantom "missing" for any series whose first month is a 30- or 28-day month. Instead, sequence on month-**starts** and wrap each element in `LAST_DAY(...)` so every generated `ds` is the true month-end (which is exactly what MMF requires and what the Step 6 verification checks):
>
> ```sql
> date_spine AS (
>   SELECT unique_id, LAST_DAY(m) AS expected_ds
>   FROM (
>     SELECT s.unique_id,
>            EXPLODE(SEQUENCE(TRUNC(s.min_ds, 'MM'), TRUNC(g.max_ds, 'MM'), INTERVAL 1 MONTH)) AS m
>     FROM series_bounds s CROSS JOIN global_max g
>   )
> )
> ```
>
> The resulting spine dates are still month-end (`LAST_DAY`), so the join to `{use_case}_train_data` matches correctly and the Step 6 verification check (`ds <> LAST_DAY(ds)`) still passes. Hourly/sub-hourly/Daily/Weekly spines are unaffected — sequencing directly on the actual dates is exact for those frequencies (weekly steps of 7 days preserve the ISO-week-end Sunday).

Before presenting the summary, also identify series with **trailing gaps** — i.e., series whose last observed data point is earlier than the global maximum date:

```sql
WITH global_max AS (
  SELECT MAX(ds) AS max_ds FROM {catalog}.{schema}.{use_case}_train_data
),
series_last AS (
  SELECT unique_id, MAX(ds) AS last_ds
  FROM {catalog}.{schema}.{use_case}_train_data
  WHERE y IS NOT NULL
  GROUP BY unique_id
)
SELECT s.unique_id, s.last_ds, g.max_ds,
       DATEDIFF(g.max_ds, s.last_ds) AS trailing_gap_days
FROM series_last s CROSS JOIN global_max g
WHERE s.last_ds < g.max_ds
ORDER BY trailing_gap_days DESC
```

Report the trailing-gap series as part of the summary below.

#### ⛔ STOP GATE — Step 7b: Present summary and ask user for imputation strategy

**Do NOT proceed until the user chooses an imputation strategy.**

```
AskUserQuestion:
  "Missing data summary (including interior and trailing gaps):
   - {n_clean} series are complete (no gaps)
   - {n_low} series have < 5% missing → Suggest: linear interpolation (avg of neighbors)
   - {n_mid} series have 5-20% missing → Suggest: forward fill (last known value)
   - {n_high} series have > 20% missing → Suggest: exclude from forecasting

   Trailing gaps detected:
   - {n_trailing} series end before the global max date ({global_max_ds})
   - These series are missing the most recent data points and will show as
     NULL rows after the spine backfill. They are included in the counts above.
   [list each trailing-gap series, its last observed date, and the gap size]

   How would you like to proceed?
   (a) Apply suggested strategy
   (b) Use a single strategy for all (interpolation / forward fill / fill with 0 / drop nulls)
   (c) Skip imputation — keep nulls as-is
   (d) Adjust the exclusion threshold (currently 20%)"
```

**WAIT for the user to respond. Do NOT apply any imputation until the user confirms their choice.**

#### Step 7c: Backfill the date spine and apply imputation

First, replace `{use_case}_train_data` with the complete spine (using global `max_ds`) so that implicit gaps and trailing gaps become explicit NULL rows:

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
WITH global_max AS (
  SELECT MAX(ds) AS max_ds FROM {catalog}.{schema}.{use_case}_train_data
),
series_bounds AS (
  SELECT unique_id, MIN(ds) AS min_ds
  FROM {catalog}.{schema}.{use_case}_train_data
  GROUP BY unique_id
),
date_spine AS (
  SELECT s.unique_id, EXPLODE(SEQUENCE(s.min_ds, g.max_ds, INTERVAL 1 DAY)) AS expected_ds
  FROM series_bounds s CROSS JOIN global_max g
)
SELECT sp.unique_id, sp.expected_ds AS ds, t.y
       {for each covariate col in static_features + dynamic_future_* + dynamic_historical_*: , t.{col}}
FROM date_spine sp
LEFT JOIN {catalog}.{schema}.{use_case}_train_data t
  ON sp.unique_id = t.unique_id AND sp.expected_ds = t.ds
```

The `SEQUENCE` interval must match the detected frequency (same as Step 7a). **For `freq=M`, use the drift-safe month spine from Step 7a** (sequence on `TRUNC(min_ds,'MM')` month-starts, then wrap in `LAST_DAY(...)`) — NOT `SEQUENCE(min_ds, max_ds, INTERVAL 1 MONTH)` on month-end dates. Otherwise the backfilled rows land on wrong days (e.g. `2021-10-30` instead of `2021-10-31`), which both mis-joins the original data and fails the Step 6 verification `ds <> LAST_DAY(ds)` check.

> ⛔ **Carry ALL covariate columns through the backfill.** If any exogenous regressors were selected, the `SELECT` MUST include every covariate column (`t.{col}` for each of `{static_features}`, `{dynamic_future_numerical}`, `{dynamic_future_categorical}`, `{dynamic_historical_numerical}`, `{dynamic_historical_categorical}`) — NOT just `y`. Backfilled spine rows (interior gaps and trailing gaps) have no match in the join, so their covariate values come back NULL. These NULLs are then repaired in Step 7d. Dropping the covariate columns here (selecting only `unique_id, ds, y`) would silently discard the regressors and break exogenous models downstream. For univariate runs (no regressors) this reduces to the original `unique_id, ds, y` select.

Then apply the chosen imputation on the now-explicit NULLs:

- **Linear interpolation**: `(LAG(y) IGNORE NULLS OVER (PARTITION BY unique_id ORDER BY ds) + LEAD(y) IGNORE NULLS OVER (PARTITION BY unique_id ORDER BY ds)) / 2`
- **Forward fill**: `LAST_VALUE(y) IGNORE NULLS OVER (PARTITION BY unique_id ORDER BY ds ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)`
- **Fill with 0**: `COALESCE(y, 0)` — appropriate for count/demand data where absence means zero activity
- **Exclusion**: Remove series exceeding the threshold from `{use_case}_train_data`. ⚠️ If `{use_case}_scoring_data` exists, these excluded series MUST also be removed from it — Step 8d does this reconciliation after all training-table mutations complete.

> **Trailing-gap fallback (required after interpolation).** Linear interpolation needs a future neighbor via `LEAD(y) IGNORE NULLS`. For trailing gaps — rows beyond a series' last observed value — there is no future data point, so `LEAD` returns NULL and interpolation leaves those rows unfilled. After applying interpolation, always run a forward-fill pass on any remaining NULLs:
>
> ```sql
> CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
> SELECT
>     unique_id,
>     ds,
>     COALESCE(y, LAST_VALUE(y) IGNORE NULLS OVER (
>         PARTITION BY unique_id ORDER BY ds
>         ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
>     )) AS y
>     {for each covariate col: , {col}}
> FROM {catalog}.{schema}.{use_case}_train_data
> ```
>
> This only affects trailing positions where interpolation could not reach. Forward-fill and fill-with-0 strategies do not need this extra step.

After imputation, verify no NULLs remain:

```sql
SELECT COUNT(*) AS remaining_nulls
FROM {catalog}.{schema}.{use_case}_train_data
WHERE y IS NULL
```

If `remaining_nulls > 0`, warn the user and suggest excluding those series or switching to forward-fill.

Log the count of imputed values per series and excluded series for the cleaning report.

#### Step 7d: Impute covariate columns on backfilled rows (MANDATORY if exogenous regressors)

> ⛔ **This step is not optional whenever any exogenous regressors were selected.** The Step 7c spine backfill creates rows for interior gaps and trailing gaps. Those rows get `y` imputed (Step 7c), but their **covariate columns are NULL** because they had no match in the join. Since Step 7c already imputes `y`, those rows now pass the pipeline's `_df = df[df[target].notnull()]` filter at scoring time and carry their NULL covariates into model fitting. Regressor-using local models (notably `StatsForecastAutoArima`, which runs an OLS of `y` on the regressor matrix during model selection) then fail with `MissingDataError: exog contains inf or nans`. This mirrors the scoring-side NULL handling in Step 6a — the training table needs the same treatment. Because `data_quality_check=False` at runtime, nothing downstream repairs these NULLs, so it must be done here.

**Skip this step entirely if no exogenous regressors were selected (univariate run).**

By this point (after Step 6b encoding) every covariate column — numeric or label-encoded categorical — is a numeric (`DOUBLE`) column, so a single forward-fill → back-fill pass per series repairs them all:

- **Static features** are constant per series, so forward/back-fill fully recovers the correct value.
- **Dynamic future / historical** regressors carry the last known value forward into gaps (and the first known value backward for any leading gap).

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_train_data AS
SELECT
    unique_id,
    ds,
    y
    {for each covariate col in static_features + dynamic_future_* + dynamic_historical_*:
    , COALESCE(
        LAST_VALUE({col}) IGNORE NULLS OVER (
            PARTITION BY unique_id ORDER BY ds
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        FIRST_VALUE({col}) IGNORE NULLS OVER (
            PARTITION BY unique_id ORDER BY ds
            ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING
        )
      ) AS {col}}
FROM {catalog}.{schema}.{use_case}_train_data
```

Then verify no covariate NULLs remain on any row with a valid `y` (every count MUST be 0):

```sql
SELECT
    {for each covariate col:
    SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) AS {col}_nulls,}
    COUNT(*) AS total_rows
FROM {catalog}.{schema}.{use_case}_train_data
WHERE y IS NOT NULL
```

Report the result as a single line:
- On success: `Training covariate NULL check: PASS (0 nulls across all covariate columns)`.
- If any `{col}_nulls > 0` (e.g. a series had no non-NULL value for a covariate at all), warn the user and either drop the affected series or fill the column with a global default (mean for numeric, mode for encoded categorical) before proceeding.

### Step 8: Anomaly Detection & Analysis Report

First, compute IQR statistics and flag anomalies per series:

```sql
WITH stats AS (
  SELECT unique_id,
         PERCENTILE(y, 0.25) AS q1,
         PERCENTILE(y, 0.75) AS q3,
         PERCENTILE(y, 0.75) - PERCENTILE(y, 0.25) AS iqr
  FROM {catalog}.{schema}.{use_case}_train_data
  GROUP BY unique_id
),
flagged AS (
  SELECT t.unique_id, t.ds, t.y,
         s.q1, s.q3, s.iqr,
         s.q1 - 1.5 * s.iqr AS lower_bound,
         s.q3 + 1.5 * s.iqr AS upper_bound,
         CASE WHEN t.y < s.q1 - 1.5 * s.iqr OR t.y > s.q3 + 1.5 * s.iqr
              THEN TRUE ELSE FALSE END AS is_anomaly
  FROM {catalog}.{schema}.{use_case}_train_data t
  JOIN stats s ON t.unique_id = s.unique_id
)
SELECT unique_id,
       COUNT(*) AS total_points,
       SUM(CASE WHEN is_anomaly THEN 1 ELSE 0 END) AS anomaly_count,
       ROUND(SUM(CASE WHEN is_anomaly THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS anomaly_pct,
       MIN(CASE WHEN is_anomaly THEN y END) AS min_anomaly,
       MAX(CASE WHEN is_anomaly THEN y END) AS max_anomaly,
       MIN(lower_bound) AS lower_bound,
       MAX(upper_bound) AS upper_bound
FROM flagged
GROUP BY unique_id
HAVING anomaly_count > 0
ORDER BY anomaly_pct DESC
```

#### Step 8a: Generate anomaly analysis report

**Always generate and present an anomaly report before asking the user how to handle anomalies.**

Present the following report to the user:

```
═══════════════════════════════════════════════════════
          ANOMALY ANALYSIS REPORT
          Use case: {use_case}
═══════════════════════════════════════════════════════

OVERALL SUMMARY
  Total series analyzed:     {total_series}
  Series with anomalies:     {n_affected} ({affected_pct}%)
  Series without anomalies:  {n_clean} ({clean_pct}%)
  Total anomalous points:    {total_anomalies} out of {total_points} ({overall_anomaly_pct}%)

SEVERITY DISTRIBUTION
  Low    (< 1% anomalous):   {n_low_severity} series
  Medium (1-5% anomalous):   {n_med_severity} series
  High   (> 5% anomalous):   {n_high_severity} series

TOP 10 MOST AFFECTED SERIES
  ┌──────────────┬─────────┬───────────┬────────────┬────────────┬──────────────┐
  │ unique_id    │ total   │ anomalies │ anomaly_%  │ min_anom   │ max_anom     │
  ├──────────────┼─────────┼───────────┼────────────┼────────────┼──────────────┤
  │ {id_1}       │ {n_1}   │ {a_1}     │ {p_1}%     │ {min_1}    │ {max_1}      │
  │ ...          │ ...     │ ...       │ ...        │ ...        │ ...          │
  └──────────────┴─────────┴───────────┴────────────┴────────────┴──────────────┘

IQR BOUNDS (1.5× multiplier)
  Typical lower bound range: {min_lower} to {max_lower}
  Typical upper bound range: {min_upper} to {max_upper}

═══════════════════════════════════════════════════════
```

#### ⛔ STOP GATE — Step 8b: Ask user how to handle anomalies

**Do NOT proceed until the user chooses an anomaly handling strategy.**

```
AskUserQuestion:
  "Based on the anomaly analysis report above:
   - {n_clean} series have no anomalies
   - {n_affected} series have outliers ({total_anomalies} points total, {anomaly_pct}% overall)
   - Default capping range: [Q1 - 1.5×IQR, Q3 + 1.5×IQR]

   How would you like to proceed?
   (a) Cap at 1.5×IQR (default — moderate, removes typical outliers)
   (b) Cap at 3.0×IQR (conservative — only removes extreme outliers)
   (c) Custom multiplier: enter a value (e.g., 2.0)
   (d) Skip anomaly capping — keep all values as-is"
```

**WAIT for the user to respond. Do NOT apply any capping until the user confirms their choice.**

#### Step 8c: Apply capping (if chosen)

If the user chooses (a), (b), or (c), apply capping using the chosen `{iqr_multiplier}`:

```sql
MERGE INTO {catalog}.{schema}.{use_case}_train_data AS t
USING (
  SELECT unique_id,
         PERCENTILE(y, 0.25) AS q1,
         PERCENTILE(y, 0.75) AS q3,
         PERCENTILE(y, 0.75) - PERCENTILE(y, 0.25) AS iqr
  FROM {catalog}.{schema}.{use_case}_train_data
  GROUP BY unique_id
) AS s
ON t.unique_id = s.unique_id
WHEN MATCHED AND (t.y < s.q1 - {iqr_multiplier} * s.iqr OR t.y > s.q3 + {iqr_multiplier} * s.iqr) THEN UPDATE SET
  y = CASE
    WHEN t.y < s.q1 - {iqr_multiplier} * s.iqr THEN s.q1 - {iqr_multiplier} * s.iqr
    ELSE s.q3 + {iqr_multiplier} * s.iqr
  END
```

Databricks SQL has no `UPDATE ... FROM`; use `MERGE` as above. Its `num_updated_rows` is the total number of capped values.

Log the count of capped values per series for the cleaning report.

#### Step 8d: Reconcile scoring_data with train_data (MANDATORY if scoring_data exists)

> ⛔ **This step is not optional whenever `{use_case}_scoring_data` exists.** Step 7c can remove series from `{use_case}_train_data` (exclusion of series over the missing-data threshold, or any series dropped for other reasons). But `{use_case}_scoring_data` was created earlier in Step 6a with the **full** set of series, so any series excluded from training remains in the scoring table as an orphan. During scoring, `run_forecast` unions the scoring rows into the training source via `unionByName(score_df, allowMissingColumns=True)`; an orphan series contributes only future rows with `y = NULL`, so after the pipeline's `notnull()` filter it becomes an **empty group**. On the local StatsForecast path this makes `StatsForecast.fit` see zero series and raise `ValueError: number sections must be larger than 0.`, failing the whole run. Keeping the two tables' series sets identical is what prevents this — and it is exactly why Skills 4/5 can safely keep `data_quality_check=False`.

**Skip this step entirely if `{use_case}_scoring_data` was not created (i.e. no dynamic future regressors).**

Remove from the scoring table any series that is no longer present in the training table:

```sql
DELETE FROM {catalog}.{schema}.{use_case}_scoring_data
WHERE unique_id NOT IN (
    SELECT DISTINCT unique_id FROM {catalog}.{schema}.{use_case}_train_data
)
```

Then verify the scoring table has no series missing from training (`scoring_not_in_train` MUST be 0):

```sql
SELECT
  (SELECT COUNT(*) FROM (
     SELECT unique_id FROM {catalog}.{schema}.{use_case}_scoring_data
     EXCEPT
     SELECT unique_id FROM {catalog}.{schema}.{use_case}_train_data
  )) AS scoring_not_in_train,
  (SELECT COUNT(*) FROM (
     SELECT unique_id FROM {catalog}.{schema}.{use_case}_train_data
     EXCEPT
     SELECT unique_id FROM {catalog}.{schema}.{use_case}_scoring_data
  )) AS train_not_in_scoring
```

Report the result as a single line:
- On success: `Scoring/train series reconciliation: PASS (scoring_not_in_train=0)`.
- If `scoring_not_in_train > 0`, re-run the `DELETE` above and re-check before proceeding.

`train_not_in_scoring > 0` is a **separate** condition (training series that have no future regressor rows) already surfaced by Step 6a's `series_missing_scoring` validation. Those series are dropped from scoring by design and do NOT cause the empty-group failure, so this reconciliation step intentionally does not add rows to the scoring table.

### Step 9: Create {use_case}_cleaning_report

```sql
CREATE OR REPLACE TABLE {catalog}.{schema}.{use_case}_cleaning_report AS
SELECT
  unique_id,
  original_count,
  final_count,
  missing_filled,
  imputation_method,
  anomalies_capped,
  iqr_multiplier,
  CASE WHEN excluded THEN TRUE ELSE FALSE END AS excluded,
  exclusion_reason
FROM ...
```

Present cleaning summary to the user.

### Step 10: Generate reproducibility notebook

After all interactive decisions have been made, generate a self-contained notebook that replays the entire data preparation pipeline. This notebook allows the user (or a teammate) to re-run the exact same prep with the same parameters without going through the interactive session again.

**CRITICAL: Copy the template VERBATIM from `mmf_prep_notebook_template.ipynb`, only replacing the `{placeholder}` tokens with actual values. Do NOT add, remove, or modify any other code.**

Replace these placeholders:

- `{catalog}` → user's catalog
- `{schema}` → user's schema
- `{use_case}` → use case name
- `{source_table}` → selected source table name (table name only, not fully qualified)
- `{unique_id_col}` → source column mapped to `unique_id`
- `{ds_col}` → source column mapped to `ds`
- `{y_col}` → source column mapped to `y`
- `{freq}` → detected or user-specified frequency (`H`, `D`, `W`, `M`, or sub-hourly `{n}min`, e.g. `15min`)
- `{static_features}`, `{dynamic_future_numerical}`, `{dynamic_future_categorical}`, `{dynamic_historical_numerical}`, `{dynamic_historical_categorical}` → the Step 5a covariate columns as Python list literals, e.g. `["price", "promo"]`; `[]` when a group is unused
- `{scoring_source_table}` → table holding the future regressor values (table name only), from the Step 5a future-values question: the source table for option (a), the separate table for option (b), `""` when there are no dynamic future covariates
- `{scoring_unique_id_col}`, `{scoring_ds_col}` → the id and date columns of `{scoring_source_table}` (`""` when it is `""`)
- `{scoring_null_strategy}` → the Step 6a "Scoring data NULL handling" choice as a Python dict from each dynamic future column to `"forward_fill"`, `"mode"`, `"mean"`, `"drop"`, `"none"` or a number (the specific fill value), e.g. `{"price": "forward_fill", "promo": 0}`; `{}` when there is no scoring table
- `{categorical_encoding}` → Step 6b-ii choice: `label` for option (a), `drop` for option (c)
- `{imputation_method}` → `suggested` when the user accepted the per-series suggestions in Step 7b (interpolation below 5% missing, forward fill up to the threshold), otherwise the single method applied to every series (`interpolation`, `forward_fill`, `fill_zero`, `drop_nulls`, `none`)
- `{exclusion_threshold}` → exclusion threshold as integer (e.g., `20`)
- `{iqr_multiplier}` → IQR multiplier as float (e.g., `1.5`; `0` = skip capping)

The notebook re-creates `{use_case}_train_data`, `{use_case}_scoring_data` (when `{scoring_source_table}` is set), `{use_case}_label_encoding` (when string covariates are label-encoded) and `{use_case}_cleaning_report`.

Save the generated notebook to the **local project directory** at:

- `notebooks/{use_case}/prep_data.ipynb`

Then upload it to the Databricks workspace at `{notebook_base_path}/prep_data`.

Use the template from:

- [mmf_prep_notebook_template.ipynb](mmf_prep_notebook_template.ipynb)

### ⛔ STOP GATE — Step 11: Confirm before proceeding to next skill

Present a summary of what was done and ask whether to proceed:

```
AskUserQuestion:
  "✅ Data preparation complete for use case '{use_case}'.

   Summary:
   • Forecast brief: {forecast_problem_brief}
   • Target kind: {target_kind}
   • Training table: {catalog}.{schema}.{use_case}_train_data
   • Series count: {n_series}
   • Date range: {min_date} → {max_date}
   • Frequency: {freq}
   • Imputation: {imputation_summary}
   • Anomalies: {anomaly_summary}
   • Cleaning report: {catalog}.{schema}.{use_case}_cleaning_report
   {if dynamic_future_regressors:
   • Scoring table: {catalog}.{schema}.{use_case}_scoring_data
     — {scoring_n_series} series × {scoring_date_range} future dates
     — Dynamic future columns: {dynamic_future_columns}
   }
   {if static_features: '• Static features: {static_features}'}
   {if dynamic_historical: '• Dynamic historical features: {dynamic_historical_columns}'}
   • Reproducibility notebook: {notebook_base_path}/prep_data

   Would you like to proceed to the next step?
   (a) Run profiling & classification (optional — estimates series forecastability and recommends models)
   (b) Skip profiling and go directly to cluster provisioning & model selection
   (c) Stop here — I'll come back later"
```

**Do NOT proceed until the user responds.**

## Outputs

- A conversation-carried `**{forecast_problem_brief}`** (3–6 lines) for downstream skills and optional research scoping
- A conversation-carried **`{target_kind}`** (`volume`, `rate`, `price` or `other`), checked and stored by Skill 2
- A Delta table `<catalog>.<schema>.{use_case}_train_data` with columns `unique_id` (STRING), `ds` (DATE for D/W/M, TIMESTAMP for H and sub-hourly), `y` (DOUBLE), plus any exogenous regressor columns. **When exogenous regressors are present, every row with a non-NULL `y` is guaranteed to have non-NULL covariate values** (Step 7d fills covariates on backfilled gap/trailing rows), so regressor-using local models like `StatsForecastAutoArima` do not hit `exog contains inf or nans` — this is what lets Skills 4/5 run with `data_quality_check=False`.
- A Delta table `<catalog>.<schema>.{use_case}_cleaning_report` with columns: `unique_id`, `original_count`, `final_count`, `missing_filled`, `imputation_method`, `anomalies_capped`, `iqr_multiplier`, `excluded`, `exclusion_reason`
- **(If dynamic future regressors)** A Delta table `<catalog>.<schema>.{use_case}_scoring_data` with columns `unique_id` (STRING), `ds` (DATE/TIMESTAMP — future dates only), all `static_features` columns (joined from `train_data`), plus all dynamic future regressor columns. Does NOT include `y` or `dynamic_historical_`* columns — `run_forecast` unions this with `train_data` via `allowMissingColumns=True`. This table is passed as `scoring_data` to `run_forecast` in Skill 4. **Reconciled with `train_data` in Step 8d** so it contains no series that were excluded from training — this guarantees no orphan (all-NULL-`y`) group reaches the pipeline, which is what allows Skills 4/5 to run with `data_quality_check=False`.
- Exogenous regressor column lists carried forward: `{static_features}`, `{dynamic_future_numerical}`, `{dynamic_future_categorical}`, `{dynamic_historical_numerical}`, `{dynamic_historical_categorical}`
- A reproducibility notebook uploaded to `{notebook_base_path}/prep_data` that can re-create the training table with the same parameters
- A summary: number of series, date range, detected frequency, cleaning actions taken
- **Frequency alignment guarantees** (verified by the Step 6 verification):
  - For `freq=M`, every `ds` value in `{use_case}_train_data` (and `{use_case}_scoring_data` if produced) is the last day of its month.
  - For `freq=W`, every `ds` value is an ISO-week-end (Sunday).
  - For a sub-hourly `freq={n}min`, every `ds` value in `{use_case}_train_data` (and `{use_case}_scoring_data` if produced) falls on the n-minute grid, in UTC.
  - For `freq=D` and `freq=H`, no alignment transformation is applied.

## ⛔ Step-transition gate — Ask the user before moving on

After the outputs above are produced, the agent MUST stop and ask. **Do NOT auto-advance to Skill 2 or Skill 3.**

```
AskUserQuestion:
  "Skill 1 (Prep and Clean Data) is complete.

  Created:
    • {catalog}.{schema}.{use_case}_train_data ({n_series} series, {n_rows} rows, freq={freq})
    • {catalog}.{schema}.{use_case}_cleaning_report
    {if scoring_data: '• {catalog}.{schema}.{use_case}_scoring_data'}

  The next step is OPTIONAL: Skill 2 — Profile and Classify Series.
  It computes statistical properties (stationarity, seasonality, intermittency, SNR),
  partitions series into high-confidence vs low-signal groups, and recommends
  model families for you. Estimated runtime depends on series count
  ({n_series} series ≈ {estimated_runtime}).

  How would you like to proceed?
    (a) Run Skill 2 (profiling) now — recommended if you're unsure which models to pick
    (b) Skip Skill 2 and go directly to Skill 3 (Provision Forecasting Resources) — I'll select models manually
    (c) Stop here for now"
  Options: [a, b, c]
```

**Do NOT pick (a) or (b) on the user's behalf — always ask.** Only after the user answers should the agent read and start the chosen next skill.

