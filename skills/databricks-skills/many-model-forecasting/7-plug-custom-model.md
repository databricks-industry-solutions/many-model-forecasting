# Plug in a Custom Model

> ⛔ **MANDATORY:** If you have not read [SKILL.md](SKILL.md) yet, read it now before proceeding. Do NOT take any action until you have read both SKILL.md and this file in full.

**Slash command:** `/plug-custom-model`

Adds a user-provided (custom, in-house or existing) forecasting model to an MMF run **without forking `mmf_sa`**. The
model lives in its own Python package and is registered through the `conf={"models": ...}` argument of
`run_forecast`: MMF imports `module`, instantiates `model_class`, backtests it with its own loop, logs and registers it
like any built-in global model. It runs as **one more job** writing to the same `{use_case}_evaluation_output` and
`{use_case}_scoring_output` tables, with the same horizon and backtest windows as Skill 4, so Skill 5 compares and
selects across built-in and custom models without any change.

**This skill is optional.** Run it after Skill 4 (recommended: the backtest settings are then fixed) or instead of the
built-in classes when only the custom model should run.

## Gate Registry

`7.0` workspace context · `7.1` model classification · `7.2` data contract · `7.4` baselines · `7.6` job submission · `7.T` transition

## Preconditions

> ⛔ **Verify before starting this skill.** If preconditions are missing, do NOT improvise — route the user back.

| Precondition | How to verify | If missing |
|---|---|---|
| `{catalog}.{schema}.{use_case}_train_data` exists | `SELECT 1 FROM {catalog}.{schema}.{use_case}_train_data LIMIT 1` | Go back to **Skill 1 (`/prep-and-clean-data`)** |
| `prediction_length`, `freq`, `backtest_length`, `stride` are known | Conversation state, or derive them from `{use_case}_evaluation_output` (Step 0) | Ask the user (Skill 4 Step 1 explains the backtest setup) |
| The model's source code is accessible (a local repo, a workspace folder, a wheel) | Ask the user | Ask for it; do not write a model from scratch unless the user asks for one |

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `catalog`, `schema`, `use_case` | From prior skills | Same tables as Skills 1–5 |
| `group_id`, `date_col`, `target`, `freq` | From prior skills | Run-level keys, promoted into the model's params by MMF |
| `prediction_length`, `backtest_length`, `stride` | From Skill 4 | **Must equal Skill 4's values**, or the custom model is evaluated on different windows |
| `{package}` | Ask the user | Python package name of the adapter, e.g. `acme_forecaster` |
| `{model_name}` | Ask the user | Model entry name, as it will appear in the `model` column, e.g. `AcmeGlobalModel` |
| `{private_inputs}` | `[]` | Model-private input base names (Step 2) |

## Hard rules

1. **Never fork or edit `mmf_sa`.** Plug in through `conf["models"]` (`module` + `model_class`) only.
2. **Minimal change to the existing model code.** Wrap it from the adapter; restore a broken import root with a file
   move, not by editing files; copy a function into the adapter rather than modifying the original. Reproduce, do not
   fix, legacy bugs that affect results — list them for the user.
3. **No leakage, by construction.** Every input used for horizon step k must be known at the forecast origin; the
   leakage test in Step 5 is mandatory.
4. **Model-private inputs stay undeclared** as run-level regressors, or every MMF model would use them.
5. **MMF hides model failures** (it logs them and carries on): Step 7 always checks that the expected rows exist.
6. **The logged model must be self-contained** (`code_paths`, pinned `pip_requirements`): Step 5 proves it.

## Steps

### ⛔ STOP GATE — Step 0: Workspace context and backtest settings

If not already known from prior skills, ask in plain text (do NOT use AskUserQuestion — this is free text):

> "To plug in your model I need:
>  • Catalog, schema and use case name (the same as for the rest of the pipeline):
>  • Where the model's code lives (local path, workspace folder, or wheel):"

**Do NOT proceed until the user provides them.** Carry forward `{full_email}`, `{username}`, `{project_folder}` and
`{notebook_base_path}` from prior skills, or derive/ask them as in Skill 6 Step 0.

If Skill 4 already ran, derive the backtest settings instead of asking (do NOT narrate this):

```sql
WITH runs AS (
  SELECT model, run_id, ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC) AS rn
  FROM (SELECT DISTINCT model, run_id, run_date FROM {catalog}.{schema}.{use_case}_evaluation_output)
)
SELECT e.model, MAX(SIZE(e.forecast)) AS prediction_length,
       COUNT(DISTINCT e.backtest_window_start_date) AS n_windows,
       MIN(e.backtest_window_start_date) AS first_window, MAX(e.backtest_window_start_date) AS last_window
FROM {catalog}.{schema}.{use_case}_evaluation_output e
JOIN runs r ON e.model = r.model AND e.run_id = r.run_id AND r.rn = 1
GROUP BY e.model
```

`stride` = gap between consecutive windows (in periods), `backtest_length = (n_windows − 1) × stride + prediction_length`.
Show the derived values and confirm them with the user in the same message as the next question.

### ⛔ STOP GATE — Step 1: Understand and classify the model

Read the model's training and inference entry points (not only their names) and fill this table for the user:

| Question | Answer |
|---|---|
| One training row is… | e.g. series × period, series × origin × horizon |
| It predicts… | the target, a transform, weights over other forecasts, residuals |
| Inputs besides the target history | static attributes, regressors, external forecasts, … |
| Horizon-dependent inputs? | a value for period t that depends on when it was produced (e.g. a forecast issued at t − k) |
| Horizon handling | one estimator per step, multi-output, or recursive |
| Learns across series? | yes → `global`; one series at a time → `local`; pretrained only → `foundation` |
| Legacy issues spotted | parameters silently ignored, unseeded searches, over-aggressive filters, … |

```
AskUserQuestion:
  "Here is how I read your model: {summary}. MMF will run it as a {model_type} model. Is that right?

   (a) Yes, continue
   (b) No — let me correct something

  Options: [a, b]"
```

**WAIT for the user to respond.** The templates of this skill target `model_type: global` (one model for all series,
trained on the driver). For `local` models, the adapter implements `fit`/`predict`/`forecast` on one series' frame
and runs on Spark workers (every library must be installed cluster-wide); for `foundation` models there is no `fit`.

### ⛔ STOP GATE — Step 2: Data contract

The adapter consumes `{use_case}_train_data` (history) and, for scoring, `{use_case}_scoring_data` (future rows,
target NULL) as they are. Anything else the model needs must already be in those tables. **Producing those columns is
use-case-specific upstream work: this skill states the requirements, it does not build them.**

Check which inputs exist (do NOT narrate):

```sql
DESCRIBE TABLE {catalog}.{schema}.{use_case}_train_data
```

```
AskUserQuestion:
  "Which inputs does your model use besides the target history?

   (a) None
   (b) Static attributes (constant per series) — tell me the columns
   (c) Regressors every model may use — already declared in Skill 1 (dynamic_future_* / static_features)
   (d) Model-private inputs only this model may use — tell me the columns
   (e) Model-private, horizon-dependent inputs (e.g. external forecasts) — tell me the base names

  Options: [one or more of a–e, with column names]"
```

**WAIT for the user to respond.** Then state the contract and check it against `DESCRIBE`:

- **Key and grid:** unique `({group_id}, {date_col})`, regular periods without gaps; monthly dates are month-end
  (Skill 1 already guarantees this for the target).
- **Time convention:** one origin `o` for every series = the last period of the history (MMF cuts `hist_df` at the
  window start and matches forecasts to actuals by position; at scoring, the last period with an actual); horizon
  step `k ≥ 1` targets `o + k`; history features use actuals up to `o`; calendar features describe the target period.
- **Horizon-dependent inputs** are wide, lag-indexed columns `<name>__LAG<k>` for `k = 1..prediction_length`: at row
  `(series, t)`, the value for `t` that was available at origin `t − k`. At step k only `__LAG<k>` is read.
- **Model-private columns are NOT added** to `static_features` / `dynamic_*` of the run.
- **Future rows** in `{use_case}_scoring_data` carry every future input the model reads.
- **Missing values:** agree with the user whether to drop training rows, let the model handle NaN, or fall back; MMF
  needs a forecast for every series and step.

If required columns are missing, list exactly what the upstream preparation must add and STOP: do not invent them.

### Step 3: Generate the adapter package

Create `{package}/` in the project, from the templates:

- [mmf_custom_model_pipeline_template.py](mmf_custom_model_pipeline_template.py) → `{package}/pipeline.py` (plus an
  empty `{package}/__init__.py`). Rename `MyGlobalModel`; replace every `# CUSTOMIZE` block with the user's model,
  importing their existing code unchanged.
- [mmf_custom_model_conf_template.yaml](mmf_custom_model_conf_template.yaml) → `{package}/models_conf.yaml`. Set
  `module: {package}.pipeline`, `model_class`, and the model-level keys from Step 2.

Contract the class must keep (do not remove the plumbing):

| Method | Called by MMF | Contract |
|---|---|---|
| `fit(df)` | `Forecaster.evaluate_global_model`, twice (final model on all history; backtest model up to `max − backtest_length`) | long pandas frame with every column of `train_data` |
| `predict(hist_df, val_df)` | the inherited `backtest()` loop | `val_df` supplies future inputs only — its target is never read |
| `calculate_metrics(...)` | `backtest()` | `self.series_metrics(pred_df, val_df, curr_date, long_format=True)` |
| `forecast(df)` | the pyfunc wrapper, at scoring | `df` = history ∪ future rows (target NULL) |
| `register(...)` | `Forecaster.evaluate_global_model` | pyfunc with `code_paths` = the package directory and any local package it imports |

Output: long `[{group_id}, {date_col}, {target}]`, exactly `prediction_length` rows per series, sorted by date within
each series, dates = `origin + k × one_ts_offset`.

### ⛔ STOP GATE — Step 4: Baselines on the same information

If the model uses model-private inputs, the built-in models do not see them: a better score may only mean more
information. Offer baselines that use the same inputs (extra entries in `models_conf.yaml` pointing at simple classes
in the same package, e.g. "input passed through as is", "mean of the inputs"):

```
AskUserQuestion:
  "Your model uses inputs the built-in models don't see ({private_inputs}). Add same-information baselines?

   (a) Yes — one passthrough entry per input, plus their mean
   (b) Yes — let me name the baselines
   (c) No

  Options: [a, b, c]"
```

**WAIT for the user to respond.** Skip this gate (`✗ N/A — no private inputs`) when Step 2 answered (a), (b) or (c) only.

### Step 5: Contract tests (local or in a notebook)

Copy [mmf_custom_model_tests_template.py](mmf_custom_model_tests_template.py) to `tests/test_contract.py` next to
`{package}/`; set the names at the top; adapt its synthetic data so it carries the model's inputs **with a structure
the model must find** (e.g. an informative private input). Run `python -m pytest tests` where `mmf_sa`, `mlflow`,
`omegaconf` and `pytest` are installed (locally, or in a notebook cell with `pytest.main([...])`). All must pass:

- registered through MMF's own `ModelRegistry` next to a built-in model;
- `prediction_length` rows per series on the period grid;
- **no leakage**: tampering with future actuals and every `__LAG<j≠k>` column leaves forecasts unchanged;
- the model uses its private inputs; the inherited `backtest()` loop works; scoring reads the future rows;
- **the logged pyfunc loads and predicts in a fresh process** where the package is not importable.

When the model replaces an existing implementation, also add a parity test: same training rows and features as the
original pipeline, then the same metric on the same split.

### ⛔ STOP GATE — Step 6: Upload and run as one more job

1. Upload `{package}/` as **workspace FILES** (not notebooks — the opposite of Skill 4 Step 4) to
   `/Workspace/Users/{full_email}/{project_folder}/{package}/`:

   ```bash
   databricks workspace import-dir {package} /Workspace/Users/{full_email}/{project_folder}/{package} --overwrite
   ```

   Genie Code: `WorkspaceClient().workspace.upload(path, content, format=ImportFormat.AUTO, overwrite=True)` per file.
2. Generate `run_custom` from [mmf_custom_model_notebook_template.ipynb](mmf_custom_model_notebook_template.ipynb)
   (placeholders as in Skill 4; `{package_parent}` = `/Workspace/Users/{full_email}/{project_folder}`;
   `{custom_models}` = the entry names of `models_conf.yaml`; `{extra_pip}` = the model's own libraries) and import
   it as a NOTEBOOK to `{notebook_base_path}/run_custom` (`--format JUPYTER`).
3. Create job `{use_case}_custom_forecasting_{username}` with one notebook task on the **same single-node CPU cluster
   block as Skill 4's global_ml job** (`{use_case}_ml_cluster`, `18.x-cpu-ml-scala2.13`, `num_workers: 0`). Serverless
   CPU also works (omit the cluster; the notebook skips the shuffle-partition tuning when there is no SparkContext).
   Pass `experiment_path` as a base parameter, as in Skill 4.

```
AskUserQuestion:
  "Ready to run {custom_models} as job {use_case}_custom_forecasting_{username}: horizon {prediction_length},
   backtest {backtest_length}, stride {stride}, writing to {use_case}_evaluation_output and _scoring_output. Start it?

   (a) Yes, start the job
   (b) No — change something first

  Options: [a, b]"
```

**WAIT for the user to respond.** Then trigger the job and monitor it as in Skill 4 Step 6.

### Step 7: Verify the rows exist

MMF logs a failed model and carries on, so a successful job does not mean the model ran. Check (do NOT skip):

```sql
WITH latest AS (
  SELECT model, run_id FROM (
    SELECT model, run_id, ROW_NUMBER() OVER (PARTITION BY model ORDER BY run_date DESC) AS rn
    FROM (SELECT DISTINCT model, run_id, run_date FROM {catalog}.{schema}.{use_case}_evaluation_output)) WHERE rn = 1
)
SELECT e.model, COUNT(DISTINCT e.{group_id}) AS series, COUNT(DISTINCT e.backtest_window_start_date) AS windows,
       MIN(SIZE(e.forecast)) AS min_len, MAX(SIZE(e.forecast)) AS max_len,
       SUM(CASE WHEN isnan(e.metric_value) OR e.metric_value IS NULL THEN 1 ELSE 0 END) AS bad_metrics
FROM {catalog}.{schema}.{use_case}_evaluation_output e JOIN latest l ON e.model = l.model AND e.run_id = l.run_id
GROUP BY e.model ORDER BY e.model
```

Every custom entry must be present, with the same `windows` as the built-in models, `min_len = max_len =
prediction_length` and no bad metrics. Also check `{use_case}_scoring_output` has the custom entries for every series.
If an entry is missing, read the job's driver log for the model's error (MMF logs it) before retrying.

### ⛔ STOP GATE — Step T: Transition

Summarize: the package and its location, the entries added, the test results, the job and its run, the row checks.
Then ask whether to continue with **Skill 5 (`/post-process-and-evaluate`)**, which now includes the custom model in
best-model selection. Do NOT auto-advance.
