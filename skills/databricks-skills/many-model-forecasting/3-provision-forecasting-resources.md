# Provision Forecasting Resources

> ⛔ **MANDATORY:** If you have not read [SKILL.md](SKILL.md) yet, read it now before proceeding. Do NOT take any action until you have read both SKILL.md and this file in full.

**Slash command:** `/provision-forecasting-resources`

Asks the user which models to run, determines required cluster types, asks the
user which compute each GPU class uses (**serverless GPU** or a classic GPU
cluster), which clusters to start, and confirms configuration. Classic GPU
clusters always use **single-node** (0 workers).

**Note:** Clusters are created as **ephemeral job clusters** within the Databricks Workflow (see Skill 4). This skill validates the configuration and lets the user customize it before the job is created. No long-lived clusters are provisioned.

## Preconditions

> ⛔ **Verify before starting this skill.** If preconditions are missing, do NOT improvise — route the user back to the earliest unmet skill.

| Precondition | How to verify | If missing |
|---|---|---|
| `{catalog}.{schema}.{use_case}_train_data` exists | `get_table` or `SELECT 1 FROM ... LIMIT 1` | Go back to **Skill 1 (`/prep-and-clean-data`)** |
| `{forecast_problem_brief}` is in conversation context | Check prior turns | Reconfirm with the user |
| *(Optional)* `{use_case}_series_profile` and `{use_case}_pipeline_config` | Check existence | Treat strategy as `include` if missing (Skill 2 was skipped) — this is allowed |

**On completion this skill produces** (used as preconditions by Skill 4):
- `active_models` selection (grouped by class: local, global_ml, global, foundation, foundationforecast)
- Compute type per GPU class: `serverless` or `classic`
- Confirmed cluster configuration(s)

## Steps

**Forecast problem brief (`{forecast_problem_brief}`):** Carry forward from Skill 1 (or Skill 2 if captured there). Any **optional research** or extended rationale when helping the user choose models must be **scoped** to the brief (domain, meaning of `y`, horizon intent, intermittency / exogenous emphasis). When summarizing the user's model selection after Step 2, restate **one line** from `{forecast_problem_brief}` so choices stay traceable to the problem.

### Step 1: Determine model classes from profiling (if available)

First, check if `{use_case}_series_profile` exists to auto-detect model requirements:

```sql
SELECT DISTINCT model_types_needed
FROM {catalog}.{schema}.{use_case}_series_profile
WHERE forecastability_class = 'high_confidence'
```

If the profile table exists, extract the recommended models as suggestions. If it does not exist, skip to the model selection step without suggestions.

### Step 1a: Read non-forecastable strategy from pipeline config

Check if `{use_case}_pipeline_config` exists (created by Skill 2):

```sql
SELECT non_forecastable_strategy, non_forecastable_models, n_forecastable, n_non_forecastable
FROM {catalog}.{schema}.{use_case}_pipeline_config
WHERE use_case = '{use_case}'
```

If the table exists, read:
- `non_forecastable_strategy`: `include`, `fallback`, or `separate_job`
- `non_forecastable_models`: comma-separated model names (only for `separate_job`)
- `n_forecastable` / `n_non_forecastable`: series counts for cluster sizing

If the table does NOT exist (Skill 2 was skipped), treat strategy as `include` (default — all series forecasted together).

### ⛔ STOP GATE — Step 2: Ask user which models to use

**Always ask the user to select models. Do NOT proceed until the user confirms their selection.**

Present the full model catalog and let the user select specific models:

```
AskUserQuestion:
  "Which models do you want to run? Select one or more from each class:

   {if profile exists: '📊 Based on series profiling, suggested models: {recommended_models}'}

   LOCAL MODELS (CPU multi-node — statistical, fast, Pandas UDF parallelism):
   [ ] StatsForecastBaselineWindowAverage
   [ ] StatsForecastBaselineSeasonalWindowAverage
   [ ] StatsForecastBaselineNaive
   [ ] StatsForecastBaselineSeasonalNaive
   [ ] StatsForecastAutoArima
   [ ] StatsForecastAutoETS
   [ ] StatsForecastAutoCES
   [ ] StatsForecastAutoTheta
   [ ] StatsForecastAutoTbats
   [ ] StatsForecastAutoMfles
   [ ] StatsForecastTSB
   [ ] StatsForecastADIDA
   [ ] StatsForecastIMAPA
   [ ] StatsForecastCrostonClassic
   [ ] StatsForecastCrostonOptimized
   [ ] StatsForecastCrostonSBA
   [ ] SKTimeProphet

   GLOBAL ML MODELS (CPU single-node — gradient-boosted, learns across series):
   [ ] MLForecastLGBM           — LightGBM with fixed hyperparameters
   [ ] MLForecastAutoLGBM       — LightGBM with Optuna HPO + feature-pipeline tuning

   GLOBAL DL MODELS (GPU — neural network, learns across series):
   [ ] NeuralForecastRNN
   [ ] NeuralForecastLSTM
   [ ] NeuralForecastNBEATSx
   [ ] NeuralForecastNHITS
   [ ] NeuralForecastAutoRNN
   [ ] NeuralForecastAutoLSTM
   [ ] NeuralForecastAutoNBEATSx
   [ ] NeuralForecastAutoNHITS
   [ ] NeuralForecastAutoTiDE
   [ ] NeuralForecastAutoPatchTST

   FOUNDATION MODELS (GPU — pretrained, zero-shot):
   [ ] ChronosBoltTiny
   [ ] ChronosBoltMini
   [ ] ChronosBoltSmall
   [ ] ChronosBoltBase
   [ ] Chronos2
   [ ] Chronos2Small
   [ ] Chronos2Synth
   [ ] TimesFM_2_5_200m

   FOUNDATIONFORECAST MODELS (one GPU — pretrained, zero-shot, via the foundationforecast package;
   * = uses known-future covariates when Skill 1 created a scoring table):
   [ ] FFChronos2 *
   [ ] FFChronos2Small *
   [ ] FFChronos3Tiny *
   [ ] FFChronos3Mini *
   [ ] FFChronos3Small *
   [ ] FFChronos3Base *
   [ ] FFChronos3Large *
   [ ] FFTimesFM_2_5_200m
   [ ] FFTimesFM_3_0 *          (non-commercial license)
   [ ] FFTiRex2 *
   [ ] FFToto
   [ ] FFToto2_22m
   [ ] FFToto2_313m
   [ ] FFToto2_1B
   [ ] FFFlowState
   [ ] FFPatchTSTFM_R2
   [ ] FFPatchTSTFM_R1          (non-commercial license)
   [ ] FFTafsutBase
   [ ] FFT0Beta *
   [ ] FFT0Gamma *
   [ ] FFTimestral_5M *         (Mistral license: commercial license needed above USD 20M monthly revenue)
   [ ] FFTimestral_28M *        (same)
   [ ] FFTimestral_123M *       (same)
   [ ] FFTimestral_209M *       (same)

   You can select any combination (e.g., local + global_ml + foundation).
   List the model names you want to run."
```

**WAIT for the user to respond. Do NOT proceed until the user has selected their models.**

Store the selected models and determine which model classes are needed:
- **Local** (CPU multi-node): any `StatsForecast*` or `SKTime*` model selected
- **Global ML** (CPU single-node): any `MLForecast*` model selected → routes to `{use_case}_ml_cluster`, NOT the local CPU cluster
- **Global DL** (GPU): any `NeuralForecast*` model selected
- **Foundation** (GPU): any `Chronos*` or `TimesFM*` model selected (names without the `FF` prefix)
- **Foundationforecast** (GPU): any `FF*` model selected. Check the prefix first: `FFChronos2` and `FFTimesFM_3_0` are foundationforecast models, not foundation models. Chronos-3 exists only as `FFChronos3*`: route a request for "Chronos-3" or "Chronos3Base" to foundationforecast.

### Step 2a: Confirm non-forecastable models (if `separate_job` strategy)

If `non_forecastable_strategy == 'separate_job'` (from Step 1a), the user already selected non-forecastable models in Skill 2. Present them for confirmation and allow changes:

```
AskUserQuestion:
  "For the {n_non_forecastable} non-forecastable series, you selected these models in
   the profiling step:
   • {non_forecastable_models}

   Would you like to:
   (1) Keep these models
   (2) Change the model selection

   {if (2): present the same model catalog as Step 2, pre-filled with the Skill 2 selections}"
```

Determine which model classes the non-forecastable models need:
- **Local (CPU multi-node)**: any `StatsForecast*` or `SKTime*` model
- **Global ML (CPU single-node)**: any `MLForecast*` model
- **GPU**: any `NeuralForecast*`, `Chronos*`, `TimesFM*` or `FF*` model

If `non_forecastable_strategy` is `include` or `fallback`, skip this step entirely.

### Step 3: Determine cloud provider

Ask the user which cloud provider the workspace runs on: **AWS**, **Azure**, or **GCP**.
This determines the specific node types.

<!-- 
  NOTE — Step 4 (Check existing clusters) removed.
  MMF jobs always use ephemeral job clusters defined in the Workflow spec (Skill 4).
  There is no scenario in the normal flow where an existing all-purpose cluster needs to be listed or reused.
  `list_clusters` was previously called here but returns 300k+ chars in shared workspaces with no actionable result.
  PENDING: validate with the team whether there is a legitimate reuse scenario that requires this step.
-->

### Step 4: Select cluster configuration

> ⛔ **MANDATORY runtime pinning — DO NOT SUBSTITUTE.**
> Each cluster class has exactly one allowed `spark_version`. They are **not interchangeable**:
>
> | Cluster class | Required `spark_version` | Topology | Used by |
> |---|---|---|---|
> | CPU local (statistical / Prophet) | `18.x-cpu-ml-scala2.13` | **Multi-node** (Pandas UDF parallelism) | `{use_case}_cpu_cluster`, `{use_case}_nf_cpu_cluster` |
> | CPU ML (MLForecast LightGBM) | `18.x-cpu-ml-scala2.13` | **Single-node always** (`num_workers: 0`, `spark.master=local[*]`) | `{use_case}_ml_cluster`, `{use_case}_nf_ml_cluster` |
> | GPU (global DL & foundation models) | `18.x-gpu-ml-scala2.13` | Single-node always | `{use_case}_gpu_cluster`, `{use_case}_nf_gpu_cluster` |
> | GPU (foundationforecast models) | `18.x-gpu-ml-scala2.13` | Single-node always | `{use_case}_ff_gpu_cluster`, `{use_case}_nf_ff_gpu_cluster` |
>
> GPU classes on **serverless GPU** have no cluster and no `spark_version`; see [Serverless GPU](#serverless-gpu-a10-ai-v6--for-global-dl-foundation-and-foundationforecast-models) below.
>
> **CPU local vs CPU ML — same runtime, different topology.** They share `18.x-cpu-ml-scala2.13` but the topology is fundamentally different: local models distribute one-series-per-task across Spark workers via Pandas UDFs, while MLForecast LightGBM runs in a single driver Python process (workers would sit idle). The CPU ML cluster requires the same single-node Spark config as the GPU cluster (`spark.master=local[*]`, `spark.databricks.cluster.profile=singleNode`, `custom_tags: {"ResourceClass": "SingleNode"}`). They MUST be separate clusters.
>
> The agent is FORBIDDEN from:
> - Using `18.x-cpu-ml-scala2.13` on a GPU cluster (it has no GPU drivers — global DL / foundation models will fail or silently run on CPU).
> - Using a `17.3.x` (or any non-`18.x`) runtime on any cluster because it "looks like LTS." The whole pipeline is now standardized on **18 ML** (`18.x`) and `mmf_sa` is tested against it.
> - Mixing runtime channels across clusters (e.g. `18.0.x-cpu-ml-scala2.13` on one CPU cluster and `18.x` on another). All clusters use the rolling `18.x` channel.
> - Combining the local CPU cluster and the ML CPU cluster into one job_cluster — their Spark topologies are incompatible.
> - Copying the CPU local job's `spark_version` or topology into the CPU ML / GPU job templates in Skill 4. Each job class has its own pinned runtime and topology.
>
> Skill 4 Step 5c reads back the `spark_version` and `num_workers` of every job cluster after creation and aborts if either doesn't match this table.

Based on the model types and cloud provider, select from these configurations:

#### CPU Cluster (`{use_case}_cpu_cluster`) — for local models

| Setting | Value |
|---------|-------|
| **Runtime** | `18.x-cpu-ml-scala2.13` |
| **Node type** | User-selectable — see CPU instance options below (default: 16 vCPU) |
| **Workers** | **Always ask the user** — present sizing guideline as recommendation. With 0 workers the cluster needs the single-node settings of the ML cluster (`spark.master=local[*]`, `spark.databricks.cluster.profile=singleNode`, `custom_tags: {"ResourceClass": "SingleNode"}`); the same applies to the NF CPU cluster |
| **Availability** | Driver on-demand. Workers on-demand by default; spot with fallback if the user chooses it in Step 5a (see [Instance availability](#instance-availability-all-classic-clusters)) |
| **Spark config** | `spark.sql.execution.arrow.enabled=true`, `spark.sql.adaptive.enabled=false`, `spark.databricks.delta.formatCheck.enabled=false`, `spark.databricks.delta.schema.autoMerge.enabled=true` |

**CPU instance options by cloud provider:**

**AWS:**
| Option | Instance | vCPUs | Memory | Notes |
|--------|----------|-------|--------|-------|
| **(a) recommended** | `i3.4xlarge` | 16 | 122 GB | Good balance of CPU and memory for most workloads |
| (b) | `i3.8xlarge` | 32 | 244 GB | High-parallelism series fitting or very wide feature sets |

**Azure:**
| Option | Instance | vCPUs | Memory | Notes |
|--------|----------|-------|--------|-------|
| **(a) recommended** | `Standard_DS5_v2` | 16 | 56 GB | Good balance of CPU and memory for most workloads |
| (b) | `Standard_D32ds_v5` | 32 | 128 GB | High-parallelism series fitting or very wide feature sets |

**GCP:**
| Option | Instance | vCPUs | Memory | Notes |
|--------|----------|-------|--------|-------|
| **(a) recommended** | `n1-standard-16` | 16 | 60 GB | Good balance of CPU and memory for most workloads |
| (b) | `n1-standard-32` | 32 | 120 GB | High-parallelism series fitting or very wide feature sets |

**CPU worker sizing — always ask the user:**

Query the number of distinct series from the **correct** training table based on the non-forecastable strategy:
```sql
-- If strategy is 'fallback' or 'separate_job', use the forecastable-only table
SELECT COUNT(DISTINCT unique_id) AS n_series
FROM {catalog}.{schema}.{use_case}_train_data_forecastable

-- If strategy is 'include' or pipeline_config does not exist, use the full table
SELECT COUNT(DISTINCT unique_id) AS n_series
FROM {catalog}.{schema}.{use_case}_train_data
```

Present the series count and the sizing guideline to the user, then **ask them to choose** the number of workers:

| Series count | Recommended workers | Rationale |
|-------------|-------------------|-----------|
| < 100 | 0 (single-node) | No parallelism needed |
| 100 – 1,000 | 4 | Moderate parallelism |
| 1,000 – 10,000 | 6 | Each worker handles ~1,500 series |
| 10,000 – 100,000 | 8 | High parallelism for large-scale |
| > 100,000 | 10 | Maximum recommended; beyond this consider partitioning |

**⛔ Do NOT auto-apply the recommended value.** Always ask the user how many workers they want (showing the recommendation as guidance).

#### Non-Forecastable CPU Cluster (`{use_case}_nf_cpu_cluster`) — for separate_job strategy, local models only

Only created when `non_forecastable_strategy == 'separate_job'` and the non-forecastable models include local (CPU) models.

Uses the same node type and instance selection as the main CPU cluster. Query the non-forecastable series count:

```sql
SELECT COUNT(DISTINCT unique_id) AS n_nf_series
FROM {catalog}.{schema}.{use_case}_train_data_non_forecastable
```

Present the series count and the sizing guideline to the user, then **ask them to choose** the number of workers:

| Non-forecastable series count | Recommended workers | Rationale |
|------|-------------------|-----------|
| < 100 | 0 (single-node) | No parallelism needed |
| 100 – 1,000 | 2 | Light parallelism |
| 1,000 – 10,000 | 4 | Moderate parallelism |
| > 10,000 | 6 | Higher parallelism |

**⛔ Do NOT auto-apply the recommended value.** Always ask the user how many workers they want (showing the recommendation as guidance).

---

#### ML Cluster (`{use_case}_ml_cluster`) — for global ML models (MLForecast LightGBM)

**The ML cluster MUST always be single-node (0 workers).** MLForecast LightGBM trains in a single Python process on the driver; workers would sit idle. The cluster requires the same single-node Spark config as the GPU cluster but on the CPU runtime.

| Setting | Value |
|---------|-------|
| **Runtime** | `18.x-cpu-ml-scala2.13` |
| **Node type** | User-selectable — same options as the local CPU cluster (default: `i3.4xlarge` on AWS, `Standard_DS5_v2` on Azure, `n1-standard-16` on GCP) |
| **Workers** | **0 (single-node) — ALWAYS** |
| **Availability** | **On-demand** — the driver is the whole cluster (see [Instance availability](#instance-availability-all-classic-clusters)) |
| **data_security_mode** | `SINGLE_USER` (ML runtimes do not support `USER_ISOLATION`) |
| **Spark config** | `spark.master=local[*]`, `spark.databricks.cluster.profile=singleNode`, `spark.databricks.delta.formatCheck.enabled=false`, `spark.databricks.delta.schema.autoMerge.enabled=true` |
| **custom_tags** | `{"ResourceClass": "SingleNode"}` |

**ML cluster instance options by cloud provider:**

Use the same instance tables as the **local CPU cluster** (see above):
- **AWS**: (a) `i3.4xlarge` recommended (16 vCPU, 122 GB), (b) `i3.8xlarge` (32 vCPU, 244 GB)
- **Azure**: (a) `Standard_DS5_v2` recommended (16 vCPU, 56 GB), (b) `Standard_D32ds_v5` (32 vCPU, 128 GB)
- **GCP**: (a) `n1-standard-16` recommended (16 vCPU, 60 GB), (b) `n1-standard-32` (32 vCPU, 120 GB)

**When to upsize.** LightGBM HPO with deep search spaces (`num_samples >= 20`, multiple CV windows) on panels >50K series benefits from option (b). For smaller panels, option (a) matches what was end-to-end validated. No worker-count decision — single-node always.

#### Non-Forecastable ML Cluster (`{use_case}_nf_ml_cluster`) — for separate_job strategy, MLForecast models only

Only created when `non_forecastable_strategy == 'separate_job'` and the non-forecastable models include `MLForecast*` models.

Same config as the main ML cluster (single-node, CPU 18.x ML). A smaller instance (option (a)) is usually sufficient since non-forecastable series are typically fewer and simpler.

---

#### Serverless GPU (A10, AI v6) — for global DL, foundation and foundationforecast models

The **recommended** compute for GPU classes. Each class runs as one serverless job task with one A10 GPU (24 GB) and environment version AI v6. There is no cluster to size, no runtime to pin, and no idle cluster cost.

| Setting | Value |
|---------|-------|
| **Accelerator** | `GPU_1xA10` (one A10, 24 GB GPU memory) |
| **Environment** | AI v6: `workspace-base-environments/databricks_ai_v6`, or the uploaded [serverless_gpu_ai_v6_environment.yml](serverless_gpu_ai_v6_environment.yml) if the workspace rejects that name (Skill 4 Step 5b) |
| **Unity Catalog** | Always enabled; no `data_security_mode` or Spark config needed |
| **Validated on** | AWS and Azure, for all three GPU classes |

**Use a classic GPU cluster instead when:**
- the workspace has no serverless GPU (for example, GCP, or a workspace without serverless compute);
- NeuralForecast training needs more than one GPU (serverless gives one A10);
- serverless A10 capacity keeps running out in the workspace's region.

#### GPU Cluster (`{use_case}_gpu_cluster`) — for global DL and foundation models on a classic cluster

**GPU clusters MUST always be single-node (0 workers).** This is a hard requirement — do NOT configure multi-node GPU clusters. Single-node mode requires explicit Spark config and custom tags beyond just setting `num_workers: 0`.

| Setting | Value |
|---------|-------|
| **Runtime** | `18.x-gpu-ml-scala2.13` |
| **Node type** | User-selectable — see GPU instance options below |
| **Workers** | **0 (single-node) — ALWAYS** |
| **Availability** | **On-demand** — the driver is the whole cluster (see [Instance availability](#instance-availability-all-classic-clusters)) |
| **data_security_mode** | `SINGLE_USER` (ML runtimes do not support `USER_ISOLATION`) |
| **Spark config** | `spark.master=local[*]`, `spark.databricks.cluster.profile=singleNode`, `spark.databricks.delta.formatCheck.enabled=false`, `spark.databricks.delta.schema.autoMerge.enabled=true` |
| **custom_tags** | `{"ResourceClass": "SingleNode"}` |

**GPU instance options by cloud provider:**

**AWS:**
| Option | Instance | GPUs | GPU Memory | Notes |
|--------|----------|------|------------|-------|
| (a) | `g5.xlarge` | 1× A10G | 24 GB | Small foundation models |
| (b) | `g5.2xlarge` | 1× A10G | 24 GB | More CPU/RAM |
| **(c) recommended** | `g5.12xlarge` | 4× A10G | 96 GB | Global + foundation |
| (d) | `g5.48xlarge` | 8× A10G | 192 GB | Large-scale training |

**Azure:**
| Option | Instance | GPUs | GPU Memory | Notes |
|--------|----------|------|------------|-------|
| **(a) recommended** | `Standard_NC4as_T4_v3` | 1× T4 | 16 GB | Sufficient for MMF's foundation/DL models |
| (b) | `Standard_NC64as_T4_v3` | 4× T4 | 64 GB | Multi-GPU throughput on T4 |
| (c) | `Standard_NV36ads_A10_v5` | 1× A10 | 24 GB | A10 (comparable to AWS A10G); more GPU memory than T4 |
| (d) | `Standard_NV72ads_A10_v5` | 2× A10 | 48 GB | Multi-GPU A10 (max in NVadsA10v5 series) |
| (e) | `Standard_NC24ads_A100_v4` | 1× A100 | 80 GB | Large models / higher throughput |

**GCP:**
| Option | Instance | GPUs | GPU Memory | Notes |
|--------|----------|------|------------|-------|
| (a) | `g2-standard-4` | 1× L4 | 24 GB | Small foundation models |
| (b) | `g2-standard-8` | 1× L4 | 24 GB | More CPU/RAM |
| **(c) recommended** | `g2-standard-48` | 4× L4 | 96 GB | Global + foundation |
| (d) | `a2-highgpu-1g` | 1× A100 | 40 GB | Large models |

#### Foundationforecast GPU Cluster (`{use_case}_ff_gpu_cluster`) — for `FF*` models on a classic cluster

Same settings as the GPU cluster above (runtime `18.x-gpu-ml-scala2.13`, single-node, on-demand, `SINGLE_USER`), but a separate cluster and job: foundationforecast installs a different torch build from the foundation models. **Foundationforecast inference uses one GPU**, so extra GPUs sit idle. Recommend a single-GPU instance:

| Cloud | Recommended | Alternative |
|---|---|---|
| AWS | `g5.xlarge` (1× A10G, 24 GB) | `g5.2xlarge` (1× A10G, more CPU/RAM) |
| Azure | `Standard_NV36ads_A10_v5` (1× A10, 24 GB) | `Standard_NC4as_T4_v3` (1× T4, 16 GB; the largest models, such as `FFToto2_1B`, need about 4.4 GB of GPU memory) |
| GCP | `g2-standard-8` (1× L4, 24 GB) | `g2-standard-4` (1× L4) |

#### Non-Forecastable GPU Cluster (`{use_case}_nf_gpu_cluster`) — for separate_job strategy, GPU models only

Only created when `non_forecastable_strategy == 'separate_job'` and the non-forecastable models include global or foundation models on a classic cluster. Same single-node config as the main GPU cluster. A smaller GPU instance is usually sufficient since non-forecastable series are typically fewer and simpler. Non-forecastable `FF*` models on a classic cluster get `{use_case}_nf_ff_gpu_cluster`, with the same config as `{use_case}_ff_gpu_cluster`. GPU classes on serverless GPU need no non-forecastable cluster: their non-forecastable job is another serverless task.

#### Instance availability (all classic clusters)

**The driver MUST be on-demand on every cluster.** If a spot driver is reclaimed, the whole run is lost. A single-node cluster (global ML, every classic GPU cluster, and a 0-worker CPU cluster) is only a driver, so it is entirely on-demand.

**Workers of a multi-node local CPU cluster may use spot with on-demand fallback**, if the user picks it in Step 5a. When a spot worker is reclaimed, Spark reruns its tasks on the remaining workers; each task fits a group of series, so the cost is the refit time. The run can still fail if many workers are reclaimed at once, so on-demand stays the default.

> ⚠️ **Always write the attributes into the job JSON.** If they are omitted, AWS defaults to `SPOT_WITH_FALLBACK` with `first_on_demand: 0`, which puts even the driver on spot. Azure defaults to on-demand, but set it explicitly anyway.
>
> MMF catches each model's exception and continues, so a failure caused by a reclaimed node can leave the job SUCCEEDED with a model missing from the output tables. Skill 4 Step 6 checks that every model wrote rows.

Skill 4 substitutes these blocks into the job clusters: `{on_demand_attributes}` is always the on-demand block; `{cpu_availability_attributes}` (local CPU clusters) is the spot block only if the user chose spot workers and the cluster has workers, otherwise the on-demand block.

| Cloud | On-demand (default; required for single-node clusters) | Spot workers (multi-node local CPU clusters only, if the user chose it) |
|---|---|---|
| AWS | `"aws_attributes": {"first_on_demand": 1, "availability": "ON_DEMAND"}` | `"aws_attributes": {"first_on_demand": 1, "availability": "SPOT_WITH_FALLBACK"}` |
| Azure | `"azure_attributes": {"first_on_demand": 1, "availability": "ON_DEMAND_AZURE"}` | `"azure_attributes": {"first_on_demand": 1, "availability": "SPOT_WITH_FALLBACK_AZURE", "spot_bid_max_price": -1}` |
| GCP | `"gcp_attributes": {"first_on_demand": 1, "availability": "ON_DEMAND_GCP"}` | `"gcp_attributes": {"first_on_demand": 1, "availability": "PREEMPTIBLE_WITH_FALLBACK_GCP"}` |

`first_on_demand: 1` keeps the driver on-demand; `availability` applies to the other nodes. Serverless compute has no availability setting.

### ⛔ STOP GATE — Step 5: Ask user which clusters to start

**Always present the cluster configuration and ask the user to confirm. Do NOT proceed until the user approves.**

Ask about each cluster one at a time. Only ask about cluster types the user's selected models require.

#### Step 5a: CPU cluster configuration (if local models selected)

```
AskUserQuestion:
  "CPU Cluster ({use_case}_cpu_cluster) — for local models:
     • Runtime: 18.x-cpu-ml-scala2.13

   Which instance type?

   {cloud-specific options for the user's provider only:}

   AWS:
   (a) i3.4xlarge   — 16 vCPUs, 122 GB  (recommended)
   (b) i3.8xlarge   — 32 vCPUs, 244 GB  (high-parallelism or wide features)

   Azure:
   (a) Standard_DS5_v2    — 16 vCPUs, 56 GB  (recommended)
   (b) Standard_D32ds_v5  — 32 vCPUs, 128 GB (high-parallelism or wide features)

   GCP:
   (a) n1-standard-16 — 16 vCPUs, 60 GB  (recommended)
   (b) n1-standard-32 — 32 vCPUs, 120 GB (high-parallelism or wide features)"
```

**WAIT for the user to respond.**

Then ask about worker count separately:

```
AskUserQuestion:
  "How many workers for the CPU cluster?

   • Forecastable series: {n_series}
   • Recommended workers: {recommended_workers}

   Sizing guide:
     < 100 series → 0 (single-node)
     100–1,000    → 4
     1,000–10,000 → 6
     10,000–100,000 → 8
     > 100,000    → 10

   Enter the number of workers:"
```

**WAIT for the user to respond.**

{if workers > 0, ask in a separate question:}

```
AskUserQuestion:
  "Which instances should the CPU cluster's workers use? The driver is always on-demand.

   (a) On-demand (recommended) — no reclaims
   (b) Spot with on-demand fallback — cheaper; a reclaimed worker's series are refit
       on the remaining workers, so the run takes longer and can fail if many
       workers are reclaimed at once"
```

**WAIT for the user to respond.** Record `{cpu_worker_availability}` (`on_demand` or `spot`). The NF CPU cluster uses the same choice when it has workers.

{if non_forecastable_strategy == 'separate_job' and nf_local_models, ask in a separate question:}

```
AskUserQuestion:
  "How many workers for the NF CPU cluster ({use_case}_nf_cpu_cluster)?

   • Non-forecastable series: {n_nf_series}
   • Recommended workers: {nf_recommended_workers}
   • Instance type: same as main CPU cluster ({cpu_node_type})

   Enter the number of workers:"
```

**WAIT for the user to respond.**

#### Step 5a-bis: ML cluster configuration (if any MLForecast model selected)

Only ask this if the user selected at least one `MLForecast*` model. No worker-count question — the cluster is single-node by definition.

```
AskUserQuestion:
  "ML Cluster ({use_case}_ml_cluster) — single-node, for global ML (MLForecast LightGBM) models:
     • Runtime: 18.x-cpu-ml-scala2.13
     • Workers: 0 (always single-node)

   Which instance type?

   {cloud-specific options for the user's provider only — same as the local CPU cluster:}

   AWS:
   (a) i3.4xlarge   — 16 vCPUs, 122 GB  (recommended)
   (b) i3.8xlarge   — 32 vCPUs, 244 GB  (large panels / deep HPO search spaces)

   Azure:
   (a) Standard_DS5_v2    — 16 vCPUs, 56 GB  (recommended)
   (b) Standard_D32ds_v5  — 32 vCPUs, 128 GB (large panels / deep HPO search spaces)

   GCP:
   (a) n1-standard-16 — 16 vCPUs, 60 GB  (recommended)
   (b) n1-standard-32 — 32 vCPUs, 120 GB (large panels / deep HPO search spaces)"
```

**WAIT for the user to respond.**

{if non_forecastable_strategy == 'separate_job' and nf_ml_models, ask in a separate question:}

```
AskUserQuestion:
  "Which instance type for the NF ML cluster ({use_case}_nf_ml_cluster)?
   A smaller instance (option (a)) is usually sufficient for non-forecastable series.

   (select from the same ML options above)"
```

**WAIT for the user to respond.**

#### Step 5b-0: Compute type for GPU classes (if any global DL, foundation or foundationforecast models selected)

Ask once, listing only the GPU classes the user selected. Recommend serverless GPU unless one of the "use a classic GPU cluster instead" conditions in [Serverless GPU](#serverless-gpu-a10-ai-v6--for-global-dl-foundation-and-foundationforecast-models) applies; on GCP, recommend classic.

```
AskUserQuestion:
  "Which compute should the GPU models run on?

   (a) Serverless GPU — one A10 GPU, environment AI v6 (recommended)
       No cluster to size or start. Each class runs as its own serverless job.
   (b) Classic GPU cluster — single-node, Databricks Runtime 18 ML
       Needed for multi-GPU NeuralForecast training; you pick the instance type.
   (c) Mix — choose per class

   Selected GPU classes: {selected_gpu_classes}
   {if (c): 'For each class (global DL / foundation / foundationforecast), answer serverless or classic.'}"
```

**WAIT for the user to respond.** Record `compute_type` (`serverless` or `classic`) per GPU class. Ask Step 5b only for classes on `classic`, and Step 5c only if foundationforecast is on `classic`. Classes on `serverless` need no further questions.

#### Step 5b: GPU cluster configuration (if global DL or foundation models run on a classic cluster)

```
AskUserQuestion:
  "GPU Cluster ({use_case}_gpu_cluster) — single-node, for global & foundation models:
     • Runtime: 18.x-gpu-ml-scala2.13
     • Workers: 0 (always single-node)

   Which instance type?

   {cloud-specific options for the user's provider only:}

   AWS:
   (a) g5.xlarge    — 1× A10G GPU, 24 GB  (small foundation models)
   (b) g5.2xlarge   — 1× A10G GPU, 24 GB, more CPU/RAM
   (c) g5.12xlarge  — 4× A10G GPUs, 96 GB  (recommended for global + foundation)
   (d) g5.48xlarge  — 8× A10G GPUs, 192 GB (large-scale training)

   Azure:
   (a) Standard_NC4as_T4_v3     — 1× T4 GPU, 16 GB    (recommended; sufficient for MMF models)
   (b) Standard_NC64as_T4_v3    — 4× T4 GPUs, 64 GB   (multi-GPU throughput)
   (c) Standard_NV36ads_A10_v5  — 1× A10 GPU, 24 GB   (A10, comparable to AWS A10G)
   (d) Standard_NV72ads_A10_v5  — 2× A10 GPUs, 48 GB  (multi-GPU A10, max in series)
   (e) Standard_NC24ads_A100_v4 — 1× A100 GPU, 80 GB  (large models / higher throughput)

   GCP:
   (a) g2-standard-4   — 1× L4 GPU, 24 GB
   (b) g2-standard-8   — 1× L4 GPU, 24 GB, more CPU/RAM
   (c) g2-standard-48  — 4× L4 GPUs, 96 GB  (recommended)
   (d) a2-highgpu-1g   — 1× A100 GPU, 40 GB (large models)"
```

**WAIT for the user to respond.**

{if non_forecastable_strategy == 'separate_job' and nf_gpu_models, ask in a separate question:}

```
AskUserQuestion:
  "Which GPU instance for the NF GPU cluster ({use_case}_nf_gpu_cluster)?
   A smaller instance is usually sufficient for non-forecastable series.

   (select from the same GPU options above)"
```

**WAIT for the user to respond.**

#### Step 5c: Foundationforecast GPU cluster configuration (if `FF*` models run on a classic cluster)

```
AskUserQuestion:
  "Foundationforecast GPU Cluster ({use_case}_ff_gpu_cluster) — single-node, for FF* models:
     • Runtime: 18.x-gpu-ml-scala2.13
     • Workers: 0 (always single-node)
     • Foundationforecast uses one GPU, so a single-GPU instance is enough.

   Which instance type?

   {cloud-specific options for the user's provider only:}

   AWS:
   (a) g5.xlarge   — 1× A10G GPU, 24 GB  (recommended)
   (b) g5.2xlarge  — 1× A10G GPU, 24 GB, more CPU/RAM

   Azure:
   (a) Standard_NV36ads_A10_v5 — 1× A10 GPU, 24 GB  (recommended)
   (b) Standard_NC4as_T4_v3    — 1× T4 GPU, 16 GB

   GCP:
   (a) g2-standard-8 — 1× L4 GPU, 24 GB  (recommended)
   (b) g2-standard-4 — 1× L4 GPU, 24 GB, less CPU/RAM"
```

**WAIT for the user to respond.** If `separate_job` includes non-forecastable `FF*` models on a classic cluster, `{use_case}_nf_ff_gpu_cluster` uses the same instance type.

### Decision logic

**Main pipeline (forecastable series):**
- **Local models only** → CPU cluster only (multi-node), no others needed
- **Global ML models only** → ML cluster only (single-node CPU), no others needed
- **Global DL models** → serverless GPU job, or GPU cluster (single-node) if `classic`
- **Foundation models** → serverless GPU job, or GPU cluster (single-node) if `classic`
- **Foundationforecast models** → serverless GPU job, or `{use_case}_ff_gpu_cluster` (single-node, one GPU) if `classic`. Never shares a cluster or serverless environment with foundation models.
- **Local + global ML** → Both CPU (multi-node) and ML (single-node) clusters — they are **separate clusters** with the same runtime but different topologies
- **Local / global ML + any GPU class** → the CPU and/or ML clusters, plus the GPU compute above
- **Global DL + Foundation, both classic** → one GPU cluster (single-node) — both model classes share the same GPU cluster
- **Global DL + Foundation, both serverless** → two serverless GPU jobs (one per class)
- **All five classes** → CPU + ML clusters, plus a serverless job or classic GPU cluster for each GPU class

**Non-forecastable pipeline (separate_job strategy only):**
- **Local-only non-forecastable models** → `{use_case}_nf_cpu_cluster` only
- **MLForecast-only non-forecastable models** → `{use_case}_nf_ml_cluster` only
- **GPU non-forecastable models on classic** → `{use_case}_nf_gpu_cluster` (single-node); `FF*` models → `{use_case}_nf_ff_gpu_cluster`
- **GPU non-forecastable models on serverless** → serverless GPU jobs, no cluster
- **Mixed** → any combination of `nf_cpu_cluster`, `nf_ml_cluster`, `nf_gpu_cluster`, `nf_ff_gpu_cluster` and serverless jobs as needed

Only include clusters that are needed for the selected model types. If `non_forecastable_strategy` is `include` or `fallback`, no non-forecastable clusters are needed.

### Step 6: Unity Catalog enablement verification

All clusters MUST have UC enabled. **All ML runtimes** (both CPU-ML and GPU-ML) require `SINGLE_USER`:

**CPU clusters (ML Runtime):**
```json
{
  "data_security_mode": "SINGLE_USER",
  "spark_conf": {
    "spark.databricks.unityCatalog.enabled": "true"
  }
}
```

**GPU clusters (ML Runtime):**
```json
{
  "data_security_mode": "SINGLE_USER",
  "spark_conf": {
    "spark.databricks.unityCatalog.enabled": "true"
  }
}
```

> **Why `SINGLE_USER` for all ML runtimes?** ML runtimes (both `*-cpu-ml-*` and `*-gpu-ml-*`) reject `USER_ISOLATION` with "Spark version does not support Table Access Control". `SINGLE_USER` still provides UC access for the job owner.

Serverless GPU jobs always have UC enabled; they take no `data_security_mode` or Spark config.

If cluster doesn't have UC → warn user, suggest adding required Spark config.

### Step 7: Present and validate

Present the complete cluster configuration to the user, including:
- Cluster key name(s) (prefixed with `{use_case}`)
- Runtime version(s)
- Node type(s) for their cloud
- Number of workers (always 0 for GPU)
- All Spark configuration parameters
- Compute type per GPU class (serverless GPU: one A10, AI v6; or classic cluster)
- Selected models grouped by class (local, global_ml, global, foundation, foundationforecast)

### Step 8: Save configuration

Save the cluster configuration and selected models locally so `/execute-mmf-forecast` can use it when creating the Workflow jobs.

### ⛔ STOP GATE — Step 9: Confirm before proceeding to next skill

```
AskUserQuestion:
  "✅ Cluster configuration complete.

   Main pipeline (forecastable series):
   • Selected models: {model_list_summary}
   • Model classes: {classes_summary}
   {if cpu:    '• CPU cluster: {cpu_node_type}, {workers} workers ({cpu_worker_availability} workers, on-demand driver)'}
   {if ml:     '• ML cluster: {ml_node_type}, single-node'}
   {if gpu:    '• GPU cluster: {gpu_node_type}, single-node'}
   {if ff_gpu: '• Foundationforecast GPU cluster: {ff_gpu_node_type}, single-node'}
   {if serverless_gpu: '• Serverless GPU (one A10, AI v6): {serverless_gpu_classes}'}

   {if non_forecastable_strategy == 'separate_job':
   Non-forecastable pipeline ({n_non_forecastable} series):
   • Selected models: {nf_model_list_summary}
   {if nf_cpu: '• NF CPU cluster: {cpu_node_type}, {nf_workers} workers (single-node if 0)'}
   {if nf_ml:  '• NF ML cluster: {nf_ml_node_type}, single-node'}
   {if nf_gpu: '• NF GPU cluster: {nf_gpu_node_type}, single-node'}
   {if nf_ff_gpu: '• NF foundationforecast GPU cluster: {ff_gpu_node_type}, single-node'}
   {if nf_serverless_gpu: '• Serverless GPU: {nf_serverless_gpu_classes}'}
   }

   {if non_forecastable_strategy == 'fallback':
   Non-forecastable series ({n_non_forecastable}): handled by {fallback_method} fallback (no cluster needed)
   }

   {if non_forecastable_strategy == 'include':
   Non-forecastable series: included in main pipeline (no separate handling)
   }

   Would you like to proceed to execute the forecast?
   (a) Yes, proceed to /execute-mmf-forecast
   (b) No, stop here — I'll come back later"
```

**Do NOT proceed until the user responds.**

## MMF Installation

Each notebook installs MMF at the start:

- **Local models** (`run_local` notebook): Uses `%pip install "mmf_sa[local] @ git+https://...@main"`
- **Global ML models** (`run_global_ml` notebook): Uses `%pip install "mmf_sa[global] @ git+https://...@main"` — same install as the GPU-bound NeuralForecast models because the `[global]` extras include `mlforecast`, `lightgbm`, and `optuna` alongside `neuralforecast`. Single-shot pattern (all selected `MLForecast*` models run in one Python process — no CUDA memory issue to work around).
- **GPU models** (`run_gpu` notebook): Uses `subprocess.check_call` with model-specific install logic:
  - **Global DL (NeuralForecast)**: `mmf_sa[global] @ git+https://...@main`
  - **Foundation (Chronos)**: base `mmf_sa` + `chronos-forecasting==2.2.2` + `utilsforecast==0.2.15`
  - **Foundation (TimesFM)**: base `mmf_sa` + `timesfm[torch,xreg]` from tarball URL + `utilsforecast==0.2.15`
  - **Foundationforecast (`FF*`)**: `mmf_sa[foundationforecast] @ git+https://...@main` plus the CUDA 12.8 torch build (`torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, `torchaudio==2.11.0+cu128` from `https://download.pytorch.org/whl/cu128`). PyPI's torch 2.11.0 targets CUDA 13, which the DBR 18 ML GPU drivers don't support. Can't share a Python environment with the `[foundation]` packages.
- **Serverless GPU** (`run_serverless_{class}` notebook): one `%pip install` per class (`mmf_sa[global]`, `mmf_sa[foundation]` or `mmf_sa[foundationforecast]` at `@main`) on AI v6; foundationforecast adds the same cu128 torch pins as on classic. Then one Python process runs the class's models in a loop. See Skill 4 Step 3d.

> **Why subprocess for GPU?** `%pip` does not interpolate Python variables when the notebook is called via `dbutils.notebook.run()`. The `run_gpu` template uses `subprocess.check_call` and installs `timesfm[torch,xreg]` from a GitHub tarball URL. The tarball form (rather than `git+https://...@commit`) is used everywhere for TimesFM because the git install triggers a Git LFS smudge/checkout failure on DBR ML images whenever the pinned commit drifts behind the upstream PNG/GIF assets.

## Outputs

- Validated cluster configuration(s) with UC enablement
- Cluster IDs if existing clusters are reused
- Configuration JSON for ephemeral job clusters
- Configuration details: cluster key, runtime, node type, workers (always 0 for GPU), Spark config
- Compute type per GPU class (`serverless` or `classic`)
- Selected models list, grouped by class (local, global_ml, global, foundation, foundationforecast)
- Non-forecastable cluster configuration (if `separate_job` strategy): cluster key, runtime, node type, workers
- Non-forecastable models list (if `separate_job` strategy)

## ⛔ Step-transition gate — Ask the user before moving on

After model and cluster selections are confirmed, the agent MUST stop and ask before starting Skill 4. **Do NOT auto-advance to executing the forecast.**

```
AskUserQuestion:
  "Skill 3 (Provision Forecasting Resources) is complete.

  Selected models:
    • Local (CPU multi-node): {local_models}
    • Global ML (CPU single-node): {global_ml_models}
    • Global DL (GPU, {global_dl_compute}): {global_dl_models}
    • Foundation (GPU, {foundation_compute}): {foundation_models}
    • Foundationforecast (GPU, {ff_compute}): {ff_models}
  Cluster config: {cluster_summary}

  Ready to proceed to Skill 4 (Execute MMF Forecast) — generate notebooks, create jobs, and run the forecast?
    (a) Yes, continue to Skill 4
    (b) Stop here for now"
  Options: [a, b]
```
