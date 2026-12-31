# Pooling validation: does ABC x XYZ pooling help beyond M5?

![The pooling configurations and their held-out results](pooling_configurations.svg)

## Question

`calibrate_intervals` pools the conformal scores over all series by default (`pool="marginal"`), with each series'
tail quantiles shrunk toward the pool's. `pool="group", group_col="auto"` pools per ABC x XYZ class instead: ABC ranks series by
volume (A = top 80% of the total), XYZ by volatility (terciles of the coefficient of variation). On M5 the grouping
looked useful, but M5 is one retail dataset, and ABC x XYZ is a planning convention, not a property of forecast
errors. Before recommending it, or making it a default for some kinds of data, we need evidence on other datasets.

## Hypotheses

1. **H1, marginal coverage.** The default reaches its nominal coverage on held-out data, on every dataset. Pooling per
   group should not change marginal coverage much: both are conformal.
2. **H2, conditional coverage.** On volume data (sales, counts, demand), ABC x XYZ pooling reduces the coverage gap of
   the worst classes (typically C-Z: low volume, erratic), at equal or better interval score.
3. **H3, where it breaks.** On targets that are not volumes (temperatures, rates, prices, mixed macro series), ABC x
   XYZ is arbitrary: it should not help, and can hurt (small, heterogeneous pools).
4. **H4, alternatives.** Groups the user already has (the dataset's natural keys: category, state, purpose), the
   Syntetos-Boylan class (`group_col="sb_class"`), or the series' scale do as well as ABC x XYZ, without its volume
   assumption.

## Configurations

All on the same forecasts (one `run_forecast` per dataset, native intervals on), calibrated with `calibrate_intervals`:

| Name | Call | Notes |
|---|---|---|
| `native` | none (raw bands of `scoring_output`) | Reference for the native models |
| `default` | `pool="marginal"` | One pool per step, series tail quantiles shrunk toward it |
| `abc_xyz` | `pool="group", group_col="auto"` | ABC x XYZ classes computed by MMF |
| `sb_class` | `pool="group", group_col="sb_class"` | Syntetos-Boylan: smooth, erratic, intermittent, lumpy |
| `keys` | `pool="group", group_col=[natural keys]` | Only for datasets with keys (table below) |
| `series_scale` | `settings={"coverage": {"target": "series_scale"}}` | One pool, each series' scale shrunk instead of its tails |

`min_scores_per_group` stays at its default (100), so small groups are merged into one "other" pool; report how many
series end up there.

## Metrics

Computed on the held-out horizon (the last horizon of each series, never seen by the backtest or the calibration),
per dataset, model and level (80, 95):

- **Marginal coverage**, and its gap to nominal.
- **Conditional coverage** per ABC x XYZ class, per series-scale decile, per Syntetos-Boylan class, and per natural key
  when there is one. Summarised as the **worst-group gap** (largest shortfall below nominal over groups with at least
  30 series) and the share of series whose own coverage is below nominal by more than 10 points.
- **MSIS** (scaled by each series' seasonal-naive error), **width**, and **WIS** over both levels: sharpness at equal
  coverage.
- **Leave-one-window-out** coverage from `_interval_metrics`, next to the held-out one: is the backtest estimate honest?
- **Runtime** of each calibration.

Uncertainty: a bootstrap over series (1,000 resamples) for every coverage and score, and 3 random samples of series per
dataset. Report differences between configurations as paired differences on the same series.

## Decision rule

- **Recommend ABC x XYZ pooling for volume data** (in the docs and Skill 4 Step 3f) if, on at least 3 of the volume
  datasets below, it reduces the worst-group gap by 3 points or more without moving marginal coverage by more than
  1 point or worsening WIS by more than 2%, beyond the bootstrap noise.
- **Make it the default for volume data** only if that holds on all of them and it never loses on the others: the
  default must be safe without knowing the data.
- **Keep it opt-in only** otherwise, documented with the datasets where it helped and where it did not.
- If `keys` or `sb_class` match ABC x XYZ (H4), recommend them instead: they need no volume semantics.

## Datasets

Chosen to vary the domain, the frequency, the intermittency and whether the target is a volume. Sample at most 3,000
series per dataset. Horizons and windows follow the frequency (3 backtest windows, and 6 where series are long enough,
to see how the comparison moves with more calibration data).

### Volume targets (where ABC x XYZ makes sense)

| Registry name | Dataset | Domain | Freq | Series | Horizon | Why | Natural keys |
|---|---|---|---|---|---|---|---|
| `m5` | M5 (Walmart) | Retail sales, US | Daily | 2,000 sampled | 28 | Baseline; intermittent | store, category |
| `car_parts` | Car Parts | Spare parts sales, US | Monthly | 2,674 | 6 | 76% zeros: stress test for C-Z classes; only 51 months | none |
| `hospital` | Hospital | Patient counts (medical products), US | Monthly | 767 | 12 | Counts outside retail | none |
| `web_traffic` | Kaggle Web Traffic | Wikipedia page views | Daily | 2,000 of 145k | 28 | Heavy tails and spikes, huge scale range | none |
| `london_smart_meters` | London Smart Meters | Household electricity, UK | Daily (summed from half-hourly) | 2,000 of 5,560 | 28 | Many small, noisy series | none |
| `electricity` | Electricity (UCI) | Electricity of 321 clients, Portugal | Hourly | 321 | 24 | Smooth, high frequency, very different scales | none |
| `online_retail` | UCI Online Retail II | E-commerce product sales, UK | Daily | products with 60+ sale days | 14 | Intermittent online demand | none |
| `tourism` | TourismLarge | Overnight trips, Australia | Monthly | 304 (region x purpose) | 12 | Volumes with a hierarchy | state, purpose |

### Targets that are not volumes (negative controls)

| Registry name | Dataset | Domain | Freq | Series | Horizon | Why | Natural keys |
|---|---|---|---|---|---|---|---|
| `m4_monthly` | M4 monthly | Macro, micro, finance, industry, demographic | Monthly | 2,000 sampled | 18 | Mixed domains | none |
| `traffic` | Traffic (PeMS) | Road occupancy rates in [0, 1], California | Hourly | 862 | 24 | A rate, not a volume | none |
| `epf_prices` | EPF day-ahead prices (NP, PJM, BE, FR, DE) | Electricity prices; DE goes negative | Daily, one series per market x hour | 120 | 7 | Prices, negative values; BE and FR are coupled | market, hour |
| `fred_md` | FRED-MD | US macro levels | Monthly | ~125 | 12 | Indices and rates; reachability from Databricks unverified | none |

### Sources and loaders

All are in the registry of `pi_calibration_coverage.py`:

- **Monash repository** (Zenodo, CC BY 4.0): Car Parts (record 4656021, without missing values), Hospital (4656014), Kaggle Web Traffic (4656075, zeros for missing), London Smart Meters (4656091), Electricity (4656140), Traffic (4656132). `.tsf` files, parsed by `read_tsf`. Monthly series are moved to month ends; hourly ones start at 00:00:01 and are floored to the hour.
- **UCI Online Retail II** (CC BY 4.0): transactions aggregated to daily quantity per product (returns and non-product codes dropped), zeros on days without sales.
- **EPF** (Lago et al. 2021, Zenodo 4624805): hourly prices, one daily series per market and hour.
- **TourismLarge** (`datasetsforecast.hierarchical`): the 304 bottom series; state and purpose come from the positional ids.
- **FRED-MD** (St. Louis Fed `current.csv`): raw levels; the URL could not be reached from a laptop.
- Dropped from the first plan: PBS, `aus_retail`, Pedestrian counts and BoM weather (too many Australian sets), and NYC mobility (no public count dataset on Monash; its rideshare set is Boston prices).

## Models

Per dataset, two models with native intervals (`StatsForecastAutoETS`, `StatsForecastBaselineSeasonalNaive`, so CQR)
and one without (`StatsForecastCrostonSBA` for intermittent data, `StatsForecastBaselineWindowAverage` otherwise, so
conformal). Optionally `ChronosBoltSmall` on GPU for one volume and one non-volume dataset, since foundation models'
errors may group differently.

## Implementation

1. **Extend `pi_calibration_coverage.py`**:
   - a dataset registry (loader, frequency, horizon, stride, models, natural keys);
   - the `sb_class` and `keys` configurations;
   - the worst-group gap, per-series shortfall and bootstrap intervals;
   - the seed and window-count widgets.
2. **Add a Monash `.tsf` loader** in the notebook (download from Zenodo, parse to long format with dates), and a
   CSV loader for the `tsibbledata` exports.
3. **One job per dataset**, in parallel, on CPU clusters sized like the current run (4 workers; 8 for M5 and
   Weather). Each task returns its results as JSON (`dbutils.notebook.exit`).
4. **A summary** of every task's results: one table per hypothesis, plus the decision.

**Where the results are.** The notebooks' raw JSON outputs are not kept in the repository: the tables in this document
are their summaries. Each section names the job run and the commit it ran on; to regenerate a result, run the notebook
with the same widgets (`dataset`, `windows`, `seed`, and `reuse=true` to read the forecast tables of an earlier run
instead of forecasting again).

Rough cost: the statsforecast backtests dominate (about 15 minutes per 2,000 daily series on 4 workers); the
calibrations take a few minutes each. Eleven datasets, 3 seeds, 3 and 6 windows: about a day of cluster time,
run in parallel.

## Risks and caveats

- **Short series** (Car Parts: 51 months) leave few backtest windows after the held-out horizon; use 3 windows only.
- **Small datasets** (Pedestrian counts, `aus_retail`) have classes too small for their own pool, so most series
  fall into the merged "other" pool: report the merge rate, and read their results as tests of the merging.
- **ABC classes depend on the sample**: they rank the sampled series. Use the same samples for every configuration.
- **Multiple comparisons**: 11 datasets x 3 models x 2 levels x 5 configurations. Judge on the paired, bootstrapped
  differences and on consistency across datasets, not on single cells.
- **Negative targets**: check that the features (seasonal-naive scale, ABC, XYZ) behave on Weather's negative
  temperatures; ABC on a negative "volume" is the failure mode H3 expects, and must not crash.

## Inputs from the first run (M5 and M4 monthly)

`pi_calibration_coverage.py` on 2,000 series per dataset, 3 backtest windows, commit 81e5c9b. Held-out coverage /
MSIS; the worst ABC x XYZ class is over classes with at least 30 series.

**M5 (daily retail, h = 28)**

| Model | Level | native | default | abc_xyz | former |
|---|---|---|---|---|---|
| AutoETS | 80 | 0.868 / 8.11 | 0.794 / 7.13 | 0.800 / 7.21 | 0.800 / 7.21 |
| AutoETS | 95 | 0.942 / 15.49 | 0.949 / 12.89 | 0.949 / 12.77 | 0.949 / 12.77 |
| SeasonalNaive | 80 | 0.913 / 12.64 | 0.792 / 8.70 | 0.804 / 8.68 | 0.804 / 8.68 |
| CrostonSBA (conformal) | 80 | — | 0.802 / 7.50 | 0.804 / 7.38 | 0.794 / 8.38 |
| CrostonSBA (conformal) | 95 | — | 0.941 / 13.32 | 0.945 / 12.27 | 0.953 / 17.37 |

- Marginal coverage is near nominal for every configuration (H1 holds on M5).
- **Conditional coverage favours ABC x XYZ (H2, on M5).** With the default, AX series (high volume, stable) are
  under-covered at 80% (0.736-0.749 across the three models) and the top decile of series scale too (0.75-0.78, against
  0.87-0.88 for the bottom decile). ABC x XYZ pooling raises the worst class to 0.776-0.783 and the top decile to
  0.81-0.83, at the same or lower MSIS.

**M4 monthly (non-retail, h = 18)**

| Model | Level | native | default | abc_xyz | former |
|---|---|---|---|---|---|
| AutoETS | 80 | 0.748 / 7.28 | 0.773 / 7.06 | 0.776 / 7.03 | 0.776 / 7.03 |
| AutoETS | 95 | 0.883 / 13.20 | 0.935 / 11.96 | 0.933 / 11.97 | 0.933 / 11.97 |
| SeasonalNaive | 95 | 0.923 / 14.77 | 0.939 / 14.04 | 0.935 / 14.08 | 0.935 / 14.08 |
| WindowAverage (conformal) | 80 | — | **0.707** / 9.18 | 0.706 / 9.17 | 0.769 / 9.32 |
| WindowAverage (conformal) | 95 | — | **0.850** / 17.91 | 0.851 / 17.98 | 0.933 / 16.63 |

- The CQR models are 1-2 points under nominal on the held-out horizon (their backtest estimate is on target): the last
  horizon of M4 series is harder than the backtest windows.
- **The default conformal target under-covers on M4** (WindowAverage: 0.707 and 0.850, against 0.769 and 0.933 for the
  former tail-quantile shrinkage; the backtest estimate already shows 0.778 and 0.929). A window average on trending
  series has errors that grow over time, and a per-series mean absolute error shrunk mostly toward the series' own
  (weight W x H / (W x H + kappa) = 0.84 here) does not capture the tail. **This must be fixed before the pooling study**:
  candidates are a smaller weight (n_i = W windows instead of W x H scores), a robust tail-aware scale (e.g. a high
  quantile of |e| rather than its mean), or the former target for conformal models.
- ABC x XYZ changes little on M4 (abc_xyz is identical to former for the CQR models, which pool the same way).

**Scale** (`pi_scale_calibration.py`): `calibrate_intervals` on 1M series x 2 models (h = 7, 3 windows)
took 7.8 minutes on 4 x i3.2xlarge, including the calibrated scoring intervals; 100k took 3 minutes. Row counts are
exact and no interval is NULL. The synthetic CrostonSBA backtest coverage is 0.788 / 0.936 (former: 0.827 / 0.944),
another sign that the default conformal target runs narrow. Rerun with the current default (`coverage.target: series`,
run 295527382293539 on commit 389219a, same cluster): 7.2 minutes (430.6 s), row counts exact and no interval NULL,
CrostonSBA 0.826 / 0.945 and AutoETS (CQR) 0.800 / 0.950.

With the pool statistics bracketed by `percentile_approx` for groups above 1M scores (commit 7da2e5b, job run
27832625373167, the default settings, including the backtest scale floor at 0.5):

| Series | Cluster | `calibrate_intervals` | Calibration rows per model | Scoring rows per model, NULL intervals |
|---|---|---|---|---|
| 1M | 4 x i3.2xlarge | 8.2 minutes (489 s) | 14M (exact) | 1M, none |
| 10M | 8 x i3.2xlarge | 31.6 minutes (1,898 s) | 140M (exact) | 10M, none |

Ten times the series on twice the workers took 3.9 times as long. Held-out coverage is the same at both sizes:
CrostonSBA 0.826 / 0.945, AutoETS (CQR) 0.800 / 0.950. The 1M run took 58 s longer than the rerun above, which
sorted each group with `row_number()`: the brackets cost one more aggregate over the folded scores.

**Implications for the plan.** Fix the default conformal target first and re-run these two datasets; then run the
other datasets.

**Done:** a comparison of scale statistics and weights on the same backtests (a notebook since removed, which ran
on a numpy copy of the calibration that the tests no longer keep), and the per-series
tail shrinkage over one pool (`coverage.target: series`) won; it is now the default. The rerun of
`pi_calibration_coverage.py` with it gives, held-out at 80% / 95%: M4 monthly WindowAverage
0.763 / 0.935 (was 0.707 / 0.850), CrostonSBA on M5 0.797 / 0.952, and the CQR models unchanged. ABC x XYZ is now the
same method pooled per class, so the pooling study compares `default` and `abc_xyz` directly. Add the series-scale decile and the AX class to the conditional-coverage report, since that is where
the default and ABC x XYZ differ on M5.

## First pass (seed 7, 3 windows)

Job run 783821921772758 on commit 9074796. 11 of 12 datasets ran; FRED-MD failed with HTTP 403 (the download now sends
a User-Agent; retry in the next pass). Paired differences are against `default`, with 95% bootstrap intervals over
series.

**H1, marginal coverage of the default.** Within 2-3 points of nominal on 9 datasets. Exceptions: Electricity (0.70-0.73
at 80%, 0.85-0.87 at 95%, native bands included: the held-out day is harder than the backtest days) and Traffic
SeasonalNaive (0.736 / 0.882). On the zero-heavy datasets (Car Parts, London, Online Retail) 80% intervals over-cover
(0.84-0.87): ties at zero.

**H2, ABC x XYZ on volume data.** Cells meeting the decision rule (worst ABC x XYZ gap down by 3+ points with the
interval excluding 0, marginal coverage within 1 point, WIS not worse by more than 2%):

| Dataset | Cells | Where |
|---|---|---|
| M5 | 2 | SeasonalNaive 80, CrostonSBA 95 |
| Web Traffic | 2 | SeasonalNaive 95, WindowAverage 80 (but SeasonalNaive 80 loses 1.9 points of coverage) |
| Car Parts | 1 | CrostonSBA 95 (CrostonSBA 80: gap -13.6 points, WIS -6%, but coverage +2.6) |
| Online Retail | 1 | AutoETS 80 |
| Hospital, London, Tourism, Electricity | 0 | Neutral; Electricity slightly worse (WIS +1%, coverage -0.3 to -1.1) |

The gains concentrate on the conformal models (CrostonSBA, WindowAverage) and on intermittent data; for the CQR models
the differences are mostly within 1-2 points. ABC x XYZ also lowers WIS on Car Parts, M5 CrostonSBA, Online Retail and
Web Traffic (1-6%).

**H3, not volumes.** Confirmed. On Traffic, ABC x XYZ loses 3-10 points of marginal coverage (AutoETS 80: 0.851 to
0.788; SeasonalNaive 80: 0.736 to 0.641) and raises WIS by 1.5-5.6%. On EPF prices it loses 1-4 points of coverage
and SeasonalNaive's WIS rises 6.9%. M4 monthly is neutral (one winning cell).

**H4, alternatives.** `sb_class` is nearly identical to the default almost everywhere (most series are "smooth", so
one class holds most of them); it wins once on Online Retail CrostonSBA and once on Traffic AutoETS. `keys` is neutral
on M5 (store x category). On Tourism (state x purpose) and EPF (market x hour) every group was below
`min_scores_per_group` (34 series at 3 windows), so everything merged into one pool and `keys` equals the default: the
next pass uses `purpose` and `market`.

**Caveats.**
- The worst-group gap of the decision rule is measured on the ABC x XYZ classes, the grouping `abc_xyz` pools on, which
  favours it. The series-scale decile gap is the fairer check: it agrees on M5 CrostonSBA (-5.2 points), Car Parts
  CrostonSBA (-13.4) and M4 WindowAverage (-4.5), and is near zero for most other winning cells.
- One seed, 3 windows: 11 datasets x 3 models x 2 levels are many comparisons; a few winning cells are expected by chance.
- Web Traffic AutoETS has a few exploding forecasts, so its mean WIS (about 3e13) is meaningless; the paired
  differences are not affected.

**Reading against the decision rule (provisional).** Four volume datasets have at least one winning cell, so the
"recommend for volume data" branch is met on a lenient count, but only M5 and Web Traffic win on more than one cell, and
the wins are mostly for conformal models on intermittent data. It loses clearly on Traffic and EPF, so it cannot be a
default. Provisional conclusion: keep `pool="marginal"` as the default; document ABC x XYZ as an opt-in for intermittent
volume data (mainly for models without native intervals), never for rates or prices. To confirm with seeds 11 and 23,
6 windows where series allow, and with the series-scale decile gap as the primary conditional metric.

## Second pass (seeds 11 and 23 at 3 windows, seed 7 at 6 windows) and decision

Run 973983404032747 on commit 6e56c66 (with the calibration fixes) and the notebook of 521696e, which adds the paired
bootstrap of the series-scale decile gap. 32 of 35 tasks ran; FRED-MD still returns HTTP 403 from Databricks and is
dropped. Car Parts (51 months) has no 6-window run. Hospital, Electricity, Tourism, Traffic and EPF have fewer series
than the sample size, so their seeds use the same series and give the same numbers: the seed replication concerns M5,
Car Parts, Web Traffic, London, Online Retail and M4 monthly.

**ABC x XYZ against the default, per dataset** (paired differences, mean over the 3- and 6-window runs; "gap" is the
worst group's shortfall below nominal, on ABC x XYZ classes and on series-scale deciles):

| Dataset | Volume | Verdict | Evidence |
|---|---|---|---|
| M5 | yes | **helps** (every run) | CrostonSBA 95%: decile gap -4.6 to -8.2 points, class gap -3.8 to -8.7, WIS -1.0 to -2.0%; CQR models: class gaps -1 to -3, coverage +0.2 to +0.8 |
| Car Parts | yes | **helps** (every run) | CrostonSBA 80%: decile gap -25 to -27 points, WIS -4.9 to -6.3% (coverage +2.2 to +2.8, from 0.84 toward over-coverage); AutoETS, SeasonalNaive WIS -1 to -2% |
| Online Retail | yes | **helps** (every run) | CrostonSBA: decile gap -10.5 to -13.2 points, WIS -2.0 to -6.7%; SeasonalNaive 80%: decile gap -3.1 to -3.9 |
| Web Traffic | yes | mixed | WIS -0.3 to -5.1%, AutoETS 80% decile gap -9.5 to -13.6, but SeasonalNaive 80% loses 1.9 to 2.7 points of coverage |
| Hospital, London, Tourism | yes | neutral | All differences within 1 point and 1% |
| Electricity | yes | slightly worse | SeasonalNaive WIS +1.3 to +4.1%, decile gap +1.6 to +3.3 |
| M4 monthly | no | neutral | WindowAverage 80% class gap -3, otherwise within 1 point |
| Traffic | no | **hurts** | Coverage -3 to -10 points at 3 windows (SeasonalNaive 80%: -9.5), -0.5 to -5 at 6 windows; WIS +0.4 to +5.6% |
| EPF prices | no | **hurts** | Coverage -1 to -4 points; SeasonalNaive WIS +1.2 to +6.9% |

- **H1** holds: the default is within 2-3 points of nominal everywhere except Electricity and Traffic SeasonalNaive,
  where the native bands miss too (the held-out horizon is harder than the backtest windows).
- **H2** holds for intermittent demand, not for volumes in general: the gains are on M5, Car Parts and Online Retail,
  in every run and under both gap definitions, and mostly for the models without native intervals (CrostonSBA).
  Smooth volumes (Hospital, London, Tourism, Electricity) gain nothing.
- **H3** holds: on rates and prices ABC x XYZ loses coverage, less with 6 windows (larger pools per class).
- **H4**: `sb_class` is close to the default (most series fall in one class); it helps on Online Retail (WIS -1.8 to
  -6.0%) and slightly on Traffic. `keys` is neutral on M5 (store x category) and Tourism (purpose); EPF by market only
  has pools large enough at 6 windows, and loses 4 points of coverage there. Neither replaces ABC x XYZ.

**Decision.** The rule's first branch is met: on 3 volume datasets (M5, Car Parts, Online Retail) ABC x XYZ lowers the
worst-group gap by 3 points or more beyond the bootstrap noise, with marginal coverage within 1 point (Car Parts
CrostonSBA aside, where it rises toward over-coverage) and WIS lower. It is not met on all volume datasets and loses on
Traffic and EPF, so it does not become a default. The docs and Skill 4 Step 3f now recommend `pool="group",
group_col="auto"` for intermittent demand data, and never for targets that are not volumes; one pool stays the default.

## Held-out coverage of the calibrated intervals, per dataset

The default calibration (one pool) against the native bands, on the held-out last horizon of each series, with the
same runs as the pooling study: mean over the runs (seeds 7, 11 and 23 at 3 windows, and seed 7 at 6 windows; Car
Parts has no 6-window run), up to 2,000 series per dataset. CQR corrects the native bands of the models that have
them; the models without native intervals get conformal intervals. MSIS is scaled by each series' seasonal-naive
error and averaged over series (Web Traffic AutoETS has a few exploding forecasts, so its mean MSIS is not
meaningful). Computed from the runs of the two passes above.

| Dataset | Model (method) | Native 80 / 95 | Calibrated 80 / 95 | MSIS 95: native → calibrated | Runs |
|---|---|---|---|---|---|
| M5 | AutoETS (CQR) | 0.853 / 0.933 | 0.794 / 0.947 | 14.8 → 12.4 | 4 |
| M5 | SeasonalNaive (CQR) | 0.903 / 0.966 | 0.792 / 0.950 | 18.9 → 13.2 | 4 |
| M5 | CrostonSBA (conformal) | — | 0.794 / 0.950 | 16.1 | 4 |
| Car Parts | AutoETS (CQR) | 0.920 / 0.954 | 0.851 / 0.963 | 13.9 → 10.7 | 3 |
| Car Parts | SeasonalNaive (CQR) | 0.866 / 0.932 | 0.837 / 0.960 | 19.7 → 14.8 | 3 |
| Car Parts | CrostonSBA (conformal) | — | 0.841 / 0.957 | 13.0 | 3 |
| Hospital | AutoETS (CQR) | 0.830 / 0.948 | 0.802 / 0.952 | 5.2 → 5.3 | 4 |
| Hospital | SeasonalNaive (CQR) | 0.835 / 0.949 | 0.814 / 0.958 | 6.6 → 6.7 | 4 |
| Hospital | WindowAverage (conformal) | — | 0.801 / 0.942 | 6.4 | 4 |
| Web Traffic | AutoETS (CQR) | 0.925 / 0.962 | 0.812 / 0.945 | n/a → n/a | 4 |
| Web Traffic | SeasonalNaive (CQR) | 0.949 / 0.973 | 0.822 / 0.939 | 41.1 → 32.7 | 4 |
| Web Traffic | WindowAverage (conformal) | — | 0.802 / 0.940 | 34.6 | 4 |
| London smart meters | AutoETS (CQR) | 0.864 / 0.950 | 0.838 / 0.962 | 11.7 → 10.7 | 4 |
| London smart meters | SeasonalNaive (CQR) | 0.903 / 0.967 | 0.855 / 0.967 | 12.5 → 11.3 | 4 |
| London smart meters | WindowAverage (conformal) | — | 0.827 / 0.953 | 11.5 | 4 |
| Electricity | AutoETS (CQR) | 0.700 / 0.819 | 0.743 / 0.881 | 25.4 → 22.1 | 4 |
| Electricity | SeasonalNaive (CQR) | 0.759 / 0.848 | 0.735 / 0.883 | 22.6 → 20.7 | 4 |
| Electricity | WindowAverage (conformal) | — | 0.757 / 0.889 | 18.8 | 4 |
| Online Retail | AutoETS (CQR) | 0.933 / 0.961 | 0.858 / 0.954 | 54.3 → 34.8 | 4 |
| Online Retail | SeasonalNaive (CQR) | 0.937 / 0.963 | 0.857 / 0.954 | 82.7 → 49.1 | 4 |
| Online Retail | CrostonSBA (conformal) | — | 0.789 / 0.944 | 37.5 | 4 |
| TourismLarge | AutoETS (CQR) | 0.875 / 0.939 | 0.815 / 0.950 | 16.9 → 13.9 | 4 |
| TourismLarge | SeasonalNaive (CQR) | 0.842 / 0.928 | 0.783 / 0.943 | 22.1 → 17.9 | 4 |
| TourismLarge | WindowAverage (conformal) | — | 0.781 / 0.938 | 16.8 | 4 |
| M4 monthly | AutoETS (CQR) | 0.747 / 0.885 | 0.775 / 0.938 | 12.7 → 11.5 | 4 |
| M4 monthly | SeasonalNaive (CQR) | 0.794 / 0.926 | 0.778 / 0.942 | 14.2 → 13.5 | 4 |
| M4 monthly | WindowAverage (conformal) | — | 0.769 / 0.938 | 15.8 | 4 |
| Traffic | AutoETS (CQR) | 0.947 / 0.981 | 0.858 / 0.958 | 17.7 → 10.0 | 4 |
| Traffic | SeasonalNaive (CQR) | 0.892 / 0.945 | 0.745 / 0.886 | 13.0 → 12.6 | 4 |
| Traffic | WindowAverage (conformal) | — | 0.785 / 0.905 | 10.1 | 4 |
| EPF prices | AutoETS (CQR) | 0.811 / 0.926 | 0.832 / 0.939 | 9.0 → 9.3 | 4 |
| EPF prices | SeasonalNaive (CQR) | 0.729 / 0.843 | 0.786 / 0.909 | 16.0 → 16.2 | 4 |
| EPF prices | WindowAverage (conformal) | — | 0.822 / 0.937 | 9.8 | 4 |

- **At 95%** the calibrated intervals cover 0.94-0.97 on 8 of the 11 datasets. They are under on Electricity
  (0.88-0.89), on Traffic for SeasonalNaive and WindowAverage (0.89, 0.91) and on EPF for SeasonalNaive (0.91).
- **At 80%** they cover 0.78-0.86. They over-cover on the zero-heavy datasets (Car Parts, London, Online Retail for
  the CQR models: 0.83-0.86), where many actuals equal the clipped lower bound of 0, and under-cover on Electricity
  (0.74-0.76) and on Traffic for SeasonalNaive (0.75).
- **The native bands are off in both directions**: too wide on intermittent and spiky data (M5 SeasonalNaive 0.90 at
  80%, Online Retail 0.93, Web Traffic 0.92-0.95, Traffic AutoETS 0.95), too narrow elsewhere (M4 AutoETS 0.885 at
  95%, Electricity AutoETS 0.82, EPF SeasonalNaive 0.84). CQR brings them toward nominal and lowers MSIS (Online Retail
  AutoETS 54 to 35, M5 SeasonalNaive 19 to 13, Traffic AutoETS 18 to 10); where the native bands are already close
  (Hospital, EPF AutoETS) MSIS stays within 0.3.
- **Where the held-out horizon is harder than the backtest windows**, the calibration, fitted on the backtest, cannot
  see it: on Electricity and on Traffic every method is under nominal, and for Traffic SeasonalNaive and Electricity
  SeasonalNaive at 80% the calibrated coverage is lower than the native one (0.892 to 0.745, 0.759 to 0.735).
- **Conformal intervals** (models without native intervals) cover 0.78-0.84 at 80% and 0.94-0.96 at 95% on the volume
  datasets, close to the CQR models of the same dataset, and are under on Electricity and Traffic like them.

## Against FoundationForecast's conformal intervals

foundationforecast 0.1.18 (PR TimeCopilot/foundationforecast#83) adds `ConformalIntervals` to its models:
`forecast()` cross-validates the point forecast on `n_windows` windows (default 2), and builds each series' interval
from its own absolute errors per horizon step with `np.quantile`, symmetric around the point forecast:
`conformal_error` (ŷ ± the L% quantile of |e|) or `conformal_distribution` (the default: quantiles of ŷ ± e). There is
no pooling across series, no finite-sample correction and no clipping. `pi_calibration_coverage.py` rebuilds both
from the same backtests as the pooling study (`ff_error`, `ff_dist`, with all windows, and `_w2` with the last 2, the
foundationforecast default) and scores them on the same held-out horizon and series (run 227981881494839, seed 7,
with `reuse=true`). Mean coverage 80 / 95 over the 3 models of each dataset; in brackets,
the median over models of the WIS relative to the default.


**3 windows: coverage 80 / 95 (mean over the 3 models) and WIS relative to default (median over models)**

| Dataset | default | ff_error | ff_dist | ff_error_w2 | ff_dist_w2 |
|---|---|---|---|---|---|
| m5 | 0.795 / 0.950 | 0.698 / 0.732 (+21%) | 0.687 / 0.729 (+21%) | 0.638 / 0.661 (+24%) | 0.623 / 0.657 (+24%) |
| car_parts | 0.843 / 0.960 | 0.813 / 0.833 (+8%) | 0.808 / 0.832 (+9%) | 0.757 / 0.778 (+16%) | 0.746 / 0.775 (+15%) |
| hospital | 0.799 / 0.948 | 0.697 / 0.750 (+7%) | 0.675 / 0.746 (+7%) | 0.627 / 0.657 (+13%) | 0.601 / 0.652 (+14%) |
| web_traffic | 0.809 / 0.939 | 0.686 / 0.727 (+7%) | 0.670 / 0.724 (+7%) | 0.620 / 0.646 (+9%) | 0.600 / 0.642 (+8%) |
| london_smart_meters | 0.847 / 0.963 | 0.719 / 0.769 (+9%) | 0.698 / 0.765 (+9%) | 0.671 / 0.701 (+14%) | 0.648 / 0.696 (+14%) |
| electricity | 0.711 / 0.857 | 0.597 / 0.651 (+6%) | 0.576 / 0.647 (+7%) | 0.555 / 0.586 (+11%) | 0.530 / 0.581 (+12%) |
| online_retail | 0.838 / 0.953 | 0.748 / 0.778 (-21%) | 0.738 / 0.775 (-21%) | 0.706 / 0.729 (-20%) | 0.691 / 0.725 (-20%) |
| tourism | 0.796 / 0.944 | 0.662 / 0.709 (+14%) | 0.644 / 0.706 (+13%) | 0.614 / 0.648 (+18%) | 0.593 / 0.640 (+18%) |
| m4_monthly | 0.771 / 0.936 | 0.625 / 0.672 (+16%) | 0.607 / 0.669 (+16%) | 0.578 / 0.608 (+21%) | 0.556 / 0.603 (+21%) |
| traffic | 0.787 / 0.911 | 0.527 / 0.572 (+22%) | 0.512 / 0.568 (+23%) | 0.490 / 0.516 (+26%) | 0.472 / 0.512 (+27%) |
| epf_prices | 0.809 / 0.921 | 0.680 / 0.739 (+5%) | 0.658 / 0.736 (+6%) | 0.566 / 0.605 (+13%) | 0.530 / 0.598 (+14%) |
| **mean** | 0.800 / 0.935 | 0.677 / 0.721 (+8%) | 0.661 / 0.718 (+9%) | 0.620 / 0.649 (+14%) | 0.599 / 0.644 (+14%) |

**6 windows: coverage 80 / 95 (mean over the 3 models) and WIS relative to default (median over models)**

| Dataset | default | ff_error | ff_dist | ff_error_w2 | ff_dist_w2 |
|---|---|---|---|---|---|
| m5 | 0.791 / 0.947 | 0.730 / 0.823 (+17%) | 0.696 / 0.822 (+17%) | 0.638 / 0.661 (+22%) | 0.622 / 0.657 (+22%) |
| hospital | 0.826 / 0.959 | 0.770 / 0.870 (+4%) | 0.753 / 0.868 (+4%) | 0.627 / 0.657 (+14%) | 0.601 / 0.652 (+15%) |
| web_traffic | 0.827 / 0.949 | 0.743 / 0.844 (+7%) | 0.730 / 0.842 (+6%) | 0.620 / 0.646 (+4%) | 0.600 / 0.642 (+4%) |
| london_smart_meters | 0.822 / 0.956 | 0.715 / 0.838 (+10%) | 0.704 / 0.836 (+10%) | 0.671 / 0.701 (+16%) | 0.648 / 0.696 (+16%) |
| electricity | 0.848 / 0.968 | 0.771 / 0.879 (-1%) | 0.757 / 0.877 (-2%) | 0.555 / 0.586 (+17%) | 0.530 / 0.581 (+18%) |
| online_retail | 0.830 / 0.948 | 0.752 / 0.837 (-50%) | 0.736 / 0.835 (-50%) | 0.704 / 0.727 (-48%) | 0.690 / 0.723 (-48%) |
| tourism | 0.786 / 0.943 | 0.677 / 0.801 (+9%) | 0.666 / 0.800 (+9%) | 0.614 / 0.648 (+17%) | 0.593 / 0.640 (+17%) |
| m4_monthly | 0.774 / 0.939 | 0.678 / 0.776 (+6%) | 0.665 / 0.774 (+6%) | 0.582 / 0.613 (+17%) | 0.559 / 0.608 (+17%) |
| traffic | 0.824 / 0.933 | 0.642 / 0.779 (+7%) | 0.629 / 0.776 (+7%) | 0.490 / 0.516 (+29%) | 0.472 / 0.512 (+30%) |
| epf_prices | 0.826 / 0.952 | 0.741 / 0.857 (+4%) | 0.727 / 0.853 (+4%) | 0.566 / 0.605 (+14%) | 0.530 / 0.598 (+15%) |
| **mean** | 0.815 / 0.949 | 0.722 / 0.831 (+6%) | 0.706 / 0.828 (+6%) | 0.607 / 0.636 (+16%) | 0.585 / 0.631 (+17%) |

- **The per-series intervals under-cover on every dataset**, and more so with fewer windows. At 95%, they cover 0.64
  on average with 2 windows (foundationforecast's default), 0.72 with 3 and 0.83 with 6; at 80%, 0.59-0.72. The
  default covers 0.94-0.95 at 95% and 0.80-0.82 at 80% on the same series. This is what W errors per series allow:
  a new error is below the largest of W with probability W / (W + 1), 0.67, 0.75 and 0.86.
- **They score worse**: WIS is higher by a median of 6-9% with 3 or 6 windows and 14-17% with 2, up to 30% on
  Traffic. `conformal_distribution` covers slightly less than `conformal_error`.
- **Exception: Online Retail**, where their WIS is lower (by 21% at 3 windows, 50% at 6) despite 8-12 points less
  coverage. There the default's intervals are very wide for the CQR models (at 95%, 16-57 σ against 4-6 σ): a few
  spiky series widen the one pool for every series. ABC x XYZ pooling helps on the same dataset (above); it is the
  limit of one pool on spiky intermittent demand. At 6 windows, Electricity is even (WIS -1 to -2%), where the
  default over-covers (0.968 at 95%).

## Step profile of the per-series conformal intervals: ratio or additive

With fewer backtest windows than the widest level needs per step (`pool_horizon: auto`, here always: 3 or 6 windows
against 39 at 95%), the default conformal target computes each series' tail quantile s over all its steps and applies
its pool's step profile: before this study as a ratio, q(k) = λ s g(k) / all + (1 − λ) g(k), where g(k) is the pool's
tail at step k and all its tail over all steps, with |all| > 1e-9 as the only guard. CQR applies its profile
additively. Review question: is the ratio better than the additive form, q(k) = g(k) + λ (s − all), and is it safe
when all is near zero, or of the other sign than g(k)?

`pi_calibration_coverage.py` (`profile_quantiles`) computes three forms of this fit for every model (method conformal,
one pool, λ = W / (W + 10)) from the backtests of the pooling study, and scores them on the same held-out horizon:
`profile_ratio`, the form before this study (at run time it equals the default's intervals for the models whose
default method is conformal); `profile_floor`, the ratio with its denominator floored at 0.1 × the pool's spread
(all_hi − all_lo), keeping its sign, and clipped at 0; and `profile_additive`. Run 500250689098840, seed 7, 3 and 6
windows, with `reuse=true`.

**Coverage 80 / 95 (mean over the 3 models) and WIS relative to the ratio (mean over models)**

| Dataset | Windows | ratio | floored ratio | additive | WIS floored | WIS additive |
|---|---|---|---|---|---|---|
| M5 | 3 | 0.788 / 0.946 | 0.788 / 0.946 | 0.787 / 0.946 | +0.00% | -0.09% |
| M5 | 6 | 0.785 / 0.946 | 0.785 / 0.946 | 0.785 / 0.946 | +0.00% | -0.08% |
| Car Parts | 3 | 0.842 / 0.949 | 0.842 / 0.949 | 0.842 / 0.949 | +0.00% | +0.02% |
| Hospital | 3 | 0.811 / 0.947 | 0.811 / 0.947 | 0.811 / 0.947 | +0.00% | +0.02% |
| Hospital | 6 | 0.822 / 0.957 | 0.822 / 0.957 | 0.823 / 0.957 | +0.00% | +0.02% |
| Web Traffic | 3 | 0.793 / 0.938 | 0.793 / 0.938 | 0.793 / 0.939 | +0.00% | -0.06% |
| Web Traffic | 6 | 0.826 / 0.950 | 0.826 / 0.950 | 0.826 / 0.950 | +0.00% | -0.00% |
| London smart meters | 3 | 0.836 / 0.957 | 0.836 / 0.957 | 0.836 / 0.957 | +0.00% | -0.02% |
| London smart meters | 6 | 0.795 / 0.945 | 0.795 / 0.945 | 0.795 / 0.945 | +0.00% | -0.28% |
| Electricity | 3 | 0.705 / 0.852 | 0.705 / 0.852 | 0.690 / 0.842 | +0.00% | +0.78% |
| Electricity | 6 | 0.858 / 0.961 | 0.858 / 0.961 | 0.837 / 0.934 | +0.00% | +0.32% |
| Online Retail | 3 | 0.811 / 0.949 | 0.811 / 0.949 | 0.786 / 0.918 | +0.01% | +1.68% |
| Online Retail | 6 | 0.801 / 0.946 | 0.801 / 0.946 | 0.775 / 0.919 | +0.00% | +1.99% |
| TourismLarge | 3 | 0.792 / 0.945 | 0.792 / 0.945 | 0.792 / 0.945 | +0.00% | +0.09% |
| TourismLarge | 6 | 0.777 / 0.949 | 0.777 / 0.949 | 0.777 / 0.949 | +0.00% | +0.05% |
| M4 monthly | 3 | 0.767 / 0.933 | 0.767 / 0.933 | 0.766 / 0.932 | +0.00% | +0.06% |
| M4 monthly | 6 | 0.777 / 0.937 | 0.777 / 0.937 | 0.773 / 0.935 | +0.00% | +0.25% |
| Traffic | 3 | 0.678 / 0.874 | 0.679 / 0.874 | 0.653 / 0.843 | +0.07% | +1.70% |
| Traffic | 6 | 0.748 / 0.912 | 0.748 / 0.912 | 0.714 / 0.858 | +0.08% | +2.36% |
| EPF prices | 3 | 0.796 / 0.906 | 0.796 / 0.906 | 0.798 / 0.909 | +0.00% | -0.51% |
| EPF prices | 6 | 0.818 / 0.958 | 0.818 / 0.958 | 0.811 / 0.957 | +0.00% | -0.13% |
| **mean** | | 0.792 / 0.936 | 0.792 / 0.936 | 0.784 / 0.927 | +0.01% | +0.39% |

**Where the floor or the clip applies (per model and level, 126 in all)**

| Dataset | Windows | Model | Level | pooled tails lo / hi | steps with a negative ratio lo / hi | ratio range hi |
|---|---|---|---|---|---|---|
| Electricity | 3 | BaselineWindowAverage | 80 | -4.7514 / 4.0133 | 2 / 4 | -0.086 to 1.695 |
| Online Retail | 3 | CrostonSBA | 80 | -1.529 / 1.2511 | 0 / 2 | -0.203 to 1.656 |
| Online Retail | 3 | CrostonSBA | 95 | -5.0422 / 5.7791 | 0 / 2 | -0.025 to 1.578 |
| Online Retail | 6 | CrostonSBA | 80 | -1.4388 / 1.1076 | 0 / 2 | -0.19 to 1.692 |
| Online Retail | 6 | CrostonSBA | 95 | -3.952 / 5.3726 | 0 / 2 | -0.023 to 1.51 |
| Traffic | 3 | BaselineWindowAverage | 80 | -2.7153 / 2.5152 | 0 / 8 | -0.434 to 2.212 |
| Traffic | 6 | BaselineWindowAverage | 80 | -2.3564 / 2.5407 | 1 / 6 | -0.288 to 1.99 |

- **The ratio is better than the additive form.** The additive form loses 0.8 points of coverage at 80% and 0.9 at 95%
  on average, and up to 5.4 points at 95% (Traffic, 6 windows), with a WIS higher by 0.4% on average and up to 2.4%.
  Paired over series, its WIS is higher beyond the bootstrap noise for 20 of the 63 dataset × model pairs and lower
  for 7 (by 1.7% at most, SeasonalNaive on EPF and Electricity; under 0.4% for the others). Residual tails grow with
  the horizon roughly in proportion, so a series that is twice as wide as its pool is twice as wide at every step;
  adding the difference instead gives the wide series too little width at the late steps and the narrow ones too much.
  CQR scores, on the other hand, are corrections of bands that already have the step profile, and sit near zero, where
  a ratio is ill-defined.
- **The pooled tails are never near zero**: |all| is at least 0.1 × the spread for every model and level, so the floor
  never applies. The 1e-9 guard was not reached either.
- **The ratio does go negative**: on 7 of the 126 model and level combinations, a few steps of the pool's upper (and
  twice lower) tail have the other sign than its tail over all steps, which inverts the series' profile at those steps
  (WindowAverage on Electricity and Traffic, CrostonSBA on Online Retail). Clipping the ratio at 0 changes the
  intervals of those models only: coverage by 0.4 points at most (upward), WIS by 0.24% at most (higher beyond the
  noise for 3 pairs: WindowAverage on Traffic at 3 and 6 windows, CrostonSBA on Online Retail at 3).
- **Decision**: keep the ratio, floor its denominator at 0.1 × the pool's spread with its sign and clip it at 0, as a
  guard that costs nothing measurable here, and document why the conformal and CQR profiles differ
  (`conformal.step_ratio`). With small pools the guard does apply: on the 30-series M5 sample of the golden tests,
  pooled per ABC × XYZ or Syntetos-Boylan class with `min_scores_per_group: 1`, it changes a few series of 40 of the
  notebook's variants, raising coverage by 0.1 to 0.2 points and lowering MSIS by up to 0.8%. The golden tests put the
  notebook's form back to check the rest of the fit against the notebook.

## Scale floor: a smooth floor on each series' scale

Each series' scores are divided by its scale σ, the seasonal-naive MAE of its history. A series whose history is
nearly constant has a tiny σ next to its backtest errors, so huge scores; a few of them (3% of a pool, beyond the 2.5%
tail at 95%) set the pool's conformal tail, and widen every other series' intervals (`test_numerical_edge_cases.py`:
about 1,500 times). A threshold on σ would be discontinuous; `coverage.scale_floor` (ε) floors it smoothly:
σ = √(MAE² + (ε × level)²), where the level is the series' mean |y| over the same history. It changes σ by 0.5% where
the MAE is 10 times ε × level, and bounds a near-zero σ at ε × level. It also replaces the rule for an exactly zero MAE
(σ was the level), so σ is continuous; an all-zero history still takes the median scale.

`pi_calibration_coverage.py` calibrates the default with ε = 0.01, 0.03 and 0.05 (`floor_0p01`, `floor_0p03`,
`floor_0p05`) on the pooling study's tables, and scores them on the same held-out horizon with the paired bootstrap
against the default. Run 1046706684486682, seed 7, 3 and 6 windows, with `reuse=true` (EPF prices at 6 windows reran as
626848860522046: the dataset's server returned HTTP 500).

**MAE / level of the series (quantiles) and share of series whose scale each ε changes by 5% or more**

| Dataset | Windows | 1% | 5% | median | ε 0.01 | ε 0.03 | ε 0.05 |
|---|---|---|---|---|---|---|---|
| M5 | 3 | 0.48 | 0.695 | 1.37 | 0% | 0% | 0% |
| M5 | 6 | 0.509 | 0.701 | 1.37 | 0% | 0% | 0% |
| Car Parts | 3 | 0.667 | 0.977 | 2 | 0% | 0% | 0% |
| Hospital | 3 | 0.0376 | 0.0702 | 0.26 | 0% | 9% | 22% |
| Hospital | 6 | 0.0433 | 0.0646 | 0.229 | 0% | 11% | 28% |
| Web Traffic | 3 | 0.1 | 0.154 | 0.527 | 0% | 0% | 5% |
| Web Traffic | 6 | 0.0975 | 0.146 | 0.509 | 0% | 1% | 5% |
| London smart meters | 3 | 0.0733 | 0.109 | 0.245 | 0% | 2% | 14% |
| London smart meters | 6 | 0.0674 | 0.108 | 0.243 | 0% | 2% | 15% |
| Electricity | 3 | 0.0294 | 0.0624 | 0.103 | 1% | 36% | 81% |
| Electricity | 6 | 0.0296 | 0.0394 | 0.0766 | 1% | 59% | 86% |
| Online Retail | 3 | 0.888 | 1.06 | 1.54 | 0% | 0% | 0% |
| Online Retail | 6 | 0.908 | 1.06 | 1.57 | 0% | 0% | 0% |
| TourismLarge | 3 | 0.169 | 0.248 | 0.842 | 0% | 0% | 0% |
| TourismLarge | 6 | 0.173 | 0.251 | 0.851 | 0% | 0% | 0% |
| M4 monthly | 3 | 0.00451 | 0.00884 | 0.0599 | 30% | 62% | 78% |
| M4 monthly | 6 | 0.00571 | 0.01 | 0.0691 | 26% | 58% | 73% |
| Traffic | 3 | 0.123 | 0.159 | 0.277 | 0% | 0% | 3% |
| Traffic | 6 | 0.122 | 0.157 | 0.278 | 0% | 0% | 3% |
| EPF prices | 3 | 0.0916 | 0.111 | 0.232 | 0% | 1% | 19% |
| EPF prices | 6 | 0.093 | 0.112 | 0.225 | 0% | 1% | 18% |

**Coverage 80 / 95 (mean over the 3 models) and WIS relative to the default (mean over models)**

| Dataset | Windows | default | ε 0.01 | ε 0.03 | ε 0.05 |
|---|---|---|---|---|---|
| M5 | 3 | 0.795 / 0.950 | 0.795 / 0.949 (+0.00%) | 0.795 / 0.950 (+0.00%) | 0.795 / 0.949 (+0.00%) |
| M5 | 6 | 0.791 / 0.947 | 0.791 / 0.947 (+0.00%) | 0.791 / 0.947 (+0.00%) | 0.791 / 0.947 (+0.01%) |
| Car Parts | 3 | 0.843 / 0.960 | 0.843 / 0.960 (+0.07%) | 0.843 / 0.960 (+0.06%) | 0.843 / 0.960 (+0.05%) |
| Hospital | 3 | 0.799 / 0.948 | 0.799 / 0.948 (-0.02%) | 0.799 / 0.948 (-0.10%) | 0.800 / 0.947 (-0.15%) |
| Hospital | 6 | 0.826 / 0.959 | 0.826 / 0.959 (-0.02%) | 0.826 / 0.959 (-0.08%) | 0.826 / 0.959 (-0.11%) |
| Web Traffic | 3 | 0.809 / 0.939 | 0.809 / 0.939 (+0.00%) | 0.808 / 0.939 (+0.02%) | 0.809 / 0.939 (+0.03%) |
| Web Traffic | 6 | 0.827 / 0.949 | 0.827 / 0.949 (+0.00%) | 0.827 / 0.949 (+0.01%) | 0.827 / 0.950 (+0.03%) |
| London smart meters | 3 | 0.847 / 0.963 | 0.847 / 0.963 (-0.01%) | 0.847 / 0.963 (+0.00%) | 0.847 / 0.963 (+0.01%) |
| London smart meters | 6 | 0.822 / 0.956 | 0.821 / 0.955 (+0.00%) | 0.821 / 0.956 (-0.00%) | 0.821 / 0.956 (-0.01%) |
| Electricity | 3 | 0.711 / 0.857 | 0.711 / 0.857 (+0.01%) | 0.711 / 0.857 (+0.02%) | 0.711 / 0.856 (+0.03%) |
| Electricity | 6 | 0.848 / 0.968 | 0.848 / 0.967 (-0.05%) | 0.848 / 0.967 (-0.29%) | 0.849 / 0.966 (-0.59%) |
| Online Retail | 3 | 0.838 / 0.953 | 0.838 / 0.953 (+0.01%) | 0.838 / 0.953 (+0.01%) | 0.838 / 0.953 (+0.01%) |
| Online Retail | 6 | 0.830 / 0.948 | 0.830 / 0.948 (-0.00%) | 0.830 / 0.948 (+0.00%) | 0.830 / 0.948 (+0.00%) |
| TourismLarge | 3 | 0.796 / 0.944 | 0.796 / 0.944 (+0.00%) | 0.796 / 0.944 (+0.00%) | 0.796 / 0.944 (+0.01%) |
| TourismLarge | 6 | 0.786 / 0.943 | 0.786 / 0.943 (+0.00%) | 0.785 / 0.943 (+0.00%) | 0.785 / 0.943 (+0.00%) |
| M4 monthly | 3 | 0.771 / 0.936 | 0.770 / 0.936 (-0.96%) | 0.774 / 0.938 (-1.45%) | 0.779 / 0.938 (-0.90%) |
| M4 monthly | 6 | 0.774 / 0.939 | 0.772 / 0.937 (-0.65%) | 0.776 / 0.939 (-1.07%) | 0.780 / 0.939 (-0.65%) |
| Traffic | 3 | 0.787 / 0.911 | 0.788 / 0.911 (+0.06%) | 0.788 / 0.911 (+0.06%) | 0.788 / 0.911 (+0.04%) |
| Traffic | 6 | 0.824 / 0.933 | 0.824 / 0.933 (+0.08%) | 0.824 / 0.933 (+0.09%) | 0.824 / 0.933 (+0.08%) |
| EPF prices | 3 | 0.809 / 0.921 | 0.809 / 0.921 (+0.01%) | 0.809 / 0.921 (+0.05%) | 0.810 / 0.920 (+0.20%) |
| EPF prices | 6 | 0.826 / 0.952 | 0.826 / 0.952 (+0.00%) | 0.826 / 0.952 (+0.06%) | 0.825 / 0.951 (+0.15%) |

- **The floor touches few series outside two datasets.** On M5, Car Parts, Online Retail and Tourism the MAE is at
  least 0.17 × the level for 99% of series, so no ε up to 0.05 changes them. M4 monthly and Electricity have many
  series whose MAE is a few percent of their level: ε = 0.03 changes σ by 5% or more for 36–62% of them.
- **It costs nothing measurable, and helps where it applies.** Mean coverage moves by 0.1 point at most. WIS is lower
  on average for every ε (−0.07%, −0.13%, −0.08%), and lowest on M4 monthly (−1 to −1.5%; WindowAverage −2.9% at ε =
  0.03). Paired over series, over 63 dataset × model pairs: ε = 0.01 is worse beyond the noise for 3 and better for 9;
  ε = 0.03 worse for 14 (by 0.23% at most: Traffic, EPF, Hospital, Web Traffic) and better for 11; ε = 0.05 worse for
  15 (up to 0.42%) and better for 9.
- **On the edge case**, two series of 60 with σ = 1e-4 next to 3: the other series' 95% intervals widen ×1.53 with
  ε = 0.01 and ×1.11 with ε = 0.03, where one such series alone gives ×1.09.
- **Decision**: `coverage.scale_floor` defaults to **0.03**, the smallest value that removes the blow-up; it costs at
  most 0.23% of WIS on smooth datasets and lowers it where series have small scales. 0 restores the former scale.

## Backtest scale floor: each series' scale floored at its backtest MAE

Review: the 0.03 level floor bounds a near-zero scale, but a series whose history is much calmer than its backtest (stuck
at one value, then moving, or constant but for one day) still gets scores of up to about 33, and a few percent of such
series set the pool's tail. On a simulation (1,000 Poisson series with a weekly season, seasonal-naive forecasts, 3
windows, 95%, scored on a hold-out window), 3, 5 and 10% of stuck series widen the other series' intervals ×1.09,
×1.20 and ×2.49 with the 0.03 floor, and the stuck series cover 0.41-0.66. `coverage.backtest_scale_floor` (c) floors
each series' scale at c times its own mean |y − ŷ| over the calibration windows: σ_f = max(σ, c × the backtest MAE of
fold f). Each leave-one-window-out fold leaves its held-out window out of its scale, so those metrics stay honest. The
scale becomes per model; the metrics still divide by the history scale, so that they compare across models.

On the simulation with 5% stuck series, the other series' intervals widen ×0.98 at c = 1, ×1.04 at c = 0.5 and ×1.11
at c = 0.25, and the stuck series cover 0.88, 0.73 and 0.56. `pi_calibration_coverage.py` ran the default with the
0.03 level floor and c = 0.5, 0.75 and 1 (`bt_0p5`, `bt_0p75`, `bt_floor_0p03`; `bt_floor` is c = 1 without the level
floor, within 0.1% of WIS of `bt_floor_0p03` except on M4 monthly, where the level floor lowers WIS by 0.4-0.8% more) on the pooling study's tables, scored on the same held-out horizon with
the paired bootstrap against no floor. Runs 275531985023303 (c = 1) and 1042931350805994 (c = 0.5 and 0.75), seed 7, 3
and 6 windows, with `reuse=true`.

**Coverage 80 / 95 (mean over the 3 models) and WIS relative to no floor (mean over models)**

| Dataset | Windows | no floor | 0.03 level floor | c = 0.5 | c = 0.75 | c = 1 |
|---|---|---|---|---|---|---|
| M5 | 3 | 0.795 / 0.950 | 0.795 / 0.950 (+0.0%) | 0.796 / 0.949 (-2.1%) | 0.797 / 0.947 (-2.5%) | 0.799 / 0.947 (-2.5%) |
| M5 | 6 | 0.791 / 0.947 | 0.791 / 0.947 (+0.0%) | 0.791 / 0.947 (-1.2%) | 0.791 / 0.945 (-1.4%) | 0.790 / 0.944 (-1.4%) |
| Car Parts | 3 | 0.843 / 0.960 | 0.843 / 0.960 (+0.1%) | 0.848 / 0.962 (-2.8%) | 0.865 / 0.962 (-3.4%) | 0.864 / 0.962 (-3.1%) |
| Hospital | 3 | 0.799 / 0.948 | 0.799 / 0.948 (-0.1%) | 0.799 / 0.948 (-0.2%) | 0.799 / 0.948 (-0.8%) | 0.799 / 0.947 (-1.3%) |
| Hospital | 6 | 0.826 / 0.959 | 0.826 / 0.959 (-0.1%) | 0.827 / 0.959 (-0.1%) | 0.826 / 0.958 (-0.5%) | 0.826 / 0.957 (-0.9%) |
| Web Traffic | 3 | 0.809 / 0.939 | 0.808 / 0.939 (+0.0%) | 0.811 / 0.942 (-1.1%) | 0.814 / 0.943 (-1.5%) | 0.816 / 0.943 (-1.6%) |
| Web Traffic | 6 | 0.827 / 0.949 | 0.827 / 0.949 (+0.0%) | 0.835 / 0.952 (-0.8%) | 0.837 / 0.952 (-1.1%) | 0.838 / 0.952 (-1.2%) |
| London smart meters | 3 | 0.847 / 0.963 | 0.847 / 0.963 (+0.0%) | 0.847 / 0.963 (-0.2%) | 0.846 / 0.960 (-0.5%) | 0.844 / 0.958 (-0.4%) |
| London smart meters | 6 | 0.822 / 0.956 | 0.821 / 0.956 (-0.0%) | 0.821 / 0.955 (-0.8%) | 0.822 / 0.954 (-1.2%) | 0.821 / 0.953 (-1.4%) |
| Electricity | 3 | 0.711 / 0.857 | 0.711 / 0.857 (+0.0%) | 0.705 / 0.854 (-0.8%) | 0.705 / 0.857 (-1.3%) | 0.707 / 0.858 (-1.4%) |
| Electricity | 6 | 0.848 / 0.968 | 0.848 / 0.967 (-0.3%) | 0.841 / 0.962 (-1.4%) | 0.840 / 0.959 (-1.6%) | 0.839 / 0.958 (-1.8%) |
| Online Retail | 3 | 0.838 / 0.953 | 0.838 / 0.953 (+0.0%) | 0.840 / 0.952 (-6.1%) | 0.842 / 0.947 (-6.8%) | 0.844 / 0.925 (-7.1%) |
| Online Retail | 6 | 0.830 / 0.948 | 0.830 / 0.948 (+0.0%) | 0.830 / 0.946 (-10.2%) | 0.833 / 0.944 (-11.3%) | 0.833 / 0.925 (-12.0%) |
| TourismLarge | 3 | 0.796 / 0.944 | 0.796 / 0.944 (+0.0%) | 0.796 / 0.943 (-0.8%) | 0.790 / 0.935 (-1.2%) | 0.789 / 0.930 (-1.3%) |
| TourismLarge | 6 | 0.786 / 0.943 | 0.785 / 0.943 (+0.0%) | 0.786 / 0.941 (-0.2%) | 0.783 / 0.938 (-0.5%) | 0.780 / 0.934 (-0.6%) |
| M4 monthly | 3 | 0.771 / 0.936 | 0.774 / 0.938 (-1.4%) | 0.773 / 0.930 (-1.8%) | 0.768 / 0.923 (-1.8%) | 0.761 / 0.917 (-1.7%) |
| M4 monthly | 6 | 0.774 / 0.939 | 0.776 / 0.939 (-1.1%) | 0.775 / 0.934 (-1.6%) | 0.771 / 0.929 (-1.8%) | 0.766 / 0.924 (-1.9%) |
| Traffic | 3 | 0.787 / 0.911 | 0.788 / 0.911 (+0.1%) | 0.779 / 0.905 (-0.3%) | 0.771 / 0.902 (+0.0%) | 0.769 / 0.904 (+0.2%) |
| Traffic | 6 | 0.824 / 0.933 | 0.824 / 0.933 (+0.1%) | 0.817 / 0.929 (+0.0%) | 0.808 / 0.925 (+0.3%) | 0.806 / 0.925 (+0.6%) |
| EPF prices | 3 | 0.809 / 0.921 | 0.809 / 0.921 (+0.0%) | 0.808 / 0.920 (+0.1%) | 0.810 / 0.913 (+0.1%) | 0.804 / 0.912 (-0.1%) |
| EPF prices | 6 | 0.826 / 0.952 | 0.826 / 0.952 (+0.1%) | 0.823 / 0.946 (+0.7%) | 0.813 / 0.936 (+1.4%) | 0.812 / 0.933 (+1.7%) |

- **The full floor (c = 1) binds for many ordinary series**: their backtest MAE is above their history MAE, so their
  scores are divided by their own errors and their intervals narrow. WIS falls 1.9% on average, but 95% coverage falls
  0.8 point on average and up to 2.6 (M4 monthly 0.936 to 0.910, Online Retail 0.953 to 0.925, EPF at 6 windows 0.952
  to 0.932), and the paired WIS is worse beyond the noise for 13 of 63 dataset × model pairs, by up to 5.1%.
- **Half the floor (c = 0.5) keeps most of the gain at a fraction of the cost**: WIS falls 1.5% on average (Online
  Retail −6% and −10%, Car Parts −2.8%, M5 −1 to −2%), 95% coverage falls 0.2 point on average and 0.6 at most, 80%
  coverage 0.8 at most (Traffic). The paired WIS is better for 27 pairs and worse for 10, by 2.0% at most (M5
  SeasonalNaive). c = 0.75 sits between them (−1.8% WIS, −0.45 point of 95% coverage).
- **Decision**: `coverage.backtest_scale_floor` defaults to **0.5**, with the 0.03 level floor kept (it still bounds a
  series whose backtest errors are tiny too). It removes most of the stuck series' effect on the others (×1.04 instead
  of ×1.20 at 5%) and lowers WIS on the study's datasets, at 0.6 point of 95% coverage at most. 0 restores the history
  scale alone.
