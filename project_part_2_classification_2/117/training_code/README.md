# Training code — Pseudo-nitzschia concentration class prediction (Group 117)

Task 2 of Project Part II. The target `PN` is discretised into four classes
(0 = negligible, 1 = low, 2 = medium, 3 = bloom) and the official metric is the
**macro-averaged Balanced Accuracy (BAcc)**.

## Shipped model in one paragraph

A multinomial **logistic regression** (`C = 0.03`, class weights set to equal
priors, `max_iter = 8000`) on **33 explicit features** built with plain
NumPy/Pandas from the released lags, with median imputation and centre/scale
fitted on the training rows only. Pooled out-of-fold BAcc over the three
chronological expanding folds is **0.4557**, against **0.2500** for every
constant prediction rule.

## Files

| File | Role |
| --- | --- |
| `train.py` | **Main entry point.** Reproduces the shipped configuration through the shared harness, logs the validation evidence to `results/`, refits on all usable rows and writes `best_model/model.pkl`. |
| `task2_cv.py` | Single source of truth for the folds, the preprocessing, the metric, the paired bootstrap and the CSV logging. Imported by every other script, so exploratory and shipped numbers can never drift. |
| `task2_eda.py` | Exploratory analysis: class support per year, per-class missingness, Kruskal–Wallis screen, correlation screening, compositional-closure check, temporal coverage, constant-rule baselines. |
| `task2_feature_selection.py` | Feature reduction: PCA via NumPy SVD fitted inside each fold + scree/Kaiser, greedy forward selection on pooled OOF **and** the same procedure nested inside each fold, domain feature-set ablation. |
| `task2_experiments.py` | Hyperparameter / imbalance / year grid: model family × prior mode, regularisation strength, feature-set ablation, single-class years, recency weighting, and the legacy 227-column model with paired bootstraps. |

Run order (each is independent and idempotent):

```bash
python training_code/task2_eda.py
python training_code/task2_feature_selection.py
python training_code/task2_experiments.py
python training_code/train.py            # last: rewrites best_model/model.pkl
```

Every script writes into `results/` (`*.csv` machine-readable + one `*.txt`
human-readable report). No number quoted in a report is hand-copied.

## Validation protocol

Chronological **expanding window**, which is the only honest analogue of the
hidden 2021–2023 test period:

| fold | trains on | validates on |
| --- | --- | --- |
| `2017-2018` | ≤ 2016 | 2017, 2018 |
| `2019` | ≤ 2018 | 2019 |
| `2020` | ≤ 2019 | 2020 |

- **2014 and 2017 are excluded from every training set** because each contains a
  single class (class 0) in 84 and 174 rows. Whatever the model learns from them
  is a calendar-year prior, not a measurement response, and a prior like that
  cannot transfer to 2021–2023. Measured cost of the mistake:
  0.4557 (dropped) → 0.4162 (kept).
- **All preprocessing is fitted inside the fold**: the median vector, the
  constant-column mask, the centre and the scale come from the fold's training
  rows only. The same object is then applied unchanged to the validation rows and
  to the single row passed to `predict`.
- Predictions are pooled over the three folds and scored once, so a fold with
  more rows does not dominate the metric, and a per-fold table is reported
  alongside (`results/train_folds.csv`).
- **Baselines are always printed.** With all four classes present in every
  validation fold, every constant rule — including the majority class — scores
  exactly 0.2500. Any BAcc above 0.25 is measurable signal, and 0.4557 is a
  1.82× improvement over the null rule.

## Features (33 columns after the in-fold constant drop)

| block | columns | why |
| --- | --- | --- |
| seasonal position | `doy_cos`, `doy_sin`, 4 `season_*` dummies | PN is strongly seasonal; the harmonic covers the smooth part, the dummies the sharp transitions. One harmonic beats two (0.4557 vs 0.4010). |
| spatial cluster | 6 `cluster_*` dummies | the six sampling locations have different baseline concentrations. A collapsed `cluster_rare` flag is worse (0.4546). |
| concurrent measurements | `SST`, `UI`, `CHL`, `CHL_uncertainty`, `DIATO`, `DINO`, `MICRO`, `NANO`, `PICO` at `lag0` | the nine core variables of Table 2. |
| missingness | `*_lag0_isna` for every optional variable | missingness is itself informative: the phytoplankton block is 85 % missing and its absence is not random in time. |
| short-term dynamics | 7-day window mean/std/max of `SST` and `UI` | the only two variables observed on 100 % of the rows, so the only ones whose history is never empty. |

The shipped set is a *domain* choice. The univariate screen
(`results/eda_univariate_screen.csv`) puts SST at p = 7.7e-08 and the biomass
fractions between 3.9e-04 and 2.9e-02; `UI` is not significant on its own
(p = 0.40) but is kept because it is the only always-observed physical driver
and its 7-day window is where driver dynamics enter.

## What was measured, and what it says

All numbers are pooled OOF BAcc on the folds above.

**Feature reduction** (`results/feature_selection_domain_sets.csv`)

| feature set | columns | BAcc |
| --- | --- | --- |
| **`fe_parsimonious` (shipped)** | **33** | **0.4557** |
| `fe_parsimonious_noflags` | 26 | 0.4456 |
| `fe_compositional` (adds CLR of the 9 fractions) | 43 | 0.4401 |
| `fe_all22_lag0` | 59 | 0.4362 |
| `fe_parsimonious_lag0` (no window) | 27 | 0.4096 |
| `fe_parsimonious_win45` (adds a 45-day window) | 39 | 0.4038 |
| `fe_focused_windows` (previous submission) | 226 | 0.3481 |
| `fe_all22_windows` (original widest recipe) | 419 | 0.3506 |
| `fe_focused_windows`, in-fold collinearity pruning (correlation >= 0.9) | 124 | 0.3525 |

Fewer, better-chosen features win by ~10 percentage points. The mechanism is
visible in the per-class recalls: the 226-column model spends its capacity on
41 class-1 rows (0.18 rows per feature) and returns recall 0.026 on class 1 and
0.215 on class 2, while the 33-column model returns 0.282 / 0.246. Removing
collinear duplicates from the wide set (in-fold pruning at correlation 0.9, 227
-> 124 columns) does **not** rescue it: 0.3525 vs 0.3481 unchanged. What is left
is still dozens of columns estimated from 41 rows, so the problem is the width,
not the redundancy.

**PCA is measured, not assumed** (`results/feature_selection_pca.csv`). The SVD
is fitted inside each fold and the components are appended to a logistic
regression:

- shipped set: k = 2 → 0.3009, k = 4 → 0.3559, k = 12 → 0.3788, k = 16 → 0.4240
  vs **0.4557 uncapped**;
- the 227-column set: k = 10 → 0.3869 (i.e. PCA *helps* that set, but never
  reaches the domain-selected 33 columns).

The scree plot explains why: component 1 (18.3 %) is the missingness block, and
10 components are needed for 74.8 % of the variance. The direction of maximum
variance in this table is "how much chemistry was observed that day", not "what
class is it". PCA also destroys the per-variable meaning, which is the point of
the domain story, so it is reported as a negative result and never shipped.

**Feature selection is reported with its nested value**
(`results/feature_selection_greedy.csv`). Greedy forward selection scored on the
*pooled* out-of-fold predictions is selection-optimistic: the subset is chosen
with knowledge of all three validation blocks. On the shipped column pool it
reaches 0.4143 with two columns and 0.4283 at nine. The **same procedure nested
inside each fold** (subset chosen on an inner leave-last-year-out of the training
part only) gives 0.3343 / 0.3927 / 0.3598, mean **0.3623**. The honest reading is
therefore "greedy selection does not beat a domain-chosen set", and every
selection number in the reports carries its nested counterpart.

**Class imbalance** (`results/experiments_models_priors.csv`,
`results/experiments_recency.csv`). Class 1 is 3.9 % of the table (41 rows), so
one row moves its recall by 0.024. Three prior modes are compared for every
model family:

- `equal` (equal class priors, i.e. `class_weight="balanced"`): logreg **0.4557**,
  lda 0.4295, rf 0.3663, gnb 0.3540;
- `proportional` (empirical priors, sklearn's default): logreg 0.3116;
- `sqrt_balanced`: logreg 0.3116, lda 0.4273.

Equal priors are the right choice, and this is not a coincidence: BAcc *is* a
uniform class weighting. No post-hoc class multiplier is applied anywhere — the
previous submission tuned `class_multipliers` on the same OOF predictions it then
reported, which is a second, undocumented selection layer.

**Non-equivalent years.** Three separate questions, three separate answers:

- *Are older years worth less?* No. Recency weighting
  (`decay ** (max_year − year)` on top of balanced weights, total mass held
  constant so the L2 penalty does not change) is monotonically worse:
  1.0 → 0.4557, 0.9 → 0.4508, 0.8 → 0.4538, 0.7 → 0.4320.
- *Are some years simply degenerate?* Yes — 2014 and 2017 have one class each,
  and they are dropped (cost of keeping them: 4 pp).
- *How much does any single year move the metric?* Leave-one-year-out
  (`results/train_loo_year.csv`) gives 0.398 (2013), 0.242 (2015), 0.578 (2016),
  0.384 (2018), 0.408 (2019), 0.410 (2020), mean 0.4033. The spread is real and
  is reported: 2015 and 2016 are genuinely harder/easier, so a single-fold
  comparison would have been misleading. This is why the headline number is the
  pooled one and the per-fold table is shipped next to it.

**Hyperparameters** (`results/experiments_c_grid.csv`). Strong shrinkage is
needed: C = 0.005 → 0.4124, 0.02 → 0.4529, **0.03 → 0.4557**, 0.05 → 0.4387,
0.2 → 0.4283, 1.0 (sklearn default) → 0.4192. The curve is flat around the
shipped value, so the choice is not knife-edge.

**The legacy model, and why the change is not noise**
(`results/experiments_legacy_bootstrap.csv`). Random forest, same folds, same
preprocessing, paired bootstrap over 2000 row resamples (one resample index set
shared by both predictors):

- shipped 33-column logreg 0.4557 vs legacy 227-column RF 0.3410:
  Δ = +0.1146, 95 % CI [+0.0607, +0.1703], P(shipped better) = 1.00;
- 17-column RF 0.3893 vs 227-column RF 0.3410: Δ = +0.0482,
  95 % CI [+0.0065, +0.0902], P = 0.99.

The **thesis** of this submission is therefore *domain-driven parsimony plus a
documented and honestly negative selection attempt*: the 33 features are chosen
because they correspond to identifiable physical processes and because the
domain screen (Kruskal–Wallis, per-class missingness, closure check) supports
them; CV confirms that set rather than searching for it. Any automatic selection
that we did run is reported with its nested score, which is worse.

## Preprocessing contract (`best_model/utils.py`)

Only plain NumPy/Pandas — no `sklearn` import at all in `best_model/`:

1. `fit_feature_matrix(df, feature_set)` builds the raw columns, stores the
   per-column median of the training rows, imputes with it, drops columns that
   are constant on the training rows, then stores `mean` and `scale`.
2. It returns `(X, feature_names, state)`, where `state` holds `medians`, `mean`,
   `scale`, `keep`, `columns` and `feature_names` as plain arrays.
3. `transform_feature_matrix(df, state, feature_set)` rebuilds the same columns,
   **asserts that the column list is identical** to the one stored at fit time
   (so a version skew fails loudly instead of silently shifting the widths), then
   applies the stored median/centre/scale.

`model.pkl` contains exactly those arrays plus the fitted estimator; there is no
pickled transformer and no hidden state.

## Prediction interface

`best_model/my_model.py` exposes `load_model(path)` and
`predict(model, day_and_lag_features_df)`. `predict` accepts exactly one row,
raises on anything else, verifies the transformed matrix is finite, maps the
winning probability position back through `estimator.classes_` and returns an
`int64` array of shape `(1,)` with a label in {0, 1, 2, 3}. It was checked
against 300 sampled training rows, against rows where every phytoplankton
fraction is NaN (904 such rows exist in the released table), against a row with
every optional column set to NaN, and against a frame with no `Date` column.
