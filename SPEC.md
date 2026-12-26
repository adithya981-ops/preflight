# PreFlight — Full Technical Specification

**Project:** PreFlight — a pre-training dataset auditor
**Event:** SNISTXTRM 2.0, 24-hour IEEE SNIST hackathon, 26–27 Dec 2026
**Domain:** Open Innovation (technical labels: AI/ML, Data Engineering, Developer Tooling)
**Team:** 3 people, 3 laptops, no GPU, no hardware
**Status:** specification for build

---

## 1. One-paragraph definition

PreFlight ingests a tabular dataset, detects data defects that silently damage trained models — dominant features that may not be available before prediction time, train/test contamination, duplicate rows, class imbalance, identifier columns, constant features, pathological missingness, and train/test distribution shift — and then **measures what each defect actually costs** by retraining a baseline model with that single defect repaired. The output is a fix list ranked by measured accuracy change, not by severity labels. Nothing in the report is asserted; everything is computed on the user's own uploaded data.

---

## 2. The non-negotiable engineering contract: no hardcoded or predefined output

This is the central constraint on the build. Every rule below is enforceable and testable.

### 2.1 Prohibited

1. **No dataset-specific code paths.** No branching on filename, file hash, row count signature, or column-name allowlists. A function such as `if "titanic" in filename` fails review.
2. **No precomputed results.** No cached JSON of findings, no pickled report, no "demo mode" that replays a stored run. The demo datasets run through exactly the same code path as a judge's upload.
3. **No fabricated numbers.** Every number displayed must be the return value of a computation performed in that session. No illustrative placeholders, no rounded-up estimates, no numbers written into the UI template.
4. **No hand-written findings.** A finding exists only because a detector emitted it. No seeded list of "common issues" appended to the report.
5. **No column-name semantics in the statistical layer.** The statistical detectors never read column names to decide anything. A column called `target_leak_flag` and a column called `x7` are treated identically. Name-based reasoning is confined to the advisory semantic layer (§9), which is labelled as advisory and excluded from ranking.
6. **No fallback to a stub.** If a detector cannot run — wrong dtype, too few rows, degenerate column — it emits a `skipped` record with the machine reason. It never emits a plausible-looking result.

### 2.2 Required

1. **Provenance on every number.** Each finding carries the function that produced it, the inputs it used, and the raw statistic. The UI can expand any number to its provenance record.
2. **Run receipt.** Every report ends with a receipt: dataset fingerprint (SHA-256 of the raw bytes), rows, columns, split seed, number of baseline retrains executed, wall-clock seconds, library versions. A judge can re-run and get the same receipt.
3. **Determinism.** Same file, same seed, same report. Enforced by a test that runs the pipeline twice and asserts the findings are identical.
4. **Unseen-data test.** The acceptance suite runs the pipeline against datasets that appear nowhere in the source tree, loaded at test time from a directory the code does not enumerate in advance.
5. **Live fault injection.** The UI exposes a "corrupt this dataset" control that injects a randomly parameterised fault — a leaked column built from the target with random noise, a random duplicate fraction, a random imbalance ratio — and reruns the audit. Because the fault's parameters are drawn at run time, a canned response is impossible, and judges can see that.

### 2.3 Honest note on thresholds

Detectors use numeric thresholds to decide which columns are worth testing, for example a single-feature AUC of 0.80 or more. These thresholds are **candidate generation only**. They never set a finding's rank or its reported cost. A false candidate costs one retrain, measures a delta near zero, and falls out of the top findings automatically. State this in the pitch; a judge will ask.

---

## 3. Scope

### 3.1 In scope

- Tabular data: CSV, TSV, Parquet, Excel (first sheet).
- One supervised target column, selected by the user.
- Binary classification, multiclass classification, regression.
- Datasets up to roughly 1,000,000 rows and 500 columns on a laptop.
- Local execution end to end. The only optional network call is the advisory semantic layer.

### 3.2 Out of scope

- Images, free text as the primary modality, time series, graphs.
- Distributed or out-of-core processing.
- Model selection, hyperparameter tuning, feature engineering suggestions beyond the fixes a detector proposes.
- Continuous monitoring of a deployed pipeline. PreFlight runs before training, not after deployment.
- Multi-table joins, and dominant features that only appear once tables are joined.

### 3.3 Anti-goals

- A report so long that the real problem is buried. Default view: five findings.
- Findings nobody would act on, such as every column with mild target correlation.
- An impact number the team cannot reproduce because the split moved between runs.
- Claiming to know whether a dominant feature is available before prediction time. Statistics cannot see that, so the report asks.

---

## 4. Input contract

### 4.1 Upload

- Accepted: `.csv`, `.tsv`, `.parquet`, `.xlsx`.
- Size cap: 200 MB upload. Above that, reject with a clear message and the measured file size.
- Encoding: attempt UTF-8, then latin-1, then fail with the exception text shown.
- Delimiter: sniffed with `csv.Sniffer` on the first 64 KB; if sniffing fails, default to comma and say so in the receipt.

### 4.2 Target selection

- The user picks the target column from a dropdown of actual column names. No guessing from names.
- Task type is inferred from the target's values, not its name:
  - non-numeric dtype, or numeric with ≤ 2 distinct values → binary classification
  - non-numeric, or numeric integer with 3 to 20 distinct values and no fractional part → multiclass
  - otherwise → regression
- The inferred task is displayed with its evidence (distinct count, dtype, fractional check) and the user can override it.

### 4.3 Immediate rejections

| Condition | Response |
|---|---|
| Fewer than 50 rows | Reject: impact measurement is meaningless |
| Fewer than 2 columns besides the target | Reject |
| Target has 1 distinct value | Reject: nothing to predict |
| Target null rate > 50% | Reject, report the measured rate |
| Any class with fewer than 2 members (classification) | Warn, drop those rows from the split, record the drop in the receipt |

---

## 5. Pipeline

Stages run in this fixed order. Each stage writes to a shared `AuditContext`.

1. **Load** — read bytes, compute SHA-256 fingerprint, parse to a DataFrame.
2. **Profile** — per column: dtype, distinct count, null count and rate, memory, and for numeric columns min, max, mean, standard deviation, skew; for categorical columns the top 10 values with frequencies.
3. **Split** — stratified for classification (on the target), random for regression. `test_size=0.25`, seed fixed at 42 and recorded. The split is computed **once per session** and every subsequent operation reuses the exact index arrays. This is what makes impact numbers comparable.
4. **Detect** — run every registered check against the context. Each returns zero or more `Finding` objects, or a `skipped` record.
5. **Baseline** — train the reference model on the unmodified training set, score on the untouched test set. This score is the reference for every delta.
6. **Impact** — for each candidate finding, apply its fix to a copy of the data, retrain with the identical seed and split, score, and record the delta.
7. **Rank** — order findings by absolute delta, descending, keeping only findings that pass both the statistical and the practical gate (§7.4). The rest are shown in their own sections.
8. **Report** — render the ranked list, the evidence, the provenance, and the receipt.

---

## 6. Check catalogue

Each check implements a common interface (§11.2). For each: what it computes, what makes a candidate, what evidence it emits, and the fix the impact engine will apply.

### 6.1 Dominant feature — single-feature predictive power

- **Computes:** for every non-target column, fit a depth-3 decision tree on that column alone using the training split, then score on the test split. Metric: ROC-AUC for binary, macro one-vs-rest AUC for multiclass, R² for regression. Categorical columns are ordinal-encoded for this probe only.
- **Candidate when:** AUC ≥ 0.80, or R² ≥ 0.70. The cutoff is deliberately low, so honest strong predictors are flagged too; the wording rule below exists for them.
- **Evidence:** the single-feature score; the full baseline's score on the same held-out rows and the ratio between the two; the gap to the second-highest column; the full ranked table of all columns' single-feature scores so the user sees the distribution; and the column's top split. Candidates are ordered by the ratio.
- **Fix:** drop the column.
- **Wording:** a dominant feature is either a strong legitimate predictor or a value only known after the outcome, and statistics cannot tell which. The title and reading state what was measured and ask whether the value is available before prediction time. They never assert a cause. Removing a dominant feature usually *lowers* the score; the report says the model was relying on the column, which is valid only if its value is available before prediction time.

### 6.2 Dominant feature — near-deterministic mapping

- **Computes:** for every categorical or low-cardinality column, group by the column and measure the target's purity within each group (weighted mean of the majority-class share, or weighted variance ratio for regression).
- **Candidate when:** weighted purity ≥ 0.98 and the column has fewer groups than 20% of the row count.
- **Evidence:** the three least pure and three most pure groups with their sizes.
- **Fix:** drop the column.

### 6.3 Train/test contamination

- **Computes:** hash every row of the feature matrix (stable string representation, column order fixed). In every fold, intersect the training hashes with the held-out hashes. Under 5-fold every row is held out once, so the whole dataset is covered; under the single split there is one intersection.
- **Candidate when:** any held-out row's hash appears in the training part of the same fold.
- **Evidence:** count and percentage of held-out rows that also appear in training, the count in each fold, and three example row indices.
- **Fix:** in each fold, remove from the training part every row whose features exactly match a held-out row. The split stays locked and no held-out row is touched, so the delta is paired with the same reference as every other fix.

### 6.4 Duplicate rows

- **Computes:** exact duplicates on all columns, and separately duplicates on features only with conflicting targets — the second is a labelling problem, not a redundancy problem.
- **Candidate when:** duplicate fraction > 0, measured, with no threshold.
- **Evidence:** duplicate count, duplicate fraction, the largest duplicate group size, and the count of feature-identical rows with disagreeing targets.
- **Fix:** drop duplicates, keeping the first occurrence.

**Merging with contamination.** When every row in the duplicates finding is also in the contamination finding (§6.3), or the other way round, the two are merged into one finding that names both causes. Its fix applies both row removals together, inside the training part of each fold.

### 6.5 Near-duplicate rows

- **Computes:** numeric columns standardised, categorical columns one-hot encoded and scaled, then a nearest-neighbour query (`sklearn.neighbors.NearestNeighbors`, `n_neighbors=2`). Distance to the nearest other row is collected for all rows.
- **Threshold is derived from the data, not fixed:** the cutoff is the 1st percentile of that distance distribution. Rows below it are near-duplicates.
- **Candidate when:** near-duplicate fraction exceeds the exact-duplicate fraction by a measurable margin.
- **Evidence:** the distance distribution summary and three example pairs.
- **Fix:** drop one member of each near-duplicate pair.
- **Cost control:** if rows > 50,000, run on a random subsample of 50,000 and record the subsample in the receipt.

### 6.6 Class imbalance

- **Computes:** class frequencies; imbalance ratio = smallest class / largest class; the majority-class-only accuracy, which is the score a model gets by always predicting the majority.
- **Candidate when:** imbalance ratio < 0.2, or the baseline model's accuracy is within 2 points of the majority-class-only accuracy — the second condition is measured, and it catches the real failure directly.
- **Evidence:** the class table, the majority-only accuracy, the baseline's per-class recall.
- **Fix:** retrain with `class_weight='balanced'`. The delta is judged on macro-F1, through the fix's `metric` field, because ROC-AUC barely moves under class weighting. Accuracy and ROC-AUC are also shown, because accuracy can fall while the model becomes genuinely more useful.

### 6.7 Identifier columns

- **Computes:** distinct count divided by row count, for every column.
- **Candidate when:** ratio ≥ 0.99 and the column is not the target.
- **Evidence:** the ratio, the dtype, three sample values.
- **Fix:** drop the column.

### 6.8 Constant and near-constant features

- **Computes:** distinct count; frequency share of the most common value; numeric variance.
- **Candidate when:** distinct count ≤ 1, or the top value's share ≥ 0.995.
- **Evidence:** the top value and its share.
- **Fix:** drop the column. Expected delta is near zero; these findings exist to clean the feature set, and the report labels them "no measurable cost" rather than inflating them.

### 6.9 Missingness pathology

- **Computes:** per-column null rate; and, for every column with nulls, the AUC of the null-indicator alone against the target.
- **Candidate when:** null rate > 0.40, or the null-indicator's AUC ≥ 0.70 — the second means the pattern of missingness itself encodes the answer, which is a dominant-feature problem.
- **Evidence:** null rate, null-indicator AUC, and the target's distribution split by null versus present.
- **Fix:** for high null rate, drop the column. For an informative null indicator, the suggested fix is to add an explicit indicator column and impute, and the impact engine measures that variant.

### 6.10 Train/test distribution shift

- **Computes:** per feature, Population Stability Index using 10 quantile bins derived from the training split, and a two-sample Kolmogorov–Smirnov test for numeric columns, chi-squared for categorical. P-values are Bonferroni-corrected by the number of features tested.
- **Candidate when:** PSI > 0.2, or the corrected p-value < 0.05.
- **Evidence:** PSI value, the corrected p-value, the binned distributions for both splits.
- **Honest caveat displayed with the finding:** with a random split, shift means an unlucky split, not a data problem. With a user-supplied split or a time-ordered dataset, it means something real. PreFlight controls the split itself, so this check is informational by default and is excluded from the ranked top five unless the user supplies their own split column.
- **Fix (when a user split column exists):** reshuffle with stratification and measure.

### 6.11 Target distribution anomalies

- **Computes:** for regression, skew, kurtosis, and the share of values at the single most common value (a zero-inflation check). For classification, the ordered class table.
- **Candidate when:** regression target skew magnitude > 2, or a single value holds more than 30% of a continuous target.
- **Evidence:** the distribution summary.
- **Fix:** log1p transform for positive skewed targets; the engine measures R² on the original scale after inverting the transform, never on the transformed scale, because that would be a flattering and dishonest comparison.

---

## 7. Impact engine

The part that distinguishes PreFlight from a checklist. It must be rigorous enough to survive questioning.

### 7.1 Procedure

1. **Lock the split.** Computed once in stage 3, stored as index arrays, reused everywhere. Never recomputed, for any fix.
2. **Reference baseline.** `LightGBMClassifier` or `LightGBMRegressor`, default parameters, `random_state=42`, `n_estimators=200`, `verbosity=-1`. Trained on the training split exactly as uploaded, scored on the test split.
3. **Preprocessing, identical in every run.** Categorical columns cast to pandas `category` dtype and passed to LightGBM natively. Numeric nulls left to LightGBM. No imputation unless the fix under test is an imputation fix. The preprocessing function is one function, called identically for baseline and every variant — this is what makes the deltas attributable to the fix alone.
4. **One fix at a time.** For each candidate, copy the data, apply that fix only, retrain, score. Fixes are never stacked during measurement.
5. **Delta and spread.** `delta = mean(variant_scores) − mean(reference_scores)` across the resampling folds (§7.4), reported with its sign, its spread, and a plain-language reading. Under the single-split fallback there is no spread, and the report says so beside the number.
6. **Combined run.** After ranking, one final run applies the top findings together and reports the combined score. This is reported separately and labelled as a combined result, because deltas do not add.

### 7.2 Metrics by task

| Task | Primary | Also reported |
|---|---|---|
| Binary classification | ROC-AUC | accuracy, macro-F1, per-class recall |
| Multiclass | macro-F1 | accuracy, macro AUC |
| Regression | R² | MAE, RMSE |

Ranking uses the primary metric, unless the fix names its own `metric`. Only the class-imbalance fix does: it is judged on macro-F1. The others are shown so a judge can see that a fix which lowers accuracy may raise macro-F1, which is the honest picture for imbalance fixes.

### 7.3 Budget and degradation

- Hard cap: 12 measured candidates per audit, plus the reference and one combined run. Under 5-fold resampling (§7.4) that is 70 model fits; under the single-split fallback it is 14.
- Candidate ordering for the budget: dominant-feature checks, contamination, duplicates, imbalance, missingness, identifiers, constants. Anything past 12 is reported as detected but unmeasured, explicitly labelled "not measured — budget exhausted". Never silently dropped.
- Columns > 500: the dominant-feature probe runs on all columns but the budget still caps retrains.
- Per-fit timeout of 30 seconds. On timeout, the finding is marked "measurement timed out" with the elapsed time. It is never given an invented number.

### 7.4 Adaptive resampling and the two gates

A single train/test split produces a real number that is nonetheless unreliable. On a few thousand rows, two seeds can disagree by 0.03 AUC. A delta smaller than that disagreement is split luck, not a finding. This section is what makes a reported number defensible rather than merely computed.

**The rule, decided by measured dataset size, not by a user flag:**

| Rows after cleaning | Mode | Folds | Reported |
|---|---|---|---|
| Up to 200,000 | Repeated stratified K-fold | 5 | mean delta, plus the spread across folds |
| Above 200,000 | Single locked split | 1 | delta alone, marked "single split, no spread" |

The mode and the measured row count both go in the receipt. There is no manual override, so no report can be made to look more certain than its data allows.

**Procedure in 5-fold mode.** Generate 5 stratified folds once, seed 42, and store the index arrays. These folds become the split authority for the whole session, exactly as the single split was. For each fold: train the reference on its training part and score on its held-out part; then apply the one fix under test, retrain on that same training part, and score on that same held-out part. Reference and variant always see identical folds, so each fold yields one paired difference.

- `delta` = mean of the 5 paired differences
- `delta_sd` = sample standard deviation of those differences
- `delta_range` = their minimum and maximum, reported too, because 5 points is too few for a standard deviation to carry alone

**Paired folds, not independent runs.** Comparing a variant's mean against a separately computed reference mean adds both runs' variance and wastes the resampling. Pairing within each fold cancels fold-to-fold difficulty and gives a far tighter estimate from the same five fits. This is the single most important implementation detail in the section.

**The two gates.** A finding is ranked only if it passes both.

1. **Statistical:** a two-sided paired t-test on the per-fold differences gives p < 0.05. A finding that fails is labelled `noise`, and the report says: *the change is not consistent enough across folds to tell apart from noise, so we cannot call it real.* A delta of exactly zero in every fold is also `noise`.
2. **Practical:** `abs(delta) >= 0.005` on the metric the fix is judged on (§7.2). A finding that passes the first gate but fails this one is labelled `negligible`, and the report says the change is consistent but too small to matter in practice.

Under the single-split fallback there are no fold differences to test, so only the practical gate applies, and the report says there is no spread.

**Limits of the test, stated plainly.** Five folds give four degrees of freedom, and the folds' training sets overlap, so the differences are not independent and the p-value is somewhat optimistic. It is not corrected for the number of findings. It is a filter for ranking, not proof, which is why the practical gate stands beside it.

Noise and negligible findings are each displayed in their own section, with their numbers intact. They are never deleted — a user may still want to drop a constant column for cleanliness.

**Fix scope.** Every fix declares a scope, and the measurement loop enforces it. No fix ever touches held-out rows.

- `row_removal` (dedupe, contamination) applies to the training part of each fold only. For contamination, training rows whose features match a held-out row are removed (§6.3), and the split stays locked.
- `column` (drop) applies to the training and held-out parts alike.
- `model_param` (class_weight) changes only the model constructor.

**Reference fits.** The reference is trained once per fold and its scores are cached. Every candidate reuses them. The engine asserts that the reference was fit exactly `n_folds` times per audit.

**Determinism and parallelism.** LightGBM runs with `deterministic=True`, `force_row_wise=True`, `num_threads=1`, `random_state=42`. Folds run in parallel through joblib with `n_jobs=-1`. A test runs the same audit twice and asserts identical `fold_deltas`.

**Cost.** Five folds multiply model fits by five. The target is a full audit under 75 seconds in 5-fold mode. 250,000 rows met it by only about 2 seconds, so the cutoff is set at 200,000 to leave a margin. Measured on 26 December 2026 on one of the team's laptops (16 logical CPUs):

| Rows | Full audit, 5-fold |
|---|---|
| 100,000 | 32.0 s |
| 200,000 | 58.0 s |
| 250,000 | 73.2 s and 72.0 s (two runs) |

Each run was a synthetic binary dataset with 50 feature columns that triggered all six registered checks, so 35 model fits. Time grows with the number of columns and findings as well as rows, so a wider dataset or one with more findings can take longer. Re-measure on different hardware.

### 7.5 Stated limitation, included in the pitch

Even with paired 5-fold measurement, these deltas come from one model family on one dataset. They establish direction and approximate magnitude for a gradient-boosted tree; a neural network or a linear model may respond differently. The spread is fold-to-fold variation, not a confidence interval, and five folds is few. Say all of this on stage before a judge says it for you.

---

## 8. Finding schema

Every finding is this object. The UI renders only this; it never reaches into the data itself.

```json
{
  "id": "dominant_feature::payment_received_date",
  "check": "dominant_feature",
  "severity_hint": "high",
  "column": "payment_received_date",
  "title": "Column alone scores AUC 0.991. Is it available before prediction time?",
  "statistic": {"name": "single_feature_auc", "value": 0.991},
  "evidence": {
    "single_feature_auc": 0.991,
    "baseline_auc": 0.984,
    "auc_ratio_to_baseline": 1.007,
    "gap_to_second_highest": 0.182,
    "rank": 1,
    "median_column_score": 0.564
  },
  "proposed_fix": {"kind": "drop_column", "scope": "column", "args": {"column": "payment_received_date"}, "metric": null},
  "measurement": {
    "status": "measured",
    "mode": "kfold_5",
    "reference_score": 0.982,
    "variant_score": 0.761,
    "delta": -0.221,
    "delta_sd": 0.014,
    "delta_range": [-0.238, -0.202],
    "fold_deltas": [-0.238, -0.219, -0.214, -0.202, -0.232],
    "p_value": 4.2e-06,
    "passes_statistical_gate": true,
    "passes_practical_gate": true,
    "metric": "roc_auc",
    "reading": "With only this fix applied, ROC-AUC falls by 0.2210, give or take 0.0143 across 5 folds (paired t-test p = 4.2e-06). The model was relying on this column; that is only valid if its value is available before prediction time.",
    "seconds": 11.8
  },
  "provenance": {
    "function": "checks.dominant_feature.single_feature_probe",
    "inputs": {"rows_train": 7500, "rows_test": 2500, "seed": 42},
    "library_versions": {"lightgbm": "4.5.0", "scikit-learn": "1.5.2"}
  }
}
```

`measurement.status` is one of `measured`, `negligible`, `noise`, `not_measured_budget`, `timed_out`, `skipped`. Only `measured` findings are ranked; `noise` failed the statistical gate, and `negligible` failed only the practical one (§7.4). There is no seventh value and no default-filled number. `mode` is `kfold_5` or `single_split`; under `single_split` the fields `delta_sd`, `delta_range`, `fold_deltas`, `p_value` and `passes_statistical_gate` are absent rather than null, because no spread was measured.

---

## 9. Semantic flagger — advisory only

- **What it does:** sends only the schema — column names, inferred dtypes, three sample values per column, and the target name — to a language model, and asks which columns plausibly become known only after the target event occurs.
- **What it never does:** enter the ranking, produce a delta, or appear in the top-five list.
- **How it is displayed:** a separate panel headed "Flags for human review", each item labelled unverified, each with a one-line reason.
- **Why it is honest:** it fails on anonymised column names, which is most real data. The panel says so.
- **Failure mode:** no network, no API key, or any exception → the panel shows "semantic review unavailable" with the reason. The audit is complete without it.
- **Privacy:** sample values are sent. The UI warns before the first call and requires an explicit opt-in toggle, defaulted off.

---

## 10. Report and interface

### 10.1 Screens

1. **Upload** — file picker, target dropdown, inferred task with evidence and an override, optional semantic toggle, Run button.
2. **Running** — a live stage log: profiling, splitting, running N checks, training reference, measuring fix 3 of 9. Each line carries its elapsed time. Judges see work happening rather than a spinner.
3. **Report** — the ranked top five, then everything else behind an expander.
4. **Receipt** — always visible at the foot.

### 10.2 A finding card

- Title and column name.
- The measured delta, large, with its metric and its plain-language reading.
- The evidence block.
- The proposed fix, with the exact pandas or scikit-learn line that implements it, copyable.
- An expander: full provenance record.

### 10.3 Required UI controls for the demo

- **Inject a fault** — a control that corrupts the uploaded dataset with a randomly parameterised defect and reruns. Parameters are drawn at run time and shown after the run, never before.
- **Download report** — JSON of all findings plus the receipt. The JSON is the same object the UI renders.
- **Re-run** — proves determinism in front of the judges.

### 10.4 Styling

Streamlit defaults, minimal custom CSS. Time spent on appearance is time not spent on the engine, and the engine is what is being judged.

---

## 11. Code structure

### 11.1 Layout

```
preflight/
  __init__.py
  context.py          AuditContext dataclass: raw bytes, df, profile, split indices, task, target
  io_load.py          loading, fingerprinting, encoding and delimiter handling
  profile.py          per-column profiling
  splitting.py        the single split authority; nothing else may split
  registry.py         check registration and discovery
  checks/
    __init__.py
    base.py           Check ABC, Finding and Fix dataclasses
    dominant_feature.py  6.1, 6.2
    contamination.py  6.3
    duplicates.py     6.4, 6.5
    imbalance.py      6.6
    columns.py        6.7, 6.8
    missingness.py    6.9
    drift.py          6.10
    target.py         6.11
  fixes.py            fix kinds and their implementations, one function per kind
  modeling.py         preprocessing, model construction, scoring — one path, used by everything
  impact.py           budget, ordering, measurement loop, combined run
  ranking.py          ordering and the top-five selection
  receipt.py          run receipt assembly
  llm/semantic.py     advisory layer
app/
  streamlit_app.py
  components.py
tests/
  test_determinism.py
  test_injected_faults.py
  test_unseen_datasets.py
  test_no_hardcoding.py
  conftest.py
  injectors.py        synthetic fault generators
datasets/
  (demo CSVs, loaded at runtime, never referenced by name in library code)
```

### 11.2 The Check interface

```python
class Check(ABC):
    name: str
    applies_to: set[str]          # {"binary", "multiclass", "regression"}

    @abstractmethod
    def run(self, ctx: AuditContext) -> list[Finding] | Skipped: ...
```

Registration is by decorator. `impact.py` iterates the registry and knows nothing about any individual check. Adding a check requires touching one file and no others — this is what keeps dataset-specific logic from creeping in.

### 11.3 The Fix interface

```python
@dataclass(frozen=True)
class Fix:
    kind: str                      # "drop_column", "dedupe", "class_weight", ...
    scope: str                     # "row_removal", "column" or "model_param"
    args: dict
    metric: str | None = None      # None means the task's primary metric

def apply_fix(df: pd.DataFrame, y: pd.Series, fix: Fix) -> tuple[pd.DataFrame, pd.Series, dict]
```

Returns the modified data plus a dict of model-construction overrides, which is how `class_weight` is expressed without special-casing it inside the measurement loop.

---

## 12. Dependencies

| Package | Use |
|---|---|
| pandas | data handling |
| numpy | numerics |
| scikit-learn | split, single-feature probes, nearest neighbours, metrics |
| lightgbm | baseline model |
| scipy | KS and chi-squared tests |
| streamlit | interface |
| pyarrow | parquet |
| openpyxl | xlsx |
| pytest | tests |

No deep learning framework. No cloud SDK. The optional semantic layer uses a single HTTP call with `requests`, guarded by a try/except.

Pin versions in `requirements.txt` on hour 1 and do not upgrade anything during the event.

---

## 13. Testing

### 13.1 Synthetic fault injection — the core test harness

`tests/injectors.py` generates faults with randomised parameters. Each injector takes a clean dataset and returns a corrupted one plus the ground truth of what it did.

| Injector | Randomised parameters |
|---|---|
| `inject_leak` | noise level, column position, whether the leak is categorical or numeric |
| `inject_duplicates` | duplicate fraction, which rows |
| `inject_contamination` | how many test rows are copied into train |
| `inject_imbalance` | downsampling ratio of the minority class |
| `inject_id_column` | id format: sequential, uuid-like, hashed |
| `inject_constant` | which column, which value |
| `inject_nulls` | null rate, whether nulls correlate with the target |

### 13.2 Acceptance criteria

- **Detection rate:** over 50 injected faults across at least 5 base datasets, the injected fault appears in the top three findings at least 80% of the time. Measure it and report the number in the pitch, whatever it is.
- **False positive rate:** on clean datasets, fewer than 2 findings pass both gates.
- **The gates work:** on a clean dataset, inject nothing and assert that every finding is labelled `noise` or `negligible`, or is absent. A clean dataset that produces a confident top-five list is a bug, not a feature.
- **Determinism:** two consecutive runs produce byte-identical finding JSON, receipt timings excluded.
- **Unseen data:** `test_unseen_datasets.py` reads every CSV in a directory supplied at test time and asserts the pipeline completes without exception and emits a valid receipt.
- **No hardcoding:** `test_no_hardcoding.py` greps the library tree for dataset names, for literal result values in UI modules, and asserts the demo datasets directory is never imported by anything under `preflight/`.

### 13.3 Performance budget

| Dataset | Target wall clock |
|---|---|
| 10k rows, 20 columns, 5-fold | under 90 seconds |
| 40k rows, 30 columns, 5-fold | under 150 seconds |
| 100k rows, 50 columns, 5-fold | under 90 seconds |
| 500k rows, 100 columns, single split, sampled | under 150 seconds, sampling disclosed |

If the budget is missed, reduce `n_estimators` before reducing the retrain count. Fewer measurements is a worse product than a slightly noisier measurement.

---

## 14. Demo protocol

1. **Rehearsed dataset, 60 seconds.** A public dataset with a known leak. Show the report, point at the ranked delta.
2. **Judge's own CSV, 90 seconds.** They upload anything. Risk: it may be clean and the report may be dull. Mitigation: immediately follow with step 3 on their own data.
3. **Live fault injection, 60 seconds.** Inject a randomly parameterised leak into *their* dataset, rerun, show PreFlight finding a fault nobody in the room knew the parameters of thirty seconds earlier. This is the moment that proves nothing is canned.
4. **Re-run for determinism, 15 seconds.** Same receipt, same findings.
5. **Open the JSON, 15 seconds.** Show provenance on one number.

Have the venue's Wi-Fi assumed broken. Everything above must work offline.

---

## 15. 24-hour plan

Three people. Hours are from the event start.

| Hours | Person 1 — checks | Person 2 — engine | Person 3 — interface and demo |
|---|---|---|---|
| 0–1 | Agree the `Finding` and `Fix` schemas with Person 2, in writing, before anything else | Same meeting, then scaffold the repo, pin requirements | Same meeting, then Streamlit skeleton with fake findings from the schema |
| 1–4 | `dominant_feature.py`, `duplicates.py` | `context.py`, `io_load.py`, `splitting.py`, `modeling.py` | Upload screen, target selection, task inference UI |
| 4–8 | `contamination.py`, `columns.py`, `imbalance.py` | `impact.py` measurement loop, budget, timeouts | Finding card, evidence expander, receipt footer |
| 8–10 | `missingness.py`, `target.py` | Combined run, `ranking.py` | Stage log with live timings |
| 10–12 | `injectors.py` | Integration: first full end-to-end run | Fault-injection control wired to the injectors |
| 12–14 | **Everyone: acceptance suite.** Run the 50-fault evaluation, record the detection rate | | |
| 14–16 | Fix whatever the evaluation exposed | Performance tuning against the budget table | Report JSON download, determinism re-run button |
| 16–18 | `drift.py` if time allows, else skip it cleanly | Semantic layer if time allows, else remove the toggle | Slides |
| 18–20 | Test on three datasets nobody has used yet | Same | Rehearse the demo end to end, twice |
| 20–22 | Freeze the code. Only bug fixes | Freeze | Rehearse again, time it |
| 22–24 | Buffer. Expect to need it | | |

**The hour-1 schema agreement is the single highest-leverage decision.** With it, three people never block each other. Without it, the last six hours become integration.

---

## 16. Pitch structure

1. **The number first.** Of the faults we injected, PreFlight surfaced the real one in the top three *X* percent of the time. Use the measured number.
2. **The problem.** Models fail in production because the data was broken before training. Teams find out months later.
3. **Why existing tools are not enough.** Deepchecks, Great Expectations, ydata-profiling and Cleanlab detect and describe. None of them tells you, on your dataset, which issue is costing you how much. Name them. A judge who knows the field will respect the acknowledgment far more than a claim of novelty.
4. **The mechanism, in one sentence.** We fix one thing, retrain, and measure the difference.
5. **The live proof.** Fault injection on the judge's data.
6. **The statistics, volunteered.** Up to 200,000 rows every delta is a paired 5-fold mean with its spread, and a finding is ranked only if a paired t-test gives p < 0.05 and the change is at least 0.005. Everything else is shown separately as noise or negligible. Then the remaining limitation: one model family, so direction and magnitude rather than a guarantee. Volunteering both closes the obvious attack.
7. **Where it goes.** Repeated splits with confidence intervals, CI integration that fails a pull request when a dataset regresses, support for more than one table.

---

## 17. Prior art, stated plainly

| Tool | What it covers | What it does not |
|---|---|---|
| Deepchecks | Broad suites of data and model validation checks | No per-finding measured accuracy cost on your dataset |
| Great Expectations | Declarative data contracts and validation | Requires you to already know what to assert |
| ydata-profiling / pandas-profiling | Descriptive profiling | Descriptive only, no fix ranking |
| Cleanlab | Label error detection, strong in that niche | Narrower scope than general pre-training defects |
| Arize, WhyLabs, Monte Carlo | Production monitoring and observability | Post-deployment, not pre-training, and not laptop-local |

PreFlight's claim is narrow and specific: ranking data defects by measured accuracy recovered on the user's own dataset, in one local pass. Make exactly that claim and no larger one.

---

## 18. Risks

| Risk | Mitigation |
|---|---|
| Judge's dataset is clean, demo falls flat | Fault injection immediately after |
| LightGBM install fails on a laptop | Pin versions hour 1, test on all three machines hour 1, keep a scikit-learn `HistGradientBoosting` fallback behind the same interface |
| Audit too slow on a large upload | Sampling path tested before the event, disclosure in the receipt |
| Integration collapse in the last hours | Schema frozen at hour 1, first end-to-end run at hour 12, code freeze at hour 20 |
| Accused of being a wrapper around existing checks | The impact engine is the answer, and the prior-art table shows you know the landscape |
| No network for the semantic layer | Optional by design, removed cleanly if unavailable |

---

## 19. Future work, if this continues past the hackathon

- Bootstrap confidence intervals in place of the fold spread, and fold-based resampling above 200,000 rows using subsampled folds.
- A CI mode: `preflight check data.csv --target y --fail-under` that exits non-zero when a dataset regresses, so this runs on every pull request.
- Dominant features across joined tables.
- Model-family sensitivity: run the impact loop with two model families and report where they disagree, which is itself a useful signal.
- A public benchmark of injected faults, published with the detection rates, so the claim is checkable by anyone.
