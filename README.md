# PreFlight

PreFlight audits a tabular dataset before you train on it. It looks for problems in the data, then **measures what each one does to a model's score** by applying one fix at a time and retraining. Findings are ranked by the measured change, not by a severity label.

It checks for:

- dominant features: one column that predicts the target almost as well as the whole model
- duplicate rows
- train/test contamination: rows that are held out for scoring but also appear in training
- class imbalance
- identifier columns
- constant columns

It supports CSV files with a binary, multiclass or regression target. Everything runs locally.

## Install

You need Python 3.12.

```
git clone https://github.com/adithya981-ops/preflight.git
cd preflight
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS and Linux. Then install the exact versions we tested:

```
python -m pip install -r requirements.lock.txt
```

The lock file was made on Windows. If it fails on another system, use `requirements.txt` instead.

## Run

```
python -m streamlit run app/streamlit_app.py --server.address localhost
```

Upload a CSV, choose the target column and press **Run**.

To run the tests: `python -m pytest`

## Demo

1. Upload `datasets/demo.csv` and choose **`y`** as the target column. Press **Run**. Nothing is ranked, because this dataset has no costly problem.
2. Leave the fault type on **Leak** and press **Inject**. PreFlight adds a column built from the target, with a random name, position, type and noise level, then audits the data again. The parameters are printed in the log after the run.
3. Press **Re-run**. The same data gives the same deltas.
4. Open **Detected, not distinguishable from noise**. The constant column `source` is there, because removing it changes nothing.
5. Press **Download JSON** for the full report, with the evidence and provenance of every finding.

`demo.csv` is synthetic: 6,000 rows, made by `datasets/make_demo.py`. Inject leaks into a dataset that does not already have one. Fixes are measured one at a time, so two leaks hide each other.

## How a finding is ranked

- Up to 200,000 rows, the model is scored on 5 folds, with and without the fix, on the same held-out rows. Larger datasets use a single split.
- A finding is ranked only if a paired t-test across the folds gives p < 0.05 **and** the score changes by at least 0.005. With a single split, only the second rule applies.
- Everything else that was detected is still shown, in its own section, with its numbers.

A dominant feature may be a perfectly good predictor. PreFlight reports the measurement and asks whether the value is available before prediction time. It cannot answer that for you.

## Acceptance results

We injected 156 known faults, with random parameters, into 9 datasets (5 from scikit-learn, 4 synthetic), and ran this with two seeds.

| | Seed 865108691 | Seed 775477589 |
|---|---|---|
| Fault detected in any section of the report | 100% | 100% |
| Fault ranked first, all faults | 34.0% | 32.1% |
| Fault ranked, among those that change the score by at least 0.005 | 53.7% (44 of 82) | 49.4% (40 of 81) |
| Ranked findings per clean dataset | 0.11 | 0.11 |

Our target was the fault in the top three at least 80% of the time. We did not reach it: the top-three rates are 36.5% and 33.3%.

What to know when reading these numbers:

- Many injected faults cost nothing. Dropping a constant column, for example, never changed the score, so leaving it unranked is correct.
- The first full run, before any changes, ranked the fault first in 9.6% of trials (seed 865108691). The later gain comes from changes to the checks, but also from changes to how contamination is injected and to how merged findings are scored.
- The results files also report a stricter definition of a costly fault, with a ranked rate of 97.4%. It uses the same test as the engine, so it is close to 100% by construction. **Do not read it as accuracy.**

Every number comes from these files, which include each trial:

- `results/acceptance_20261226_094119_865108691.json`
- `results/acceptance_20261226_094119_775477589.json`
- `results/acceptance_20261226_091738_865108691.json` (the first run)

To repeat a run: `python run_acceptance.py --seed 865108691`

## Limits

- Deltas come from one model family, LightGBM. Another model may respond differently.
- The folds share training rows, so the p-values are somewhat optimistic.
- On small datasets, or when the model is already near-perfect, real problems often cannot be told apart from noise.
