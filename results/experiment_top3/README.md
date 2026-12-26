# Experiment: always measure the top 3 columns (rejected)

**The change was not kept.** It finds the `duration` leak in the bank data, but on clean datasets it ranks ten times as many findings as before: 1.11 per dataset, up from 0.11. The limit, set before the run, was 0.3.

## What was tried

- The three columns with the highest single-column scores were always measured, along with every column over the cutoff (AUC 0.80, R2 0.70).
- At most 12 fixes were measured per audit. Checks took turns, so one check could not use the whole budget.

The code is in `change.patch`, which applies to commit `446161d`. The reports name commit `1d4d530`, a local branch that was not pushed.

## Acceptance, 156 trials per seed

The faults and the oracle costs were identical before and after.

| | Seed 865108691 | Seed 775477589 | Rule |
|---|---|---|---|
| Ranked findings per clean dataset | 0.11 -> **1.11** | 0.11 -> **1.11** | under 0.3: **failed** |
| Costly faults ranked (loose) | 53.7% -> 53.7% | 49.4% -> 49.4% | must not fall: passed |
| Harmless fault, nothing at all ranked (loose) | 73.0% -> 40.5% | 76.0% -> 41.3% | |
| Harmless fault itself not ranked (loose) | 82.4% -> 82.4% | 84.0% -> 84.0% | |
| Fault ranked first, all faults | 34.0% -> 27.6% | 32.1% -> 25.6% | |

The extra findings are strong ordinary predictors, such as `bmi` in the diabetes data. Removing one lowers the score, so it passes both gates. The gates measure how much a column matters, not whether something is wrong with it.

## Real-world datasets

| Dataset | Ranked before | Ranked after | Newly ranked |
|---|---|---|---|
| Bank | 1 | 4 | `duration` (ROC-AUC -0.1829, now first), `month` (-0.0263), `poutcome` (-0.0078) |
| Shoppers | 2 | 2 | none; two more columns in noise |
| Students | 0 | 3 | 2nd sem (grade) (macro-F1 +0.0149), 2nd sem (approved) (-0.0134), 1st sem (approved) (-0.0079) |
| Bike | 1 | 1 | none; `casual` is now measured but negligible (R2 -0.0042), `hr` in noise |

## Audit time

Median of five runs each.

| Dataset | Before | After | Model fits |
|---|---|---|---|
| Bank | 0.62 s | 1.34 s | 10 -> 25 |
| Shoppers | 1.53 s | 2.15 s | 20 -> 30 |
| Students | 0.71 s | 2.40 s | 5 -> 20 |
| Bike | 1.23 s | 1.96 s | 15 -> 25 |
| Demo | 0.74 s | 1.65 s | 10 -> 25 |

## What stays true

PreFlight still misses `duration` in the bank data. A column below the cutoff is not measured, and the report does not say so.
