# Reality check on four unseen datasets

Run on 26 December 2026 with the code at commit `68e36b1`, unchanged. All files are from the UCI Machine Learning Repository. The datasets and the expected problems were chosen before the first run.

**Main result: PreFlight missed the best-known leak in these files.** In the bank data, `duration` is the length of the sales call, which is only known after the call. PreFlight did not flag it, did not measure it, and its report says nothing about it. Details are under "What it missed".

| Dataset | File | UCI id | Target | Full report |
|---|---|---|---|---|
| Bank marketing | bank.csv | 222 | y | `bank.json` |
| Online shoppers | online_shoppers_intention.csv | 468 | Revenue | `shoppers.json` |
| Student dropout | data.csv | 697 | Target | `students.json` |
| Bike sharing, hourly | hour.csv | 275 | cnt | `bike.json` |

| Dataset | Rows | Columns | Task | Audit time (two runs) | Ranked | Negligible | Noise |
|---|---|---|---|---|---|---|---|
| Bank | 4,521 | 17 | binary | 0.8 s, 0.6 s | 1 | 0 | 0 |
| Shoppers | 12,330 | 18 | binary | 1.6 s, 1.8 s | 2 | 0 | 1 |
| Students | 4,424 | 37 | multiclass | 0.7 s, 0.7 s | 0 | 0 | 0 |
| Bike | 17,379 | 17 | regression | 1.3 s, 1.2 s | 1 | 0 | 1 |

Columns include the target. Nothing crashed, and both runs of each file gave identical findings.

## Ranked findings

| Dataset | Finding | Change when fixed | p |
|---|---|---|---|
| Bank | class imbalance | macro-F1 +0.0354 | 0.029 |
| Shoppers | dominant feature: PageValues | ROC-AUC -0.1546 | 3.2e-07 |
| Shoppers | class imbalance | macro-F1 +0.0114 | 0.035 |
| Bike | dominant feature: registered | R2 -0.0241 | 8.9e-07 |

## What it missed

Measured afterwards with the same engine, in `not_flagged_columns.json`.

- **Bank, `duration`: a documented leak, not flagged.** Its single-column AUC is 0.784, under the 0.80 cutoff, so it was never measured. Dropping it changes ROC-AUC by -0.1829, more than any finding that was ranked.
- **Bike, `casual`: half of a leak, not flagged.** `cnt` is exactly `casual + registered`. Only `registered` was reported. `casual` has a single-column R2 of 0.574, under the 0.70 cutoff.
- **Bike, the size of the leak is understated.** Dropping `registered` alone changes R2 by -0.0241. Dropping both columns takes R2 from 0.9997 to 0.9632, a change of -0.0365.
- **Students, near misses.** "Curricular units 2nd sem (approved)" has a macro AUC of 0.795, just under the cutoff. Dropping it changes macro-F1 by -0.0134. Whether it matters depends on when the prediction is made.
