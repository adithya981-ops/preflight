# PreFlight — working rules for Claude Code

Read `SPEC.md` for the full design. This file holds the rules that apply to every
change in this repo. When this file and SPEC.md disagree, this file wins, because
it records the scope cuts made after the spec was written.

## What we are building

A pre-training dataset auditor. The user uploads a CSV, names the target column,
and gets findings ranked by the accuracy each one actually costs, measured by
retraining a baseline with that single fix applied.

## Scope for this build (narrower than SPEC.md)

One laptop, 24 hours. Build only:

- **Input:** CSV only. No Parquet, no Excel.
- **Tasks:** binary classification, multiclass, regression.
- **Checks (five):** dominant feature (6.1), duplicate rows (6.4),
  train/test contamination (6.3), class imbalance (6.6), identifier and
  constant columns (6.7, 6.8).
- **Impact engine:** paired 5-fold with the two ranking gates (7.4), single-split
  fallback above 250,000 rows.
- **UI:** Streamlit, upload → report, JSON download, fault-injection button.
- **Tests:** fault injectors and the acceptance suite (13.1, 13.2).

Do **not** build: near-duplicate detection (6.5), near-deterministic mapping
(6.2), missingness pathology (6.9), drift (6.10), target anomalies (6.11),
the semantic LLM layer (section 9), the combined run, or the budget/timeout
machinery. If one of these looks easy, it is still out of scope — ask first.

## The rule that cannot be broken

No hardcoded or predefined output. See SPEC.md section 2. In practice:

- Never branch on a filename, a file hash, or a column name in the statistical
  layer. A column called `leak_flag` and a column called `x7` are treated identically.
- Never cache or replay a result. No demo mode. Demo datasets go through the
  same code path as a judge's upload.
- Never write a number into the UI as a placeholder or an example.
- A finding exists only because a detector emitted it from a computation.
- A check that cannot run returns `Skipped` with a machine-readable reason.
  It never returns a plausible-looking number.
- Every finding carries a provenance record naming the function that produced it.

## Engineering conventions

- Python 3.12, all work inside `.venv`.
- One split authority: `splitting.py`. Nothing else may call `train_test_split`
  or `StratifiedKFold`. Seed is 42 everywhere.
- One modelling path: `modeling.py`. The reference and every variant call the
  same preprocessing and the same model constructor, so a delta is attributable
  to the fix alone.
- Checks are registered by decorator. `impact.py` iterates the registry and
  knows nothing about any individual check.
- Type hints on every public function. Dataclasses for `Finding`, `Fix`,
  `Skipped` and `AuditContext`.
- A pytest file per check, each using an injected fault with known ground truth.

## How to work in this repo

- Build one phase at a time. Do not scaffold ahead.
- After each phase, run the tests and show the output before moving on.
- If SPEC.md is ambiguous, ask rather than guessing.
- Do not add dependencies beyond `requirements.txt` without asking.
