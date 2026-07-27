# PTB-XL Preprocessing

## 1. Overview
- **Source**: PTB-XL 12-lead ECG dataset (`ptbxl_database.csv` metadata + `scp_statements.csv` label ontology + `records100` WFDB waveforms at 100 Hz).
- **Task**: **5-class diagnostic superclass** classification — NORM, MI, STTC, CD, HYP (for TS-C3 and baselines).

## 2. Signals / Channels
- **12 standard ECG leads** (I, II, III, aVR, aVL, aVF, V1–V6), each a **10-second** strip at **100 Hz**.
- The 100 Hz records (`records100`, `*_lr` files) are used — **not** the 500 Hz version. Each lead is stored as its own column.

## 3. Segments & Labels
- One sample = **one 10-second ECG record**.
- **Hard single-label**: among a record's SCP codes, the one with the **highest likelihood** is chosen, and its `scp_statements` **`diagnostic_class`** becomes the label. Records whose top code is **Form/Rhythm** (no `diagnostic_class`) or falls **outside the 5 superclasses** are dropped.
- Label map: NORM = 0, MI = 1, STTC = 2, CD = 3, HYP = 4. 
- Records **missing `age`, `site`, or `sex`** are dropped.

## 4. Sequence Length (x ∈ R^{500 × 12}, fixed)
- Native records are **1000 timesteps × 12 leads** (10 s × 100 Hz). Each lead is **resampled from 1000 to 500 timesteps** (downsampled by a factor of 2), giving a fixed **500 × 12** input.
- The resampling to a uniform length of 500 is applied so that fixed-length time-series backbones (e.g. MOMENT) can ingest the records directly.

## 5. Categorical Context (3 types)
- `age_category` (age binned in **5-year units**, `age // 5`), `sex`, `site` (recording site / device).
- `group_id` is assigned per unique `(age_category, sex, site)` combination (458 groups).

## 6. Split
- **Official PTB-XL 10-fold `strat_fold`**: folds **1–8 → train**, fold **9 → valid**, fold **10 → test**. Train+valid are saved together as `ptbxl_train_valid.csv`; test as `ptbxl_test.csv`.
- `strat_fold` is **patient-assigned** in PTB-XL (all recordings of a patient share a fold), so there is **no patient leakage** across splits.
