# MIMIC-III Preprocessing

## 1. Overview
- **Source**: MIMIC-III v1.4 critical-care database. Static tables `ICUSTAYS` / `ADMISSIONS` / `PATIENTS`; time-series tables `CHARTEVENTS` + `LABEVENTS`. The `ITEMID` → clinical-variable mapping follows the **Harutyunyan et al. (2019) benchmark** (only benchmark-"ready" ITEMIDs are used).
- **Task**: binary **in-hospital mortality** prediction (`HOSPITAL_EXPIRE_FLAG` → `TARGET`). The native benchmark task is recast as **fixed-length multivariate time-series classification** with categorical context (for TS-C3 and baselines).

## 2. Signals / Channels
- **17 physiological variables** per stay (multivariate): Capillary Refill Rate, Diastolic BP, Systolic BP, Mean BP, FiO2, GCS-Eye, GCS-Motor, GCS-Verbal, GCS-Total, Glucose, Heart Rate, Height, SpO2, Respiratory Rate, Temperature, Weight, pH.
- Each variable is collected from a curated set of chart ITEMIDs; **pH, Glucose, SpO2** additionally pull from `LABEVENTS` (mapped to the ICU stay via `HADM_ID`).
- **Value cleaning**: text → numeric (Capillary Refill words → 0/1; GCS `"4 Spontaneously"` → 4), **unit conversion** (Temperature °F → °C, FiO2 % → fraction), and **outlier removal** using the benchmark's per-variable valid ranges.

## 3. Cohort & Labels
- One sample = **one ICU stay** (`ICUSTAY_ID`).
- Label = `HOSPITAL_EXPIRE_FLAG` (death during the hospital admission). Positive rate ≈ **8.14 %** (imbalanced).
- **Only exclusion — missing categorical data**: the method dynamically adjusts decision boundaries from categorical features, so it requires **complete categorical inputs**; stays with any missing value among the 5 categoricals (`GENDER`, `ADMISSION_TYPE`, `INSURANCE`, `ETHNICITY`, `MARITAL_STATUS`) are dropped. This is the *only* filtering criterion applied.
- **No artificial filtering**: unlike prior work that narrows the cohort to "easier" prediction targets via artificial filters — e.g. a **minimum ICU length-of-stay (> 48 h)** — no such filter is applied. Highly irregular and short trajectories are intentionally kept, which broadens patient diversity and makes the task substantially **harder**. Absolute scores therefore reflect this increased difficulty; every baseline is re-trained and evaluated from scratch on this same cohort, keeping the comparison strictly fair.

## 4. Sequence Length (x ∈ R^{48 × 17}, fixed)
- Only the **first 48 hours** after ICU `INTIME` are used, aggregated into **48 hourly bins**. Within each hour the **last recorded value** is kept.
- Every stay has the **same fixed shape 48 × 17** — no padding or validity mask is needed.

## 5. Categorical Context (5 types)
- `GENDER`, `ADMISSION_TYPE`, `INSURANCE`, `ETHNICITY`, `MARITAL_STATUS`.
- Each is **label-encoded to integers**; `group_id` is assigned per unique 5-tuple combination (1,231 groups).

## 6. Split
- **Sample-level stratified 80 / 20** (stratified by `TARGET`, `random_state = 42`) → `reference.csv` (train) / `target.csv` (test). Downstream models further carve a validation set out of `reference`.
