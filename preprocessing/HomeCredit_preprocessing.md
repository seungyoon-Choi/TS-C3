# Home Credit Preprocessing

## 1. Overview
- **Source**: Kaggle **Home Credit Default Risk**. `application_train.csv` (static applicant attributes) + `credit_card_balance.csv` (monthly balance history). 
- **Task**: binary **loan-default** prediction (`TARGET`). Recast as **variable-length univariate time-series classification** with categorical context (for TS-C3 and baselines).

## 2. Signals / Channels
- A **single univariate time series** per applicant: the **monthly credit-card balance `AMT_BALANCE`**, ordered **oldest → most recent** by `MONTHS_BALANCE`.
- Built by inner-joining static and balance tables, so **only applicants with ≥ 1 credit-card record survive** (≈ 307k → 86.9k); cash-loan-only applicants are dropped.
- Deliberately narrow: of the ~122 application columns and the many credit-card fields, only the 8 categoricals below and this one balance series are kept — the same information a fair time-series baseline receives.

## 3. Cohort & Labels
- One sample = **one applicant** (`SK_ID_CURR`). Static rows with any NaN in the kept columns are dropped.
- Label = `TARGET` (1 = payment difficulty / default). Positive rate ≈ **9.4 %** (imbalanced).

## 4. Sequence Length (x ∈ R^{L}, variable, 21 ≤ L ≤ 192)
- Length = the **number of monthly balance records** the applicant has, ranging from **21 to 192**.

## 5. Categorical Context (8 types)
- `NAME_CONTRACT_TYPE`, `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`.
- Each is **label-encoded to integers**; `group_id` is assigned per unique 8-tuple combination (1,857 groups).

## 6. Split
- **Sample-level stratified 80 / 20** (stratified by `TARGET`, `random_state = 42`) → `home_credit_train.csv` / `home_credit_test.csv`.
- Each applicant is a **distinct person** (one `SK_ID_CURR`), so there is **no subject leakage** across splits.
