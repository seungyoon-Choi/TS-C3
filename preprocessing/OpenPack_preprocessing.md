# OpenPack Preprocessing

## 1. Overview
- **Source**: OpenPack Dataset v1.0.0 (industrial packaging-work activity recognition; wrist-worn ATR IMU with operation annotations).
- **Task**: 10-class work-operation classification. The native OpenPack task is temporal (per-timestep) operation segmentation; we recast it as **variable-length time-series classification** (for TS-C3 and baselines).
- **Scale**: 14,375 samples over 66 context groups.

## 2. Signals / Channels
- Six channels from the **left-wrist sensor only** (`atr02`): `acc_x/y/z`, `gyro_x/y/z`, sampled at **30 Hz**.
- The other three ATR sensors (`atr01`, `atr03`, `atr04`), the quaternion channels, and all vision/IoT streams are excluded.

## 3. Segments & Labels
- Each sample is a **contiguous run of a single operation label** taken directly from the original annotation — **not** a fixed sliding window with a majority label. No sample ever crosses an operation boundary, so every valid timestep in a sample shares one label.
- 10 operation classes are used: Picking, Relocate Item Label, Assemble Box, Insert Items, Close Box, Attach Box Label, Scan Label, Attach Shipping Label, Put on Back Table, Fill out Order.
- Segments labeled `Null` (and any system-error / unknown operation) are **removed**.

## 4. Sequence Length (x ∈ R^{L × 6}, 30 ≤ L ≤ 512)
- Samples keep their **native length and sampling rate** — signals are **not** resampled or time-warped to a fixed length.
- Segments shorter than **30 timesteps (1 s at 30 Hz) are discarded**. Segments longer than **512** are cut into non-overlapping 512-length chunks **within the same operation boundary**; a trailing chunk is kept only if it is ≥ 30.
- For batching, samples are zero-padded to 512 with a **validity mask**; channel-wise z-normalization statistics are computed from **train-split valid timesteps only** and padded positions are excluded everywhere.
- Realized length distribution: min 31, median 300, mean 305, max 512.

## 5. Categorical Context (6 types)
- `scenario`, `subject_age_group`, `sex`, `dominant_hand`, `experience_group`, `item_count_group`
- `subject_id` and `session_id` are **not** used as context (identity / administrative shortcuts); they serve only for splitting and leakage checks.

## 6. Split
- **Actual-subject-level** 70 / 10 / 20 split, so no participant appears in more than one split.
- Five nominal subject-IDs that correspond to the **same physical person** (e.g. `U0202`≡`U0105`) are merged into one `actual_subject_id` before splitting, preventing identity leakage across splits.

## 7. Class Imbalance (artificially imposed)
- OpenPack is turned into a **long-tailed** benchmark: within the **training split only**, the least-frequent operation classes are **downsampled**, while the validation and test splits keep their (near-)balanced natural counts so that **evaluation stays fair**.
- Effect on training: the five tail operations (Close Box, Attach Box Label, Attach Shipping Label, Put on Back Table, Fill out Order) are reduced to roughly 180–285 samples each versus ~1,500–1,850 for the head operations, giving a global train imbalance ratio (majority / minority count) of about **10.15**.
