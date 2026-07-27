# Sleep-EDF Preprocessing

## 1. Overview
- **Source**: Sleep-EDF Database Expanded v1.0.0 (sleep-cassette: 78 subjects + sleep-telemetry: 22 subjects = 100 subjects, 197 recordings).
- **Task**: 5-class sleep-stage classification (for TS-C3 and baselines).

## 2. Signals / Channels
- Three fixed channels extracted from each PSG recording: `EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal` (all sampled at 100 Hz).
- EMG / respiration / temperature / event-marker channels are excluded.

## 3. Segments & Labels
- Hypnogram annotations are expanded into 30-second **segments** (one segment = one classification sample; "segment" is used instead of the conventional "epoch" to avoid confusion with training epochs).
- Label mapping: W = 0, N1 = 1, N2 = 2, **N3 = 3 (sleep stages 3 & 4 merged)**, REM = 4; segments labeled **M or ? are removed**.
- **Wake trimming**: keep only 30 minutes (60 segments) of Wake before the first and after the last sleep segment.

## 4. Sequence Length (x ∈ R^{500 × 3})
- Each 30-second segment (originally 3000 timesteps at 100 Hz) is converted to **500 timesteps via anti-aliased polyphase resampling** (`scipy.signal.resample_poly`, down = 6).
- This is **not** naive `[::6]` decimation, which would introduce aliasing.

## 5. Categorical Context (5 types)
- `age_group`, `sex`, `study_type`, `night_index`, `study_condition`

## 6. Split
- **Subject-level** 70 / 10 / 20 split, stratified by `(study_type, sex, age_group)`.
- No subject leakage across splits.

## 7. Class Imbalance (natural)
- The imbalance is **inherent to sleep staging and is not artificially imposed**: N2 and Wake dominate while N1 and N3 are rare, and **all three splits share this same natural distribution** (no minority downsampling or long-tail resampling is applied).
- Train counts — Wake 44,640 / N1 16,474 / N2 56,680 / N3 12,335 / REM 22,618 — give a global imbalance ratio (majority / minority count) of ≈ **4.6**, with train / valid / test ratios (4.6 / 5.6 / 4.1) essentially matching.
- The Wake-trimming step (§3) removes only long stretches of pre/post-sleep Wake and is applied to every split equally, so it does not manufacture the imbalance.
