# Conditional Face-Box Stable Fallback Recovery

This package integrates the visually audited full-frame fallback-recovery rule
into the conditional face-box production preprocessor.

## Locked behavior

- OpenCV Haar cascade: unchanged.
- Per-frame selection: official largest-width Haar candidate.
- Face-box expansion: unchanged 1.5x rule.
- Startup initialization: unchanged 60-frame trusted-track rule.
- Normal conditional reset: unchanged 80% coverage for three consecutive
  eligible frames.
- Provisional confirmation and rollback: unchanged.

## Integrated fallback recovery

When startup initialization returns `official_full_frame_fallback`:

1. Keep using the full frame.
2. Check the official largest-width Haar candidate on every frame.
3. Permit candidates from single- or multiple-detection frames.
4. Reject candidates narrower than 20% of frame width.
5. Require five consecutive candidates that satisfy both:
   - IoU >= 0.50;
   - width ratio within 0.67--1.50 against the track anchor and previous
     candidate.
6. Use the fifth candidate's unchanged 1.5x expansion from the next frame.
7. If confirmation never succeeds, retain full-frame input.

## Installation

Extract this archive from the `Mamba_Hunt` repository root:

```bash
tar -xzf RhythmMamba_ConditionalFaceBox_Production_Integration.tar.gz
```

## Required verification

Run before creating any preprocessing cache:

```bash
python Data_Preprocessing/verify_conditional_face_box_preprocessing.py
```

The final output must be:

```text
CONDITIONAL FACE-BOX PREPROCESSING VERIFICATION: PASSED
```

Do not run full preprocessing until this verification passes in the
`mamba_hunting` environment.
