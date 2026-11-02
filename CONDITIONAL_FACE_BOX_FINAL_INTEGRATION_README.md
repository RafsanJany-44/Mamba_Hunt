# Conditional Face-Box Unambiguous Startup Fix

This package integrates the visually audited trusted-startup rule into the
actual `Data_Preprocessing/common.py` cache-generation path and fixes the
UBFC `vid_1` ambiguity failure. Frames with multiple Haar detections can no
longer form a startup track or supply the frame-zero fallback.

## Locked behavior

- Face detector: unchanged RhythmMamba OpenCV Haar frontal-face cascade.
- Per-frame choice: unchanged largest-width Haar detection.
- Face expansion: unchanged 1.5x integer expansion.
- Startup window: first 60 frames.
- Startup eligibility: exactly one Haar detection in the frame.
- Startup candidate gate: detected width must be at least 15% of frame width.
- Stable-track continuity: IoU >= 0.50 and consecutive width ratio 0.67–1.50.
- Stable-track minimum: 3 consecutive frames.
- Startup choice: longest eligible stable track; median width only breaks ties.
- Startup fallback: plausible frame-zero face, otherwise the true full frame.
- Ongoing reset: the previously verified 80% coverage, 3-consecutive-frame
  confirmation, 0.60–1.60 size gate, provisional confirmation, and rollback.

The startup detector is evaluated once for each of the first 60 frames. Those
detections are cached and reused while preprocessing those frames, so they are
not detected twice.

## Replaced files

- `Data_Preprocessing/common.py`
- `Data_Preprocessing/settings.py`
- `Data_Preprocessing/preprocess_all.py`
- `Data_Preprocessing/verify_conditional_face_box_preprocessing.py`
- `audit_conditional_face_box.py` (wording synchronized with final ranking)

## First step only: extract and verify

Run from the `Mamba_Hunt` root:

```bash
tar --no-same-owner -xzf RhythmMamba_ConditionalFaceBox_UnambiguousStartup_FIX.tar.gz
python Data_Preprocessing/verify_conditional_face_box_preprocessing.py
```

Do not generate a smoke or full cache unless the verifier reports:

```text
CONDITIONAL FACE-BOX PREPROCESSING VERIFICATION: PASSED
```

The verifier is synthetic and does not write dataset caches, augmentation
files, manifests, or model checkpoints.

## After verification

Keep `RUN_MODE = "smoke"` in `Data_Preprocessing/settings.py` and run:

```bash
set -o pipefail
python Data_Preprocessing/preprocess_all.py 2>&1 \
  | tee conditional_face_box_smoke_preprocessing.log
python Data_Preprocessing/validate_cache.py
```

Visually inspect the smoke output before changing to full mode. Do not reuse
the previously deleted conditional-face-box or A4 conditional-face-box caches;
they were generated before this final startup rule was integrated.

