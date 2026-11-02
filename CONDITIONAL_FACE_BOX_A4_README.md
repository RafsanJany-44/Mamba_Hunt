# Conditional Face-Box A4 Data Generation

This experiment preserves the existing A4 definitions but regenerates every
variant using the validated conditional-face-box preprocessing pipeline.

- Source: `RhythmMamba_Preprocessed_ConditionalFaceBox`
- Output: `RhythmMamba_Offline_Augmentation_A4_ConditionalFaceBox`
- Training split: source dataset `0.0–0.8`
- Validation split: clean source dataset `0.8–1.0`
- Four variants per training clip: JPEG, blur, gamma and contrast
- One fixed augmentation parameter across all 160 frames of a clip
- Labels are reused without modification
- Previous fixed-box A4 data and scripts remain unchanged

Run verification first:

```bash
python verify_a4_conditional_face_box_generation.py
```

Then generate PURE and UBFC independently:

```bash
python generate_pure_a4_conditional_face_box.py
python generate_ubfc_a4_conditional_face_box.py
```

The generator re-runs the conditional crop on raw frames and requires its
per-recording face-box statistics to match the validated full cache before it
writes augmented clips.
