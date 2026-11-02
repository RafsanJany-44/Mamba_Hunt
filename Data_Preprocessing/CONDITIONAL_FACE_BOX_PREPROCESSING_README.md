# Conditional Face-Box Preprocessing Experiment

This experiment changes only the temporal face-box policy. It preserves the
released RhythmMamba-compatible preprocessing choices already used by
`Mamba_Hunt`:

- OpenCV Haar cascade: `haarcascade_frontalface_default.xml`
- largest-width detection when the initial frame contains multiple detections
- 1.5× face-box expansion
- 128×128 output frames
- 160-frame non-overlapping clips
- existing dataset-specific temporal alignment and standardization

## Locked reset rule

Every frame is checked with the same Haar detector. The active crop is replaced
from the **next frame** only when all of the following hold:

1. exactly one face is detected;
2. its width is 0.60–1.60× the initial detected face width;
3. less than 80% of the detected face lies inside the active crop;
4. this happens for three consecutive frames.

No detection, multiple detections, or an implausible face size retain the active
box and clear the confirmation streak. If the first frame has no face, the
released fallback crop is retained until one unambiguous face is found.

## Safe output locations

The experiment never writes to the previous verified caches:

```text
RhythmMamba_Preprocessed_ConditionalFaceBox_Smoke
RhythmMamba_Preprocessed_ConditionalFaceBox
```

## Step 1 — Verify the implementation

From the `Mamba_Hunt` root:

```bash
conda activate mamba_hunting
python Data_Preprocessing/verify_conditional_face_box_preprocessing.py
```

Continue only if it prints `VERIFICATION: PASSED`.

## Step 2 — Run the six-dataset smoke test

Keep this setting in `Data_Preprocessing/settings.py`:

```python
RUN_MODE = "smoke"
```

Then run:

```bash
python Data_Preprocessing/preprocess_all.py
python Data_Preprocessing/validate_cache.py
```

The smoke run processes one recording from each of PURE, UBFC, BH, UBFC-PHYS,
COHFACE and TokyoTech.

Each dataset output contains:

- compatible `.npy` chunks;
- a complete smoke manifest;
- `recording_metadata.csv`;
- `FACE_BOX_RESET_SUMMARY.csv`.

Do not start the full cache until all six smoke validations pass and the reset
counts have been inspected.

## Step 3 — Run the full cache

After smoke approval, change only:

```python
RUN_MODE = "full"
```

Then rerun:

```bash
python Data_Preprocessing/preprocess_all.py
python Data_Preprocessing/validate_cache.py
```

`OVERWRITE_EXISTING = False` allows an interrupted run to reuse completed
recordings. Do not point either experimental output setting at an old cache.
