# Conditional face-box provisional-reset rollback fix

This patch preserves the existing OpenCV Haar detector, largest-width face
selection, 1.5x expansion, 80% coverage threshold, three-frame reset trigger,
and 0.60–1.60 width plausibility range.

The only behavioral addition is a reversible reset:

- A triggered reset becomes provisional.
- The previous trusted box is retained temporarily.
- Two consecutive frames where the previous box is valid and the provisional
  box is invalid schedule a rollback.
- Three unambiguous frames where the provisional box is valid confirm it.
- Multiple detections cannot initiate or confirm a reset, but the unchanged
  largest-width detection may provide evidence that a provisional reset is
  wrong.

After extracting this archive in `Mamba_Hunt`, run:

```bash
python Data_Preprocessing/verify_conditional_face_box_preprocessing.py
python inspect_selected_face_box_videos.py
```

The inspection dictionary is initially configured for `PURE/05-05`. Do not
start preprocessing or A4 generation until its new CSV and video have been
reviewed.
