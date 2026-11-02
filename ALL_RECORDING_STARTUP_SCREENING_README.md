# All-recording startup face-box screening

Run this before regenerating the conditional face-box cache:

```bash
python audit_all_startup_face_boxes.py
```

The script reads the first 60 frames of every recording in PURE, UBFC,
BH-rPPG, UBFC-PHYS, COHFACE, and TokyoTech. It uses the same trusted startup
selection implemented in `audit_conditional_face_box.py`.

It creates:

- `ALL_RECORDINGS_STARTUP_FACE_BOX_SUMMARY.csv`
- `STARTUP_FACE_BOX_REVIEW_REQUIRED.csv`
- dataset contact-sheet JPG files
- one JSON copy of the complete screening report

`REVIEW` does not automatically mean failure. It identifies recordings where
the trusted stable face differs substantially from the original frame-zero
detection, or where stable startup evidence was unavailable. Inspect all
`REVIEW` tiles and scan every contact sheet before approving preprocessing.

The script does not write preprocessing caches or augmentation data.
