# Trusted startup face-box size-gate correction

This revision changes only how a trusted startup Haar track is selected.
The OpenCV Haar detector, per-frame largest-width selection, 1.5x crop,
coverage rule, conditional reset, confirmation, and rollback rules are unchanged.

## Evidence-based correction

The complete 435-recording contact-sheet review found three false startup
selections. Their raw Haar widths were 4.7%, 6.3%, and 12.5% of frame width.
The smallest visually correct startup face was 19.5% of frame width.

The revised selector therefore:

1. requires raw startup face width to be at least 15% of frame width;
2. builds stable tracks only from eligible candidates;
3. selects the stable track with the largest median face width, using track
   length as the secondary criterion;
4. uses the frame-zero face only when it passes the same 15% gate;
5. otherwise uses the safe full-frame fallback;
6. marks minimum-length three-frame tracks for manual review.

## Verification order

```bash
tar -xzf RhythmMamba_Trusted_Startup_SizeGate_FIX.tar.gz

python verify_trusted_face_box_initialization.py
python audit_all_startup_face_boxes.py
```

Do not regenerate preprocessing caches or A4 data until the new 435-recording
contact sheets have been visually approved.

