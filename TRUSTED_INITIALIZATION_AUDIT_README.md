# Trusted face-box initialization audit

This package changes only how the **initial trusted crop** is selected for the
conditional face-box audit. It does not modify preprocessing caches.

The OpenCV Haar cascade, largest-width face selection, 1.5x expansion, 80%
coverage threshold, three-frame reset trigger, size gate, provisional
confirmation, and rollback rules remain unchanged.

## New startup rule

1. Buffer the first 60 frames for offline inspection.
2. Run the same RhythmMamba Haar detector on every buffered frame.
3. Track consecutive candidates with IoU at least 0.50 and width ratio within
   0.67–1.50 relative to the preceding candidate.
4. Require at least three consecutive candidates.
5. Select the most persistent stable track; median width breaks a tie.
6. Use an actual Haar candidate nearest that track's median box.
7. If no stable track exists, preserve the deterministic frame-zero fallback.

This startup look-ahead is an offline preprocessing rule and is not causal.

## Run order

```bash
python verify_trusted_face_box_initialization.py
python inspect_selected_face_box_videos.py
```

The selection dictionary is preconfigured for:

- PURE `05-05` — previous rollback control
- BH `25_2` — nose-only initial box
- UBFC-PHYS `s8_T2` — false lower-frame initial detection

Inspect the generated videos before integrating this rule into full
preprocessing. Do not regenerate the full cache or A4 data at this stage.
