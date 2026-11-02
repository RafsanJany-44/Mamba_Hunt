# Full-frame fallback recovery audit

This audit runs the exact conditional face-box cropper across every frame of
the recordings marked `official_full_frame_fallback` by the latest startup
screening run.

Run from the `Mamba_Hunt` repository root:

```bash
python audit_full_frame_fallback_recovery.py 2>&1 \
  | tee results/logs/full_frame_fallback_recovery_audit.log
```

Outputs are written to a new timestamped directory under:

```text
results/face_box_recovery_audit/
```

Interpretation:

- `PASS`: recovery is applied before frame 160.
- `REVIEW`: recovery occurs, but it is applied at or after frame 160.
- `FAIL`: no recovery occurs during the complete recording.

The contact sheets must be checked visually before cache generation. The
yellow box is the single Haar detection that triggered recovery. The green box
is the 1.5x crop that begins on the following frame.

The audit does not write preprocessing caches, augmentations, manifests, or
model checkpoints.
