# Stable fallback-recovery audit

This is a read-only audit of the proposed five-frame stable recovery rule. It
does not modify preprocessing code or create caches.

From the `Mamba_Hunt` repository root:

```bash
python verify_stable_fallback_recovery.py

mkdir -p results/logs
set -o pipefail

python audit_stable_fallback_recovery.py 2>&1 \
  | tee results/logs/stable_fallback_recovery_audit.log
```

The output is written to a timestamped folder under:

```text
results/face_box_fallback_stability_audit/
```

Do not generate the preprocessing cache based on the numeric PASS count alone.
The generated contact sheets must first be inspected visually.
