# Production recovery audit correction

Only the audit script changes. Preprocessing code, settings, and caches are unchanged.

The previous audit rejected recovery with multiple Haar detections. Current production permits the largest candidate after five stable frames. The corrected audit permits that event and cross-checks its frame, detection count, and width against production diagnostics.

The audit imports the production cropper directly. It reads the latest results/face_box_startup_screening/run_*/STARTUP_FACE_BOX_REVIEW_REQUIRED.csv and checks recordings listed as official_full_frame_fallback. It raises an error if a selected recording is no longer a fallback under current production initialization.

PASS means recovery is scheduled before native source frame 160; it is not visual proof of a correct face crop, nor a universal statement about resampled model clip timing. REVIEW means later recovery; FAIL means no recovery. Contact sheets require visual inspection. The audit does not validate every reset or rollback visually.

From Mamba_Hunt, install this script and run:

python audit_full_frame_fallback_recovery.py

Only audit outputs are written under results/face_box_recovery_audit/run_<timestamp>. Keep RUN_MODE=smoke. Do not start full preprocessing based solely on this audit's PASS labels.
