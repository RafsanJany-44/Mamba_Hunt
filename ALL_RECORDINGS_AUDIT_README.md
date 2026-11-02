# All-recording production face-box audit

This adds one new audit script. It does not replace or modify production code, settings, existing audit scripts, or preprocessing caches.

## Run from Mamba_Hunt

```bash
tar -xzf Hunting_Mamba_All_Recordings_Production_Audit.tar.gz
mkdir -p logs
set -o pipefail
python -u audit_all_recordings_production.py 2>&1 | tee logs/all_recordings_production_audit.log
```

All six dataset adapters discover their current inventories before scanning. Every discovered recording is attempted; errors are saved and scanning continues. No subject is deliberately excluded. Coverage is relative to adapter discovery; this does not independently prove that all raw files or expected participants were discovered.

The script imports the current production detector, startup selector, and conditional cropper. The existing audit module supplies only raw frame reading. All decoded frames are scanned sequentially at native source cadence, without waveform alignment or temporal resampling. It does not independently certify model-ready alignment or video decode completeness. OpenCV decoder warnings must be examined in the log; end of stream and decode failure can both terminate a reader.

Outputs go to a new results/all_recordings_production_audit/run_<timestamp> directory:

- SUMMARY.csv: updated after each recording; execution status, production statistics, descriptive detection rates, review flags.
- EVENTS.csv: every recovery/reset/confirmation/rollback event, with the crop used and crop scheduled next.
- Contact sheets per recording: first frame, end of startup window, final decoded frame, and up to eight transition events. NEXT box preview is drawn on the decision frame for inspection; it is not the actual next image. All numerical events remain in EVENTS.csv.
- PROVENANCE.json: transform settings, discovery counts, and hashes of production common/settings, raw reader, and audit script.
- COMPLETION.json: emitted after all attempts; expected, attempted, and execution counts.

COMPLETED is not PASS for face accuracy. Review flags are triage hints, not independent ground truth. No absence-of-flags guarantee is made. Contact sheets are sparse visual samples, not full-video verification; later manual video review may be needed. All recordings remain eligible for the project. A failed recovery retains the existing production fallback behavior.

Do not start full preprocessing solely because the audit finishes. Send the final terminal output and log first, then package the identified result directory for inspection.

Validation performed here: Python syntax compilation and static API comparison with the uploaded production source. OpenCV and the raw datasets are unavailable in this environment, so this new full-video audit has not been executed here. The underlying production verification was run successfully on the lab computer earlier.
