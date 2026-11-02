# End-to-end conditional face-box L0 reevaluation

## Install and start

Put Hunting_Mamba_All_Protocols_Reevaluation.tar.gz inside the existing Mamba_Hunt folder. Activate mamba_hunting, enter Mamba_Hunt, then run:

```bash
tar -xzf Hunting_Mamba_All_Protocols_Reevaluation.tar.gz
bash start_conditional_l0_reevaluation.sh
```

The package adds two new launcher/evaluator files and this README. It does not replace eval_protocols.py, either presentation generator, settings, training code, caches or checkpoints. Both original presentation generators must be present in Mamba_Hunt. Use the original two files, not the previously supplied presentation_tools_fixed copies.

The start script prints a timestamped supervisor log path. Watch it using the exact path printed:

```bash
tail -f logs/conditional_l0_reevaluation/supervisor_YYYYMMDD_HHMMSS.log
```

After preflight the supervisor log prints the timestamped PURE and UBFC worker log paths. Watch either with tail -f. Ctrl+C stops tail only. The supervisor and workers use nohup/background execution and locks to prevent duplicate work. The machine must remain powered on and awake. Finish time is not guaranteed overnight; overlapping-window Old evaluation can take longer than Official evaluation.

## Scope

GPU 0: all 10 PURE-trained checkpoints (NOAUG and A4, seeds 100–104).
GPU 1: all 10 UBFC-trained checkpoints (NOAUG and A4, seeds 100–104).
Each checkpoint: all six clean datasets and all three existing protocols. Total 360 checkpoint/dataset/protocol combinations. No training is called and no A4 variant is used for evaluation.

Source-dataset evaluation uses clean held-out 0.8–1.0 subjects (PURE 12 recordings, UBFC 9). External evaluation uses the entire clean 0.0–1.0 target dataset (PURE 59, UBFC 42, BH 105, UBFC_PHYS 60, COHFACE 160, TOKYOTECH 9). No recording is deliberately excluded. A recording failure prevents a PASSED protocol and blocks automatic report generation at the end.

Paths derive from the project's current settings.OUTPUT_ROOT and Data_Preprocessing.settings.FULL_CACHE_ROOT, so the existing results symlink is supported. New outputs normally appear at:

results/evaluation_protocols_conditional_l0/

Existing results/evaluation_conditional_l0_overnight/ is preserved. This is a fresh full reevaluation including Official, with restart reuse only for verified results from this new evaluator.

## Protocol definitions

Uses core.PROTOCOLS directly from the existing eval_protocols.py without changing its processing, HR estimation, aggregation or thresholds. The uploaded source defines:

- official_mamba: complete recording inference and official spectral evaluation.
- old: 8-second windows, 1-second stride; nfft=1800 at 30 FPS (1 bpm spacing).
- prism: 10-second non-overlapping windows; nfft=16384.

The preflight log prints the exact protocol definitions from the installed lab version. This is important because an older docstring mentions a different Old FFT size. The executable definitions, not that docstring, determine results.

Generates the original evaluator's measurement/recording/MAE/harmonic/error tables and summary plots. Optional per-recording waveform and PSD HTMLs and signal-sample CSVs are disabled to avoid excessive output; they are not used by the two presentation generators.

## Preflight and completion

The supervisor first checks both visible GPUs, all 20 nonempty checkpoint files and completion metadata, new cache paths, expected recording counts, duplicate clips and input/label existence. CUDA_VISIBLE_DEVICES must not restrict the parent process to one GPU; if necessary run `unset CUDA_VISIBLE_DEVICES` before launch. Worker processes are then independently restricted to GPU 0 or GPU 1.

Completed protocols receive tables/reevaluation_verified.json only after coverage and table consistency checks. Fingerprints bind the checkpoint hash, manifest, cache file size/mtime signatures, protocol settings and relevant source files. After interruption, rerun the same bash command. Verified completed protocols are reused; incomplete or invalid protocols are recomputed. Restart granularity is one checkpoint/target/protocol, not one recording. Only files in the new reevaluation output may be rewritten by retry. Training never restarts.

Per-source summaries contain 180 verified combinations each. Final audit checks all 360 and writes:

results/evaluation_protocols_conditional_l0/ALL_PROTOCOLS_COMPLETE.json

Inspect using:

```bash
cat results/evaluation_protocols_conditional_l0/PURE_reevaluation_summary.json
cat results/evaluation_protocols_conditional_l0/UBFC_reevaluation_summary.json
cat results/evaluation_protocols_conditional_l0/ALL_PROTOCOLS_COMPLETE.json
```

A failed queue is recorded and later jobs continue. Reports are generated automatically only after both queues and the final audit pass. Logs are timestamped, so relaunch does not overwrite earlier logs. Keep code and caches unchanged while either worker is running. A stale final completion file from a previous launch is historical; use the latest supervisor log for the current launch's status.

## Original presentation tools

After all 360 pass, the supervisor runs these exact commands from Mamba_Hunt:

```bash
python generate_mae_analysis.py
python generate_harmonic_error_tables.py
```

The source files are never modified. Successful report generation writes PRESENTATION_GENERATION_COMPLETE.json in the new evaluation root. If only report generation fails, fix its dependency or environment issue and run those two commands manually; no reevaluation is needed.

The original tools scan all their recognized result folders, so total report rows may exceed 360 when older experiments are present. In each HTML, select Run = evaluation_protocols_conditional_l0 before comparing checkpoints/datasets. This avoids the original MAE tool's All runs view conflating identical checkpoint names from the previous Official-only evaluation. All three protocol panels will now have data in the selected run.

Their MAE error bars are recording-level standard errors, not five-seed standard deviations. Each seed remains a separate checkpoint. External results and internal validation rows have different splits; internal validation was used for checkpoint selection and is not an independent test set.

## Validation performed before delivery

Python compilation and shell syntax passed. Coverage/table validator passed on all 120 evaluations in the supplied results archive. Mocked inference exercised all 360 combinations, zero-inference reuse, corrupted-table repair, interrupted-protocol retries and the final audit. Both unchanged original presentation collectors discovered all 360 generated test combinations and all three protocols. Actual CUDA inference and checkpoint loading cannot be executed in this authoring workspace; they must run on the lab machine.
