# Full original evaluation outputs for two selected checkpoints

## Install and run

Activate mamba_hunting and enter Mamba_Hunt. Save the archive there and run:

```bash
tar -xzf Hunting_Mamba_Selected_Full_Evaluation.tar.gz
bash start_selected_conditional_l0_full.sh
```

This adds a new evaluator and launcher. It does not overwrite eval_protocols.py, settings, your two original presentation tools, or any existing evaluation. The new evaluator imports the existing eval_protocols functions directly. No training runs.

GPU 0: PURE_A4_L0_SEED101_RhythmMamba_Best.pth.
GPU 1: UBFC_A4_L0_SEED103_RhythmMamba_Best.pth.

Each checkpoint runs Official, Old, PRISM on PURE, UBFC, BH, UBFC_PHYS, COHFACE and TOKYOTECH: 36 evaluations total, 18 per GPU. Uses only the new clean conditional-face-box caches. Source dataset uses the held-out 0.8–1.0 split; external datasets use 0.0–1.0. No extra subject exclusions. No augmentation at evaluation.

## Monitoring

The launcher prints a timestamped supervisor log. Use the printed `tail -f ...` command to watch it. After preflight, it prints timestamped PURE and UBFC log paths. List them with:

```bash
ls -t logs/conditional_l0_selected_full/*.log
```

For a quick check of all recent output:

```bash
tail -n 15 logs/conditional_l0_selected_full/*.log
```

Workers log `VERIFIED PURE: .../18` and `VERIFIED UBFC: .../18`. Ctrl+C while watching tail stops only the monitor. Background jobs continue after terminal disconnection. The computer must remain powered on and awake. Runtime depends on full signal CSV and interactive plot generation, which can take appreciable time and disk space.

## Outputs

New output root derives from settings.OUTPUT_ROOT, normally:

results/evaluation_protocols_conditional_l0_selected_full/

For each checkpoint / Eval_On_DATASET / protocol:

- diagnostics: original per-recording PSD diagnostic HTMLs, with window selectors where applicable.
- plots: original recording MAE, HR scatter, error distribution, Bland–Altman and failure-category HTMLs.
- signal_comparisons: original per-recording GT/prediction waveform and spectral comparison HTMLs.
- signal_tables: original per-recording sample-level CSVs for all measurements, with signal values and sample times.
- tables: all original evaluation metric, recording, measurement, failure, peak, metadata-group and error tables.

No measurements/windows are subsampled for these outputs. These are the original evaluator's signal representations and processing. No new alignment or signal transformations are added.

Also restores the original per-checkpoint/target `protocol_comparison` directory containing PROTOCOL_COMPARISON.csv, protocol_comparison.html and INTERPRETATION.txt. Final audit writes the combined all_results_summary.csv and original output guide.

All four original controls are True in the new evaluator's process:
GENERATE_SIGNAL_PLOTS, GENERATE_PSD_DIAGNOSTICS, GENERATE_SUMMARY_PLOTS, SAVE_SIGNAL_SAMPLE_TABLES.
The on-disk eval_protocols.py is unchanged. Plotly JavaScript embedding/CDN behavior also follows the original PLOTLY_JS_MODE setting; internet may be needed to open CDN-based figures.

## Coverage and restart behavior

Preflight verifies both GPUs are visible, the two checkpoint/completion pairs, input/label existence and expected recording counts. Run `unset CUDA_VISIBLE_DEVICES` before launch if the parent shell previously restricted GPU visibility.

For PURE model: 12 PURE validation, 42 UBFC, 105 BH, 60 UBFC_PHYS, 160 COHFACE and 9 TokyoTech recordings.
For UBFC model: 59 PURE, 9 UBFC validation, 105 BH, 60 UBFC_PHYS, 160 COHFACE and 9 TokyoTech recordings.
Across three protocols: 2,370 recording/protocol combinations.

A protocol is complete only after metrics and recording coverage pass AND every expected per-recording diagnostic HTML, signal comparison HTML and nonempty signal CSV exists, together with all five summary plots and all original tables. HTMLs are checked for a closing HTML document; signal CSV headers and sample presence are checked. Completed-output sizes/mtimes are recorded for restart checks; these checks do not certify visual or physiological correctness.

Fresh output root prevents earlier metrics-only results from being skipped as complete. Relaunch the same bash command after interruption: verified full outputs are reused; missing, changed or incomplete outputs rerun the affected checkpoint/target/protocol. Existing earlier evaluation folders are preserved. Locks prevent duplicate queues. Files in this new output root may be rewritten during retries. Keep code and caches unchanged while workers are running.

## Completion and presentation scripts

After both workers pass, a final audit checks all 36 combinations and the protocol comparisons. Check:

```bash
cat results/evaluation_protocols_conditional_l0_selected_full/ALL_PROTOCOLS_COMPLETE.json
```

Expected: status PASSED and verified_evaluations 36.

Then the supervisor automatically runs your unchanged originals:

```bash
python generate_mae_analysis.py
python generate_harmonic_error_tables.py
```

Report generation success creates PRESENTATION_GENERATION_COMPLETE.json in the new root. If report generation alone fails, run those two original commands manually after fixing its reported dependency/environment issue; no inference rerun is needed.

In each presentation HTML, select Run = evaluation_protocols_conditional_l0_selected_full. Both original tools scan multiple experiments and may include older results too. Selecting this run prevents identically named checkpoints from being mixed in the All runs view.

## Validation before delivery

Inspected the uploaded original evaluator, including all four plotting/output branches and the main protocol comparison workflow. Python compilation and shell syntax passed. Mock-inference tests covered all 36 selected-model combinations, all five folders, all 12 protocol comparison folders, full-output restart reuse, missing-file regeneration for each plotting/signal output type, and final audit. Original evaluator and presentation scripts are not included for replacement. Actual GPU inference and visual plot rendering must be verified on the lab machine.
