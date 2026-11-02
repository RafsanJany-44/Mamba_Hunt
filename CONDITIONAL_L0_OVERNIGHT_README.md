# Conditional face-box L0 experiments

Install these three files in the existing Mamba_Hunt root. Existing source, arrays, results and checkpoints are not replaced. Run from the activated mamba_hunting environment:

```bash
bash start_conditional_l0_overnight.sh
```

The launcher first verifies source counts, source subject separation, new cache paths, A4 presence, one sample per loader, evaluation manifests, a CPU L0 gradient and two visible GPUs. Failed preflight prevents launch.

GPU 0: PURE NOAUG seeds 100–104, then PURE A4 seeds 100–104.
GPU 1: UBFC NOAUG seeds 100–104, then UBFC A4 seeds 100–104.
20 models, initialized afresh. Existing completed runs in this new output namespace are reused. Incomplete nonempty model folders stop that job and are preserved; there is no mid-epoch resume. Job failures are logged and later jobs continue. Queue summary JSON lists failures.

Architecture and HybridLoss are imported from the supplied project. AdamW, lr 3e-4 from settings, zero weight decay, OneCycleLR, maximum 100 epochs, minimum 30, patience 10. Batch 16, four training workers, two validation workers. Lowest clean internal validation L0 loss selects the checkpoint. Validation is not an independent test set.

NOAUG disables all training augmentation. A4 samples 50% originals and 12.5% each of four offline variants. Online temporal/flip augmentation is disabled in both groups, so the old online augmentation bug is bypassed, not changed. A4 sampling retains 596 PURE / 378 UBFC training items per epoch. The matched seeds set model initialization, sampling and loader randomness; GPU operations may still be nondeterministic.

After each model, run clean evaluation on all six datasets using only the existing official_mamba protocol. Source dataset: held-out 0.8–1.0 split; external datasets: full 0.0–1.0 split. Partial evaluation is recorded as failure; no recording is deliberately excluded. Decoder/sample issues raise or appear in evaluation error tables. No old/prism protocols in this package.

Training: results/models/conditional_l0_overnight/
Evaluation: results/evaluation_conditional_l0_overnight/
Logs: logs/conditional_l0_overnight/

Use `tail -f logs/conditional_l0_overnight/PURE.log` or UBFC.log to monitor. nohup permits terminal disconnection; the computer must remain powered on and awake. Completion time depends on hardware and is not guaranteed overnight. Relaunch only after both queues have exited; logs are overwritten on relaunch. Per-source locks prevent duplicate queues.

This compares augmentation under the new crops. Isolating the effect of cropping requires an old-crop baseline with the same training protocol.

Local validation: Python compilation, shell syntax, structural checks. Full cache/GPU checks must run on the lab machine; its arrays and CUDA environment are unavailable in the authoring workspace.
