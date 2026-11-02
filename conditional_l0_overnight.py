"""New conditional-face-box L0 experiment queues; offline A4 versus no augmentation."""

from __future__ import annotations

import csv
import json
import os
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

from dataclasses import replace
from types import SimpleNamespace
from dataset import CachedClipDataset, find_file_list, seed_worker
from torch.utils.data import DataLoader
import dataset_a4_conditional_face_box as conditional
from Data_Preprocessing.settings import FULL_CACHE_ROOT
from settings import DEVICE, FS, LEARNING_RATE, OUTPUT_ROOT, Experiment, PURE, UBFC
from trainer import build_model, normalize_prediction, set_reproducible
from loss import HybridLoss

MODE = "NOAUG"

class Criterion:
    def __init__(self, *args):
        self.loss = HybridLoss()
    def components(self, prediction, label, epoch, fs, diff):
        total = self.loss(prediction, label, epoch, fs, diff)
        zero = total.detach() * 0
        return total, zero, zero, zero, zero

LossSuiteCriterion = Criterion
CONCENTRATION_HALF_WIDTH_BPM = 3.0
HARMONIC_BAND_HALF_WIDTH_BPM = 2.0
HARMONIC_RATIOS = ()

def build_loss_variants(overrides):
    return {"L0": SimpleNamespace(code="L0", description="Official HybridLoss: 0.2 Pearson + CE", pearson_weight=0.2, ce_weight=1.0, concentration_weight=0.0, harmonic_weight=0.0)}

def loaders(source, source_name, seed):
    conditional.SEED = seed
    if MODE == "A4":
        return conditional.create_conditional_face_box_a4_loaders(source, source_name)
    train = CachedClipDataset(find_file_list(source, 0.0, 0.8))
    valid = CachedClipDataset(find_file_list(source, 0.8, 1.0))
    def make(ds, shuffle, workers, batch):
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers,
            worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
    return make(train, True, 4, 16), make(valid, False, 2, source.inference_batch_size)


MAX_EPOCHS = 100
MINIMUM_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 10
MINIMUM_IMPROVEMENT = 0.0
SEEDS = (100, 101, 102, 103, 104)




def job_weights(concentration_weight: float, harmonic_weight: float):
    return {
        "pearson": 0.2,
        "ce": 1.0,
        "concentration": float(concentration_weight),
        "harmonic": float(harmonic_weight),
    }


def model_directory(name: str) -> Path:
    return OUTPUT_ROOT / "models" / "conditional_l0_overnight" / name


def best_checkpoint(name: str) -> Path:
    return model_directory(name) / f"{name}_RhythmMamba_Best.pth"


def history_path(name: str) -> Path:
    return model_directory(name) / f"{name}_training_history.csv"


def configuration_path(name: str) -> Path:
    return model_directory(name) / f"{name}_configuration.json"


def completion_path(name: str) -> Path:
    return model_directory(name) / f"{name}_completion.json"


def atomic_model_save(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, suffix=".pth.tmp", delete=False
        ) as handle:
            temporary = handle.name
        torch.save(model.state_dict(), temporary)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def mean_loss_components(prediction, label, criterion, epoch: int):
    sums = [prediction.new_tensor(0.0) for _ in range(5)]
    for item in range(prediction.shape[0]):
        values = criterion.components(
            prediction[item], label[item], epoch, FS, False
        )
        for index, value in enumerate(values):
            sums[index] = sums[index] + value
    count = prediction.shape[0]
    return tuple(value / count for value in sums)


@torch.no_grad()
def validate(model, loader, criterion, epoch: int) -> tuple[float, ...]:
    model.eval()
    sums = [0.0] * 5
    clips = 0
    progress = tqdm(loader, desc=f"Validation epoch {epoch}", ncols=96)
    for batch in progress:
        data = batch[0].float().to(DEVICE)
        label = batch[1].float().to(DEVICE)
        prediction = normalize_prediction(model(data))
        values = mean_loss_components(prediction, label, criterion, epoch)
        if not all(torch.isfinite(value) for value in values):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        count = data.shape[0]
        for index, value in enumerate(values):
            sums[index] += float(value.item()) * count
        clips += count
        progress.set_postfix(total=values[0].item())
    if clips == 0:
        raise RuntimeError("Validation loader is empty")
    return tuple(value / clips for value in sums)


def train_one(
    source: Experiment,
    source_name: str,
    experiment_code: str,
    variant_code: str,
    weight_overrides: dict[str, float],
    seed: int,
) -> Path:
    variants = build_loss_variants(weight_overrides)
    if variant_code not in variants:
        raise ValueError(f"Unknown loss variant: {variant_code}")

    variant = variants[variant_code]
    name = f"{source_name}_{MODE}_L0_SEED{seed}"
    directory = model_directory(name)
    best = best_checkpoint(name)
    completion = completion_path(name)
    if completion.is_file() and best.is_file():
        payload = json.loads(completion.read_text(encoding="utf-8"))
        if payload.get("status") != "PASSED":
            raise RuntimeError(f"Invalid completion marker: {completion}")
        expected = {
            "loss_variant": variant.code,
            "pearson_weight": variant.pearson_weight,
            "ce_weight": variant.ce_weight,
            "concentration_weight": variant.concentration_weight,
            "harmonic_weight": variant.harmonic_weight,
            "seed": seed,
        }
        mismatches = {
            key: (payload.get(key), value)
            for key, value in expected.items()
            if payload.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                f"Completed model configuration mismatch for {name}: {mismatches}"
            )
        print(f"SKIPPING VERIFIED COMPLETED MODEL: {name}")
        print(f"Best checkpoint: {best}")
        return best
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(
            f"Incomplete prior run exists in {directory}. Preserve it for "
            "diagnosis and move/rename the directory before rerunning."
        )

    conditional.TRAIN_WORKERS = 4
    conditional.TEST_WORKERS = 2
    set_reproducible(seed)
    training_loader, validation_loader = loaders(source, source_name, seed)
    model = build_model()
    criterion = LossSuiteCriterion(variant_code, weight_overrides)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        epochs=MAX_EPOCHS,
        steps_per_epoch=len(training_loader),
    )

    configuration = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": name,
        "source_dataset": source_name,
        "cache_root": str(FULL_CACHE_ROOT),
        "training_augmentation_policy": "offline_A4_only" if MODE == "A4" else "none",
        "augmentation": MODE,
        "official_augmentation": False,
        "offline_augmentation": MODE == "A4",
        "offline_probability": 0.5 if MODE == "A4" else 0.0,
        "offline_variant_probability_each": 0.125 if MODE == "A4" else 0.0,
        "offline_variants": list(conditional.TRANSFORMS) if MODE == "A4" else [],
        "online_rgb_gain": False,
        "loss_variant": variant.code,
        "weight_tuning_code": experiment_code,
        "loss_description": variant.description,
        "pearson_weight": variant.pearson_weight,
        "ce_weight": variant.ce_weight,
        "concentration_weight": variant.concentration_weight,
        "harmonic_weight": variant.harmonic_weight,
        "concentration_half_width_bpm": CONCENTRATION_HALF_WIDTH_BPM,
        "harmonic_ratios": list(HARMONIC_RATIOS),
        "harmonic_band_half_width_bpm": HARMONIC_BAND_HALF_WIDTH_BPM,
        "frequency_range_bpm": [45, 149],
        "spectral_engine": "official_sinusoidal_projection",
        "training_split": [source.train_begin, source.train_end],
        "validation_split": [source.test_begin, source.test_end],
        "validation_augmentation": False,
        "training_clips_per_epoch": len(training_loader.dataset),
        "validation_clips": len(validation_loader.dataset),
        "maximum_epochs": MAX_EPOCHS,
        "minimum_epochs_before_early_stopping": MINIMUM_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "checkpoint_rule": "lowest_clean_validation_total_loss",
        "saved_checkpoints": "best_only",
        "seed": seed,
        "learning_rate": LEARNING_RATE,
    }
    atomic_json(configuration_path(name), configuration)

    print("=" * 88)
    print(f"LOSS-SUITE TRAINING: {name}")
    print("=" * 88)
    print(f"Loss                 : {variant.description}")
    print(f"Training clips       : {len(training_loader.dataset)}")
    print(f"Clean validation     : {len(validation_loader.dataset)}")
    print(f"Augmentation         : {MODE}; online augmentation disabled")
    print(f"Maximum epochs       : {MAX_EPOCHS}")
    print(f"Minimum epochs       : {MINIMUM_EPOCHS}")
    print(f"Early-stop patience  : {EARLY_STOPPING_PATIENCE}")

    best_loss = float("inf")
    best_epoch = None
    epochs_without_improvement = 0
    rows: list[dict[str, object]] = []
    started = time.perf_counter()

    for epoch in range(MAX_EPOCHS):
        model.train()
        sums = [0.0] * 5
        clip_count = 0
        selection_counts = {
            "original": 0,
            "jpeg": 0,
            "blur": 0,
            "gamma": 0,
            "contrast": 0,
        }
        progress = tqdm(training_loader, desc=f"{name} epoch {epoch}", ncols=112)
        for batch in progress:
            data = batch[0].float()
            label = batch[1].float()
            kinds = batch[4] if MODE == "A4" else ["original"] * len(data)
            for kind in kinds:
                if kind not in selection_counts:
                    raise RuntimeError(f"Unexpected A4 source kind: {kind}")
                selection_counts[kind] += 1
            data = data.to(DEVICE)
            label = label.to(DEVICE)

            optimizer.zero_grad()
            prediction = normalize_prediction(model(data))
            values = mean_loss_components(prediction, label, criterion, epoch)
            if not all(torch.isfinite(value) for value in values):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            values[0].backward()
            optimizer.step()
            scheduler.step()

            count = data.shape[0]
            for index, value in enumerate(values):
                sums[index] += float(value.item()) * count
            clip_count += count
            progress.set_postfix(total=values[0].item())

        train_values = tuple(value / clip_count for value in sums)
        valid_values = validate(model, validation_loader, criterion, epoch)
        improved = valid_values[0] < best_loss - MINIMUM_IMPROVEMENT
        if improved:
            best_loss = valid_values[0]
            best_epoch = epoch
            epochs_without_improvement = 0
            atomic_model_save(model, best)
        else:
            epochs_without_improvement += 1

        rows.append(
            {
                "epoch": epoch,
                "training_total_loss": f"{train_values[0]:.10f}",
                "unused_component_1_train": f"{train_values[1]:.10f}",
                "training_ce_loss": f"{train_values[2]:.10f}",
                "training_concentration_loss": f"{train_values[3]:.10f}",
                "training_harmonic_loss": f"{train_values[4]:.10f}",
                "validation_total_loss": f"{valid_values[0]:.10f}",
                "unused_component_1_valid": f"{valid_values[1]:.10f}",
                "validation_ce_loss": f"{valid_values[2]:.10f}",
                "validation_concentration_loss": f"{valid_values[3]:.10f}",
                "validation_harmonic_loss": f"{valid_values[4]:.10f}",
                "learning_rate": f"{scheduler.get_last_lr()[0]:.12g}",
                "original_selected": selection_counts["original"],
                "jpeg_selected": selection_counts["jpeg"],
                "blur_selected": selection_counts["blur"],
                "gamma_selected": selection_counts["gamma"],
                "contrast_selected": selection_counts["contrast"],
                "offline_selected": sum(
                    selection_counts[key]
                    for key in ("jpeg", "blur", "gamma", "contrast")
                ),
                "is_best": improved,
                "epochs_without_improvement": epochs_without_improvement,
            }
        )
        atomic_csv(history_path(name), rows)
        print(
            f"Epoch {epoch:03d} | train={train_values[0]:.8f} | "
            f"valid={valid_values[0]:.8f} | "
            f"P/CE/C/H={valid_values[1]:.5f}/{valid_values[2]:.5f}/"
            f"{valid_values[3]:.5f}/{valid_values[4]:.5f} | "
            f"best={improved} | selections={selection_counts}"
        )
        if (
            epoch + 1 >= MINIMUM_EPOCHS
            and epochs_without_improvement >= EARLY_STOPPING_PATIENCE
        ):
            print(
                f"Early stopping: no validation improvement for "
                f"{EARLY_STOPPING_PATIENCE} epochs."
            )
            break

    if best_epoch is None or not best.is_file():
        raise RuntimeError("Training ended without a valid best checkpoint")
    hours = (time.perf_counter() - started) / 3600.0
    payload = {
        **configuration,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "epochs_completed": len(rows),
        "stopped_early": len(rows) < MAX_EPOCHS,
        "best_epoch": best_epoch,
        "best_validation_total_loss": best_loss,
        "best_checkpoint": str(best.resolve()),
        "history": str(history_path(name).resolve()),
        "training_hours": hours,
        "status": "PASSED",
    }
    atomic_json(completion, payload)
    print("=" * 88)
    print(f"{name} TRAINING COMPLETED")
    print("=" * 88)
    print(f"Best epoch      : {best_epoch}")
    print(f"Best valid loss : {best_loss:.8f}")
    print(f"Epochs completed: {len(rows)}")
    print(f"Best checkpoint : {best}")
    print(f"Training history: {history_path(name)}")
    print(f"Training time   : {hours:.2f} hours")
    return best



def experiment(name):
    base = PURE if name == "PURE" else UBFC
    return replace(base, cache_parent=FULL_CACHE_ROOT / name,
        train_begin=0.0, train_end=0.8, test_begin=0.8, test_end=1.0)

def evaluate(source_name, name, checkpoint):
    import eval_protocols as core
    import settings
    core.OUTPUT_ROOT = OUTPUT_ROOT / "evaluation_conditional_l0_overnight"
    core.GENERATE_SIGNAL_PLOTS = False
    core.GENERATE_PSD_DIAGNOSTICS = False
    core.GENERATE_SUMMARY_PLOTS = False
    core.SAVE_SIGNAL_SAMPLE_TABLES = False
    model = core.load_model(checkpoint)
    summaries = []
    for target in ("PURE", "UBFC", "BH", "UBFC_PHYS", "COHFACE", "TOKYOTECH"):
        ex = replace(getattr(settings, target), cache_parent=FULL_CACHE_ROOT / target)
        begin, end = (0.8, 1.0) if target == source_name else (0.0, 1.0)
        manifest = find_file_list(ex, begin, end)
        recordings = core.read_manifest(manifest)
        run = core.EvaluationRun(name=f"{name}/Eval_On_{target}", checkpoint=checkpoint,
            experiment=ex, split_begin=begin, split_end=end,
            description="Clean conditional face-box; held-out source or complete external dataset")
        summary = core.run_protocol(model, run, core.PROTOCOLS["official_mamba"], manifest, recordings)
        summaries.append(summary)
        if summary.get("completion_status") != "PASSED":
            raise RuntimeError(f"Incomplete evaluation on {target}; inspect error tables")
    atomic_json(model_directory(name) / "evaluation_complete.json", {"status":"PASSED", "summaries":summaries})
    del model
    torch.cuda.empty_cache()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=("PURE", "UBFC"))
    args = parser.parse_args()
    from conditional_l0_preflight import check_source
    check_source(args.source)
    failures = []
    global MODE
    for mode in ("NOAUG", "A4"):
        MODE = mode
        for seed in (100, 101, 102, 103, 104):
            name = f"{args.source}_{mode}_L0_SEED{seed}"
            try:
                checkpoint = train_one(experiment(args.source), args.source, "L0", "L0", job_weights(0, 0), seed)
                torch.cuda.empty_cache()
                marker = model_directory(name) / "evaluation_complete.json"
                if not marker.is_file():
                    evaluate(args.source, name, checkpoint)
            except Exception:
                error = traceback.format_exc()
                print(error, flush=True)
                failures.append({"experiment":name, "traceback":error})
                torch.cuda.empty_cache()
    atomic_json(OUTPUT_ROOT / "models" / "conditional_l0_overnight" / f"{args.source}_queue_summary.json",
        {"status":"FAILED" if failures else "PASSED", "failures":failures})
    if failures:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
