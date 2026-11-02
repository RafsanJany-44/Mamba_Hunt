"""Generate exhaustive A4 variants from the conditional-face-box pipeline.

This module deliberately does not modify or reuse the previous fixed-box A4
cache. PURE and UBFC wrappers call :func:`generate` without command-line
arguments.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from Data_Preprocessing.common import (
    crop_face_resize_with_stats,
    standardized_data,
)
from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import (
    DATASET_SETTINGS,
    DATA_ROOT,
    FULL_CACHE_ROOT,
    TRANSFORM,
    cache_name,
)


SEED = 20260906
SPLIT_BEGIN = 0.0
SPLIT_END = 0.8
OUTPUT_ROOT = DATA_ROOT / "RhythmMamba_Offline_Augmentation_A4_ConditionalFaceBox"

JPEG_QUALITY = (70, 90)
BLUR_SIGMA = (0.3, 0.8)
GAMMA = (0.85, 1.15)
CONTRAST = (0.90, 1.10)
TRANSFORMS = ("jpeg", "blur", "gamma", "contrast")

EXPECTED = {
    "PURE": {"recordings": 47, "clips": 596},
    "UBFC": {"recordings": 33, "clips": 378},
}

FACE_STAT_COLUMNS = (
    "face_box_total_frames",
    "face_box_detected_frames",
    "face_box_missing_detection_frames",
    "face_box_multiple_face_frames",
    "face_box_implausible_size_frames",
    "face_box_reset_count",
    "face_box_confirmed_reset_count",
    "face_box_rollback_count",
    "face_box_initial_recovery_count",
)


def recording_id(path: str | Path) -> str:
    stem = Path(path).stem
    if "_input" not in stem:
        raise ValueError(f"Cannot determine recording ID: {path}")
    return stem.rsplit("_input", 1)[0]


def chunk_id(path: str | Path) -> int:
    return int(Path(path).stem.rsplit("_input", 1)[1])


def source_manifest(dataset: str) -> Path:
    descriptor = cache_name(dataset)
    return (
        FULL_CACHE_ROOT
        / dataset
        / "DataFileLists"
        / f"{descriptor}_{SPLIT_BEGIN}_{SPLIT_END}.csv"
    )


def read_source_inputs(dataset: str) -> tuple[Path, list[str]]:
    manifest = source_manifest(dataset)
    if not manifest.is_file():
        raise FileNotFoundError(f"Conditional-cache manifest is missing: {manifest}")
    with manifest.open("r", newline="", encoding="utf-8") as handle:
        inputs = sorted(row["input_files"] for row in csv.DictReader(handle))
    missing = [path for path in inputs if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Conditional manifest contains {len(missing)} missing inputs; "
            f"first: {missing[0]}"
        )
    expected_parent = (FULL_CACHE_ROOT / dataset).resolve()
    outside = [
        path for path in inputs
        if not Path(path).resolve().is_relative_to(expected_parent)
    ]
    if outside:
        raise RuntimeError(
            "Manifest is not from the conditional-face-box cache; "
            f"first invalid path: {outside[0]}"
        )
    return manifest, inputs


def read_face_audit(dataset: str) -> dict[str, dict[str, str]]:
    path = FULL_CACHE_ROOT / dataset / "FACE_BOX_RESET_SUMMARY.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Conditional face-box audit is missing: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = {
            row["recording_id"]: row
            for row in csv.DictReader(handle)
            if row.get("recording_id")
        }
    if not rows:
        raise RuntimeError(f"Conditional face-box audit is empty: {path}")
    return rows


def stable_parameter(dataset: str, input_path: str, transform: str) -> float:
    key = f"{SEED}|{dataset}|{Path(input_path).name}|{transform}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    if transform == "jpeg":
        return float(rng.randint(*JPEG_QUALITY))
    if transform == "blur":
        return rng.uniform(*BLUR_SIGMA)
    if transform == "gamma":
        return rng.uniform(*GAMMA)
    if transform == "contrast":
        return rng.uniform(*CONTRAST)
    raise ValueError(f"Unknown transform: {transform}")


def jpeg_frame(rgb: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(
        ".jpg",
        bgr,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)],
    )
    if not success:
        raise RuntimeError("OpenCV JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV JPEG decoding failed")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def augment_clip(
    clip: np.ndarray,
    transform: str,
    parameter: float,
) -> np.ndarray:
    """Apply one parameter consistently across all 160 raw RGB frames."""
    clip = np.asarray(np.clip(clip, 0, 255), dtype=np.uint8)
    if transform == "jpeg":
        return np.stack(
            [jpeg_frame(frame, int(round(parameter))) for frame in clip],
            axis=0,
        )
    if transform == "blur":
        return np.stack(
            [
                cv2.GaussianBlur(
                    frame,
                    (0, 0),
                    sigmaX=parameter,
                    sigmaY=parameter,
                )
                for frame in clip
            ],
            axis=0,
        )
    values = clip.astype(np.float32) / 255.0
    if transform == "gamma":
        values = np.power(values, parameter)
    elif transform == "contrast":
        values = (values - 0.5) * parameter + 0.5
    else:
        raise ValueError(f"Unknown transform: {transform}")
    return np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = handle.name
            np.save(handle, array)
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty metadata: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def validate_array(path: Path, original_path: Path) -> None:
    value = np.load(path, mmap_mode="r")
    original = np.load(original_path, mmap_mode="r")
    if value.shape != original.shape:
        raise RuntimeError(
            f"Existing augmented shape {value.shape} != {original.shape}: {path}"
        )
    if value.dtype != np.float32:
        raise RuntimeError(f"Expected float32 augmented cache: {path}")
    if not np.isfinite(value).all():
        raise RuntimeError(f"NaN/Inf found in augmented cache: {path}")


def validate_reproduced_face_stats(
    recording_id_value: str,
    generated_stats,
    expected_row: dict[str, str],
) -> None:
    generated = dict(generated_stats.as_quality_fields())
    differences = {
        name: (expected_row.get(name), generated.get(name))
        for name in FACE_STAT_COLUMNS
        if expected_row.get(name) != generated.get(name)
    }
    if differences:
        raise RuntimeError(
            f"Conditional face-box audit mismatch for {recording_id_value}: "
            f"{differences}"
        )


def generate(dataset: str) -> None:
    dataset = dataset.upper()
    if dataset not in EXPECTED:
        raise ValueError("Conditional A4 generation supports PURE or UBFC only")
    if not TRANSFORM.conditional_face_box_reset:
        raise RuntimeError("Conditional face-box reset is not enabled")

    manifest, inputs = read_source_inputs(dataset)
    grouped: dict[str, list[str]] = defaultdict(list)
    for path in inputs:
        grouped[recording_id(path)].append(path)
    for paths in grouped.values():
        paths.sort(key=chunk_id)

    expected = EXPECTED[dataset]
    if len(grouped) != expected["recordings"] or len(inputs) != expected["clips"]:
        raise RuntimeError(
            f"{dataset} split mismatch. Expected {expected}, observed "
            f"recordings={len(grouped)}, clips={len(inputs)}"
        )

    adapter = get_adapter(dataset)
    raw_root = DATASET_SETTINGS[dataset].raw_root
    discovered = {
        recording.saved_id: recording
        for recording in adapter.discover(raw_root)
    }
    missing = sorted(set(grouped) - set(discovered))
    if missing:
        raise RuntimeError(f"Raw recordings not found: {missing}")
    face_audit = read_face_audit(dataset)
    missing_audits = sorted(set(grouped) - set(face_audit))
    if missing_audits:
        raise RuntimeError(f"Face-box audit rows not found: {missing_audits}")

    output_dir = OUTPUT_ROOT / dataset / "OfflineAllFour"
    metadata_path = (
        output_dir.parent
        / f"{dataset}_ConditionalFaceBox_A4_offline_augmentation_metadata.csv"
    )
    summary_path = (
        output_dir.parent
        / f"{dataset}_ConditionalFaceBox_A4_offline_augmentation_summary.json"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    counts: Counter[str] = Counter()
    generated = 0
    reused = 0
    reproduced_audits = 0

    print("=" * 88)
    print(f"{dataset} CONDITIONAL FACE-BOX A4 — ALL FOUR VARIANTS PER CLIP")
    print("=" * 88)
    print(f"Source cache       : {FULL_CACHE_ROOT / dataset}")
    print(f"Training manifest  : {manifest}")
    print(f"Output directory   : {output_dir}")
    print(f"Seed               : {SEED}")
    print(f"Recordings         : {len(grouped)}")
    print(f"Original clips     : {len(inputs)}")
    print(f"Expected variants  : {len(inputs) * len(TRANSFORMS)}")

    for rid in tqdm(sorted(grouped), desc=f"{dataset} conditional A4 recordings"):
        source_paths = grouped[rid]
        expected_paths = [
            output_dir / transform / Path(source).name
            for transform in TRANSFORMS
            for source in source_paths
        ]
        exists = [path.is_file() for path in expected_paths]
        if any(exists) and not all(exists):
            raise RuntimeError(
                f"Partial A4 recording found for {rid}. Remove only that "
                "recording's incomplete outputs, then rerun."
            )

        if all(exists):
            for output_path in expected_paths:
                original_path = next(
                    path
                    for path in source_paths
                    if Path(path).name == output_path.name
                )
                validate_array(output_path, Path(original_path))
            reused += len(expected_paths)
        else:
            raw_frames = adapter.read_frames(discovered[rid])
            cropped, face_stats = crop_face_resize_with_stats(raw_frames)
            validate_reproduced_face_stats(rid, face_stats, face_audit[rid])
            reproduced_audits += 1
            cropped = cropped.astype(np.uint8)
            del raw_frames

            required = len(source_paths) * TRANSFORM.chunk_length
            if cropped.shape[0] < required:
                raise RuntimeError(
                    f"{rid}: {cropped.shape[0]} frames available, "
                    f"{required} required"
                )

            for transform in TRANSFORMS:
                augmented_recording = cropped.copy()
                for index, source in enumerate(source_paths):
                    start = index * TRANSFORM.chunk_length
                    end = start + TRANSFORM.chunk_length
                    parameter = stable_parameter(dataset, source, transform)
                    augmented_recording[start:end] = augment_clip(
                        augmented_recording[start:end],
                        transform,
                        parameter,
                    )
                standardized = standardized_data(augmented_recording).astype(
                    np.float32
                )
                del augmented_recording
                for index, source in enumerate(source_paths):
                    start = index * TRANSFORM.chunk_length
                    end = start + TRANSFORM.chunk_length
                    output_path = output_dir / transform / Path(source).name
                    value = standardized[start:end]
                    original = np.load(source, mmap_mode="r")
                    if value.shape != original.shape or not np.isfinite(value).all():
                        raise RuntimeError(f"Invalid generated clip: {output_path}")
                    atomic_npy(output_path, value)
                    generated += 1
                del standardized
            del cropped

        for source in source_paths:
            label = Path(str(source).replace("input", "label"))
            if not label.is_file():
                raise FileNotFoundError(f"Missing conditional-cache label: {label}")
            for transform in TRANSFORMS:
                parameter = stable_parameter(dataset, source, transform)
                output_path = output_dir / transform / Path(source).name
                counts[transform] += 1
                rows.append(
                    {
                        "dataset": dataset,
                        "recording_id": rid,
                        "chunk_id": chunk_id(source),
                        "original_input": str(Path(source).resolve()),
                        "augmented_input": str(output_path.resolve()),
                        "original_label": str(label.resolve()),
                        "transform": transform,
                        "parameter": f"{parameter:.8f}",
                        "seed": SEED,
                        "frames": TRANSFORM.chunk_length,
                        "height": TRANSFORM.height,
                        "width": TRANSFORM.width,
                        "channels": 3,
                        "dtype": "float32",
                        "conditional_face_box": True,
                    }
                )

    rows.sort(
        key=lambda row: (
            str(row["recording_id"]),
            int(row["chunk_id"]),
            str(row["transform"]),
        )
    )
    expected_variants = expected["clips"] * len(TRANSFORMS)
    if len(rows) != expected_variants:
        raise RuntimeError(
            f"Metadata row mismatch: expected {expected_variants}, got {len(rows)}"
        )
    if any(counts[name] != expected["clips"] for name in TRANSFORMS):
        raise RuntimeError(f"Transform count mismatch: {dict(counts)}")
    if len({row["augmented_input"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate augmented paths in metadata")
    atomic_csv(metadata_path, rows)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "experiment": "conditional_face_box_a4",
        "source_cache": str((FULL_CACHE_ROOT / dataset).resolve()),
        "training_manifest": str(manifest.resolve()),
        "output_directory": str(output_dir.resolve()),
        "metadata": str(metadata_path.resolve()),
        "seed": SEED,
        "training_split": [SPLIT_BEGIN, SPLIT_END],
        "recordings": len(grouped),
        "original_clips": len(inputs),
        "variants_per_clip": len(TRANSFORMS),
        "total_augmented_clips": len(rows),
        "generated": generated,
        "reused_validated": reused,
        "face_audits_reproduced_this_run": reproduced_audits,
        "transform_counts": dict(counts),
        "jpeg_quality": list(JPEG_QUALITY),
        "blur_sigma": list(BLUR_SIGMA),
        "gamma": list(GAMMA),
        "contrast": list(CONTRAST),
        "temporal_policy": "one fixed parameter across all 160 frames of a clip",
        "standardization": "global per full transformed recording variant",
        "label_policy": "reuse conditional-cache label without modification",
        "face_policy": {
            "detector": "OpenCV Haar cascade unchanged",
            "coverage_threshold": TRANSFORM.conditional_min_face_coverage,
            "confirmation_frames": TRANSFORM.conditional_confirmation_frames,
            "minimum_width_ratio": TRANSFORM.conditional_min_face_width_ratio,
            "maximum_width_ratio": TRANSFORM.conditional_max_face_width_ratio,
            "expansion": TRANSFORM.large_box_coefficient,
        },
        "status": "PASSED",
    }
    atomic_json(summary_path, summary)

    print("=" * 88)
    print(f"{dataset} CONDITIONAL FACE-BOX A4 GENERATION COMPLETED")
    print("=" * 88)
    print(f"Generated          : {generated}")
    print(f"Reused/validated   : {reused}")
    print(f"Original clips     : {len(inputs)}")
    print(f"Augmented clips    : {len(rows)}")
    print(f"Transform counts   : {dict(counts)}")
    print(f"Face-audit parity  : PASSED ({reproduced_audits} regenerated recordings)")
    print(f"Metadata           : {metadata_path}")
    print(f"Summary            : {summary_path}")
    print("Shape/finite/labels: PASSED")

