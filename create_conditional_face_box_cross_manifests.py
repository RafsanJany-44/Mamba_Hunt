"""Create official-style 80/20 manifests for the conditional face-box cache.

This script does not create, modify, copy, or delete cached arrays. It only
indexes the already validated PURE and UBFC conditional-face-box caches.
"""

from __future__ import annotations

import csv
import os
import re
import tempfile
from pathlib import Path

from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import DATASET_SETTINGS, FULL_CACHE_ROOT, cache_name


SPLITS = ((0.0, 0.8), (0.8, 1.0))
EXPECTED = {
    "PURE": {
        (0.0, 0.8): (47, 596),
        (0.8, 1.0): (12, 154),
        "full": (59, 750),
    },
    "UBFC": {
        (0.0, 0.8): (33, 378),
        (0.8, 1.0): (9, 105),
        "full": (42, 483),
    },
}


def chunk_number(path: Path) -> int:
    match = re.search(r"_input(\d+)$", path.stem)
    if match is None:
        raise RuntimeError(f"Invalid cached input filename: {path}")
    return int(match.group(1))


def recording_inputs(cache_directory: Path, recording) -> list[str]:
    inputs = sorted(
        cache_directory.glob(f"{recording.saved_id}_input*.npy"),
        key=chunk_number,
    )
    if not inputs:
        raise FileNotFoundError(
            f"No cached clips were found for {recording.saved_id} in {cache_directory}"
        )

    numbers = [chunk_number(path) for path in inputs]
    if numbers != list(range(len(inputs))):
        raise RuntimeError(
            f"Non-contiguous chunks for {recording.saved_id}: {numbers}"
        )

    paths: list[str] = []
    for input_path in inputs:
        label_path = input_path.with_name(
            input_path.name.replace("_input", "_label", 1)
        )
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing cached label: {label_path}")
        paths.append(str(input_path.resolve()))
    return paths


def write_manifest_atomic(path: Path, inputs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["input_files"])
            writer.writerows((input_path,) for input_path in sorted(inputs))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def read_manifest_inputs(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Full-cache manifest is missing: {path}")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["input_files"]:
            raise RuntimeError(
                f"Unexpected manifest columns in {path}: {reader.fieldnames}"
            )
        return {str(Path(row["input_files"]).resolve()) for row in reader}


def create_dataset_manifests(dataset: str) -> None:
    settings = DATASET_SETTINGS[dataset]
    adapter = get_adapter(dataset)
    recordings = adapter.discover(settings.raw_root)

    cache_directory = FULL_CACHE_ROOT / dataset / cache_name(dataset)
    manifest_directory = FULL_CACHE_ROOT / dataset / "DataFileLists"
    if not cache_directory.is_dir():
        raise FileNotFoundError(f"Conditional cache is missing: {cache_directory}")

    inputs_by_saved_id = {
        recording.saved_id: recording_inputs(cache_directory, recording)
        for recording in recordings
    }

    split_recording_ids: dict[tuple[float, float], set[str]] = {}
    split_inputs: dict[tuple[float, float], list[str]] = {}

    for split in SPLITS:
        begin, end = split
        selected = adapter.split(recordings, begin, end)
        ids = {recording.saved_id for recording in selected}
        if len(ids) != len(selected):
            raise RuntimeError(f"Duplicate saved IDs in {dataset} {begin}-{end} split")

        inputs = [
            path
            for recording in selected
            for path in inputs_by_saved_id[recording.saved_id]
        ]
        expected_recordings, expected_clips = EXPECTED[dataset][split]
        if (len(selected), len(inputs)) != (expected_recordings, expected_clips):
            raise RuntimeError(
                f"Unexpected {dataset} {begin}-{end} counts: "
                f"{len(selected)} recordings/{len(inputs)} clips; expected "
                f"{expected_recordings}/{expected_clips}"
            )

        output = manifest_directory / f"{cache_name(dataset)}_{begin}_{end}.csv"
        write_manifest_atomic(output, inputs)
        split_recording_ids[split] = ids
        split_inputs[split] = inputs

        print(
            f"{dataset:5s} {begin:.1f}-{end:.1f} | "
            f"recordings={len(selected):2d} | clips={len(inputs):3d} | {output}"
        )

    train_ids = split_recording_ids[(0.0, 0.8)]
    validation_ids = split_recording_ids[(0.8, 1.0)]
    if train_ids & validation_ids:
        raise RuntimeError(f"{dataset} train/validation recording overlap detected")

    all_ids = {recording.saved_id for recording in recordings}
    if train_ids | validation_ids != all_ids:
        raise RuntimeError(f"{dataset} train/validation recordings do not form the full set")

    generated_inputs = set(split_inputs[(0.0, 0.8)] + split_inputs[(0.8, 1.0)])
    full_manifest = manifest_directory / f"{cache_name(dataset)}_0.0_1.0.csv"
    full_inputs = read_manifest_inputs(full_manifest)
    if generated_inputs != full_inputs:
        raise RuntimeError(
            f"{dataset} generated 80/20 manifests do not exactly match the full manifest"
        )

    expected_full_recordings, expected_full_clips = EXPECTED[dataset]["full"]
    if (len(all_ids), len(full_inputs)) != (expected_full_recordings, expected_full_clips):
        raise RuntimeError(
            f"Unexpected full {dataset} counts: {len(all_ids)}/{len(full_inputs)}"
        )


def main() -> None:
    print("=" * 88)
    print("CONDITIONAL FACE-BOX OFFICIAL 80/20 MANIFEST CREATION")
    print("=" * 88)
    print(f"Cache root: {FULL_CACHE_ROOT}")
    print("Cached arrays will not be modified.")
    print("-" * 88)

    for dataset in ("PURE", "UBFC"):
        create_dataset_manifests(dataset)

    print("=" * 88)
    print("CONDITIONAL FACE-BOX OFFICIAL 80/20 MANIFEST CREATION: PASSED")
    print("PURE: 47/12 recordings and 596/154 clips")
    print("UBFC: 33/9 recordings and 378/105 clips")
    print("=" * 88)


if __name__ == "__main__":
    main()
