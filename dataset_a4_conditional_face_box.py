"""A4 training loader for the conditional-face-box PURE and UBFC caches."""

from __future__ import annotations

import csv
import os
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from Data_Preprocessing.settings import DATA_ROOT, FULL_CACHE_ROOT
from dataset import CachedClipDataset, find_file_list, seed_worker
from settings import BATCH_SIZE, SEED, TEST_WORKERS, TRAIN_WORKERS


A4_ROOT = DATA_ROOT / "RhythmMamba_Offline_Augmentation_A4_ConditionalFaceBox"
TRANSFORMS = ("jpeg", "blur", "gamma", "contrast")


def _identity(input_path: str) -> tuple[str, str]:
    name = os.path.basename(input_path)
    split_index = name.rindex("_")
    return name[:split_index], name[split_index + 6:].split(".")[0]


class ConditionalFaceBoxA4TrainingDataset(Dataset):
    def __init__(
        self,
        dataset_name: str,
        file_list: str | Path,
        offline_probability: float = 0.5,
    ):
        self.dataset_name = dataset_name.upper()
        self.offline_probability = float(offline_probability)
        if self.dataset_name not in {"PURE", "UBFC"}:
            raise ValueError("Conditional A4 loader supports PURE or UBFC only")
        if not 0.0 <= self.offline_probability <= 1.0:
            raise ValueError("offline_probability must be between 0 and 1")

        with Path(file_list).open("r", newline="", encoding="utf-8") as handle:
            self.inputs = sorted(
                row["input_files"] for row in csv.DictReader(handle)
            )
        if not self.inputs:
            raise RuntimeError(f"No training clips in {file_list}")
        expected_parent = (FULL_CACHE_ROOT / self.dataset_name).resolve()
        outside = [
            path for path in self.inputs
            if not Path(path).resolve().is_relative_to(expected_parent)
        ]
        if outside:
            raise RuntimeError(
                "Training manifest is not from the conditional-face-box cache; "
                f"first invalid path: {outside[0]}"
            )
        self.labels = [path.replace("input", "label") for path in self.inputs]

        metadata = (
            A4_ROOT
            / self.dataset_name
            / f"{self.dataset_name}_ConditionalFaceBox_A4_"
              "offline_augmentation_metadata.csv"
        )
        if not metadata.is_file():
            raise FileNotFoundError(f"Conditional A4 metadata is missing: {metadata}")

        grouped: dict[str, dict[str, str]] = defaultdict(dict)
        with metadata.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                original = str(Path(row["original_input"]).resolve())
                transform = row["transform"].lower()
                if transform in grouped[original]:
                    raise RuntimeError(
                        f"Duplicate {transform} variant for {original}"
                    )
                grouped[original][transform] = row["augmented_input"]

        self.variants: list[tuple[str, ...]] = []
        for path in self.inputs:
            normalized = str(Path(path).resolve())
            found = grouped.get(normalized, {})
            missing = [name for name in TRANSFORMS if name not in found]
            if missing:
                raise RuntimeError(f"A4 variants missing for {path}: {missing}")
            self.variants.append(tuple(found[name] for name in TRANSFORMS))

        required = (
            self.inputs
            + self.labels
            + [path for group in self.variants for path in group]
        )
        missing_files = [path for path in required if not Path(path).is_file()]
        if missing_files:
            raise FileNotFoundError(
                f"Conditional A4 dataset has {len(missing_files)} missing files; "
                f"first: {missing_files[0]}"
            )

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, index: int):
        if random.random() < self.offline_probability:
            transform_index = random.randrange(len(TRANSFORMS))
            selected = self.variants[index][transform_index]
            source_kind = TRANSFORMS[transform_index]
        else:
            selected = self.inputs[index]
            source_kind = "original"
        data = np.load(selected, mmap_mode="r")
        label = np.load(self.labels[index], mmap_mode="r")
        data = np.transpose(data, (0, 3, 1, 2)).astype(np.float32)
        recording, chunk = _identity(self.inputs[index])
        return (
            data,
            np.asarray(label, dtype=np.float32),
            recording,
            chunk,
            source_kind,
        )


def create_conditional_face_box_a4_loaders(experiment, dataset_name: str):
    train_csv = find_file_list(
        experiment,
        experiment.train_begin,
        experiment.train_end,
    )
    valid_csv = find_file_list(
        experiment,
        experiment.test_begin,
        experiment.test_end,
    )
    training = ConditionalFaceBoxA4TrainingDataset(
        dataset_name,
        train_csv,
        offline_probability=0.5,
    )
    validation = CachedClipDataset(valid_csv)
    train_generator = torch.Generator().manual_seed(SEED)
    valid_generator = torch.Generator().manual_seed(SEED)
    return (
        DataLoader(
            training,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=TRAIN_WORKERS,
            worker_init_fn=seed_worker,
            generator=train_generator,
        ),
        DataLoader(
            validation,
            batch_size=experiment.inference_batch_size,
            shuffle=False,
            num_workers=TEST_WORKERS,
            worker_init_fn=seed_worker,
            generator=valid_generator,
        ),
    )

