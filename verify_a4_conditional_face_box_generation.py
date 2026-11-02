"""Pre-generation safety checks for conditional-face-box A4 data."""

from __future__ import annotations

import csv

import numpy as np

from Data_Preprocessing.settings import FULL_CACHE_ROOT, TRANSFORM
from generate_a4_conditional_face_box import (
    EXPECTED,
    OUTPUT_ROOT,
    TRANSFORMS,
    augment_clip,
    read_face_audit,
    read_source_inputs,
    recording_id,
    stable_parameter,
)


def main() -> None:
    if OUTPUT_ROOT.resolve() == FULL_CACHE_ROOT.resolve():
        raise RuntimeError("A4 output root overlaps the conditional source cache")
    if not TRANSFORM.conditional_face_box_reset:
        raise RuntimeError("Conditional face-box reset is disabled")

    sample = np.arange(160 * 16 * 16 * 3, dtype=np.uint8).reshape(
        160, 16, 16, 3
    )
    for transform in TRANSFORMS:
        parameter = stable_parameter("PURE", "verification_input0.npy", transform)
        value = augment_clip(sample, transform, parameter)
        if value.shape != sample.shape or value.dtype != np.uint8:
            raise RuntimeError(f"Invalid synthetic {transform} output")
        if not np.isfinite(value).all():
            raise RuntimeError(f"Non-finite synthetic {transform} output")

    for dataset, expected in EXPECTED.items():
        manifest, inputs = read_source_inputs(dataset)
        recordings = {recording_id(path) for path in inputs}
        audits = read_face_audit(dataset)
        if len(inputs) != expected["clips"]:
            raise RuntimeError(
                f"{dataset}: expected {expected['clips']} clips, got {len(inputs)}"
            )
        if len(recordings) != expected["recordings"]:
            raise RuntimeError(
                f"{dataset}: expected {expected['recordings']} recordings, "
                f"got {len(recordings)}"
            )
        if not recordings.issubset(audits):
            raise RuntimeError(f"{dataset}: source recordings missing from face audit")
        with manifest.open("r", newline="", encoding="utf-8") as handle:
            if not list(csv.DictReader(handle)):
                raise RuntimeError(f"{dataset}: empty manifest")
        print(
            f"{dataset}: source recordings/clips={len(recordings)}/{len(inputs)} | "
            f"A4 variants={len(inputs) * len(TRANSFORMS)} | PASSED"
        )

    print("=" * 88)
    print("CONDITIONAL FACE-BOX A4 GENERATION VERIFICATION: PASSED")
    print("=" * 88)
    print(f"Source root : {FULL_CACHE_ROOT}")
    print(f"Output root : {OUTPUT_ROOT}")
    print("Old A4 cache: UNCHANGED")
    print("Validation  : clean conditional-face-box 0.8–1.0 split")


if __name__ == "__main__":
    main()

