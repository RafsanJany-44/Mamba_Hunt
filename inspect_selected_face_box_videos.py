"""Create final face-box comparison videos for explicitly selected recordings.

This is a read-only visual audit. It reads raw recordings and writes only audit
CSV/JSON/MP4 files beneath ``results/face_box_final_manual_review``. It does
not create preprocessing caches, manifests, augmentations, or checkpoints.

Edit only ``SELECTED_RECORDINGS`` when another recording must be inspected.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import audit_conditional_face_box as audit
from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import (
    BH_RAW_ROOT,
    COHFACE_RAW_ROOT,
    PURE_RAW_ROOT,
    TOKYOTECH_RAW_ROOT,
    TRANSFORM,
    UBFC_PHYS_RAW_ROOT,
    UBFC_RAW_ROOT,
)


# Previous audit examples plus the three recordings that exposed failures.
# The dictionary is intentionally easy to edit for later manual inspections.
SELECTED_RECORDINGS: dict[str, list[str]] = {
    "PURE": [
        #"08-02",  # Earlier motion-oriented audit example.
        #"05-05",  # Previous false-reset/rollback problem near frame 647.
    ],
    "UBFC": [
        #"vid_33",  # Earlier lower-face initialization problem.
    ],
    "BH": [
        #"4_0",   # Earlier audit example.
        #"25_1",  # Previous small nose-region initialization problem.
    ],
    "UBFC_PHYS": [
         "s19_T2",
        #"s1_T3",  # Earlier reset-oriented audit example.
        #"s8_T2",  # Previous failure to establish a trustworthy face box.
    ],
    "COHFACE": [],
    "TOKYOTECH": ["06"],
}


RAW_ROOTS = {
    "PURE": PURE_RAW_ROOT,
    "UBFC": UBFC_RAW_ROOT,
    "BH": BH_RAW_ROOT,
    "UBFC_PHYS": UBFC_PHYS_RAW_ROOT,
    "COHFACE": COHFACE_RAW_ROOT,
    "TOKYOTECH": TOKYOTECH_RAW_ROOT,
}


def _verify_locked_configuration() -> None:
    """Ensure the visual audit uses the integrated preprocessing thresholds."""
    expected = {
        "startup window": (
            audit.INITIALIZATION_WINDOW_FRAMES,
            TRANSFORM.conditional_initialization_window_frames,
        ),
        "startup stable frames": (
            audit.INITIALIZATION_STABLE_FRAMES,
            TRANSFORM.conditional_initialization_stable_frames,
        ),
        "startup IoU": (
            audit.INITIALIZATION_MIN_IOU,
            TRANSFORM.conditional_initialization_min_iou,
        ),
        "startup minimum width ratio": (
            audit.INITIALIZATION_MIN_WIDTH_RATIO,
            TRANSFORM.conditional_initialization_min_width_ratio,
        ),
        "startup maximum width ratio": (
            audit.INITIALIZATION_MAX_WIDTH_RATIO,
            TRANSFORM.conditional_initialization_max_width_ratio,
        ),
        "startup frame-width gate": (
            audit.INITIALIZATION_MIN_FRAME_WIDTH_RATIO,
            TRANSFORM.conditional_initialization_min_frame_width_ratio,
        ),
        "fallback recovery frames": (
            audit.FALLBACK_RECOVERY_CONFIRMATION_FRAMES,
            TRANSFORM.conditional_fallback_recovery_confirmation_frames,
        ),
        "fallback recovery frame-width gate": (
            audit.FALLBACK_RECOVERY_MIN_FRAME_WIDTH_RATIO,
            TRANSFORM.conditional_fallback_recovery_min_frame_width_ratio,
        ),
        "fallback recovery IoU": (
            audit.FALLBACK_RECOVERY_MIN_IOU,
            TRANSFORM.conditional_fallback_recovery_min_iou,
        ),
        "fallback recovery minimum width ratio": (
            audit.FALLBACK_RECOVERY_MIN_WIDTH_RATIO,
            TRANSFORM.conditional_fallback_recovery_min_width_ratio,
        ),
        "fallback recovery maximum width ratio": (
            audit.FALLBACK_RECOVERY_MAX_WIDTH_RATIO,
            TRANSFORM.conditional_fallback_recovery_max_width_ratio,
        ),
        "coverage threshold": (
            audit.MIN_FACE_COVERAGE,
            TRANSFORM.conditional_min_face_coverage,
        ),
        "reset confirmation": (
            audit.INVALID_FRAMES_BEFORE_RESET,
            TRANSFORM.conditional_confirmation_frames,
        ),
        "rollback confirmation": (
            audit.ROLLBACK_CONFIRMATION_FRAMES,
            TRANSFORM.conditional_rollback_confirmation_frames,
        ),
        "provisional confirmation": (
            audit.PROVISIONAL_CONFIRMATION_FRAMES,
            TRANSFORM.conditional_provisional_confirmation_frames,
        ),
        "ongoing minimum width ratio": (
            audit.MIN_FACE_WIDTH_RATIO,
            TRANSFORM.conditional_min_face_width_ratio,
        ),
        "ongoing maximum width ratio": (
            audit.MAX_FACE_WIDTH_RATIO,
            TRANSFORM.conditional_max_face_width_ratio,
        ),
        "large-box coefficient": (
            audit.LARGE_BOX_COEFFICIENT,
            TRANSFORM.large_box_coefficient,
        ),
    }
    mismatches = [
        f"{name}: audit={audit_value}, preprocessing={preprocessing_value}"
        for name, (audit_value, preprocessing_value) in expected.items()
        if audit_value != preprocessing_value
    ]
    if mismatches:
        raise RuntimeError(
            "Visual-audit and preprocessing settings differ:\n"
            + "\n".join(mismatches)
        )
    if audit.CHECK_EVERY_N_FRAMES != 1:
        raise RuntimeError("The final rule must check the Haar detector every frame")


def _resolve_recording(dataset: str, requested_id: str):
    root = Path(RAW_ROOTS[dataset]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{dataset} raw root is missing: {root}")
    recordings = get_adapter(dataset).discover(root)
    matches = [item for item in recordings if item.source_id == requested_id]
    if len(matches) != 1:
        available = ", ".join(item.source_id for item in recordings[:20])
        raise RuntimeError(
            f"{dataset} recording {requested_id!r} resolved to {len(matches)} "
            f"matches. First available IDs: {available}"
        )
    return matches[0]


def main() -> None:
    _verify_locked_configuration()
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    audit.OUTPUT_ROOT = Path("results/face_box_final_manual_review") / run_id
    audit.OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)

    selected_count = sum(len(items) for items in SELECTED_RECORDINGS.values())
    if selected_count == 0:
        raise RuntimeError("SELECTED_RECORDINGS is empty")

    print("=" * 92)
    print("FINAL CONDITIONAL FACE-BOX MANUAL VIDEO REVIEW")
    print("=" * 92)
    print(f"Selected recordings : {selected_count}")
    print(f"Video limit         : {audit.VIDEO_MAX_FRAMES} frames per recording")
    print(f"Output              : {audit.OUTPUT_ROOT.resolve()}")
    print("Cache writing       : DISABLED")

    summaries = []
    for dataset, requested_ids in SELECTED_RECORDINGS.items():
        for requested_id in requested_ids:
            recording = _resolve_recording(dataset, requested_id)
            print("-" * 92)
            print(f"{dataset}: auditing {recording.source_id}")
            summaries.append(audit.audit_recording(dataset, recording))

    rows = [asdict(item) for item in summaries]
    summary_csv = audit.OUTPUT_ROOT / "SELECTED_FACE_BOX_REVIEW_SUMMARY.csv"
    summary_json = audit.OUTPUT_ROOT / "SELECTED_FACE_BOX_REVIEW_SUMMARY.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary_json.write_text(
        json.dumps(rows, indent=2, allow_nan=True), encoding="utf-8"
    )

    print("=" * 92)
    print("FINAL MANUAL REVIEW FILES GENERATED")
    print("=" * 92)
    for item in summaries:
        print(
            f"{item.dataset:10s} {item.source_id:10s} | "
            f"initialization={item.initialization_mode} | "
            f"resets/confirmed/rollback={item.reset_count}/"
            f"{item.confirmed_reset_count}/{item.rollback_count}"
        )
    print(f"Summary CSV : {summary_csv.resolve()}")
    print(f"Summary JSON: {summary_json.resolve()}")
    print("Only audit files were written; preprocessing caches remain unchanged.")


if __name__ == "__main__":
    main()
