"""Audit complete recordings that used the full-frame startup fallback.

This is a read-only preflight audit. It executes the exact conditional cropper
from ``Data_Preprocessing.common`` over every frame of each recording marked
``official_full_frame_fallback`` by the latest startup screening run.

It writes only a compact CSV/JSON summary and recovery contact sheets under
``results/face_box_recovery_audit``. It does not write preprocessing caches,
augmented arrays, manifests, or checkpoints.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import audit_conditional_face_box as audit
from Data_Preprocessing import common
from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import (
    BH_RAW_ROOT,
    COHFACE_RAW_ROOT,
    PURE_RAW_ROOT,
    TOKYOTECH_RAW_ROOT,
    UBFC_PHYS_RAW_ROOT,
    UBFC_RAW_ROOT,
)


STARTUP_SCREENING_ROOT = Path("results/face_box_startup_screening")
OUTPUT_PARENT = Path("results/face_box_recovery_audit")
STARTUP_REVIEW_NAME = "STARTUP_FACE_BOX_REVIEW_REQUIRED.csv"
FALLBACK_MODE = "official_full_frame_fallback"
FIRST_CLIP_FRAMES = 160

RAW_ROOTS = {
    "PURE": PURE_RAW_ROOT,
    "UBFC": UBFC_RAW_ROOT,
    "BH": BH_RAW_ROOT,
    "UBFC_PHYS": UBFC_PHYS_RAW_ROOT,
    "COHFACE": COHFACE_RAW_ROOT,
    "TOKYOTECH": TOKYOTECH_RAW_ROOT,
}

CONTACT_COLUMNS = 4
CONTACT_ROWS = 4
TILE_WIDTH = 420
TILE_HEIGHT = 330


def _latest_startup_review() -> Path:
    candidates = sorted(
        STARTUP_SCREENING_ROOT.glob(f"run_*/{STARTUP_REVIEW_NAME}")
    )
    if not candidates:
        raise FileNotFoundError(
            "No startup review CSV was found under "
            f"{STARTUP_SCREENING_ROOT.resolve()}"
        )
    return candidates[-1]


def _fallback_targets(review_csv: Path) -> list[dict[str, str]]:
    with review_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    targets = [row for row in rows if row["initialization_mode"] == FALLBACK_MODE]
    if not targets:
        raise RuntimeError(f"No {FALLBACK_MODE} rows were found in {review_csv}")
    return targets


def _recording_lookup(dataset: str):
    root = Path(RAW_ROOTS[dataset]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"{dataset} raw root is missing: {root}")
    recordings = get_adapter(dataset).discover(root)
    lookup = {str(recording.source_id): recording for recording in recordings}
    if len(lookup) != len(recordings):
        raise RuntimeError(f"Duplicate source_id values were discovered for {dataset}")
    return lookup


def _box_fields(prefix: str, box: np.ndarray | None) -> dict[str, int | str]:
    if box is None:
        return {f"{prefix}_{name}": "" for name in ("x", "y", "w", "h")}
    return {
        f"{prefix}_{name}": int(value)
        for name, value in zip(("x", "y", "w", "h"), box)
    }


def _draw_box(
    image: np.ndarray,
    box: np.ndarray,
    color: tuple[int, int, int],
    label: str,
) -> None:
    x, y, width, height = map(int, box)
    cv2.rectangle(image, (x, y), (x + width, y + height), color, 2)
    cv2.putText(
        image,
        label,
        (max(5, x), max(22, y - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def _make_tile(
    frame_rgb: np.ndarray,
    dataset: str,
    source_id: str,
    face: np.ndarray | None,
    recovered_crop: np.ndarray | None,
    recovery_candidate_frame: int | None,
    recovery_applied_frame: int | None,
    status: str,
) -> np.ndarray:
    image = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if face is not None:
        _draw_box(image, face, (0, 255, 255), "Recovery Haar face")
    if recovered_crop is not None:
        _draw_box(image, recovered_crop, (0, 220, 0), "Crop used next frame")
    else:
        _draw_box(
            image,
            np.asarray([0, 0, image.shape[1], image.shape[0]], dtype=int),
            (0, 0, 255),
            "No recovery: full frame",
        )

    available_height = TILE_HEIGHT - 70
    scale = min(TILE_WIDTH / image.shape[1], available_height / image.shape[0])
    resized = cv2.resize(
        image,
        (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )
    tile = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    x_offset = (TILE_WIDTH - resized.shape[1]) // 2
    tile[: resized.shape[0], x_offset : x_offset + resized.shape[1]] = resized
    cv2.putText(
        tile,
        f"{dataset}/{source_id}",
        (8, TILE_HEIGHT - 43),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    candidate_text = "none" if recovery_candidate_frame is None else str(recovery_candidate_frame)
    applied_text = "none" if recovery_applied_frame is None else str(recovery_applied_frame)
    color = (0, 220, 0) if status == "PASS" else (0, 180, 255)
    if status == "FAIL":
        color = (0, 0, 255)
    cv2.putText(
        tile,
        f"candidate={candidate_text} applied={applied_text} {status}",
        (8, TILE_HEIGHT - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        1,
        cv2.LINE_AA,
    )
    return tile


def _write_contact_pages(tiles: list[np.ndarray], output: Path) -> int:
    page_size = CONTACT_COLUMNS * CONTACT_ROWS
    page_count = 0
    blank = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    for start in range(0, len(tiles), page_size):
        batch = tiles[start : start + page_size]
        while len(batch) < page_size:
            batch.append(blank.copy())
        rows = []
        for row_index in range(CONTACT_ROWS):
            first = row_index * CONTACT_COLUMNS
            rows.append(np.concatenate(batch[first : first + CONTACT_COLUMNS], axis=1))
        page = np.concatenate(rows, axis=0)
        page_count += 1
        destination = output / f"FULL_FRAME_RECOVERY_CONTACT_{page_count:02d}.jpg"
        if not cv2.imwrite(str(destination), page):
            raise RuntimeError(f"Could not write contact page: {destination}")
    return page_count


def _audit_recording(dataset: str, recording) -> tuple[dict[str, object], np.ndarray]:
    detector = common._new_face_detector()
    with audit._open_rgb_frames(recording) as (frames, fps):
        iterator = iter(frames)
        startup_frames: list[np.ndarray] = []
        startup_detections: list[tuple[np.ndarray | None, int]] = []
        for _ in range(common.TRANSFORM.conditional_initialization_window_frames):
            try:
                frame = np.asarray(next(iterator))
            except StopIteration:
                break
            startup_frames.append(frame)
            startup_detections.append(common._detect_largest_raw_face(detector, frame))
        if not startup_frames:
            raise RuntimeError(f"Empty recording: {recording.frame_source}")

        first = startup_frames[0]
        trusted, selected_frame, track_length, mode = common._select_trusted_initial_face(
            startup_detections, first.shape[1]
        )
        if trusted is not None or mode != FALLBACK_MODE:
            raise RuntimeError(
                f"{dataset}/{recording.source_id} is no longer a full-frame fallback: "
                f"mode={mode}, trusted={trusted}"
            )

        cropper = common._ConditionalFaceBoxCropper(
            first,
            detector,
            trusted,
            selected_frame,
            track_length,
            mode,
        )

        recovery_candidate_frame: int | None = None
        recovery_applied_frame: int | None = None
        recovery_face: np.ndarray | None = None
        recovery_crop: np.ndarray | None = None
        recovery_frame_rgb: np.ndarray | None = None
        total_frames = 0

        def all_frames():
            for index, (frame, detection) in enumerate(
                zip(startup_frames, startup_detections)
            ):
                yield index, frame, detection
            for index, frame in enumerate(iterator, start=len(startup_frames)):
                frame = np.asarray(frame)
                yield index, frame, common._detect_largest_raw_face(detector, frame)

        for frame_index, frame_rgb, detection in tqdm(
            all_frames(),
            desc=f"Recovery {dataset}_{recording.source_id}",
            leave=False,
        ):
            face, count = detection
            before = cropper.stats.initial_recovery_count
            cropper.crop_and_resize(frame_rgb, frame_index, detection)
            total_frames = frame_index + 1
            if cropper.stats.initial_recovery_count > before:
                if recovery_candidate_frame is not None:
                    raise RuntimeError(
                        f"Multiple initial recoveries in {dataset}/{recording.source_id}"
                    )
                # Production allows the largest Haar candidate from a
                # multi-detection frame after stable fallback confirmation.
                if face is None or count < 1:
                    raise RuntimeError("Recovery occurred without a detected candidate")
                stats = cropper.stats
                if (
                    stats.fallback_recovery_candidate_frame != frame_index
                    or stats.fallback_recovery_applied_frame != frame_index + 1
                    or stats.fallback_recovery_detection_count != count
                    or stats.fallback_recovery_face_width != int(face[2])
                ):
                    raise RuntimeError("Recovery event disagrees with production diagnostics")
                recovery_candidate_frame = frame_index
                recovery_applied_frame = frame_index + 1
                recovery_face = np.asarray(face, dtype=int).copy()
                recovery_crop = cropper.active_region.copy()
                recovery_frame_rgb = frame_rgb.copy()

        recovered = recovery_candidate_frame is not None
        before_first_clip_end = bool(
            recovered and recovery_applied_frame is not None
            and recovery_applied_frame < FIRST_CLIP_FRAMES
        )
        status = "PASS" if before_first_clip_end else ("REVIEW" if recovered else "FAIL")
        if recovery_frame_rgb is None:
            recovery_frame_rgb = first.copy()

        width_fraction = (
            float(recovery_face[2]) / float(recovery_frame_rgb.shape[1])
            if recovery_face is not None
            else float("nan")
        )
        row: dict[str, object] = {
            "dataset": dataset,
            "source_id": str(recording.source_id),
            "frame_source": str(recording.frame_source),
            "status": status,
            "total_frames_processed": total_frames,
            "initialization_mode": mode,
            "recovery_found": int(recovered),
            "recovery_candidate_frame": (
                "" if recovery_candidate_frame is None else recovery_candidate_frame
            ),
            "recovery_applied_frame": (
                "" if recovery_applied_frame is None else recovery_applied_frame
            ),
            "recovery_time_seconds": (
                "" if recovery_candidate_frame is None else recovery_candidate_frame / fps
            ),
            "recovery_before_first_160_frame_clip": int(before_first_clip_end),
            "full_frame_frames_before_recovery": (
                total_frames if recovery_applied_frame is None else recovery_applied_frame
            ),
            "recovery_face_width_fraction": width_fraction,
            "recovery_detection_count": cropper.stats.fallback_recovery_detection_count,
            "stable_confirmation_frames": common.TRANSFORM.conditional_fallback_recovery_confirmation_frames,
            "subsequent_reset_count": cropper.stats.reset_count,
            "confirmed_reset_count": cropper.stats.confirmed_reset_count,
            "rollback_count": cropper.stats.rollback_count,
            "missing_detection_frames": cropper.stats.missing_detection_frames,
            "multiple_face_frames": cropper.stats.multiple_face_frames,
            "implausible_size_frames": cropper.stats.implausible_size_frames,
        }
        row.update(_box_fields("recovery_face", recovery_face))
        row.update(_box_fields("recovered_crop", recovery_crop))
        tile = _make_tile(
            recovery_frame_rgb,
            dataset,
            str(recording.source_id),
            recovery_face,
            recovery_crop,
            recovery_candidate_frame,
            recovery_applied_frame,
            status,
        )
        return row, tile


def main() -> None:
    review_csv = _latest_startup_review()
    targets = _fallback_targets(review_csv)
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output = OUTPUT_PARENT / timestamp
    output.mkdir(parents=True, exist_ok=False)

    print("=" * 96)
    print("FULL-FRAME FALLBACK RECOVERY AUDIT — EXACT PRODUCTION CROPPER")
    print("=" * 96)
    print(f"Startup review : {review_csv.resolve()}")
    print(f"Fallback cases : {len(targets)}")
    print(f"First clip     : frames 0–{FIRST_CLIP_FRAMES - 1}")
    print("Frame coverage : complete recording")
    print("Cache writing  : DISABLED")
    print(f"Output         : {output.resolve()}")

    targets_by_dataset: dict[str, list[str]] = {}
    for item in targets:
        targets_by_dataset.setdefault(item["dataset"], []).append(item["source_id"])

    rows: list[dict[str, object]] = []
    tiles: list[np.ndarray] = []
    for dataset, source_ids in targets_by_dataset.items():
        lookup = _recording_lookup(dataset)
        print("-" * 96)
        print(f"{dataset}: {len(source_ids)} fallback recordings")
        for source_id in source_ids:
            if source_id not in lookup:
                raise KeyError(f"Could not find {dataset}/{source_id} in raw recordings")
            row, tile = _audit_recording(dataset, lookup[source_id])
            rows.append(row)
            tiles.append(tile)
            print(
                f"{dataset:10s} {source_id:12s} | {row['status']:6s} "
                f"| candidate={str(row['recovery_candidate_frame']):>5s} "
                f"| applied={str(row['recovery_applied_frame']):>5s} "
                f"| full-video frames={row['total_frames_processed']}"
            )

    summary_csv = output / "FULL_FRAME_FALLBACK_RECOVERY_SUMMARY.csv"
    summary_json = output / "FULL_FRAME_FALLBACK_RECOVERY_SUMMARY.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    page_count = _write_contact_pages(tiles, output)

    status_counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("PASS", "REVIEW", "FAIL")
    }
    summary_json.write_text(
        json.dumps(
            {
                "startup_review_csv": str(review_csv.resolve()),
                "fallback_count": len(rows),
                "status_counts": status_counts,
                "contact_pages": page_count,
                "rows": rows,
            },
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("=" * 96)
    print("FULL-FRAME FALLBACK RECOVERY AUDIT COMPLETED")
    print("=" * 96)
    print(f"PASS   (recovered before frame 160): {status_counts['PASS']}")
    print(f"REVIEW (recovered at/after frame 160): {status_counts['REVIEW']}")
    print(f"FAIL   (never recovered)             : {status_counts['FAIL']}")
    print(f"Summary CSV : {summary_csv.resolve()}")
    print(f"Summary JSON: {summary_json.resolve()}")
    print(f"Contact JPG : {page_count} pages")
    print("No cache, augmentation, manifest, or checkpoint was created or modified.")


if __name__ == "__main__":
    main()
