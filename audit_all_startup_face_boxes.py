"""Screen trusted startup face boxes for every recording in all six datasets.

This script reads only the first startup window from each raw recording. It
does not generate preprocessing caches, augmented data, manifests, or models.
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
from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import (
    BH_RAW_ROOT,
    COHFACE_RAW_ROOT,
    PURE_RAW_ROOT,
    TOKYOTECH_RAW_ROOT,
    UBFC_PHYS_RAW_ROOT,
    UBFC_RAW_ROOT,
)


DATASETS = ("PURE", "UBFC", "BH", "UBFC_PHYS", "COHFACE", "TOKYOTECH")
RAW_ROOTS = {
    "PURE": PURE_RAW_ROOT,
    "UBFC": UBFC_RAW_ROOT,
    "BH": BH_RAW_ROOT,
    "UBFC_PHYS": UBFC_PHYS_RAW_ROOT,
    "COHFACE": COHFACE_RAW_ROOT,
    "TOKYOTECH": TOKYOTECH_RAW_ROOT,
}
OUTPUT_PARENT = Path("results/face_box_startup_screening")
CONTACT_COLUMNS = 4
CONTACT_ROWS = 5
TILE_WIDTH = 360
TILE_HEIGHT = 280


def _box_values(prefix: str, box: np.ndarray | None) -> dict[str, int | str]:
    if box is None:
        return {f"{prefix}_{key}": "" for key in ("x", "y", "w", "h")}
    return {
        f"{prefix}_{key}": int(value)
        for key, value in zip(("x", "y", "w", "h"), box)
    }


def _make_tile(
    frame_rgb: np.ndarray,
    dataset: str,
    source_id: str,
    raw_face: np.ndarray | None,
    trusted_crop: np.ndarray,
    selected_frame: int,
    track_length: int,
    status: str,
) -> np.ndarray:
    image = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if raw_face is not None:
        audit._draw_box(image, raw_face, (0, 255, 255), "Haar face")
    audit._draw_box(image, trusted_crop, (0, 220, 0), "Trusted 1.5x crop")

    available_height = TILE_HEIGHT - 55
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
        (8, TILE_HEIGHT - 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    color = (0, 220, 0) if status == "PASS" else (0, 180, 255)
    cv2.putText(
        tile,
        f"frame={selected_frame} track={track_length} {status}",
        (8, TILE_HEIGHT - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        color,
        1,
        cv2.LINE_AA,
    )
    return tile


def _write_contact_pages(dataset: str, tiles: list[np.ndarray], output: Path) -> int:
    page_size = CONTACT_COLUMNS * CONTACT_ROWS
    page_count = 0
    for start in range(0, len(tiles), page_size):
        batch = tiles[start : start + page_size]
        blank = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
        while len(batch) < page_size:
            batch.append(blank.copy())
        rows = []
        for row_index in range(CONTACT_ROWS):
            first = row_index * CONTACT_COLUMNS
            rows.append(np.concatenate(batch[first : first + CONTACT_COLUMNS], axis=1))
        page = np.concatenate(rows, axis=0)
        page_count += 1
        destination = output / f"{dataset}_STARTUP_CONTACT_{page_count:02d}.jpg"
        if not cv2.imwrite(str(destination), page):
            raise RuntimeError(f"Could not write contact page: {destination}")
    return page_count


def main() -> None:
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output = OUTPUT_PARENT / timestamp
    output.mkdir(parents=True, exist_ok=False)
    detector = audit._new_detector()
    rows: list[dict[str, object]] = []
    page_counts: dict[str, int] = {}

    print("=" * 92)
    print("ALL-RECORDING TRUSTED STARTUP FACE-BOX SCREENING")
    print("=" * 92)
    print(f"Datasets       : {DATASETS}")
    print(f"Startup frames : {audit.INITIALIZATION_WINDOW_FRAMES}")
    print("Detector       : unchanged RhythmMamba OpenCV Haar cascade")
    print("Cache writing  : DISABLED")
    print(f"Output         : {output.resolve()}")

    for dataset in DATASETS:
        root = Path(RAW_ROOTS[dataset]).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"{dataset} raw root is missing: {root}")
        recordings = get_adapter(dataset).discover(root)
        tiles: list[np.ndarray] = []
        print("-" * 92)
        print(f"{dataset}: {len(recordings)} recordings")

        for recording in tqdm(recordings, desc=f"Startup {dataset}"):
            frames: list[np.ndarray] = []
            detections: list[tuple[np.ndarray | None, int]] = []
            with audit._open_rgb_frames(recording) as (frame_iterator, _fps):
                iterator = iter(frame_iterator)
                for _ in range(audit.INITIALIZATION_WINDOW_FRAMES):
                    try:
                        frame = np.asarray(next(iterator))
                    except StopIteration:
                        break
                    frames.append(frame)
                    detections.append(audit._select_largest_face(detector, frame))
            if not frames:
                raise RuntimeError(f"Empty recording: {recording.frame_source}")

            trusted, selected_frame, track_length, mode = (
                audit._select_trusted_initial_face(detections, frames[0].shape[1])
            )
            first_face, first_count = detections[0]
            selected_image_index = selected_frame if selected_frame >= 0 else 0
            selected_image_index = min(selected_image_index, len(frames) - 1)
            trusted_crop = (
                audit._expand_box(trusted, frames[selected_image_index].shape)
                if trusted is not None
                else audit._full_frame_box(frames[selected_image_index])
            )

            reasons: list[str] = []
            if mode != "longest_plausible_stable_startup_track":
                reasons.append("no_stable_track_fallback")
            if track_length < audit.INITIALIZATION_STABLE_FRAMES:
                reasons.append("short_startup_track")
            if trusted is None:
                reasons.append("no_startup_face")
                trusted_width_fraction = float("nan")
            else:
                trusted_width_fraction = float(trusted[2]) / float(
                    frames[selected_image_index].shape[1]
                )
                if (
                    trusted_width_fraction
                    < audit.INITIALIZATION_MIN_FRAME_WIDTH_RATIO
                ):
                    reasons.append("implausibly_small_startup_face")
            if (
                mode == "longest_plausible_stable_startup_track"
                and track_length == audit.INITIALIZATION_STABLE_FRAMES
            ):
                reasons.append("minimum_length_startup_track_review")
            if first_face is not None and trusted is not None:
                width_ratio = float(trusted[2]) / max(float(first_face[2]), 1.0)
                initial_iou = audit._box_iou(first_face, trusted)
                if not (
                    audit.MIN_FACE_WIDTH_RATIO
                    <= width_ratio
                    <= audit.MAX_FACE_WIDTH_RATIO
                ) or initial_iou < audit.INITIALIZATION_MIN_IOU:
                    reasons.append("major_change_from_frame_zero_review")
            else:
                width_ratio = float("nan")
                initial_iou = float("nan")

            status = "PASS" if not reasons else "REVIEW"
            row: dict[str, object] = {
                "dataset": dataset,
                "source_id": recording.source_id,
                "frame_source": recording.frame_source,
                "frames_inspected": len(frames),
                "status": status,
                "review_reasons": ";".join(reasons),
                "initialization_mode": mode,
                "selected_frame": selected_frame,
                "stable_track_length": track_length,
                "frame_zero_detection_count": first_count,
                "frame_width": int(frames[selected_image_index].shape[1]),
                "frame_height": int(frames[selected_image_index].shape[0]),
                "trusted_face_width_fraction": trusted_width_fraction,
                "trusted_to_frame_zero_width_ratio": width_ratio,
                "trusted_to_frame_zero_iou": initial_iou,
            }
            row.update(_box_values("frame_zero_face", first_face))
            row.update(_box_values("trusted_face", trusted))
            row.update(_box_values("trusted_crop", trusted_crop))
            rows.append(row)
            tiles.append(
                _make_tile(
                    frames[selected_image_index],
                    dataset,
                    recording.source_id,
                    trusted,
                    trusted_crop,
                    selected_frame,
                    track_length,
                    status,
                )
            )

        page_counts[dataset] = _write_contact_pages(dataset, tiles, output)

    summary_csv = output / "ALL_RECORDINGS_STARTUP_FACE_BOX_SUMMARY.csv"
    review_csv = output / "STARTUP_FACE_BOX_REVIEW_REQUIRED.csv"
    summary_json = output / "ALL_RECORDINGS_STARTUP_FACE_BOX_SUMMARY.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    review_rows = [row for row in rows if row["status"] == "REVIEW"]
    with review_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    summary_json.write_text(
        json.dumps(
            {
                "settings": {
                    "initialization_window_frames": audit.INITIALIZATION_WINDOW_FRAMES,
                    "initialization_stable_frames": audit.INITIALIZATION_STABLE_FRAMES,
                    "initialization_min_iou": audit.INITIALIZATION_MIN_IOU,
                    "initialization_min_width_ratio": audit.INITIALIZATION_MIN_WIDTH_RATIO,
                    "initialization_max_width_ratio": audit.INITIALIZATION_MAX_WIDTH_RATIO,
                    "initialization_min_frame_width_ratio": (
                        audit.INITIALIZATION_MIN_FRAME_WIDTH_RATIO
                    ),
                },
                "recording_count": len(rows),
                "review_count": len(review_rows),
                "contact_pages": page_counts,
                "rows": rows,
            },
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("=" * 92)
    print("STARTUP FACE-BOX SCREENING COMPLETED")
    print("=" * 92)
    print(f"Recordings : {len(rows)}")
    print(f"Pass       : {len(rows) - len(review_rows)}")
    print(f"Review     : {len(review_rows)}")
    print(f"Summary    : {summary_csv.resolve()}")
    print(f"Review list: {review_csv.resolve()}")
    print(f"Contact JPG: {sum(page_counts.values())} pages")
    print("No cache, augmentation, manifest, or checkpoint was created or modified.")


if __name__ == "__main__":
    main()
