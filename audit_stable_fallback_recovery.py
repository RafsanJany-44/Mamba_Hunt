"""Audit a conservative stable recovery rule for full-frame fallbacks.

Only recordings labelled ``official_full_frame_fallback`` by the latest
startup screening are read. No preprocessing cache, augmentation, manifest,
or model file is created or modified.

Proposed recovery rule
----------------------
* unchanged RhythmMamba OpenCV Haar detector;
* unchanged official largest-width candidate per frame;
* candidates from single- or multiple-detection frames may participate;
* candidate width must be at least 20% of the frame width;
* five consecutive candidates must be mutually stable under the already
  verified startup IoU and width-ratio limits;
* the fifth candidate becomes the 1.5x crop on the following frame.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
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
    TRANSFORM,
)


STARTUP_SCREENING_ROOT = Path("results/face_box_startup_screening")
OUTPUT_PARENT = Path("results/face_box_fallback_stability_audit")
STARTUP_REVIEW_NAME = "STARTUP_FACE_BOX_REVIEW_REQUIRED.csv"
FALLBACK_MODE = "official_full_frame_fallback"

MIN_FACE_WIDTH_FRACTION = (
    TRANSFORM.conditional_fallback_recovery_min_frame_width_ratio
)
STABLE_CONFIRMATION_FRAMES = (
    TRANSFORM.conditional_fallback_recovery_confirmation_frames
)
MIN_IOU = TRANSFORM.conditional_fallback_recovery_min_iou
MIN_WIDTH_RATIO = TRANSFORM.conditional_fallback_recovery_min_width_ratio
MAX_WIDTH_RATIO = TRANSFORM.conditional_fallback_recovery_max_width_ratio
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


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    ax, ay, aw, ah = map(float, first)
    bx, by, bw, bh = map(float, second)
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = iw * ih
    union = max(aw * ah + bw * bh - intersection, 1.0)
    return float(intersection / union)


def _consistent(first: np.ndarray, second: np.ndarray) -> bool:
    ratio = float(second[2]) / max(float(first[2]), 1.0)
    return MIN_WIDTH_RATIO <= ratio <= MAX_WIDTH_RATIO and _box_iou(first, second) >= MIN_IOU


def _largest_width_candidate(detections) -> tuple[np.ndarray | None, int, list[np.ndarray]]:
    boxes = [np.asarray(box, dtype=int) for box in detections]
    if not boxes:
        return None, 0, []
    widths = np.asarray([box[2] for box in boxes], dtype=float)
    return boxes[int(np.argmax(widths))].copy(), len(boxes), boxes


@dataclass
class StableRecoveryTracker:
    track: list[np.ndarray]

    def __init__(self) -> None:
        self.track = []

    def clear(self) -> None:
        self.track = []

    def update(self, candidate: np.ndarray | None, frame_width: int) -> np.ndarray | None:
        if candidate is None:
            self.clear()
            return None
        candidate = np.asarray(candidate, dtype=int)
        if float(candidate[2]) / float(frame_width) < MIN_FACE_WIDTH_FRACTION:
            self.clear()
            return None

        if self.track and _consistent(self.track[0], candidate) and _consistent(
            self.track[-1], candidate
        ):
            self.track.append(candidate.copy())
        else:
            self.track = [candidate.copy()]

        if len(self.track) < STABLE_CONFIRMATION_FRAMES:
            return None
        return candidate.copy()


def _latest_startup_review() -> Path:
    candidates = sorted(STARTUP_SCREENING_ROOT.glob(f"run_*/{STARTUP_REVIEW_NAME}"))
    if not candidates:
        raise FileNotFoundError(
            f"No startup review CSV was found under {STARTUP_SCREENING_ROOT.resolve()}"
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


def _expand_box(box: np.ndarray, frame_shape: tuple[int, ...]) -> np.ndarray:
    return audit._expand_box(np.asarray(box, dtype=int), frame_shape)


def _draw_box(image, box, color, label, thickness=2) -> None:
    x, y, width, height = map(int, box)
    cv2.rectangle(image, (x, y), (x + width, y + height), color, thickness)
    cv2.putText(
        image,
        label,
        (max(5, x), max(20, y - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _make_tile(
    frame_rgb: np.ndarray,
    dataset: str,
    source_id: str,
    all_boxes: list[np.ndarray],
    candidate: np.ndarray | None,
    recovered_crop: np.ndarray | None,
    candidate_frame: int | None,
    applied_frame: int | None,
    status: str,
    detection_count: int,
) -> np.ndarray:
    image = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    for index, box in enumerate(all_boxes):
        if candidate is not None and np.array_equal(box, candidate):
            continue
        _draw_box(image, box, (255, 0, 255), f"Other Haar {index + 1}", 1)
    if candidate is not None:
        _draw_box(image, candidate, (0, 255, 255), "Stable largest Haar", 2)
    if recovered_crop is not None:
        _draw_box(image, recovered_crop, (0, 220, 0), "1.5x crop next frame", 2)
    else:
        _draw_box(
            image,
            np.asarray([0, 0, image.shape[1], image.shape[0]], dtype=int),
            (0, 0, 255),
            "No stable recovery",
            2,
        )

    available_height = TILE_HEIGHT - 76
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
        f"{dataset}/{source_id}  detections={detection_count}",
        (8, TILE_HEIGHT - 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    candidate_text = "none" if candidate_frame is None else str(candidate_frame)
    applied_text = "none" if applied_frame is None else str(applied_frame)
    color = (0, 220, 0) if status == "PASS" else (0, 180, 255)
    if status == "FAIL":
        color = (0, 0, 255)
    cv2.putText(
        tile,
        f"candidate={candidate_text} applied={applied_text} {status}",
        (8, TILE_HEIGHT - 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        color,
        1,
        cv2.LINE_AA,
    )
    return tile


def _write_contact_pages(tiles: list[np.ndarray], output: Path) -> int:
    page_size = CONTACT_COLUMNS * CONTACT_ROWS
    blank = np.zeros((TILE_HEIGHT, TILE_WIDTH, 3), dtype=np.uint8)
    count = 0
    for start in range(0, len(tiles), page_size):
        batch = list(tiles[start : start + page_size])
        while len(batch) < page_size:
            batch.append(blank.copy())
        rows = []
        for row_index in range(CONTACT_ROWS):
            first = row_index * CONTACT_COLUMNS
            rows.append(np.concatenate(batch[first : first + CONTACT_COLUMNS], axis=1))
        page = np.concatenate(rows, axis=0)
        count += 1
        path = output / f"STABLE_FALLBACK_RECOVERY_CONTACT_{count:02d}.jpg"
        if not cv2.imwrite(str(path), page):
            raise RuntimeError(f"Could not write contact page: {path}")
    return count


def _box_fields(prefix: str, box: np.ndarray | None) -> dict[str, int | str]:
    if box is None:
        return {f"{prefix}_{name}": "" for name in ("x", "y", "w", "h")}
    return {
        f"{prefix}_{name}": int(value)
        for name, value in zip(("x", "y", "w", "h"), box)
    }


def _audit_recording(dataset: str, recording) -> tuple[dict[str, object], np.ndarray]:
    detector = audit._new_detector()
    tracker = StableRecoveryTracker()
    recovery_frame: int | None = None
    applied_frame: int | None = None
    recovery_candidate: np.ndarray | None = None
    recovery_crop: np.ndarray | None = None
    recovery_image: np.ndarray | None = None
    recovery_boxes: list[np.ndarray] = []
    recovery_count = 0
    best_candidate: np.ndarray | None = None
    best_image: np.ndarray | None = None
    best_boxes: list[np.ndarray] = []
    best_fraction = -1.0
    best_count = 0
    frames_scanned = 0

    with audit._open_rgb_frames(recording) as (frames, fps):
        for frame_index, frame_rgb in enumerate(
            tqdm(frames, desc=f"Stable recovery {dataset}_{recording.source_id}", leave=False)
        ):
            frame_rgb = np.asarray(frame_rgb)
            detections = detector.detectMultiScale(frame_rgb)
            candidate, detection_count, boxes = _largest_width_candidate(detections)
            frames_scanned = frame_index + 1

            if candidate is not None:
                fraction = float(candidate[2]) / float(frame_rgb.shape[1])
                if fraction > best_fraction:
                    best_fraction = fraction
                    best_candidate = candidate.copy()
                    best_image = frame_rgb.copy()
                    best_boxes = [box.copy() for box in boxes]
                    best_count = detection_count

            confirmed = tracker.update(candidate, frame_rgb.shape[1])
            if confirmed is not None:
                recovery_frame = frame_index
                applied_frame = frame_index + 1
                recovery_candidate = confirmed.copy()
                recovery_crop = _expand_box(confirmed, frame_rgb.shape)
                recovery_image = frame_rgb.copy()
                recovery_boxes = [box.copy() for box in boxes]
                recovery_count = detection_count
                break

    if recovery_image is None:
        if best_image is None:
            with audit._open_rgb_frames(recording) as (frames, _fps):
                try:
                    best_image = np.asarray(next(iter(frames))).copy()
                except StopIteration as exc:
                    raise RuntimeError(f"Empty recording: {recording.frame_source}") from exc
        recovery_image = best_image
        recovery_candidate = best_candidate
        recovery_boxes = best_boxes
        recovery_count = best_count

    recovered = recovery_frame is not None
    early = bool(recovered and applied_frame is not None and applied_frame < FIRST_CLIP_FRAMES)
    status = "PASS" if early else ("REVIEW" if recovered else "FAIL")
    width_fraction = (
        float(recovery_candidate[2]) / float(recovery_image.shape[1])
        if recovery_candidate is not None
        else float("nan")
    )
    row: dict[str, object] = {
        "dataset": dataset,
        "source_id": str(recording.source_id),
        "frame_source": str(recording.frame_source),
        "status": status,
        "frames_scanned_until_decision": frames_scanned,
        "recovery_found": int(recovered),
        "recovery_candidate_frame": "" if recovery_frame is None else recovery_frame,
        "recovery_applied_frame": "" if applied_frame is None else applied_frame,
        "recovery_time_seconds": "" if recovery_frame is None else recovery_frame / fps,
        "recovery_before_first_160_frame_clip": int(early),
        "confirmation_frames": STABLE_CONFIRMATION_FRAMES,
        "minimum_width_fraction": MIN_FACE_WIDTH_FRACTION,
        "minimum_iou": MIN_IOU,
        "minimum_width_ratio": MIN_WIDTH_RATIO,
        "maximum_width_ratio": MAX_WIDTH_RATIO,
        "detection_count_at_recovery": recovery_count,
        "candidate_width_fraction": width_fraction,
    }
    row.update(_box_fields("candidate_face", recovery_candidate))
    row.update(_box_fields("recovered_crop", recovery_crop))
    tile = _make_tile(
        recovery_image,
        dataset,
        str(recording.source_id),
        recovery_boxes,
        recovery_candidate,
        recovery_crop,
        recovery_frame,
        applied_frame,
        status,
        recovery_count,
    )
    return row, tile


def main() -> None:
    review_csv = _latest_startup_review()
    targets = _fallback_targets(review_csv)
    output = OUTPUT_PARENT / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output.mkdir(parents=True, exist_ok=False)

    print("=" * 100)
    print("STABLE MULTI-DETECTION FALLBACK RECOVERY AUDIT")
    print("=" * 100)
    print(f"Startup review       : {review_csv.resolve()}")
    print(f"Fallback recordings  : {len(targets)}")
    print("Detector             : unchanged RhythmMamba OpenCV Haar cascade")
    print("Per-frame selection  : unchanged official largest-width candidate")
    print(f"Minimum width        : {MIN_FACE_WIDTH_FRACTION:.0%} of frame width")
    print(f"Stable confirmation  : {STABLE_CONFIRMATION_FRAMES} consecutive frames")
    print(f"Consistency          : IoU >= {MIN_IOU:.2f}; width ratio {MIN_WIDTH_RATIO:.2f}–{MAX_WIDTH_RATIO:.2f}")
    print("Cache writing        : DISABLED")
    print(f"Output               : {output.resolve()}")

    grouped: dict[str, list[str]] = {}
    for target in targets:
        grouped.setdefault(target["dataset"], []).append(target["source_id"])

    rows: list[dict[str, object]] = []
    tiles: list[np.ndarray] = []
    for dataset, source_ids in grouped.items():
        lookup = _recording_lookup(dataset)
        print("-" * 100)
        print(f"{dataset}: {len(source_ids)} recordings")
        for source_id in source_ids:
            if source_id not in lookup:
                raise KeyError(f"Could not find {dataset}/{source_id}")
            row, tile = _audit_recording(dataset, lookup[source_id])
            rows.append(row)
            tiles.append(tile)
            print(
                f"{dataset:10s} {source_id:12s} | {row['status']:6s} "
                f"| candidate={str(row['recovery_candidate_frame']):>5s} "
                f"| applied={str(row['recovery_applied_frame']):>5s} "
                f"| detections={row['detection_count_at_recovery']}"
            )

    summary_csv = output / "STABLE_FALLBACK_RECOVERY_SUMMARY.csv"
    summary_json = output / "STABLE_FALLBACK_RECOVERY_SUMMARY.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    page_count = _write_contact_pages(tiles, output)
    counts = {
        status: sum(row["status"] == status for row in rows)
        for status in ("PASS", "REVIEW", "FAIL")
    }
    summary_json.write_text(
        json.dumps(
            {
                "settings": {
                    "minimum_width_fraction": MIN_FACE_WIDTH_FRACTION,
                    "stable_confirmation_frames": STABLE_CONFIRMATION_FRAMES,
                    "minimum_iou": MIN_IOU,
                    "minimum_width_ratio": MIN_WIDTH_RATIO,
                    "maximum_width_ratio": MAX_WIDTH_RATIO,
                },
                "startup_review_csv": str(review_csv.resolve()),
                "status_counts": counts,
                "contact_pages": page_count,
                "rows": rows,
            },
            indent=2,
            allow_nan=True,
        ),
        encoding="utf-8",
    )

    print("=" * 100)
    print("STABLE FALLBACK RECOVERY AUDIT COMPLETED")
    print("=" * 100)
    print(f"PASS   (applied before frame 160): {counts['PASS']}")
    print(f"REVIEW (applied at/after frame 160): {counts['REVIEW']}")
    print(f"FAIL   (no stable recovery)         : {counts['FAIL']}")
    print(f"Summary CSV : {summary_csv.resolve()}")
    print(f"Summary JSON: {summary_json.resolve()}")
    print(f"Contact JPG : {page_count} pages")
    print("No cache, augmentation, manifest, or checkpoint was created or modified.")


if __name__ == "__main__":
    main()
