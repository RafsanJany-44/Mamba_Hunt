"""Audit a conditional face-box reset without changing preprocessing caches.

Place this file in the root of Mamba_Hunt and run:

    python audit_conditional_face_box.py

The script discovers the native datasets through the existing independent
preprocessing adapters.  It compares the verified fixed first-frame box with
an experimental box that is retained while the detected face remains inside
it.  A reset requires three consecutive, unambiguous single-face detections
with less than 80% containment and a plausible face size relative to the
initial detection. Missing, multiple, or implausibly sized detections retain
the current box and break the new-reset confirmation sequence. Every activated
reset remains provisional and can roll back to the previous trusted box.

The first Haar detection is not trusted immediately. The unchanged Haar
detector and official largest-width selection are evaluated over a short
startup window. Candidates smaller than a conservative fraction of the frame
width and frames containing multiple detections are not eligible for startup
trust. The longest unambiguous, temporally stable eligible track becomes the
initial trusted box. Median face width is used only as a tie-breaker. This
prevents a short oversized or ambiguous false detection from replacing a
longer, stable full-face track.

If no startup track is trusted, the true full-frame fallback remains active
until the official largest-width Haar candidate is at least 20% of the frame
width and stays geometrically stable for five consecutive frames. Candidates
from multi-detection frames are allowed in this audited recovery state. The
confirmed 1.5x crop starts on the following frame.

No training data, manifest, checkpoint, or existing result is modified.
"""

from __future__ import annotations

import csv
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from tqdm import tqdm

from Data_Preprocessing.common import Recording
from Data_Preprocessing.dataset_registry import get_adapter
from Data_Preprocessing.settings import (
    BH_RAW_ROOT,
    PURE_RAW_ROOT,
    UBFC_PHYS_RAW_ROOT,
    UBFC_RAW_ROOT,
)


# -----------------------------------------------------------------------------
# Pilot configuration: edit only this section when a different audit is needed.
# -----------------------------------------------------------------------------

OUTPUT_ROOT = Path("results/face_box_audit_safer_reset_size")

# One deterministic motion/quality-oriented recording from each dataset.
# Selection is rule-based so it does not depend on a particular subject number.
DATASETS_TO_AUDIT = ("PURE", "UBFC", "BH", "UBFC_PHYS")
RAW_ROOTS = {
    "PURE": PURE_RAW_ROOT,
    "UBFC": UBFC_RAW_ROOT,
    "BH": BH_RAW_ROOT,
    "UBFC_PHYS": UBFC_PHYS_RAW_ROOT,
}

# A face is considered outside when less than this fraction of its detected
# area lies within the active enlarged crop.
MIN_FACE_COVERAGE = 0.80

# Require persistence to avoid reacting to a single unstable detection.
INVALID_FRAMES_BEFORE_RESET = 3

# Roll back a provisional reset when the previous trusted box is valid and the
# provisional box is invalid for this many consecutive detected frames.
ROLLBACK_CONFIRMATION_FRAMES = 2

# Trust a provisional reset only after this many unambiguous frames in which
# its box contains the selected face.
PROVISIONAL_CONFIRMATION_FRAMES = 3

# Startup trust is the only new behavior in this audit revision. The detector
# and per-frame largest-width candidate remain identical to RhythmMamba.
INITIALIZATION_WINDOW_FRAMES = 60
INITIALIZATION_STABLE_FRAMES = 3
INITIALIZATION_MIN_IOU = 0.50
INITIALIZATION_MIN_WIDTH_RATIO = 0.67
INITIALIZATION_MAX_WIDTH_RATIO = 1.50

# Dataset-wide startup screening of all 435 recordings found a clean gap:
# visually correct startup faces were >= 0.195 of frame width, whereas the
# three visually confirmed false selections were 0.047, 0.063, and 0.125.
# Keep 0.15 as a conservative separator below every observed true face.
INITIALIZATION_MIN_FRAME_WIDTH_RATIO = 0.15

# Audited recovery from a true full-frame startup fallback.
FALLBACK_RECOVERY_CONFIRMATION_FRAMES = 5
FALLBACK_RECOVERY_MIN_FRAME_WIDTH_RATIO = 0.20
FALLBACK_RECOVERY_MIN_IOU = 0.50
FALLBACK_RECOVERY_MIN_WIDTH_RATIO = 0.67
FALLBACK_RECOVERY_MAX_WIDTH_RATIO = 1.50

# Reject obvious false detections whose width differs greatly from the initial
# detected face.  This validates a reset candidate; it does not alter the Haar
# detector or the official largest-width selection rule.
MIN_FACE_WIDTH_RATIO = 0.60
MAX_FACE_WIDTH_RATIO = 1.60

# The official preprocessing enlarges its selected face box by 1.5x.
LARGE_BOX_COEFFICIENT = 1.5

# The proposed rule checks every frame.  Keep this equal to 1 for the experiment.
CHECK_EVERY_N_FRAMES = 1

# The numerical audit covers the complete recording.  Only the comparison video
# is capped to control storage (1,800 frames is about 60 seconds at 30 fps).
WRITE_COMPARISON_VIDEO = True
VIDEO_MAX_FRAMES = 1800
VIDEO_PANEL_WIDTH = 640


FACE_CASCADE_PATH = (
    Path(__file__).resolve().parent
    / "Data_Preprocessing"
    / "assets"
    / "haarcascade_frontalface_default.xml"
)


@dataclass
class AuditSummary:
    dataset: str
    source_id: str
    frame_source: str
    total_frames: int
    checked_frames: int
    detected_frames: int
    missing_detection_frames: int
    multiple_face_frames: int
    implausible_size_frames: int
    reset_count: int
    confirmed_reset_count: int
    rollback_count: int
    initial_recovery_count: int
    initialization_mode: str
    initialization_selected_frame: int
    initialization_track_length: int
    initialization_face_width: int
    fixed_invalid_frames: int
    adaptive_invalid_frames: int
    fixed_mean_coverage: float
    adaptive_mean_coverage: float
    fixed_min_coverage: float
    adaptive_min_coverage: float
    threshold: float
    confirmation_frames: int
    frame_csv: str
    comparison_video: str


def _new_detector() -> cv2.CascadeClassifier:
    if not FACE_CASCADE_PATH.is_file():
        raise FileNotFoundError(f"Face cascade is missing: {FACE_CASCADE_PATH}")
    detector = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))
    if detector.empty():
        raise RuntimeError(f"OpenCV could not load: {FACE_CASCADE_PATH}")
    return detector


def _select_largest_face(
    detector: cv2.CascadeClassifier,
    frame_rgb: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    """Use the same largest-width selection rule as the verified loader."""
    detections = detector.detectMultiScale(frame_rgb)
    count = int(len(detections))
    if count == 0:
        return None, 0
    if count == 1:
        return np.asarray(detections[0], dtype=int), 1
    widths = np.asarray(detections)[:, 2]
    return np.asarray(detections[int(np.argmax(widths))], dtype=int), count


def _expand_box(box: np.ndarray, frame_shape: tuple[int, ...]) -> np.ndarray:
    """Reproduce the official 1.5x face-box expansion and clip it safely."""
    x, y, width, height = np.asarray(box, dtype=np.float64)
    x = max(0.0, x - (LARGE_BOX_COEFFICIENT - 1.0) * width / 2.0)
    y = max(0.0, y - (LARGE_BOX_COEFFICIENT - 1.0) * height / 2.0)
    width *= LARGE_BOX_COEFFICIENT
    height *= LARGE_BOX_COEFFICIENT
    frame_height, frame_width = frame_shape[:2]
    x1 = int(np.clip(round(x), 0, frame_width - 1))
    y1 = int(np.clip(round(y), 0, frame_height - 1))
    x2 = int(np.clip(round(x + width), x1 + 1, frame_width))
    y2 = int(np.clip(round(y + height), y1 + 1, frame_height))
    return np.asarray([x1, y1, x2 - x1, y2 - y1], dtype=int)


def _full_frame_box(frame: np.ndarray) -> np.ndarray:
    return np.asarray([0, 0, frame.shape[1], frame.shape[0]], dtype=int)


def _coverage(face: np.ndarray | None, crop: np.ndarray) -> float:
    """Fraction of detected face area contained in a crop box."""
    if face is None:
        return float("nan")
    fx, fy, fw, fh = map(float, face)
    cx, cy, cw, ch = map(float, crop)
    intersection_width = max(0.0, min(fx + fw, cx + cw) - max(fx, cx))
    intersection_height = max(0.0, min(fy + fh, cy + ch) - max(fy, cy))
    face_area = max(fw * fh, 1.0)
    return float((intersection_width * intersection_height) / face_area)


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Intersection over union for two raw Haar boxes."""
    ax, ay, aw, ah = map(float, first)
    bx, by, bw, bh = map(float, second)
    intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = intersection_width * intersection_height
    union = max(aw * ah + bw * bh - intersection, 1.0)
    return float(intersection / union)


def _startup_candidates_consistent(first: np.ndarray, second: np.ndarray) -> bool:
    first_width = max(float(first[2]), 1.0)
    width_ratio = float(second[2]) / first_width
    return (
        INITIALIZATION_MIN_WIDTH_RATIO
        <= width_ratio
        <= INITIALIZATION_MAX_WIDTH_RATIO
        and _box_iou(first, second) >= INITIALIZATION_MIN_IOU
    )


def _fallback_recovery_candidates_consistent(
    first: np.ndarray,
    second: np.ndarray,
) -> bool:
    first_width = max(float(first[2]), 1.0)
    width_ratio = float(second[2]) / first_width
    return (
        FALLBACK_RECOVERY_MIN_WIDTH_RATIO
        <= width_ratio
        <= FALLBACK_RECOVERY_MAX_WIDTH_RATIO
        and _box_iou(first, second) >= FALLBACK_RECOVERY_MIN_IOU
    )


def _select_trusted_initial_face(
    detections: list[tuple[np.ndarray | None, int]],
    frame_width: int,
) -> tuple[np.ndarray | None, int, int, str]:
    """Select the longest plausible stable track without changing Haar output."""
    if frame_width <= 0:
        raise ValueError(f"frame_width must be positive, got {frame_width}")

    tracks: list[list[tuple[int, np.ndarray]]] = []
    current: list[tuple[int, np.ndarray]] = []

    def finish_current() -> None:
        nonlocal current
        if current:
            tracks.append(current)
            current = []

    for frame_index, (face, count) in enumerate(detections):
        if face is None or count != 1:
            finish_current()
            continue
        candidate = np.asarray(face, dtype=int)
        if float(candidate[2]) / float(frame_width) < INITIALIZATION_MIN_FRAME_WIDTH_RATIO:
            finish_current()
            continue
        if current and _startup_candidates_consistent(current[-1][1], candidate):
            current.append((frame_index, candidate))
        else:
            finish_current()
            current = [(frame_index, candidate)]
    finish_current()

    stable = [track for track in tracks if len(track) >= INITIALIZATION_STABLE_FRAMES]
    if stable:
        winner = max(
            stable,
            key=lambda track: (
                len(track),
                float(np.median([item[1][2] for item in track])),
            ),
        )
        boxes = np.asarray([item[1] for item in winner], dtype=float)
        median_box = np.median(boxes, axis=0)
        scale = np.maximum(median_box[2:], 1.0)
        distances = np.sum(
            np.abs(boxes[:, :2] - median_box[:2]) / scale
            + np.abs(boxes[:, 2:] - median_box[2:]) / scale,
            axis=1,
        )
        selected_index = int(np.argmin(distances))
        frame_index, selected = winner[selected_index]
        return (
            selected.copy(),
            frame_index,
            len(winner),
            "longest_plausible_stable_startup_track",
        )

    first_face = detections[0][0] if detections else None
    first_count = detections[0][1] if detections else 0
    if (
        first_face is not None
        and first_count == 1
        and float(first_face[2]) / float(frame_width)
        >= INITIALIZATION_MIN_FRAME_WIDTH_RATIO
    ):
        return (
            np.asarray(first_face, dtype=int).copy(),
            0,
            1,
            "plausible_frame_zero_fallback",
        )
    # A full-frame crop is safer than trusting an isolated or implausibly
    # small detection. It also preserves the released loader's no-face
    # fallback behavior.
    return None, -1, 0, "official_full_frame_fallback"


def _box_fields(prefix: str, box: np.ndarray | None) -> dict[str, int | str]:
    if box is None:
        return {f"{prefix}_{name}": "" for name in ("x", "y", "w", "h")}
    return dict(zip((f"{prefix}_x", f"{prefix}_y", f"{prefix}_w", f"{prefix}_h"), map(int, box)))


def _choose_recording(dataset: str, recordings: list[Recording]) -> Recording:
    """Choose one deterministic pilot recording with a useful condition."""
    if not recordings:
        raise RuntimeError(f"No recordings discovered for {dataset}")

    if dataset == "PURE":
        # PURE sequence 05/06 recordings contain deliberate head motion.
        preferred = [r for r in recordings if r.source_id.endswith(("-05", "-06"))]
        return preferred[0] if preferred else recordings[0]
    if dataset == "BH":
        preferred = [r for r in recordings if dict(r.metadata).get("condition") == "low"]
        return preferred[0] if preferred else recordings[0]
    if dataset == "UBFC_PHYS":
        preferred = [r for r in recordings if dict(r.metadata).get("task") == "T3"]
        return preferred[0] if preferred else recordings[0]
    return recordings[0]


@contextmanager
def _open_rgb_frames(recording: Recording) -> Iterator[tuple[Iterator[np.ndarray], float]]:
    """Open native PNG sequences or AVI/video files without preprocessing."""
    source = Path(recording.frame_source)
    if source.is_dir():
        paths = sorted(source.glob("*.png"))
        if not paths:
            paths = sorted(source.glob("Frame_*.png"))
        if paths:
            def image_iterator() -> Iterator[np.ndarray]:
                for path in paths:
                    frame_bgr = cv2.imread(str(path))
                    if frame_bgr is None:
                        raise RuntimeError(f"OpenCV could not read {path}")
                    yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            yield image_iterator(), 30.0
            return

        # TokyoTech stores one recording as nine consecutive AVI segments.
        video_paths = sorted(source.glob("*.avi"))
        if not video_paths:
            raise FileNotFoundError(f"No PNG frames or AVI segments found in {source}")
        first_capture = cv2.VideoCapture(str(video_paths[0]))
        fps = float(first_capture.get(cv2.CAP_PROP_FPS))
        first_capture.release()
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        def segmented_video_iterator() -> Iterator[np.ndarray]:
            for video_path in video_paths:
                capture = cv2.VideoCapture(str(video_path))
                try:
                    while True:
                        success, frame_bgr = capture.read()
                        if not success:
                            break
                        yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                finally:
                    capture.release()

        yield segmented_video_iterator(), fps
        return

    capture = cv2.VideoCapture(str(source))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    def video_iterator() -> Iterator[np.ndarray]:
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break
            yield cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    try:
        yield video_iterator(), fps
    finally:
        capture.release()


def _draw_box(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int], label: str) -> None:
    x, y, width, height = map(int, box)
    cv2.rectangle(image, (x, y), (x + width, y + height), color, 2)
    cv2.putText(
        image,
        label,
        (max(5, x), max(20, y - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def _video_panel(
    frame_rgb: np.ndarray,
    fixed_box: np.ndarray,
    adaptive_box: np.ndarray,
    detected_face: np.ndarray | None,
    frame_index: int,
    fixed_coverage: float,
    adaptive_coverage: float,
    reset_scheduled: bool,
    previous_trusted_box: np.ndarray | None,
    provisional: bool,
    rollback_scheduled: bool,
) -> np.ndarray:
    fixed = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    adaptive = fixed.copy()
    _draw_box(fixed, fixed_box, (0, 0, 255), "Fixed first-frame box")
    _draw_box(adaptive, adaptive_box, (0, 200, 0), "Conditional box")
    if previous_trusted_box is not None:
        _draw_box(adaptive, previous_trusted_box, (255, 120, 0), "Previous trusted")
    if detected_face is not None:
        _draw_box(fixed, detected_face, (0, 255, 255), "Detected face")
        _draw_box(adaptive, detected_face, (0, 255, 255), "Detected face")

    fixed_text = f"frame={frame_index} coverage={fixed_coverage:.3f}"
    adaptive_text = f"frame={frame_index} coverage={adaptive_coverage:.3f}"
    if reset_scheduled:
        adaptive_text += "  RESET NEXT FRAME"
    elif rollback_scheduled:
        adaptive_text += "  ROLLBACK NEXT FRAME"
    elif provisional:
        adaptive_text += "  PROVISIONAL"
    cv2.putText(fixed, fixed_text, (10, fixed.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(adaptive, adaptive_text, (10, adaptive.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    target_height = max(1, int(fixed.shape[0] * VIDEO_PANEL_WIDTH / fixed.shape[1]))
    fixed = cv2.resize(fixed, (VIDEO_PANEL_WIDTH, target_height), interpolation=cv2.INTER_AREA)
    adaptive = cv2.resize(adaptive, (VIDEO_PANEL_WIDTH, target_height), interpolation=cv2.INTER_AREA)
    return np.concatenate((fixed, adaptive), axis=1)


def audit_recording(dataset: str, recording: Recording) -> AuditSummary:
    detector = _new_detector()
    safe_id = recording.source_id.replace("/", "_").replace(" ", "_")
    stem = f"{dataset}_{safe_id}"
    frame_csv = OUTPUT_ROOT / f"{stem}_FRAME_AUDIT.csv"
    video_path = OUTPUT_ROOT / f"{stem}_FIXED_VS_CONDITIONAL.mp4"

    rows: list[dict[str, object]] = []
    fixed_coverages: list[float] = []
    adaptive_coverages: list[float] = []
    invalid_streak = 0
    reset_count = 0
    confirmed_reset_count = 0
    rollback_count = 0
    recovery_count = 0
    multiple_count = 0
    implausible_size_count = 0
    detected_count = 0
    checked_count = 0
    writer: cv2.VideoWriter | None = None

    with _open_rgb_frames(recording) as (frames, fps):
        iterator = iter(frames)
        startup_frames: list[np.ndarray] = []
        startup_detections: list[tuple[np.ndarray | None, int]] = []
        for _ in range(INITIALIZATION_WINDOW_FRAMES):
            try:
                startup_frame = np.asarray(next(iterator))
            except StopIteration:
                break
            startup_frames.append(startup_frame)
            startup_detections.append(_select_largest_face(detector, startup_frame))
        if not startup_frames:
            raise RuntimeError(f"Empty recording: {recording.frame_source}")

        first = startup_frames[0]
        first_face, first_count = startup_detections[0]
        trusted_face, trusted_frame, trusted_track_length, initialization_mode = (
            _select_trusted_initial_face(startup_detections, first.shape[1])
        )
        initial_detection_found = trusted_face is not None
        initial_face_width = float(trusted_face[2]) if trusted_face is not None else None
        fixed_box = (
            _expand_box(first_face, first.shape)
            if first_face is not None
            else _full_frame_box(first)
        )
        adaptive_box = (
            _expand_box(trusted_face, first.shape)
            if trusted_face is not None
            else _full_frame_box(first)
        )
        pending_box: np.ndarray | None = None
        provisional_previous_box: np.ndarray | None = None
        provisional_confirm_streak = 0
        provisional_rollback_streak = 0
        fallback_recovery_track: list[np.ndarray] = []

        def all_frames() -> Iterator[
            tuple[int, np.ndarray, tuple[np.ndarray | None, int] | None]
        ]:
            for number, (item, detection) in enumerate(
                zip(startup_frames, startup_detections)
            ):
                yield number, item, detection
            for number, item in enumerate(iterator, start=len(startup_frames)):
                yield number, np.asarray(item), None

        for frame_index, frame_rgb, cached_detection in tqdm(
            all_frames(), desc=f"Audit {stem}"
        ):
            if pending_box is not None:
                adaptive_box = pending_box
                pending_box = None

            should_check = frame_index % CHECK_EVERY_N_FRAMES == 0
            if should_check:
                checked_count += 1
                if cached_detection is not None:
                    face, detection_count = cached_detection
                else:
                    face, detection_count = _select_largest_face(detector, frame_rgb)
            else:
                face, detection_count = None, 0

            detected = face is not None
            if detected:
                detected_count += 1
            if detection_count > 1:
                multiple_count += 1

            fixed_coverage = _coverage(face, fixed_box)
            adaptive_coverage = _coverage(face, adaptive_box)
            reset_scheduled = False
            rollback_scheduled = False
            reset_confirmed = False
            reset_reason = ""
            face_width_ratio: float | None = None
            face_size_plausible = False
            if detected and initial_face_width is not None:
                face_width_ratio = float(face[2]) / initial_face_width
                face_size_plausible = (
                    MIN_FACE_WIDTH_RATIO
                    <= face_width_ratio
                    <= MAX_FACE_WIDTH_RATIO
                )
            reset_eligible = (
                detected
                and detection_count == 1
                and (initial_face_width is None or face_size_plausible)
            )
            reset_block_reason = ""
            previous_box_for_row = (
                None
                if provisional_previous_box is None
                else provisional_previous_box.copy()
            )
            previous_coverage = (
                float("nan")
                if previous_box_for_row is None or not detected
                else _coverage(face, previous_box_for_row)
            )

            if detected:
                fixed_coverages.append(fixed_coverage)
                adaptive_coverages.append(adaptive_coverage)

                if provisional_previous_box is not None:
                    # Multiple detections cannot confirm another reset, but
                    # the unchanged largest-width selection may disprove a
                    # provisional box and restore the previous trusted box.
                    if not face_size_plausible:
                        provisional_confirm_streak = 0
                        provisional_rollback_streak = 0
                        reset_block_reason = "implausible_face_size_provisional_hold"
                        implausible_size_count += 1
                    elif (
                        previous_coverage >= MIN_FACE_COVERAGE
                        and adaptive_coverage < MIN_FACE_COVERAGE
                    ):
                        provisional_rollback_streak += 1
                        provisional_confirm_streak = 0
                        reset_block_reason = "previous_box_wins_provisional_check"
                        if provisional_rollback_streak >= ROLLBACK_CONFIRMATION_FRAMES:
                            pending_box = provisional_previous_box.copy()
                            provisional_previous_box = None
                            provisional_rollback_streak = 0
                            provisional_confirm_streak = 0
                            rollback_count += 1
                            rollback_scheduled = True
                            reset_reason = "false_reset_rollback"
                    else:
                        provisional_rollback_streak = 0
                        if (
                            detection_count == 1
                            and adaptive_coverage >= MIN_FACE_COVERAGE
                        ):
                            provisional_confirm_streak += 1
                            if (
                                provisional_confirm_streak
                                >= PROVISIONAL_CONFIRMATION_FRAMES
                            ):
                                provisional_previous_box = None
                                provisional_confirm_streak = 0
                                confirmed_reset_count += 1
                                reset_confirmed = True
                                reset_reason = "provisional_reset_confirmed"
                        else:
                            provisional_confirm_streak = 0
                            if detection_count > 1:
                                reset_block_reason = "multiple_detections_provisional_hold"
                            elif adaptive_coverage < MIN_FACE_COVERAGE:
                                reset_block_reason = "ambiguous_provisional_hold"
                # If startup trust failed, retain full-frame until the audited
                # stable recovery rule is satisfied. The official largest-
                # width candidate may participate on multi-detection frames.
                elif not initial_detection_found:
                    if (
                        float(face[2]) / float(frame_rgb.shape[1])
                        < FALLBACK_RECOVERY_MIN_FRAME_WIDTH_RATIO
                    ):
                        fallback_recovery_track.clear()
                        invalid_streak = 0
                        reset_eligible = False
                        reset_block_reason = (
                            "implausibly_small_initial_recovery_keep_full_frame"
                        )
                        implausible_size_count += 1
                    else:
                        candidate = np.asarray(face, dtype=int)
                        if (
                            fallback_recovery_track
                            and _fallback_recovery_candidates_consistent(
                                fallback_recovery_track[0], candidate
                            )
                            and _fallback_recovery_candidates_consistent(
                                fallback_recovery_track[-1], candidate
                            )
                        ):
                            fallback_recovery_track.append(candidate.copy())
                        else:
                            fallback_recovery_track = [candidate.copy()]
                        invalid_streak = 0
                        reset_eligible = (
                            len(fallback_recovery_track)
                            >= FALLBACK_RECOVERY_CONFIRMATION_FRAMES
                        )
                        if reset_eligible:
                            pending_box = _expand_box(candidate, frame_rgb.shape)
                            initial_detection_found = True
                            initial_face_width = float(candidate[2])
                            face_width_ratio = 1.0
                            face_size_plausible = True
                            reset_scheduled = True
                            reset_reason = "stable_full_frame_fallback_recovery"
                            recovery_count += 1
                            fallback_recovery_track.clear()
                        else:
                            reset_block_reason = (
                                "stable_fallback_recovery_confirmation_pending"
                            )
                # Outside full-frame recovery, the verified reset rule still
                # requires exactly one detected face.
                elif detection_count > 1:
                    invalid_streak = 0
                    reset_block_reason = "multiple_detections_keep_current_box"
                elif not face_size_plausible:
                    invalid_streak = 0
                    reset_block_reason = "implausible_face_size_keep_current_box"
                    implausible_size_count += 1
                elif adaptive_coverage < MIN_FACE_COVERAGE:
                    invalid_streak += 1
                    if invalid_streak >= INVALID_FRAMES_BEFORE_RESET:
                        provisional_previous_box = adaptive_box.copy()
                        pending_box = _expand_box(face, frame_rgb.shape)
                        reset_scheduled = True
                        reset_reason = "provisional_persistent_low_coverage"
                        reset_count += 1
                        invalid_streak = 0
                else:
                    invalid_streak = 0
            else:
                # Missing detections never move the box and cannot contribute
                # to the required run of consecutive valid candidates.
                invalid_streak = 0
                if not initial_detection_found:
                    fallback_recovery_track.clear()
                provisional_confirm_streak = 0
                provisional_rollback_streak = 0
                if should_check:
                    reset_block_reason = (
                        "no_detection_provisional_hold"
                        if provisional_previous_box is not None
                        else "no_detection_keep_current_box"
                    )

            row: dict[str, object] = {
                "dataset": dataset,
                "source_id": recording.source_id,
                "frame_index": frame_index,
                "checked": int(should_check),
                "detection_found": int(detected),
                "detection_count": detection_count,
                "fixed_coverage": "" if not detected else fixed_coverage,
                "adaptive_coverage": "" if not detected else adaptive_coverage,
                "fixed_valid": "" if not detected else int(fixed_coverage >= MIN_FACE_COVERAGE),
                "adaptive_valid": "" if not detected else int(adaptive_coverage >= MIN_FACE_COVERAGE),
                "invalid_streak": invalid_streak,
                "reset_eligible": int(reset_eligible),
                "face_width_ratio_to_initial": (
                    "" if face_width_ratio is None else face_width_ratio
                ),
                "face_size_plausible": (
                    "" if not detected or initial_face_width is None
                    else int(face_size_plausible)
                ),
                "reset_block_reason": reset_block_reason,
                "reset_scheduled_for_next_frame": int(reset_scheduled),
                "rollback_scheduled_for_next_frame": int(rollback_scheduled),
                "reset_confirmed": int(reset_confirmed),
                "provisional_state": int(provisional_previous_box is not None),
                "provisional_confirm_streak": provisional_confirm_streak,
                "provisional_rollback_streak": provisional_rollback_streak,
                "previous_trusted_coverage": (
                    "" if not np.isfinite(previous_coverage) else previous_coverage
                ),
                "reset_reason": reset_reason,
                "initialization_mode": initialization_mode,
                "initialization_selected_frame": trusted_frame,
                "initialization_track_length": trusted_track_length,
                "initialization_face_width": (
                    "" if trusted_face is None else int(trusted_face[2])
                ),
            }
            row.update(_box_fields("detected_face", face))
            row.update(_box_fields("fixed_box", fixed_box))
            row.update(_box_fields("adaptive_box", adaptive_box))
            row.update(_box_fields("previous_trusted_box", previous_box_for_row))
            row.update(_box_fields("next_adaptive_box", pending_box))
            rows.append(row)

            if WRITE_COMPARISON_VIDEO and frame_index < VIDEO_MAX_FRAMES:
                display_fixed = fixed_coverage if detected else float("nan")
                display_adaptive = adaptive_coverage if detected else float("nan")
                panel = _video_panel(
                    frame_rgb,
                    fixed_box,
                    adaptive_box,
                    face,
                    frame_index,
                    display_fixed,
                    display_adaptive,
                    reset_scheduled,
                    previous_box_for_row,
                    provisional_previous_box is not None,
                    rollback_scheduled,
                )
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(video_path),
                        fourcc,
                        fps,
                        (panel.shape[1], panel.shape[0]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not create comparison video: {video_path}")
                writer.write(panel)

    if writer is not None:
        writer.release()

    if not rows:
        raise RuntimeError(f"No frames audited for {recording.source_id}")
    with frame_csv.open("w", newline="", encoding="utf-8") as handle:
        writer_csv = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    fixed_array = np.asarray(fixed_coverages, dtype=float)
    adaptive_array = np.asarray(adaptive_coverages, dtype=float)
    return AuditSummary(
        dataset=dataset,
        source_id=recording.source_id,
        frame_source=recording.frame_source,
        total_frames=len(rows),
        checked_frames=checked_count,
        detected_frames=detected_count,
        missing_detection_frames=checked_count - detected_count,
        multiple_face_frames=multiple_count,
        implausible_size_frames=implausible_size_count,
        reset_count=reset_count,
        confirmed_reset_count=confirmed_reset_count,
        rollback_count=rollback_count,
        initial_recovery_count=recovery_count,
        initialization_mode=initialization_mode,
        initialization_selected_frame=trusted_frame,
        initialization_track_length=trusted_track_length,
        initialization_face_width=(0 if trusted_face is None else int(trusted_face[2])),
        fixed_invalid_frames=int(np.sum(fixed_array < MIN_FACE_COVERAGE)),
        adaptive_invalid_frames=int(np.sum(adaptive_array < MIN_FACE_COVERAGE)),
        fixed_mean_coverage=float(np.mean(fixed_array)) if fixed_array.size else float("nan"),
        adaptive_mean_coverage=float(np.mean(adaptive_array)) if adaptive_array.size else float("nan"),
        fixed_min_coverage=float(np.min(fixed_array)) if fixed_array.size else float("nan"),
        adaptive_min_coverage=float(np.min(adaptive_array)) if adaptive_array.size else float("nan"),
        threshold=MIN_FACE_COVERAGE,
        confirmation_frames=INVALID_FRAMES_BEFORE_RESET,
        frame_csv=str(frame_csv.resolve()),
        comparison_video=str(video_path.resolve()) if WRITE_COMPARISON_VIDEO else "",
    )


def main() -> None:
    if CHECK_EVERY_N_FRAMES != 1:
        raise RuntimeError("This experiment requires CHECK_EVERY_N_FRAMES = 1")
    if not (0.0 < MIN_FACE_COVERAGE <= 1.0):
        raise ValueError("MIN_FACE_COVERAGE must be in (0, 1]")
    if INVALID_FRAMES_BEFORE_RESET < 1:
        raise ValueError("INVALID_FRAMES_BEFORE_RESET must be at least 1")
    if ROLLBACK_CONFIRMATION_FRAMES < 1:
        raise ValueError("ROLLBACK_CONFIRMATION_FRAMES must be at least 1")
    if PROVISIONAL_CONFIRMATION_FRAMES < 1:
        raise ValueError("PROVISIONAL_CONFIRMATION_FRAMES must be at least 1")
    if INITIALIZATION_WINDOW_FRAMES < INITIALIZATION_STABLE_FRAMES:
        raise ValueError(
            "INITIALIZATION_WINDOW_FRAMES must be at least "
            "INITIALIZATION_STABLE_FRAMES"
        )
    if INITIALIZATION_STABLE_FRAMES < 2:
        raise ValueError("INITIALIZATION_STABLE_FRAMES must be at least 2")
    if not 0.0 < INITIALIZATION_MIN_IOU <= 1.0:
        raise ValueError("INITIALIZATION_MIN_IOU must be in (0, 1]")
    if FALLBACK_RECOVERY_CONFIRMATION_FRAMES < 2:
        raise ValueError(
            "FALLBACK_RECOVERY_CONFIRMATION_FRAMES must be at least 2"
        )
    if not 0.0 < FALLBACK_RECOVERY_MIN_FRAME_WIDTH_RATIO <= 1.0:
        raise ValueError(
            "FALLBACK_RECOVERY_MIN_FRAME_WIDTH_RATIO must be in (0, 1]"
        )
    if not 0.0 < FALLBACK_RECOVERY_MIN_IOU <= 1.0:
        raise ValueError("FALLBACK_RECOVERY_MIN_IOU must be in (0, 1]")
    if not 0.0 < FALLBACK_RECOVERY_MIN_WIDTH_RATIO <= 1.0:
        raise ValueError(
            "FALLBACK_RECOVERY_MIN_WIDTH_RATIO must be in (0, 1]"
        )
    if FALLBACK_RECOVERY_MAX_WIDTH_RATIO < 1.0:
        raise ValueError(
            "FALLBACK_RECOVERY_MAX_WIDTH_RATIO must be at least 1"
        )
    if not (0.0 < MIN_FACE_WIDTH_RATIO <= 1.0):
        raise ValueError("MIN_FACE_WIDTH_RATIO must be in (0, 1]")
    if MAX_FACE_WIDTH_RATIO < 1.0:
        raise ValueError("MAX_FACE_WIDTH_RATIO must be at least 1")
    if MIN_FACE_WIDTH_RATIO > MAX_FACE_WIDTH_RATIO:
        raise ValueError("Face-width ratio limits are reversed")

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: list[AuditSummary] = []

    print("=" * 88)
    print("SAFER CONDITIONAL FACE-BOX AUDIT — NO CACHE OR MODEL MODIFICATION")
    print("=" * 88)
    print(f"Coverage threshold : {MIN_FACE_COVERAGE:.0%}")
    print(f"Confirmation frames: {INVALID_FRAMES_BEFORE_RESET}")
    print(f"Rollback frames    : {ROLLBACK_CONFIRMATION_FRAMES}")
    print(f"Provisional confirm: {PROVISIONAL_CONFIRMATION_FRAMES}")
    print(
        "Startup trust       : longest unambiguous plausible stable Haar track over "
        f"{INITIALIZATION_WINDOW_FRAMES} frames"
    )
    print(
        "Startup stability   : "
        f"{INITIALIZATION_STABLE_FRAMES} frames, "
        f"IoU >= {INITIALIZATION_MIN_IOU:.2f}"
    )
    print(
        "Startup size gate   : raw Haar width >= "
        f"{INITIALIZATION_MIN_FRAME_WIDTH_RATIO:.0%} of frame width"
    )
    print(
        "Fallback recovery  : largest-width Haar candidate >= "
        f"{FALLBACK_RECOVERY_MIN_FRAME_WIDTH_RATIO:.0%} width for "
        f"{FALLBACK_RECOVERY_CONFIRMATION_FRAMES} stable frames"
    )
    print("Ongoing reset       : exactly one detected face")
    print(
        "Face-size range    : "
        f"{MIN_FACE_WIDTH_RATIO:.2f}–{MAX_FACE_WIDTH_RATIO:.2f}x initial width"
    )
    print("Rejected candidate  : retain box and clear confirmation streak")
    print("Check frequency    : every frame")
    print(f"Output directory   : {OUTPUT_ROOT.resolve()}")

    for dataset in DATASETS_TO_AUDIT:
        root = Path(RAW_ROOTS[dataset]).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"{dataset} raw root is missing: {root}")
        adapter = get_adapter(dataset)
        recordings = adapter.discover(root)
        recording = _choose_recording(dataset, recordings)
        print("-" * 88)
        print(f"{dataset}: selected {recording.source_id} from {len(recordings)} recordings")
        summaries.append(audit_recording(dataset, recording))

    summary_rows = [asdict(item) for item in summaries]
    summary_csv = OUTPUT_ROOT / "FACE_BOX_AUDIT_SUMMARY.csv"
    summary_json = OUTPUT_ROOT / "FACE_BOX_AUDIT_SUMMARY.json"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    summary_json.write_text(json.dumps(summary_rows, indent=2, allow_nan=True), encoding="utf-8")

    print("=" * 88)
    print("CONDITIONAL FACE-BOX AUDIT COMPLETED")
    print("=" * 88)
    for item in summaries:
        print(
            f"{item.dataset:10s} {item.source_id:12s} | frames={item.total_frames:5d} "
            f"| provisional/confirmed/rollback={item.reset_count:3d}/"
            f"{item.confirmed_reset_count:3d}/{item.rollback_count:3d} "
            f"| invalid fixed/adaptive="
            f"{item.fixed_invalid_frames}/{item.adaptive_invalid_frames}"
        )
    print(f"Summary CSV : {summary_csv.resolve()}")
    print(f"Summary JSON: {summary_json.resolve()}")
    print("Existing preprocessing caches and checkpoints were not modified.")


if __name__ == "__main__":
    main()
