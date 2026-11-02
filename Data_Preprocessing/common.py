"""Shared preprocessing operations derived from the official data loaders.

The detector, largest-width per-frame selection, 1.5x expansion, recording
standardization, and 160-frame chunking remain aligned with RhythmMamba.  This
experimental branch changes only face-box initialization and conditional reset:
it selects a trusted startup track, uses audited stable recovery from a true
full-frame fallback, and retains the audited safe rollback rule.
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

try:
    from .settings import (
        DATASET_SETTINGS,
        MAX_WORKERS,
        OVERWRITE_EXISTING,
        RUN_MODE,
        SMOKE_RECORDINGS_PER_DATASET,
        TRANSFORM,
        cache_name,
        selected_cache_root,
    )
except ImportError:
    from settings import (
        DATASET_SETTINGS,
        MAX_WORKERS,
        OVERWRITE_EXISTING,
        RUN_MODE,
        SMOKE_RECORDINGS_PER_DATASET,
        TRANSFORM,
        cache_name,
        selected_cache_root,
    )


PACKAGE_ROOT = Path(__file__).resolve().parent
FACE_CASCADE_PATH = PACKAGE_ROOT / "assets" / "haarcascade_frontalface_default.xml"


@dataclass(frozen=True)
class Recording:
    """One raw video/label pair in a dataset-specific native layout."""

    dataset: str
    source_id: str
    saved_id: str
    frame_source: str
    label_source: str
    subject_id: int | None = None
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ProcessResult:
    dataset: str
    source_id: str
    saved_id: str
    input_files: tuple[str, ...]
    frame_count: int
    label_count: int
    clip_count: int
    reused_existing: bool
    quality: tuple[tuple[str, str], ...] = ()


@dataclass
class FaceBoxStats:
    """Per-recording diagnostics for the conditional face-box experiment."""

    total_frames: int = 0
    detected_frames: int = 0
    missing_detection_frames: int = 0
    multiple_face_frames: int = 0
    implausible_size_frames: int = 0
    reset_count: int = 0
    confirmed_reset_count: int = 0
    rollback_count: int = 0
    initial_recovery_count: int = 0
    initialization_mode: str = ""
    initialization_selected_frame: int = -1
    initialization_track_length: int = 0
    initialization_face_width: int = 0
    fallback_recovery_candidate_frame: int = -1
    fallback_recovery_applied_frame: int = -1
    fallback_recovery_detection_count: int = 0
    fallback_recovery_face_width: int = 0

    def as_quality_fields(self) -> tuple[tuple[str, str], ...]:
        values = {
            "face_box_total_frames": self.total_frames,
            "face_box_detected_frames": self.detected_frames,
            "face_box_missing_detection_frames": self.missing_detection_frames,
            "face_box_multiple_face_frames": self.multiple_face_frames,
            "face_box_implausible_size_frames": self.implausible_size_frames,
            "face_box_reset_count": self.reset_count,
            "face_box_confirmed_reset_count": self.confirmed_reset_count,
            "face_box_rollback_count": self.rollback_count,
            "face_box_initial_recovery_count": self.initial_recovery_count,
            "face_box_initialization_mode": self.initialization_mode,
            "face_box_initialization_selected_frame": self.initialization_selected_frame,
            "face_box_initialization_track_length": self.initialization_track_length,
            "face_box_initialization_face_width": self.initialization_face_width,
            "face_box_fallback_recovery_candidate_frame": (
                self.fallback_recovery_candidate_frame
            ),
            "face_box_fallback_recovery_applied_frame": (
                self.fallback_recovery_applied_frame
            ),
            "face_box_fallback_recovery_detection_count": (
                self.fallback_recovery_detection_count
            ),
            "face_box_fallback_recovery_face_width": (
                self.fallback_recovery_face_width
            ),
        }
        return tuple((key, str(value)) for key, value in values.items())


def resample_ppg(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Match the official PURE PPG interpolation."""
    return np.interp(
        np.linspace(1, signal.shape[0], target_length),
        np.linspace(1, signal.shape[0], signal.shape[0]),
        signal,
    )


def standardized_data(data: np.ndarray) -> np.ndarray:
    """Global video z-score used by the official BaseLoader."""
    data = data - np.mean(data)
    data = data / np.std(data)
    data[np.isnan(data)] = 0
    return data


def standardized_label(label: np.ndarray) -> np.ndarray:
    """Global label z-score used by the official BaseLoader."""
    label = label - np.mean(label)
    label = label / np.std(label)
    label[np.isnan(label)] = 0
    return label


def detect_face(
    frame: np.ndarray,
    use_larger_box: bool,
    larger_box_coefficient: float,
) -> np.ndarray:
    """Run the same Haar-cascade selection used by the official loader."""
    if not FACE_CASCADE_PATH.is_file():
        raise FileNotFoundError(f"Face cascade is missing: {FACE_CASCADE_PATH}")

    detector = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))
    if detector.empty():
        raise RuntimeError(f"OpenCV could not load {FACE_CASCADE_PATH}")

    face_zone = detector.detectMultiScale(frame)
    if len(face_zone) < 1:
        print("Warning: no face detected; using the official fallback crop.")
        # Deliberately preserves the official coordinate ordering.
        face_box = np.asarray([0, 0, frame.shape[0], frame.shape[1]], dtype=np.int64)
    elif len(face_zone) >= 2:
        # The official implementation chooses the detection with largest width.
        coordinate_argmax = np.argmax(face_zone, axis=0)
        face_box = np.asarray(face_zone[coordinate_argmax[2]]).copy()
        print("Warning: multiple faces detected; cropping the largest-width face.")
    else:
        face_box = np.asarray(face_zone[0]).copy()

    if use_larger_box:
        face_box[0] = max(
            0,
            face_box[0]
            - (larger_box_coefficient - 1.0) / 2 * face_box[2],
        )
        face_box[1] = max(
            0,
            face_box[1]
            - (larger_box_coefficient - 1.0) / 2 * face_box[3],
        )
        face_box[2] = larger_box_coefficient * face_box[2]
        face_box[3] = larger_box_coefficient * face_box[3]
    return face_box


def _new_face_detector() -> cv2.CascadeClassifier:
    """Load the same Haar cascade used by the verified fixed-box loader."""
    if not FACE_CASCADE_PATH.is_file():
        raise FileNotFoundError(f"Face cascade is missing: {FACE_CASCADE_PATH}")
    detector = cv2.CascadeClassifier(str(FACE_CASCADE_PATH))
    if detector.empty():
        raise RuntimeError(f"OpenCV could not load {FACE_CASCADE_PATH}")
    return detector


def _detect_largest_raw_face(
    detector: cv2.CascadeClassifier,
    frame: np.ndarray,
) -> tuple[np.ndarray | None, int]:
    """Return the official largest-width detection and the detection count."""
    detections = detector.detectMultiScale(frame)
    count = int(len(detections))
    if count == 0:
        return None, 0
    if count == 1:
        return np.asarray(detections[0], dtype=np.int64), 1
    coordinate_argmax = np.argmax(detections, axis=0)
    return np.asarray(detections[coordinate_argmax[2]], dtype=np.int64), count


def _expand_face_box_like_official(face_box: np.ndarray) -> np.ndarray:
    """Apply the verified official integer 1.5x expansion exactly."""
    box = np.asarray(face_box, dtype=np.int64).copy()
    if TRANSFORM.use_large_face_box:
        coefficient = TRANSFORM.large_box_coefficient
        box[0] = max(0, box[0] - (coefficient - 1.0) / 2 * box[2])
        box[1] = max(0, box[1] - (coefficient - 1.0) / 2 * box[3])
        box[2] = coefficient * box[2]
        box[3] = coefficient * box[3]
    return box


def _official_fallback_box(frame: np.ndarray) -> np.ndarray:
    """Return the true full-frame fallback validated by the startup audit."""
    return np.asarray([0, 0, frame.shape[1], frame.shape[0]], dtype=np.int64)


def _box_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Intersection over union for two raw Haar boxes."""
    ax, ay, aw, ah = map(float, first)
    bx, by, bw, bh = map(float, second)
    intersection_width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    intersection_height = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    intersection = intersection_width * intersection_height
    union = max(aw * ah + bw * bh - intersection, 1.0)
    return float(intersection / union)


def _startup_candidates_consistent(
    first: np.ndarray,
    second: np.ndarray,
) -> bool:
    first_width = max(float(first[2]), 1.0)
    width_ratio = float(second[2]) / first_width
    return (
        TRANSFORM.conditional_initialization_min_width_ratio
        <= width_ratio
        <= TRANSFORM.conditional_initialization_max_width_ratio
        and _box_iou(first, second)
        >= TRANSFORM.conditional_initialization_min_iou
    )


def _fallback_recovery_candidates_consistent(
    first: np.ndarray,
    second: np.ndarray,
) -> bool:
    """Check the audited geometry constraints for fallback recovery."""
    first_width = max(float(first[2]), 1.0)
    width_ratio = float(second[2]) / first_width
    return (
        TRANSFORM.conditional_fallback_recovery_min_width_ratio
        <= width_ratio
        <= TRANSFORM.conditional_fallback_recovery_max_width_ratio
        and _box_iou(first, second)
        >= TRANSFORM.conditional_fallback_recovery_min_iou
    )


def _select_trusted_initial_face(
    detections: list[tuple[np.ndarray | None, int]],
    frame_width: int,
) -> tuple[np.ndarray | None, int, int, str]:
    """Select the longest plausible stable startup face track."""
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
        # Startup trust must be unambiguous. The unchanged Haar detector may
        # return several candidates and the official largest-width choice can
        # be a nose, lower-face region, hand, or background pattern. Such a
        # frame is still recorded for diagnostics but cannot build a trusted
        # startup track.
        if face is None or count != 1:
            finish_current()
            continue
        candidate = np.asarray(face, dtype=np.int64)
        if (
            float(candidate[2]) / float(frame_width)
            < TRANSFORM.conditional_initialization_min_frame_width_ratio
        ):
            finish_current()
            continue
        if current and _startup_candidates_consistent(current[-1][1], candidate):
            current.append((frame_index, candidate))
        else:
            finish_current()
            current = [(frame_index, candidate)]
    finish_current()

    stable = [
        track
        for track in tracks
        if len(track) >= TRANSFORM.conditional_initialization_stable_frames
    ]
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
        >= TRANSFORM.conditional_initialization_min_frame_width_ratio
    ):
        return (
            np.asarray(first_face, dtype=np.int64).copy(),
            0,
            1,
            "plausible_frame_zero_fallback",
        )
    return None, -1, 0, "official_full_frame_fallback"


def _face_coverage(face: np.ndarray, crop: np.ndarray) -> float:
    """Return the fraction of a raw detected face contained in the crop."""
    face_x, face_y, face_width, face_height = map(float, face)
    crop_x, crop_y, crop_width, crop_height = map(float, crop)
    intersection_width = max(
        0.0,
        min(face_x + face_width, crop_x + crop_width) - max(face_x, crop_x),
    )
    intersection_height = max(
        0.0,
        min(face_y + face_height, crop_y + crop_height) - max(face_y, crop_y),
    )
    return float(
        intersection_width
        * intersection_height
        / max(face_width * face_height, 1.0)
    )


class _ConditionalFaceBoxCropper:
    """Stateful locked reset policy using the unchanged Haar detections."""

    def __init__(
        self,
        first_frame: np.ndarray,
        detector: cv2.CascadeClassifier,
        trusted_face: np.ndarray | None,
        initialization_selected_frame: int,
        initialization_track_length: int,
        initialization_mode: str,
    ):
        if TRANSFORM.dynamic_detection:
            raise RuntimeError(
                "Conditional reset requires TRANSFORM.dynamic_detection=False"
            )
        self.detector = detector
        self.frame_width = int(first_frame.shape[1])
        self.stats = FaceBoxStats(
            initialization_mode=initialization_mode,
            initialization_selected_frame=initialization_selected_frame,
            initialization_track_length=initialization_track_length,
            initialization_face_width=(
                0 if trusted_face is None else int(trusted_face[2])
            ),
        )
        self.invalid_streak = 0
        self.initial_face_width: float | None = None
        self.provisional_previous_region: np.ndarray | None = None
        self.provisional_confirm_streak = 0
        self.provisional_rollback_streak = 0
        self.fallback_recovery_track: list[np.ndarray] = []

        if trusted_face is None:
            self.active_region = _official_fallback_box(first_frame)
            self.initial_detection_found = False
        else:
            self.active_region = _expand_face_box_like_official(trusted_face)
            self.initial_face_width = float(trusted_face[2])
            self.initial_detection_found = True

    def _record_detection(self, count: int) -> None:
        self.stats.total_frames += 1
        if count == 0:
            self.stats.missing_detection_frames += 1
        else:
            self.stats.detected_frames += 1
        if count > 1:
            self.stats.multiple_face_frames += 1

    def _candidate_for_next_frame(
        self,
        face: np.ndarray | None,
        count: int,
        frame_index: int,
    ) -> np.ndarray | None:
        # A newly activated reset is provisional. The unchanged Haar largest-
        # width detection may be used to disprove it even when Haar also
        # returns additional faces. Multiple detections still cannot initiate
        # or confirm a new reset.
        if self.provisional_previous_region is not None:
            if face is None:
                self.provisional_confirm_streak = 0
                self.provisional_rollback_streak = 0
                return None

            if self.initial_face_width is None or self.initial_face_width <= 0:
                raise RuntimeError("Initial face-width reference is invalid")
            width_ratio = float(face[2]) / self.initial_face_width
            if not (
                TRANSFORM.conditional_min_face_width_ratio
                <= width_ratio
                <= TRANSFORM.conditional_max_face_width_ratio
            ):
                self.provisional_confirm_streak = 0
                self.provisional_rollback_streak = 0
                self.stats.implausible_size_frames += 1
                return None

            active_coverage = _face_coverage(face, self.active_region)
            previous_coverage = _face_coverage(
                face, self.provisional_previous_region
            )

            if (
                previous_coverage >= TRANSFORM.conditional_min_face_coverage
                and active_coverage < TRANSFORM.conditional_min_face_coverage
            ):
                self.provisional_rollback_streak += 1
                self.provisional_confirm_streak = 0
                if (
                    self.provisional_rollback_streak
                    >= TRANSFORM.conditional_rollback_confirmation_frames
                ):
                    previous = self.provisional_previous_region.copy()
                    self.provisional_previous_region = None
                    self.provisional_rollback_streak = 0
                    self.provisional_confirm_streak = 0
                    self.invalid_streak = 0
                    self.stats.rollback_count += 1
                    return previous
                return None

            self.provisional_rollback_streak = 0
            if (
                count == 1
                and active_coverage >= TRANSFORM.conditional_min_face_coverage
            ):
                self.provisional_confirm_streak += 1
                if (
                    self.provisional_confirm_streak
                    >= TRANSFORM.conditional_provisional_confirmation_frames
                ):
                    self.provisional_previous_region = None
                    self.provisional_confirm_streak = 0
                    self.stats.confirmed_reset_count += 1
            else:
                self.provisional_confirm_streak = 0
            return None

        # If trusted startup initialization failed, retain the true full-frame
        # crop until the audited fallback-recovery rule is satisfied. The
        # unchanged official largest-width candidate may participate even on
        # a multi-detection frame. It must be at least 20% of frame width and
        # remain stable against both the track anchor and previous candidate
        # for five consecutive frames. The returned crop takes effect on the
        # following frame, as with every other state transition.
        if not self.initial_detection_found:
            if face is None:
                self.fallback_recovery_track.clear()
                self.invalid_streak = 0
                return None
            if (
                float(face[2]) / float(self.frame_width)
                < TRANSFORM.conditional_fallback_recovery_min_frame_width_ratio
            ):
                self.fallback_recovery_track.clear()
                self.invalid_streak = 0
                self.stats.implausible_size_frames += 1
                return None

            candidate = np.asarray(face, dtype=np.int64)
            if (
                self.fallback_recovery_track
                and _fallback_recovery_candidates_consistent(
                    self.fallback_recovery_track[0], candidate
                )
                and _fallback_recovery_candidates_consistent(
                    self.fallback_recovery_track[-1], candidate
                )
            ):
                self.fallback_recovery_track.append(candidate.copy())
            else:
                self.fallback_recovery_track = [candidate.copy()]

            if (
                len(self.fallback_recovery_track)
                < TRANSFORM.conditional_fallback_recovery_confirmation_frames
            ):
                self.invalid_streak = 0
                return None

            self.initial_detection_found = True
            self.initial_face_width = float(candidate[2])
            self.fallback_recovery_track.clear()
            self.invalid_streak = 0
            self.stats.initial_recovery_count += 1
            self.stats.fallback_recovery_candidate_frame = int(frame_index)
            self.stats.fallback_recovery_applied_frame = int(frame_index + 1)
            self.stats.fallback_recovery_detection_count = int(count)
            self.stats.fallback_recovery_face_width = int(candidate[2])
            return _expand_face_box_like_official(candidate)

        # Outside full-frame fallback recovery, the previously verified reset
        # policy remains unchanged: missing or multiple detections retain the
        # active box and break the consecutive low-coverage sequence.
        if face is None or count != 1:
            self.invalid_streak = 0
            return None

        if self.initial_face_width is None or self.initial_face_width <= 0:
            raise RuntimeError("Initial face-width reference is invalid")
        width_ratio = float(face[2]) / self.initial_face_width
        if not (
            TRANSFORM.conditional_min_face_width_ratio
            <= width_ratio
            <= TRANSFORM.conditional_max_face_width_ratio
        ):
            self.invalid_streak = 0
            self.stats.implausible_size_frames += 1
            return None

        coverage = _face_coverage(face, self.active_region)
        if coverage >= TRANSFORM.conditional_min_face_coverage:
            self.invalid_streak = 0
            return None

        self.invalid_streak += 1
        if self.invalid_streak < TRANSFORM.conditional_confirmation_frames:
            return None

        self.invalid_streak = 0
        self.stats.reset_count += 1
        self.provisional_previous_region = self.active_region.copy()
        self.provisional_confirm_streak = 0
        self.provisional_rollback_streak = 0
        return _expand_face_box_like_official(face)

    def crop_and_resize(
        self,
        frame: np.ndarray,
        frame_index: int,
        cached_detection: tuple[np.ndarray | None, int] | None = None,
    ) -> np.ndarray:
        frame = np.asarray(frame)
        if cached_detection is not None:
            face, count = cached_detection
        else:
            face, count = _detect_largest_raw_face(self.detector, frame)
        self._record_detection(count)

        # Match the audited algorithm: the current frame uses the current box;
        # a confirmed reset takes effect from the next frame.
        next_region = self._candidate_for_next_frame(face, count, frame_index)
        x, y, width, height = self.active_region
        cropped = frame[
            max(y, 0) : min(y + height, frame.shape[0]),
            max(x, 0) : min(x + width, frame.shape[1]),
        ]
        if cropped.size == 0:
            raise RuntimeError(
                f"Conditional face crop became empty at frame {frame_index}: "
                f"{self.active_region}"
            )
        resized = cv2.resize(
            cropped,
            (TRANSFORM.width, TRANSFORM.height),
            interpolation=cv2.INTER_AREA,
        )
        if next_region is not None:
            self.active_region = next_region
        return resized


def _conditional_crop_resize_frames(
    frames: Any,
    output_dtype: np.dtype | type,
) -> tuple[np.ndarray, FaceBoxStats]:
    iterator = iter(frames)
    startup_frames: list[np.ndarray] = []
    for _ in range(TRANSFORM.conditional_initialization_window_frames):
        try:
            startup_frames.append(np.asarray(next(iterator)))
        except StopIteration:
            break
    if not startup_frames:
        raise RuntimeError("The frame source is empty")
    first = startup_frames[0]
    if first.ndim != 3 or first.shape[-1] != 3:
        raise ValueError(f"Expected RGB [H,W,3] frame, got {first.shape}")

    detector = _new_face_detector()
    startup_detections = [
        _detect_largest_raw_face(detector, frame) for frame in startup_frames
    ]
    trusted_face, selected_frame, track_length, mode = (
        _select_trusted_initial_face(startup_detections, first.shape[1])
    )
    cropper = _ConditionalFaceBoxCropper(
        first,
        detector,
        trusted_face,
        selected_frame,
        track_length,
        mode,
    )
    resized = [
        cropper.crop_and_resize(frame, frame_index, detection)
        for frame_index, (frame, detection) in enumerate(
            zip(startup_frames, startup_detections)
        )
    ]
    for frame_index, frame in enumerate(iterator, start=len(startup_frames)):
        resized.append(cropper.crop_and_resize(np.asarray(frame), frame_index))
    return np.asarray(resized, dtype=output_dtype), cropper.stats


def crop_face_resize(frames: np.ndarray) -> np.ndarray:
    """Crop and resize a complete video using the verified official settings."""
    t = TRANSFORM
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.shape[0] == 0:
        raise ValueError(f"Expected non-empty [T,H,W,3] frames, got {frames.shape}")

    if t.dynamic_detection:
        number_of_detections = ceil(frames.shape[0] / t.detection_frequency)
    else:
        number_of_detections = 1

    face_regions = []
    for index in range(number_of_detections):
        if t.crop_face:
            face_regions.append(
                detect_face(
                    frames[t.detection_frequency * index],
                    t.use_large_face_box,
                    t.large_box_coefficient,
                )
            )
        else:
            face_regions.append([0, 0, frames.shape[1], frames.shape[2]])
    face_regions = np.asarray(face_regions, dtype=int)

    median_region = None
    if t.use_median_face_box:
        median_region = np.median(face_regions, axis=0).astype(int)

    # np.zeros without dtype is intentional: the official cache uses float64.
    resized = np.zeros((frames.shape[0], t.height, t.width, 3))
    for index, frame in enumerate(frames):
        reference_index = index // t.detection_frequency if t.dynamic_detection else 0
        if t.crop_face:
            region = median_region if median_region is not None else face_regions[reference_index]
            x, y, width, height = region
            frame = frame[
                max(y, 0) : min(y + height, frame.shape[0]),
                max(x, 0) : min(x + width, frame.shape[1]),
            ]
            if frame.size == 0:
                raise RuntimeError(f"Face crop became empty at frame {index}: {region}")
        resized[index] = cv2.resize(
            frame,
            (t.width, t.height),
            interpolation=cv2.INTER_AREA,
        )
    return resized


def crop_face_resize_with_stats(
    frames: np.ndarray,
) -> tuple[np.ndarray, FaceBoxStats]:
    """Crop an in-memory recording and return conditional-reset statistics."""
    frames = np.asarray(frames)
    if not TRANSFORM.conditional_face_box_reset:
        return crop_face_resize(frames), FaceBoxStats(total_frames=int(frames.shape[0]))
    if not TRANSFORM.crop_face:
        raise RuntimeError("Conditional face-box reset requires crop_face=True")
    # Preserve the original PURE/UBFC float64 cache behavior.
    return _conditional_crop_resize_frames(frames, np.float64)


def crop_resize_frame_sequence(frames: Any) -> np.ndarray:
    """Crop a frame iterator with one first-frame box and store compact uint8.

    This has the same fixed-box behavior as ``crop_face_resize`` but avoids
    keeping full-resolution long videos in memory.
    """
    iterator = iter(frames)
    try:
        first = np.asarray(next(iterator))
    except StopIteration as error:
        raise RuntimeError("The frame source is empty") from error
    if first.ndim != 3 or first.shape[-1] != 3:
        raise ValueError(f"Expected RGB [H,W,3] frame, got {first.shape}")

    if TRANSFORM.crop_face:
        region = np.asarray(
            detect_face(
                first,
                TRANSFORM.use_large_face_box,
                TRANSFORM.large_box_coefficient,
            ),
            dtype=int,
        )
    else:
        region = np.asarray([0, 0, first.shape[1], first.shape[0]], dtype=int)

    def resize_one(frame: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame)
        if TRANSFORM.crop_face:
            x, y, width, height = region
            frame = frame[
                max(y, 0) : min(y + height, frame.shape[0]),
                max(x, 0) : min(x + width, frame.shape[1]),
            ]
            if frame.size == 0:
                raise RuntimeError(f"Face crop became empty: {region}")
        return cv2.resize(
            frame,
            (TRANSFORM.width, TRANSFORM.height),
            interpolation=cv2.INTER_AREA,
        )

    resized = [resize_one(first)]
    resized.extend(resize_one(frame) for frame in iterator)
    return np.asarray(resized, dtype=np.uint8)


def crop_resize_frame_sequence_with_stats(
    frames: Any,
) -> tuple[np.ndarray, FaceBoxStats]:
    """Crop an iterator and return conditional-reset statistics."""
    if not TRANSFORM.conditional_face_box_reset:
        resized = crop_resize_frame_sequence(frames)
        return resized, FaceBoxStats(total_frames=int(resized.shape[0]))
    if not TRANSFORM.crop_face:
        raise RuntimeError("Conditional face-box reset requires crop_face=True")
    # Long-video adapters intentionally retain the compact uint8 intermediate.
    return _conditional_crop_resize_frames(frames, np.uint8)


def video_frame_iterator(video_path: str | Path):
    """Yield RGB frames from an AVI/video file and always release OpenCV."""
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_MSEC, 0)
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            yield cv2.cvtColor(np.asarray(frame), cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def temporal_resample(
    frames: np.ndarray,
    frame_times: np.ndarray,
    label: np.ndarray,
    label_times: np.ndarray,
    target_fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly align video and waveform to a shared uniform time grid."""
    frames = np.asarray(frames)
    frame_times = np.asarray(frame_times, dtype=np.float64).reshape(-1)
    label = np.asarray(label, dtype=np.float64).reshape(-1)
    label_times = np.asarray(label_times, dtype=np.float64).reshape(-1)
    if frames.shape[0] != frame_times.size or label.size != label_times.size:
        raise ValueError("Sample arrays and timestamp arrays have unequal lengths")
    if frames.shape[0] < 2 or label.size < 2:
        raise ValueError("At least two video and label samples are required")
    if np.any(np.diff(frame_times) <= 0) or np.any(np.diff(label_times) <= 0):
        raise ValueError("Video and label timestamps must be strictly increasing")

    frame_times = frame_times - frame_times[0]
    label_times = label_times - label_times[0]
    frame_step = float(np.median(np.diff(frame_times)))
    label_step = float(np.median(np.diff(label_times)))
    duration = min(frame_times[-1] + frame_step, label_times[-1] + label_step)
    target_count = int(np.floor(duration * target_fps + 1e-7))
    if target_count < TRANSFORM.chunk_length:
        raise RuntimeError(
            f"Only {target_count} aligned samples; need {TRANSFORM.chunk_length}"
        )
    target_times = np.arange(target_count, dtype=np.float64) / target_fps

    right = np.searchsorted(frame_times, target_times, side="right")
    right = np.clip(right, 1, frames.shape[0] - 1)
    left = right - 1
    span = frame_times[right] - frame_times[left]
    weight = np.clip(
        ((target_times - frame_times[left]) / span).astype(np.float32),
        0.0,
        1.0,
    )

    # Work in small blocks to cap temporary memory for 1024x1024 source videos.
    output = np.empty((target_count, *frames.shape[1:]), dtype=np.float32)
    for start in range(0, target_count, 64):
        end = min(start + 64, target_count)
        block_weight = weight[start:end, None, None, None]
        output[start:end] = (
            frames[left[start:end]].astype(np.float32) * (1.0 - block_weight)
            + frames[right[start:end]].astype(np.float32) * block_weight
        )
    aligned_label = np.interp(target_times, label_times, label)
    return output, aligned_label


def preprocess_arrays(
    frames: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the official crop/resize and standardization transformations."""
    if TRANSFORM.data_type != "Standardized":
        raise ValueError("This independent baseline currently preserves Standardized data only.")
    if TRANSFORM.label_type != "Standardized":
        raise ValueError("This independent baseline currently preserves Standardized labels only.")

    processed_frames = standardized_data(crop_face_resize(frames))
    processed_labels = standardized_label(np.asarray(labels))
    return processed_frames, processed_labels


def preprocess_arrays_with_face_box_stats(
    frames: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, FaceBoxStats]:
    """PURE/UBFC preprocessing with explicit face-box diagnostics."""
    if TRANSFORM.data_type != "Standardized":
        raise ValueError(
            "This experiment currently preserves Standardized data only."
        )
    if TRANSFORM.label_type != "Standardized":
        raise ValueError(
            "This experiment currently preserves Standardized labels only."
        )
    cropped, face_box_stats = crop_face_resize_with_stats(frames)
    return (
        standardized_data(cropped),
        standardized_label(np.asarray(labels)),
        face_box_stats,
    )


def standardize_aligned_arrays(
    frames: np.ndarray,
    labels: np.ndarray,
    dtype: str = "float32",
) -> tuple[np.ndarray, np.ndarray]:
    """Standardize already cropped/time-aligned arrays for new datasets."""
    frames = np.asarray(frames, dtype=np.float32)
    frame_mean = float(np.mean(frames, dtype=np.float64))
    frame_std = float(np.std(frames, dtype=np.float64))
    if frame_std == 0 or not np.isfinite(frame_std):
        frames.fill(0)
    else:
        frames -= frame_mean
        frames /= frame_std
    labels = standardized_label(np.asarray(labels, dtype=np.float64))
    target_dtype = np.dtype(dtype)
    return frames.astype(target_dtype, copy=False), labels.astype(target_dtype, copy=False)


def image_quality_metrics(frames: np.ndarray) -> tuple[tuple[str, str], ...]:
    """Compact raw-crop quality indicators used for later failure analysis."""
    frames = np.asarray(frames)
    step = max(1, frames.shape[0] // 300)
    indices = np.arange(0, frames.shape[0], step)
    sample = np.asarray(frames[indices], dtype=np.float32)
    gray = np.mean(sample, axis=-1)
    sharpness = []
    for frame in sample:
        uint8_frame = np.clip(frame, 0, 255).astype(np.uint8)
        sharpness.append(float(cv2.Laplacian(uint8_frame, cv2.CV_64F).var()))
    if frames.shape[0] > 1:
        next_indices = np.minimum(indices + 1, frames.shape[0] - 1)
        next_gray = np.mean(np.asarray(frames[next_indices], dtype=np.float32), axis=-1)
        motion = float(np.mean(np.abs(next_gray - gray)))
    else:
        motion = float("nan")
    values = {
        "image_brightness_mean": float(np.mean(gray)),
        "image_contrast_std": float(np.std(gray)),
        "dark_pixel_percent": float(np.mean(gray <= 10.0) * 100.0),
        "bright_pixel_percent": float(np.mean(gray >= 245.0) * 100.0),
        "sharpness_laplacian_variance": float(np.mean(sharpness)),
        "motion_mean_absolute_difference": motion,
    }
    return tuple((key, f"{value:.12g}") for key, value in values.items())


def _atomic_numpy_save(path: Path, value: np.ndarray) -> None:
    """Write one npy file atomically so interrupted runs leave no partial cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary_name = handle.name
            np.save(handle, value)
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _existing_recording_files(cache_directory: Path, saved_id: str) -> tuple[Path, ...]:
    inputs = tuple(sorted(cache_directory.glob(f"{saved_id}_input*.npy")))
    labels = tuple(sorted(cache_directory.glob(f"{saved_id}_label*.npy")))
    if bool(inputs) != bool(labels) or len(inputs) != len(labels):
        raise RuntimeError(
            f"Incomplete existing cache for {saved_id} in {cache_directory}. "
            "Remove only that recording's input/label files or set OVERWRITE_EXISTING=True."
        )
    expected_inputs = {
        cache_directory / f"{saved_id}_input{index}.npy" for index in range(len(inputs))
    }
    expected_labels = {
        cache_directory / f"{saved_id}_label{index}.npy" for index in range(len(labels))
    }
    if inputs and (set(inputs) != expected_inputs or set(labels) != expected_labels):
        raise RuntimeError(
            f"Non-contiguous existing chunks were found for {saved_id} in {cache_directory}."
        )
    return inputs


def _process_one_recording(
    dataset_name: str,
    recording: Recording,
    cache_directory_text: str,
    overwrite_existing: bool,
) -> ProcessResult:
    """Worker entry point; kept top-level for Windows/macOS multiprocessing."""
    try:
        from .dataset_registry import get_adapter
    except ImportError:
        from dataset_registry import get_adapter

    cache_directory = Path(cache_directory_text)
    existing = _existing_recording_files(cache_directory, recording.saved_id)
    if existing and not overwrite_existing:
        return ProcessResult(
            dataset=dataset_name,
            source_id=recording.source_id,
            saved_id=recording.saved_id,
            input_files=tuple(str(path.resolve()) for path in existing),
            frame_count=-1,
            label_count=-1,
            clip_count=len(existing),
            reused_existing=True,
        )

    adapter = get_adapter(dataset_name)
    dataset_settings = DATASET_SETTINGS[dataset_name]
    if hasattr(adapter, "read_aligned"):
        aligned_result = adapter.read_aligned(recording)
        if len(aligned_result) != 3:
            raise RuntimeError(
                f"{dataset_name} read_aligned must return frames, labels and "
                "FaceBoxStats for this experiment"
            )
        frames, labels, face_box_stats = aligned_result
        quality = (
            image_quality_metrics(frames)
            + face_box_stats.as_quality_fields()
        )
        processed_frames, processed_labels = standardize_aligned_arrays(
            frames,
            labels,
            dataset_settings.cache_dtype,
        )
    else:
        # The verified PURE/UBFC route is deliberately unchanged.
        frames = adapter.read_frames(recording)
        labels = adapter.read_label(recording)
        labels = adapter.align_label(labels, frames.shape[0])
        (
            processed_frames,
            processed_labels,
            face_box_stats,
        ) = preprocess_arrays_with_face_box_stats(frames, labels)
        quality = face_box_stats.as_quality_fields()

    frame_clip_count = processed_frames.shape[0] // TRANSFORM.chunk_length
    label_clip_count = processed_labels.shape[0] // TRANSFORM.chunk_length
    if label_clip_count > frame_clip_count:
        raise RuntimeError(
            f"{recording.source_id}: labels create {label_clip_count} clips but "
            f"frames create only {frame_clip_count}."
        )
    if label_clip_count == 0:
        raise RuntimeError(
            f"{recording.source_id}: recording is shorter than one "
            f"{TRANSFORM.chunk_length}-frame clip."
        )

    if overwrite_existing:
        for old_path in cache_directory.glob(f"{recording.saved_id}_input*.npy"):
            old_path.unlink()
        for old_path in cache_directory.glob(f"{recording.saved_id}_label*.npy"):
            old_path.unlink()

    input_files = []
    for chunk_id in range(label_clip_count):
        start = chunk_id * TRANSFORM.chunk_length
        end = start + TRANSFORM.chunk_length
        input_path = cache_directory / f"{recording.saved_id}_input{chunk_id}.npy"
        label_path = cache_directory / f"{recording.saved_id}_label{chunk_id}.npy"
        _atomic_numpy_save(input_path, processed_frames[start:end])
        _atomic_numpy_save(label_path, processed_labels[start:end])
        input_files.append(str(input_path.resolve()))

    return ProcessResult(
        dataset=dataset_name,
        source_id=recording.source_id,
        saved_id=recording.saved_id,
        input_files=tuple(input_files),
        frame_count=int(frames.shape[0]),
        label_count=int(labels.shape[0]),
        clip_count=label_clip_count,
        reused_existing=False,
        quality=quality,
    )


def _write_manifest(path: Path, input_files: list[str]) -> None:
    if not input_files:
        raise RuntimeError(f"Refusing to create an empty manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["input_files"])
        writer.writeheader()
        for input_file in sorted(input_files):
            writer.writerow({"input_files": input_file})
    os.replace(temporary, path)


def _write_recording_metadata(
    dataset_parent: Path,
    recordings: list[Recording],
    results: dict[str, ProcessResult],
) -> Path:
    """Persist condition/task/illumination fields for stratified evaluation."""
    path = dataset_parent / "recording_metadata.csv"
    existing: dict[str, dict[str, str]] = {}
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing = {
                row["recording_id"]: row
                for row in csv.DictReader(handle)
                if row.get("recording_id")
            }
    rows: list[dict[str, object]] = []
    for recording in recordings:
        row: dict[str, object] = {
            "dataset": recording.dataset,
            "source_id": recording.source_id,
            "recording_id": recording.saved_id,
            "subject_id": "" if recording.subject_id is None else recording.subject_id,
        }
        row.update(dict(recording.metadata))
        result = results.get(recording.saved_id)
        if result is not None and result.quality:
            row.update(dict(result.quality))
        elif recording.saved_id in existing:
            for key, value in existing[recording.saved_id].items():
                row.setdefault(key, value)
        rows.append(row)
    keys = ["dataset", "source_id", "recording_id", "subject_id"]
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def _write_face_box_summary(
    dataset_parent: Path,
    recordings: list[Recording],
    results: dict[str, ProcessResult],
) -> Path:
    """Write a compact reset audit that is independent of image metrics."""
    path = dataset_parent / "FACE_BOX_RESET_SUMMARY.csv"
    existing: dict[str, dict[str, str]] = {}
    if path.is_file():
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing = {
                row["recording_id"]: row
                for row in csv.DictReader(handle)
                if row.get("recording_id")
            }

    statistic_names = [
        "face_box_total_frames",
        "face_box_detected_frames",
        "face_box_missing_detection_frames",
        "face_box_multiple_face_frames",
        "face_box_implausible_size_frames",
        "face_box_reset_count",
        "face_box_confirmed_reset_count",
        "face_box_rollback_count",
        "face_box_initial_recovery_count",
        "face_box_initialization_mode",
        "face_box_initialization_selected_frame",
        "face_box_initialization_track_length",
        "face_box_initialization_face_width",
    ]
    fieldnames = ["dataset", "source_id", "recording_id", *statistic_names]
    rows: list[dict[str, str]] = []
    for recording in recordings:
        row = {
            "dataset": recording.dataset,
            "source_id": recording.source_id,
            "recording_id": recording.saved_id,
        }
        result = results.get(recording.saved_id)
        quality = dict(result.quality) if result is not None else {}
        old_row = existing.get(recording.saved_id, {})
        for name in statistic_names:
            value = quality.get(name, old_row.get(name, ""))
            if value == "":
                raise RuntimeError(
                    f"Missing {name} for {recording.dataset}/{recording.source_id}. "
                    "Delete that recording from the new experimental cache and rerun it."
                )
            row[name] = value
        rows.append(row)

    temporary = path.with_suffix(".csv.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def _validate_conditional_settings() -> None:
    """Fail before preprocessing if the locked experimental rule changed."""
    if not TRANSFORM.conditional_face_box_reset:
        raise RuntimeError("conditional_face_box_reset must be enabled")
    if TRANSFORM.dynamic_detection:
        raise RuntimeError("dynamic_detection must remain False")
    if not TRANSFORM.crop_face:
        raise RuntimeError("crop_face must remain True")
    if not 0.0 < TRANSFORM.conditional_min_face_coverage <= 1.0:
        raise ValueError("conditional_min_face_coverage must be in (0, 1]")
    if TRANSFORM.conditional_confirmation_frames < 1:
        raise ValueError("conditional_confirmation_frames must be at least 1")
    if TRANSFORM.conditional_rollback_confirmation_frames < 1:
        raise ValueError(
            "conditional_rollback_confirmation_frames must be at least 1"
        )
    if TRANSFORM.conditional_provisional_confirmation_frames < 1:
        raise ValueError(
            "conditional_provisional_confirmation_frames must be at least 1"
        )
    if not (
        0.0 < TRANSFORM.conditional_min_face_width_ratio
        <= TRANSFORM.conditional_max_face_width_ratio
    ):
        raise ValueError("Conditional face-width ratio bounds are invalid")
    if TRANSFORM.conditional_initialization_window_frames < 1:
        raise ValueError("Startup initialization window must be at least 1")
    if TRANSFORM.conditional_initialization_stable_frames < 2:
        raise ValueError("Startup stable-track length must be at least 2")
    if (
        TRANSFORM.conditional_initialization_window_frames
        < TRANSFORM.conditional_initialization_stable_frames
    ):
        raise ValueError(
            "Startup initialization window must be at least the stable-track length"
        )
    if not 0.0 < TRANSFORM.conditional_initialization_min_iou <= 1.0:
        raise ValueError("Startup IoU threshold must be in (0, 1]")
    if not (
        0.0 < TRANSFORM.conditional_initialization_min_width_ratio
        <= TRANSFORM.conditional_initialization_max_width_ratio
    ):
        raise ValueError("Startup width-ratio bounds are invalid")
    if not (
        0.0
        < TRANSFORM.conditional_initialization_min_frame_width_ratio
        <= 1.0
    ):
        raise ValueError(
            "Startup minimum frame-width ratio must be in (0, 1]"
        )


def _build_manifests(
    dataset_name: str,
    adapter: Any,
    recordings: list[Recording],
    results: dict[str, ProcessResult],
    dataset_parent: Path,
) -> list[Path]:
    descriptor = cache_name(dataset_name)
    manifest_directory = dataset_parent / "DataFileLists"
    manifests = []

    if RUN_MODE.lower().strip() == "smoke":
        splits = ((0.0, 1.0),)
    else:
        splits = DATASET_SETTINGS[dataset_name].splits

    for begin, end in splits:
        split_recordings = adapter.split(recordings, begin, end)
        files = []
        for recording in split_recordings:
            result = results.get(recording.saved_id)
            if result is None:
                raise RuntimeError(f"No preprocessing result for {recording.source_id}")
            files.extend(result.input_files)
        manifest = manifest_directory / f"{descriptor}_{float(begin)}_{float(end)}.csv"
        _write_manifest(manifest, files)
        manifests.append(manifest)
    return manifests


def run_dataset(dataset_name: str) -> dict[str, Any]:
    """Preprocess one registered dataset and create compatible file lists."""
    _validate_conditional_settings()
    dataset_name = dataset_name.upper()
    if dataset_name not in DATASET_SETTINGS:
        raise KeyError(f"No settings registered for {dataset_name}")

    try:
        from .dataset_registry import get_adapter
    except ImportError:
        from dataset_registry import get_adapter

    adapter = get_adapter(dataset_name)
    dataset_settings = DATASET_SETTINGS[dataset_name]
    recordings = adapter.discover(dataset_settings.raw_root)
    if not recordings:
        raise RuntimeError(f"No {dataset_name} recordings found in {dataset_settings.raw_root}")

    if RUN_MODE.lower().strip() == "smoke":
        recordings = recordings[:SMOKE_RECORDINGS_PER_DATASET]

    dataset_parent = selected_cache_root() / dataset_name
    cache_directory = dataset_parent / cache_name(dataset_name)
    cache_directory.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"INDEPENDENT {dataset_name} PREPROCESSING ({RUN_MODE.upper()})")
    print("=" * 70)
    print(f"Raw root       : {dataset_settings.raw_root}")
    print(f"Recordings     : {len(recordings)}")
    print(f"Cache directory: {cache_directory}")

    results_list = []
    worker_count = max(1, min(MAX_WORKERS, len(recordings)))
    if worker_count == 1:
        iterator = recordings
        for recording in tqdm(iterator, desc=f"Preprocessing {dataset_name}"):
            results_list.append(
                _process_one_recording(
                    dataset_name,
                    recording,
                    str(cache_directory),
                    OVERWRITE_EXISTING,
                )
            )
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as executor:
            futures = {
                executor.submit(
                    _process_one_recording,
                    dataset_name,
                    recording,
                    str(cache_directory),
                    OVERWRITE_EXISTING,
                ): recording
                for recording in recordings
            }
            with tqdm(total=len(futures), desc=f"Preprocessing {dataset_name}") as progress:
                for future in as_completed(futures):
                    recording = futures[future]
                    try:
                        results_list.append(future.result())
                    except Exception as error:
                        raise RuntimeError(
                            f"Preprocessing failed for {dataset_name}/{recording.source_id}"
                        ) from error
                    progress.update(1)

    results = {result.saved_id: result for result in results_list}
    manifests = _build_manifests(
        dataset_name,
        adapter,
        recordings,
        results,
        dataset_parent,
    )
    metadata_file = _write_recording_metadata(dataset_parent, recordings, results)
    face_box_summary = _write_face_box_summary(
        dataset_parent,
        recordings,
        results,
    )
    total_clips = sum(result.clip_count for result in results_list)
    reused = sum(result.reused_existing for result in results_list)

    print(f"Generated clips : {total_clips}")
    print(f"Reused records  : {reused}")
    print(f"Manifest files  : {len(manifests)}")
    print(f"Face-box audit  : {face_box_summary}")
    print(f"Independent {dataset_name} preprocessing: PASSED")
    return {
        "dataset": dataset_name,
        "recordings": len(recordings),
        "clips": total_clips,
        "cache_directory": cache_directory,
        "manifests": manifests,
        "metadata_file": metadata_file,
        "face_box_summary": face_box_summary,
    }
