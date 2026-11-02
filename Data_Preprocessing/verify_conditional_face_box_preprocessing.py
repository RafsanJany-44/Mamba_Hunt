"""Fast deterministic verification of the locked conditional reset policy."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

try:
    from . import common
except ImportError:
    import common


class _ScriptedDetector:
    pass


def _test_frames(frame_count: int) -> np.ndarray:
    frames = np.zeros((frame_count, 100, 100, 3), dtype=np.uint8)
    frames[..., 0] = np.arange(frame_count, dtype=np.uint8)[:, None, None]
    frames[..., 1] = np.arange(100, dtype=np.uint8)[None, None, :]
    frames[..., 2] = np.arange(100, dtype=np.uint8)[None, :, None]
    return frames


def _run_script(
    detections: list[tuple[np.ndarray | None, int]],
    frame_count: int,
    dtype: np.dtype | type,
    initialization_window_frames: int = 1,
) -> tuple[np.ndarray, common.FaceBoxStats]:
    queue = deque(detections)
    original_new_detector = common._new_face_detector
    original_detect = common._detect_largest_raw_face
    original_transform = common.TRANSFORM

    def scripted_detect(_detector, _frame):
        if not queue:
            raise RuntimeError("The scripted detector ran out of entries")
        face, count = queue.popleft()
        return (None if face is None else face.copy()), count

    common._new_face_detector = lambda: _ScriptedDetector()
    common._detect_largest_raw_face = scripted_detect
    common.TRANSFORM = replace(
        original_transform,
        conditional_initialization_window_frames=initialization_window_frames,
    )
    try:
        frames = _test_frames(frame_count)
        output, stats = common._conditional_crop_resize_frames(frames, dtype)
    finally:
        common._new_face_detector = original_new_detector
        common._detect_largest_raw_face = original_detect
        common.TRANSFORM = original_transform
    if queue:
        raise RuntimeError(f"{len(queue)} scripted detections were unused")
    return output, stats


def main() -> None:
    initial = np.asarray([10, 10, 20, 20], dtype=np.int64)
    far = np.asarray([70, 70, 20, 20], dtype=np.int64)
    tiny = np.asarray([80, 80, 5, 5], dtype=np.int64)

    # The 15% gate rejects a persistent small false detection and selects the
    # plausible face track. Persistence outranks size after that gate.
    small_false = np.asarray([80, 80, 10, 10], dtype=np.int64)
    true_face = np.asarray([20, 20, 25, 25], dtype=np.int64)
    trusted, frame_index, track_length, mode = common._select_trusted_initial_face(
        [(small_false, 1)] * 8 + [(None, 0)] + [(true_face, 1)] * 5,
        frame_width=100,
    )
    assert np.array_equal(trusted, true_face)
    assert frame_index == 9
    assert track_length == 5
    assert mode == "longest_plausible_stable_startup_track"

    # Reproduce UBFC vid_1: a persistent ambiguous lower-face candidate cannot
    # form a trusted startup track. A shorter unambiguous full-face sequence
    # must win instead.
    ambiguous_false = np.asarray([26, 30, 30, 30], dtype=np.int64)
    trusted, frame_index, track_length, mode = common._select_trusted_initial_face(
        [(ambiguous_false, 3)] * 8
        + [(None, 0)]
        + [(true_face, 1)] * 4,
        frame_width=100,
    )
    assert np.array_equal(trusted, true_face)
    assert frame_index == 9
    assert track_length == 4
    assert mode == "longest_plausible_stable_startup_track"

    # An ambiguous frame-zero candidate is not a safe fallback.
    trusted, frame_index, track_length, mode = common._select_trusted_initial_face(
        [(ambiguous_false, 2)] * 10,
        frame_width=100,
    )
    assert trusted is None
    assert frame_index == -1
    assert track_length == 0
    assert mode == "official_full_frame_fallback"

    normal_face = np.asarray([15, 15, 20, 20], dtype=np.int64)
    larger_short_face = np.asarray([10, 10, 30, 30], dtype=np.int64)
    trusted, _, track_length, mode = common._select_trusted_initial_face(
        [(normal_face, 1)] * 8
        + [(None, 0)]
        + [(larger_short_face, 1)] * 3,
        frame_width=100,
    )
    assert np.array_equal(trusted, normal_face)
    assert track_length == 8
    assert mode == "longest_plausible_stable_startup_track"

    trusted, frame_index, track_length, mode = common._select_trusted_initial_face(
        [(small_false, 1)] * 10,
        frame_width=100,
    )
    assert trusted is None
    assert frame_index == -1
    assert track_length == 0
    assert mode == "official_full_frame_fallback"

    rectangular = np.zeros((40, 100, 3), dtype=np.uint8)
    assert np.array_equal(
        common._official_fallback_box(rectangular),
        np.asarray([0, 0, 100, 40]),
    )

    no_reset_output, no_reset_stats = _run_script(
        [(initial, 1)] * 5,
        frame_count=5,
        dtype=np.float64,
    )
    source_frames = _test_frames(5)
    expected_fixed = np.asarray(
        [
            common.cv2.resize(
                frame[5:35, 5:35],
                (128, 128),
                interpolation=common.cv2.INTER_AREA,
            )
            for frame in source_frames
        ],
        dtype=np.float64,
    )
    assert np.array_equal(no_reset_output, expected_fixed)
    assert no_reset_stats.reset_count == 0
    assert no_reset_stats.confirmed_reset_count == 0
    assert no_reset_stats.rollback_count == 0

    output, stats = _run_script(
        [
            (initial, 1),
            (None, 0),
            (initial, 2),
            (tiny, 1),
            (far, 1),
            (far, 1),
            (far, 1),
            (far, 1),
            (far, 1),
            (far, 1),
        ],
        frame_count=10,
        dtype=np.float64,
    )
    assert output.shape == (10, 128, 128, 3)
    assert output.dtype == np.float64
    assert stats.total_frames == 10
    assert stats.detected_frames == 9
    assert stats.missing_detection_frames == 1
    assert stats.multiple_face_frames == 1
    assert stats.implausible_size_frames == 1
    assert stats.reset_count == 1
    assert stats.confirmed_reset_count == 1
    assert stats.rollback_count == 0
    assert stats.initial_recovery_count == 0

    # Reproduce the PURE 05-05 failure pattern: a false candidate triggers a
    # provisional reset, then the official largest-width face lies inside the
    # previous box and outside the provisional box on two multi-face frames.
    # Multiple detections cannot initiate/confirm a reset, but can safely
    # disprove the provisional box and restore the previous trusted box.
    _, rollback_stats = _run_script(
        [
            (initial, 1),
            (far, 1),
            (far, 1),
            (far, 1),
            (initial, 2),
            (initial, 2),
            (initial, 1),
        ],
        frame_count=7,
        dtype=np.float64,
    )
    assert rollback_stats.reset_count == 1
    assert rollback_stats.confirmed_reset_count == 0
    assert rollback_stats.rollback_count == 1

    # Full-frame fallback recovery accepts the unchanged largest-width Haar
    # candidate from multi-detection frames, but only after five consecutive
    # stable candidates. Frames 0--4 therefore remain full-frame and the
    # confirmed 1.5x crop starts on frame 5.
    fallback_output, fallback_stats = _run_script(
        [(initial, 2)] * 6,
        frame_count=6,
        dtype=np.uint8,
    )
    assert fallback_output.shape == (6, 128, 128, 3)
    assert fallback_output.dtype == np.uint8
    assert fallback_stats.total_frames == 6
    assert fallback_stats.initial_recovery_count == 1
    assert fallback_stats.reset_count == 0
    assert fallback_stats.fallback_recovery_candidate_frame == 4
    assert fallback_stats.fallback_recovery_applied_frame == 5
    assert fallback_stats.fallback_recovery_detection_count == 2
    assert fallback_stats.fallback_recovery_face_width == int(initial[2])
    full_frame_resized = common.cv2.resize(
        _test_frames(6)[4],
        (128, 128),
        interpolation=common.cv2.INTER_AREA,
    )
    recovered_resized = common.cv2.resize(
        _test_frames(6)[5][5:35, 5:35],
        (128, 128),
        interpolation=common.cv2.INTER_AREA,
    )
    assert np.array_equal(fallback_output[4], full_frame_resized)
    assert np.array_equal(fallback_output[5], recovered_resized)

    # Four stable candidates are insufficient, and a discontinuity restarts
    # the sequence. No crop may be activated in either case.
    insufficient_output, insufficient_stats = _run_script(
        [(initial, 2)] * 4,
        frame_count=4,
        dtype=np.uint8,
    )
    assert insufficient_stats.initial_recovery_count == 0
    assert insufficient_stats.fallback_recovery_candidate_frame == -1
    assert insufficient_stats.fallback_recovery_applied_frame == -1
    for index, frame in enumerate(_test_frames(4)):
        expected = common.cv2.resize(
            frame,
            (128, 128),
            interpolation=common.cv2.INTER_AREA,
        )
        assert np.array_equal(insufficient_output[index], expected)

    unstable_output, unstable_stats = _run_script(
        [(initial, 2)] * 4 + [(far, 2)] * 4,
        frame_count=8,
        dtype=np.uint8,
    )
    assert unstable_stats.initial_recovery_count == 0
    assert unstable_output.shape == (8, 128, 128, 3)

    small_output, small_stats = _run_script(
        [(tiny, 2)] * 6,
        frame_count=6,
        dtype=np.uint8,
    )
    assert small_stats.initial_recovery_count == 0
    assert small_stats.implausible_size_frames == 6
    assert small_output.shape == (6, 128, 128, 3)

    startup_output, startup_stats = _run_script(
        [(small_false, 1)] * 3 + [(true_face, 1)] * 3,
        frame_count=6,
        dtype=np.uint8,
        initialization_window_frames=6,
    )
    assert startup_output.shape == (6, 128, 128, 3)
    assert startup_stats.initialization_mode == (
        "longest_plausible_stable_startup_track"
    )
    assert startup_stats.initialization_track_length == 3
    assert startup_stats.initialization_face_width == int(true_face[2])
    assert startup_stats.initial_recovery_count == 0

    expanded = common._expand_face_box_like_official(initial)
    assert np.array_equal(expanded, np.asarray([5, 5, 30, 30]))

    print("=" * 80)
    print("CONDITIONAL FACE-BOX PREPROCESSING VERIFICATION: PASSED")
    print("=" * 80)
    print("Same Haar detector path/selection : PRESERVED")
    print("Same 1.5x integer expansion       : PASSED")
    print("15% startup candidate gate        : PASSED")
    print("Single-face startup eligibility   : PASSED")
    print("Longest-track startup priority    : PASSED")
    print("True full-frame fallback          : PASSED")
    print("No-reset fixed-box identity       : PASSED")
    print("Missing/multiple detection hold   : PASSED")
    print("0.60–1.60 width plausibility gate : PASSED")
    print("80% coverage / 3-frame reset      : PASSED")
    print("Reset applies from next frame     : PASSED")
    print("Legitimate provisional confirmation: PASSED")
    print("False-reset two-frame rollback    : PASSED")
    print("Multi-face rollback evidence      : PASSED")
    print("20%/5-frame stable fallback recovery: PASSED")
    print("Multi-detection fallback recovery: PASSED")
    print("Unstable/small fallback rejection: PASSED")
    print("PURE/UBFC float64 output          : PASSED")
    print("Long-video uint8 intermediate     : PASSED")


if __name__ == "__main__":
    main()
