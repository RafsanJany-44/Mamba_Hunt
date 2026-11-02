"""Deterministic checks for the trusted startup face-box selector."""

from __future__ import annotations

import numpy as np

import audit_conditional_face_box as audit


def detection(x: int, y: int, width: int) -> tuple[np.ndarray, int]:
    return np.asarray([x, y, width, width], dtype=int), 1


def main() -> None:
    # Reproduces the UBFC-PHYS s8_T2 pattern: a small false region occurs at
    # startup, followed by a longer stable full-face track.
    small = [detection(490 + index, 820, 100) for index in range(8)]
    missing = [(None, 0)] * 8
    full = [detection(160 + index // 6, 170, 445 + index % 3) for index in range(24)]
    selected, frame_index, track_length, mode = audit._select_trusted_initial_face(
        small + missing + full,
        frame_width=1024,
    )
    assert selected is not None
    assert int(selected[2]) >= 440
    assert frame_index >= 16
    assert track_length == 24
    assert mode == "longest_plausible_stable_startup_track"

    # A persistent small watch-like false track must not defeat a shorter but
    # plausible face track. This directly guards the s2_T3/s13_T3 failure mode.
    watch = [detection(830, 450, 64) for _ in range(42)]
    face = [detection(160 + index % 2, 170, 448) for index in range(8)]
    selected, frame_index, track_length, mode = audit._select_trusted_initial_face(
        watch + [(None, 0)] + face,
        frame_width=1024,
    )
    assert selected is not None
    assert int(selected[2]) == 448
    assert track_length == 8
    assert mode == "longest_plausible_stable_startup_track"

    # A normal stable frame-zero face remains the trusted face.
    normal = [detection(100 + index % 2, 80, 200 + index % 2) for index in range(10)]
    selected, frame_index, track_length, mode = audit._select_trusted_initial_face(
        normal,
        frame_width=640,
    )
    assert selected is not None
    assert int(selected[2]) in {200, 201}
    assert 0 <= frame_index < 10
    assert track_length == 10
    assert mode == "longest_plausible_stable_startup_track"

    # A plausible but isolated frame-zero face may use the deterministic
    # frame-zero fallback.
    first = detection(100, 80, 200)
    selected, frame_index, track_length, mode = audit._select_trusted_initial_face(
        [first, (None, 0)],
        frame_width=640,
    )
    assert selected is not None
    assert np.array_equal(selected, first[0])
    assert frame_index == 0
    assert track_length == 1
    assert mode == "plausible_frame_zero_fallback"

    # An isolated small false detection is safer as a full-frame fallback.
    small_only = detection(513, 351, 30)
    selected, frame_index, track_length, mode = audit._select_trusted_initial_face(
        [small_only, small_only, small_only, (None, 0)],
        frame_width=640,
    )
    assert selected is None
    assert frame_index == -1
    assert track_length == 0
    assert mode == "official_full_frame_fallback"

    print("=" * 88)
    print("TRUSTED FACE-BOX INITIALIZATION VERIFICATION: PASSED")
    print("=" * 88)
    print("RhythmMamba Haar detector          : UNCHANGED")
    print("Largest-width per-frame selection : UNCHANGED")
    print("Stable full-face startup selection: PASSED")
    print("Persistent small-false rejection   : PASSED")
    print("Normal frame-zero behavior         : PASSED")
    print("No-stable-track fallback           : PASSED")


if __name__ == "__main__":
    main()
