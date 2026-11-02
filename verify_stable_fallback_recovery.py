"""Synthetic verification for the stable fallback-recovery tracker."""

import numpy as np

from audit_stable_fallback_recovery import StableRecoveryTracker


def box(x, y, width, height):
    return np.asarray([x, y, width, height], dtype=int)


def main() -> None:
    frame_width = 1000

    tracker = StableRecoveryTracker()
    assert tracker.update(box(100, 100, 250, 250), frame_width) is None
    assert tracker.update(None, frame_width) is None
    assert len(tracker.track) == 0

    tracker = StableRecoveryTracker()
    for _ in range(20):
        assert tracker.update(box(100, 100, 180, 180), frame_width) is None

    tracker = StableRecoveryTracker()
    for index in range(4):
        assert tracker.update(box(100 + index, 100, 250, 250), frame_width) is None
    confirmed = tracker.update(box(104, 100, 250, 250), frame_width)
    assert confirmed is not None

    tracker = StableRecoveryTracker()
    for _ in range(3):
        assert tracker.update(box(100, 100, 250, 250), frame_width) is None
    assert tracker.update(box(600, 100, 250, 250), frame_width) is None
    assert len(tracker.track) == 1

    print("=" * 84)
    print("STABLE FALLBACK RECOVERY VERIFICATION: PASSED")
    print("=" * 84)
    print("Isolated detection rejection : PASSED")
    print("Sub-20% candidate rejection  : PASSED")
    print("Five-frame confirmation      : PASSED")
    print("Spatial inconsistency reset  : PASSED")


if __name__ == "__main__":
    main()
