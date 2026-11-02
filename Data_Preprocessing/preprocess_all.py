"""Preprocess every dataset selected in settings.py."""

try:
    from .common import run_dataset
    from .settings import DATASETS_TO_PROCESS, RUN_MODE, TRANSFORM, selected_cache_root
except ImportError:
    from common import run_dataset
    from settings import DATASETS_TO_PROCESS, RUN_MODE, TRANSFORM, selected_cache_root


def main() -> None:
    print("=" * 70)
    print("MAMBA_HUNT CONDITIONAL FACE-BOX PREPROCESSING")
    print("=" * 70)
    print(f"Run mode   : {RUN_MODE}")
    print(f"Datasets   : {DATASETS_TO_PROCESS}")
    print(f"Output root: {selected_cache_root()}")
    print(
        "Startup    : longest unambiguous plausible stable Haar track over "
        f"{TRANSFORM.conditional_initialization_window_frames} frames; "
        f"minimum width "
        f"{TRANSFORM.conditional_initialization_min_frame_width_ratio:.0%}"
    )
    print(
        "Reset rule : exactly one plausible face; "
        f"coverage < {TRANSFORM.conditional_min_face_coverage:.0%} for "
        f"{TRANSFORM.conditional_confirmation_frames} consecutive frames"
    )
    print(
        "Width gate : "
        f"{TRANSFORM.conditional_min_face_width_ratio:.2f}–"
        f"{TRANSFORM.conditional_max_face_width_ratio:.2f} × initial face width"
    )

    summaries = [run_dataset(name) for name in DATASETS_TO_PROCESS]

    print("=" * 70)
    print("PREPROCESSING SUMMARY")
    print("=" * 70)
    for summary in summaries:
        print(
            f"{summary['dataset']}: {summary['recordings']} recordings, "
            f"{summary['clips']} clips"
        )
    print("Independent preprocessing completed successfully.")


if __name__ == "__main__":
    main()

