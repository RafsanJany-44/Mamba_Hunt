"""PURE wrapper for the conditional-face-box A4 loader."""

from dataset_a4_conditional_face_box import (
    ConditionalFaceBoxA4TrainingDataset,
    create_conditional_face_box_a4_loaders,
)


def create_pure_a4_conditional_face_box_loaders(experiment):
    return create_conditional_face_box_a4_loaders(experiment, "PURE")


PURE_A4_ConditionalFaceBox_TrainingDataset = ConditionalFaceBoxA4TrainingDataset

