"""Load CIFAR-100 and split it into training, validation and test images."""

import csv
from pathlib import Path

import keras
import numpy as np

CLASSES = 100
VALIDATION_PER_CLASS = 50


def split(labels):
    """Return the positions of the training images and of the validation images.

    Every class gives the same number of images to validation. The split has its own fixed seed, so
    it is the same in every run.
    """
    rng = np.random.default_rng(0)
    validation = [
        rng.choice(np.flatnonzero(labels == label), VALIDATION_PER_CLASS, replace=False)
        for label in range(CLASSES)
    ]
    chosen = np.zeros(len(labels), bool)
    chosen[np.concatenate(validation)] = True
    return np.flatnonzero(~chosen), np.flatnonzero(chosen)


def load():
    """Return three (images, labels) pairs: 45,000 training, 5,000 validation and 10,000 test."""
    (images, labels), (test_images, test_labels) = keras.datasets.cifar100.load_data()
    labels = labels.ravel()
    training, validation = split(labels)
    return (
        (images[training], labels[training]),
        (images[validation], labels[validation]),
        (test_images, test_labels.ravel()),
    )


def load_classes():
    """Return the names of the 100 classes, and the superclass each one belongs to."""
    with open(Path(__file__).parent / "classes.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    return [row["class"] for row in rows], [row["superclass"] for row in rows]
