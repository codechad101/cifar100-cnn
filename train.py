"""Train the network on CIFAR-100 and save its results, history and test predictions."""

import argparse
import json
import math
import platform
import time
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

import data
from model import build


def parse_options():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--epochs", type=int, default=30, help="passes over the training images")
    parser.add_argument("--width", type=float, default=0.5, help="1 is the full-size network")
    parser.add_argument("--batch-size", type=int, default=128, help="images per update")
    parser.add_argument("--learning-rate", type=float, default=0.002, help="at its highest")
    parser.add_argument("--seed", type=int, default=0, help="for weights, order and augmentation")
    parser.add_argument("--limit", type=int, help="use only this many training images, as a test")
    parser.add_argument("--output", type=Path, default="runs/latest", help="folder for the results")
    return parser.parse_args()


def train(training, validation, options):
    """Return the network as it was after its best epoch, and the number of that epoch.

    The best epoch is the one with the highest accuracy on the validation images. The test images
    are not passed to this function, so they cannot influence the choice.
    """
    images, labels = training
    updates = options.epochs * math.ceil(len(images) / options.batch_size)
    warmup = updates // 20
    learning_rate = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0,
        warmup_target=options.learning_rate,
        warmup_steps=warmup,
        decay_steps=updates - warmup,
    )
    network = build(options.width)
    network.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    best = options.output / "best.keras"
    history = network.fit(
        images,
        labels,
        batch_size=options.batch_size,
        epochs=options.epochs,
        validation_data=validation,
        callbacks=[
            keras.callbacks.ModelCheckpoint(
                best, monitor="val_accuracy", mode="max", save_best_only=True
            ),
            keras.callbacks.CSVLogger(options.output / "history.csv"),
        ],
        verbose=2,
    ).history
    return keras.saving.load_model(best), int(np.argmax(history["val_accuracy"])) + 1


def main():
    options = parse_options()
    options.output.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(options.seed)
    (images, labels), validation, (test_images, test_labels) = data.load()
    training = images[: options.limit], labels[: options.limit]

    start = time.monotonic()
    network, best_epoch = train(training, validation, options)
    minutes = (time.monotonic() - start) / 60

    probabilities = network.predict(test_images, batch_size=256, verbose=0)
    top5 = np.argsort(-probabilities, axis=1)[:, :5].astype(np.uint8)
    hits = top5 == test_labels[:, None]
    results = {
        "test_top1": float(hits[:, 0].mean()),
        "test_top5": float(hits.any(axis=1).mean()),
        "best_epoch": best_epoch,
        "parameters": network.count_params(),
        "training_minutes": round(minutes, 1),
        "options": {name: value for name, value in vars(options).items() if name != "output"},
        "versions": {
            "python": platform.python_version(),
            "keras": keras.__version__,
            "tensorflow": tf.__version__,
        },
    }
    (options.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(
        options.output / "predictions.npz", top5=top5, labels=test_labels.astype(np.uint8)
    )
    print(f"Test accuracy {results['test_top1']:.2%}, top-5 {results['test_top5']:.2%}")


if __name__ == "__main__":
    main()
