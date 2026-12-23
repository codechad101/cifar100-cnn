import csv
import json
import sys

import numpy as np
import pytest

import data
import train


def noise(count, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (count, 32, 32, 3), np.uint8), rng.integers(0, 100, count)


def run(monkeypatch, output, test_seed):
    """Run the whole script on random images. `test_seed` changes the test images only."""
    monkeypatch.setattr(data, "load", lambda: (noise(64, 1), noise(32, 2), noise(40, test_seed)))
    arguments = f"--epochs 3 --width 0.05 --batch-size 16 --limit 48 --output {output}"
    monkeypatch.setattr(sys, "argv", ["train.py", *arguments.split()])
    train.main()
    with open(output / "history.csv", newline="") as file:
        history = list(csv.DictReader(file))
    with np.load(output / "predictions.npz") as saved:
        predictions = dict(saved)
    return json.loads((output / "results.json").read_text()), history, predictions


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    with pytest.MonkeyPatch.context() as monkeypatch:
        return [run(monkeypatch, tmp_path_factory.mktemp("run"), seed) for seed in (3, 4)]


def test_reported_accuracy_matches_the_saved_predictions(runs):
    for results, _, predictions in runs:
        hits = predictions["top5"] == predictions["labels"][:, None]
        assert hits.shape == (40, 5)
        assert results["test_top1"] == hits[:, 0].mean()
        assert results["test_top5"] == hits.any(axis=1).mean()


def test_best_epoch_has_the_highest_validation_accuracy(runs):
    for results, history, _ in runs:
        accuracies = [float(row["val_accuracy"]) for row in history]
        assert len(accuracies) == 3
        assert results["best_epoch"] == accuracies.index(max(accuracies)) + 1


def test_the_test_images_have_no_influence_on_training(runs):
    (first, first_history, first_predictions), (second, second_history, second_predictions) = runs
    assert not np.array_equal(first_predictions["labels"], second_predictions["labels"])
    assert first_history == second_history
    assert first["best_epoch"] == second["best_epoch"]


def test_results_hold_the_settings_but_no_folder(runs):
    results, _, _ = runs[0]
    assert results["options"] == {
        "epochs": 3,
        "width": 0.05,
        "batch_size": 16,
        "learning_rate": 0.002,
        "seed": 0,
        "limit": 48,
    }
