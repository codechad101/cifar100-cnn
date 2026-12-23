"""Show how the two recorded networks learned, and which classes the full-width one mixes up."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

import data

RESULTS = Path(__file__).parent / "results"
FIGURES = Path(__file__).parent / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
PAIRS, EXAMPLES = 8, 8


def draw_learning_curves():
    figure, panels = plt.subplots(
        1, 2, figsize=(9, 4), sharey=True, layout="constrained", gridspec_kw={"wspace": 0.05}
    )
    for axes, width in zip(panels, ("full", "half"), strict=True):
        with open(RESULTS / f"{width}-width" / "history.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        epochs = range(1, len(rows) + 1)
        for column, label, colour in (
            ("val_accuracy", "Validation images", BLUE),
            ("accuracy", "Training images, augmented and with dropout", ORANGE),
        ):
            accuracy = [float(row[column]) for row in rows]
            axes.plot(epochs, accuracy, color=colour, linewidth=2, label=label)
        axes.set_title(f"Accuracy during training, {width} width", loc="left", color=INK)
        axes.set_xlabel("Epoch", color=SOFT)
        axes.set_xticks([1, *range(5, len(rows) + 1, 5)])
        axes.tick_params(colors=SOFT, length=0)
        axes.grid(axis="y", color=GRID)
        axes.set_axisbelow(True)
        axes.spines[:].set_visible(False)
    panels[0].set_ylim(bottom=0)
    panels[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    lines, labels = panels[0].get_legend_handles_labels()
    figure.legend(lines, labels, loc="outside lower center", ncols=2, frameon=False, labelcolor=INK)
    figure.savefig(FIGURES / "learning-curves.png", dpi=160)


def most_confused(labels, predicted):
    """Return (count, class, class) for the pairs that are taken for each other most often."""
    counts = np.zeros((data.CLASSES, data.CLASSES), int)
    np.add.at(counts, (labels, predicted), 1)
    both_ways = np.triu(counts + counts.T, k=1)
    order = np.argsort(-both_ways, axis=None, kind="stable")[:PAIRS]
    first, second = np.unravel_index(order, both_ways.shape)
    return list(zip(both_ways[first, second], first, second, strict=True))


def draw_confusions(images, labels, predicted, names):
    pairs = most_confused(labels, predicted)
    figure = plt.figure(figsize=(10, 0.8 * PAIRS + 0.5))
    grid = figure.add_gridspec(
        PAIRS,
        EXAMPLES + 1,
        width_ratios=[4.2] + [1] * EXAMPLES,
        left=0.2,
        right=0.99,
        top=0.92,
        bottom=0.01,
        wspace=0.08,
        hspace=0.12,
    )
    bars = figure.add_subplot(grid[:, 0])
    counts = [count for count, _, _ in pairs]
    bars.barh(range(PAIRS), counts, height=0.3, color=BLUE)
    for row, count in enumerate(counts):
        bars.text(count + 1, row, str(count), va="center", color=INK)
    bars.set_ylim(PAIRS - 0.5, -0.5)
    bars.set_xlim(0, max(counts) * 1.25)
    bars.set_yticks(range(PAIRS), [f"{names[a]} / {names[b]}" for _, a, b in pairs], color=INK)
    bars.set_xticks([])
    bars.tick_params(length=0)
    bars.spines[:].set_visible(False)
    for row, (_, a, b) in enumerate(pairs):
        mixed_up = ((labels == a) & (predicted == b)) | ((labels == b) & (predicted == a))
        for column, index in enumerate(np.flatnonzero(mixed_up)[:EXAMPLES]):
            spot = figure.add_subplot(grid[row, column + 1])
            spot.imshow(images[index])
            spot.axis("off")
    figure.text(
        0.01,
        0.955,
        "Photos mistaken for the other class of the pair, out of 200",
        color=INK,
        size=12,
    )
    figure.savefig(FIGURES / "confusions.png", dpi=130)


def main():
    FIGURES.mkdir(exist_ok=True)
    names, superclasses = data.load_classes()
    with np.load(RESULTS / "full-width" / "predictions.npz") as saved:
        labels, predicted = saved["labels"], saved["top5"][:, 0]

    groups = np.unique(superclasses, return_inverse=True)[1]
    wrong = labels != predicted
    related = (groups[labels] == groups[predicted])[wrong].mean()
    print(f"Mistakes that stay in the right superclass: {related:.1%} (by chance: {4 / 99:.1%})")
    accuracy = np.bincount(labels[~wrong], minlength=data.CLASSES) / np.bincount(labels)
    order = np.argsort(accuracy, kind="stable")
    for title, chosen in (("Easiest", order[::-1][:5]), ("Hardest", order[:5])):
        print(f"{title}: " + ", ".join(f"{names[i]} {accuracy[i]:.0%}" for i in chosen))

    draw_learning_curves()
    _, _, (images, _) = data.load()
    draw_confusions(images, labels, predicted, names)


if __name__ == "__main__":
    main()
