import keras
import numpy as np
import pytest

import data


@pytest.fixture
def labels():
    """500 labels of each class in a random order, like the training images of CIFAR-100."""
    return np.random.default_rng(1).permutation(np.repeat(np.arange(100), 500))


def test_every_image_is_in_exactly_one_part(labels):
    training, validation = data.split(labels)
    assert (len(training), len(validation)) == (45_000, 5_000)
    together = np.sort(np.concatenate([training, validation]))
    np.testing.assert_array_equal(together, np.arange(50_000))


def test_every_class_gives_50_images_to_validation(labels):
    training, validation = data.split(labels)
    np.testing.assert_array_equal(np.bincount(labels[validation]), np.full(100, 50))
    np.testing.assert_array_equal(np.bincount(labels[training]), np.full(100, 450))


def test_the_split_is_the_same_every_time(labels):
    for first, second in zip(data.split(labels), data.split(labels), strict=True):
        np.testing.assert_array_equal(first, second)


def test_images_keep_their_labels(labels, monkeypatch):
    def fake_download():
        # The first pixel of each image holds its label, and the second tells the two files apart.
        images = np.zeros((50_000, 32, 32, 3), np.uint8)
        images[:, 0, 0, 0] = labels
        test_labels = np.arange(10_000) % 100
        test_images = np.zeros((10_000, 32, 32, 3), np.uint8)
        test_images[:, 0, 0, 0] = test_labels
        test_images[:, 0, 0, 1] = 1
        return (images, labels[:, None]), (test_images, test_labels[:, None])

    monkeypatch.setattr(keras.datasets.cifar100, "load_data", fake_download)
    for (images, digits), size, file in zip(
        data.load(), (45_000, 5_000, 10_000), (0, 0, 1), strict=True
    ):
        assert images.shape == (size, 32, 32, 3)
        np.testing.assert_array_equal(images[:, 0, 0, 0], digits)
        assert (images[:, 0, 0, 1] == file).all()


def test_classes_come_in_20_groups_of_5():
    names, superclasses = data.load_classes()
    assert len(set(names)) == 100
    assert names == sorted(names)
    assert sorted(superclasses.count(group) for group in set(superclasses)) == [5] * 20
