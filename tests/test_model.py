import keras
import numpy as np
import pytest

from model import build


@pytest.fixture
def images():
    return np.random.default_rng(0).integers(0, 256, (16, 32, 32, 3), np.uint8)


def test_output_is_a_probability_for_each_class(images):
    probabilities = np.asarray(build(0.05)(images))
    assert probabilities.shape == (16, 100)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, rtol=1e-5)


@pytest.mark.parametrize(
    ("width", "filters", "units"),
    [(1, [64, 128, 256, 512], [1024, 512]), (0.25, [16, 32, 64, 128], [256, 128])],
)
def test_width_scales_every_hidden_layer(width, filters, units):
    layers = build(width).layers
    found = [layer.filters for layer in layers if isinstance(layer, keras.layers.Conv2D)]
    assert found == [size for size in filters for _ in range(2)]
    found = [layer.units for layer in layers if isinstance(layer, keras.layers.Dense)]
    assert found == [*units, 100]


def test_augmentation_keeps_shape_and_range_and_is_off_after_training(images):
    keras.utils.set_random_seed(0)
    rescale, flip, shift = build(0.05).layers[:3]
    plain = rescale(images)
    changed = np.asarray(shift(flip(plain, training=True), training=True))
    assert changed.shape == plain.shape
    assert changed.min() >= 0
    assert changed.max() <= 1
    assert not np.array_equal(changed, plain)
    np.testing.assert_array_equal(shift(flip(plain, training=False), training=False), plain)


def test_it_can_memorise_one_batch(images):
    # Always answering "one of these 16 labels" gives a loss of ln 16, which is 2.77. To get below
    # that, the network has to look at the images.
    keras.utils.set_random_seed(3)
    network = build(0.05)
    network.compile(keras.optimizers.Adam(0.01), "sparse_categorical_crossentropy")
    loss = network.fit(images, np.arange(16), epochs=60, verbose=0).history["loss"]
    assert loss[0] > 4
    assert loss[-1] < 2
