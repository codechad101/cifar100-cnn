"""A VGG-style convolutional network with an adjustable width."""

import keras
from keras import layers


def build(width=1.0):
    """Return the network. A width of 0.25 gives every hidden layer a quarter of its full size.

    Dropout shrinks with the width, because a small network has less room to memorise the images.
    """

    def scaled(size):
        return max(1, round(size * width))

    dropout = min(width, 1)
    network = keras.Sequential(
        [
            layers.Input((32, 32, 3)),
            layers.Rescaling(1 / 255),
            # Keras applies these two during training only: a mirror image, and up to 4 pixels of
            # movement in each direction.
            layers.RandomFlip("horizontal"),
            layers.RandomTranslation(4 / 32, 4 / 32, interpolation="nearest"),
        ]
    )
    for filters in (64, 128, 256, 512):
        network.add(layers.Conv2D(scaled(filters), 3, padding="same", activation="relu"))
        network.add(layers.BatchNormalization())
        network.add(layers.Conv2D(scaled(filters), 3, padding="same", activation="relu"))
        network.add(layers.MaxPooling2D())
        network.add(layers.Dropout(0.25 * dropout))
    network.add(layers.Flatten())
    for units in (1024, 512):
        network.add(layers.Dense(scaled(units), activation="relu"))
        network.add(layers.BatchNormalization())
        network.add(layers.Dropout(0.5 * dropout))
    network.add(layers.Dense(100, activation="softmax"))
    return network
