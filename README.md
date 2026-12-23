# CIFAR-100 with a small convolutional network

[![tests](https://github.com/codechad101/cifar100-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/codechad101/cifar100-cnn/actions/workflows/tests.yml)

A convolutional network that sorts tiny colour photos (32 × 32 pixels) into 100 classes, from apples to worms. Trained
from scratch in Keras for 40 minutes, on a free GitHub machine without a GPU, it gets 63.4% of the test photos right.

## Results

| On the 10,000 test photos | Accuracy |
|---|---|
| The first guess is right | 63.4% |
| The right class is among the first five guesses | 88.5% |
| One blind guess, for comparison | 1.0% |

This is one run of the network at half width, with 1.86 million parameters, for 30 epochs. It ran on
[GitHub Actions](https://github.com/codechad101/cifar100-cnn/actions/runs/51281117356), on four virtual processors of an
Intel Xeon Platinum 8370C. [`results/`](results) holds what it recorded: the history, the settings and the first five
guesses for every test photo. The network at full width, with 7.37 million parameters, is not part of these results.

![Accuracy after each of 30 epochs. Validation images reach 63% and training images 70%](figures/learning-curves.png)

The best epoch was the 29th, with 63.1% of the validation images right.

## What it gets wrong

The 100 classes come in 20 groups of five, such as trees, people or large carnivores. Of the 3,660 mistakes, 31.9% stay
inside the right group. Random mistakes would do that 4% of the time. The pairs that it mixes up most look alike:

![The eight pairs of classes that are mixed up most, with examples. Maple tree and oak tree lead with 37 of 200 photos](figures/confusions.png)

The easiest classes are orange (94%), wardrobe (91%) and road (90%). The hardest are all animals: otter (25%), mouse,
possum and seal (31% each) and lizard (32%).

## Keeping the test honest

CIFAR-100 has 50,000 training images and 10,000 test images. During training something has to decide which epoch was
the best, and it is tempting to use the test images for that. But then the test accuracy is the best of many tries on
the same images, and comes out higher than the network deserves.

Here 5,000 of the training images, 50 of each class, are set aside to choose the epoch. The test images are used once,
after training. [`train()`](train.py) is never given them, and [a test](tests/test_train.py) checks that swapping them
for others changes nothing in training.

## The network

[`model.py`](model.py) has four blocks of two convolutions, with 64, 128, 256 and 512 filters at full width, and then
three fully connected layers. Each block halves the size of the image. `--width 0.5` halves every hidden layer, and
the dropout with it.

During training each image is mirrored at random and moved by up to 4 pixels. The learning rate climbs for the first 5%
of training and then falls to zero along a cosine curve.

## Run it

This needs Python 3.12 or newer. The first run downloads CIFAR-100 (169 MB).

```bash
git clone https://github.com/codechad101/cifar100-cnn.git
cd cifar100-cnn
pip install -r requirements.txt
python train.py --limit 2000 --epochs 1   # a quick check that everything works
python train.py                           # the recorded settings
python analyse.py                         # figures, from the files in results/
```

Results go to `runs/latest` unless you set `--output`. `python train.py --help` lists the other options.

To train without using your own computer, fork the repository, open its Actions tab, choose "train" and press
"Run workflow". The results are attached to the finished run.

## Files

| File | Contents |
|---|---|
| [`data.py`](data.py) | Download and the split into training, validation and test images |
| [`model.py`](model.py) | The network and its augmentation |
| [`train.py`](train.py) | Training, the choice of the best epoch, and the final test |
| [`analyse.py`](analyse.py) | Figures and the study of its mistakes |
| [`classes.csv`](classes.csv) | The 100 classes and the 20 groups they belong to, from the dataset |
| [`tests`](tests) | 14 tests, which need no download |
