# CIFAR-100 with a small convolutional network

[![tests](https://github.com/codechad101/cifar100-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/codechad101/cifar100-cnn/actions/workflows/tests.yml)

A convolutional network that sorts tiny colour photos (32 × 32 pixels) into 100 classes, from apples to worms. Trained
from scratch in Keras for under two hours, on a free GitHub machine without a GPU, it gets 65.7% of the test photos
right. A smaller version, with every hidden layer half as wide, needs only 40 minutes and gets 63.4% right.

## Results

Below, the two networks are called full width and half width. Their accuracy is measured on the 10,000 test photos:

| Network | First guess right | Right class in the first five guesses | Parameters | Training time |
|---|---|---|---|---|
| Full width | 65.65% | 89.08% | 7.37 million | 111 minutes |
| Half width | 63.40% | 88.46% | 1.86 million | 40 minutes |
| Blind guessing | 1.00% | 5.00% | | |

The full-width network gets 2.25 percentage points more right, with four times as many parameters and twice the dropout.
Each network was trained once, so part of that difference may be chance.

Both runs went through the training images 30 times (30 epochs) on GitHub Actions, with
[this workflow](.github/workflows/train.yml), on four virtual processors of an Intel Xeon Platinum. It was an 8573C for
full width and an 8370C for half width, so the two times are only roughly comparable. [`results/`](results) holds what
each run recorded: the history, the settings and the first five guesses for every test photo.

The validation images in this figure are 5,000 photos that were kept out of training, to choose the best epoch:

![Accuracy after each of 30 epochs. At full width, validation images reach 64% and training images 73%. At half width they reach 63% and 70%](figures/learning-curves.png)

The best epochs were the 28th at full width, with 64.4% of the validation images right, and the 29th at half width, with
63.1%.

## What it gets wrong

This part is about the network at full width. The 100 classes come in 20 groups of five, such as trees, people or large
carnivores. Of its 3,435 mistakes, 33.0% stay inside the right group. Random mistakes would do that 4% of the time. The
pairs that it mixes up most look alike:

![The eight pairs of classes that are mixed up most, with examples. Girl and woman lead with 42 of 200 photos](figures/confusions.png)

The easiest classes are orange (95%), wardrobe (93%) and motorcycle (91%). The hardest are all animals: otter (26%),
seal (30%), lizard (36%) and squirrel (37%).

## Keeping the test honest

CIFAR-100 has 50,000 training images and 10,000 test images. During training something has to decide which epoch was
the best, and it is tempting to use the test images for that. But then the test accuracy is the best of many tries on
the same images, and comes out higher than the network deserves.

Here 5,000 of the training images, 50 of each class, are set aside to choose the epoch. The test images are used once
per run, after training. [`train()`](train.py) is never given them, and [a test](tests/test_train.py) checks that
swapping them for others changes nothing in training.

## The network

[`model.py`](model.py) has four blocks of two convolutions, with 64, 128, 256 and 512 filters at full width, and then
three fully connected layers. Each block halves the height and the width of the image. `--width 0.5` halves the number
of filters or units in every hidden layer, which leaves about a quarter of the parameters, and halves the dropout rates.

During training each image is mirrored at random and moved by up to 4 pixels. The learning rate climbs for the first 5%
of training and then falls to zero along a cosine curve.

## Run it

This needs Python 3.12, 3.13 or 3.14. The first run downloads CIFAR-100 (169 MB).

```bash
git clone https://github.com/codechad101/cifar100-cnn.git
cd cifar100-cnn
pip install -r requirements.txt
python train.py --limit 2000 --epochs 1               # a quick check that everything works
python train.py --output runs/half-width              # half width, as recorded
python train.py --width 1 --output runs/full-width    # full width, as recorded
python analyse.py                                     # figures, from the recorded runs in results/
```

Without `--output`, results go to `runs/latest` and replace what is there. `python train.py --help` lists the other
options. To draw the figures from your own runs, copy both folders from `runs/` to `results/` first.

To train without using your own computer, fork the repository, open its Actions tab, choose "train" and press
"Run workflow". It trains the half-width network unless you change the width to 1. The results are attached to the
finished run.

## Files

| File | Contents |
|---|---|
| [`data.py`](data.py) | Download and the split into training, validation and test images |
| [`model.py`](model.py) | The network and its augmentation |
| [`train.py`](train.py) | Training, the choice of the best epoch, and the final test |
| [`analyse.py`](analyse.py) | The figures, and the study of the full-width network's mistakes |
| [`classes.csv`](classes.csv) | The 100 classes and the 20 groups they belong to, from the dataset |
| [`tests`](tests) | 14 tests, which need no download |
