# CIFAR-100 with a small convolutional network

[![tests](https://github.com/codechad101/cifar100-cnn/actions/workflows/tests.yml/badge.svg)](https://github.com/codechad101/cifar100-cnn/actions/workflows/tests.yml)

A convolutional network that sorts tiny colour photos (32 × 32 pixels) into 100 classes, from apples to worms. It is
trained from scratch in Keras, on a free GitHub machine without a GPU.

## Results

The recorded run is training on GitHub Actions. Its results will replace this paragraph.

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
