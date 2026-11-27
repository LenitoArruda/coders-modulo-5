# Cat vs Dog: a CNN built from scratch in TypeScript

A tiny convolutional neural network (CNN) that classifies images as **cat** or **dog**. Everything is implemented by hand in TypeScript: tensors, convolution, pooling, dense layers, activations, loss, back-propagation and the Adam optimizer. There is no machine-learning framework involved. The project was built for educational purposes (Postgraduate Program, Module 5).

## Features

- Custom `Tensor` class with row-major indexing and matrix multiplication
- Layers: `Conv2D`, `MaxPool2D`, `Dense`
- Activations: `ReLU`, `Sigmoid`
- Binary cross-entropy loss
- Optimizers: `Adam` (used for training) and `SGD`
- Manual forward and backward passes, plus earlier building blocks (single neuron, finite-difference gradient check, trainable MLP)
- Image loading for **PNG, JPEG and HEIC/HEIF**, with nearest-neighbor resizing
- Train, validation and test splits, with per-epoch metrics and a simple overfitting warning
- Model saving and loading as JSON
- Command-line tools for training and prediction

## Model architecture

Input images are resized to **32 × 32 RGB** and normalized to the 0–1 range.

| # | Layer     | Details                                |
|---|-----------|----------------------------------------|
| 1 | Conv2D    | 4 filters, 3 × 3 kernel, padding 1     |
| 2 | ReLU      |                                        |
| 3 | MaxPool   | 2 × 2                                  |
| 4 | Conv2D    | 8 filters, 3 × 3 kernel, padding 1     |
| 5 | ReLU      |                                        |
| 6 | MaxPool   | 2 × 2                                  |
| 7 | Flatten   | 8 × 8 × 8 = 512 values                 |
| 8 | Dense     | 32 units                               |
| 9 | ReLU      |                                        |
| 10 | Dense    | 1 unit                                 |
| 11 | Sigmoid  | probability that the image is a **dog** |

The output is the probability of "dog". A value of 0.5 or higher is labeled `DOG`, anything lower is labeled `CAT`. The default configuration is defined in `defaultCnnConfig()` in [src/thiny-cnn.ts](src/thiny-cnn.ts).

## Project structure

```
.
├── cli/
│   ├── train.ts          # Trains the model and saves it to models/
│   └── predict.ts        # Classifies a single image with the saved model
├── dataset/
│   ├── train/            # 20 cats + 20 dogs
│   ├── validation/       # 5 cats + 5 dogs
│   └── test/             # 5 cats + 5 dogs
├── models/
│   └── cat-vs-dog.json   # Trained weights and model config
├── src/
│   ├── tensor.ts         # Tensor data structure
│   ├── convolve2d.ts     # Conv2D layer
│   ├── maxPool2x2Window.ts # MaxPool2D layer
│   ├── dense.ts          # Fully connected layer
│   ├── activation.ts     # ReLU and Sigmoid
│   ├── bce.ts            # Binary cross-entropy loss
│   ├── adam.ts / sgd.ts  # Optimizers
│   ├── thiny-cnn.ts      # TinyCNN model (forward, backward, summary)
│   ├── dataset.ts        # Dataset splits and sample loading
│   ├── image-loader.ts   # PNG / JPEG / HEIC decoding and resizing
│   ├── training-loop.ts  # Training loop, evaluation, overfitting check
│   ├── trains.ts         # High-level train and predict helpers
│   ├── io.ts             # Save and load models
│   └── training.test.ts  # Unit tests
└── package.json
```

## Getting started

### Prerequisites

- [Node.js](https://nodejs.org/) 18 or newer (the tests use the built-in `node:test` runner)
- npm

### Installation

```bash
git clone https://github.com/LenitoArruda/coders-modulo-5.git
cd coders-modulo-5
npm install
```

The project has no build step configured. The commands below run the TypeScript files directly with [`tsx`](https://github.com/privatenumber/tsx), which is downloaded on demand by `npx`.

## Usage

### Dataset layout

Images must be placed in class folders inside each split. The folder name defines the label (`cats` = 0, `dogs` = 1):

```
dataset/
├── train/{cats,dogs}/
├── validation/{cats,dogs}/
└── test/{cats,dogs}/
```

Supported formats: `.png`, `.jpg`, `.jpeg`, `.heic`, `.heif`.

### Train

Run this from the project root, since the paths are resolved from the current working directory:

```bash
npx tsx cli/train.ts
```

Default training settings (edit them in [cli/train.ts](cli/train.ts)):

| Option          | Value |
|-----------------|-------|
| Epochs          | 8     |
| Learning rate   | 0.001 |
| Image size      | 32    |
| Optimizer       | Adam  |

For every epoch, the tool prints training and validation loss and accuracy. It warns you when the model starts to overfit (training loss going down while validation loss goes up). After the last epoch it reports the accuracy on the test split and writes the model to `models/cat-vs-dog.json`.

### Predict

Pass the path to an image:

```bash
npx tsx cli/predict.ts path/to/image.jpg
```

Example output (the numbers are illustrative):

```
Based on my prediction: Cat (23.4%) vs Dog (76.6%):
I have detected a DOG
```

### Run the tests

```bash
npx tsx --test src/training.test.ts
```

The tests cover tensor indexing, the ReLU, max-pooling and dense backward passes, and a full forward and backward step of the CNN.

## How it works

1. **Loading:** an image is decoded to RGB, resized to 32 × 32 with nearest-neighbor sampling, and converted to a channel-first tensor of shape `[3, 32, 32]` with values between 0 and 1.
2. **Forward pass:** the tensor flows through the convolution, ReLU and pooling blocks, is flattened, and goes through two dense layers. A sigmoid turns the final value into a probability.
3. **Loss:** binary cross-entropy compares the probability with the true label.
4. **Backward pass:** gradients are propagated by hand through every layer.
5. **Update:** the Adam optimizer updates the parameters after every sample (batch size of 1). The training order is shuffled at each epoch.

## Limitations

- The dataset is very small (40 training images), so accuracy will be limited and results can vary a lot between runs.
- Images are resized without keeping the aspect ratio, and resizing uses nearest-neighbor sampling.
- The network is intentionally small and runs on the CPU in plain JavaScript, so it is meant for learning rather than production use.

## Tech stack

- TypeScript / Node.js
- [`jpeg-js`](https://github.com/jpeg-js/jpeg-js), [`pngjs`](https://github.com/pngjs/pngjs) and [`heic-decode`](https://github.com/catdad-experiments/heic-decode) for image decoding

## License

ISC (see `package.json`).
