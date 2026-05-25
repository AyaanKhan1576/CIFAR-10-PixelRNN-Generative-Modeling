# CIFAR-10 PixelRNN Generative Modeling

This repository contains the generative image modeling part of the assignment. It implements and compares PixelCNN, Row LSTM, and Diagonal BiLSTM models on CIFAR-10 using autoregressive pixel prediction.

## What This Project Does

The project studies how different PixelRNN-style architectures model images one pixel at a time. It includes:

- CIFAR-10 preprocessing for autoregressive training
- PixelCNN with masked convolutions
- Row LSTM with recurrent spatial processing
- Diagonal BiLSTM with skewing and bidirectional context
- GPU-aware training improvements, including mixed precision support when available
- loss and bits-per-dimension reporting
- checkpoint saving for the best model of each variant

## Repository Layout

- `main.ipynb` - Main notebook for the PixelCNN, Row LSTM, and Diagonal BiLSTM experiments.

## Setup

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install the required packages.

Example:

```bash
pip install torch torchvision numpy matplotlib seaborn tqdm
```

If you have CUDA available, install the matching GPU build of PyTorch.

## How To Run

Open `main.ipynb` and run the notebook from top to bottom.

The notebook loads CIFAR-10, trains the three autoregressive models, compares their validation and test behavior, and saves the best checkpoints.

## Outputs

This project generates model weights, plots, and performance summaries. Those artifacts are ignored by Git so the repository stays small and easy to publish.
