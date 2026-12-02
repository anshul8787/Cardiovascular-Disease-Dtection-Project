# Cardiovascular-Disease-Dtection-Project
Cardiovascular Disease Classifier — Hyperparameter Tuning & Training

Author: Anshul Choudhary

Enrollment No: 2302320049

Course: B.Tech CSE (AI & ML)

A PyTorch training and hyperparameter tuning pipeline for predicting cardiovascular disease using CardioDiseaseClassifier.

Overview

This project includes:

Grid Search Hyperparameter Tuning across epochs, batch sizes, and learning rates.

Best Parameter Training to train the model with the optimal configuration and record training/validation loss curves.

Fast Smoke-Test Mode using dataset subsets (torch.utils.data.Subset) for ~1-second pipeline verification before running full training.

Requirements

Python 3.8+

PyTorch (torch)

Any data preprocessing utilities used in dataloader_bz (e.g., numpy, pandas, scikit-learn)

Install dependencies:

pip install torch numpy pandas scikit-learn

Project Structure

CardioDiseaseClassifier(num_features) — PyTorch neural network model for tabular cardiovascular feature classification.

dataloader_bz(batch_size) — Returns (num_features, train_loader, val_loader, test_loader).

training_epoch_lr(model, epochs, lr, train_loader, val_loader) — Runs the training and validation loop and returns a dictionary containing "train" and "val" loss histories.

Usage

Hyperparameter Grid Search
Searches over combinations of epochs, batch_sz, and lr:

Full Run Settings:

epoch_list = [5, 10]

batch_sz_list = [6, 12]

lr_list = [0.5, 0.1]

Fast Smoke-Test Settings (~1 sec):

epoch_list = [1, 2]

batch_sz_list = [64, 128]

Uses Subset on the training (512 samples) and validation (256 samples) datasets to verify shapes and training flow quickly.

Best Parameter Training
Trains the final model with the chosen hyperparameters (epochs = 5, batch_sz = 12, lr = 0.5 for full runs, or subset settings for rapid checks) and extracts loss metrics:

if losses is not None: train_losses = losses["train"] val_losses = losses["val"]

Reproducibility

All model initializations use a fixed random seed (torch.manual_seed(101)) prior to instantiating CardioDiseaseClassifier(num_features) so parameter comparisons remain consistent across runs.

Notes & Tips

Switching Between Test and Full Runs: Use the Subset + larger batch size (64 or 128) configuration to verify changes in ~1 second, then switch back to the full train_loader and val_loader with batch_sz = 12 and epochs = 5 for final results.

Learning Rate Check: A learning rate of 0.5 is relatively aggressive; monitor val_losses closely for divergence or NaN values and fall back to 0.1 or lower if needed.
