# BERT4Rec on MovieLens 1M with Genre Embedding and Optuna HPO

This project implements a BERT4Rec-based recommendation system on the MovieLens 1M dataset using PyTorch. It supports optional genre embeddings and hyperparameter tuning via Optuna.

## Overview

The model predicts future movie interactions by treating movie sequences as language sequences, applying the BERT architecture. Movie ratings are converted into sequences, where movies rated 4 or higher are treated as positive feedback. Users with at least 5 positive ratings are used to build training sequences.

## Features

* Preprocessing of the MovieLens 1M dataset
* Sequence generation based on implicit feedback
* BERT4Rec model with optional genre embeddings
* Training with a fixed configuration or hyperparameter optimization (HPO)
* Evaluation with NDCG\@10 and Recall\@10
* Visualization of training loss, NDCG, and Recall over epochs
* Study saving/loading and reusable trained model

## Usage

### 1. Train with Default Settings

```bash
python assignment2.py --mode default
```

To include genre embeddings:

```bash
python assignment2.py --mode default --use_genres
```

### 2. Run Hyperparameter Optimization

```bash
python assignment2.py --mode hpo
```

With genre embeddings:

```bash
python assignment2.py --mode hpo --use_genres
```

### 3. Evaluate a Saved Model

```bash
python assignment2.py --mode eval --model_path best_model.pt
```

If the model uses genres:

```bash
python assignment2.py --mode eval --model_path best_model.pt --use_genres
```

## Files

* `assignment2.py`: Main runner script with all training and evaluation logic.
* `study.pkl`: Saved Optuna study.
* `best_model.pt`: Saved model weights.
* `data/`: Folder where MovieLens 1M is automatically downloaded and processed.

## Requirements

Install required libraries with:

```bash
pip install -r requirements.txt
```

## Notes

* The MovieLens 1M dataset is downloaded automatically.
* All configuration options (e.g., batch size, dropout, epochs) are set in the script.
