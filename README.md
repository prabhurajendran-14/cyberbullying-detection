# Fine-grained cyberbullying detection on tweets

[![CI](https://github.com/prabhurajendran-14/cyberbullying-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/prabhurajendran-14/cyberbullying-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/Keras-TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repo classifies tweets into **six types**: cyberbullying targeting **age**, **ethnicity**, **gender** or **religion**, **other** cyberbullying, and **not cyberbullying**. It compares a CNN and a bidirectional LSTM with TF-IDF random forest and logistic regression models.

It is based on my MSc Data Science dissertation at Lancaster University, *Cyberbullying on the Internet* (September 2024, supervised by Prof Ruslan Mitkov). The code has been rebuilt to give a clean, reproducible evaluation.

> ⚠️ The dataset contains offensive and abusive language.

## Results

The test set is 6,431 held-out tweets. None of them, and no variant of them, was seen in training or used to choose a model.

| Model | Accuracy | Macro F1 | Macro ROC-AUC | Training time (2 CPU cores) |
| --- | --- | --- | --- | --- |
| **TF-IDF + random forest** | **0.869** | **0.853** | **0.978** | 23 s |
| TF-IDF + logistic regression | 0.864 | 0.848 | 0.977 | 4 s |
| BiLSTM | 0.856 | 0.839 | 0.975 | 5.6 min |
| CNN | 0.842 | 0.826 | 0.974 | 1.3 min |

<p align="center"><img src="results/figures/per_class_f1.png" width="820" alt="Per-class F1 for each model"></p>

**What the results show:**

- **Targeted abuse is easy to detect; general abuse is hard.** Every model scores F1 above 0.95 on age, ethnicity and religion, and about 0.87 on gender. The hard classes are *not cyberbullying* (F1 ≈ 0.63) and *other cyberbullying* (F1 ≈ 0.65–0.69). These two get confused with each other, because "other" has no single vocabulary that marks it out.
- **The deep models don't beat the TF-IDF models.** This matches the dissertation's main finding that random forest was the strongest overall model. A logistic regression that trains in 4 seconds is within 0.5 points of the best model. Tweets are short, and the signal is mostly in particular words, which bag-of-words models capture well.

Confusion matrices for each model are in [`results/figures/`](results/figures/). Full classification reports are in [`results/report_*.txt`](results/) and all metrics are in [`results/metrics.json`](results/metrics.json).

## What changed since the dissertation

In the original pipeline, text augmentation was applied **before** the train/test split. The *not cyberbullying* and *other cyberbullying* classes were each given three synthetic copies per tweet, made by synonym replacement and random word deletion and swaps, and only then were the data split. That caused two problems:

1. **Leakage.** Augmented copies of the same tweet ended up in both training and test data.
2. **An unrepresentative test set.** About half of the 17,292 test tweets were synthetic, and the two augmented classes made up 64% of it. The reported accuracies (CNN 0.77, RNN 0.76, random forest 0.82) therefore measured performance on altered text, not on real tweets.

This version:

- **Splits before anything else.** Data is cleaned and de-duplicated first, including dropping tweets that appear with conflicting labels. Then it is split 70/15/15 into stratified train, validation and test sets. The validation set handles early stopping, and the test set is used once.
- **Doesn't augment.** The original classes were already balanced (about 7,800–8,000 tweets each), so augmentation isn't needed here.
- **Adds a logistic regression baseline** to show how much the neural models add.
- **Fits the vocabulary on training data only.**
- **Simplifies preprocessing.** It now uses regular expressions and scikit-learn's stop-word list, so it doesn't need NLTK downloads. The original used NLTK lemmatisation.

The core comparison and conclusions still hold. The numbers are now honest estimates of performance on unseen tweets, and they are higher than originally reported.

The original notebook and script are kept, with outputs cleared, in [`notebooks/2024-dissertation/`](notebooks/2024-dissertation/).

## Run it

```bash
uv sync --group dev                       # scikit-learn models
uv run python -m cyberbullying.train --models logreg rf

uv sync --group dev --extra neural        # + TensorFlow for the CNN and BiLSTM
uv run python -m cyberbullying.train      # all four models (~8 min on CPU)
uv run python -m cyberbullying.figures    # per-class F1 chart
uv run pytest
```

## Layout

```text
src/cyberbullying/
  data.py      cleaning, de-duplication, stratified train/val/test split
  models.py    TF-IDF + LR / RF pipelines, CNN and BiLSTM architectures
  train.py     training, evaluation, reports and confusion matrices
  figures.py   per-class F1 comparison
data/cyberbullying_tweets.csv
notebooks/2024-dissertation/   original code
```

## Data

The dataset is 47,692 tweets from J. Wang, K. Fu and C.T. Lu, "SOSNet: A Graph Convolutional Network Approach to Fine-Grained Cyberbullying Detection", *IEEE BigData 2020*, pp. 1699–1708. It is released under **CC BY 4.0** and included in [`data/`](data/). After cleaning and removing duplicates, 42,872 tweets remain.
