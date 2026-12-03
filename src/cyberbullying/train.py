"""Train and evaluate the models on a held-out test set.

Usage::

    python -m cyberbullying.train                       # all four models
    python -m cyberbullying.train --models logreg rf    # just the fast ones
    python -m cyberbullying.train --epochs 3            # quicker neural runs

Writes ``results/metrics.json``, a classification report per model and
confusion-matrix figures.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)

from cyberbullying import models  # noqa: E402
from cyberbullying.data import CLASSES, load_tweets, split  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"
NAMES = {
    "logreg": "TF-IDF + logistic regression",
    "rf": "TF-IDF + random forest",
    "cnn": "CNN",
    "bilstm": "BiLSTM",
}


def _scores(y_true: np.ndarray, proba: np.ndarray) -> dict:
    y_pred = proba.argmax(axis=1)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
        "macro_roc_auc": round(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"), 4),
        "per_class_f1": {
            c: round(s, 4)
            for c, s in zip(CLASSES, f1_score(y_true, y_pred, average=None, labels=range(len(CLASSES))), strict=True)
        },
    }


def _fit_sklearn(name, data, y, seed):
    model = models.tfidf_logreg(seed) if name == "logreg" else models.tfidf_random_forest(seed)
    model.fit(data.train["clean"], y["train"])
    return model.predict_proba(data.test["clean"])


def _fit_keras(name, data, y, seed, epochs):
    import keras

    keras.utils.set_random_seed(seed)
    vectoriser = models.make_vectoriser()
    vectoriser.adapt(data.train["clean"].to_numpy())
    x = {part: vectoriser(getattr(data, part)["clean"].to_numpy()) for part in ("train", "val", "test")}

    build = models.build_cnn if name == "cnn" else models.build_bilstm
    model = build(len(CLASSES))
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        x["train"],
        y["train"],
        validation_data=(x["val"], y["val"]),
        epochs=epochs,
        batch_size=64,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=1),
        ],
        verbose=2,
    )
    return model.predict(x["test"], verbose=0)


def _plot_confusion(y_true, proba, title, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        proba.argmax(axis=1),
        display_labels=[c.replace("_", "\n") for c in CLASSES],
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate cyberbullying classifiers.")
    parser.add_argument("--models", nargs="+", default=list(NAMES), choices=list(NAMES))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = load_tweets()
    data = split(df, seed=args.seed)
    index = {c: i for i, c in enumerate(CLASSES)}
    y = {part: getattr(data, part)["label"].map(index).to_numpy() for part in ("train", "val", "test")}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)
    metrics_path = RESULTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["data"] = {
        "tweets_after_cleaning": len(df),
        "train": len(data.train),
        "val": len(data.val),
        "test": len(data.test),
    }

    for name in args.models:
        start = time.time()
        if name in ("logreg", "rf"):
            proba = _fit_sklearn(name, data, y, args.seed)
        else:
            proba = _fit_keras(name, data, y, args.seed, args.epochs)
        scores = _scores(y["test"], proba)
        scores["train_seconds"] = round(time.time() - start, 1)
        metrics.setdefault("models", {})[name] = {"name": NAMES[name], **scores}

        report = classification_report(y["test"], proba.argmax(axis=1), target_names=list(CLASSES), digits=3)
        (RESULTS / f"report_{name}.txt").write_text(report)
        _plot_confusion(y["test"], proba, NAMES[name], RESULTS / "figures" / f"confusion_{name}.png")
        print(f"\n{NAMES[name]}: accuracy {scores['accuracy']:.3f}, macro F1 {scores['macro_f1']:.3f}")
        print(report)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
