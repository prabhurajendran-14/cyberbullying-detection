"""Models compared in the dissertation, plus a linear baseline.

* TF-IDF + logistic regression: a strong, fast linear baseline (new)
* TF-IDF + random forest
* word-level CNN
* bidirectional LSTM

The neural models follow the dissertation's architectures (5,000-word
vocabulary, 100-token sequences, 128-dimensional embeddings).
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

VOCAB_SIZE = 5000
MAX_LEN = 100
EMBED_DIM = 128


def tfidf_logreg(seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)),
            ("clf", LogisticRegression(C=4.0, max_iter=2000, random_state=seed)),
        ]
    )


def tfidf_random_forest(seed: int = 42) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=VOCAB_SIZE)),
            (
                "clf",
                RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed),
            ),
        ]
    )


def build_cnn(n_classes: int, vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN):
    """Two-layer 1D CNN over word embeddings (dissertation chapter 3.7.1)."""
    from keras import Sequential, layers, regularizers

    l2 = regularizers.l2(1e-4)
    return Sequential(
        [
            layers.Input(shape=(max_len,)),
            layers.Embedding(vocab_size, EMBED_DIM),
            layers.Conv1D(128, 5, activation="relu", kernel_regularizer=l2),
            layers.BatchNormalization(),
            layers.MaxPooling1D(2),
            layers.Dropout(0.5),
            layers.Conv1D(64, 5, activation="relu", kernel_regularizer=l2),
            layers.BatchNormalization(),
            layers.GlobalMaxPooling1D(),
            layers.Dense(64, activation="relu", kernel_regularizer=l2),
            layers.Dropout(0.5),
            layers.Dense(n_classes, activation="softmax"),
        ],
        name="cnn",
    )


def build_bilstm(n_classes: int, vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN):
    """Two stacked bidirectional LSTMs (dissertation chapter 3.7.3)."""
    from keras import Sequential, layers

    return Sequential(
        [
            layers.Input(shape=(max_len,)),
            layers.Embedding(vocab_size, EMBED_DIM, mask_zero=True),
            layers.SpatialDropout1D(0.3),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.Bidirectional(layers.LSTM(64)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(n_classes, activation="softmax"),
        ],
        name="bilstm",
    )


def make_vectoriser(vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN):
    """Keras text vectoriser: words -> padded integer sequences."""
    from keras import layers

    return layers.TextVectorization(
        max_tokens=vocab_size, output_mode="int", output_sequence_length=max_len, standardize=None
    )
