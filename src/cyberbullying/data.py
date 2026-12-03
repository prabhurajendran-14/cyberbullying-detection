"""Loading, cleaning and splitting the cyberbullying tweets dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

CLASSES = (
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion",
)
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "cyberbullying_tweets.csv"

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HTML_ENTITY = re.compile(r"&\w+;")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_REPEATS = re.compile(r"(.)\1{2,}")  # "soooo" -> "soo"


def clean_text(text: str, remove_stopwords: bool = True) -> str:
    """Normalise a tweet for modelling.

    Lower-cases, drops URLs, @mentions and HTML entities, keeps hashtag words
    without the ``#``, removes non-letters, squeezes letters repeated three or
    more times, and (optionally) removes English stop words.
    """
    text = _URL.sub(" ", str(text))
    text = _MENTION.sub(" ", text)
    text = _HTML_ENTITY.sub(" ", text)
    text = _NON_ALPHA.sub(" ", text.lower())
    text = _REPEATS.sub(r"\1\1", text)
    tokens = text.split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def load_tweets(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Load the dataset, clean it and remove duplicates.

    Duplicate tweets are dropped *before* any split so the same text can't sit
    in both training and test data. Texts that appear with more than one label
    are dropped altogether, and so are tweets that are empty after cleaning.
    """
    df = pd.read_csv(path).rename(columns={"tweet_text": "text", "cyberbullying_type": "label"})
    df["clean"] = df["text"].map(clean_text)
    df = df[df["clean"].str.len() > 0]

    labels_per_text = df.groupby("clean")["label"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    df = df[~df["clean"].isin(conflicting)]
    return df.drop_duplicates("clean").reset_index(drop=True)


@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def split(df: pd.DataFrame, val_size: float = 0.15, test_size: float = 0.15, seed: int = 42) -> Split:
    """Stratified train / validation / test split.

    The validation set is for early stopping and model selection; the test set
    is used once, for the final numbers.
    """
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    relative_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=relative_val, stratify=train_val["label"], random_state=seed)
    return Split(train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True))
