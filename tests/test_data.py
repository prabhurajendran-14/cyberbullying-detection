import pandas as pd
import pytest

from cyberbullying.data import CLASSES, clean_text, load_tweets, split


def test_clean_text_strips_noise():
    raw = "@user Sooooo ANGRY!!! see https://t.co/x #MKR &amp; the 2 of them"
    assert clean_text(raw) == "soo angry mkr"
    assert clean_text(raw, remove_stopwords=False) == "soo angry see mkr the of them"


@pytest.fixture
def tiny_csv(tmp_path):
    import itertools
    import string

    words = ("".join(p) for p in itertools.product(string.ascii_lowercase, repeat=3))
    rows = [{"tweet_text": f"tweet about {label} {next(words)}", "cyberbullying_type": label} for label in CLASSES * 20]
    rows.append(dict(rows[0]))  # duplicate
    rows.append({"tweet_text": "shared text here", "cyberbullying_type": "age"})  # conflicting labels
    rows.append({"tweet_text": "shared text here", "cyberbullying_type": "gender"})
    rows.append({"tweet_text": "@only_a_mention", "cyberbullying_type": "age"})  # empty after cleaning
    path = tmp_path / "tweets.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_drops_duplicates_conflicts_and_empties(tiny_csv):
    df = load_tweets(tiny_csv)
    assert len(df) == 120
    assert df["clean"].is_unique
    assert "shared text" not in set(df["clean"])


def test_split_is_disjoint_and_stratified(tiny_csv):
    df = load_tweets(tiny_csv)
    parts = split(df, val_size=0.2, test_size=0.2)
    sets = [set(p["clean"]) for p in (parts.train, parts.val, parts.test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in sets) == len(df)
    assert parts.test["label"].value_counts().nunique() == 1  # 4 of each class
