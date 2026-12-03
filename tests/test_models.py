import numpy as np
import pytest

from cyberbullying import models


def test_linear_models_fit_and_predict_probabilities():
    texts = ["old boomer school"] * 10 + ["muslim christian church"] * 10
    labels = [0] * 10 + [1] * 10
    for build in (models.tfidf_logreg, models.tfidf_random_forest):
        model = build().fit(texts, labels)
        proba = model.predict_proba(["school boomer", "church"])
        assert proba.shape == (2, 2)
        assert list(proba.argmax(axis=1)) == [0, 1]


@pytest.mark.parametrize("builder", ["build_cnn", "build_bilstm"])
def test_neural_models_output_one_probability_per_class(builder):
    pytest.importorskip("keras")
    model = getattr(models, builder)(n_classes=6, vocab_size=50, max_len=20)
    out = model.predict(np.random.default_rng(0).integers(1, 50, size=(3, 20)), verbose=0)
    assert out.shape == (3, 6)
    assert np.allclose(out.sum(axis=1), 1, atol=1e-5)
