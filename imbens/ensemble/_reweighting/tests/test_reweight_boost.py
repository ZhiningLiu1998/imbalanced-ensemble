"""Regression tests for the shared cost-sensitive boosting implementation."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.datasets import make_classification
from sklearn.svm import LinearSVC

from imbens.ensemble import (
    AdaCostClassifier,
    AdaUBoostClassifier,
    AsymBoostClassifier,
    CompatibleAdaBoostClassifier,
)


CLASSIFIERS = [AdaCostClassifier, AdaUBoostClassifier, AsymBoostClassifier]


@pytest.fixture
def binary_data():
    return make_classification(
        n_samples=300,
        n_features=5,
        n_informative=3,
        weights=[0.7, 0.3],
        random_state=0,
    )


def uniform_costs(classifier):
    parameter = "beta" if classifier is AdaUBoostClassifier else "cost_matrix"
    return {parameter: "uniform"}


@pytest.mark.parametrize("classifier", CLASSIFIERS)
@pytest.mark.parametrize("n_classes", [2, 3])
def test_real_boost_probability_predictions(classifier, n_classes):
    X, y = make_classification(
        n_samples=300,
        n_features=6,
        n_informative=4,
        n_classes=n_classes,
        n_clusters_per_class=1,
        random_state=0,
    )
    model = classifier(n_estimators=3, algorithm="SAMME.R", random_state=0)
    model.fit(X, y, **uniform_costs(classifier))

    staged_proba = list(model.staged_predict_proba(X))
    assert_allclose(staged_proba[0], model.estimators_[0].predict_proba(X), atol=1e-14)
    assert_allclose(staged_proba[-1], model.predict_proba(X))
    assert_allclose(staged_proba[-1].sum(axis=1), 1)
    assert np.isfinite(staged_proba).all()
    assert_array_equal(list(model.staged_predict(X))[-1], model.predict(X))


@pytest.mark.parametrize("classifier", CLASSIFIERS)
@pytest.mark.parametrize("labels", [[10, 20], ["majority", "minority"]])
def test_real_boost_error_with_nonencoded_labels(binary_data, classifier, labels):
    X, y = binary_data
    y = np.asarray(labels)[y]
    model = classifier(n_estimators=3, algorithm="SAMME.R", random_state=0)
    model.fit(X, y, **uniform_costs(classifier))

    expected_error = np.average(
        model.estimators_[0].predict(X) != y, weights=model.raw_sample_weight_
    )
    assert_allclose(model.estimator_errors_[0], expected_error)
    assert set(model.predict(X)) <= set(labels)


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_real_boost_accepts_readonly_cost_weights(binary_data, classifier, monkeypatch):
    X, y = binary_data
    model = classifier(n_estimators=3, algorithm="SAMME.R", random_state=0)
    compute_weights = model._compute_mult_in_exp_weights_array

    def readonly_weights(*args, **kwargs):
        weights = compute_weights(*args, **kwargs)
        weights.setflags(write=False)
        return weights

    monkeypatch.setattr(model, "_compute_mult_in_exp_weights_array", readonly_weights)
    model.fit(X, y, **uniform_costs(classifier))
    assert np.isfinite(model.predict_proba(X)).all()


@pytest.mark.parametrize("classifier", CLASSIFIERS)
def test_real_boost_requires_probability_estimator(binary_data, classifier):
    X, y = binary_data
    model = classifier(estimator=LinearSVC(), algorithm="SAMME.R", random_state=0)
    with pytest.raises(TypeError, match="predict_proba"):
        model.fit(X, y, **uniform_costs(classifier))


def test_adauboost_reweights_after_initialization(binary_data):
    X, y = binary_data
    model = AdaUBoostClassifier(n_estimators=10, random_state=0).fit(X, y)
    baseline = CompatibleAdaBoostClassifier(n_estimators=10, random_state=0).fit(
        X, y, sample_weight=model.raw_sample_weight_
    )
    assert not np.allclose(model.estimator_weights_, baseline.estimator_weights_)
