"""Test SelfPacedEnsembleClassifier."""

# Authors: Zhining Liu <zhining.liu@outlook.com>
# License: MIT

import numpy as np
import pytest
import sklearn
from scipy import sparse
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.fixes import parse_version

from imbens.datasets import make_imbalance
from imbens.ensemble import SelfPacedEnsembleClassifier

sklearn_version = parse_version(sklearn.__version__)
iris = load_iris()

X, y = make_imbalance(
    iris.data,
    iris.target,
    sampling_strategy={0: 20, 1: 25, 2: 50},
    random_state=0,
)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)


@pytest.mark.parametrize(
    "estimator",
    [
        None,
        DummyClassifier(strategy="prior"),
        DecisionTreeClassifier(),
        KNeighborsClassifier(),
        SVC(gamma="scale", probability=True),
    ],
)
@pytest.mark.parametrize(
    "params",
    ParameterGrid(
        {
            "k_bins": [1, 5],
            "n_jobs": [1, 5],
            "replacement": [False, True],
            "soft_resample_flag": [False, True],
        }
    ),
)
def test_estimator_init(estimator, params):
    """Check classification for various parameter settings."""
    if (
        params["k_bins"] == 5
        and type(estimator) is not DummyClassifier
        and (not params["replacement"] and not params["soft_resample_flag"])
    ):
        with pytest.raises(RuntimeError, match="bin with insufficient number of data"):
            spe = SelfPacedEnsembleClassifier(
                estimator=estimator, random_state=0, **params
            ).fit(X_train, y_train)
    else:
        spe = SelfPacedEnsembleClassifier(
            estimator=estimator, random_state=0, **params
        ).fit(X_train, y_train)
        spe.predict(X_test)
        spe.predict_proba(X_test)
        spe.score(X_test, y_test)
        if hasattr(estimator, "decision_function"):
            spe.decision_function(X_test)


@pytest.mark.parametrize(
    "fit_params",
    ParameterGrid(
        {
            "sample_weight": [None, np.ones(71)],
            "target_label": [0, 1, 2, -1, 42],
            "balancing_schedule": ["uniform", "progressive"],
        }
    ),
)
def test_fit_target_label(fit_params):
    """Check classification for target_label settings (int)."""
    expect_target_distrs = {
        0: {1: 14, 2: 14, 0: 14},
        1: {1: 19, 2: 19, 0: 14},
        2: {1: 19, 2: 38, 0: 14},
    }
    if fit_params["target_label"] in [0, 1, 2]:
        spe = SelfPacedEnsembleClassifier(random_state=0).fit(
            X_train, y_train, **fit_params
        )
        expect_target_distr = expect_target_distrs[fit_params["target_label"]]
        assert spe.target_distr_ == expect_target_distr
        spe.predict(X_test)
        spe.predict_proba(X_test)
        spe.score(X_test, y_test)
    else:
        with pytest.raises(ValueError, match="is not present in the data"):
            spe = SelfPacedEnsembleClassifier(random_state=0).fit(
                X_train, y_train, **fit_params
            )


@pytest.mark.parametrize(
    "fit_params",
    ParameterGrid(
        {
            "sample_weight": [None, np.ones(71)],
            "n_target_samples": [10, 20, 50, -5],
            "balancing_schedule": ["uniform", "progressive"],
        }
    ),
)
def test_fit_target_samples_int(fit_params):
    """Check classification for target_samples settings (int)."""
    expect_target_distrs = {
        10: {1: 10, 2: 10, 0: 10},
        20: {1: 19, 2: 20, 0: 14},
    }

    if fit_params["n_target_samples"] > 38:
        with pytest.raises(
            ValueError, match="'n_target_samples' > the number of samples"
        ):
            spe = SelfPacedEnsembleClassifier(random_state=0).fit(
                X_train, y_train, **fit_params
            )
    elif fit_params["n_target_samples"] <= 0:
        with pytest.raises(ValueError, match="'n_target_samples' must be positive"):
            spe = SelfPacedEnsembleClassifier(random_state=0).fit(
                X_train, y_train, **fit_params
            )
    else:
        spe = SelfPacedEnsembleClassifier(random_state=0).fit(
            X_train, y_train, **fit_params
        )
        expect_target_distr = expect_target_distrs[fit_params["n_target_samples"]]
        assert spe.target_distr_ == expect_target_distr
        spe.predict(X_test)
        spe.predict_proba(X_test)
        spe.score(X_test, y_test)


@pytest.mark.parametrize("n_target_samples_idx", [0, 1, 2, 3, 4])
@pytest.mark.parametrize(
    "fit_params",
    ParameterGrid(
        {
            "sample_weight": [None, np.ones(71)],
            "balancing_schedule": ["uniform", "progressive"],
        }
    ),
)
def test_fit_target_samples_dict(n_target_samples_idx, fit_params):
    """Check classification for target_samples settings (dict)."""
    input_n_target_samples_dict = {
        0: {1: 5, 2: 10},
        1: {0: 5, 1: 5, 2: 10},
        2: {0: 5, 1: 5, 2: 0},
        3: {0: 5, 1: 5, 2: -10},
        4: {0: 5, 1: 5, 2: 50},
    }
    expect_target_distrs = {
        0: {1: 5, 2: 10, 0: 14},
        1: {0: 5, 1: 5, 2: 10},
    }
    fit_params["n_target_samples"] = input_n_target_samples_dict[n_target_samples_idx]

    if n_target_samples_idx in [0, 1]:
        spe = SelfPacedEnsembleClassifier(random_state=0).fit(
            X_train, y_train, **fit_params
        )
        expect_target_distr = expect_target_distrs[n_target_samples_idx]
        assert spe.target_distr_ == expect_target_distr
        spe.predict(X_test)
        spe.predict_proba(X_test)
        spe.score(X_test, y_test)
    elif n_target_samples_idx in [2, 3]:
        with pytest.raises(
            ValueError, match="The number of samples in a class must > 0"
        ):
            spe = SelfPacedEnsembleClassifier(random_state=0).fit(
                X_train, y_train, **fit_params
            )
    elif n_target_samples_idx in [4]:
        with pytest.raises(ValueError, match="The target number of samples of class"):
            spe = SelfPacedEnsembleClassifier(random_state=0).fit(
                X_train, y_train, **fit_params
            )


@pytest.mark.parametrize("n_target_samples", [10, {2: 10}], ids=["int", "dict"])
def test_fit_target_label_target_samples_error(n_target_samples):
    """Ensure we raise an error when set both target_label and n_target_samples"""
    with pytest.raises(ValueError, match="cannot be specified at the same time"):
        spe = SelfPacedEnsembleClassifier(random_state=0).fit(
            X_train,
            y_train,
            target_label=0,
            n_target_samples=n_target_samples,
        )


@pytest.mark.parametrize("batch_size", [1, 7, np.int64(32), 1000])
@pytest.mark.parametrize("soft_resample_flag", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_prediction_batches_preserve_training(batch_size, soft_resample_flag, weighted):
    params = dict(
        n_estimators=5, random_state=42, n_jobs=1,
        soft_resample_flag=soft_resample_flag,
    )
    weights = np.linspace(1, 2, len(y_train)) if weighted else None
    full = SelfPacedEnsembleClassifier(**params).fit(
        X_train, y_train, sample_weight=None if weights is None else weights.copy()
    )
    batched = SelfPacedEnsembleClassifier(
        prediction_batch_size=batch_size, **params
    ).fit(
        X_train, y_train, sample_weight=None if weights is None else weights.copy()
    )
    for expected, actual in zip(full.samplers_, batched.samplers_):
        np.testing.assert_array_equal(expected.sample_indices_, actual.sample_indices_)
    np.testing.assert_array_equal(full.y_pred_proba_latest, batched.y_pred_proba_latest)
    np.testing.assert_array_equal(full.predict_proba(X_test), batched.predict_proba(X_test))
    np.testing.assert_array_equal(full.predict(X_test), batched.predict(X_test))


@pytest.mark.parametrize("matrix_type", [sparse.csr_matrix, sparse.csc_matrix])
def test_prediction_batches_accept_sparse(matrix_type):
    params = dict(n_estimators=3, random_state=42, n_jobs=1)
    expected = SelfPacedEnsembleClassifier(**params).fit(X_train, y_train)
    actual = SelfPacedEnsembleClassifier(prediction_batch_size=7, **params).fit(
        matrix_type(X_train), y_train
    )
    np.testing.assert_array_equal(
        expected.predict_proba(X_test), actual.predict_proba(matrix_type(X_test))
    )


def test_memmap_predictions_are_bounded(tmp_path, monkeypatch):
    disk = np.memmap(
        tmp_path / "features.bin", dtype=X_train.dtype, mode="w+", shape=X_train.shape
    )
    disk[:] = X_train
    calls = []
    original = DecisionTreeClassifier.predict_proba

    def record(estimator, features, **kwargs):
        calls.append((features.shape[0], np.shares_memory(features, disk)))
        return original(estimator, features, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "predict_proba", record)
    model = SelfPacedEnsembleClassifier(
        n_estimators=3, prediction_batch_size=8, random_state=42, n_jobs=1
    ).fit(disk, y_train)
    assert calls
    assert all(rows <= 8 and shares_disk for rows, shares_disk in calls)
    calls.clear()
    model.predict_proba(disk)
    assert calls
    assert all(rows <= 8 for rows, _ in calls)


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True, "8"])
def test_invalid_prediction_batch_size(batch_size):
    with pytest.raises(ValueError, match="prediction_batch_size.*positive integer"):
        SelfPacedEnsembleClassifier(prediction_batch_size=batch_size).fit(
            X_train, y_train
        )


def test_prediction_batch_validation():
    model = SelfPacedEnsembleClassifier(prediction_batch_size=8, n_estimators=3)
    with pytest.raises(NotFittedError):
        model.predict_proba(X_test)
    model.fit(X_train, y_train)
    with pytest.raises(ValueError, match="Number of features"):
        model.predict_proba(X_test[:, :-1])
