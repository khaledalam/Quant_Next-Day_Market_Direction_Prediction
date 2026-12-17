import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES
from src.models import build_model, classify, complexity_key, param_configs, predict_reference
from src.splits import Split


def test_grid_sizes():
    sizes = {n: len(param_configs(n)) for n in ["logistic_regression", "svm", "random_forest", "xgboost"]}
    assert sizes == {"logistic_regression": 5, "svm": 9, "random_forest": 18, "xgboost": 24}
    assert sum(sizes.values()) == 56


def test_scaler_fitted_on_training_rows_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    X[200:] += 5.0  # "future" rows with a different mean
    y = rng.integers(0, 2, 300)
    model = build_model("logistic_regression", {"C": 1.0}).fit(X[:200], y[:200])
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, X[:200].mean(axis=0))


def test_svm_does_not_use_probability():
    model = build_model("svm", {"C": 1.0, "gamma": "scale"})
    assert model.named_steps["model"].probability is not True
    from src.models import PROBABILISTIC
    assert "svm" not in PROBABILISTIC


def test_thresholds():
    assert classify(np.array([0.49, 0.5, 0.9]), "xgboost").tolist() == [0, 1, 1]
    assert classify(np.array([-0.1, 0.0, 0.1]), "svm").tolist() == [0, 0, 1]


def test_complexity_prefers_regularized():
    assert complexity_key("logistic_regression", {"C": 0.01}) < complexity_key("logistic_regression", {"C": 1})
    a = {"max_depth": 3, "min_samples_leaf": 100, "max_features": "sqrt"}
    b = {"max_depth": 3, "min_samples_leaf": 20, "max_features": "sqrt"}
    assert complexity_key("random_forest", a) < complexity_key("random_forest", b)


def test_references():
    idx = pd.bdate_range("2020-01-01", periods=10)
    df = pd.DataFrame({"ret_0": np.linspace(-1, 1, 10), "target": [1, 0] * 5}, index=idx)
    sp = Split("s", np.arange(5), np.arange(5, 10))
    up = predict_reference("always_up", df, [sp])
    assert up["pred"].eq(1).all()
    pers = predict_reference("persistence", df, [sp])
    assert pers["pred"].tolist() == (df["ret_0"].iloc[5:] > 0).astype(int).tolist()
