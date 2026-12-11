import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_diabetes

from automl_fe import FeatureEngineering, SelectionComparator


def test_filter_fit_transform_keeps_rows_and_selected_columns():
    d = load_iris(as_frame=True)
    X, y = d.data, d.target
    model = FeatureEngineering(selection_method="filter", n_features=2, task="classification", verbose=0)
    Xt = model.fit_transform(X, y)
    assert Xt.shape[0] == len(X)
    assert 1 <= Xt.shape[1] <= 2  # correlation filtering can remove redundant features
    assert list(Xt.columns) == model.selected_features_


def test_mixed_data_and_missing_values():
    X = pd.DataFrame({"num": [1.0, np.nan, 3.0, 4.0, 5.0, 6.0],
                      "category": ["a", "b", "a", None, "c", "b"],
                      "empty": [np.nan] * 6})
    y = pd.Series([0, 1, 0, 1, 0, 1])
    model = FeatureEngineering(selection_method="filter", n_features=2, task="classification", verbose=0)
    Xt = model.fit_transform(X, y)
    assert len(Xt) == len(y)
    assert Xt.shape[1] >= 1
    Xt2 = model.transform(pd.DataFrame({"num": [2.0], "category": ["new-category"], "empty": [np.nan]}))
    assert list(Xt2.columns) == list(Xt.columns)


def test_auto_selection_runs():
    d = load_iris(as_frame=True)
    model = FeatureEngineering(selection_method="auto", n_features=2, task="classification", verbose=0)
    model.fit(d.data, d.target)
    assert model.selection_report_["method"] in {"filter", "embedded", "mrmr"}
    assert len(model.selected_features_) == 2


def test_comparator_runs_without_preselection_leakage():
    d = load_iris(as_frame=True)
    comparator = SelectionComparator(
        methods=["filter", "mrmr"], n_features=2, task="classification", cv=3,
        random_state=7, verbose=0,
    )
    results = comparator.compare(d.data, d.target)
    assert len(results) == 2
    assert "accuracy_mean" in results.columns
    assert comparator.best_method_ in {"filter", "mrmr"}


def test_regression_pipeline():
    d = load_diabetes(as_frame=True)
    X, y = d.data, d.target
    model = FeatureEngineering(selection_method="embedded", n_features=4, task="regression", verbose=0)
    Xt = model.fit_transform(X, y)
    assert Xt.shape == (len(X), 4)


def test_public_auto_select_method_runs():
    d = load_iris(as_frame=True)
    model = FeatureEngineering(n_features=2, task="classification", random_state=11, verbose=0)
    result = model.auto_select(d.data, d.target, methods=["filter", "mrmr"], cv=3)
    assert result["best_method"] in {"filter", "mrmr"}
    assert model.fitted_
