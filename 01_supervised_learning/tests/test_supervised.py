r"""
Unit Tests for 01_supervised_learning suite.
"""

import numpy as np
import pytest

from supervised.linear_models import LinearRegressionOLS, RidgeRegression, LassoCoordinateDescent, LogisticRegression
from supervised.support_vector_machines import SupportVectorMachineSMO, RBFKernel
from supervised.tree_ensembles import DecisionTreeRegressor, DecisionTreeClassifier, RandomForestClassifier, GradientBoostedTrees
from supervised.naive_bayes import GaussianNaiveBayes, MultinomialNaiveBayes
from supervised.neighbors_kdtree import KDTree, KNeighborsClassifier


def test_linear_regression_models():
    rng = np.random.RandomState(42)
    X = rng.normal(0, 1, size=(50, 3))
    true_w = np.array([2.0, -1.5, 0.5])
    y = X @ true_w + 3.0 + rng.normal(0, 0.05, size=50)

    # OLS
    ols = LinearRegressionOLS().fit(X, y)
    assert np.allclose(ols.coef_, true_w, atol=0.1)
    assert np.isclose(ols.intercept_, 3.0, atol=0.1)

    # Ridge
    ridge = RidgeRegression(alpha=0.5).fit(X, y)
    assert np.allclose(ridge.coef_, true_w, atol=0.2)

    # Lasso
    lasso = LassoCoordinateDescent(alpha=0.01).fit(X, y)
    assert np.allclose(lasso.coef_, true_w, atol=0.2)


def test_logistic_regression():
    rng = np.random.RandomState(42)
    X = rng.normal(0, 1, size=(80, 2))
    # Linearly separable
    y = (X[:, 0] + 2.0 * X[:, 1] > 0).astype(int)

    clf = LogisticRegression(max_iter=50).fit(X, y)
    preds = clf.predict(X)
    acc = np.mean(preds == y)
    assert acc >= 0.90


def test_svm_smo_rbf():
    rng = np.random.RandomState(42)
    # Concentric circles dataset (non-linear boundary)
    r = rng.uniform(0, 2, size=60)
    theta = rng.uniform(0, 2 * np.pi, size=60)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    y = np.where(r > 1.0, 1, 0)

    svm = SupportVectorMachineSMO(C=5.0, kernel=RBFKernel(gamma=1.0), max_passes=20)
    svm.fit(X, y)
    preds = svm.predict(X)
    acc = np.mean(preds == y)
    assert acc >= 0.85


def test_tree_ensembles():
    rng = np.random.RandomState(42)
    X = rng.uniform(-2, 2, size=(60, 2))
    y_reg = X[:, 0] ** 2 + np.sin(X[:, 1])
    y_cls = (X[:, 0] > 0).astype(int)

    # CART Regressor
    dt_reg = DecisionTreeRegressor(max_depth=4).fit(X, y_reg)
    assert np.mean((dt_reg.predict(X) - y_reg) ** 2) < 0.2

    # GBDT
    gbdt = GradientBoostedTrees(n_estimators=30, learning_rate=0.1).fit(X, y_reg)
    assert np.mean((gbdt.predict(X) - y_reg) ** 2) < 0.1

    # Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=10, max_depth=3).fit(X, y_cls)
    assert np.mean(rf.predict(X) == y_cls) >= 0.90


def test_naive_bayes_and_kdtree():
    rng = np.random.RandomState(42)
    X = rng.normal(0, 1, size=(50, 2))
    y = (X[:, 0] > 0).astype(int)

    gnb = GaussianNaiveBayes().fit(X, y)
    assert np.mean(gnb.predict(X) == y) >= 0.85

    knn = KNeighborsClassifier(n_neighbors=3, use_kdtree=True).fit(X, y)
    assert np.mean(knn.predict(X) == y) >= 0.90
