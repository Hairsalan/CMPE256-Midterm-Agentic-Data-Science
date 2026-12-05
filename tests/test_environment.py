"""Phase 0 smoke tests: the environment and the project package are importable."""

import sys


def test_python_version():
    assert sys.version_info >= (3, 12)


def test_core_libraries_import():
    import matplotlib
    import numpy
    import pandas
    import seaborn
    import sklearn

    for module in (matplotlib, numpy, pandas, seaborn, sklearn):
        assert module.__version__


def test_required_sklearn_components_available():
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.pipeline import Pipeline

    assert all([ColumnTransformer, DummyClassifier, StratifiedKFold, train_test_split, Pipeline])


def test_project_package_imports():
    import adult_income

    assert adult_income.RANDOM_SEED == 42
