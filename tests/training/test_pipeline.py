import itertools

import numpy as np
import pandas as pd
import pytest
import toolz as fp

from fklearn.training.imputation import imputer, placeholder_imputer
from fklearn.training.pipeline import build_pipeline
from fklearn.training.regression import linear_regression_learner, xgb_regression_learner
from fklearn.training.transformation import count_categorizer, onehot_categorizer


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline(has_repeated_learners):
    df_train = pd.DataFrame(
        {
            "id": ["id1", "id2", "id3", "id4", "id3", "id4"],
            "x1": [10.0, 13.0, 10.0, 13.0, None, 13.0],
            "x2": [0, 1, 1, 0, 1, 0],
            "cat": ["c1", "c1", "c2", None, "c2", "c4"],
            "y": [2.3, 4.0, 100.0, -3.9, 100.0, -3.9],
        }
    )

    df_test = pd.DataFrame(
        {
            "id": ["id4", "id4", "id5", "id6", "id5", "id6"],
            "x1": [12.0, 1000.0, -4.0, 0.0, -4.0, 0.0],
            "x2": [1, 1, 0, None, 0, 1],
            "cat": ["c1", "c2", "c5", None, "c2", "c3"],
            "y": [1.3, -4.0, 0.0, 49, 0.0, 49],
        }
    )

    features = ["x1", "x2", "cat"]
    target = "y"

    train_fn = build_pipeline(
        placeholder_imputer(columns_to_impute=features, placeholder_value=-999),
        count_categorizer(columns_to_categorize=["cat"]),
        xgb_regression_learner(features=features, target=target, num_estimators=20, extra_params={"seed": 42}),
        has_repeated_learners=has_repeated_learners,
    )

    predict_fn, pred_train, log = train_fn(df_train)

    pred_test_with_shap = predict_fn(df_test, apply_shap=True)
    assert set(pred_test_with_shap.columns) - set(pred_train.columns) == {"shap_values", "shap_expected_value"}

    pred_test_without_shap = predict_fn(df_test)
    assert set(pred_test_without_shap.columns) == set(pred_train.columns)

    pd.testing.assert_frame_equal(pred_test_with_shap[pred_test_without_shap.columns], pred_test_without_shap)


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline_no_side_effects(has_repeated_learners):
    test_df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 6, 8, 10]})
    orig_df = test_df.copy()

    def side_effect_learner(df):
        df["side_effect1"] = df["x"] * 2
        return lambda dataset: dataset, df, {}

    def kwargs_learner(df):
        df["side_effect2"] = df["y"] * 2

        def p(dataset, mult=2):
            return dataset.assign(x=dataset.x * mult)

        return p, p(df), {}

    side_effect_pipeline = build_pipeline(
        side_effect_learner, kwargs_learner, has_repeated_learners=has_repeated_learners
    )
    side_effect_pipeline(test_df)

    pd.testing.assert_frame_equal(test_df, orig_df)


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline_idempotency(has_repeated_learners):
    test_df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 6, 8, 10]})
    orig_df = test_df.copy()

    mult_constant = 2
    expected_df = pd.DataFrame({"x": np.array([1, 2, 3, 4, 5]) * mult_constant, "y": [2, 4, 6, 8, 10]})

    def kwargs_learner(df):
        def p(dataset, mult):
            return dataset.assign(x=dataset.x * mult)

        return p, p(df, mult_constant), {"kwargs_learner": {"mult_constant": mult_constant}}

    def dummy_learner(df):
        return lambda dataset: dataset, df, {"dummy_learner": {"dummy": {}}}

    for variation in itertools.permutations([dummy_learner, kwargs_learner, dummy_learner]):
        side_effect_pipeline = build_pipeline(*variation, has_repeated_learners=has_repeated_learners)
        predict_fn, result_df, log = side_effect_pipeline(test_df)

        pd.testing.assert_frame_equal(test_df, orig_df)
        pd.testing.assert_frame_equal(result_df, expected_df)
        pd.testing.assert_frame_equal(predict_fn(test_df, mult=mult_constant), expected_df)


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline_learner_assertion(has_repeated_learners):
    @fp.curry
    def learner(df, a, b, c=3):
        return lambda dataset: dataset + a + b + c, df, {}

    learner_fn = learner(b=2)

    with pytest.raises(ValueError):
        build_pipeline(learner_fn, has_repeated_learners=has_repeated_learners)

    learner_fn = learner(a=1, b=2)

    build_pipeline(learner_fn)


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline_predict_arguments_assertion(has_repeated_learners):
    test_df = pd.DataFrame({"x": [1, 2, 3, 4, 5], "y": [2, 4, 6, 8, 10]})

    @fp.curry
    def invalid_learner(df):
        def p(dataset, *a, **b):
            return dataset + len(a) + len(b)

        return p, df, {}

    with pytest.raises(ValueError):
        build_pipeline(invalid_learner, has_repeated_learners=has_repeated_learners)(test_df)


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline_nested(has_repeated_learners):
    df_train = pd.DataFrame({"x1": [1.0, None, 3.0, 4.0], "x2": [0.0, 1.0, None, 1.0], "y": [2.0, 4.0, 6.0, 9.0]})
    df_test = pd.DataFrame({"x1": [None, 5.0], "x2": [1.0, None]})

    def mult_learner(df):
        def p(dataset, mult=2):
            return dataset.assign(x1=dataset.x1 * mult)

        return p, p(df), {"mult_learner": {}}

    impute = imputer(columns_to_impute=["x1", "x2"], impute_strategy="median")
    regression = linear_regression_learner(features=["x1", "x2"], target="y")

    flat = build_pipeline(impute, mult_learner, regression, has_repeated_learners=has_repeated_learners)
    nested = build_pipeline(
        build_pipeline(impute, build_pipeline(mult_learner), has_repeated_learners=has_repeated_learners),
        regression,
        has_repeated_learners=has_repeated_learners,
    )

    flat_fn, flat_train, _ = flat(df_train)
    nested_fn, nested_train, nested_log = nested(df_train)

    pd.testing.assert_frame_equal(nested_train, flat_train)
    pd.testing.assert_frame_equal(nested_fn(df_test), flat_fn(df_test))
    # The optional arguments have to reach the predict functions of the inner pipelines
    pd.testing.assert_frame_equal(nested_fn(df_test, mult=3), flat_fn(df_test, mult=3))
    assert not nested_fn(df_test, mult=3).equals(nested_fn(df_test))

    assert nested_log["__fkml__"]["pipeline"] == ["pipeline", "linear_regression_learner"]


def test_build_pipeline_predict_fn_with_optional_df():
    df = pd.DataFrame({"x1": [1.0, 2.0]})

    def learner(df):
        def p(dataset, df=None, mult=2):
            return dataset.assign(x1=dataset.x1 * mult)

        return p, p(df), {"learner": {}}

    # "df" is the dataset of the pipeline, so only the other optional argument can be passed on
    for pipeline in (build_pipeline(learner), build_pipeline(build_pipeline(learner))):
        predict_fn, _, _ = pipeline(df)
        assert predict_fn(df).x1.tolist() == [2.0, 4.0]
        assert predict_fn(df, mult=3).x1.tolist() == [3.0, 6.0]


def test_build_pipeline_serialisation():
    df_train = pd.DataFrame({"id": ["id1"], "x1": [10.0], "y": [2.3]})

    fn = lambda x: x

    @fp.curry
    def dummy_learner(df, fn, call):
        return fn, df, {f"dummy_learner_{call}": {}}

    @fp.curry
    def dummy_learner_2(df, fn, call):
        return dummy_learner(df, fn, call)

    @fp.curry
    def dummy_learner_3(df, fn, call):
        return fn, df, {f"dummy_learner_{call}": {}, "obj": "a"}

    train_fn = build_pipeline(
        dummy_learner(fn=fn, call=1), dummy_learner_2(fn=fn, call=2), dummy_learner_3(fn=fn, call=3)
    )

    predict_fn, pred_train, log = train_fn(df_train)

    fkml = {
        "pipeline": ["dummy_learner", "dummy_learner_2", "dummy_learner_3"],
        "output_columns": ["id", "x1", "y"],
        "features": ["id", "x1", "y"],
        "learners": {
            "dummy_learner": {"fn": fn, "log": {"dummy_learner_1": {}}},
            "dummy_learner_2": {"fn": fn, "log": {"dummy_learner_2": {}}},
            "dummy_learner_3": {"fn": fn, "log": {"dummy_learner_3": {}}, "obj": "a"},
        },
    }

    assert log["__fkml__"] == fkml
    assert "obj" not in log.keys()


@pytest.mark.parametrize("has_repeated_learners", [False, True])
def test_build_pipeline_with_onehotencoder(has_repeated_learners):
    df_train = pd.DataFrame(
        {
            "id": ["id1", "id2", "id3", "id4", "id3", "id4"],
            "x1": [10.0, 13.0, 10.0, 13.0, None, 13.0],
            "x2": [0, 1, 1, 0, 1, 0],
            "cat": ["c1", "c1", "c2", None, "c2", "c4"],
            "y": [2.3, 4.0, 100.0, -3.9, 100.0, -3.9],
        }
    )

    df_test = pd.DataFrame(
        {
            "id": ["id4", "id4", "id5", "id6", "id5", "id6"],
            "x1": [12.0, 1000.0, -4.0, 0.0, -4.0, 0.0],
            "x2": [1, 1, 0, None, 0, 1],
            "cat": ["c1", "c2", "c5", None, "c2", "c3"],
            "y": [1.3, -4.0, 0.0, 49, 0.0, 49],
        }
    )

    features = ["x1", "x2", "cat"]
    target = "y"

    train_fn = build_pipeline(
        placeholder_imputer(columns_to_impute=["x1", "x2"], placeholder_value=-999),
        onehot_categorizer(columns_to_categorize=["cat"], hardcode_nans=True),
        xgb_regression_learner(features=features, target=target, num_estimators=20, extra_params={"seed": 42}),
        has_repeated_learners=has_repeated_learners,
    )

    predict_fn, pred_train, log = train_fn(df_train)

    pred_test = predict_fn(df_test)

    expected_feature_columns_after_encoding = [
        "x1",
        "x2",
        "fklearn_feat__cat==c1",
        "fklearn_feat__cat==c2",
        "fklearn_feat__cat==c4",
        "fklearn_feat__cat==nan",
    ]

    assert set(pred_test.columns) == set(expected_feature_columns_after_encoding + ["id", target, "prediction"])


def test_build_pipeline_repeated_learners_serialisation():
    df_train = pd.DataFrame({"id": ["id1"], "x1": [10.0], "y": [2.3]})

    fn = lambda x: x

    @fp.curry
    def dummy_learner(df, fn, call):
        return fn, df, {f"dummy_learner_{call}": {}}

    @fp.curry
    def dummy_learner_2(df, fn, call):
        return dummy_learner(df, fn, call)

    train_fn = build_pipeline(
        dummy_learner(fn=fn, call=1),
        dummy_learner_2(fn=fn, call=2),
        dummy_learner(fn=fn, call=3),
        has_repeated_learners=True,
    )

    predict_fn, pred_train, log = train_fn(df_train)

    fkml = {
        "pipeline": ["dummy_learner", "dummy_learner_2", "dummy_learner"],
        "output_columns": ["id", "x1", "y"],
        "features": ["id", "x1", "y"],
        "learners": {
            "dummy_learner": [{"fn": fn, "log": {"dummy_learner_1": {}}}, {"fn": fn, "log": {"dummy_learner_3": {}}}],
            "dummy_learner_2": [{"fn": fn, "log": {"dummy_learner_2": {}}}],
        },
    }

    assert log["__fkml__"] == fkml
    assert "obj" not in log.keys()
