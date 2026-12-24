import numpy as np
import pandas as pd
import pytest

from car_price_ml.catboost_model import quantile_bounds, training_features
from car_price_ml.clarifications import QUESTION_FIELDS, choose_question
from car_price_ml.predict import within_pair_range
from car_price_ml.train import FEATURES, available_question_predictions, input_scenarios, split_experiment


def test_hidden_variants_stay_in_original_split():
    data = pd.DataFrame({name: range(100) for name in FEATURES})
    train, validation, calibration, test = split_experiment(data)
    assert (len(train), len(validation), len(calibration), len(test)) == (80, 5, 5, 10)
    variants = list(input_scenarios(train))
    assert len(variants) == 4
    for _, _, inputs in variants:
        assert inputs.index.equals(train.index)
        assert inputs.index.intersection(validation.index.union(calibration.index).union(test.index)).empty
    assert variants[-1][2][list(QUESTION_FIELDS)].isna().all().all()
    assert not train.isna().any().any()


def test_strategies_use_the_same_positive_predictions():
    predictions = {
        QUESTION_FIELDS: pd.Series([100, 200, 300]),
        ("year",): pd.Series([80, 0, 260]),
        ("mileage_km",): pd.Series([90, 170, -5]),
    }
    before, after = available_question_predictions(predictions, QUESTION_FIELDS)
    assert before.to_dict() == {0: 100}
    assert after["year"].to_dict() == {0: 90}
    assert after["mileage_km"].to_dict() == {0: 80}


@pytest.mark.parametrize("count,expected", [(29, "year"), (30, "mileage_km")])
def test_question_uses_segment_only_when_large_enough(count, expected):
    gains = {"year+mileage_km": {
        "all": {"year": {"gain_usd": 20}, "mileage_km": {"gain_usd": 10}},
        "under_50000": {"mileage_km": {"gain_usd": 30, "count": count}},
    }}
    assert choose_question(QUESTION_FIELDS, 20_000, gains) == expected
    assert choose_question((), 20_000, gains) is None


def test_crossed_quantiles_are_sorted():
    class Fixed:
        def predict(self, inputs):
            return np.log([[90, 10]])

    lower, upper = quantile_bounds(Fixed(), pd.DataFrame(index=[7]))
    assert lower[0] == pytest.approx(10)
    assert upper[0] == pytest.approx(90)


def test_training_features_exclude_own_price():
    cars = pd.DataFrame({
        "brand": "Toyota", "model": "Corolla", "year": 2019,
        "mileage_km": 50000, "price_usd": range(10000, 10010),
    })
    families = {("Toyota", "Corolla"): "Corolla"}
    before, _ = training_features(cars, families)
    cars.loc[5, "price_usd"] = 100000
    after, _ = training_features(cars, families)
    pd.testing.assert_series_equal(before.loc[5], after.loc[5])
    assert before.loc[5, "variant_size"] == 8


def test_rounded_distance_is_valid_for_single_car():
    pair = {"ranges": {"mileage_km": {"min": 1609.344, "max": 1609.344}}}
    assert within_pair_range(pair, "mileage_km", 1609)
    assert not within_pair_range(pair, "mileage_km", 1610)
