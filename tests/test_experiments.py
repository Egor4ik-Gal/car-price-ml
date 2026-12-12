import pandas as pd
import pytest

from catboost_model import predict_price_bounds
from clarifications import QUESTION_FIELDS, choose_question
from predict import within_pair_range
from train import FEATURES, available_question_predictions, input_scenarios, split_experiment


def test_hidden_variants_stay_in_original_split():
    data = pd.DataFrame({name: range(100) for name in FEATURES})
    train, validation, test = split_experiment(data)
    assert (len(train), len(validation), len(test)) == (60, 20, 20)
    variants = list(input_scenarios(train, FEATURES, [], include_available_extras=False))
    assert len(variants) == 4
    for _, inputs in variants:
        assert inputs.index.equals(train.index)
        assert inputs.index.intersection(validation.index.union(test.index)).empty
    assert variants[-1][1][list(QUESTION_FIELDS)].isna().all().all()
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


def test_crossed_quantiles_are_sorted_and_clipped():
    class Fixed:
        def __init__(self, price):
            self.price = price

        def predict(self, inputs):
            return [self.price] * len(inputs)

    bounds = predict_price_bounds([Fixed(90), Fixed(-10)], pd.DataFrame(index=[7]))
    assert bounds.loc[7].to_dict() == {"lower_usd": 0, "upper_usd": 90, "crossed": True}


def test_rounded_distance_is_valid_for_single_car():
    pair = {"ranges": {"mileage_km": {"min": 1609.344, "max": 1609.344}}}
    assert within_pair_range(pair, "mileage_km", 1609)
    assert not within_pair_range(pair, "mileage_km", 1610)
