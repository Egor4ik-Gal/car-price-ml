import joblib

import pytest

from car_price_ml.predict import FormError, load_artifacts, predict_price


def test_saved_catboost_predicts_from_brand_and_model(model_folder):
    model, catalog = load_artifacts(model_folder)
    partial = predict_price({"brand": " toyota ", "model": "corolla"}, model, catalog)
    full = predict_price({
        "brand": "Toyota", "model": "Corolla", "year": 2019, "mileage_km": 70_000,
    }, model, catalog)

    assert partial["estimator"] == "catboost"
    assert partial["listing_count"] == full["listing_count"] == 16
    assert partial["median_usd"] == 15000
    assert partial["missing_fields"] == ["year", "mileage_km"]
    assert full["missing_fields"] == []
    assert full["question"] is None
    for result in (partial, full):
        bounds = result["price_range"]
        assert 0 < bounds["lower_usd"] <= result["price_usd"] <= bounds["upper_usd"]


@pytest.mark.parametrize("field", ["year", "mileage_km"])
def test_ask_only_for_missing_field(model_folder, field):
    model, catalog = load_artifacts(model_folder)
    car = {"brand": "Toyota", "model": "Corolla", "year": 2019, "mileage_km": 70000}
    car[field] = " "
    assert predict_price(car, model, catalog)["question"] == field


@pytest.mark.parametrize(("fields", "errors"), [
    ({"brand": "Honda"}, {"brand"}),
    ({"model": "Civic"}, {"model"}),
    ({"year": "2020.5", "mileage_km": -1}, {"year", "mileage_km"}),
    ({"year": True}, {"year"}),
])
def test_predict_reports_errors_on_the_correct_fields(model_folder, fields, errors):
    model, catalog = load_artifacts(model_folder)
    with pytest.raises(FormError) as caught:
        predict_price({"brand": "Toyota", "model": "Corolla", **fields}, model, catalog)
    assert caught.value.errors.keys() == errors


def test_loader_rejects_inconsistent_catalog(model_folder):
    path = model_folder / "market.joblib"
    saved = joblib.load(path)
    saved["catalog"]["pairs"][("Honda", "Civic")] = {}
    joblib.dump(saved, path)

    with pytest.raises(ValueError, match="не согласованы"):
        load_artifacts(model_folder)
