import json

import pytest

from predict import FormError, load_artifacts, predict_price


def test_saved_ridge_predicts_from_brand_and_model(model_folder):
    model, catalog = load_artifacts(model_folder)
    partial = predict_price({"brand": " toyota ", "model": "corolla"}, model, catalog)
    full = predict_price({
        "brand": "Toyota", "model": "Corolla", "year": 2019, "mileage_km": 70_000,
    }, model, catalog)

    assert partial["estimator"] == "ridge"
    assert partial["defaults_used"] == {"year": 2019, "mileage_km": 70_000}
    assert partial["price_usd"] == pytest.approx(15_000)
    assert full["price_usd"] == pytest.approx(partial["price_usd"])
    assert full["defaults_used"] == {}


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


def test_loader_rejects_model_and_catalog_from_different_runs(model_folder):
    path = model_folder / "catalog.json"
    catalog = json.loads(path.read_text(encoding="utf-8"))
    catalog["model_id"] = "another-run"
    path.write_text(json.dumps(catalog), encoding="utf-8")

    with pytest.raises(ValueError, match="из разных запусков"):
        load_artifacts(model_folder)
