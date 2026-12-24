import joblib

import pandas as pd
import pytest

from car_price_ml.app import create_app
from car_price_ml.evaluate_site import evaluate


CAR = {"brand": "Toyota", "model": "Corolla"}


@pytest.fixture
def client(model_folder, rate_file):
    return create_app(model_folder, rate_file).test_client()


def test_flask_predict_and_import_use_the_same_usd_price(client):
    assert client.get("/").status_code == 200
    prediction = client.post("/predict", json=CAR)
    assert prediction.status_code == 200
    data = prediction.get_json()
    assert data["missing_fields"] == ["year", "mileage_km"]
    assert data["question"] in data["missing_fields"]
    assert data["price_range"]["lower_usd"] <= data["price_usd"] <= data["price_range"]["upper_usd"]

    estimate = client.post("/import-estimate", json={
        "price_usd": data["price_usd"], "other_costs_rub": 1_500,
    })
    assert estimate.status_code == 200
    result = estimate.get_json()
    assert result["price_rub"] == round(data["price_usd"] * 2.5)
    assert result["total_rub"] == result["price_rub"] + 51_500
    assert result["rate_date"] == "2026-12-10"


def test_ruble_panel_displays_the_date_from_the_rate_configuration(client):
    page = client.get("/").get_data(as_text=True)

    assert '<time datetime="2026-12-10">2026-12-10</time>' in page


def test_predict_returns_structured_form_errors(client):
    response = client.post("/predict", json={**CAR, "model": "Civic", "year": "wrong"})
    assert response.status_code == 400
    assert response.get_json()["errors"].keys() == {"model", "year"}


@pytest.mark.parametrize(("route", "payload"), [
    ("/predict", []),
    ("/import-estimate", []),
    ("/import-estimate", {}),
    ("/import-estimate", {"price_usd": "Infinity"}),
    ("/import-estimate", {"price_usd": 0}),
    ("/import-estimate", {"price_usd": 100, "other_costs_rub": -1}),
    ("/import-estimate", {"price_usd": 100, "price_range": {"lower_usd": 150, "upper_usd": 140}}),
])
def test_invalid_api_payload_returns_400(client, route, payload):
    response = client.post(route, json=payload)
    assert response.status_code == 400
    assert response.get_json()["message"]


def test_missing_model_does_not_stop_conversion(tmp_path, rate_file):
    client = create_app(tmp_path / "missing", rate_file).test_client()

    assert client.get("/").status_code == 200
    assert client.post("/predict", json=CAR).status_code == 503
    assert client.post("/import-estimate", json={"price_usd": 100}).status_code == 200


def test_unavailable_rate_does_not_stop_dollar_prediction(tmp_path, model_folder):
    client = create_app(model_folder, tmp_path / "missing.json").test_client()

    assert client.get("/").status_code == 200
    assert client.post("/predict", json=CAR).status_code == 200
    assert client.post("/import-estimate", json={"price_usd": 100}).status_code == 503


def test_incomplete_catalog_disables_only_prediction(model_folder, rate_file):
    path = model_folder / "market.joblib"
    saved = joblib.load(path)
    saved["catalog"]["pairs"].clear()
    joblib.dump(saved, path)
    client = create_app(model_folder, rate_file).test_client()
    assert client.post("/predict", json=CAR).status_code == 503
    assert client.post("/import-estimate", json={"price_usd": 100}).status_code == 200


def test_evaluation_reports_rejected_cars_separately(client, capsys):
    data = pd.DataFrame([{**CAR, "price_usd": 16_000}, {**CAR, "model": "Unknown", "price_usd": 1}])
    errors = evaluate(client, data, ())
    assert set(errors) == {0}
    assert errors[0] == pytest.approx(abs(16_000 - client.post("/predict", json=CAR).json["price_usd"]))
    assert "200: 1, 400: 1" in capsys.readouterr().out


def test_range_limits_are_inclusive(client):
    for year, mileage in [(2016, 40_000), (2022, 100_000)]:
        assert client.post("/predict", json={**CAR, "year": year, "mileage_km": mileage}).status_code == 200
    response = client.post("/predict", json={**CAR, "year": 2015, "mileage_km": 100_001})
    assert response.status_code == 400
    assert set(response.get_json()["errors"]) == {"year", "mileage_km"}
