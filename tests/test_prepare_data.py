import duckdb
import pandas as pd
import pytest

from car_price_ml.prepare_data import prepare_data


def test_prepare_converts_miles_keeps_optional_missing_and_filters_bad_rows(tmp_path):
    source = tmp_path / "raw.parquet"
    output = tmp_path / "processed" / "cars.parquet"
    car = {
        "make": " Toyota ", "model": " Corolla ", "trim": " LE ", "year": 2020,
        "stock_type": "Used", "vin": "1ABCDEFGH23456789", "price_usd": 12500,
        "mileage_miles": 1000, "fuel": None, "transmission": "Automatic",
        "exterior_color": "White", "drivetrain": "FWD", "body_type": "Sedan",
        "first_seen_at": "2026-10-17", "last_checked_at": "2026-10-18",
    }
    rows = [
        car, {**car, "price_usd": 14000, "last_checked_at": "2026-10-17"},
        {**car, "vin": "invalid"}, {**car, "vin": "2" * 17, "stock_type": "New"},
        {**car, "vin": "3" * 17, "price_usd": 0}, {**car, "vin": "4" * 17, "mileage_miles": None},
    ]
    with duckdb.connect() as db:
        db.from_df(pd.DataFrame(rows).assign(id=range(len(rows)))).write_parquet(str(source))
    prepare_data(source, output)
    with duckdb.connect() as db:
        assert db.read_parquet(str(output)).df().to_dict("records") == [{
            "brand": "Toyota", "model": "Corolla LE", "family": "Corolla", "year": 2020,
            "mileage_km": 1609, "price_usd": 12500, "fuel": "", "transmission": "automatic",
            "color": "white", "drivetrain": "fwd", "body_type": "sedan",
        }]
    with pytest.raises(ValueError):
        prepare_data(source, source)
