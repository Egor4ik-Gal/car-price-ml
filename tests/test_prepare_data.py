import csv
from datetime import date

import pytest

from prepare_data import prepare_data


@pytest.mark.parametrize("mileage_column", ["milage", "mileage"])
def test_prepare_converts_miles_keeps_optional_missing_and_filters_bad_rows(tmp_path, mileage_column):
    source = tmp_path / "raw.csv"
    output = tmp_path / "processed" / "cars.csv"
    source.write_text(
        f"brand,model,model_year,{mileage_column},fuel_type,transmission,ext_col,accident,price\n"
        ' Toyota , Corolla ,2020,"1,000 mi.",,Automatic,White,,"$12,500"\n'
        ' Toyota , Corolla ,2020,"1,000 mi.",,Automatic,White,,"$12,500"\n'
        'Honda,Civic,2020,,Gasoline,Automatic,Black,None,$12000\n'
        'Honda,Civic,2020,1000 mi,Gasoline,Automatic,Black,None,\n',
        encoding="utf-8",
    )

    prepare_data(source, output, date(2026, 12, 10))

    with output.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows == [{
        "brand": "Toyota",
        "model": "Corolla",
        "year": "2020",
        "mileage_km": "1609.344",
        "transmission": "автомат",
        "fuel": "не указано",
        "color": "белый",
        "accident": "не указано",
        "price_usd": "12500.0",
    }]
