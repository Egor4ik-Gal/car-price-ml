import json

import pandas as pd
import pytest

from train import fit_ridge, save_artifacts


@pytest.fixture
def model_folder(tmp_path):
    data = pd.DataFrame({
        "brand": ["Toyota"] * 4,
        "model": ["Corolla"] * 4,
        "year": [2016, 2019, 2019, 2022],
        "mileage_km": [100_000, 80_000, 60_000, 40_000],
        "price_usd": [9_000, 13_000, 17_000, 21_000],
    })
    folder = tmp_path / "model"
    save_artifacts(folder, fit_ridge(data, []), data, "ridge", [])
    return folder


@pytest.fixture
def rate_file(tmp_path):
    path = tmp_path / "fx.json"
    path.write_text(json.dumps({
        "usd_rub": "2.5",
        "rate_date": "2026-12-10",
        "source_url": "https://www.cbr.ru/currency_base/daily/",
        "recycling_fee_rub": 50_000,
    }), encoding="utf-8")
    return path
