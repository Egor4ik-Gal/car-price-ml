import json
import math
from pathlib import Path

import joblib
import pandas as pd

from prepare_data import ROOT, UNKNOWN


ARTIFACTS = ROOT / "artifacts"
SCHEMA_VERSION = 1
RARE_MODEL_LIMIT = 5


class FormError(ValueError):
    def __init__(self, errors):
        super().__init__("Проверьте данные автомобиля.")
        self.errors = errors


def load_artifacts(folder=ARTIFACTS):
    folder = Path(folder)
    with (folder / "catalog.json").open(encoding="utf-8") as file:
        catalog = json.load(file)
    if catalog.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Версия каталога изменилась. Запустите python train.py.")
    saved = joblib.load(folder / "model.joblib")
    if saved.get("model_id") != catalog.get("model_id"):
        raise ValueError("Модель и каталог из разных запусков. Запустите python train.py.")
    return saved["model"], catalog


def find_pair(brand, model_name, pairs):
    if not isinstance(brand, str) or not isinstance(model_name, str):
        return None
    brand = brand.strip()
    model_name = model_name.strip()
    matching_pair = None

    for pair in pairs:
        if pair["brand"] == brand and pair["model"] == model_name:
            return pair
        if pair["brand"].casefold() == brand.casefold() and pair["model"].casefold() == model_name.casefold():
            # Если варианты отличаются регистром, беру тот, у которого больше объявлений.
            if matching_pair is None or pair["count"] > matching_pair["count"]:
                matching_pair = pair
    return matching_pair


def read_integer(value, limits):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if number.is_integer() and limits["min"] <= number <= limits["max"]:
        return int(number)
    return None


def predict_price(form, model, catalog):
    errors = {}
    row = {}
    pair = find_pair(form.get("brand"), form.get("model"), catalog["pairs"])
    if pair is None:
        errors["model"] = "Выберите модель из списка для этой марки."
    else:
        row["brand"] = pair["brand"]
        row["model"] = pair["model"]

    for field in ("year", "mileage_km"):
        limits = catalog["ranges"][field]
        value = read_integer(form.get(field), limits)
        if value is None:
            errors[field] = f"Введите целое число от {limits['min']} до {limits['max']}."
        else:
            row[field] = value

    for field, choices in catalog["categories"].items():
        value = form.get(field, UNKNOWN)
        if isinstance(value, str):
            value = value.strip().casefold() or UNKNOWN
        if value == UNKNOWN or value in choices:
            row[field] = value
        else:
            errors[field] = "Выберите значение из списка."

    if errors:
        raise FormError(errors)

    data = pd.DataFrame([row], columns=catalog["features"])
    price = float(model.predict(data)[0])
    if not math.isfinite(price) or price <= 0:
        raise RuntimeError("Модель не смогла оценить цену для этого автомобиля.")

    warnings = []
    if pair["count"] < catalog["rare_model_limit"]:
        warnings.append(f"Прогноз ориентировочный. Объявлений с этой моделью: {pair['count']}.")
    for field in ("year", "mileage_km"):
        limits = pair["ranges"][field]
        if not limits["min"] <= row[field] <= limits["max"]:
            warnings.append("Для такой комбинации мало примеров.")
            break

    return {
        "price_usd": price,
        "warning": " ".join(warnings),
        "estimator": catalog["estimator"],
    }
