import json
import math
import warnings
from pathlib import Path

import joblib
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.exceptions import InconsistentVersionWarning

from prepare_data import ROOT, UNKNOWN


ARTIFACTS_ROOT = ROOT / "artifacts"
ARTIFACTS = ARTIFACTS_ROOT / f"sklearn-{sklearn_version}"
SCHEMA_VERSION = 2
RARE_MODEL_LIMIT = 5


class FormError(ValueError):
    def __init__(self, errors):
        super().__init__("Проверьте данные автомобиля.")
        self.errors = errors


def load_artifacts(folder=ARTIFACTS):
    folder = Path(folder)
    # Если отдельной копии ещё нет, проверяю старый каталог.
    if folder == ARTIFACTS and not (folder / "catalog.json").is_file():
        folder = ARTIFACTS_ROOT
    with (folder / "catalog.json").open(encoding="utf-8") as file:
        catalog = json.load(file)
    if catalog.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Версия каталога изменилась. Запустите python train.py.")
    saved_version = catalog.get("sklearn_version")
    if saved_version and saved_version != sklearn_version:
        raise ValueError("Сохранённую модель нужно переобучить.")

    # Старые каталоги не хранят версию. Проверяю её при чтении модели.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            saved = joblib.load(folder / "model.joblib")
    except InconsistentVersionWarning as error:
        raise ValueError("Сохранённую модель нужно переобучить.") from error
    if saved.get("model_id") != catalog.get("model_id"):
        raise ValueError("Модель и каталог из разных запусков. Запустите python train.py.")
    if not catalog.get("model_id") or not callable(getattr(saved.get("model"), "predict", None)):
        raise ValueError("Некорректная модель. Запустите python train.py.")
    validate_catalog(catalog)
    return saved["model"], catalog


def validate_catalog(catalog):
    if not isinstance(catalog.get("pairs"), list) or not catalog["pairs"]:
        raise ValueError("Пустой каталог.")
    if not isinstance(catalog.get("categories"), dict) or not catalog.get("estimator"):
        raise ValueError("Нет описания модели.")
    if catalog["rare_model_limit"] < 1 or not isinstance(catalog["features"], list):
        raise ValueError("Неверные параметры модели.")
    for field in ("year", "mileage_km"):
        limits = catalog["ranges"][field]
        if limits["min"] > limits["max"]:
            raise ValueError("Неверные границы ввода.")
    for pair in catalog["pairs"]:
        if not all(isinstance(pair[key], str) and pair[key] for key in ("brand", "model")) or pair["count"] < 1:
            raise ValueError("Некорректная запись каталога.")
        for field in ("year", "mileage_km"):
            if not within_pair_range(pair, field, pair["defaults"][field]):
                raise ValueError("Некорректная подстановка в каталоге.")


def within_pair_range(pair, field, value):
    # В форме и в подстановках пробег указан с точностью до километра.
    limits = pair["ranges"][field]
    return round(limits["min"]) <= value <= round(limits["max"])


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


def predict_price(form, model, catalog, range_models=None):
    errors = {}
    row = {}
    defaults_used = {}
    brand = form.get("brand")
    pair = find_pair(brand, form.get("model"), catalog["pairs"])
    if pair is None:
        known_brand = False
        if isinstance(brand, str):
            brand = brand.strip().casefold()
            for option in catalog["pairs"]:
                if option["brand"].casefold() == brand:
                    known_brand = True
                    break
        if known_brand:
            errors["model"] = "Выберите модель из списка для этой марки."
        else:
            errors["brand"] = "Выберите марку из списка."
    else:
        row["brand"] = pair["brand"]
        row["model"] = pair["model"]

    for field in ("year", "mileage_km"):
        entered = form.get(field)
        if entered is None or (isinstance(entered, str) and not entered.strip()):
            if pair is not None:
                row[field] = pair["defaults"][field]
                defaults_used[field] = row[field]
            continue

        limits = catalog["ranges"][field]
        value = read_integer(entered, limits)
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
        if field in defaults_used:
            continue
        if not within_pair_range(pair, field, row[field]):
            warnings.append("Для такой комбинации мало примеров.")
            break

    result = {
        "price_usd": price,
        "warning": " ".join(warnings),
        "estimator": catalog["estimator"],
        "defaults_used": defaults_used,
    }
    if range_models is not None:
        from catboost_model import predict_range

        price_range = predict_range(range_models, row, defaults_used)
        if price_range is not None:
            result["price_range"] = price_range
    return result
