"""Загрузка каталога и расчёт цены по данным веб-формы."""
import math
from pathlib import Path

import joblib
import pandas as pd

from car_price_ml.catboost_model import FEATURES, NUMBERS
from car_price_ml.clarifications import choose_question
from car_price_ml.train import ARTIFACTS, SCENARIOS


RARE_MODEL_LIMIT = 5


class FormError(ValueError):
    def __init__(self, errors):
        super().__init__("Проверьте данные автомобиля.")
        self.errors = errors


def load_artifacts(folder=ARTIFACTS):
    saved = joblib.load(Path(folder) / "market.joblib")
    model, catalog = saved["model"], saved["catalog"]
    pairs = catalog["pairs"]
    if not pairs or pairs.keys() != model.families.keys():
        raise ValueError("Каталог и модель не согласованы.")
    if not model.model.is_fitted() or not model.gains:
        raise ValueError("Обучение модели не завершено.")
    for missing in SCENARIOS.values():
        factor = model.factors[tuple(sorted(missing))]
        if not math.isfinite(factor) or factor < 1:
            raise ValueError("Неверный коэффициент диапазона.")
    for field in ("year", "mileage_km"):
        limits = catalog["ranges"][field]
        if limits["min"] > limits["max"]:
            raise ValueError("Неверные границы ввода.")
    # Индекс создаётся один раз при запуске, поиск не перебирает весь каталог.
    catalog["index"] = {(b.casefold(), m.casefold()): (b, m) for b, m in pairs}
    catalog["brands"] = {b.casefold() for b, _ in pairs}
    return model, catalog


def within_pair_range(pair, field, value):
    # В форме пробег указан с точностью до километра.
    limits = pair["ranges"][field]
    return round(limits["min"]) <= value <= round(limits["max"])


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


def normalize(value):
    return " ".join(value.split()).casefold() if isinstance(value, str) else ""


def predict_price(form, model, catalog):
    errors = {}
    brand = normalize(form.get("brand"))
    key = catalog["index"].get((brand, normalize(form.get("model"))))
    if brand not in catalog["brands"]:
        errors["brand"] = "Выберите марку из списка."
    elif key is None:
        errors["model"] = "Выберите модель из списка для этой марки."

    # Пустое поле допустимо. Введённое неверное значение нужно исправить.
    row = {}
    missing = []
    for field in NUMBERS:
        value = form.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            row[field] = float("nan")
            missing.append(field)
            continue
        limits = catalog["ranges"][field]
        row[field] = read_integer(value, limits)
        if row[field] is None:
            errors[field] = f"Введите целое число от {limits['min']} до {limits['max']}."
    if errors:
        raise FormError(errors)

    row["brand"], row["model"] = key
    pair = catalog["pairs"][key]
    price = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
    lower, upper = model.bounds(price, missing)
    if not all(math.isfinite(v) and v > 0 for v in (price, lower, upper)):
        raise RuntimeError("Модель не смогла оценить цену для этого автомобиля.")

    warnings = []
    if pair["count"] < RARE_MODEL_LIMIT:
        warnings.append("Для этой комплектации мало примеров.")
    for field in NUMBERS:
        if field in missing:
            continue
        if not within_pair_range(pair, field, row[field]):
            warnings.append("Год или пробег выходит за пределы данных по этой комплектации.")
            break
    return {
        "price_usd": price,
        "price_range": {"lower_usd": lower, "upper_usd": upper},
        "listing_count": pair["count"],
        "median_usd": pair["median"],
        "warning": " ".join(warnings),
        "estimator": "catboost",
        "missing_fields": missing,
        "question": choose_question(missing, price, model.gains),
    }
