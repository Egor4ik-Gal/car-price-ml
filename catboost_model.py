import math
from pathlib import Path
from pickle import PickleError

import joblib
import pandas as pd
from catboost import CatBoostError, CatBoostRegressor


PRICE_RANGE_FILE = "price-range.joblib"


def load_range_models(folder):
    path = Path(folder) / PRICE_RANGE_FILE
    try:
        models = joblib.load(path)
    except (OSError, EOFError, ValueError, ImportError, AttributeError, KeyError, PickleError, CatBoostError):
        return None
    if not isinstance(models, list) or len(models) != 2:
        return None
    for model in models:
        if not isinstance(model, CatBoostRegressor) or not model.is_fitted():
            return None
    return models


def make_catboost(categorical_features, random_state, loss_function="MAE"):
    # Марку и модель передаю как категории, год и пробег остаются числами.
    return CatBoostRegressor(
        cat_features=categorical_features,
        loss_function=loss_function,
        iterations=600,
        depth=6,
        learning_rate=0.05,
        random_seed=random_state,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )


def predict_price_bounds(models, inputs):
    lower, upper = models
    predictions = pd.DataFrame({
        "q10": lower.predict(inputs),
        "q90": upper.predict(inputs),
    }, index=inputs.index)
    # Если квантили пересеклись, меняю границы местами.
    return pd.DataFrame({
        "lower_usd": predictions.min(axis=1, skipna=False).clip(lower=0),
        "upper_usd": predictions.max(axis=1, skipna=False).clip(lower=0),
        "crossed": predictions["q10"] > predictions["q90"],
    }, index=inputs.index)


def predict_range(models, row, defaults_used):
    inputs = {"brand": row["brand"], "model": row["model"]}
    for field in ("year", "mileage_km"):
        # Для диапазона оставляю пропуски так же, как при обучении CatBoost.
        inputs[field] = float("nan") if field in defaults_used else row[field]
    try:
        bounds = predict_price_bounds(models, pd.DataFrame([inputs])).iloc[0]
    except (CatBoostError, ValueError):
        return None
    lower = float(bounds["lower_usd"])
    upper = float(bounds["upper_usd"])
    if not math.isfinite(lower) or not math.isfinite(upper):
        return None
    return {"lower_usd": lower, "upper_usd": upper}
