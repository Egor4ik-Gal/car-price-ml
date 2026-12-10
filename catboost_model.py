import pandas as pd
from catboost import CatBoostRegressor


PRICE_RANGE_FILE = "price-range.joblib"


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
