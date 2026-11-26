import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare_data import PROCESSED_CSV


RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
NUMERIC_FEATURES = ["year", "mileage_km"]
CATEGORICAL_FEATURES = ["brand", "model"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET = "price_usd"


def make_ridge():
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0, solver="lsqr")),
    ])


def compare_models(data):
    features = data[FEATURES]
    prices = data[TARGET]
    train_features, test_features, train_prices, _ = train_test_split(
        features, prices, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    if len(train_features) < N_SPLITS:
        raise ValueError(f"Для кросс-валидации нужно не менее {N_SPLITS} обучающих строк")

    # Сравниваю обе модели на одинаковых разбиениях.
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(train_features))
    models = {
        "Медиана": DummyRegressor(strategy="median"),
        "Ridge": make_ridge(),
    }
    print(f"Строк всего: {len(data)}, для подбора: {len(train_features)}, "
          f"отложено для теста: {len(test_features)}")
    for name, model in models.items():
        scores = cross_val_score(
            model, train_features, train_prices, cv=folds,
            scoring="neg_mean_absolute_error", error_score="raise",
        )
        # scikit-learn возвращает MAE со знаком минус.
        mae_scores = -scores
        fold_scores = []
        for mae in mae_scores:
            fold_scores.append(f"{mae:.2f}")
        fold_text = ", ".join(fold_scores)
        print(f"{name}: MAE по складкам [{fold_text}], "
              f"среднее {mae_scores.mean():.2f} ± {mae_scores.std():.2f} USD")


def main():
    parser = argparse.ArgumentParser(description="Сравнить медиану и Ridge на кросс-валидации.")
    parser.add_argument("--input", type=Path, default=PROCESSED_CSV)
    args = parser.parse_args()

    try:
        data = pd.read_csv(args.input, usecols=FEATURES + [TARGET], keep_default_na=False)
        compare_models(data)
    except FileNotFoundError:
        parser.exit(1, f"CSV не найден: {args.input}. Сначала запустите python prepare_data.py.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка обучения: {error}\n")


if __name__ == "__main__":
    main()
