"""Прогноз цены по характеристикам автомобиля и статистике аналогов."""
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold

NUMBERS = ["year", "mileage_km"]
FEATURES = ["brand", "model", *NUMBERS]
GROUPS = {
    "make": ["brand"],
    "family": ["brand", "family"],
    "variant": ["brand", "model"],
    "family_year": ["brand", "family", "year"],
    "variant_year": ["brand", "model", "year"],
    "variant_distance": ["brand", "model", "distance"],
}


def make_model(loss="RMSE", **params):
    return CatBoostRegressor(
        loss_function=loss, iterations=450, depth=7, learning_rate=0.10,
        random_seed=42, thread_count=8, allow_writing_files=False, verbose=False, **params
    )


def hide_inputs(frame):
    # Год и пробег пропускаются независимо, как в форме.
    result = frame.copy()
    rng = np.random.default_rng(42)
    for field in NUMBERS:
        result.loc[rng.random(len(frame)) < 0.22, field] = np.nan
    return result


def enrich(frame, families):
    data = frame[FEATURES].copy()
    data["family"] = [families[pair] for pair in zip(data.brand, data.model)]
    data["distance"] = data.mileage_km // 25_000
    return data


def statistics(reference):
    tables = {}
    for name, columns in GROUPS.items():
        group = reference.groupby(columns, sort=False)
        summary = group.price_usd.agg(["median", "size"])
        if name == "variant":
            summary["typical_year"] = group.year.median()
            summary["typical_km"] = group.mileage_km.median()
        tables[name] = summary
    return tables


def encode(rows, tables):
    result = rows[NUMBERS].copy()
    for name, columns in GROUPS.items():
        table = tables[name]
        # Если год или пробег неизвестен, связанная с ним статистика тоже пропущена.
        matches = rows[columns].join(table, on=columns)[table.columns]
        result = result.join(matches.add_prefix(name + "_"))
    return result


def training_features(train, families):
    reference = enrich(train, families)
    reference["price_usd"] = train.price_usd
    inputs = enrich(hide_inputs(train[FEATURES]), families)
    # Для каждой пятой части считаем цены аналогов только по остальным четырём.
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    chunks = []
    for other, held in folds.split(train):
        tables = statistics(reference.iloc[other])
        chunks.append(encode(inputs.iloc[held], tables))
    return pd.concat(chunks).loc[train.index], statistics(reference)


class MarketModel:
    def __init__(self, families, tables):
        self.families = families
        self.tables = tables
        self.model = make_model()
        self.gains = {}
        self.factors = {}

    def transform(self, frame):
        return encode(enrich(frame, self.families), self.tables)

    def predict(self, frame):
        # Обратное преобразование логарифма даёт положительную цену в USD.
        return np.exp(self.model.predict(self.transform(frame), thread_count=6))

    def calibrate(self, missing, actual, prices):
        # Коэффициент хранится отдельно для каждого варианта заполнения формы.
        errors = np.abs(np.log(np.asarray(actual) / prices))
        self.factors[tuple(sorted(missing))] = float(np.exp(np.quantile(errors, 0.8, method="higher")))

    def bounds(self, prices, missing):
        factor = self.factors[tuple(sorted(missing))]
        return prices / factor, prices * factor


def quantile_bounds(model, features):
    # Два квантиля обучаются вместе. На случай пересечения упорядочиваем их.
    estimates = np.exp(model.predict(features))
    return estimates.min(axis=1), estimates.max(axis=1)
