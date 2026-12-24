"""Обучение модели для сайта и воспроизводимые эксперименты."""
import argparse
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from car_price_ml.catboost_model import FEATURES, NUMBERS, MarketModel, hide_inputs, make_model, quantile_bounds, training_features
from car_price_ml.clarifications import QUESTION_FIELDS, choose_question, price_segment, scenario_key
from car_price_ml.prepare_data import EXTRAS, PROCESSED, ROOT


logger = logging.getLogger(__name__)
ARTIFACTS = ROOT / "artifacts/market"
RANDOM_STATE = 42
TEST_SIZE = 0.2
NUMERIC_FEATURES = NUMBERS
CATEGORICAL_FEATURES = ["brand", "model"]
TARGET = "price_usd"
RANDOM_QUESTION_RUNS = 30
LABELS = {
    "fuel": "Топливо", "color": "Цвет", "transmission": "Коробка",
    "drivetrain": "Привод", "body_type": "Кузов",
}


SCENARIOS = {
    "Все поля": (),
    "Только пробег": ("year",),
    "Только год": ("mileage_km",),
    "Без года и пробега": QUESTION_FIELDS,
}
NUMERIC_INPUT_SCENARIOS = list(SCENARIOS.items())


def make_ridge(extra_features):
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES + extra_features),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", Ridge(alpha=1.0, solver="lsqr")),
    ])


def fit_ridge(train, extra_fields):
    inputs = train[FEATURES + extra_fields].copy()
    model = make_ridge(extra_fields)
    model.fit(inputs, train[TARGET])
    return model


def split_experiment(data):
    train, hold = train_test_split(data, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    validation, test = train_test_split(hold, test_size=0.5, random_state=RANDOM_STATE)
    selection, calibration = train_test_split(validation, test_size=0.5, random_state=RANDOM_STATE)
    return train, selection, calibration, test


def load_data(path=PROCESSED):
    # Порядок строк в подготовленном файле фиксирован по VIN.
    with duckdb.connect(config={"threads": 1}) as db:
        return db.read_parquet(str(path)).df()


def input_scenarios(data):
    for label, missing in SCENARIOS.items():
        inputs = data[FEATURES].copy()
        for field in missing:
            inputs[field] = np.nan
        yield label, missing, inputs


def known(sample, families):
    keys = zip(sample.brand, sample.model)
    return sample.loc[[pair in families for pair in keys]]


def get_metrics(actual, predictions):
    return (
        mean_absolute_error(actual, predictions),
        root_mean_squared_error(actual, predictions),
        r2_score(actual, predictions),
    )


def metrics(actual, pred):
    mae, rmse, r2 = get_metrics(actual, pred)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "median_error": np.median(abs(actual - pred)),
        "within_5000_pct": (abs(actual - pred) <= 5000).mean() * 100,
    }


def save(folder, name, rows):
    table = pd.DataFrame(rows)
    table.to_csv(folder / (name + ".csv"), index=False, float_format="%.6f")
    print(name, table.round(4).to_string(index=False), sep="\n")
    return table


def compare_baseline(train, valid):
    actual = valid.price_usd.to_numpy()
    median = np.full(len(valid), train.price_usd.median())
    rows = [{"model": "Медиана", **metrics(actual, median)}]
    ridge = fit_ridge(train, [])
    rows.append({"model": "Ridge", **metrics(actual, ridge.predict(valid[FEATURES]))})
    return ridge, rows


def compare_features(train, valid, ridge, folder):
    # Дополнительные поля проверяем при полном вводе, по одному и вместе.
    actual = valid.price_usd.to_numpy()
    feature_rows = []
    for label, extras in [("Основа", [])] + [(LABELS[f], [f]) for f in EXTRAS] + [("Все", EXTRAS)]:
        reg = fit_ridge(train, extras) if extras else ridge
        estimate = reg.predict(valid[FEATURES + extras])
        feature_rows.append({
            "feature": label,
            "missing_pct": 100 * train[extras].eq("").any(axis=1).mean(),
            "MAE": mean_absolute_error(actual, estimate),
        })
    return save(folder, "features", feature_rows)


def compare_missing_inputs(train, valid, market, ridge, rows, folder):
    actual = valid.price_usd.to_numpy()
    # Та же маска пропусков и параметры деревьев, что в модели с аналогами.
    base = make_model(cat_features=["brand", "model", "family"], max_ctr_complexity=1)
    cols = FEATURES + ["family"]
    base.fit(hide_inputs(train[cols]), np.log(train.price_usd))
    defaults = train.groupby(["brand", "model"])[NUMBERS].median()
    typical = valid[["brand", "model"]].join(defaults, on=["brand", "model"])
    scenarios = []
    for label, missing, inputs in input_scenarios(valid):
        ridge_pred = ridge.predict(inputs.fillna(typical))
        inputs["family"] = valid.family
        basic = np.exp(base.predict(inputs))
        enhanced = market.predict(inputs)
        if not missing:
            rows.append({"model": "CatBoost", **metrics(actual, basic)})
            rows.append({"model": "CatBoost с аналогами", **metrics(actual, enhanced)})
        scenarios.append({"input": label, "Ridge": mean_absolute_error(actual, ridge_pred),
                          "CatBoost": mean_absolute_error(actual, basic),
                          "analogues": mean_absolute_error(actual, enhanced)})
    save(folder, "validation_missing", scenarios)
    return save(folder, "validation", rows)


def predict_question_scenarios(model, sample):
    predictions = {}
    for _, missing, inputs in input_scenarios(sample):
        predictions[missing] = pd.Series(model.predict(inputs), index=sample.index)
    return predictions


def available_question_predictions(predictions, missing):
    before = predictions[missing]
    after = {}
    valid = before.between(0, math.inf, inclusive="neither")
    for field in missing:
        remaining = tuple(name for name in missing if name != field)
        updated = predictions[remaining]
        after[field] = updated
        valid &= updated.between(0, math.inf, inclusive="neither")
    # Сравниваю все вопросы на одних объявлениях с положительной оценкой.
    for field, updated in after.items():
        after[field] = updated[valid]
    return before[valid], after


def measure_question_gains(predictions, actual):
    gains = {}
    for _, missing in NUMERIC_INPUT_SCENARIOS[1:]:
        before, after = available_question_predictions(predictions, missing)
        prices = actual.loc[before.index]
        segments = before.map(price_segment)
        before_error = (prices - before).abs()
        groups = {"all": {}}
        for field, updated in after.items():
            gain = before_error - (prices - updated).abs()
            if gain.empty:
                continue
            groups["all"][field] = {"count": len(gain), "gain_usd": float(gain.mean())}
            for segment, values in gain.groupby(segments):
                if segment not in groups:
                    groups[segment] = {}
                groups[segment][field] = {"count": len(values), "gain_usd": float(values.mean())}
        gains[scenario_key(missing)] = groups
    return gains


def compare_question_strategies(model, sample):
    predictions = predict_question_scenarios(model, sample)
    before, after = available_question_predictions(predictions, QUESTION_FIELDS)
    actual = sample.price_usd.loc[before.index]
    year, mileage = after["year"], after["mileage_km"]
    ask_year = [choose_question(QUESTION_FIELDS, price, model.gains) == "year" for price in before]
    rng = np.random.default_rng(RANDOM_STATE)
    random_scores = []
    for _ in range(RANDOM_QUESTION_RUNS):
        random_price = np.where(rng.random(len(actual)) < 0.5, year, mileage)
        random_scores.append(abs(actual - random_price).mean())
    return {
        "Без ответа": abs(actual - before).mean(),
        "Год": abs(actual - year).mean(),
        "Пробег": abs(actual - mileage).mean(),
        "Случайно": np.mean(random_scores),
        "По сегменту": abs(actual - np.where(ask_year, year, mileage)).mean(),
    }


def range_metrics(actual, lower, upper):
    return 100 * np.mean((lower <= actual) & (actual <= upper)), np.median(upper - lower)


def run_experiments(train, selection, test, market, x, folder):
    valid = known(selection, market.families)
    sample = known(test, market.families)
    print("Известные пары, сравнение и тест", len(valid), len(sample))
    ridge, rows = compare_baseline(train, valid)
    features = compare_features(train, valid, ridge, folder)
    models = compare_missing_inputs(train, valid, market, ridge, rows, folder)
    # Независимый способ получить диапазон на тех же признаках аналогов.
    quantiles = make_model("MultiQuantile:alpha=0.1,0.9")
    quantiles.fit(x, np.log(train.price_usd))
    results = []
    actual = sample.price_usd.to_numpy()
    for label, missing, inputs in input_scenarios(sample):
        pred = market.predict(inputs)
        lower, upper = market.bounds(pred, missing)
        q_low, q_high = quantile_bounds(quantiles, market.transform(inputs))
        coverage, width = range_metrics(actual, lower, upper)
        q_coverage, q_width = range_metrics(actual, q_low, q_high)
        results.append({"input": label, **metrics(actual, pred), "coverage_pct": coverage,
                        "median_width": width, "q_coverage_pct": q_coverage, "q_width": q_width,
                        "outside_q_pct": 100 * np.mean((pred < q_low) | (pred > q_high))})
        if not missing:
            full = pred
    scores = save(folder, "test", results)
    questions = compare_question_strategies(market, sample)
    save(folder, "questions", [{"strategy": k, "MAE": v} for k, v in questions.items()])
    groups = []
    counts = sample[["brand", "model"]].join(market.tables["variant"], on=["brand", "model"])["size"]
    for name, mask in [("До 20 000", actual < 20000), ("20–50 тыс.", (actual >= 20000) & (actual < 50000)),
                       ("От 50 000", actual >= 50000), ("Меньше 5 примеров", counts.to_numpy() < 5),
                       ("От 5 примеров", counts.to_numpy() >= 5)]:
        if mask.any():
            groups.append({"group": name, "n": mask.sum(), **metrics(actual[mask], full[mask])})
    save(folder, "errors", groups)
    save_figures(folder, train, actual, full, models, features, scores, questions)


def save_figures(folder, train, actual, full, models, features, scores, questions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = folder / "figures"
    folder.mkdir(exist_ok=True)
    color = "#245c70"

    def plot(name, title, xlabel, ylabel, draw):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        draw(ax)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(folder / (name + ".png"), dpi=170)
        plt.close(fig)

    def bars(name, title, labels, values):
        def draw(ax):
            bars = ax.barh(labels, values, color=color)
            ax.invert_yaxis()
            ax.margins(x=0.18)
            ax.bar_label(bars, fmt="%.0f", padding=4)
        plot(name, title, "MAE, USD", "", draw)

    bars("models", "Сравнение на валидации", models.model, models.MAE)
    bars("features", "Дополнительные признаки Ridge", features.feature, features.MAE)
    bars("missing", "Ошибка CatBoost на тесте", scores.input, scores.MAE)
    bars("questions", "Польза одного уточнения", list(questions), list(questions.values()))
    brands = train.brand.value_counts().head(15).sort_values()
    plot("brands", "15 самых частых марок в обучении", "Объявлений", "",
         lambda ax: ax.barh(brands.index, brands.values, color=color))
    plot("prices", "Распределение цен в обучении до 150 000 USD", "Цена, USD", "Объявлений",
         lambda ax: ax.hist(train.price_usd, bins=60, range=(0, 150000), color=color))
    for field, label, step in [("year", "Модельный год", 1), ("mileage_km", "Пробег, км", 10000)]:
        groups = train.groupby(train[field] // step * step).price_usd
        medians = groups.median()[groups.size() >= 100]
        plot(field, "Группы от 100 объявлений в обучении", label, "Медианная цена, USD",
             lambda ax: ax.plot(medians.index, medians.values, "o-", color=color))

    def scatter(ax):
        ax.set(xscale="log", yscale="log")
        ax.scatter(actual, full, alpha=0.18, s=3, color=color)
        ax.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "--", color="#a34127")
    plot("predictions", "Прогноз при полном вводе", "Цена объявления, USD", "Прогноз, USD", scatter)
    plot("errors", "Абсолютные ошибки до 20 000 USD", "Абсолютная ошибка, USD", "Объявлений",
         lambda ax: ax.hist(abs(actual - full), bins=50, range=(0, 20000), color=color))


def save_artifacts(folder, model, train):
    # Каталог, коэффициенты диапазона и модель сохраняем одним файлом.
    groups = train.groupby(["brand", "model"])
    limits = groups[NUMBERS].agg(["min", "max"])
    pairs = {}
    for key, row in limits.iterrows():
        pairs[key] = {
            "ranges": {f: {"min": int(row[f, "min"]), "max": int(row[f, "max"])} for f in NUMBERS},
            "count": int(model.tables["variant"].at[key, "size"]),
            "median": float(model.tables["variant"].at[key, "median"]),
        }
    catalog = {
        "pairs": pairs,
        "ranges": {f: {"min": int(train[f].min()), "max": int(train[f].max())} for f in NUMBERS},
    }
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "market.joblib"
        joblib.dump({"model": model, "catalog": catalog}, path)
        path.replace(folder / path.name)


def fit(train, calibration, selection):
    families = dict(zip(zip(train.brand, train.model), train.family))
    calibration = known(calibration, families)
    print(f"В каталоге {len(families)} пар. Для настройки границ {len(calibration)} строк.")
    x, tables = training_features(train, families)
    model = MarketModel(families, tables)
    model.model.fit(x, np.log(train.price_usd))
    # Выбор вопроса не использует данные калибровки и теста.
    valid = known(selection, families)
    model.gains = measure_question_gains(predict_question_scenarios(model, valid), valid.price_usd)
    for label, missing, inputs in input_scenarios(calibration):
        model.calibrate(missing, calibration.price_usd, model.predict(inputs))
        print(label, "коэффициент", round(model.factors[tuple(sorted(missing))], 5))
    return model, x


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--baseline", action="store_true", help="Сравнить медиану и Ridge.")
    experiment.add_argument("--compare-features", action="store_true", help="Проверить дополнительные признаки Ridge.")
    experiment.add_argument("--compare-questions", action="store_true", help="Сравнить способы выбора одного уточнения.")
    experiment.add_argument("--experiments", action="store_true", help="Сравнить методы и построить графики.")
    parser.add_argument("--input", type=Path, default=PROCESSED)
    parser.add_argument("--output", "--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Сначала запустите python -m uv run car-prepare")
    train, selection, calibration, test = split_experiment(load_data(args.input))
    logger.info("Обучение: %d, сравнение: %d, калибровка: %d, тест: %d",
                len(train), len(selection), len(calibration), len(test))
    if args.baseline or args.compare_features:
        # Эти опыты не требуют обучения CatBoost и не меняют модель сайта.
        valid = known(selection, set(zip(train.brand, train.model)))
        ridge, rows = compare_baseline(train, valid)
        print(pd.DataFrame(rows).round(4).to_string(index=False))
        if args.compare_features:
            args.output.mkdir(parents=True, exist_ok=True)
            compare_features(train, valid, ridge, args.output)
        return
    if args.compare_questions:
        from car_price_ml.predict import load_artifacts
        model, _ = load_artifacts(args.output)
        scores = compare_question_strategies(model, known(test, model.families))
        save(args.output, "questions", [{"strategy": k, "MAE": v} for k, v in scores.items()])
        return
    model, x = fit(train, calibration, selection)
    save_artifacts(args.output, model, train)
    logger.info("Модель сохранена в %s", args.output)
    if args.experiments:
        run_experiments(train, selection, test, model, x, args.output)


if __name__ == "__main__":
    main()
