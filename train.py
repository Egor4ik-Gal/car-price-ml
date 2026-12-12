import argparse
import json
import math
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clarifications import QUESTION_FIELDS, QUESTION_GAINS_FILE, QUESTION_LABELS, choose_question, price_segment, scenario_key
from predict import ARTIFACTS, RARE_MODEL_LIMIT, SCHEMA_VERSION
from prepare_data import PROCESSED_CSV, UNKNOWN


RANDOM_STATE = 42
TEST_SIZE = 0.2
N_SPLITS = 5
NUMERIC_FEATURES = list(QUESTION_FIELDS)
CATEGORICAL_FEATURES = ["brand", "model"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXTRA_FEATURES = {
    "transmission": "коробка",
    "fuel": "топливо",
    "color": "цвет",
    "accident": "ДТП",
}
TARGET = "price_usd"
MIN_MAE_GAIN = 0.01
MIN_FOLD_WINS = 3
RANDOM_QUESTION_RUNS = 30
NUMERIC_INPUT_SCENARIOS = [
    ("Год и пробег", ()),
    ("Без года", ("year",)),
    ("Без пробега", ("mileage_km",)),
    ("Без года и пробега", QUESTION_FIELDS),
]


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
    if extra_fields:
        inputs[extra_fields] = inputs[extra_fields].replace("", UNKNOWN).fillna(UNKNOWN)
    model = make_ridge(extra_fields)
    model.fit(inputs, train[TARGET])
    return model


def split_experiment(data):
    # Оставляю те же тестовые объявления, что были в опыте с Ridge.
    train_and_validation, test = train_test_split(
        data, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train, validation = train_test_split(
        train_and_validation, test_size=0.25, random_state=RANDOM_STATE
    )
    return train, validation, test


def get_metrics(actual, predictions):
    return (
        mean_absolute_error(actual, predictions),
        root_mean_squared_error(actual, predictions),
        r2_score(actual, predictions),
    )


def predict_on_validation(model, train, validation, features):
    model.fit(train[features], train[TARGET])
    return model.predict(validation[features])


def compare_baseline(data, include_catboost=False):
    train, validation, test = split_experiment(data)
    if len(validation) < 2:
        raise ValueError("Для проверки нужно хотя бы два объявления в валидации.")

    print(f"Обучение: {len(train)}, валидация: {len(validation)}, тест: {len(test)}")
    models = [("Медиана", DummyRegressor(strategy="median")), ("Ridge", make_ridge([]))]
    if include_catboost:
        from catboost_model import make_catboost

        models.append(("CatBoost", make_catboost(CATEGORICAL_FEATURES, RANDOM_STATE)))

    for name, model in models:
        predictions = predict_on_validation(model, train, validation, FEATURES)
        mae, rmse, r2 = get_metrics(validation[TARGET], predictions)
        print(f"{name}: MAE {mae:.2f}, RMSE {rmse:.2f} USD, R² {r2:.3f}")


def feature_sets():
    all_fields = list(EXTRA_FEATURES)
    sets = [("Основа", []), ("Все поля", all_fields)]
    for field, label in EXTRA_FEATURES.items():
        sets.append((f"Основа + {label}", [field]))
        other_fields = all_fields.copy()
        other_fields.remove(field)
        sets.append((f"Все без поля «{label}»", other_fields))
    return sets


def print_error_group(name, errors):
    if len(errors) == 0:
        print(f"{name} | 0 | — | — | —")
        return
    within_2000 = (errors <= 2_000).mean()
    within_5000 = (errors <= 5_000).mean()
    print(f"{name} | {len(errors)} | {errors.mean():.2f} | {within_2000:.1%} | {within_5000:.1%}")


def print_error_groups(train, validation, predictions):
    actual = validation[TARGET]
    errors = (actual - predictions).abs()
    print("Группа | Объявлений | MAE, USD | Ошибка ≤ 2 000 USD | Ошибка ≤ 5 000 USD")
    print_error_group("Все объявления", errors)
    print_error_group("До 10 000 USD", errors[actual < 10_000])
    print_error_group("10 000–<20 000 USD", errors[(actual >= 10_000) & (actual < 20_000)])
    print_error_group("20 000–<50 000 USD", errors[(actual >= 20_000) & (actual < 50_000)])
    print_error_group("От 50 000 USD", errors[actual >= 50_000])

    # Частоту марки и модели считаю только по обучающим объявлениям.
    model_counts = Counter(zip(train["brand"], train["model"]))
    rare = []
    for brand, model in zip(validation["brand"], validation["model"]):
        rare.append(model_counts[(brand, model)] < RARE_MODEL_LIMIT)
    rare = pd.Series(rare, index=validation.index)
    print_error_group("Редкие модели", errors[rare])
    print_error_group("Остальные модели", errors[~rare])


def compare_features(data):
    from catboost_model import make_catboost

    train, validation, test = split_experiment(data)
    if len(validation) < 2:
        raise ValueError("Для проверки нужно хотя бы два объявления в валидации.")

    print(f"Обучение: {len(train)}, валидация: {len(validation)}, тест: {len(test)}")
    print("Доля пропусков в обучающей и валидационной выборках:")
    for field, label in EXTRA_FEATURES.items():
        train_missing = train[field].isin(["", UNKNOWN]).mean()
        validation_missing = validation[field].isin(["", UNKNOWN]).mean()
        print(f"{label}: {train_missing:.1%} / {validation_missing:.1%}")

    print("Набор | MAE Ridge, USD | MAE CatBoost, USD")
    catboost_predictions = {}
    for name, extra in feature_sets():
        features = FEATURES + extra
        ridge = make_ridge(extra)
        catboost = make_catboost(CATEGORICAL_FEATURES + extra, RANDOM_STATE)
        ridge_predictions = predict_on_validation(ridge, train, validation, features)
        predictions = predict_on_validation(catboost, train, validation, features)
        ridge_mae = mean_absolute_error(validation[TARGET], ridge_predictions)
        catboost_mae = mean_absolute_error(validation[TARGET], predictions)
        print(f"{name} | {ridge_mae:.2f} | {catboost_mae:.2f}")
        if name in ("Основа", "Все поля"):
            catboost_predictions[name] = predictions

    for name in ("Основа", "Все поля"):
        print(f"CatBoost, {name.lower()}:")
        print_error_groups(train, validation, catboost_predictions[name])


def typical_values(group):
    return {
        "year": int(group["year"].mode().max()),
        "mileage_km": round(group["mileage_km"].median()),
    }


def input_scenarios(data, features, extra_fields, include_available_extras=True):
    extra_options = (False, True) if include_available_extras else (False,)
    for show_extras in extra_options:
        for label, hidden in NUMERIC_INPUT_SCENARIOS:
            inputs = data[features].copy()
            for field in hidden:
                inputs[field] = float("nan")
            if extra_fields:
                if show_extras:
                    inputs[extra_fields] = inputs[extra_fields].replace("", UNKNOWN).fillna(UNKNOWN)
                else:
                    inputs[extra_fields] = UNKNOWN
            if include_available_extras:
                suffix = "с допполями" if show_extras else "без допполей"
                label = f"{label}, {suffix}"
            yield label, inputs


def fill_typical_values(inputs, by_model, overall):
    for field in NUMERIC_FEATURES:
        missing = inputs[field].isna()
        if not missing.any():
            continue
        values = []
        for brand, name in zip(inputs.loc[missing, "brand"], inputs.loc[missing, "model"]):
            values.append(by_model.get((brand, name), overall)[field])
        inputs.loc[missing, field] = values


def score_scenarios(model, sample, extra, by_model, overall, fill_numbers):
    # Для формы отдельно считаю объявления с парой из обучающего каталога.
    known = []
    for brand, name in zip(sample["brand"], sample["model"]):
        known.append((brand, name) in by_model)
    if not any(known):
        raise ValueError("В выборке нет моделей из обучающего каталога.")

    scores = []
    print(f"Сценарий | MAE на всех, USD | MAE для {sum(known)} объявлений с известной моделью, USD")
    actual = sample[TARGET]
    for label, inputs in input_scenarios(sample, FEATURES + extra, extra, include_available_extras=bool(extra)):
        if fill_numbers:
            fill_typical_values(inputs, by_model, overall)
        predictions = model.predict(inputs)
        all_mae = mean_absolute_error(actual, predictions)
        known_mae = mean_absolute_error(actual[known], predictions[known])
        scores.append(known_mae)
        print(f"{label} | {all_mae:.2f} | {known_mae:.2f}")
    return sum(scores) / len(scores)


def compare_missing_inputs(data):
    from catboost_model import make_catboost

    train, validation, test = split_experiment(data)
    by_model = {}
    for pair, group in train.groupby(["brand", "model"]):
        by_model[pair] = typical_values(group)
    overall = typical_values(train)
    # Наборы беру из опыта с дополнительными признаками.
    extra_sets = [
        ("Основа", []),
        ("Все поля", list(EXTRA_FEATURES)),
        ("Все поля без цвета", ["transmission", "fuel", "accident"]),
    ]

    print(f"Обучение: {len(train)}, валидация: {len(validation)}, тест: {len(test)}")
    best = {}
    for label, extra in extra_sets:
        features = FEATURES + extra
        ridge = fit_ridge(train, extra)

        # Все варианты объявления создаю после разбиения и беру только из обучения.
        variants, prices = [], []
        for _, inputs in input_scenarios(train, features, extra, include_available_extras=bool(extra)):
            variants.append(inputs)
            prices.append(train[TARGET])
        catboost = make_catboost(CATEGORICAL_FEATURES + extra, RANDOM_STATE)
        catboost.fit(pd.concat(variants, ignore_index=True), pd.concat(prices, ignore_index=True))

        for name, model in (("Ridge", ridge), ("CatBoost", catboost)):
            print(f"Валидация: {name}, {label.lower()}")
            score = score_scenarios(model, validation, extra, by_model, overall, name == "Ridge")
            print(f"Средняя MAE по сценариям для известных пар: {score:.2f} USD")
            if name not in best or score < best[name][0]:
                best[name] = (score, label, extra, model)

    winner = min(best, key=lambda name: best[name][0])
    print(f"Выбор по валидации: {winner}, {best[winner][1].lower()}")
    for name, (_, label, extra, model) in best.items():
        print(f"Тест: {name}, {label.lower()}")
        score = score_scenarios(model, test, extra, by_model, overall, name == "Ridge")
        print(f"Средняя MAE по сценариям для известных пар: {score:.2f} USD")


def predict_question_scenarios(model, sample, by_model, overall):
    predictions = {}
    for _, missing in NUMERIC_INPUT_SCENARIOS:
        inputs = sample[FEATURES].copy()
        # В форме пробег вводится целым числом километров.
        inputs["mileage_km"] = inputs["mileage_km"].round()
        for field in missing:
            inputs[field] = float("nan")
        fill_typical_values(inputs, by_model, overall)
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
    # Сравниваю все вопросы на одних объявлениях с доступной оценкой Ridge.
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


def question_sample(data, train, by_model):
    known = []
    for brand, name in zip(data["brand"], data["model"]):
        known.append((brand, name) in by_model)
    sample = data.loc[known]
    # В обоих опытах использую ответы, которые можно ввести в форму.
    for field in QUESTION_FIELDS:
        low = math.floor(train[field].min())
        high = math.ceil(train[field].max())
        sample = sample.loc[sample[field].round().between(low, high)]
    return sample


def estimate_question_gains(data, artifacts_folder):
    train, validation, _ = split_experiment(data)
    model = fit_ridge(train, [])
    by_model = {}
    for pair, group in train.groupby(["brand", "model"]):
        by_model[pair] = typical_values(group)
    sample = question_sample(validation, train, by_model)
    if sample.empty:
        raise ValueError("В валидации нет моделей из обучающего каталога.")

    predictions = predict_question_scenarios(model, sample, by_model, typical_values(train))
    gains = measure_question_gains(predictions, sample[TARGET])
    artifacts_folder.mkdir(parents=True, exist_ok=True)
    path = artifacts_folder / QUESTION_GAINS_FILE
    with TemporaryDirectory(dir=artifacts_folder) as temp:
        temp_path = Path(temp) / path.name
        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(gains, file, indent=2)
            file.write("\n")
        temp_path.replace(path)

    print(f"Валидация: {len(sample)} объявлений с известной моделью из {len(validation)}")
    print("Пропущено | Сегмент прогноза | Уточнение | Объявлений | Снижение MAE, USD")
    for missing, groups in gains.items():
        for segment, fields in groups.items():
            for field, score in fields.items():
                print(f"{missing} | {segment} | {QUESTION_LABELS[field]} | {score['count']} | {score['gain_usd']:+.2f}")
    print(f"Сохранил таблицу в {path}")


def compare_question_strategies(data, artifacts_folder):
    train, validation, test = split_experiment(data)
    model = fit_ridge(train, [])
    by_model = {}
    for pair, group in train.groupby(["brand", "model"]):
        by_model[pair] = typical_values(group)
    overall = typical_values(train)
    validation_sample = question_sample(validation, train, by_model)
    if validation_sample.empty:
        raise ValueError("В валидации нет объявлений, которые можно оценить через форму.")
    validation_predictions = predict_question_scenarios(model, validation_sample, by_model, overall)
    gains = measure_question_gains(validation_predictions, validation_sample[TARGET])

    sample = question_sample(test, train, by_model)
    if sample.empty:
        raise ValueError("В тесте нет объявлений, которые можно оценить через форму.")
    predictions = predict_question_scenarios(model, sample, by_model, overall)
    results = {}
    adaptive_counts = {}
    for label, missing in NUMERIC_INPUT_SCENARIOS[1:]:
        before, after = available_question_predictions(predictions, missing)
        if before.empty:
            continue
        prices = sample.loc[before.index, TARGET]
        fixed = after[missing[0]]
        adaptive = []
        for index, price in before.items():
            field = choose_question(missing, price, gains) or missing[0]
            adaptive.append(after[field].loc[index])
            if missing == QUESTION_FIELDS:
                adaptive_counts[field] = adaptive_counts.get(field, 0) + 1

        random_scores = []
        for run in range(RANDOM_QUESTION_RUNS):
            rng = Random(RANDOM_STATE + run)
            random_predictions = []
            for index in before.index:
                field = rng.choice(missing)
                random_predictions.append(after[field].loc[index])
            random_scores.append(mean_absolute_error(prices, random_predictions))

        results[label] = {
            "count": len(prices),
            "before": mean_absolute_error(prices, before),
            "fixed": mean_absolute_error(prices, fixed),
            "random": sum(random_scores) / len(random_scores),
            "adaptive": mean_absolute_error(prices, adaptive),
        }

    main_scenario = NUMERIC_INPUT_SCENARIOS[-1][0]
    if main_scenario not in results:
        raise ValueError("В тесте нет объявлений для сценария без года и пробега.")

    notes = [
        "# Сравнение стратегий уточнения",
        "",
        f"Я обучил Ridge на {len(train)} объявлениях. Таблицу пользы вопросов построил на {len(validation_sample)} валидационных объявлениях, а стратегии сравнил на отдельном тесте. В тесте было {len(test)} объявлений, из них {len(sample)} подходили для формы по марке, модели и диапазонам ввода.",
        "",
        "В каждой строке использую одни и те же машины для всех стратегий. Оставил объявления, для которых Ridge даёт положительную оценку до уточнения и после каждого возможного вопроса. Меньшая MAE означает меньшую ошибку.",
        "",
        f"Сначала считаю ошибку без вопросов. Потом открываю одно поле. Фиксированный порядок — год, затем пробег. Для случайного вопроса беру среднее по {RANDOM_QUESTION_RUNS} запускам с начальными числами от {RANDOM_STATE} до {RANDOM_STATE + RANDOM_QUESTION_RUNS - 1}. Адаптивное правило выбирает вопрос по пользе в сегменте текущей оценки Ridge.",
        "",
        "| Начальный ввод | Объявлений | MAE до вопроса, USD | Фиксированный порядок | Случайный вопрос | По ожидаемой пользе |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, scores in results.items():
        notes.append(f"| {label} | {scores['count']} | {scores['before']:.2f} | {scores['fixed']:.2f} | {scores['random']:.2f} | {scores['adaptive']:.2f} |")
    notes.append("")
    counts = [f"{QUESTION_LABELS[field].lower()} — {adaptive_counts.get(field, 0)}" for field in QUESTION_FIELDS]
    notes.append("Когда пропущены оба поля, адаптивное правило спросило " + ", ".join(counts) + ".")
    notes.append("")
    gap = results[main_scenario]["adaptive"] - results[main_scenario]["fixed"]
    notes.append(f"Разница MAE между адаптивным и фиксированным порядком — {gap:+.2f} USD. Положительная разница означает преимущество фиксированного порядка.")
    notes.append("")
    notes.append("Для повтора я запускаю `python train.py --compare-questions`.")
    notes.append("")

    artifacts_folder.mkdir(parents=True, exist_ok=True)
    report = artifacts_folder / "question-strategies.md"
    report.write_text("\n".join(notes), encoding="utf-8")
    save_question_plot(artifacts_folder, results[main_scenario])
    print("\n".join(notes[8:]))
    print(f"Сохранил таблицу в {report}")


def save_question_plot(folder, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    axis.plot([0, 1], [scores["before"], scores["fixed"]], "o-", label="Фиксированный порядок")
    axis.plot([0, 1], [scores["before"], scores["random"]], "s--", label="Случайный вопрос")
    axis.plot([0, 1], [scores["before"], scores["adaptive"]], "^:", label="По ожидаемой пользе")
    axis.set(title="Прогноз без года и пробега", xlabel="Число уточняющих вопросов", ylabel="MAE, USD")
    axis.set_xticks([0, 1])
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(folder / "question-strategies.png", dpi=180)
    plt.close(figure)


def evaluate_price_ranges(models, data, known_pairs, split_name):
    from catboost_model import predict_price_bounds

    # Проверяю те пары, которые пользователь может выбрать в форме.
    known = []
    for brand, name in zip(data["brand"], data["model"]):
        known.append((brand, name) in known_pairs)
    sample = data.loc[known]
    if sample.empty:
        raise ValueError(f"{split_name}: нет ни одной модели из обучающего каталога.")

    actual = sample[TARGET]
    print(f"{split_name}: {len(sample)} объявлений с известной моделью из {len(data)}")
    print("Сценарий | Цена внутри | Медианная ширина, USD | Средняя ширина, USD | Пересечения до исправления")
    for label, inputs in input_scenarios(sample, FEATURES, [], include_available_extras=False):
        bounds = predict_price_bounds(models, inputs)
        covered = actual.between(bounds["lower_usd"], bounds["upper_usd"])
        width = bounds["upper_usd"] - bounds["lower_usd"]
        print(f"{label} | {covered.mean():.1%} | {width.median():.2f} | {width.mean():.2f} | {bounds['crossed'].sum()}")


def train_price_ranges(data, artifacts_folder):
    from catboost_model import PRICE_RANGE_FILE, make_catboost

    train, validation, test = split_experiment(data)
    # Скрываю год и пробег после разбиения, чтобы копии не попали в тест.
    variants = []
    for _, inputs in input_scenarios(train, FEATURES, [], include_available_extras=False):
        variants.append(inputs)
    train_inputs = pd.concat(variants, ignore_index=True)
    prices = pd.concat([train[TARGET]] * len(variants), ignore_index=True)
    models = []
    for quantile in (0.10, 0.90):
        model = make_catboost(CATEGORICAL_FEATURES, RANDOM_STATE, f"Quantile:alpha={quantile}")
        model.fit(train_inputs, prices)
        models.append(model)

    print(f"Обучение: {len(train)} объявлений, {len(train_inputs)} вариантов")
    known_pairs = set(zip(train["brand"], train["model"]))
    evaluate_price_ranges(models, validation, known_pairs, "Валидация")
    evaluate_price_ranges(models, test, known_pairs, "Тест")

    artifacts_folder.mkdir(parents=True, exist_ok=True)
    path = artifacts_folder / PRICE_RANGE_FILE
    with TemporaryDirectory(dir=artifacts_folder) as temp:
        temp_path = Path(temp) / path.name
        joblib.dump(models, temp_path)
        temp_path.replace(path)
    print(f"Сохранил модели границ в {path}")


def measure(model, train, folds):
    features = train.drop(columns=TARGET)
    scores = cross_validate(
        model, features, train[TARGET], cv=folds, error_score="raise",
        scoring=["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"],
    )
    # Возвращаю ошибкам положительный знак.
    mae = -scores["test_neg_mean_absolute_error"]
    rmse = -scores["test_neg_root_mean_squared_error"]
    return mae, rmse.mean(), scores["test_r2"].mean()


def print_scores(name, scores, core_mae):
    mae, rmse, r2 = scores
    fold_values = []
    for value in mae:
        fold_values.append(f"{value:.2f}")
    wins = count_wins(mae, core_mae)
    gain = core_mae.mean() - mae.mean()
    print(f"{name}: MAE [{', '.join(fold_values)}], {mae.mean():.2f} ± {mae.std():.2f} USD")
    print(f"  RMSE {rmse:.2f}, R² {r2:.3f}, выигрыш к основе {gain:+.2f} USD ({wins}/{N_SPLITS})")


def count_wins(mae, core_mae):
    wins = 0
    for error, core_error in zip(mae, core_mae):
        if error < core_error:
            wins += 1
    return wins


def has_gain(mae, core_mae):
    gain = core_mae.mean() - mae.mean()
    wins = count_wins(mae, core_mae)
    return gain >= core_mae.mean() * MIN_MAE_GAIN and wins >= MIN_FOLD_WINS


def print_group_mae(name, results):
    count = len(results)
    if count == 0:
        print(f"{name}: 0 объявлений")
    else:
        mae = mean_absolute_error(results["actual"], results["prediction"])
        print(f"{name}: {count} объявлений, MAE {mae:.2f} USD")


def evaluate_test(model, train, test):
    train_features = train.drop(columns=TARGET)
    test_features = test.drop(columns=TARGET)
    model.fit(train_features, train[TARGET])
    actual = test[TARGET]
    predictions = model.predict(test_features)
    median_model = DummyRegressor(strategy="median")
    median_model.fit(train_features, train[TARGET])
    median_predictions = median_model.predict(test_features)

    mae, rmse, r2 = get_metrics(actual, predictions)
    print(f"Тест: MAE {mae:.2f}, RMSE {rmse:.2f} USD, R² {r2:.3f}")
    print(f"Медиана на тесте: MAE {mean_absolute_error(actual, median_predictions):.2f} USD")
    print(f"Прогнозов с ценой не выше нуля: {sum(predictions <= 0)}")

    results = pd.DataFrame({"actual": actual, "prediction": predictions})
    print_group_mae("Цена до 20 000 USD", results[actual < 20_000])
    print_group_mae("Цена от 20 000 до 50 000 USD", results[(actual >= 20_000) & (actual < 50_000)])
    print_group_mae("Цена от 50 000 USD", results[actual >= 50_000])

    # Редкость пары проверяю по обучающим объявлениям.
    model_counts = Counter(zip(train["brand"], train["model"]))
    counts = []
    for brand, model_name in zip(test["brand"], test["model"]):
        counts.append(model_counts[(brand, model_name)])
    results["model_count"] = counts
    print_group_mae("Редкие модели", results[results["model_count"] < RARE_MODEL_LIMIT])
    print_group_mae("Остальные модели", results[results["model_count"] >= RARE_MODEL_LIMIT])
    return actual, predictions


def save_artifacts(folder, model, train, estimator, extra_fields):
    # Каталог собираю из той же части, на которой обучал модель.
    pairs = []
    for (brand, name), group in train.groupby(["brand", "model"]):
        ranges = {}
        for field in NUMERIC_FEATURES:
            ranges[field] = {
                "min": float(group[field].min()),
                "max": float(group[field].max()),
            }
        defaults = typical_values(group)
        pairs.append({
            "brand": brand, "model": name, "count": len(group),
            "ranges": ranges, "defaults": defaults,
        })

    categories = {}
    for field in extra_fields:
        categories[field] = sorted(train[field].unique().tolist())

    ranges = {}
    for field in NUMERIC_FEATURES:
        ranges[field] = {"min": math.floor(train[field].min()), "max": math.ceil(train[field].max())}

    model_id = uuid4().hex
    catalog = {
        "schema_version": SCHEMA_VERSION,
        "sklearn_version": sklearn_version,
        "model_id": model_id,
        "estimator": estimator,
        "features": FEATURES + extra_fields,
        "ranges": ranges,
        "categories": categories,
        "rare_model_limit": RARE_MODEL_LIMIT,
        "pairs": pairs,
    }
    folder.mkdir(parents=True, exist_ok=True)
    # Сначала записываю оба файла, затем заменяю старые.
    with TemporaryDirectory(dir=folder) as temp:
        model_path = Path(temp) / "model.joblib"
        catalog_path = Path(temp) / "catalog.json"
        joblib.dump({"model_id": model_id, "model": model}, model_path)
        with catalog_path.open("w", encoding="utf-8") as file:
            json.dump(catalog, file, ensure_ascii=False, indent=2)
            file.write("\n")
        model_path.replace(folder / model_path.name)
        catalog_path.replace(folder / catalog_path.name)


def train_site_model(data, artifacts_folder):
    # Беру то же обучение, что и в сравнении при неполном вводе.
    train, _, _ = split_experiment(data)
    extra_fields = []
    model = fit_ridge(train, extra_fields)
    save_artifacts(artifacts_folder, model, train, "ridge", extra_fields)
    print(f"Модель для сайта: Ridge, {', '.join(FEATURES)}")
    print(f"Объявлений для обучения: {len(train)}")
    print(f"Сохранил модель и каталог в {artifacts_folder}")


def compare_models(data):
    train, test = train_test_split(data, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    if len(train) < 2 * N_SPLITS:
        raise ValueError("Для расчёта R² нужно хотя бы по два объявления в каждой складке")

    # Беру одни и те же разбиения для всех наборов.
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(train))
    median = DummyRegressor(strategy="median")
    median_scores = measure(median, train, folds)
    core_scores = measure(make_ridge([]), train, folds)
    core_mae = core_scores[0]

    print(f"Строк всего: {len(data)}, для подбора: {len(train)}, для теста: {len(test)}")
    results = {"Медиана": median_scores, "Основа": core_scores}
    selected = []
    all_fields = list(EXTRA_FEATURES)

    for field, label in EXTRA_FEATURES.items():
        name = f"Основа + {label}"
        results[name] = measure(make_ridge([field]), train, folds)
        missing = (train[field] == UNKNOWN).sum()
        print(f"Пропуски в обучении, {label}: {missing} из {len(train)} ({missing / len(train):.1%})")
        if has_gain(results[name][0], core_mae):
            selected.append(field)

    results["Все признаки"] = measure(make_ridge(all_fields), train, folds)
    for field, label in EXTRA_FEATURES.items():
        other_fields = all_fields.copy()
        other_fields.remove(field)
        results[f"Все без поля «{label}»"] = measure(make_ridge(other_fields), train, folds)

    selected_scores = measure(make_ridge(selected), train, folds)
    results["Проверка выбранного набора"] = selected_scores
    if selected and not has_gain(selected_scores[0], core_mae):
        selected = []
        selected_scores = core_scores
        print("Вместе выбранные поля не дали нужного выигрыша. Возвращаюсь к основе.")

    for label, scores in results.items():
        print_scores(label, scores, core_mae)

    # Выбираю модель до проверки на отложенных данных.
    model = make_ridge(selected)
    if median_scores[0].mean() <= selected_scores[0].mean():
        model = median
        selected = []
        print("Выбранная модель: медиана")
    else:
        print("Выбранная модель: Ridge")
        print("Поля модели: " + ", ".join(FEATURES + selected))
    actual, predictions = evaluate_test(model, train, test)
    return results, actual, predictions


def save_figures(folder, results, actual, predictions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    labels, means, errors = [], [], []
    for label, scores in results.items():
        labels.append(label)
        means.append(scores[0].mean())
        errors.append(scores[0].std())

    figure, axis = plt.subplots(figsize=(9, 6), layout="constrained")
    axis.barh(labels, means, xerr=errors, color="#567c91", capsize=3)
    axis.invert_yaxis()
    axis.set(title="Ошибка на кросс-валидации", xlabel="Средняя MAE, USD")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    figure.savefig(folder / "feature-mae.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 6), layout="constrained")
    x_min = actual.min() * 0.85
    x_max = actual.max() * 1.15
    y_min = min(predictions.min() * 1.15, 0)
    y_max = max(x_max, predictions.max() * 1.15)
    axis.scatter(actual, predictions, s=13, alpha=0.45, color="#37677e")
    axis.plot([x_min, x_max], [x_min, x_max], "--", color="#9b422d", label="Точный прогноз")
    axis.set(xlabel="Цена в объявлении, USD", ylabel="Прогноз, USD", title="Проверка на тестовой выборке")
    # Линейный участок возле нуля оставляет на графике отрицательные прогнозы.
    axis.set_xscale("log")
    axis.set_yscale("symlog", linthresh=1000)
    ticks, labels = [], []
    for value in [-100_000, -10_000, -1_000, 0, 1_000, 10_000, 100_000, 1_000_000]:
        if y_min <= value <= y_max:
            ticks.append(value)
            labels.append(f"{value:,}".replace(",", " "))
    if len(ticks) >= 2:
        axis.set_yticks(ticks, labels)
    axis.set_xlim(x_min, x_max)
    axis.set_ylim(y_min, y_max)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(folder / "actual-vs-predicted.png", dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description="Обучить модель для сайта или запустить сравнение.")
    parser.add_argument("--input", type=Path, default=PROCESSED_CSV)
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--baseline", action="store_true", help="Сравнить Ridge и медиану на валидации.")
    experiment.add_argument("--compare-catboost", action="store_true", help="Сравнить CatBoost, Ridge и медиану.")
    experiment.add_argument("--compare-features", action="store_true", help="Проверить дополнительные признаки.")
    experiment.add_argument("--compare-missing", action="store_true", help="Сравнить модели при неполном вводе.")
    experiment.add_argument("--price-range", action="store_true", help="Обучить и проверить границы цены.")
    experiment.add_argument("--question-gains", action="store_true", help="Оценить пользу уточнения года и пробега.")
    experiment.add_argument("--compare-questions", action="store_true", help="Сравнить способы выбора одного уточнения.")
    experiment.add_argument("--compare-ridge-features", action="store_true", help="Сравнить признаки Ridge на пяти разбиениях.")
    parser.add_argument("--figures", type=Path, help="Папка для графиков PNG.")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS, help="Папка для модели и каталога.")
    args = parser.parse_args()
    compare_on_validation = args.baseline or args.compare_catboost
    compare_ridge = args.compare_ridge_features or args.figures is not None
    if (compare_on_validation or args.compare_features or args.compare_missing or args.price_range
            or args.question_gains or args.compare_questions) and args.figures:
        parser.error("--figures используется в сравнении признаков Ridge.")

    try:
        columns = FEATURES + [TARGET]
        if compare_ridge or args.compare_features or args.compare_missing:
            columns += list(EXTRA_FEATURES)
        data = pd.read_csv(args.input, usecols=columns, keep_default_na=False)
        if args.compare_questions:
            compare_question_strategies(data, args.artifacts)
            return
        if args.question_gains:
            estimate_question_gains(data, args.artifacts)
            return
        if args.price_range:
            train_price_ranges(data, args.artifacts)
            return
        if args.compare_missing:
            compare_missing_inputs(data)
            return
        if args.compare_features:
            compare_features(data)
            return
        if compare_on_validation:
            compare_baseline(data, include_catboost=args.compare_catboost)
            return
        if compare_ridge:
            results, actual, predictions = compare_models(data)
            if args.figures:
                save_figures(args.figures, results, actual, predictions)
            return
        train_site_model(data, args.artifacts)
    except FileNotFoundError:
        parser.exit(1, f"CSV не найден: {args.input}. Сначала запустите python prepare_data.py.\n")
    except ModuleNotFoundError as error:
        parser.exit(1, f"Не хватает библиотеки {error.name}. Установите зависимости из requirements.txt.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка обучения: {error}\n")


if __name__ == "__main__":
    main()
