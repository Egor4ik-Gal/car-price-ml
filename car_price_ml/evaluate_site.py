"""Проверка обученного сайта на тестовой части исходной таблицы."""
import logging
from collections import Counter
from statistics import mean, median

from car_price_ml.app import create_app
from car_price_ml.train import load_data, split_experiment


def evaluate(client, test, fields):
    statuses = Counter()
    errors = {}
    inside = []
    for car in test.itertuples():
        form = {"brand": car.brand, "model": car.model}
        for field in fields:
            form[field] = round(getattr(car, field))
        response = client.post("/predict", json=form)
        statuses[response.status_code] += 1
        result = response.get_json()
        if response.status_code in (400, 422):
            continue
        if response.status_code != 200:
            raise RuntimeError(f"Ошибка /predict ({response.status_code}): {result}")
        errors[car.Index] = abs(result["price_usd"] - car.price_usd)
        if "price_range" in result:
            bounds = result["price_range"]
            inside.append(bounds["lower_usd"] <= car.price_usd <= bounds["upper_usd"])

    print(f"HTTP: {dict(sorted(statuses.items()))}")
    if errors:
        print(f"MAE: {mean(errors.values()):.2f} USD, медиана ошибки: {median(errors.values()):.2f} USD")
    if inside:
        print(f"Цена внутри диапазона: {sum(inside)} из {len(inside)} ({mean(inside):.1%})")
    return errors


def main():
    logging.basicConfig(level=logging.INFO)
    # Весь тест считаем пакетно. Здесь проверяем путь от формы до ответа Flask.
    _, _, _, test = split_experiment(load_data())
    sample = test.sample(n=min(100, len(test)), random_state=42)
    client = create_app().test_client()
    print(f"Для проверки сайта выбрано объявлений: {len(sample)}")
    for fields in [(), ("year",), ("mileage_km",), ("year", "mileage_km")]:
        print("Ввод: " + ", ".join(("brand", "model", *fields)))
        evaluate(client, sample, fields)


if __name__ == "__main__":
    main()
