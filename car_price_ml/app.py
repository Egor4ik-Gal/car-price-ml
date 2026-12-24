import logging
from pickle import PickleError

from catboost import CatBoostError
from flask import Flask, jsonify, render_template, request

from car_price_ml.import_cost import FX_CONFIG, calculate_import, load_exchange_rate
from car_price_ml.predict import ARTIFACTS, FormError, load_artifacts, predict_price


logger = logging.getLogger(__name__)
MISSING_MODEL = "Модель недоступна. Запустите python -m uv run car-train и перезапустите сайт."
MISSING_RATE = "Настройки расчёта ввоза недоступны. Оценка в долларах остаётся доступной."


def create_app(artifacts_folder=ARTIFACTS, fx_config=FX_CONFIG):
    app = Flask(__name__)
    model = None
    catalog = {"pairs": {}, "ranges": {}}
    message = ""
    try:
        model, catalog = load_artifacts(artifacts_folder)
        logger.info("Модель загружена, в каталоге %d пар", len(catalog["pairs"]))
    except (CatBoostError, OSError, ValueError, KeyError, EOFError, PickleError, ImportError, AttributeError, TypeError, OverflowError):
        logger.exception("Не удалось загрузить модель из %s", artifacts_folder)
        message = MISSING_MODEL

    try:
        exchange_rate = load_exchange_rate(fx_config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.warning("Не удалось загрузить курс из %s: %s", fx_config, error)
        exchange_rate = None

    # Собираю подсказки отдельно для каждой марки.
    models_by_brand = {}
    for brand, name in catalog["pairs"]:
        models_by_brand.setdefault(brand, []).append(name)

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            models_by_brand=models_by_brand,
            ranges=catalog["ranges"],
            message=message,
            exchange_rate=exchange_rate,
            missing_rate=MISSING_RATE,
        )

    @app.post("/predict")
    def predict():
        if model is None:
            return jsonify(message=message), 503

        form = request.get_json(silent=True)
        if not isinstance(form, dict):
            return jsonify(errors={}, message="Передайте данные автомобиля в формате JSON."), 400

        try:
            result = predict_price(form, model, catalog)
        except FormError as error:
            return jsonify(errors=error.errors), 400
        except RuntimeError as error:
            logger.warning("Не удалось оценить автомобиль: %s", error)
            return jsonify(message=str(error)), 422

        return jsonify(result)

    @app.post("/import-estimate")
    def import_estimate():
        if exchange_rate is None:
            return jsonify(message=MISSING_RATE), 503
        form = request.get_json(silent=True)
        if not isinstance(form, dict):
            return jsonify(message="Передайте цену и расходы в формате JSON."), 400
        try:
            return jsonify(calculate_import(form, exchange_rate))
        except ValueError as error:
            return jsonify(message=str(error)), 400

    return app


def main():
    logging.basicConfig(level=logging.INFO)
    create_app().run()


if __name__ == "__main__":
    main()
