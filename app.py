from pickle import PickleError

from flask import Flask, jsonify, render_template, request

from predict import ARTIFACTS, FormError, load_artifacts, predict_price


MISSING_MODEL = "Модель недоступна. Запустите python train.py и перезапустите сайт."
CATEGORY_LABELS = {
    "transmission": "Коробка передач",
    "fuel": "Топливо",
    "color": "Цвет кузова",
    "accident": "ДТП или повреждения",
}


def create_app(artifacts_folder=ARTIFACTS):
    app = Flask(__name__)
    model = None
    range_models = None
    catalog = {"pairs": [], "ranges": {}, "categories": {}}
    message = ""
    try:
        model, catalog = load_artifacts(artifacts_folder)
    except (OSError, ValueError, KeyError, EOFError, PickleError, ImportError, AttributeError):
        message = MISSING_MODEL

    if model is not None:
        try:
            from catboost_model import load_range_models
        except ImportError:
            pass
        else:
            range_models = load_range_models(artifacts_folder)

    # Собираю подсказки отдельно для каждой марки.
    models_by_brand = {}
    for pair in catalog["pairs"]:
        brand = pair["brand"]
        if brand not in models_by_brand:
            models_by_brand[brand] = []
        models_by_brand[brand].append(pair["model"])

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            models_by_brand=models_by_brand,
            ranges=catalog["ranges"],
            categories=catalog["categories"],
            category_labels=CATEGORY_LABELS,
            message=message,
        )

    @app.post("/predict")
    def predict():
        if model is None:
            return jsonify(message=message), 503

        form = request.get_json(silent=True)
        if not isinstance(form, dict):
            return jsonify(errors={}, message="Передайте данные автомобиля в формате JSON."), 400

        try:
            result = predict_price(form, model, catalog, range_models)
        except FormError as error:
            return jsonify(errors=error.errors), 400
        except RuntimeError as error:
            return jsonify(message=str(error)), 422

        result["photo"] = None
        return jsonify(result)

    return app


app = create_app()


if __name__ == "__main__":
    app.run()
