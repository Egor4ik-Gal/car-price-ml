QUESTION_FIELDS = ("year", "mileage_km")
QUESTION_LABELS = {"year": "Год", "mileage_km": "Пробег"}
QUESTION_GAINS_FILE = "question-gains.json"
MIN_GROUP_SIZE = 30


def price_segment(price):
    if price < 20_000:
        return "under_20000"
    if price < 50_000:
        return "under_50000"
    return "from_50000"


def scenario_key(missing_fields):
    # Порядок полей одинаковый при обучении и при выборе вопроса.
    fields = []
    for field in QUESTION_FIELDS:
        if field in missing_fields:
            fields.append(field)
    return "+".join(fields)


def choose_question(missing_fields, price, gains):
    scenario = gains.get(scenario_key(missing_fields), {})
    overall = scenario.get("all", {})
    group = scenario.get(price_segment(price), {})
    best_field = None
    best_gain = float("-inf")
    for field in QUESTION_FIELDS:
        if field not in missing_fields:
            continue
        score = group.get(field)
        if score is None or score["count"] < MIN_GROUP_SIZE:
            score = overall.get(field)
        if score is not None and score["gain_usd"] > best_gain:
            best_field = field
            best_gain = score["gain_usd"]
    return best_field
