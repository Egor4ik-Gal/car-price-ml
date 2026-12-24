import json
from datetime import date
from decimal import Decimal, DecimalException, ROUND_HALF_UP
from pathlib import Path


FX_CONFIG = Path(__file__).resolve().parent / "config" / "fx.json"


def read_amount(value, message, allow_zero=False):
    try:
        amount = Decimal(str(value).strip())
    except DecimalException as error:
        raise ValueError(message) from error
    if not amount.is_finite() or amount < 0 or (not allow_zero and amount == 0):
        raise ValueError(message)
    return amount


def load_exchange_rate(path=FX_CONFIG):
    with Path(path).open(encoding="utf-8") as file:
        config = json.load(file)
    usd_rub = read_amount(config["usd_rub"], "Курс должен быть положительным числом.")
    fee = read_amount(config["recycling_fee_rub"], "Утильсбор должен быть неотрицательным.", allow_zero=True)
    rate_date = date.fromisoformat(config["rate_date"])
    source_url = config["source_url"]
    if not isinstance(source_url, str) or not source_url.startswith("https://www.cbr.ru/"):
        raise ValueError("Укажите ссылку на курс Банка России.")
    return {
        "usd_rub": str(usd_rub),
        "rate_date": rate_date.isoformat(),
        "source_url": source_url,
        "recycling_fee_rub": str(fee),
    }


def calculate_import(form, rate):
    price = read_amount(form.get("price_usd"), "Цена в долларах должна быть больше нуля.")
    fee = Decimal(rate["recycling_fee_rub"])
    extra_value = form.get("other_costs_rub")
    has_extra = extra_value is not None and str(extra_value).strip() != ""
    extra = Decimal(0)
    if has_extra:
        extra = read_amount(extra_value, "Дополнительные расходы должны быть неотрицательными.", allow_zero=True)

    price_range = form.get("price_range")
    if price_range is not None:
        message = "Укажите корректный диапазон цены в долларах."
        if not isinstance(price_range, dict):
            raise ValueError(message)
        lower = read_amount(price_range.get("lower_usd"), message, allow_zero=True)
        upper = read_amount(price_range.get("upper_usd"), message, allow_zero=True)
        if lower > upper:
            raise ValueError(message)

    try:
        # Сначала складываю суммы, затем округляю до рублей для карточки.
        usd_rub = Decimal(rate["usd_rub"])
        converted = price * usd_rub
        costs = fee + extra
        amounts = {
            "price_rub": converted,
            "recycling_fee_rub": fee,
            "other_costs_rub": extra,
            "total_rub": converted + costs,
        }
        for field, amount in amounts.items():
            amounts[field] = int(amount.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        if price_range is not None:
            amounts["price_range"] = {
                "lower_rub": int((lower * usd_rub + costs).quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
                "upper_rub": int((upper * usd_rub + costs).quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
            }
    except DecimalException as error:
        raise ValueError("Сумма слишком большая для расчёта.") from error
    return {**rate, **amounts, "has_other_costs": has_extra}
