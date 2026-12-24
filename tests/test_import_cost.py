import json

import pytest

from car_price_ml.import_cost import calculate_import, load_exchange_rate


def test_import_calculates_with_unrounded_price_and_converts_range(rate_file):
    result = calculate_import({
        "price_usd": "100.49",
        "other_costs_rub": "0.40",
        "price_range": {"lower_usd": 80, "upper_usd": 120},
    }, load_exchange_rate(rate_file))

    assert result["price_rub"] == 251
    assert result["recycling_fee_rub"] == 50_000
    assert result["other_costs_rub"] == 0
    assert result["total_rub"] == 50_252
    assert result["price_range"] == {"lower_rub": 50_200, "upper_rub": 50_300}
    assert result["has_other_costs"] is True


@pytest.mark.parametrize(("extra", "has_extra"), [(None, False), ("", False), (0, True)])
def test_import_distinguishes_blank_expenses_from_explicit_zero(rate_file, extra, has_extra):
    result = calculate_import({
        "price_usd": 100, "other_costs_rub": extra,
    }, load_exchange_rate(rate_file))

    assert result["has_other_costs"] is has_extra
    assert result["total_rub"] == 50_250
    assert "price_range" not in result


@pytest.mark.parametrize("usd_rub", [0, -1, "NaN"])
def test_rate_requires_a_positive_finite_value(rate_file, usd_rub):
    config = json.loads(rate_file.read_text(encoding="utf-8"))
    config["usd_rub"] = usd_rub
    rate_file.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError):
        load_exchange_rate(rate_file)
