import argparse
import csv
import math
from collections import Counter
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RAW_CSV = ROOT / "data" / "raw" / "used_cars.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "cars.csv"
KM_PER_MILE = 1.609344
UNKNOWN = "не указано"
MISSING = {"", "-", "–", "—", "�", "n/a", "null", "nan", "unknown", "not supported"}

FIELDS = (
    "brand", "model", "year", "mileage_km", "transmission",
    "fuel", "color", "accident", "price_usd",
)
CATEGORIES = ("transmission", "fuel", "color", "accident")
INVALID_FIELDS = ("brand", "model", "year", "mileage_km", "price_usd")
FUEL_TYPES = {
    "gasoline": "бензин",
    "diesel": "дизель",
    "hybrid": "гибрид",
    "plug-in hybrid": "подключаемый гибрид",
    "electric": "электро",
    "e85 flex fuel": "flex fuel (E85)",
}
ACCIDENT_STATUSES = {
    "at least 1 accident or damage reported": "есть сведения о ДТП или повреждении",
    "none reported": "нет сведений о ДТП или повреждении",
}
COLOR_WORDS = {
    "чёрный": ("black", "ebony"),
    "белый": ("white", "ivory"),
    "серый": ("gray", "grey", "graphite", "granite", "satin steel"),
    "серебристый": ("silver",),
    "синий": ("blue", "blu", "moonlight cloud"),
    "красный": ("red", "burgundy", "maroon"),
    "зелёный": ("green",),
    "коричневый": ("brown", "bronze", "copper"),
    "бежевый": ("beige", "cream", "tan"),
    "золотой": ("gold",),
    "оранжевый": ("orange",),
    "жёлтый": ("yellow",),
    "фиолетовый": ("purple", "violet"),
}


def is_missing(value):
    return value.strip().casefold() in MISSING


def number(value):
    text = "".join(value.replace(",", "").split())
    digits = text
    if text.startswith(("+", "-")):
        digits = text[1:]

    parts = digits.split(".")
    if len(parts) > 2:
        return math.nan
    for part in parts:
        if not part.isascii() or not part.isdigit():
            return math.nan
    return float(text)


def split_words(value):
    text = ""
    for character in value:
        if character.isalnum() or character == "_":
            text += character
        else:
            text += " "
    return text.split()


def transmission_group(value):
    if is_missing(value):
        return UNKNOWN
    value = value.casefold()
    value = value.replace("a/t", "at").replace("m/t", "mt")
    words = split_words(value.replace("auto-shift", "auto_shift"))
    if "cvt" in words or "variable" in words:
        return "вариатор"
    if "dct" in words or "pdk" in words or "auto_shift" in words:
        return "робот"
    if "dual-clutch" in value or "dual clutch" in value:
        return "робот"
    if "at" in words or "automatic" in words or "auto" in words:
        return "автомат"
    if "dual shift mode" in value:
        return "автомат"
    if "mt" in words or "manual" in words:
        return "механика"
    return "другая"


def color_group(value):
    if is_missing(value):
        return UNKNOWN
    words = split_words(value.casefold())
    # Пробелы помогают искать целые слова, например "red" отдельно от "infrared".
    text = " " + " ".join(words) + " "
    for color, names in COLOR_WORDS.items():
        for name in names:
            if " " + name + " " in text:
                return color
    return "другой"


def clean_row(row, mileage_column, last_year):
    price = number(row["price"].strip().removeprefix("$"))
    year = number(row["model_year"])
    miles = row[mileage_column].strip().lower()
    for unit in ("mi.", "miles", "mi"):
        if miles.endswith(unit):
            miles = miles.removesuffix(unit)
            break
    # Перевожу мили в километры для формы.
    mileage_km = number(miles) * KM_PER_MILE
    reasons = []
    if is_missing(row["brand"]):
        reasons.append("brand")
    if is_missing(row["model"]):
        reasons.append("model")
    if not year.is_integer() or not 1900 <= year <= last_year:
        reasons.append("year")
    if not math.isfinite(mileage_km) or mileage_km < 0:
        reasons.append("mileage_km")
    if not math.isfinite(price) or price <= 0:
        reasons.append("price_usd")
    if reasons:
        return None, reasons

    fuel = row["fuel_type"].strip().casefold()
    if is_missing(fuel):
        fuel = UNKNOWN
    else:
        fuel = FUEL_TYPES.get(fuel, "другое")
    return {
        "brand": row["brand"].strip(),
        "model": row["model"].strip(),
        "year": int(year),
        "mileage_km": round(mileage_km, 6),
        "transmission": transmission_group(row["transmission"]),
        "fuel": fuel,
        "color": color_group(row["ext_col"]),
        "accident": ACCIDENT_STATUSES.get(row["accident"].strip().casefold(), UNKNOWN),
        "price_usd": price,
    }, []


def read_source(source, last_year):
    cleaned = []
    missing = Counter()
    invalid = Counter()
    stats = Counter()
    seen_rows = set()
    seen_ids = set()

    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        columns = reader.fieldnames or []
        mileage_column = "milage"
        if mileage_column not in columns:
            mileage_column = "mileage"
        required = {
            "brand", "model", "model_year", mileage_column, "fuel_type",
            "transmission", "ext_col", "accident", "price",
        }
        missing_columns = required.difference(columns)
        if missing_columns:
            names = ", ".join(sorted(missing_columns))
            raise ValueError(f"В исходном CSV нет столбцов: {names}")
        id_columns = {}
        for column in columns:
            name = column.strip().casefold()
            if name in ("vin", "listing_id", "id"):
                id_columns[name] = column

        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Некорректное число полей в строке {reader.line_num}")
            stats["source"] += 1
            for field in columns:
                if is_missing(row[field]):
                    missing[field] += 1
            key = tuple(row.values())
            if key in seen_rows:
                stats["exact_duplicates"] += 1
                continue
            seen_rows.add(key)

            result, reasons = clean_row(row, mileage_column, last_year)
            if reasons:
                stats["invalid_rows"] += 1
                invalid.update(reasons)
                continue

            ids = []
            duplicate_id = False
            for name, column in id_columns.items():
                value = row[column].strip().casefold()
                if is_missing(value):
                    continue
                id_kind = "listing"
                if name == "vin":
                    id_kind = "vin"
                row_id = (id_kind, value)
                if row_id in seen_ids:
                    duplicate_id = True
                    break
                ids.append(row_id)
            if duplicate_id:
                stats["duplicate_ids"] += 1
                continue
            seen_ids.update(ids)
            cleaned.append(result)

    return cleaned, columns, missing, invalid, stats


def prepare_data(source, destination, preparation_date):
    if source.resolve() == destination.resolve():
        raise ValueError("Исходный и выходной CSV должны находиться по разным путям")
    last_year = preparation_date.year + 1
    rows, columns, missing, invalid, stats = read_source(source, last_year)
    if not rows:
        raise ValueError("После очистки не осталось ни одной строки")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    brands = set()
    pairs = Counter()
    for row in rows:
        brands.add(row["brand"])
        pair = (row["brand"], row["model"])
        pairs[pair] += 1
    single_pairs = list(pairs.values()).count(1)
    print(f"Допустимые модельные годы: 1900–{last_year}")
    print(f"Исходных строк: {stats['source']}; сохранено: {len(rows)}")
    print(f"Точные дубликаты: {stats['exact_duplicates']}; "
          f"дубликаты по VIN или ID: {stats['duplicate_ids']}; "
          f"строки с неверными полями: {stats['invalid_rows']}")
    print("Причины исключения (одна строка может учитываться несколько раз):")
    print(", ".join(f"{field}: {invalid[field]}" for field in INVALID_FIELDS))
    print("Пропуски до очистки:")
    print(", ".join(f"{field}: {missing[field]}" for field in columns))
    print(f"Марок: {len(brands)}; пар марка–модель: {len(pairs)}; "
          f"пар с одной строкой: {single_pairs}")
    print("Частоты категорий после очистки:")
    for field in CATEGORIES:
        counts = Counter(row[field] for row in rows)
        print(f"{field}: " + ", ".join(f"{value} — {n}" for value, n in counts.most_common()))
    print(f"Результат: {destination}")


def main():
    parser = argparse.ArgumentParser(description="Подготовить CSV объявлений для обучения.")
    parser.add_argument("--input", type=Path, default=RAW_CSV)
    parser.add_argument("--output", type=Path, default=PROCESSED_CSV)
    parser.add_argument("--date", type=date.fromisoformat, default=date.today(),
                        help="Дата для проверки верхней границы модельного года (ГГГГ-ММ-ДД).")
    args = parser.parse_args()
    try:
        prepare_data(args.input, args.output, args.date)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Ошибка подготовки данных: {error}\n")


if __name__ == "__main__":
    main()
