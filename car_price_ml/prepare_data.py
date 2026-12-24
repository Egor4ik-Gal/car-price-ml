"""Проверка и подготовка выгрузки Cars.com."""
import argparse
import hashlib
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

logger = logging.getLogger(__name__)
ROOT = Path.cwd()
RAW = ROOT / "data/raw/cars.parquet"
PROCESSED = ROOT / "data/processed/market.parquet"
EXTRAS = ["fuel", "transmission", "color", "drivetrain", "body_type"]


def prepare_data(source=RAW, destination=PROCESSED):
    if source.resolve() == destination.resolve():
        raise ValueError("Исходный файл и результат должны иметь разные пути.")
    logger.info("Подготовка данных из %s", source)
    with source.open("rb") as stream:
        print("SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        temp = Path(work) / "market.parquet"
        with duckdb.connect(config={"threads": 6, "memory_limit": "4GB"}) as db:
            clean_market(db, source, temp)
        temp.replace(destination)
    logger.info("Данные сохранены в %s", destination)


def clean_market(db, source, temp):
    db.read_parquet(str(source)).create_view("raw")
    print(db.sql("""
        SELECT stock_type, count(*) AS listings, count(DISTINCT vin) AS vins,
               min(first_seen_at) AS first_seen, max(first_seen_at) AS last_seen
        FROM raw GROUP BY stock_type ORDER BY stock_type
    """).df().to_string(index=False))
    # Оставляем цену объявления. MSRP может отличаться от неё.
    db.execute(r"""
        CREATE TEMP TABLE eligible AS
        SELECT upper(trim(vin)) AS vehicle, id, last_checked_at,
               trim(make) AS brand, trim(model) AS family,
               regexp_replace(trim(concat_ws(' ', trim(model), trim("trim"))),
                              '\s+', ' ', 'g') AS model,
               year, round(mileage_miles * 1.609344)::INTEGER AS mileage_km, price_usd,
               lower(trim(fuel)) AS fuel, lower(trim(transmission)) AS transmission,
               lower(trim(exterior_color)) AS color, lower(trim(drivetrain)) AS drivetrain,
               lower(trim(body_type)) AS body_type
        FROM raw
        WHERE stock_type = 'Used' AND price_usd BETWEEN 1000 AND 2000000
          AND mileage_miles BETWEEN 1 AND 500000 AND year BETWEEN 1900 AND 2027
          AND length(trim(make)) > 0 AND length(trim(model)) > 0
          AND regexp_full_match(upper(trim(vin)), '[A-HJ-NPR-Z0-9]{17}');

        CREATE TEMP TABLE cars AS
        SELECT * FROM eligible
        QUALIFY row_number() OVER (
            PARTITION BY vehicle ORDER BY last_checked_at DESC NULLS LAST, id
        ) = 1
    """)
    n = db.sql("SELECT count(*) FROM eligible").fetchall()[0][0]
    if not n:
        raise ValueError("После фильтрации не осталось объявлений.")
    # Выбираем одно написание для вариантов, отличающихся регистром.
    # Сортировка по VIN делает разбиение независимым от порядка в файле.
    clean = db.sql("""
        WITH names AS (
            SELECT lower(brand) AS b, lower(model) AS m,
                   mode(model ORDER BY model) AS model, mode(family ORDER BY family) AS family
            FROM cars GROUP BY 1, 2
        ), makes AS (
            SELECT lower(brand) AS b, mode(brand ORDER BY brand) AS brand
            FROM cars GROUP BY 1
        )
        SELECT makes.brand, names.model, names.family, year, mileage_km, price_usd,
               coalesce(fuel, '') AS fuel, coalesce(transmission, '') AS transmission,
               coalesce(color, '') AS color, coalesce(drivetrain, '') AS drivetrain,
               coalesce(body_type, '') AS body_type
        FROM cars JOIN names ON lower(cars.brand)=names.b AND lower(cars.model)=names.m
                  JOIN makes ON names.b=makes.b
        ORDER BY vehicle
    """)
    clean.write_parquet(str(temp), compression="zstd")
    db.read_parquet(str(temp)).create_view("market")
    total = db.sql("SELECT count(*) FROM market").fetchall()[0][0]
    logger.info("После фильтров %d, повторов VIN %d, сохранено %d", n, n-total, total)
    print(db.sql("""
        SELECT count(DISTINCT brand) AS brands, count(*) AS pairs,
               count_if(n=1) AS singletons FROM
              (SELECT brand, model, count(*) n FROM market GROUP BY 1, 2)
    """).df().to_string(index=False))
    print(db.sql("""
        SELECT brand, count(*) n, median(price_usd) median_usd
        FROM market GROUP BY brand ORDER BY n DESC LIMIT 15
    """).df().to_string(index=False))


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=PROCESSED)
    args = parser.parse_args()
    try:
        prepare_data(args.input, args.output)
    except (OSError, ValueError, duckdb.Error) as exc:
        parser.exit(1, f"Не удалось подготовить данные. {exc}\n")



if __name__ == "__main__":
    main()
