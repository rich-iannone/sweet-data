"""Tables for demo scripts: `FILES` maps a file name to a function that writes it."""

from datetime import date, timedelta
from pathlib import Path

import polars as pl


def orders(path: Path, n: int = 200) -> None:
    """A small, fixed table with mixed types, nulls, and long text (as in the snapshot tests)."""
    i = pl.int_range(0, n, eager=True)
    region = (
        pl.when(i % 4 == 0)
        .then(pl.lit("North"))
        .when(i % 4 == 1)
        .then(pl.lit("South"))
        .when(i % 4 == 2)
        .then(pl.lit("East"))
        .otherwise(None)
    )
    note = (
        pl.when(i % 5 == 0)
        .then(pl.lit("Left at the side door; customer asked us to call ahead next time"))
        .otherwise(None)
    )
    pl.DataFrame({"order_id": i}).with_columns(
        customer=pl.format("Customer {}", i % 37),
        region=region,
        amount=(i * 7919 % 10_000) / 7.0,
        quantity=(i * 31 % 12) + 1,
        shipped=i % 3 != 0,
        ordered=pl.lit(date(2026, 1, 1)) + pl.duration(days=i % 90),
        note=note,
    ).write_parquet(path)


def readings(path: Path) -> None:
    """1,000 sensor readings with a distinct id each (the distinct estimate overshoots)."""
    i = pl.int_range(0, 1000, eager=True)
    pl.DataFrame({"reading_id": i}).with_columns(
        sensor=pl.format("S-{}", i % 12),
        celsius=(i * 37 % 400) / 16.0 - 5,
        ratio=(i * 7 % 1000) / 999.0,
        volts=(i * 13 % 50) / 4.0 + 220,
    ).write_parquet(path)


def signups(path: Path) -> None:
    """Sign-ups as a spreadsheet exports them: dates and seat counts as text, each team
    named on its first row only, and two rows pasted twice."""
    teams = ["Atlas", "Beacon", "Cobalt", "Delta", "Ember"]
    names = ["ana", "ben", "chloe", "dev", "eli", "fay", "gus", "hana", "ivan", "jo"]
    rows = [
        {
            "signup_id": 101 + i,
            "team": teams[i // 6] if i % 6 == 0 else None,
            "email": f"{names[i % 10]}@{teams[i // 6].lower()}.io",
            "joined": (date(2026, 3, 2) + timedelta(days=i * 3)).isoformat(),
            "seats": "n/a" if i == 7 else str(i * 7 % 20 + 1),
            "referrer": ["search", None, "friend", None, "ad"][i % 5],
        }
        for i in range(30)
    ]
    rows[12:12] = [rows[11]]
    rows[21:21] = [rows[20]]
    pl.DataFrame(rows).write_parquet(path)


def cities(path: Path) -> None:
    """Five cities, two with no country."""
    pl.DataFrame(
        {
            "city": ["Buenos Aires", "Córdoba", "Rosario", "Santiago", "Valparaíso"],
            "country": ["Argentina", None, None, "Chile", "Chile"],
            "population": [3_120_612, 1_329_604, 1_193_605, 6_903_479, 296_655],
            "area_km2": [203.0, 576.0, 178.7, 641.4, 401.6],
        }
    ).write_parquet(path)


FILES = {
    "orders.parquet": orders,
    "readings.parquet": readings,
    "signups.parquet": signups,
    "cities.parquet": cities,
}
