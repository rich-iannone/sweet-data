"""Tables for the README's scenes: `FILES` maps a file name to a function that writes it.

They're made up but behave like real data: taxi trips with skewed distances and fares, a
spreadsheet export that needs tidying, and a sample of trips with refunds in it.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl


def _uniform(seed: int) -> pl.Expr:
    """A repeatable uniform number in [0, 1) for each row of `i`."""
    return (pl.col("i").hash(seed) % 1_000_003) / 1_000_003


def _trips(n: int) -> pl.LazyFrame:
    u = [_uniform(seed) for seed in (1, 2, 3, 10, 5, 6, 7, 8)]  # 10: the first trip's in Brooklyn
    normal = (-2 * (u[0] + 1e-9).log()).sqrt() * (6.283185307 * u[1]).cos()
    year = 365 * 24 * 3600
    base = 3.0 + 2.6 * pl.col("distance")
    borough = pl.when(u[3] < 0.55).then(pl.lit("Manhattan"))
    for share, name in [(0.73, "Brooklyn"), (0.88, "Queens"), (0.94, "Bronx")]:
        borough = borough.when(u[3] < share).then(pl.lit(name))
    borough = borough.when(u[3] < 0.955).then(pl.lit("Staten Island"))
    passengers = pl.when(u[4] < 0.7).then(1)
    for share, count in [(0.85, 2), (0.9, 3), (0.93, 4), (0.97, 5)]:
        passengers = passengers.when(u[4] < share).then(count)
    return (
        pl.LazyFrame({"i": pl.int_range(0, n, eager=True)})
        .with_columns(distance=(0.25 + (0.35 + 0.6 * normal).exp()).round(2))
        .select(
            trip_id=pl.col("i") + 1,
            pickup=pl.lit(datetime(2026, 1, 1))
            + pl.duration(seconds=pl.col("i") * year // n + (u[2] * 600).cast(pl.Int64)),
            borough=borough,
            passengers=passengers.otherwise(6).cast(pl.Int8),
            distance=pl.col("distance"),
            fare=(base + 1.5 * u[5]).round(2),
            tip=pl.when(u[6] < 0.3).then(0.0).otherwise(base * (0.1 + 0.2 * u[7])).round(2),
            payment=pl.when(u[6] < 0.25)
            .then(pl.lit("cash"))
            .when(u[6] < 0.3)
            .then(pl.lit("app"))
            .otherwise(pl.lit("card")),
        )
    )


def trips(path: Path) -> None:
    """Ten million taxi trips over 2026 (about 110 MB of Parquet)."""
    _trips(10_000_000).sink_parquet(path)


def fares(path: Path) -> None:
    """5,000 trips in which six refunds (all on the first screen) were recorded as negative
    fares."""
    df = _trips(5_000).drop("pickup", "passengers").collect()
    fare = df["fare"].to_list()
    tip = df["tip"].to_list()
    for i in REFUNDS:
        fare[i], tip[i] = -fare[i], 0.0
    df.with_columns(fare=pl.Series(fare), tip=pl.Series(tip)).write_parquet(path)


#: The rows of `fares` with a refund
REFUNDS = [2, 5, 8, 12, 15, 17]


def signups(path: Path) -> None:
    """Sign-ups as a spreadsheet exports them: dates as text, each team named on its first
    row only, and two rows pasted twice."""
    teams = ["Atlas", "Beacon", "Cobalt", "Delta", "Ember"]
    names = ["ana", "ben", "chloe", "dev", "eli", "fay", "gus", "hana", "ivan", "jo"]
    rows = [
        {
            "signup_id": 101 + i,
            "team": teams[i // 6] if i % 6 == 0 else None,
            "email": f"{names[i % 10]}@{teams[i // 6].lower()}.io",
            "joined": (date(2026, 3, 2) + timedelta(days=i * 3)).isoformat(),
            "seats": i * 7 % 20 + 1,
            "plan": ["team", "pro", "team", "free", "pro"][i % 5],
        }
        for i in range(30)
    ]
    rows[4:4] = [rows[3]]
    rows[13:13] = [rows[12]]
    pl.DataFrame(rows).write_parquet(path)


FILES = {
    "trips.parquet": trips,
    "fares.parquet": fares,
    "signups.parquet": signups,
}
