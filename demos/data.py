"""Tables for demo scripts: `FILES` maps a file name to a function that writes it."""

from datetime import date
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


FILES = {"orders.parquet": orders, "readings.parquet": readings}
