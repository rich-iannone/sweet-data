"""Files for demos/bundle-saves.yml: `FILES` maps a file name to a function that writes it."""

import json
import zipfile
from io import BytesIO
from pathlib import Path

import polars as pl

W50 = pl.DataFrame(
    {
        "order_id": [5001, 5002, 5003, 5004, 5005, 5006],
        "customer": ["Ann", "Bo", "Cy", "Di", "Ed", "Flo"],
        "amount": [120.0, 85.5, 42.0, 310.25, 18.0, 99.9],
    }
)


def orders_w50(path: Path) -> None:
    """Last week's orders."""
    W50.write_csv(path)


def orders_w51(path: Path) -> None:
    """This week's, exported as NDJSON with a `meta` object that's empty in every row (Polars
    reads it as a struct with no fields, which Parquet can't store)."""
    rows = [
        {"order_id": 5101 + n, "customer": name, "amount": amount, "meta": {}}
        for n, (name, amount) in enumerate([("Gus", 64.0), ("Hal", 12.5), ("Ivy", 230.0)])
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def handoff(path: Path) -> None:
    """A bundle a failed save left behind before saves were atomic: its manifest lists
    orders and receipts, but the save stopped before receipts' data was written."""
    receipts = pl.DataFrame(
        {"receipt_id": [1, 2, 3, 4], "order_id": [5001, 5002, 5004, 5006], "paid": [1, 1, 0, 1]}
    )
    sheets = [
        {
            "name": name,
            "shape": list(df.shape),
            "schema": {col: str(dtype) for col, dtype in df.schema.items()},
            "n_transforms": 0,
        }
        for name, df in [("orders", W50), ("receipts", receipts)]
    ]
    manifest = {
        "bundle_version": 1,
        "created_at": "2026-12-18T16:40:00+00:00",
        "description": "Orders and receipts for the audit",
        "current_sheet": "orders",
        "source_file": None,
        "sheets": sheets,
    }
    buf = BytesIO()
    W50.write_parquet(buf)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
        archive.writestr("transforms.json", json.dumps({"orders": [], "receipts": []}))
        archive.writestr("journal.json", "[]")
        archive.writestr("data/orders.parquet", buf.getvalue())


FILES = {
    "orders_w50.csv": orders_w50,
    "orders_w51.ndjson": orders_w51,
    "handoff.sweet": handoff,
}
