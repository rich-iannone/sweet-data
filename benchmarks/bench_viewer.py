"""Benchmark the viewer's responsiveness on large data.

Generates synthetic datasets (cached in --data-dir), then measures:

- open + first paint: time until the headless viewer has rendered its first rows
- row count:          time to count all rows
- stats:              time to compute header statistics for every column
- deep scroll:        time to fetch a window near the end of the data
- sorted windows:     time to fetch the first, a middle, and the last window of a sorted view
- page down:          in the app at 200×60, time from PageDown until the new rows show,
                      from the middle of the data (unsorted and sorted)

`race.py` times the same file in Sweet and other terminal viewers.

Usage:
    python benchmarks/bench_viewer.py --rows 10_000_000 --data-dir /tmp/sweet-bench
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import statistics
import time
from pathlib import Path

import polars as pl


def make_data(rows: int, data_dir: Path) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    parquet = data_dir / f"trips_{rows}.parquet"
    csv = data_dir / f"trips_{rows}.csv"
    if not parquet.exists():
        lf = pl.LazyFrame({"trip_id": pl.int_range(0, rows, eager=True)}).with_columns(
            vendor=pl.when(pl.col("trip_id") % 4 == 0)
            .then(pl.lit("CMT"))
            .when(pl.col("trip_id") % 4 == 1)
            .then(pl.lit("VTS"))
            .when(pl.col("trip_id") % 4 == 2)
            .then(pl.lit("DDS"))
            .otherwise(None),
            fare=((pl.col("trip_id") * 7919 % 10_000) / 100.0 - 3).round(2),
            passengers=(pl.col("trip_id") * 31 % 6 + 1).cast(pl.Int8),
            pickup=pl.lit(dt.datetime(2025, 1, 1))
            + pl.duration(seconds=pl.col("trip_id") * 37 % 31_536_000),
            distance=((pl.col("trip_id") * 104_729 % 5_000) / 250.0).round(3),
            note=pl.when(pl.col("trip_id") % 5 == 0)
            .then(pl.lit("late pickup, customer waited"))
            .when(pl.col("trip_id") % 7 == 0)
            .then(None)
            .otherwise(pl.lit("ok")),
        )
        lf.sink_parquet(parquet)
    if not csv.exists():
        pl.scan_parquet(parquet).sink_csv(csv)
    return {"parquet": parquet, "csv": csv}


def timed(fn) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn()
    return time.perf_counter() - start, result


async def first_paint(path: Path) -> float:
    """Seconds from app start until the first data rows are rendered."""
    from sweet.ui.viewer import ViewerApp
    from sweet.ui.viewer.data_view import HEADER_LINES

    start = time.perf_counter()
    app = ViewerApp([str(path)])
    async with app.run_test(size=(140, 40)) as pilot:
        while True:
            grid = app.grid
            if app.view is not None and grid.render_line(HEADER_LINES).text.strip().split()[1:]:
                row = grid.current_row()
                if row is not None:
                    elapsed = time.perf_counter() - start
                    break
            await pilot.pause(0.005)
            if time.perf_counter() - start > 120:
                raise TimeoutError("first paint took over 120s")
    return elapsed


async def page_downs(
    path: Path, *, sort: bool, pages: int = 30, gap: float = 0.1
) -> tuple[float, list[float]]:
    """In the app at 200×60: seconds to jump to the middle of the data, then for each of
    `pages` PageDowns, `gap` seconds apart (about a held key's repeat rate), until the
    new rows are on screen. `sort` sorts by fare first."""
    from textual import events

    from sweet.ui.viewer import ViewerApp
    from sweet.ui.viewer.data_view import HEADER_LINES

    app = ViewerApp([str(path)])
    async with app.run_test(size=(200, 60)) as pilot:

        async def shown(moved_from: int | None = None) -> None:
            """Wait until the rows on screen are loaded (once it scrolls from `moved_from`)."""
            start = time.perf_counter()
            while time.perf_counter() - start < 120:
                grid, view = app.grid, app.view
                top = int(grid.scroll_y)
                if view is not None and grid.current_row() is not None and top != moved_from:
                    bottom = top + grid._viewport.height - HEADER_LINES - 1
                    if view.row(top) is not None and view.row(bottom) is not None:
                        return
                await asyncio.sleep(0.001)
            raise TimeoutError("rows took over 120s to show")

        await shown()
        if sort:
            app.grid.move_cursor(column=2)
            await pilot.press("S")
            await shown()
        app.grid.count_rows()
        await app.workers.wait_for_complete()  # (Header statistics, which compete for CPU)
        start = time.perf_counter()
        app.grid.move_cursor(row=app.view.row_count() // 2)
        await shown()
        jump = time.perf_counter() - start
        times = []
        for _ in range(pages):
            await asyncio.sleep(gap)
            top = int(app.grid.scroll_y)
            start = time.perf_counter()
            # (Straight to the app, as Pilot.press also waits for the app to be idle)
            app._driver.send_message(events.Key("pagedown", None))
            await shown(moved_from=top)
            times.append(time.perf_counter() - start)
    return jump, times


def bench(path: Path) -> dict[str, float]:
    from sweet import Workspace
    from sweet.core.view import TableView

    results: dict[str, float] = {}
    results["first paint (app)"] = asyncio.run(first_paint(path))

    ws = Workspace()
    results["open"], _ = timed(lambda: ws.read(path))
    view = TableView(ws, ws.current_sheet_name)
    results["first window"], _ = timed(lambda: view.fetch(0, 40))
    results["row count"], rows = timed(view.row_count)
    results["deep scroll window"], _ = timed(lambda: view.fetch(max(rows - 1000, 0), 40))
    results["stats (all columns)"], _ = timed(view.stats)
    view.set_sort([("fare", True)])
    results["sorted first window"], _ = timed(lambda: view.fetch(0, 40))
    middle = rows // 2
    # (The first deep window finds the sort order; later ones reuse it)
    results["sorted middle window"], _ = timed(lambda: view.fetch(middle, 40))
    results["sorted next window"], _ = timed(lambda: view.fetch(middle + 256, 40))
    results["sorted last window"], _ = timed(lambda: view.fetch(max(rows - 40, 0), 40))

    for sort in (False, True):
        label = "sorted, " if sort else ""
        jump, times = asyncio.run(page_downs(path, sort=sort))
        results[f"app: {label}jump to middle"] = jump
        results[f"app: {label}page down (median)"] = statistics.median(times)
        results[f"app: {label}page down (slowest)"] = max(times)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=lambda s: int(s.replace("_", "")), default=10_000_000)
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/sweet-bench"))
    parser.add_argument("--formats", default="parquet,csv")
    args = parser.parse_args()

    files = make_data(args.rows, args.data_dir)
    print(f"{args.rows:,} rows · polars {pl.__version__}\n")
    for fmt in args.formats.split(","):
        path = files[fmt]
        size = path.stat().st_size / 2**20
        print(f"{fmt} ({size:,.0f} MB)")
        for name, seconds in bench(path).items():
            print(f"  {name:<34} {seconds * 1000:>9,.0f} ms")
        print()


if __name__ == "__main__":
    main()
