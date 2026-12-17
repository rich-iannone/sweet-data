# Benchmarks

Two scripts, on the same synthetic trip data (7 columns: integers, strings with nulls,
floats, a datetime), generated once and cached in `--data-dir`:

- `bench_viewer.py` times Sweet on its own: reading windows of rows, counting, statistics,
  sorting, and paging in the headless app.
- `race.py` races Sweet against VisiData, tabiew, and csvlens, each in a real terminal.

```bash
python benchmarks/bench_viewer.py --rows 10_000_000 --data-dir /tmp/sweet-bench
uv run --with pyte python benchmarks/race.py --rows 10_000_000 --data-dir /tmp/sweet-bench
```

## Sweet on its own

10,000,000 rows on an M3 Pro laptop, December 2026, with Polars 2.2.0. The "before"
columns are the same script on the code before the sort order was cached and rows were
loaded ahead (with Polars 2.2.0 too), and October 2026's was Polars 1.32.0.

| Measurement | Parquet (43 MB, lazy) | CSV (578 MB, lazy) | Parquet, before | Parquet, Oct 2026 |
|---|---:|---:|---:|---:|
| First paint (headless app start → first rows rendered) | 94 ms | 158 ms | 98 ms | 177 ms |
| Open (resolve schema) | 1 ms | 3 ms | 0 ms | 1 ms |
| First window (40 rows) | 6 ms | 40 ms | 6 ms | 13 ms |
| Row count | 1 ms | 20 ms | 1 ms | 2 ms |
| Deep scroll window (near the end) | 22 ms | 139 ms | 23 ms | 35 ms |
| Stats for every column (background) | 0.72 s | 1.3 s | 0.69 s | 1.5 s |
| Sorted first window | 30 ms | 140 ms | 29 ms | 0.74 s |
| Sorted middle window (the first deep one) | 59 ms | 225 ms | 8.1 s | |
| Sorted next window | 26 ms | 135 ms | 7.5 s | |
| Sorted last window | 25 ms | 131 ms | 0.92 s | |

In the app at 200×60, from the middle of the data, 30 PageDowns a tenth of a second apart
(about a held key's repeat rate), timed until the new rows are on screen:

| In the app | Parquet | CSV | Parquet, before | CSV, before |
|---|---:|---:|---:|---:|
| Jump to the middle | 17 ms | 95 ms | 28 ms | 95 ms |
| PageDown (median) | 3 ms | 3 ms | 3 ms | 5 ms |
| PageDown (slowest) | 9 ms | 15 ms | 68 ms | 133 ms |
| Sorted: jump to the middle | 62 ms | 238 ms | 7.8 s | 8.0 s |
| Sorted: PageDown (median) | 4 ms | 8 ms | 4 ms | 8 ms |
| Sorted: PageDown (slowest) | 26 ms | 21 ms | 8.0 s | 10.9 s |

A sorted lazy view used to sort again for each new window of 256 rows (a top-k query that
grows with how deep the window is). Now its first few windows still come from top-k, and
the first one deeper sorts just the sort columns, once, and keeps the order (about 4 bytes
a row, so 40 MB for 10M rows); later windows take their rows from it. Once the rows on
screen are loaded, the viewer loads those a page above and two pages below, so even the
slowest PageDown takes under 30 ms.

Timings vary by a few milliseconds from run to run.

## The race

Each tool opens the same file in a pseudo-terminal of 120×40, and the race reads the
screen through a terminal emulator ([pyte](https://github.com/selectel/pyte)), timing:

- **first rows:** from launch until the header and the first rows are on screen
- **last row:** from launch until the last row is on screen, pressing the tool's key for the
  bottom once rows show (and again each half second, for tools still loading)
- **sort:** from the key that sorts by fare, largest first, until the screen is full of the
  largest fare
- **memory:** the most memory the process used (its peak resident set size)

Times count from when the screen output arrives. The file is read once beforehand, so no
tool reads it cold, and each number is the median of 3 runs.

10,000,000 rows, M3 Pro laptop with 36 GB, macOS 26.7, December 2026:

| Parquet (43 MB) | First rows | Last row | Sort | Memory |
|---|---:|---:|---:|---:|
| Sweet (unreleased, after 0.30) | 317 ms | 439 ms | 70 ms | 1.5 GB |
| VisiData 3.5.1 | 394 ms | 2.5 s | 37.3 s | 4.8 GB |
| tabiew 0.16.0 | 694 ms | 698 ms | 514 ms | 2.5 GB |

| CSV (578 MB) | First rows | Last row | Sort | Memory |
|---|---:|---:|---:|---:|
| Sweet (unreleased, after 0.30) | 397 ms | 554 ms | 179 ms | 3.1 GB |
| VisiData 3.5.1 | 429 ms | 16.5 s | 33.3 s | 6.8 GB |
| tabiew 0.16.0 | 1.4 s | 1.4 s | 685 ms | 3.9 GB |
| csvlens 0.15.1 | 289 ms | 1.3 s | 1.0 s | 517 MB |

Things to know when reading it:

- The tools work differently. Sweet scans the file lazily and reads the rows on screen;
  tabiew reads it all, then shows it; VisiData shows rows while it reads the rest. So
  Sweet's sort is the first screen of a top-k query (going deep finds the whole order, as
  above), while tabiew, VisiData, and csvlens sort every row.
- VisiData reads CSV columns as text, so the race types fare as a number (`%`) in the
  same keys as the sort (`]`).
- csvlens reads only CSV. Its sort isn't stable, which the race doesn't check.
- Most of Sweet's memory is the statistics over every column that fill in the headers
  (1.4 GB of the 1.5 GB on Parquet, and 2.6 of the 3.1 GB on CSV, measured alone).

To run it, install the other tools (`brew install visidata tabiew csvlens`; tabiew's
command is `tw`), or point at them with `--visidata`, `--tabiew`, and `--csvlens`. A tool
that isn't found is skipped. `--show` prints the screen when a step fails, `--tools` and
`--formats` pick what races, and `--memory-cap` (12 GB by default) stops a tool that uses
more.

## Known gaps

- Deep windows of a large CSV are a full scan up to the window (about 140 ms at the end of
  578 MB). A row-offset index would make them cheaper; loading ahead hides most of it
  when paging, so it waits.
- The background statistics are most of Sweet's peak memory on big files.
