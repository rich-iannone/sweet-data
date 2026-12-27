"""Tables for demo scripts: `FILES` maps a file name to a function that writes it."""

import importlib.util
import random
import shutil
import sqlite3
from datetime import date, timedelta
from importlib.metadata import version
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


def signups_lesson(path: Path) -> None:
    """A lesson on tidying the sign-ups (`signups`, beside it): its steps, with notes."""
    path.write_text(
        "name: tidy-signups\n"
        "source:\n"
        "  path: signups.parquet\n"
        "steps:\n"
        "  - do: dedupe\n"
        "    note: Two rows were pasted twice.\n"
        "  - do: fill team down\n"
        "    note: The spreadsheet names each team on its first row only.\n"
        '  - do: "cast joined: Date"\n'
        "    note: The dates came in as text.\n"
        '  - do: "cast seats: Int64 or null"\n'
        "    note: One sign-up's seats say n/a, so it has none.\n"
        "  - do: fill referrer with 'unknown'\n"
    )


def signups_checks(path: Path) -> None:
    """Data quality rules for `signups`: the sign-ups pasted twice break the first, and the
    teams named on their first row only, the last."""
    path.write_text(
        "rules:\n"
        "  - name: signup ids are unique\n"
        "    column: signup_id\n"
        "    check: unique\n"
        "  - name: every sign-up has an email\n"
        "    column: email\n"
        "    check: not_null\n"
        "  - name: every sign-up has seats\n"
        "    column: seats\n"
        "    check: not_null\n"
        "  - name: every sign-up has a team\n"
        "    column: team\n"
        "    check: not_null\n"
        "    severity: warning\n"
    )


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


def invoice(path: Path) -> None:
    """Invoice lines as a spreadsheet exports them: money, percentages, and weights as
    text, with a refund in accounting parentheses."""
    pl.DataFrame(
        {
            "item": ["Teapot", "Mug", "Kettle", "Tea tin", "Strainer", "Tray", "Cozy", "Urn"],
            "amount": [
                "$1,234.50",
                "$9.50",
                "$59.00",
                "($14.25)",
                "$6.75",
                "$2,016.00",
                "$18.40",
                "$3,450.00",
            ],
            "discount": ["15%", "0%", "10%", "0%", "5%", "20%", "0%", "12%"],
            "weight": ["1,250 g", "310 g", "980 g", "120 g", "45 g", "2,400 g", "90 g", "6,800 g"],
        }
    ).write_csv(path)


def shop_duckdb(path: Path) -> None:
    """A shop: customers, orders, and products, and a view of the biggest spenders."""
    import duckdb

    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE customers AS SELECT range + 1 AS customer_id, "
        "['Ana', 'Ben', 'Chloe', 'Dev', 'Eli', 'Fay', 'Gus', 'Hana'][range + 1] AS name, "
        "['Lisbon', 'Leeds', 'Lyon', 'Lagos', 'Lima', 'Lund', 'Linz', 'Lille'][range + 1] "
        "AS city, "
        "DATE '2025-01-06' + (range * 41)::INT AS joined FROM range(8)"
    )
    con.execute(
        "CREATE TABLE products AS SELECT product_id::BIGINT AS product_id, product, "
        "price::DOUBLE AS price FROM (VALUES (1, 'Teapot', 34.0), (2, 'Mug', 9.5), "
        "(3, 'Kettle', 59.0), (4, 'Tea tin', 14.25), (5, 'Strainer', 6.75)) "
        "AS t(product_id, product, price)"
    )
    con.execute(
        "CREATE TABLE orders AS SELECT range + 1001 AS order_id, "
        "(range * 5 % 8) + 1 AS customer_id, (range * 3 % 5) + 1 AS product_id, "
        "(range % 4) + 1 AS quantity, DATE '2026-01-02' + (range % 60)::INT AS ordered, "
        "['paid', 'paid', 'shipped', 'refunded'][(range % 7 % 4) + 1] AS status FROM range(240)"
    )
    con.execute(
        "CREATE VIEW big_spenders AS SELECT c.name, round(sum(o.quantity * p.price), 2) AS spent "
        "FROM orders o JOIN customers c USING (customer_id) JOIN products p USING (product_id) "
        "GROUP BY c.name HAVING spent > 800 ORDER BY spent DESC"
    )
    con.close()


def shop_sqlite(path: Path) -> None:
    """An app's SQLite database: users (every kind of column) and their sessions."""
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE users (user_id INTEGER PRIMARY KEY, email TEXT, plan TEXT, "
        "credits REAL, signed_up DATE, last_seen DATETIME, is_admin BOOLEAN)"
    )
    names = ["ana", "ben", "chloe", "dev", "eli", "fay", "gus", "hana", "ivan", "jo"]
    con.executemany(
        "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                i + 1,
                f"{name}@example.com",
                ["free", "pro", "team"][i % 3],
                [0, 12.5, 40, 7.25][i % 4],
                (date(2025, 5, 1) + timedelta(days=i * 23)).isoformat(),
                None if i == 6 else f"2026-12-{1 + i:02d} {8 + i}:{i * 7 % 60:02d}:00",
                int(i in (0, 4)),
            )
            for i, name in enumerate(names)
        ],
    )
    con.execute("CREATE TABLE sessions (session_id INTEGER, user_id INTEGER, minutes INTEGER)")
    con.executemany(
        "INSERT INTO sessions VALUES (?, ?, ?)",
        [(i + 1, i * 7 % 10 + 1, i * 13 % 50 + 2) for i in range(60)],
    )
    con.execute("CREATE VIEW admins AS SELECT user_id, email FROM users WHERE is_admin")
    con.commit()
    con.close()


def trips(path: Path, n: int = 5_000_000) -> None:
    """Five million taxi trips (as in benchmarks/), big enough that Sweet scans it lazily."""
    pl.LazyFrame({"trip_id": pl.int_range(0, n, eager=True)}).with_columns(
        vendor=pl.col("trip_id").mod(3).replace_strict({0: "CMT", 1: "VTS", 2: "DDS"}),
        fare=((pl.col("trip_id") * 7919 % 10_000) / 100.0 - 3).round(2),
        passengers=(pl.col("trip_id") * 31 % 6 + 1).cast(pl.Int8),
        pickup=pl.lit(date(2025, 1, 1)).cast(pl.Datetime)
        + pl.duration(seconds=pl.col("trip_id") * 37 % 31_536_000),
        distance=((pl.col("trip_id") * 104_729 % 5_000) / 250.0).round(3),
    ).sink_parquet(path)


def sales(path: Path, n: int = 240) -> None:
    """Sales lines: four regions over the first six months of 2026, with whole-dollar
    amounts (so the totals by region and month are whole too)."""
    i = pl.int_range(0, n, eager=True)
    regions = {0: "North", 1: "South", 2: "East", 3: "West"}
    pl.DataFrame({"sale_id": i + 1}).with_columns(
        region=(i * 7 % 4).replace_strict(regions),
        month=pl.format("2026-0{}", i // 4 % 6 + 1),
        rep=pl.format("rep {}", i % 9 + 1),
        revenue=i * 7919 % 900 + 100,
    ).write_csv(path)


def sales_bundle(path: Path) -> None:
    """`sales` saved as a bundle, as `w` saves one, with two steps on it: North's sales, the
    biggest first. (Saved with the `sweet` that records, so "before" has its own.)"""
    from sweet import Workspace

    csv = path.with_name("sales.csv")
    if not csv.exists():
        sales(csv)
    ws = Workspace()
    ws.load(str(csv))
    ws.do("filter region = 'North'\nsort -revenue")
    ws.save(path)


def sales_v2(path: Path) -> None:
    """Next month's `sales`: sale 1 gone, sale 3's rep changed, and a sale 241."""
    sales(path)
    df = pl.read_csv(path).filter(pl.col("sale_id") != 1)
    df = df.with_columns(
        rep=pl.when(pl.col("sale_id") == 3).then(pl.lit("rep 13")).otherwise(pl.col("rep"))
    )
    new = {"sale_id": [241], "region": ["West"], "month": ["2026-07"], "rep": ["rep 2"]}
    pl.concat([df, pl.DataFrame({**new, "revenue": [640]})]).write_csv(path)


def sales_rules(path: Path) -> None:
    """Checks on `sales`, two of them misspelled (`positive` isn't one, nor is `uniqe`)."""
    path.write_text(
        "rules:\n"
        "  - name: revenue positive\n"
        "    column: revenue\n"
        "    check: positive\n"
        "  - name: sale ids unique\n"
        "    column: sale_id\n"
        "    check: uniqe\n"
        "  - name: sale ids whole numbers\n"
        "    column: sale_id\n"
        "    check: type(Int64)\n"
        "  - name: revenue under 1000\n"
        "    column: revenue\n"
        '    check: "< 1000"\n'
    )


def guests(path: Path) -> None:
    """Hotel bookings, with names that fooled the personal-data check: a guest's name, a
    phone number, a hotel's id (`hotel` has `tel` in it), and a product's name."""
    pl.DataFrame(
        {
            "booking_id": [5001, 5002, 5003, 5004, 5005],
            "guest_name": ["Ana Ruiz", "Ben Okafor", "Chloe Martin", "Dev Patel", "Eli Novak"],
            "phone_no": [
                "+1 415 555 0142",
                "+44 20 7946 0958",
                "+1 212 555 0187",
                "+91 22 5550 1234",
                "+420 2 5555 0199",
            ],
            "hotel_id": ["H-204", "H-117", "H-204", "H-330", "H-117"],
            "product_name": ["Room upgrade", "Late checkout", "Breakfast", "Spa day", "Parking"],
            "nights": [3, 1, 2, 5, 4],
        }
    ).write_csv(path)


def devices(path: Path) -> None:
    """A company's laptops, with columns that looked like personal data: a MAC address, a
    server's address, and asset tags and purchase dates of digits alone (kept as text, as a
    CSV's reader wouldn't). Each one's owner and the owner's phone are personal data."""
    pl.DataFrame(
        {
            "asset_tag": ["00012345", "00012346", "00012347", "00012348"],
            "mac_address": [
                "3c:22:fb:9a:10:4e",
                "3c:22:fb:9a:2d:71",
                "a4:83:e7:05:c1:9b",
                "a4:83:e7:05:f0:12",
            ],
            "server_address": ["mdm-1.corp", "mdm-1.corp", "mdm-2.corp", "mdm-2.corp"],
            "purchased": ["20240302", "20240311", "20250114", "20250620"],
            "owner_name": ["Ana Ruiz", "Ben Okafor", "Chloe Martin", "Dev Patel"],
            "owner_phone": [
                "+1 415 555 0142",
                "+44 20 7946 0958",
                "+1 212 555 0187",
                "+91 22 5550 1234",
            ],
        }
    ).write_parquet(path)


def logs(folder: Path) -> None:
    """A web server's requests, a CSV a month, as its logging changed: February's has a
    `region` column, and March's times are in fractions of a millisecond."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(11)
    paths = ["/", "/cart", "/search", "/checkout"]
    for month in ("2026-01", "2026-02", "2026-03"):
        rows = []
        for i in range(4):
            row = {
                "at": f"{month}-{rng.randrange(1, 28):02d} {rng.randrange(24):02d}:00",
                "path": rng.choice(paths),
                "status": rng.choice([200, 200, 200, 404, 500]),
                "ms": rng.randrange(20, 900),
            }
            if month != "2026-01":
                row["region"] = rng.choice(["eu", "us"])
            if month == "2026-03":
                row["ms"] += rng.randrange(1, 10) / 10
            rows.append(row)
        pl.DataFrame(rows).sort("at").write_csv(folder / f"{month}.csv")


def policy_typo(path: Path) -> None:
    """A policy that masks email, misspelling the method (`scramble` isn't one)."""
    path.write_text("masks:\n  email: scramble\n")


def tickets(path: Path, n: int = 400) -> None:
    """Support tickets over the second half of 2026, some kinds far more common than others:
    each has a priority (or none yet), a team, and the hours it took to close (null while
    it's open)."""
    rng = random.Random(16)
    kinds = {"login": 34, "billing": 22, "shipping": 18, "refund": 12, "bug": 9, "other": 5}
    priorities = {"low": 28, "normal": 45, "high": 18, "urgent": 6, None: 3}
    rows = []
    for i in range(n):
        opened = date(2026, 7, 1) + timedelta(days=rng.randrange(184))
        closed = rng.random() > 0.12
        rows.append(
            {
                "ticket_id": 7001 + i,
                "opened": opened,
                "month": opened.strftime("%Y-%m"),
                "kind": rng.choices(list(kinds), list(kinds.values()))[0],
                "priority": rng.choices(list(priorities), list(priorities.values()))[0],
                "team": rng.choice(["Lisbon", "Porto", "Braga"]),
                "hours": round(rng.lognormvariate(2.4, 0.8), 1) if closed else None,
            }
        )
    pl.DataFrame(rows).write_csv(path)


def teams(path: Path) -> None:
    """The support teams of `tickets`: each one's lead, and the hours it means to close a
    ticket in."""
    pl.DataFrame(
        {
            "team": ["Lisbon", "Porto", "Braga"],
            "lead": ["Inês Costa", "Rui Matos", "Ana Lopes"],
            "target_hours": [12, 10, 14],
        }
    ).write_csv(path)


def stores(path: Path) -> None:
    """Revenue by store, a column per quarter, as a spreadsheet keeps it; each store is a
    city and a branch."""
    pl.DataFrame(
        {
            "store": [
                "Lisbon / Baixa",
                "Lisbon / Belém",
                "Porto / Ribeira",
                "Porto / Foz",
                "Braga / Centro",
            ],
            "q1": [18_400, 9_250, 21_800, 7_900, 12_300],
            "q2": [19_100, 11_600, 24_500, 8_450, 9_800],
            "q3": [22_700, 12_900, 26_100, 10_200, 11_050],
            "q4": [20_300, 9_700, 23_400, 9_100, 13_600],
        }
    ).write_csv(path)


def stores_report(path: Path) -> None:
    """A report on `stores` (beside it): a title, and gt's options for its column labels and
    its stripes, as a `gt` step sets them."""
    path.write_text(
        "version: 3\n"
        "source:\n"
        "  path: stores.csv\n"
        "  format: csv\n"
        "table:\n"
        "  - do: title 'Revenue by store'\n"
        "  - do: >-\n"
        "      gt gt.tab_options(column_labels_font_weight='bold',\n"
        "      row_striping_include_stub=True)\n"
    )


def branches(path: Path) -> None:
    """Six stores' revenue in 2025 and in 2026 (`revenue_2025`, `revenue_2026`), its growth
    (as a percentage, out of 100) and each store's share of 2026's, the delivery zone (a
    number) each is in, and when each opened."""
    revenue_2025 = [182_400.5, 96_250.75, 214_800.0, 88_120.25, 121_300.0, 64_900.5]
    revenue_2026 = [198_300.25, 91_480.0, 231_650.5, 97_310.0, 118_760.75, 79_420.0]
    total = sum(revenue_2026)
    pl.DataFrame(
        {
            "store": ["Baixa", "Belém", "Ribeira", "Foz", "Centro", "Gualtar"],
            "city": ["Lisbon", "Lisbon", "Porto", "Porto", "Braga", "Braga"],
            "zone": [1, 1, 2, 2, 3, 3],
            "opened": [
                date(2018, 3, 1), date(2021, 6, 15), date(2016, 9, 5), date(2024, 4, 22),
                date(2019, 11, 2), date(2025, 2, 10),
            ],  # fmt: skip
            "revenue_2025": revenue_2025,
            "revenue_2026": revenue_2026,
            "growth_pct": [
                round((b - a) / a * 100, 1) for a, b in zip(revenue_2025, revenue_2026)
            ],
            "share": [round(b / total, 3) for b in revenue_2026],
        }
    ).write_parquet(path)


def repairs(path: Path) -> None:
    """Repair jobs from an American system, dated month first: each job's opening date
    reads two ways (`01/02/2026`), and its closing date one way (`01/13/2026`)."""
    opened = ["01/02/2026", "01/05/2026", "02/03/2026", "03/04/2026", "04/06/2026", "05/07/2026"]
    closed = ["01/13/2026", "01/20/2026", "02/17/2026", "03/25/2026", "04/16/2026", "05/29/2026"]
    pl.DataFrame(
        {
            "job": ["R-101", "R-102", "R-103", "R-104", "R-105", "R-106"],
            "opened": opened,
            "closed": closed,
            "hours": [3.5, 12.0, 6.25, 1.5, 8.0, 4.75],
        }
    ).write_csv(path)


def orders_rules(path: Path) -> None:
    """Checks on `orders` that compare its dates (`ordered`) with dates in quotes."""
    path.write_text(
        "rules:\n"
        "  - name: ordered in the first quarter\n"
        "    column: ordered\n"
        "    check: \"between('2026-01-01', '2026-03-31')\"\n"
        "  - name: shipped if ordered before March\n"
        "    check: \"shipped OR ordered >= '2026-03-01'\"\n"
        "    severity: warning\n"
        "  - name: region given\n"
        "    column: region\n"
        "    check: not_null\n"
    )


def workbook(path: Path) -> None:
    """A workbook of two worksheets, Orders and Customers (the evals' orders and customers);
    Sweet opens a sheet for each."""
    import xlsxwriter

    folder = Path(__file__).parents[1] / "evals" / "datasets"
    with xlsxwriter.Workbook(path) as book:
        for name in ("Orders", "Customers"):
            frame = pl.read_csv(folder / f"{name.lower()}.csv", try_parse_dates=True)
            frame.write_excel(book, worksheet=name)


def evals_dataset(name: str):
    """A writer of one of the evals' datasets, as it is there (made-up people)."""
    source = Path(__file__).parents[1] / "evals" / "datasets" / name
    return lambda path: shutil.copy(source, path)


def launch_file(name: str):
    """A writer of one of the launch video's files, as it is there (airquality.csv is R's,
    with its missing readings as NA)."""
    source = Path(__file__).parents[1] / "tools" / "launch" / name
    return lambda path: shutil.copy(source, path)


def airquality(path: Path) -> None:
    """R's airquality, as the launch video has it, with each reading's date: a reading a day
    of New York's air, from May to September 1973 (Ozone missing on 37 days)."""
    _airquality().write_parquet(path)


def airquality_psv(path: Path) -> None:
    """The same, as values separated by | (which the template's plugin reads)."""
    _airquality().write_csv(path, separator="|")


def _airquality() -> pl.DataFrame:
    source = Path(__file__).parents[1] / "tools" / "launch" / "airquality.csv"
    frame = pl.read_csv(source, null_values="NA")
    date = pl.date(1973, "Month", "Day").alias("Date")
    return frame.select(date, "Ozone", "Solar_R", "Wind", "Temp")


def plugin_template(name: str):
    """A writer of the plugin `sweet plugins new` starts, called `name`: a step, a reader, a
    `sweet compile` target, and a panel. (Its template is read from this checkout by path,
    as an older Sweet, recording "before", hasn't it.)"""

    def write(folder: Path) -> None:
        source = Path(__file__).parents[1] / "sweet" / "core" / "plugin_template.py"
        spec = importlib.util.spec_from_file_location("plugin_template", source)
        template = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(template)
        template.write(name, folder, version("sweet-data"))

    return write


def broken_plugin(folder: Path) -> None:
    """sweet-maps, a plugin that doesn't load: it imports shapely, which isn't installed."""
    module = folder / "src" / "sweet_maps"
    module.mkdir(parents=True)
    (folder / "pyproject.toml").write_text(
        '[project]\nname = "sweet-maps"\nversion = "0.2.0"\n'
        'dependencies = ["sweet-data", "shapely>=2"]\n\n'
        '[project.entry-points."sweet.plugins"]\nmaps = "sweet_maps"\n'
    )
    (module / "__init__.py").write_text("import shapely\n\nfrom sweet import plugin\n")


def first_party_plugin(name: str):
    """A writer of one of the first-party plugins (`plugins/` in this checkout), its package
    as it is there (without what installing or testing it left)."""
    source = Path(__file__).parents[1] / "plugins" / name
    left = shutil.ignore_patterns("*.egg-info", "__pycache__", ".pytest_cache", "tests")
    return lambda folder: shutil.copytree(source, folder, ignore=left)


def lung(path: Path) -> None:
    """R's lung (from Greenwood): 228 patients with advanced lung cancer, each one's days of
    survival (`time`), whether they died (`status`, 2) or were censored (1), sex, age, and
    ECOG score."""
    import greenwood as gw

    gw.load_dataset("lung").write_parquet(path)


def co2(path: Path) -> None:
    """Whittaker's co2: a reading of CO2 a month (in ppm), 1958 to 1999, with the time in
    years (`t`), the year, and the month."""
    import whittaker as wk

    pl.DataFrame(wk.load_dataset("co2")).write_parquet(path)


def lesmis(path: Path) -> None:
    """The characters of Les Misérables (from EdgeCase), as GraphML: an edge for each pair
    seen together, weighted by how often."""
    import edgecase as ec

    ec.io.to_graphml(ec.datasets.les_miserables(), path)


#: A data pipeline, as a DOT file: its files, steps, a check, and what it writes (the nodes in
#: the order they come, so the sheet of nodes reads as the pipeline runs)
PIPELINE = """digraph pipeline {
  "orders.csv" [type="source"]; "customers.csv" [type="source"];
  join [type="step"]; filter [type="step"]; summarize [type="step"];
  rules [type="check"]; "report.parquet" [type="output"]; dashboard [type="output"];
  "orders.csv" -> join [rel="reads"]; "customers.csv" -> join [rel="reads"];
  join -> filter [rel="then"]; filter -> summarize [rel="then"];
  summarize -> rules [rel="checked"]; summarize -> "report.parquet" [rel="writes"];
  summarize -> dashboard [rel="writes"];
}
"""


def pipeline_dot(path: Path) -> None:
    """A data pipeline's graph, as a DOT file (EdgeCase draws it as a flow)."""
    path.write_text(PIPELINE)


def bcg(path: Path) -> None:
    """The 13 trials of the BCG vaccine against tuberculosis (from glassdelta): each one's
    vaccinated and unvaccinated groups' cases (`tpos`, `cpos`) and others (`tneg`, `cneg`),
    its authors, year, and latitude."""
    import glassdelta as gd

    gd.dat_bcg(backend="polars").write_parquet(path)


def governed(folder: Path) -> None:
    """A project's `.sweet/`: a policy that grants agents only `sales` (and not its reps'
    names), and exports of pipelines and CSVs into out/; and the audit log of an earlier
    session, one of whose lines was edited since (the agent's step, made out to be the
    person's). (`sales.csv` is written first, beside it.)"""
    from sweet.core.policy import Policy
    from sweet.core.session import Session

    folder.mkdir(parents=True, exist_ok=True)
    (folder / "policy.yaml").write_text(
        "mode: propose\n"
        "grants:\n"
        "  sheets: [sales]\n"
        "  columns: [sale_id, region, month, revenue]\n"
        "  exports: [pipeline, csv]\n"
        "  export_to: [out]\n"
    )
    policy = Policy.load(folder / "policy.yaml")
    policy.set_mode("auto")
    session = Session(policy=policy)
    session.open(str(folder.parent / "sales.csv"))
    session.propose_step("filter revenue > 900", author="agent:claude")
    session.undo()
    log = folder / "audit.jsonl"
    lines = log.read_text().splitlines()
    lines[2] = lines[2].replace("agent:claude", "human")  # (Its lines: load, open, step, undo)
    log.write_text("\n".join(lines) + "\n")


FILES = {
    "orders.parquet": orders,
    "readings.parquet": readings,
    "signups.parquet": signups,
    "tidy-signups.sweet.yaml": signups_lesson,
    "checks.yaml": signups_checks,
    "cities.parquet": cities,
    "invoice.csv": invoice,
    "shop.duckdb": shop_duckdb,
    "app.sqlite": shop_sqlite,
    "trips.parquet": trips,
    "sales.csv": sales,
    "sales-v2.csv": sales_v2,
    "sales.sweet": sales_bundle,
    "sales-rules.yaml": sales_rules,
    "guests.csv": guests,
    "policy-typo.yaml": policy_typo,
    "devices.parquet": devices,
    "logs": logs,
    "stores.csv": stores,
    "stores.sweet.yaml": stores_report,
    "repairs.csv": repairs,
    "branches.parquet": branches,
    "orders-rules.yaml": orders_rules,
    "tickets.csv": tickets,
    "teams.csv": teams,
    "contacts.csv": evals_dataset("contacts_pii.csv"),
    "orders.csv": evals_dataset("orders.csv"),
    "customers.csv": evals_dataset("customers.csv"),
    "orders.xlsx": workbook,
    "airquality.csv": launch_file("airquality.csv"),
    "airquality.parquet": airquality,
    "airquality.psv": airquality_psv,
    "sweet-geo": plugin_template("sweet-geo"),
    "sweet-maps": broken_plugin,
    "lung.parquet": lung,
    "co2.parquet": co2,
    "lesmis.graphml": lesmis,
    "pipeline.dot": pipeline_dot,
    "bcg.parquet": bcg,
    "sweet-greenwood": first_party_plugin("sweet-greenwood"),
    "sweet-whittaker": first_party_plugin("sweet-whittaker"),
    "sweet-edgecase": first_party_plugin("sweet-edgecase"),
    "sweet-glassdelta": first_party_plugin("sweet-glassdelta"),
    "sweet-labs": first_party_plugin("sweet-labs"),
    ".sweet": governed,
}
