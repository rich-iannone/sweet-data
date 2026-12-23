"""Tests for lazy data: sources, lazy steps and sheets, statistics, and TableView."""

import datetime as dt
import io

import duckdb
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from sweet import Workspace
from sweet.core.sources import open_source, sniff_format
from sweet.core.stats import sparkline, summarize
from sweet.core.steps import Step
from sweet.core.view import ROW_ID, TableView


@pytest.fixture
def df():
    return pl.DataFrame(
        {
            "id": list(range(10)),
            "group": ["a", "b"] * 5,
            "value": [5.0, None, 3.0, 9.0, 1.0, 7.0, 2.0, None, 8.0, 4.0],
        }
    )


@pytest.fixture
def parquet_file(tmp_path, df):
    path = tmp_path / "data.parquet"
    df.write_parquet(path)
    return path


# -----------------------------------------------------------------------------
# Sources
# -----------------------------------------------------------------------------


class TestSources:
    def test_small_file_is_eager(self, parquet_file, df):
        opened = open_source(str(parquet_file))
        assert not opened.lazy
        assert opened.name == "data"
        assert opened.source == {"path": str(parquet_file), "format": "parquet"}
        assert_frame_equal(opened.frame, df)

    def test_large_file_is_lazy(self, parquet_file, df):
        opened = open_source(str(parquet_file), eager_threshold=0)
        assert opened.lazy
        assert_frame_equal(opened.frame.collect(), df)

    def test_force_lazy(self, tmp_path, df):
        path = tmp_path / "d.csv"
        df.write_csv(path)
        opened = open_source(str(path), lazy=True)
        assert opened.lazy
        assert_frame_equal(opened.frame.collect(), df)

    def test_tsv(self, tmp_path, df):
        path = tmp_path / "d.tsv"
        df.write_csv(path, separator="\t")
        for lazy in (True, False):
            frame = open_source(str(path), lazy=lazy).frame
            assert_frame_equal(frame.lazy().collect(), df)

    def test_glob(self, tmp_path, df):
        for i in range(3):
            df.with_columns(pl.lit(i).alias("part")).write_parquet(tmp_path / f"p{i}.parquet")
        opened = open_source(str(tmp_path / "p*.parquet"))
        assert opened.lazy
        assert opened.frame.select(pl.len()).collect().item() == 30

    def test_a_glob_of_files_that_differ_says_how(self, tmp_path, df):
        """Polars said only `schema lengths differ`, or `schema names differ: got c, expected x`."""
        df.write_csv(tmp_path / "a.csv")
        df.drop("value").write_csv(tmp_path / "b.csv")
        with pytest.raises(ValueError, match=r"b.csv doesn't have the columns .*a.csv has: it has no value\."):  # fmt: skip
            open_source(str(tmp_path / "*.csv"))
        (tmp_path / "b.csv").unlink()
        df.rename({"group": "team"}).write_csv(tmp_path / "c.csv")
        with pytest.raises(ValueError, match=r"it has no group, and it has team, which .*a.csv hasn't"):  # fmt: skip
            open_source(str(tmp_path / "*.csv"))
        df.select("value", "id", "group").write_csv(tmp_path / "c.csv")
        with pytest.raises(ValueError, match=r"another order: value, id, group, where .* has id, group, value"):  # fmt: skip
            open_source(str(tmp_path))
        with pytest.raises(FileNotFoundError, match=r"No files match .*\*\.tsv"):
            open_source(str(tmp_path / "*.tsv"))

    def test_files_that_differ_read_by_name(self, tmp_path, df):
        """With `union_by_name`, as DuckDB's: there was no way to read them."""
        df.head(2).write_csv(tmp_path / "a.csv")
        df.head(2).drop("value").with_columns(note=pl.lit("x")).write_csv(tmp_path / "b.csv")
        df.head(1).select("value", "id").write_csv(tmp_path / "c.csv")
        with pytest.raises(ValueError, match="--union-by-name reads them"):
            open_source(str(tmp_path / "*.csv"))
        for target in (tmp_path / "*.csv", tmp_path):
            opened = open_source(str(target), union_by_name=True)
            assert opened.source["union_by_name"] is True
            out = opened.frame.collect()
            assert out.columns == ["id", "group", "value", "note"]
            assert out["value"].to_list() == [5.0, None, None, None, 5.0]
            assert out["note"].to_list() == [None, None, "x", "x", None]
        # (Parquet's partitions are columns still, and a column of two types takes one for both)
        for year, value in ((2024, 1), (2025, 2.5)):
            part = tmp_path / "events" / f"year={year}"
            part.mkdir(parents=True)
            pl.DataFrame({"value": [value]}).write_parquet(part / "0.parquet")
        out = open_source(str(tmp_path / "events"), union_by_name=True).frame.collect()
        assert out.to_dicts() == [{"value": 1.0, "year": 2024}, {"value": 2.5, "year": 2025}]
        with pytest.raises(ValueError, match="local files"):
            open_source("s3://bucket/*.parquet", union_by_name=True)

    def test_a_pipeline_reads_them_by_name_again(self, tmp_path, df):
        """Its source says so, and its Polars and SQL read them so."""
        df.head(2).write_csv(tmp_path / "a.csv")
        df.head(2).drop("value").write_csv(tmp_path / "b.csv")
        ws = Workspace().read(str(tmp_path / "*.csv"), union_by_name=True)
        ws.do("filter id >= 0")
        pipeline = ws.pipeline()
        assert pipeline.source["union_by_name"] is True
        expected = ws.lazy.collect()
        assert expected.height == 4
        scope = {"pl": pl}
        exec(pipeline.to_polars_script(), scope)
        assert_frame_equal(scope["df"], expected)
        actual = duckdb.sql(pipeline.to_sql()).pl()
        assert_frame_equal(actual, expected, check_dtypes=False)

    def test_parquet_files_are_matched_by_name(self, tmp_path, df):
        df.write_parquet(tmp_path / "a.parquet")
        df.select("value", "id", "group").write_parquet(tmp_path / "b.parquet")
        assert open_source(str(tmp_path / "*.parquet")).frame.collect().height == 20
        df.drop("group").write_parquet(tmp_path / "c.parquet")
        with pytest.raises(ValueError, match=r"c.parquet doesn't have .* it has no group\."):
            open_source(str(tmp_path / "*.parquet"))

    def test_directory_with_hive_partitions(self, tmp_path, df):
        for year in (2024, 2025):
            part = tmp_path / "events" / f"year={year}"
            part.mkdir(parents=True)
            df.write_parquet(part / "0.parquet")
        opened = open_source(str(tmp_path / "events"))
        assert opened.lazy
        assert opened.name == "events"
        out = opened.frame.collect()
        assert out.height == 20
        assert sorted(out["year"].unique().to_list()) == [2024, 2025]

    def test_unknown_extension_reads_as_csv(self, tmp_path):
        path = tmp_path / "notes.txt"
        path.write_text("a,b\n1,2\n")
        assert open_source(str(path)).frame.columns == ["a", "b"]

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            open_source(str(tmp_path / "nope.csv"))

    def test_a_url_it_cant_read_isnt_a_missing_file(self):
        # (As a path, "wss://host/x" was "wss:/host/x", a file not found)
        with pytest.raises(ValueError, match=r"wss://host/x is a live feed, .* sweet wss://host/x"):  # fmt: skip
            open_source("wss://host/x")
        with pytest.raises(ValueError, match=r"Sweet can't read ftp:// URLs"):
            open_source("ftp://host/x.csv")

    def test_database_file(self, tmp_path):
        path = tmp_path / "x.duckdb"
        con = duckdb.connect(str(path))
        con.execute("CREATE TABLE t AS SELECT 1 AS a")
        con.close()
        opened = open_source(str(path))
        assert opened.name == "t" and opened.frame["a"].to_list() == [1]
        assert opened.source == {"path": str(path), "format": "duckdb", "table": "t"}

    @pytest.mark.parametrize(
        "data,fmt,columns",
        [
            (b"a,b\n1,2\n3,4\n", "csv", ["a", "b"]),
            (b"a\tb\n1\t2\n", "csv", ["a", "b"]),
            (b'{"a": 1}\n{"a": 2}\n', "ndjson", ["a"]),
            (b'[{"a": 1}, {"a": 2}]', "json", ["a"]),
        ],
    )
    def test_stdin(self, data, fmt, columns):
        assert sniff_format(data) == fmt
        opened = open_source("-", stdin=io.BytesIO(data))
        assert opened.name == "stdin"
        assert opened.frame.columns == columns
        assert opened.source == {"uri": "stdin", "format": fmt}

    def test_empty_stdin(self):
        with pytest.raises(ValueError, match="No data"):
            open_source("-", stdin=io.BytesIO(b"  \n"))


# -----------------------------------------------------------------------------
# Lazy steps and sheets
# -----------------------------------------------------------------------------

LAZY_CASES = [
    Step("filter", {"sql": "value > 3"}),
    Step("filter", {"expr": "pl.col('group') == 'a'"}),
    Step("sort", {"columns": ["value"], "descending": True, "nulls_last": True}),
    Step("select", {"columns": ["id", "value"]}),
    Step("drop", {"columns": ["group"]}),
    Step("rename", {"mapping": {"value": "v"}}),
    Step("cast", {"columns": {"id": "Float64"}}),
    Step("mutate", {"column": "double", "sql": "value * 2"}),
    Step("mutate", {"column": "new", "sql": "id + 1", "position": 1}),
    Step("edit_cell", {"row": 3, "column": "value", "value": 0.5}),
    Step("insert_row", {"values": {"id": 99}, "index": 2}),
    Step("insert_row", {"values": {"id": 100}}),
    Step("delete_rows", {"rows": [0, 5]}),
    Step("polars", {"code": "df.head(3)"}),
    Step("sql", {"query": "SELECT \"group\", count(*) AS n FROM df GROUP BY 1 ORDER BY 1"}),
]


@pytest.mark.parametrize("step", LAZY_CASES, ids=lambda s: s.label)
def test_lazy_matches_eager(step, df):
    lazy_result = step.apply(df.lazy())
    assert isinstance(lazy_result, pl.LazyFrame)
    assert_frame_equal(lazy_result.collect(), step.apply(df))


class TestLazyWorkspace:
    def test_open_lazy_and_steps_stay_lazy(self, parquet_file, df):
        ws = Workspace().read(parquet_file, lazy=True)
        sheet = ws.current_sheet
        assert sheet.is_lazy
        ws.apply_step(Step("filter", {"sql": "value > 3"}))
        ws.apply_step(Step("sort", {"columns": ["value"]}))
        assert sheet.is_lazy  # Nothing materialized
        assert ws.shape == (5, 3)
        assert ws.df["value"].to_list() == [4.0, 5.0, 7.0, 8.0, 9.0]

    def test_undo_restores_plan(self, parquet_file):
        ws = Workspace().read(parquet_file, lazy=True)
        ws.apply_step(Step("filter", {"sql": "value > 3"}))
        ws.undo()
        assert ws.current_sheet.is_lazy
        assert ws.shape == (10, 3)
        ws.redo()
        assert ws.shape == (5, 3)

    def test_eager_only_step_on_lazy_sheet(self, parquet_file):
        ws = Workspace().read(parquet_file, lazy=True)
        ws.apply_step(Step("polars", {"code": "df.head(2)"}))
        assert ws.shape == (2, 3)

    def test_pipeline_replays(self, parquet_file):
        ws = Workspace().read(parquet_file, lazy=True)
        ws.apply_step(Step("filter", {"sql": "value > 3"}))
        ws.apply_step(Step("mutate", {"column": "v2", "sql": "value * 2"}))
        p = ws.pipeline()
        assert p.source == {"path": str(parquet_file), "format": "parquet"}
        assert_frame_equal(p.run(), ws.df)

    def test_open_names_are_unique(self, parquet_file):
        ws = Workspace().read(parquet_file).read(parquet_file)
        assert ws.sheet_names == ["data", "data_2"]
        assert ws.current_sheet_name == "data_2"

    def test_branch_shares_plan(self, parquet_file):
        ws = Workspace().read(parquet_file, lazy=True)
        ws.branch("b")
        assert ws.current_sheet.is_lazy
        ws.apply_step(Step("filter", {"sql": "id < 2"}))
        ws.switch("data")
        assert ws.shape == (10, 3)


# -----------------------------------------------------------------------------
# Statistics
# -----------------------------------------------------------------------------


class TestStats:
    def test_numeric(self, df):
        st = summarize(df, ["value"], bins=4)["value"]
        assert st.kind == "numeric"
        assert (st.count, st.null_count) == (10, 2)
        assert (st.min, st.max) == (1.0, 9.0)
        assert st.mean == pytest.approx(39 / 8)
        assert sum(st.histogram) == 8
        assert st.bin_edges == [0.0, 2.5, 5.0, 7.5, 10.0]  # (Round, and no more than 4)
        assert st.quantiles["q50"] in (4.0, 5.0)

    def test_bins_are_round_and_as_many_as_there_are_values_for(self):
        # (They were 20 for 8 amounts, from -14.25 by 173.2125: 15 of them empty)
        amounts = [1234.5, 9.5, 59.0, -14.25, 6.75, 2016.0, 18.4, 3450.0]
        st = summarize(pl.DataFrame({"amount": amounts}))["amount"]
        assert st.bin_edges == [-1000.0, 0.0, 1000.0, 2000.0, 3000.0, 4000.0]
        assert st.histogram == [1, 4, 1, 1, 1]
        st = summarize(pl.DataFrame({"x": [i / 10 for i in range(1, 31)]}))["x"]
        assert st.bin_edges == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]  # (Not 0.30000000000000004)
        assert st.histogram == [4, 5, 5, 5, 5, 6]  # (A value on an edge is in the bin above)
        st = summarize(pl.DataFrame({"x": range(1000)}))["x"]
        assert len(st.histogram) == 20 and st.bin_edges[:3] == [0, 50, 100]
        days = [dt.date(2024, 1, 1) + dt.timedelta(days=3 * i) for i in range(40)]
        st = summarize(pl.DataFrame({"day": days}))["day"]
        assert len(st.histogram) == 7 and st.bin_edges[1] == dt.date(2024, 1, 18)  # (17 days)

    def test_string_top_values(self, df):
        st = summarize(df, ["group"])["group"]
        assert st.kind == "string"
        assert dict(st.top_values) == {"a": 5, "b": 5}

    def test_temporal(self):
        frame = pl.DataFrame({"d": [dt.date(2024, 1, d) for d in (1, 2, 3, 10)]})
        st = summarize(frame, bins=3)["d"]
        assert st.kind == "temporal"
        assert st.min == dt.date(2024, 1, 1)
        assert st.histogram == [3, 0, 1]
        assert st.bin_edges[0] == dt.date(2024, 1, 1)

    def test_lazy_equals_eager(self, df):
        eager = summarize(df)
        lazy = summarize(df.lazy())
        assert eager.keys() == lazy.keys()
        for name in eager:
            e, la = eager[name].to_dict(), lazy[name].to_dict()
            assert e.keys() == la.keys()
            for key in e:
                # Float reductions (std) can differ in the last bit from run to run
                expected = pytest.approx(e[key], rel=1e-12) if isinstance(e[key], float) else e[key]
                assert la[key] == expected, (name, key)

    def test_edge_cases(self):
        frame = pl.DataFrame(
            {
                "const": [7, 7, 7],
                "nulls": pl.Series([None, None, None], dtype=pl.Int64),
                "nested": [[1], [2], None],
            }
        )
        st = summarize(frame)
        assert st["const"].histogram == [3]
        assert st["nulls"].histogram is None and st["nulls"].null_count == 3
        assert st["nested"].kind == "other" and st["nested"].n_unique is None

    def test_nan_and_infinity_have_no_bin(self):
        nan, inf = float("nan"), float("inf")
        st = summarize(pl.DataFrame({"x": [1.0, nan, inf, 2.0, -inf, 3.0]}), bins=2)["x"]
        assert (st.min, st.max) == (-inf, inf)
        assert st.histogram == [1, 2] and st.bin_edges == [1.0, 2.0, 3.0]
        assert summarize(pl.DataFrame({"x": [nan, inf]}))["x"].histogram is None

    def test_distinct_estimate_is_at_most_the_row_count(self, monkeypatch):
        # The estimate for 1,000 distinct integers overshoots (1,002)
        monkeypatch.setattr("sweet.core.stats.EXACT_DISTINCT", 999)
        st = summarize(pl.DataFrame({"x": range(1000)}))["x"]
        assert st.n_unique <= 1000 and not st.distinct_exact

    def test_distinct_values_are_counted_up_to_a_million_rows(self):
        # The estimate for 400 is 363
        ids = pl.DataFrame({"id": [f"T-{i:04}" for i in range(400)] * 2})
        ids = ids.with_columns(day=pl.date(2026, 1, 1) + pl.duration(days=pl.int_range(800) % 9))
        st = summarize(ids)
        assert (st["id"].n_unique, st["id"].distinct_exact) == (400, True)
        assert (st["day"].n_unique, st["day"].distinct_exact) == (9, True)

    def test_to_dict_is_json_safe(self, df):
        import json

        json.dumps({k: v.to_dict() for k, v in summarize(df).items()})

    def test_sparkline(self):
        assert sparkline([0, 1, 2, 4]) == " ▃▅█"
        assert sparkline([]) == ""


# -----------------------------------------------------------------------------
# TableView
# -----------------------------------------------------------------------------


@pytest.fixture
def big_ws(tmp_path):
    frame = pl.DataFrame({"i": range(1000), "k": [i % 7 for i in range(1000)]})
    path = tmp_path / "big.parquet"
    frame.write_parquet(path)
    return Workspace().read(path, lazy=True)


class TestTableView:
    def test_windows_across_chunks(self, big_ws):
        view = TableView(big_ws, "big", chunk_size=64)
        window = view.fetch(60, 10)
        assert window["i"].to_list() == list(range(60, 70))
        assert window[ROW_ID].to_list() == list(range(60, 70))
        assert view.row(65) == {ROW_ID: 65, "i": 65, "k": 65 % 7}

    def test_row_count(self, big_ws):
        view = TableView(big_ws, "big")
        assert view.known_row_count is None
        assert view.row_count() == 1000
        assert view.known_row_count == 1000

    def test_row_count_learned_from_last_chunk(self, big_ws):
        view = TableView(big_ws, "big", chunk_size=300)
        view.load_chunk(3)
        assert view.known_row_count == 1000

    def test_sort_keeps_row_ids(self, big_ws):
        view = TableView(big_ws, "big")
        view.toggle_sort("k", descending=True)
        window = view.fetch(0, 3)
        assert window["k"].to_list() == [6, 6, 6]
        assert window[ROW_ID].to_list() == [6, 13, 20]
        view.toggle_sort("k", descending=True)  # Same request again removes it
        assert view.sort == []

    def test_deep_sorted_windows_match_a_full_sort(self, tmp_path):
        # Past the first TOP_CHUNKS chunks (4 × 32 rows), rows are gathered by sort order
        frame = pl.DataFrame(
            {"i": range(1000), "k": [None if i % 11 == 0 else i % 7 for i in range(1000)]}
        )
        frame.write_parquet(tmp_path / "nulls.parquet")
        ws = Workspace().read(tmp_path / "nulls.parquet", lazy=True)
        view = TableView(ws, "nulls", chunk_size=32)
        view.set_sort([("k", True), ("i", False)])
        expected = frame.with_row_index(ROW_ID).sort(
            ["k", "i"], descending=[True, False], nulls_last=True, maintain_order=True
        )
        for offset in (0, 100, 120, 500, 960):
            assert_frame_equal(view.fetch(offset, 40), expected.slice(offset, 40))
        assert view.fetch(990, 10)["k"].to_list() == [None] * 10  # Nulls last

    def test_sort_order_is_cached_until_invalidated(self, big_ws):
        view = TableView(big_ws, "big", chunk_size=32)
        view.set_sort([("k", False)])
        assert view.fetch(0, 10)[ROW_ID].to_list() == list(range(0, 70, 7))
        assert view._order is None  # (The first chunks are a top-k sort)
        deep = view.fetch(500, 3)
        assert view._order is not None and view.known_row_count == 1000
        assert deep["k"].to_list() == [3, 3, 3]
        view.set_sort([("i", True)])
        assert view._order is None
        assert view.fetch(500, 3)["i"].to_list() == [499, 498, 497]

    def test_sort_order_after_a_filter(self, big_ws):
        big_ws.apply_step(Step("filter", {"sql": "k > 3"}))
        view = TableView(big_ws, "big", chunk_size=32)
        view.set_sort([("i", True)])
        window = view.fetch(400, 5)
        # ROW_IDs are positions in the filtered data, as edits expect
        assert_frame_equal(window, view.frame().slice(400, 5).collect())
        assert view.row_count() == 428
        assert view.load_chunk(20).height == 0
        assert view.load_chunk(20).columns == [ROW_ID, "i", "k"]

    def test_sort_unknown_column(self, big_ws):
        with pytest.raises(ValueError, match="not found"):
            TableView(big_ws, "big").set_sort([("nope", False)])

    def test_edit_through_row_id(self, big_ws):
        view = TableView(big_ws, "big")
        view.toggle_sort("i", descending=True)
        target = view.fetch(0, 1).row(0, named=True)  # i == 999
        big_ws.apply_step(Step("edit_cell", {"row": target[ROW_ID], "column": "k", "value": -1}))
        view.invalidate()
        assert view.fetch(0, 1)["k"].to_list() == [-1]

    def test_invalidate_after_step(self, big_ws):
        view = TableView(big_ws, "big")
        assert view.row_count() == 1000
        big_ws.apply_step(Step("filter", {"sql": "k = 0"}))
        view.invalidate()
        assert view.row_count() == 143

    def test_stats_cached(self, big_ws):
        view = TableView(big_ws, "big")
        first = view.stats(["k"])["k"]
        assert view.cached_stats("k") is first
        assert first.n_unique == 7

    def test_markdown(self, big_ws):
        text = TableView(big_ws, "big").to_markdown(0, 2)
        assert text.splitlines()[0] == "| # | i | k |"
        assert text.splitlines()[2] == "| 0 | 0 | 0 |"
