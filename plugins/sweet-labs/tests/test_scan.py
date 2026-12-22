"""Tests for `sweet_labs.scan`: a sheet's statistics, from Pointblank's DataScan."""

import polars as pl
import pytest

from sweet.core.workspace import Workspace
import sweet_labs as labs


# =============================================================================
# DataScan Integration
# =============================================================================


class TestScan:
    """Tests for `scan(ws)`, powered by Pointblank DataScan."""

    def test_scan_basic(self):
        """Scan returns per-column statistics."""
        df = pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "name": ["Alice", "Bob", "Charlie", "Diana", "Eve"],
                "score": [85.5, 92.0, 78.3, 95.1, 88.7],
            }
        )
        ws = Workspace()
        ws.load_df(df, name="students")

        result = labs.scan(ws)

        assert result["name"] == "students"
        assert result["shape"] == (5, 3)
        assert len(result["columns"]) == 3

        # Check column names are present
        col_names = [c["colname"] for c in result["columns"]]
        assert col_names == ["id", "name", "score"]

    def test_scan_column_types(self):
        """Scan correctly reports column types."""
        df = pl.DataFrame(
            {
                "int_col": [1, 2, 3],
                "float_col": [1.0, 2.5, 3.7],
                "str_col": ["a", "b", "c"],
            }
        )
        ws = Workspace()
        ws.load_df(df, name="typed")

        result = labs.scan(ws)
        types = {c["colname"]: c["coltype"] for c in result["columns"]}

        assert types["int_col"] == "Int64"
        assert types["float_col"] == "Float64"
        assert types["str_col"] == "String"

    def test_scan_missingness(self):
        """Scan detects null counts."""
        df = pl.DataFrame(
            {
                "complete": [1, 2, 3, 4, 5],
                "some_nulls": [1.0, None, 3.0, None, 5.0],
                "all_nulls": pl.Series([None, None, None, None, None], dtype=pl.Float64),
            }
        )
        ws = Workspace()
        ws.load_df(df, name="nulls")

        result = labs.scan(ws)
        missing = {c["colname"]: c["n_missing"] for c in result["columns"]}

        assert missing["complete"] == 0
        assert missing["some_nulls"] == 2
        assert missing["all_nulls"] == 5

    def test_scan_uniqueness(self):
        """Scan reports unique value counts."""
        df = pl.DataFrame(
            {
                "all_unique": [1, 2, 3, 4, 5],
                "some_dupes": ["a", "b", "a", "c", "b"],
                "all_same": [1, 1, 1, 1, 1],
            }
        )
        ws = Workspace()
        ws.load_df(df, name="uniq")

        result = labs.scan(ws)
        unique = {c["colname"]: c["n_unique"] for c in result["columns"]}

        assert unique["all_unique"] == 5
        assert unique["some_dupes"] == 3
        assert unique["all_same"] == 1

    def test_scan_numeric_statistics(self):
        """Scan returns meaningful statistics for numeric columns."""
        df = pl.DataFrame({"values": [10.0, 20.0, 30.0, 40.0, 50.0]})
        ws = Workspace()
        ws.load_df(df, name="nums")

        result = labs.scan(ws)
        col = result["columns"][0]

        assert col["mean"] == 30.0
        assert col["median"] == 30.0
        # DataScan returns min/max as native types for numeric columns
        assert float(col["min"]) == 10.0
        assert float(col["max"]) == 50.0
        assert "stats_of" not in col

    def test_scan_says_text_statistics_are_of_lengths(self):
        """They used to read as the column's own mean, min, and max."""
        ws = Workspace()
        ws.load_df(pl.DataFrame({"region": ["East", "North", "West", "South"]}), name="r")
        col = labs.scan(ws)["columns"][0]
        assert col["stats_of"] == "length" and (col["min"], col["max"]) == (4, 5)

    def test_scan_no_data_raises(self):
        """Scan raises ValueError when no data is loaded."""
        ws = Workspace()
        with pytest.raises(ValueError, match="No active sheet"):
            labs.scan(ws)

    def test_scan_empty_df(self):
        """Scan handles empty DataFrame (no rows)."""
        df = pl.DataFrame({"a": pl.Series([], dtype=pl.Int64)})
        ws = Workspace()
        ws.load_df(df, name="empty")

        result = labs.scan(ws)
        assert result["shape"] == (0, 1)
        assert len(result["columns"]) == 1




class TestScanWorkflows:
    """Scan beside Sweet's own validate and schema_info."""

    def test_scan_then_validate_nulls(self):
        """Scan identifies nulls, validate confirms them."""
        df = pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "email": ["a@b.com", None, "c@d.com", None, "e@f.com"],
            }
        )
        ws = Workspace()
        ws.load_df(df, name="users")

        # Scan detects nulls
        scan = labs.scan(ws)
        email_col = next(c for c in scan["columns"] if c["colname"] == "email")
        assert email_col["n_missing"] == 2

        # Validate confirms
        val = ws.validate(checks=[{"type": "col_vals_not_null", "column": "email"}])
        assert val["steps"][0]["n_failed"] == 2


    def test_schema_info_consistent_with_scan(self):
        """Schema info column names match scan column names."""
        df = pl.DataFrame(
            {
                "a": [1, 2, 3],
                "b": ["x", "y", "z"],
                "c": [1.0, 2.0, 3.0],
            }
        )
        ws = Workspace()
        ws.load_df(df, name="test")

        scan = labs.scan(ws)
        schema = ws.schema_info()

        scan_names = [c["colname"] for c in scan["columns"]]
        schema_names = [c["name"] for c in schema["columns"]]
        assert scan_names == schema_names
