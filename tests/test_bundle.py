"""Tests for sweet.core.bundle — Shareable workspace bundles."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path

import polars as pl
import pytest

from sweet.core.bundle import (
    BUNDLE_EXTENSION,
    BUNDLE_VERSION,
    inspect_bundle,
    load_bundle,
    save_bundle,
)
from sweet.core.io import READERS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_DF = pl.DataFrame(
    {
        "id": [1, 2, 3],
        "name": ["Alice", "Bob", "Carol"],
        "score": [95.5, 87.3, 76.0],
    }
)

SECOND_DF = pl.DataFrame(
    {
        "product": ["Widget", "Gadget"],
        "price": [9.99, 19.99],
    }
)


@pytest.fixture
def workspace():
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load_df(SAMPLE_DF, name="data")
    return ws


@pytest.fixture
def workspace_with_transforms():
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load_df(SAMPLE_DF, name="data")
    ws.transform("df.filter(pl.col('score') > 80)", description="filter high scores")
    return ws


@pytest.fixture
def multi_sheet_workspace():
    from sweet.core.workspace import Workspace

    ws = Workspace()
    ws.load_df(SAMPLE_DF, name="people")
    ws.load_df(SECOND_DF, name="products")
    ws.switch("people")
    return ws


# ---------------------------------------------------------------------------
# save_bundle
# ---------------------------------------------------------------------------


class TestSaveBundle:
    def test_creates_file(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        assert out.exists()
        assert out.suffix == BUNDLE_EXTENSION

    def test_adds_extension(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        assert out.name == "test.sweet"

    def test_keeps_extension(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test.sweet")
        assert out.name == "test.sweet"

    def test_is_valid_zip(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        assert zipfile.is_zipfile(out)

    def test_contains_manifest(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        with zipfile.ZipFile(out, "r") as zf:
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["bundle_version"] == BUNDLE_VERSION
            assert len(manifest["sheets"]) == 1
            assert manifest["sheets"][0]["name"] == "data"

    def test_contains_data(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        with zipfile.ZipFile(out, "r") as zf:
            assert "data/data.parquet" in zf.namelist()

    def test_contains_transforms(self, workspace_with_transforms, tmp_path):
        out = save_bundle(workspace_with_transforms, tmp_path / "test")
        with zipfile.ZipFile(out, "r") as zf:
            transforms = json.loads(zf.read("transforms.json"))
            assert "data" in transforms
            assert len(transforms["data"]) > 0

    def test_contains_journal(self, workspace_with_transforms, tmp_path):
        out = save_bundle(workspace_with_transforms, tmp_path / "test")
        with zipfile.ZipFile(out, "r") as zf:
            journal = json.loads(zf.read("journal.json"))
            assert len(journal) > 0

    def test_no_journal_option(self, workspace_with_transforms, tmp_path):
        out = save_bundle(workspace_with_transforms, tmp_path / "test", include_journal=False)
        with zipfile.ZipFile(out, "r") as zf:
            journal = json.loads(zf.read("journal.json"))
            assert len(journal) == 0

    def test_description(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test", description="My analysis")
        with zipfile.ZipFile(out, "r") as zf:
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["description"] == "My analysis"

    def test_multi_sheet(self, multi_sheet_workspace, tmp_path):
        out = save_bundle(multi_sheet_workspace, tmp_path / "test")
        with zipfile.ZipFile(out, "r") as zf:
            manifest = json.loads(zf.read("manifest.json"))
            assert len(manifest["sheets"]) == 2
            names = {s["name"] for s in manifest["sheets"]}
            assert names == {"people", "products"}

    def test_empty_workspace_raises(self, tmp_path):
        from sweet.core.workspace import Workspace

        ws = Workspace()
        with pytest.raises(ValueError, match="no sheets"):
            save_bundle(ws, tmp_path / "test")


# ---------------------------------------------------------------------------
# load_bundle
# ---------------------------------------------------------------------------


class TestLoadBundle:
    def test_roundtrip(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        bundle = load_bundle(out)
        assert "data" in bundle["sheets"]
        assert bundle["sheets"]["data"].equals(SAMPLE_DF)

    def test_roundtrip_with_transforms(self, workspace_with_transforms, tmp_path):
        out = save_bundle(workspace_with_transforms, tmp_path / "test")
        bundle = load_bundle(out)
        assert len(bundle["transforms"]["data"]) > 0

    def test_roundtrip_multi_sheet(self, multi_sheet_workspace, tmp_path):
        out = save_bundle(multi_sheet_workspace, tmp_path / "test")
        bundle = load_bundle(out)
        assert len(bundle["sheets"]) == 2
        assert "people" in bundle["sheets"]
        assert "products" in bundle["sheets"]

    def test_manifest_preserved(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test", description="Test bundle")
        bundle = load_bundle(out)
        assert bundle["manifest"]["description"] == "Test bundle"

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_bundle(tmp_path / "nonexistent.sweet")

    def test_invalid_zip(self, tmp_path):
        bad_file = tmp_path / "bad.sweet"
        bad_file.write_text("not a zip file")
        with pytest.raises(ValueError, match="Invalid"):
            load_bundle(bad_file)

    def test_journal_preserved(self, workspace_with_transforms, tmp_path):
        out = save_bundle(workspace_with_transforms, tmp_path / "test")
        bundle = load_bundle(out)
        assert len(bundle["journal"]) > 0
        assert "kind" in bundle["journal"][0]


# ---------------------------------------------------------------------------
# inspect_bundle
# ---------------------------------------------------------------------------


class TestInspectBundle:
    def test_inspect_metadata(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test", description="Inspectable")
        info = inspect_bundle(out)
        assert info["manifest"]["description"] == "Inspectable"
        assert info["file_size"] > 0

    def test_inspect_data_sizes(self, workspace, tmp_path):
        out = save_bundle(workspace, tmp_path / "test")
        info = inspect_bundle(out)
        assert "data" in info["data_sizes"]
        assert info["data_sizes"]["data"] > 0

    def test_inspect_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            inspect_bundle(tmp_path / "missing.sweet")


# ---------------------------------------------------------------------------
# Workspace integration
# ---------------------------------------------------------------------------


class TestWorkspaceBundle:
    def test_workspace_save(self, workspace, tmp_path):
        result = workspace.save(tmp_path / "ws-bundle")
        assert result.exists()
        assert result.suffix == ".sweet"

    def test_workspace_open(self, workspace, tmp_path):
        from sweet.core.workspace import Workspace

        workspace.save(tmp_path / "ws-bundle")
        restored = Workspace.open(tmp_path / "ws-bundle.sweet")
        assert restored.sheet_names == workspace.sheet_names
        assert restored.current_sheet_name == workspace.current_sheet_name
        assert restored.df.equals(workspace.df)

    def test_workspace_open_with_transforms(self, workspace_with_transforms, tmp_path):
        from sweet.core.workspace import Workspace

        workspace_with_transforms.save(tmp_path / "ws-bundle")
        restored = Workspace.open(tmp_path / "ws-bundle.sweet")
        # Transform steps should be restored
        sheet = restored._workbook.sheets["data"]
        assert len(sheet.transform_steps) > 0

    def test_workspace_open_multi_sheet(self, multi_sheet_workspace, tmp_path):
        from sweet.core.workspace import Workspace

        multi_sheet_workspace.save(tmp_path / "ws-bundle")
        restored = Workspace.open(tmp_path / "ws-bundle.sweet")
        assert set(restored.sheet_names) == {"people", "products"}
        assert restored.current_sheet_name == "people"

    def test_workspace_inspect_bundle(self, workspace, tmp_path):
        from sweet.core.workspace import Workspace

        workspace.save(tmp_path / "info-bundle")
        info = Workspace.inspect_bundle(tmp_path / "info-bundle.sweet")
        assert info["manifest"]["bundle_version"] == BUNDLE_VERSION
        assert info["file_size"] > 0

    def test_roundtrip_data_integrity(self, tmp_path):
        """Verify data survives save → open cycle exactly."""
        from sweet.core.workspace import Workspace

        original = Workspace()
        df = pl.DataFrame(
            {
                "int_col": [1, 2, None],
                "float_col": [1.5, None, 3.5],
                "str_col": ["hello", "world", None],
                "bool_col": [True, False, True],
            }
        )
        original.load_df(df, name="mixed_types")
        original.save(tmp_path / "integrity")

        restored = Workspace.open(tmp_path / "integrity.sweet")
        assert restored.df.equals(df)


@pytest.mark.parametrize("existing", [False, True])
def test_interrupted_bundle_write_leaves_destination_untouched(
    multi_sheet_workspace, tmp_path, monkeypatch, existing
):
    path = tmp_path / "analysis.sweet"
    if existing:
        save_bundle(multi_sheet_workspace, path, description="last good save")
        previous = path.read_bytes()

    write_parquet = pl.DataFrame.write_parquet

    def fail_on_products(frame, *args, **kwargs):
        if "product" in frame.columns:
            raise OSError("simulated write failure on the second sheet")
        return write_parquet(frame, *args, **kwargs)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fail_on_products)
    with pytest.raises(OSError, match="second sheet"):
        save_bundle(multi_sheet_workspace, path, description="incomplete")
    if existing:
        assert path.read_bytes() == previous
        assert load_bundle(path)["sheets"]["products"].equals(SECOND_DF)
    assert list(tmp_path.iterdir()) == ([path] if existing else [])


def test_successful_replacement(workspace, tmp_path):
    path = workspace.save(tmp_path / "analysis", description="first")
    workspace.load_df(SECOND_DF, name="products")
    assert workspace.save(path, description="second") == path
    bundle = load_bundle(path)
    assert bundle["manifest"]["description"] == "second"
    assert bundle["sheets"]["products"].equals(SECOND_DF)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("read", [load_bundle, inspect_bundle])
@pytest.mark.parametrize("problem", ["missing", "extra", "duplicate member", "duplicate sheet"])
def test_bundle_rejects_inconsistent_sheet_inventory(workspace, tmp_path, read, problem):
    # Use a valid ZIP with an inconsistent inventory, not a damaged ZIP header.
    original = workspace.save(tmp_path / "original")
    path = tmp_path / "incomplete.sweet"
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(path, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if problem == "missing" and name == "data/data.parquet":
                continue
            if problem == "duplicate sheet" and name == "manifest.json":
                manifest = json.loads(data)
                manifest["sheets"].append(manifest["sheets"][0])
                data = json.dumps(manifest).encode()
            dst.writestr(name, data)
        if problem == "extra":
            dst.writestr("data/other.parquet", src.read("data/data.parquet"))
        if problem == "duplicate member":
            with pytest.warns(UserWarning, match="Duplicate name"):
                dst.writestr("data/data.parquet", src.read("data/data.parquet"))

    with pytest.raises(ValueError, match="Invalid .sweet bundle"):
        read(path)


def test_inspect_valid_legacy_bundle_without_reading_sheet_data(tmp_path, monkeypatch):
    from io import BytesIO

    # Build a v1 archive without the current writer or the optional journal/tables.
    path = tmp_path / "old.sweet"
    name = "prices/2026"
    buf = BytesIO()
    SECOND_DF.write_parquet(buf)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data/" + name + ".parquet", buf.getvalue())
        archive.writestr("manifest.json", json.dumps({
            "bundle_version": 1, "sheets": [{"name": name}], "current_sheet": name,
        }))
        archive.writestr("transforms.json", "{}")
    assert load_bundle(path)["sheets"][name].equals(SECOND_DF)

    original_read = zipfile.ZipFile.read

    def metadata_only(archive, member, *args, **kwargs):
        assert member == "manifest.json"
        return original_read(archive, member, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", metadata_only)
    assert inspect_bundle(path)["data_sizes"] == {name: buf.tell()}


@pytest.mark.skipif(os.name != "nt", reason="Windows prohibits replacing an open file")
def test_save_while_destination_is_open_on_windows(workspace, tmp_path):
    path = workspace.save(tmp_path / "in-use", description="first")
    with path.open("rb") as reader:
        previous = reader.read()
        with pytest.raises(PermissionError):
            workspace.save(path, description="attempted replacement")
    assert path.read_bytes() == previous
    assert inspect_bundle(path)["manifest"]["description"] == "first"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("read", [load_bundle, inspect_bundle])
@pytest.mark.parametrize(
    "name", ["manifest.json", "transforms.json", "journal.json", "tables.json", "plots.json"]
)
def test_rejects_duplicate_metadata(workspace, tmp_path, read, name):
    path = workspace.save(tmp_path / "ambiguous")
    with zipfile.ZipFile(path, "a") as archive:
        # (A bundle has tables.json and plots.json only if a sheet has table steps or a plot)
        if name not in archive.namelist():
            archive.writestr(name, "{}")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr(name, archive.read(name))
    with pytest.raises(ValueError, match=r"Invalid \.sweet bundle: duplicate metadata"):
        read(path)


@pytest.mark.parametrize("dropped", [["transforms.json"], ["manifest.json", "transforms.json"]])
def test_inspection_rejects_missing_required_metadata(workspace, tmp_path, dropped):
    path = workspace.save(tmp_path / "original")
    incomplete = tmp_path / "incomplete.sweet"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(incomplete, "w") as dst:
        for name in src.namelist():
            if name not in dropped:
                dst.writestr(name, src.read(name))
    with pytest.raises(ValueError, match=f"missing {', '.join(dropped)}$"):
        inspect_bundle(incomplete)


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode and symlink semantics")
def test_atomic_save_preserves_an_existing_symlink_and_target_mode(workspace, tmp_path):
    target = workspace.save(tmp_path / "target", description="before")
    target.chmod(0o640)
    link = tmp_path / "alias.sweet"
    link.symlink_to(target.name)
    assert workspace.save(link, description="updated") == link
    assert link.is_symlink()
    assert target.stat().st_mode & 0o777 == 0o640
    assert load_bundle(target)["manifest"]["description"] == "updated"


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
def test_a_new_bundle_has_the_mode_a_new_file_gets(workspace, tmp_path):
    """0o666 less the umask, as when the bundle was written in place (a temporary file's is
    0o600, which made a bundle for sharing its owner's alone)."""
    umask = os.umask(0o027)
    try:
        path = workspace.save(tmp_path / "shared")
    finally:
        os.umask(umask)
    assert path.stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(os.name == "nt", reason="POSIX special files")
def test_atomic_save_does_not_replace_special_files(workspace, tmp_path):
    import stat

    path = tmp_path / "pipe.sweet"
    os.mkfifo(path)
    with pytest.raises(OSError, match="not a regular file"):
        workspace.save(path)
    assert stat.S_ISFIFO(path.stat().st_mode)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name == "nt", reason="POSIX file replacement semantics")
def test_atomic_save_respects_read_only_destination(workspace, tmp_path):
    path = workspace.save(tmp_path / "read-only", description="before")
    original = path.read_bytes()
    path.chmod(0o400)
    try:
        if os.access(path, os.W_OK):
            pytest.skip("current user is exempt from write permission checks")
        with pytest.raises(PermissionError):
            workspace.save(path, description="cannot write")
        assert path.read_bytes() == original
        assert list(tmp_path.iterdir()) == [path]
    finally:
        path.chmod(0o600)


# ---------------------------------------------------------------------------
# A bundle's steps, opened again (and read as a file of tables)
# ---------------------------------------------------------------------------


def test_a_bundle_keeps_the_data_from_before_the_steps(tmp_path):
    """Its steps can be edited once it's opened: they're applied to the data from before
    them, not again to their result."""
    from sweet.core.workspace import Workspace

    pl.DataFrame({"score": [95, 70, 88]}).write_csv(tmp_path / "scores.csv")
    ws = Workspace()
    ws.read(str(tmp_path / "scores.csv"))
    ws.do("filter score > 80")
    ws.save(tmp_path / "scores")
    bundle = load_bundle(tmp_path / "scores.sweet")
    assert bundle["bases"]["scores"]["score"].to_list() == [95, 70, 88]
    assert bundle["manifest"]["sheets"][0]["source"]["format"] == "csv"

    restored = Workspace.open(tmp_path / "scores.sweet")
    assert restored.df["score"].to_list() == [95, 88]
    assert restored.pipeline().source["path"] == str(tmp_path / "scores.csv")
    restored.edit_steps([])
    assert restored.df["score"].to_list() == [95, 70, 88]
    restored.undo()
    restored.do("filter score > 90")  # (On the filter's result, as before it was saved)
    assert restored.df["score"].to_list() == [95]


def test_an_older_bundle_keeps_its_steps_as_a_record(workspace_with_transforms, tmp_path):
    from sweet.core.workspace import Workspace

    path = workspace_with_transforms.save(tmp_path / "new")
    old = tmp_path / "old.sweet"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(old, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == "manifest.json":
                manifest = json.loads(data)
                for sheet in manifest["sheets"]:
                    sheet.pop("base", None)
                data = json.dumps(manifest).encode()
            if not name.startswith("base/"):
                dst.writestr(name, data)
    restored = Workspace.open(old)
    assert len(restored.steps()) == 1 and restored.df.height == 2
    with pytest.raises(ValueError, match="can't be replayed or edited"):
        restored.edit_steps([])


def test_a_bundle_without_the_base_it_declares_is_invalid(workspace_with_transforms, tmp_path):
    path = workspace_with_transforms.save(tmp_path / "new")
    broken = tmp_path / "broken.sweet"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(broken, "w") as dst:
        for name in src.namelist():
            if not name.startswith("base/"):
                dst.writestr(name, src.read(name))
    with pytest.raises(ValueError, match="missing base for sheet 'data'"):
        load_bundle(broken)


def test_reading_a_bundle_adds_its_sheets(multi_sheet_workspace, tmp_path):
    """`read_sheets` opens a bundle's sheets beside those open, each with a name of its own,
    and makes the one it was saved on active."""
    from sweet.core.workspace import Workspace

    multi_sheet_workspace._workbook.set_current_sheet("products")
    path = multi_sheet_workspace.save(tmp_path / "shop")
    ws = Workspace()
    ws.load_df(SAMPLE_DF, name="people")
    assert ws.read_sheets(path) == ["people_2", "products"]
    assert ws.current_sheet_name == "products"
    assert ws.read_sheets(path, table="people")[0] == "people_3"  # (Just its data)


def test_a_bundle_reads_as_a_file_of_tables(multi_sheet_workspace, tmp_path):
    from sweet.core.sources import ManyTables, open_source, open_sources

    path = multi_sheet_workspace.save(tmp_path / "shop")
    opened = open_sources(str(path))
    assert [o.name for o in opened] == ["people", "products"]
    assert opened[1].frame.equals(SECOND_DF)
    with pytest.raises(ManyTables, match=r"has 2 tables \(people, products\): pick one"):
        open_source(str(path))
    code = READERS.get("sweet").code(str(path), "products")  # (A script's, with its import)
    assert eval(code, {"pl": pl, "zipfile": zipfile}).equals(SECOND_DF)
