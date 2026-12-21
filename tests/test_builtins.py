"""The plugins that come with Sweet (sweet.builtins): Hugging Face datasets
(``hf://datasets/org/name``) and Kaggle datasets (``kaggle://owner/dataset``), each opening as
a sheet per split or file. The network isn't used: the datasets server's listing, the
Parquet scans, and kagglehub's downloads are stood in for."""

import sys
import types

import polars as pl
import pytest
from click.testing import CliRunner

from sweet import Workspace, cli
from sweet.builtins import huggingface, kaggle
from sweet.core import plugins
from sweet.core.databases import database_format
from sweet.core.sources import open_sources
from sweet.core.table_sets import SOURCES

ROTTEN = "hf://datasets/cornell-movie-review-data/rotten_tomatoes"


@pytest.fixture
def loaded():
    """The plugins, loaded (so what a test stands in for in a built-in's module stays)."""
    plugins.reset()
    plugins.load()
    yield
    plugins.reset()


@pytest.fixture
def hub(loaded, monkeypatch):
    """The datasets server lists these (config, split) pairs, and a scan is of its files."""
    listings = {
        "cornell-movie-review-data/rotten_tomatoes": (  # (As the server lists them)
            ("default", "test"), ("default", "train"), ("default", "validation")
        ),
        "nyu-mll/glue": (("ax", "test"), ("cola", "train"), ("cola", "test")),
    }  # fmt: skip

    def listing(dataset):
        if dataset not in listings:
            raise OSError("HTTP Error 404")
        return listings[dataset]

    monkeypatch.setattr(huggingface, "_listing", listing)
    monkeypatch.setattr(huggingface, "_scan", lambda files: pl.LazyFrame({"files": [files]}))


def files_of(opened):
    return {o.name: o.frame.lazy().collect()["files"].item() for o in opened}


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------


def test_sweets_plugins_load_first(loaded):
    huggingface_, kaggle_ = plugins.plugins()[:2]
    assert (huggingface_.name, kaggle_.name) == ("huggingface", "kaggle")
    assert huggingface_.builtin and huggingface_.loaded and huggingface_.dist == "sweet-data"
    assert huggingface_.adds() == {"sources": ["hf"]} and kaggle_.adds() == {"sources": ["kaggle"]}
    assert SOURCES.owner("hf") == "huggingface"


def test_sweets_plugins_load_with_plugins_off(monkeypatch):
    monkeypatch.setenv("SWEET_PLUGINS", "0")
    plugins.reset()
    assert "hf" in SOURCES and "kaggle" in SOURCES
    plugins.reset()


def test_reset_registers_them_again(loaded):
    plugins.reset()
    assert "hf" in SOURCES and SOURCES.owner("hf") == "huggingface"
    assert SOURCES.get("hf").open is huggingface.open_dataset  # (The module, reloaded)


def test_one_that_fails_is_a_bug_in_sweet(monkeypatch):
    monkeypatch.setitem(plugins.BUILTINS, "nope", "sweet.builtins.not_a_module")
    plugins.reset()
    nope = plugins.get("nope")
    assert nope.state == "failed" and nope.builtin
    assert nope.error.startswith("ModuleNotFoundError")
    assert nope.hint == "It's a bug in Sweet: please report it"
    plugins.reset()


def test_a_pipeline_using_one_needs_only_sweet(loaded, hub):
    ws = Workspace()
    ws.read(ROTTEN, table="train")
    assert "requires" not in ws.pipeline().to_dict()


def test_doctor_says_what_kaggle_needs(loaded, monkeypatch):
    monkeypatch.setattr(plugins, "_installed", lambda name: name != "kagglehub")
    result = CliRunner().invoke(cli.main, ["plugins", "doctor"])
    assert result.exit_code == 0  # (A note, not a problem)
    assert (
        "  ✓ kaggle (built in)\n      sources: kaggle\n"
        "      · It needs kagglehub, which isn't installed: pip install 'sweet-data[kaggle]'\n"
    ) in result.output


# -----------------------------------------------------------------------------
# Hugging Face
# -----------------------------------------------------------------------------


def test_the_urls_that_name_a_dataset():
    assert huggingface.dataset_of(ROTTEN) == ("cornell-movie-review-data/rotten_tomatoes", None)
    assert huggingface.dataset_of("hf://datasets/nyu-mll/glue?config=cola") == (
        "nyu-mll/glue", "cola"
    )  # fmt: skip
    assert huggingface.dataset_of("hf://datasets/squad") == ("squad", None)
    for files in ("hf://datasets/org/name/data/train.parquet", "hf://datasets/org/name/*.csv",
                  "hf://datasets/org/name@~parquet", "hf://spaces/org/name", "s3://a/b"):  # fmt: skip
        assert huggingface.dataset_of(files) is None
    # (A file in a dataset is read as files are)
    assert database_format("hf://datasets/org/name/data/train.parquet") is None
    assert database_format(ROTTEN) == "hf"


def test_a_dataset_opens_as_a_sheet_per_split(hub):
    opened = open_sources(ROTTEN)
    assert [o.name for o in opened] == ["train", "validation", "test"]  # (Not as listed)
    assert all(o.lazy for o in opened)  # (Nothing's read until it's asked for)
    assert opened[0].source == {"uri": ROTTEN, "format": "hf", "table": "train"}
    assert files_of(opened)["test"] == (
        "hf://datasets/cornell-movie-review-data/rotten_tomatoes@~parquet/default/test/*.parquet"
    )


def test_a_config_is_picked(hub):
    # (With no "default" config, the first)
    assert files_of(open_sources("hf://datasets/nyu-mll/glue")) == {
        "test": "hf://datasets/nyu-mll/glue@~parquet/ax/test/*.parquet"
    }
    assert files_of(open_sources("hf://datasets/nyu-mll/glue?config=cola")) == {
        "train": "hf://datasets/nyu-mll/glue@~parquet/cola/train/*.parquet",
        "test": "hf://datasets/nyu-mll/glue@~parquet/cola/test/*.parquet",
    }
    with pytest.raises(ValueError, match=r"nyu-mll/glue has no config 'mnli' \(it has: ax, cola\)"):
        open_sources("hf://datasets/nyu-mll/glue?config=mnli")


def test_an_unlisted_dataset_opens_whole(hub):
    assert files_of(open_sources("hf://datasets/me/private")) == {
        "private": "hf://datasets/me/private/**/*.parquet"
    }


def test_a_splits_script_scans_its_files(hub):
    ws = Workspace()
    ws.read("hf://datasets/nyu-mll/glue?config=cola", table="test")
    script = ws.pipeline().to_polars_script()
    assert 'df = pl.scan_parquet("hf://datasets/nyu-mll/glue@~parquet/cola/test/*.parquet")' in (
        script
    )
    assert "import sweet" not in script
    ws.read("hf://datasets/me/private")
    assert 'pl.scan_parquet("hf://datasets/me/private/**/*.parquet").collect()' in (
        ws.pipeline().to_polars_script()
    )


def test_query_database_over_the_splits(hub):
    ws = Workspace()
    ws.read(ROTTEN)
    ws.query_database("SELECT count(*) AS n FROM train JOIN test USING (files)")
    assert ws.df["n"].item() == 0  # (Each split's stand-in scan is of its own files)


# -----------------------------------------------------------------------------
# Kaggle
# -----------------------------------------------------------------------------


@pytest.fixture
def downloads(loaded, monkeypatch, tmp_path):
    """kagglehub, as it downloads a dataset of a CSV, a Parquet file, and a README."""
    root = tmp_path / "kagglehub" / "datasets" / "uciml" / "iris"
    (root / "more").mkdir(parents=True)
    pl.DataFrame({"species": ["setosa", "virginica"], "petal": [1.4, 5.5]}).write_csv(
        root / "Iris.csv"
    )
    pl.DataFrame({"x": [1, 2, 3]}).write_parquet(root / "more" / "x.parquet")
    (root / "README.md").write_text("# Iris\n")
    asked = []

    def dataset_download(handle, path=None, **kw):
        asked.append((handle, path))
        return str(root / path) if path else str(root)

    hub = types.ModuleType("kagglehub")
    hub.dataset_download = dataset_download
    monkeypatch.setitem(sys.modules, "kagglehub", hub)
    return asked


def test_a_kaggle_dataset_opens_as_a_sheet_per_file(downloads):
    iris, more = open_sources("kaggle://uciml/iris")
    assert (iris.name, more.name) == ("Iris.csv", "more/x.parquet")  # (Not the README)
    assert iris.frame["petal"].to_list() == [1.4, 5.5]
    assert iris.source == {"uri": "kaggle://uciml/iris", "format": "kaggle", "table": "Iris.csv"}
    open_sources("kaggle://uciml/iris/versions/2")
    assert downloads == [("uciml/iris", None), ("uciml/iris/versions/2", None)]


def test_a_kaggle_files_script_downloads_it(downloads):
    assert kaggle.code("kaggle://uciml/iris", "Iris.csv") == (
        'pl.read_csv(kagglehub.dataset_download("uciml/iris", path="Iris.csv"))'
    )
    ws = Workspace()
    ws.read("kaggle://uciml/iris", table="more/x.parquet")
    script = ws.pipeline().to_polars_script()
    assert "import kagglehub\n" in script
    assert 'kagglehub.dataset_download("uciml/iris", path="more/x.parquet")' in script
    scope = {}
    exec(compile(script, "pipeline.py", "exec"), scope)
    assert scope["df"]["x"].to_list() == [1, 2, 3]


def test_a_bad_kaggle_url(downloads):
    with pytest.raises(ValueError, match="isn't a Kaggle dataset: write kaggle://owner/dataset"):
        open_sources("kaggle://iris")


def test_kaggle_without_kagglehub(loaded, monkeypatch):
    monkeypatch.setitem(sys.modules, "kagglehub", None)  # (Importing it fails)
    with pytest.raises(ValueError, match=r"needs kagglehub: pip install 'sweet-data\[kaggle\]'"):
        open_sources("kaggle://uciml/iris")
