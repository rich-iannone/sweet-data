"""The labs features, as functions of a `Workspace`: what were its methods before they moved
out of Sweet (`ws.semantic_types()` is now `semantic_types(ws)`).

Their changes to a sheet go through the workspace as Sweet's own do, journaled and undoable:
an imputation, an added column, or a recipe's result is a manual step (it can't be replayed,
and a pipeline with it says so), and synthetic data or a join is a new sheet.
"""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from typing import Any

import polars as pl

from sweet.core.workspace import Workspace

# (Each workspace's conventions, once loaded)
_CONVENTIONS: weakref.WeakKeyDictionary[Workspace, Any] = weakref.WeakKeyDictionary()


def _data(ws: Workspace) -> pl.DataFrame:
    """The active sheet's data, or a ValueError if there isn't any."""
    sheet = ws._require_active_sheet()
    if sheet.df is None:
        raise ValueError("No data loaded in active sheet")
    return sheet.df


def _sheets(ws: Workspace) -> dict[str, pl.DataFrame]:
    return {name: sheet.df for name, sheet in ws._workbook.sheets.items() if sheet.df is not None}


# -----------------------------------------------------------------------------
# Profiles
# -----------------------------------------------------------------------------


def scan(ws: Workspace) -> dict[str, Any]:
    """Deep statistical profile of the active sheet via Pointblank DataScan.

    Returns a per-column summary including types, missingness, uniqueness,
    descriptive statistics (mean, median, std, quartiles, min, max),
    and sample values. A text column's statistics are of its values' lengths: it
    says so with `"stats_of": "length"`.

    Returns:
        Dictionary with keys: name, shape, columns (list of per-column dicts).

    Raises:
        ValueError: If no sheet is active or no data loaded.
    """
    from pointblank import DataScan

    df = _data(ws)
    name = ws.current_sheet_name
    raw = json.loads(DataScan(df, tbl_name=name).to_json())

    # Flatten each column's nested statistics into one dict per column
    columns = []
    for col in raw.get("columns", []):
        col_info: dict[str, Any] = {k: v for k, v in col.items() if k != "statistics"}
        col_info.update(col.get("statistics") or {})
        dtype = df.schema.get(col_info.get("colname", ""))
        if dtype == pl.String and "mean" in col_info:
            col_info["stats_of"] = "length"  # (DataScan's statistics of text)
        columns.append(col_info)

    return {"name": name, "shape": df.shape, "columns": columns}


def semantic_types(ws: Workspace, *, min_confidence: float = 0.0) -> list[dict[str, Any]]:
    """Infer semantic types for all columns in the active sheet.

    Uses column name patterns and content analysis to determine what
    each column represents (identifier, email, currency, etc.).

    Args:
        min_confidence: Only include results with confidence >= this value.

    Returns:
        List of dicts with keys: column, semantic_type, confidence, reasoning.
    """
    from .semantics import infer_semantic_types

    return [
        {
            "column": r.column,
            "semantic_type": r.semantic_type.value,
            "confidence": r.confidence,
            "reasoning": r.reasoning,
        }
        for r in infer_semantic_types(_data(ws))
        if r.confidence >= min_confidence
    ]


def explain_anomalies(
    ws: Workspace,
    *,
    z_threshold: float = 3.0,
    iqr_factor: float = 1.5,
    null_cluster_threshold: float = 0.10,
) -> list[dict[str, Any]]:
    """Detect and explain anomalies in the active sheet.

    Returns a list of anomaly dicts with keys: column, kind, severity,
    description, rows, values, stats, explanation.
    """
    from .anomalies import explain_anomalies as explain

    results = explain(
        _data(ws),
        z_threshold=z_threshold,
        iqr_factor=iqr_factor,
        null_cluster_threshold=null_cluster_threshold,
    )
    return [a.to_dict() for a in results]


# -----------------------------------------------------------------------------
# Joins across sheets
# -----------------------------------------------------------------------------


def detect_relationships(ws: Workspace) -> dict[str, Any]:
    """Detect potential join keys across sheets in the workspace.

    Analyzes column names, types, and cardinality to find columns that
    likely represent foreign-key relationships between sheets.

    Returns:
        Dictionary with keys: relationships (list of dicts with
        sheet_a, column_a, sheet_b, column_b, relationship_type, confidence).

    Raises:
        ValueError: If fewer than 2 sheets are loaded.
    """
    sheets = ws._workbook.get_sheet_names()

    if len(sheets) < 2:
        raise ValueError("Need at least 2 sheets to detect relationships")

    relationships: list[dict[str, Any]] = []

    # Collect column metadata per sheet
    frames: dict[str, pl.DataFrame] = {}
    sheet_cols: dict[str, dict[str, dict[str, Any]]] = {}
    for sheet_name in sheets:
        df = ws._workbook.sheets[sheet_name].df
        if df is None or df.height == 0:
            continue
        frames[sheet_name] = df
        cols_info: dict[str, dict[str, Any]] = {}
        for col_name in df.columns:
            col = df[col_name]
            cols_info[col_name] = {
                "dtype": col.dtype,
                "n_unique": col.n_unique(),
                "null_pct": col.null_count() / df.height,
                "is_unique": col.n_unique() == df.height,
            }
        sheet_cols[sheet_name] = cols_info

    sheet_names_list = list(sheet_cols.keys())

    # Compare pairs of sheets
    for i, sheet_a in enumerate(sheet_names_list):
        for sheet_b in sheet_names_list[i + 1 :]:
            cols_a = sheet_cols[sheet_a]
            cols_b = sheet_cols[sheet_b]

            for col_a_name, col_a_info in cols_a.items():
                for col_b_name, col_b_info in cols_b.items():
                    # Must be same base dtype
                    if col_a_info["dtype"] != col_b_info["dtype"]:
                        continue

                    confidence = 0.0

                    # Name similarity (exact match or common FK patterns)
                    if col_a_name == col_b_name:
                        confidence += 0.4
                    elif col_a_name.endswith("_id") and col_a_name[:-3] in sheet_b.lower():
                        confidence += 0.5
                    elif col_b_name.endswith("_id") and col_b_name[:-3] in sheet_a.lower():
                        confidence += 0.5
                    elif col_a_name in col_b_name or col_b_name in col_a_name:
                        confidence += 0.2

                    if confidence == 0.0:
                        continue

                    # One side is unique (potential PK)
                    if col_a_info["is_unique"] or col_b_info["is_unique"]:
                        confidence += 0.3

                    # Low null percentage
                    if col_a_info["null_pct"] < 0.05 and col_b_info["null_pct"] < 0.05:
                        confidence += 0.1

                    # Value overlap check (sample-based)
                    if confidence >= 0.4:
                        vals_a = set(frames[sheet_a][col_a_name].drop_nulls().head(200).to_list())
                        vals_b = set(frames[sheet_b][col_b_name].drop_nulls().head(200).to_list())
                        if vals_a and vals_b:
                            overlap = len(vals_a & vals_b) / min(len(vals_a), len(vals_b))
                            confidence += overlap * 0.3

                    if confidence >= 0.5:
                        # Determine relationship type
                        if col_a_info["is_unique"] and col_b_info["is_unique"]:
                            rel_type = "one-to-one"
                        elif col_a_info["is_unique"]:
                            rel_type = "one-to-many"
                        elif col_b_info["is_unique"]:
                            rel_type = "many-to-one"
                        else:
                            rel_type = "many-to-many"

                        relationships.append(
                            {
                                "sheet_a": sheet_a,
                                "column_a": col_a_name,
                                "sheet_b": sheet_b,
                                "column_b": col_b_name,
                                "relationship_type": rel_type,
                                "confidence": round(min(confidence, 1.0), 3),
                            }
                        )

    # Sort by confidence descending
    relationships.sort(key=lambda r: r["confidence"], reverse=True)

    return {"relationships": relationships}


def discover_joins(
    ws: Workspace, *, min_confidence: float = 0.6, min_overlap: float = 0.3
) -> list[dict[str, Any]]:
    """Discover potential join relationships across loaded sheets.

    Compares columns with matching semantic types and measures value
    overlap to suggest joins.

    Args:
        min_confidence: Minimum semantic confidence for columns to consider.
        min_overlap: Minimum Jaccard overlap to suggest a join.

    Returns:
        List of dicts with keys: left_sheet, left_column, right_sheet,
        right_column, semantic_type, confidence, overlap_ratio, description.
    """
    from .semantics import discover_joins as discover

    sheets = _sheets(ws)
    if len(sheets) < 2:
        return []

    results = discover(sheets, min_confidence=min_confidence, min_overlap=min_overlap)
    return [
        {
            "left_sheet": r.left_sheet,
            "left_column": r.left_column,
            "right_sheet": r.right_sheet,
            "right_column": r.right_column,
            "semantic_type": r.semantic_type.value,
            "confidence": round(r.confidence, 3),
            "overlap_ratio": round(r.overlap_ratio, 3),
            "description": r.description,
        }
        for r in results
    ]


def discover_relationships(
    ws: Workspace, *, min_match_rate: float = 0.5
) -> list[dict[str, Any]]:
    """Discover relationships between columns across all loaded sheets.

    Returns a list of relationship dicts sorted by confidence.
    """
    from .relationships import discover_relationships as discover

    sheets = {name: sheet.df for name, sheet in ws._workbook.sheets.items()}
    return [r.to_dict() for r in discover(sheets, min_match_rate=min_match_rate)]


def suggest_joins(ws: Workspace, *, min_match_rate: float = 0.5) -> list[dict[str, Any]]:
    """Suggest join operations based on discovered relationships.

    Returns a list of join suggestion dicts sorted by confidence.
    """
    from .relationships import suggest_joins as suggest

    sheets = {name: sheet.df for name, sheet in ws._workbook.sheets.items()}
    return [s.to_dict() for s in suggest(sheets, min_match_rate=min_match_rate)]


def auto_join(
    ws: Workspace,
    left_sheet: str,
    right_sheet: str,
    *,
    min_match_rate: float = 0.5,
    join_type: str | None = None,
    target_name: str | None = None,
) -> Workspace:
    """Automatically join two sheets by discovering the best join key.

    Creates a new sheet with the join result, and makes it the active one.

    Args:
        left_sheet: Name of the left sheet.
        right_sheet: Name of the right sheet.
        min_match_rate: Minimum overlap fraction for key discovery.
        join_type: Override join type ("inner", "left").
        target_name: Name for the resulting sheet (default: left_right_joined).

    Returns:
        The workspace (with new joined sheet as active).

    Raises:
        ValueError: If sheets not found or no join key discovered.
    """
    for name in (left_sheet, right_sheet):
        if name not in ws._workbook.sheets:
            raise ValueError(f"Sheet not found: {name!r}")

    from .relationships import auto_join as join

    result_df, _ = join(
        ws._workbook.sheets[left_sheet].df,
        ws._workbook.sheets[right_sheet].df,
        left_name=left_sheet,
        right_name=right_sheet,
        min_match_rate=min_match_rate,
        join_type=join_type,
    )

    name = target_name or f"{left_sheet}_{right_sheet}_joined"
    ws.load_df(result_df, name=name)
    ws.switch(name)
    return ws


# -----------------------------------------------------------------------------
# Synthesis and augmentation
# -----------------------------------------------------------------------------


def synthesize(ws: Workspace, rows: int = 1000, *, seed: int | None = None) -> Workspace:
    """Generate synthetic data matching the active sheet's schema and profile.

    Creates a new sheet named ``<current>_synthetic`` with realistic
    fake data that mirrors the distributions of the original.

    Args:
        rows: Number of rows to generate.
        seed: Random seed for reproducibility.

    Returns:
        The workspace (with the new synthetic sheet active).
    """
    from .synthesis import synthesize as make

    synthetic_df = make(_data(ws), rows=rows, seed=seed)
    name = f"{ws.current_sheet_name}_synthetic"
    ws.load_df(synthetic_df, name=name)
    ws.switch(name)
    return ws


def impute(ws: Workspace, column: str, *, method: str = "median") -> Workspace:
    """Fill null values in a column using the specified strategy.

    Args:
        column: Column name to impute.
        method: One of "mean", "median", "mode", "forward",
            "backward", "zero", "interpolate".

    Returns:
        The workspace (with imputed data in the active sheet).
    """
    from .synthesis import impute as fill

    new_df = fill(_data(ws), column, method=method)
    return ws.record_manual(new_df, description=f"Impute {column}'s nulls ({method})")


#: The columns `augment` adds, by kind
AUGMENTS = ("fill_rate", "row_hash", "row_number")


def augment(ws: Workspace, kind: str) -> Workspace:
    """Add a derived column to the active sheet.

    Args:
        kind: Augmentation type — "fill_rate", "row_hash", or
            "row_number".

    Returns:
        The workspace (with the new column added).
    """
    from . import synthesis

    if kind not in AUGMENTS:
        raise ValueError(
            f"Unknown augmentation kind '{kind}'. Valid: {', '.join(AUGMENTS)}"
        )
    new_df = getattr(synthesis, f"augment_{kind}")(_data(ws))
    return ws.record_manual(new_df, description=f"Add a {kind} column")


# -----------------------------------------------------------------------------
# Team conventions
# -----------------------------------------------------------------------------


def load_conventions(ws: Workspace, path: str | Path | None = None) -> Workspace:
    """Load team conventions from a YAML file, for `check_conventions`.

    If no path is given, searches for ``.sweet/conventions.yaml``
    walking up from the current directory.

    Args:
        path: Explicit path to conventions YAML, or None to auto-discover.

    Returns:
        The workspace.

    Raises:
        FileNotFoundError: If no conventions file is found.
    """
    from .conventions import find_conventions_file
    from .conventions import load_conventions as load

    if path is None:
        path = find_conventions_file()
        if path is None:
            raise FileNotFoundError(
                "No .sweet/conventions.yaml found. Use 'sweet conventions init' to create one."
            )

    _CONVENTIONS[ws] = load(path)
    return ws


def check_conventions(ws: Workspace, *, sheet_name: str | None = None) -> list[dict[str, Any]]:
    """Validate the active sheet against loaded conventions.

    Args:
        sheet_name: Override sheet name for validation (defaults to current).

    Returns:
        List of violation dicts with keys: rule, message, column, sheet, severity.

    Raises:
        ValueError: If no conventions have been loaded.
    """
    df = _data(ws)
    conventions = _CONVENTIONS.get(ws)
    if conventions is None:
        raise ValueError("No conventions loaded. Call load_conventions() first.")

    from .conventions import validate

    name = sheet_name or ws.current_sheet_name or ""
    return [
        {
            "rule": v.rule,
            "message": v.message,
            "column": v.column,
            "sheet": v.sheet,
            "severity": v.severity,
        }
        for v in validate(df, conventions, sheet_name=name)
    ]


# -----------------------------------------------------------------------------
# Natural language
# -----------------------------------------------------------------------------


def nl_translate(ws: Workspace | None, text: str) -> dict[str, Any] | None:
    """Translate natural language to a Polars expression without applying it.

    Useful for previewing what would be executed. (The workspace isn't needed.)

    Args:
        text: Natural language description of the operation.

    Returns:
        Dict with keys: expression, description, confidence, operation.
        None if no translation is possible.
    """
    from .nl import translate

    result = translate(text)
    if result is None:
        return None
    return {
        "expression": result.expression,
        "description": result.description,
        "confidence": result.confidence,
        "operation": result.operation,
    }


def nl_transform(ws: Workspace, text: str) -> Workspace:
    """Apply a transformation described in natural language.

    Translates the text into a Polars expression and applies it
    to the active sheet.

    Args:
        text: Natural language description of the operation.

    Returns:
        The workspace (with the transform applied).

    Raises:
        ValueError: If the text cannot be translated to an expression.
    """
    from .nl import translate

    ws._require_active_sheet()
    result = translate(text)
    if result is None:
        raise ValueError(f"Could not translate to a Polars expression: {text!r}")
    return ws.transform(result.expression, description=text)


def nl_pipeline(ws: Workspace, text: str) -> Workspace:
    """Apply multiple transformations described in natural language.

    Splits on 'then', ';', or numbered steps and applies each in order.

    Args:
        text: Natural language with one or more operations.

    Returns:
        The workspace (with all translatable transforms applied).

    Raises:
        ValueError: If no operations could be translated.
    """
    from .nl import translate_multi

    ws._require_active_sheet()
    results = translate_multi(text)
    if not results:
        raise ValueError(f"Could not translate any operations from: {text!r}")
    for r in results:
        ws.transform(r.expression, description=r.description)
    return ws


# -----------------------------------------------------------------------------
# Recipes
# -----------------------------------------------------------------------------


def run_recipe(
    ws: Workspace,
    recipe_name_or_path: str,
    params: dict | None = None,
    *,
    stop_on_error: bool = True,
) -> dict:
    """Execute a recipe against the active sheet: its result (if it succeeds) is one
    manual step.

    Args:
        recipe_name_or_path: Name of a built-in recipe, or path to a YAML recipe file.
        params: Parameter overrides for the recipe.
        stop_on_error: If True, stop at the first failing step.

    Returns:
        Recipe execution result summary.
    """
    from .recipes import BUILTIN_RECIPES, execute_recipe, load_recipe

    df = _data(ws)
    if recipe_name_or_path in BUILTIN_RECIPES:
        recipe = BUILTIN_RECIPES[recipe_name_or_path]
    else:
        recipe = load_recipe(recipe_name_or_path)

    new_df, result = execute_recipe(df, recipe, params, stop_on_error=stop_on_error)
    if result.success:
        ws.record_manual(new_df, description=f"Recipe {recipe.name}")
    return result.to_dict()


def list_recipes(ws: Workspace | None = None, recipe_dir: str | None = None) -> list[dict]:
    """List available recipes: the built-in ones, and those in `recipe_dir`. (The workspace
    isn't needed.)"""
    from .recipes import list_recipes as listed

    return listed(include_builtin=True, recipe_dir=recipe_dir)
