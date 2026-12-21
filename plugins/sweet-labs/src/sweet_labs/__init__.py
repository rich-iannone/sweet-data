"""Sweet Labs: Sweet's older, experimental features, as a plugin.

Semantic types, synthetic data, imputation, team conventions, anomaly explanations,
relationships and joins across files, natural-language transforms, recipes, agent memory and
learning from use, multi-agent pipelines, and the older MCP tools and HTTP API. They were in
Sweet until they moved here, so its core stays lean; installed, they're back:

- the commands, as before: `sweet scan`, `sweet semantic-types`, `sweet discover-joins`,
  `sweet synthesize`, `sweet impute`, `sweet augment`, `sweet conventions`, `sweet nl`,
  `sweet nl-pipeline`, `sweet anomalies`, `sweet relationships`, `sweet auto-join`,
  `sweet recipe`, `sweet memory`, `sweet pipeline`, and `sweet serve`;
- the older tool set beside Sweet's own, with `sweet mcp --headless --labs`;
- in Python, what were a `Workspace`'s methods, as functions of one:

    from sweet import Workspace
    import sweet_labs as labs

    ws = Workspace().load("orders.csv")
    labs.semantic_types(ws)
    labs.impute(ws, "price", method="median")

The plugin uses Sweet's insides, not only `sweet.plugin`, so it goes with the Sweet it was
released with.
"""

from __future__ import annotations

from . import cli as _cli  # noqa: F401  (Adds the commands)
from .learning import forget_patterns, learned_suggestions, patterns_summary, watch
from .workspace import (
    augment,
    auto_join,
    check_conventions,
    detect_relationships,
    discover_joins,
    discover_relationships,
    explain_anomalies,
    impute,
    list_recipes,
    load_conventions,
    nl_pipeline,
    nl_transform,
    nl_translate,
    run_recipe,
    scan,
    semantic_types,
    suggest_joins,
    synthesize,
)

__all__ = [
    "augment",
    "auto_join",
    "check_conventions",
    "detect_relationships",
    "discover_joins",
    "discover_relationships",
    "explain_anomalies",
    "forget_patterns",
    "impute",
    "learned_suggestions",
    "list_recipes",
    "load_conventions",
    "nl_pipeline",
    "nl_transform",
    "nl_translate",
    "patterns_summary",
    "run_recipe",
    "scan",
    "semantic_types",
    "suggest_joins",
    "synthesize",
    "watch",
]
