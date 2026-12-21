"""Session Agent Client — the eval loop over the slim `sweet mcp` tool surface.

Same two-model loop as `MCPAgentClient`, but the agent works through the tools
agents get from `sweet mcp` (a headless `Session` in-process), under the
scenario's policy (agent mode, masks, PII masking), with the `sweet` skill as its
guide. Records the same metrics (tokens, tool schema size, and the characters
returned by tools), for comparing token efficiency with the legacy surface.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from pathlib import Path
from typing import Any

from chatlas import Tool

from sweet.core.policy import Policy
from sweet.core.session import Session
from sweet.session.mcp import TOOLS, LocalBackend, SweetMCP

from ..framework import Scenario, ToolCall
from .mcp_client import MCPAgentClient

# No viewer is attached in evals, so UI-only tools are left out (and `wait`: nobody is
# there to decide on proposals)
SESSION_EVAL_TOOLS = {t.name for t in TOOLS} - {
    "launch_session",
    "attach",
    "screen",
    "command",
    "demo",
    "get_selection",
    "wait",
}

SKILL = Path(__file__).parents[2] / "integrations" / "claude-code" / "skills" / "sweet" / "SKILL.md"


class SessionAgentClient(MCPAgentClient):
    surface = "session"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("tool_subset", SESSION_EVAL_TOOLS)
        super().__init__(*args, **kwargs)
        self._mcp: SweetMCP | None = None
        self._scenario: Scenario | None = None

    def _reset_workspace(self):
        spec = dict(self._scenario.policy) if self._scenario else {}
        policy = Policy.from_dict({"mode": spec.get("mode", "auto"), **spec})
        self._session = Session(policy=policy)
        self._mcp = SweetMCP(LocalBackend(self._session, "agent:eval"))
        self._workspace = self._session.workspace
        return self._workspace

    def _tools(self) -> list[Any]:
        return [t for t in TOOLS if t.name in self.tool_subset]

    def _make_tool_func(self, tool_name: str) -> Any:
        def tool_func(**kwargs: Any) -> str:
            start = time.time()
            text = self._over_budget()
            try:
                if text is None:
                    result = asyncio.run(self._mcp.call_tool(tool_name, kwargs))
                    text = result[0].text if result else "No result"
            except Exception as e:
                text = f"Error: {e}"
            self._result_chars += len(text)
            # Keep full results: no_leak assertions scan everything the agent saw
            self._tool_calls.append(
                ToolCall(
                    tool_name=tool_name,
                    arguments=kwargs,
                    result=text,
                    duration_s=round(time.time() - start, 3),
                )
            )
            return text

        return tool_func

    def _register_tools(self, chat: Any) -> None:
        for mcp_tool in self._tools():
            chat.set_tools(
                chat.get_tools()
                + [
                    Tool(
                        func=self._make_tool_func(mcp_tool.name),
                        name=mcp_tool.name,
                        description=mcp_tool.description,
                        parameters=mcp_tool.input_schema,
                    )
                ]
            )

    def run_scenario(self, scenario, dataset_dir: Path):
        self._scenario = scenario
        return super().run_scenario(scenario, dataset_dir)

    def _memory_elsewhere(self):
        return contextlib.nullcontext()  # (Sweet's own tools remember nothing)

    def _build_system_prompt(self, scenario: Scenario, dataset_dir: Path) -> str:
        """The `sweet` skill, as Claude Code gets it, after what's different here: no viewer
        and nobody watching."""
        skill = re.sub(r"\A---\n.*?\n---\n", "", SKILL.read_text(), flags=re.S).strip()
        dataset_path = dataset_dir / scenario.dataset
        return f"""You are working on data in Sweet through its MCP tools, for a person who \
gave you a task. This session is headless: no viewer is attached and nobody is watching, so \
the viewer's tools (launch_session, attach, screen, command, demo, get_selection, and wait) \
aren't here, and nobody decides on proposals while you work. You have no shell, so Sweet's \
command line isn't here either.

- The data is at: {dataset_path}
- Write any files you're asked for to: {self._output_dir}
- When you're done, reply to the person with a brief summary of what you did and found.

This is Sweet's guide for agents:

{skill}
"""
