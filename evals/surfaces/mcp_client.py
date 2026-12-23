"""MCP Agent Client — Drives an LLM agent through Sweet's MCP tools.

This client supports a two-model architecture:
- Assistant model: Receives the task, uses tools, generates responses
- User model: Evaluates progress and steers the assistant if needed

Flow:
1. Loads Sweet's MCP tool definitions
2. Converts them to chatlas-compatible Tool objects
3. Registers them with a chatlas Chat instance (assistant)
4. Runs the agent loop (chatlas handles tool-call cycling automatically)
5. User model evaluates the result and optionally steers
6. Records all tool calls, conversation, and thinking for scoring, and the tokens used
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

from chatlas import ChatAnthropic, ChatOpenAI, Tool

from sweet.core.workspace import Workspace

from ..framework import ConversationMessage, EvalResult, Scenario, Scorer, ToolCall


def legacy() -> Any:
    """The larger tool set this surface drives: the sweet-labs plugin's (`sweet mcp --labs`)."""
    from sweet_labs import mcp

    return mcp


# ---------------------------------------------------------------------------
# Core client
# ---------------------------------------------------------------------------

# Subset of tools relevant for eval scenarios (avoids overwhelming the model)
EVAL_TOOLS = {
    "sweet_load",
    "sweet_inspect",
    "sweet_transform",
    "sweet_query",
    "sweet_filter",
    "sweet_sort",
    "sweet_select",
    "sweet_branch",
    "sweet_switch",
    "sweet_export",
    "sweet_undo",
    "sweet_redo",
    "sweet_history",
    "sweet_sheets",
    "sweet_sample",
    "sweet_scan",
    "sweet_validate",
    "sweet_schema",
    "sweet_detect_types",
    "sweet_detect_outliers",
    "sweet_describe",
    "sweet_detect_pii",
    "sweet_relationships",
    "sweet_infer_contract",
    "sweet_enforce_contract",
    "sweet_suggest_casts",
    "sweet_apply_casts",
    "sweet_suggest",
    "sweet_sundered",
    "sweet_generate_code",
    "sweet_generate_pipeline",
    "sweet_commit",
    "sweet_version_log",
    "sweet_to_great_table",
    "sweet_run_recipe",
    "sweet_list_recipes",
    "sweet_run_steps",
    "sweet_correlations",
}


class MCPAgentClient:
    """Runs an LLM agent against Sweet's MCP tools in-process.

    Supports a two-model architecture:
    - assistant_model: The model being evaluated (uses tools, generates data ops)
    - user_model: Evaluates progress and steers the assistant if things go wrong

    Uses chatlas to handle the tool-call loop automatically:
    - Agent sends tool_use requests
    - chatlas invokes our wrapper functions
    - Results sent back to agent
    - Loop until agent produces final text response
    """

    # Default models
    DEFAULT_ASSISTANT_MODEL = "claude-opus-5"
    DEFAULT_USER_MODEL = "claude-sonnet-5"

    def __init__(
        self,
        model: str | None = None,  # Backward compat — sets assistant_model
        assistant_model: str | None = None,
        user_model: str | None = None,
        max_turns: int = 20,
        max_steering_turns: int = 3,
        tool_subset: set[str] | None = None,
        reasoning: str | int | None = "medium",
    ):
        """`max_turns` caps the assistant's tool calls (past it, tools say to finish up).
        `reasoning` is the assistant's thinking: an effort ("low" to "max", adaptive
        thinking), a budget of tokens, or None for none."""
        self.assistant_model = assistant_model or model or self.DEFAULT_ASSISTANT_MODEL
        self.user_model = user_model or self.DEFAULT_USER_MODEL
        self.max_turns = max_turns
        self.max_steering_turns = max_steering_turns
        self.tool_subset = tool_subset or EVAL_TOOLS
        self.reasoning = reasoning
        self._tool_calls: list[ToolCall] = []
        self._conversation: list[ConversationMessage] = []
        self._workspace: Workspace | None = None
        self._result_chars = 0
        self._steering_chats: list[Any] = []
        self._output_dir: Path | None = None

    # Backward compat property
    @property
    def model(self) -> str:
        return self.assistant_model

    def _create_chat(self, system_prompt: str, model: str, reasoning: Any = None) -> Any:
        """Create a chatlas Chat instance for the given model."""
        if "gpt" in model.lower() or "o1" in model.lower():
            return ChatOpenAI(system_prompt=system_prompt, model=model)
        return ChatAnthropic(
            system_prompt=system_prompt,
            model=model,
            max_tokens=16384 if reasoning else 4096,
            reasoning=reasoning,
        )

    def _over_budget(self) -> str | None:
        """What a tool says once the assistant has used its `max_turns` tool calls."""
        if len(self._tool_calls) < self.max_turns:
            return None
        return (
            f"Error: this task's budget of {self.max_turns} tool calls is used up. Don't call "
            "any more tools: reply with what you've done and found."
        )

    def _reset_workspace(self) -> Workspace:
        """Reset the global MCP workspace to a fresh state."""
        ws = Workspace()
        legacy().use_workspace(ws)
        self._workspace = ws
        return ws

    def _make_tool_func(self, tool_name: str) -> Any:
        """Create a sync wrapper function for an MCP tool."""

        def tool_func(**kwargs: Any) -> str:
            start = time.time()
            text = self._over_budget()
            try:
                if text is None:
                    result = asyncio.run(legacy().call_tool(tool_name, kwargs))
                    text = result[0].text if result else "No result"
            except Exception as e:
                text = f"Error: {e}"
            duration = time.time() - start
            self._result_chars += len(text)

            self._tool_calls.append(
                ToolCall(
                    tool_name=tool_name,
                    arguments=kwargs,
                    result=text[:500],
                    duration_s=round(duration, 3),
                )
            )
            return text

        return tool_func

    def _tools(self) -> list[Any]:
        """The MCP tools the assistant gets."""
        return [t for t in asyncio.run(legacy().list_tools()) if t.name in self.tool_subset]

    def _register_tools(self, chat: Any) -> None:
        """Register MCP tools with the chatlas Chat instance."""
        for mcp_tool in self._tools():

            func = self._make_tool_func(mcp_tool.name)

            chatlas_tool = Tool(
                func=func,
                name=mcp_tool.name,
                description=mcp_tool.description,
                parameters=mcp_tool.input_schema,
            )

            chat.set_tools(chat.get_tools() + [chatlas_tool])

    def _extract_thinking(self, chat: Any) -> str | None:
        """Extract thinking text from the last assistant turn."""
        turns = chat.get_turns()
        if not turns:
            return None

        # Find the last assistant turn
        for turn in reversed(turns):
            if turn.role == "assistant" and turn.completion is not None:
                # The raw Anthropic Message has content blocks
                completion = turn.completion
                if hasattr(completion, "content"):
                    thinking_parts = []
                    for block in completion.content:
                        if hasattr(block, "type") and block.type == "thinking":
                            thinking_parts.append(block.thinking)
                    if thinking_parts:
                        return "\n".join(thinking_parts)
                break
        return None

    def _extract_conversation(self, chat: Any) -> list[ConversationMessage]:
        """Extract the full conversation from chat turns (excluding tool-result turns)."""
        messages = []
        turns = chat.get_turns()

        for turn in turns:
            if turn.role == "user":
                # Skip tool-result turns (they have ContentToolResult but no meaningful text)
                text = turn.text if hasattr(turn, "text") else ""
                if not text or not text.strip():
                    continue
                messages.append(ConversationMessage(role="user", content=text))
            elif turn.role == "assistant":
                text = turn.text if hasattr(turn, "text") else ""
                # Extract thinking from this specific turn
                thinking = None
                if turn.completion and hasattr(turn.completion, "content"):
                    for block in turn.completion.content:
                        if hasattr(block, "type") and block.type == "thinking":
                            thinking = block.thinking
                            break
                if text:  # Only record turns with actual text content
                    messages.append(
                        ConversationMessage(
                            role="assistant", content=text, thinking=thinking
                        )
                    )

        return messages

    def _evaluate_with_user_model(
        self, scenario: Scenario, assistant_response: str
    ) -> str | None:
        """Ask the user model if steering is needed. Returns steering message or None."""
        user_chat = self._create_chat(
            system_prompt=(
                "You are evaluating whether an AI assistant has correctly completed "
                "a data task. You will be given the original task and the assistant's "
                "response. Decide if the task appears to be done correctly.\n\n"
                "If the assistant has completed the task correctly, respond with exactly: DONE\n"
                "If the assistant needs correction or the task is incomplete, respond with "
                "a brief, specific instruction to guide the assistant. Be direct and actionable."
            ),
            model=self.user_model,
        )
        self._steering_chats.append(user_chat)

        eval_prompt = (
            f"TASK: {scenario.task_prompt}\n\n"
            f"ASSISTANT'S RESPONSE:\n{assistant_response}\n\n"
            "Is this task complete and correct? Reply DONE or provide a correction."
        )

        response = user_chat.chat(eval_prompt, echo="none", stream=False)
        result = str(response).strip()

        if result.upper().startswith("DONE"):
            return None  # No steering needed
        return result  # Steering message

    surface = "mcp"

    def run_scenario(self, scenario: Scenario, dataset_dir: Path) -> EvalResult:
        """Run a complete eval scenario and return results."""
        with (
            tempfile.TemporaryDirectory(prefix="sweet-eval-") as output_dir,
            self._memory_elsewhere(),
        ):
            self._output_dir = Path(output_dir)
            result = self._run(scenario, dataset_dir)
        self._output_dir = None
        return result

    def _memory_elsewhere(self) -> contextlib.AbstractContextManager[Any]:
        """The legacy memory tools' store, and the patterns learned, out of the user's home
        (in a folder of the run's own)."""
        from sweet_labs import memory
        from sweet_labs.patterns import PatternStore

        stack = contextlib.ExitStack()
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="sweet-eval-memory-")))
        stack.enter_context(patch.object(memory, "DEFAULT_MEMORY_DIR", folder))
        stack.enter_context(patch.object(PatternStore, "DEFAULT_DIR", folder))
        return stack

    def _run(self, scenario: Scenario, dataset_dir: Path) -> EvalResult:
        self._tool_calls = []
        self._conversation = []
        self._result_chars = 0
        self._steering_chats = []
        start_time = time.time()
        steering_count = 0

        self._reset_workspace()
        system_prompt = self._build_system_prompt(scenario, dataset_dir)
        chat = self._create_chat(system_prompt, self.assistant_model, reasoning=self.reasoning)
        self._register_tools(chat)

        try:
            # Initial task prompt
            response = chat.chat(
                scenario.task_prompt,
                echo="none",
                stream=False,
            )
            final_text = str(response)

            # User-model steering loop
            for _ in range(self.max_steering_turns):
                steering_msg = self._evaluate_with_user_model(scenario, final_text)
                if steering_msg is None:
                    break  # User model says task is done

                # Record the steering intervention
                steering_count += 1
                self._conversation.append(
                    ConversationMessage(role="steering", content=steering_msg)
                )

                # Send steering message to assistant
                response = chat.chat(
                    steering_msg,
                    echo="none",
                    stream=False,
                )
                final_text = str(response)

        except Exception as e:
            total_time = time.time() - start_time
            conversation = self._extract_conversation(chat) if chat else []
            return EvalResult(
                scenario_name=scenario.name,
                model=self.assistant_model,
                surface=self.surface,
                passed=False,
                tool_calls=self._tool_calls,
                total_turns=len(self._tool_calls),
                total_duration_s=round(total_time, 2),
                error=str(e),
                user_model=self.user_model,
                assistant_model=self.assistant_model,
                conversation=conversation,
                steering_count=steering_count,
                metrics=self._metrics(chat, system_prompt),
            )

        total_time = time.time() - start_time

        # Extract conversation and thinking from all turns
        conversation = self._extract_conversation(chat)

        # Score against assertions
        scorer = Scorer()
        context = {
            "tool_calls": self._tool_calls,
            "final_response": final_text,
            "assistant_texts": [m.content for m in conversation if m.role == "assistant"],
            "output_dir": self._output_dir,
            "session": getattr(self, "_session", None),
        }
        assertion_results = scorer.score(self._workspace, scenario, context)
        all_passed = all(p for p, _ in assertion_results)

        return EvalResult(
            scenario_name=scenario.name,
            model=self.assistant_model,
            surface=self.surface,
            passed=all_passed,
            assertion_results=assertion_results,
            tool_calls=self._tool_calls,
            total_turns=len(self._tool_calls),
            total_duration_s=round(total_time, 2),
            final_response=final_text,
            user_model=self.user_model,
            assistant_model=self.assistant_model,
            conversation=conversation,
            steering_count=steering_count,
            metrics=self._metrics(chat, system_prompt),
        )

    def _metrics(self, chat: Any, system_prompt: str) -> dict[str, Any]:
        """What the run cost: the assistant's tokens (and the steering model's, apart),
        its cost when chatlas knows the model's prices, and the surface's size (the tool
        schemas as they're sent)."""
        schema = [t.schema for t in chat.get_tools()]
        return {
            "tokens": _usage([chat]),
            "steering_tokens": _usage(self._steering_chats),
            "cost": _cost(chat),
            "tool_count": len(schema),
            "tool_schema_chars": len(json.dumps(schema, default=str)),
            "system_prompt_chars": len(system_prompt),
            "tool_result_chars": self._result_chars,
            "tool_calls": len(self._tool_calls),
            "tool_budget_used_up": len(self._tool_calls) > self.max_turns,
            "reasoning": self.reasoning,
        }

    def _build_system_prompt(self, scenario: Scenario, dataset_dir: Path) -> str:
        """Build the system prompt for the agent."""
        dataset_path = dataset_dir / scenario.dataset

        return f"""You are a data engineer using Sweet, a data workspace tool.
You have access to tools for loading, inspecting, transforming, and exporting data.

IMPORTANT CONTEXT:
- The dataset file is located at: {dataset_path}
- Use the sweet_load tool with this exact path to load data.
- Write any files you're asked for to: {self._output_dir}
- After loading, use sweet_inspect to understand the data before transforming.
- If a transform fails or produces unexpected results, use sweet_undo and try a different approach.
- When you have completed the task, respond with a brief summary of what you accomplished.

RULES:
- Always inspect data before transforming it.
- Use Polars expressions for transforms (the tool receives `df` and `pl`).
- Prefer simple, composable transforms over complex single expressions.
- If unsure about column names or types, use sweet_inspect or sweet_schema first.

TOOL GUIDE — use the most specific tool for each task:
- PII/sensitive data scanning → sweet_detect_pii (not sweet_detect_types)
- Schema contracts (infer rules, then enforce them) → sweet_infer_contract + sweet_enforce_contract
- Split valid/invalid rows after validation → sweet_sundered
- Get automated cleaning suggestions → sweet_suggest
- Detect join keys across tables → sweet_relationships (requires 2+ sheets)
- Generate a reusable pipeline script → sweet_generate_pipeline (not sweet_generate_code)
- Save a versioned snapshot → sweet_commit; view snapshots → sweet_version_log
- Create formatted HTML table → sweet_to_great_table
- Redo a previously undone operation → sweet_redo
"""

    @property
    def workspace(self) -> Workspace | None:
        """Access the workspace after a run (for assertions)."""
        return self._workspace


def _usage(chats: list[Any]) -> dict[str, int]:
    """The tokens `chats` used, over every request: input (new, written to the cache, and
    read from it), output (with thinking), and the total."""
    totals = {"input": 0, "cache_write": 0, "cache_read": 0, "output": 0, "requests": 0}
    for chat in chats:
        for turn in chat.get_turns() if chat is not None else []:
            if turn.role != "assistant":
                continue
            usage = getattr(getattr(turn, "completion", None), "usage", None)
            if usage is not None:
                totals["input"] += usage.input_tokens or 0
                totals["cache_write"] += getattr(usage, "cache_creation_input_tokens", 0) or 0
                totals["cache_read"] += getattr(usage, "cache_read_input_tokens", 0) or 0
                totals["output"] += usage.output_tokens or 0
            elif getattr(turn, "tokens", None):  # (Another provider: input, output, cached)
                totals["input"] += turn.tokens[0]
                totals["output"] += turn.tokens[1]
                totals["cache_read"] += turn.tokens[2]
            else:
                continue
            totals["requests"] += 1
    totals["total"] = sum(totals[k] for k in ("input", "cache_write", "cache_read", "output"))
    return totals


def _cost(chat: Any) -> float | None:
    """The assistant's cost in dollars, if chatlas has the model's prices."""
    try:
        cost = chat.get_cost()
    except Exception:
        return None
    return round(float(cost), 4) if cost is not None else None
