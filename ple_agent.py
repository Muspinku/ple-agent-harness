"""Agent loop: Plan-Verify-Deliver (stdlib only).

One model, five tools, one loop. The model orients on the task, plans, works
in small verified steps (computing with code, never by hand), writes a first
version of every deliverable early, reopens each deliverable to check it, and
finishes with a summary. Time is budgeted so `done` is always sent before
`agent_timeout_sec`.

Tools: bash (run a command), read_file, write_file, mcp_list_tools,
mcp_call_tool. Every tool failure comes back as an error string for the
model instead of ending the run.
"""

from __future__ import annotations

import json
import time

import ple_model as model
import prompts
from ple_mcp import MCPClient
from ple_ws import CancelledError, Session, TaskError

WRAP_UP_SEC = 240  # ask for the summary this long before the time limit
RESULT_CHARS = 20_000  # a longer tool result loses its middle
CUT_KEEP = 1000  # characters a tool result keeps once the context is full
MAX_NUDGES = 3  # empty / cut-off replies get a "continue" this many times


def tool(name: str, description: str, **params: str) -> dict:
    """Builds one OpenAI function-tool definition."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {k: {"type": v} for k, v in params.items()},
                "required": list(params),
            },
        },
    }


TOOLS = [
    tool(
        "bash",
        "Run a bash command (120 s limit) and return its exit code and output.",
        command="string",
    ),
    tool("read_file", "Read a text file.", path="string"),
    tool(
        "write_file",
        "Create or overwrite a file; parent folders are created.",
        path="string",
        content="string",
    ),
    tool(
        "mcp_list_tools",
        "List the tools of one of the task's MCP app servers.",
        server="string",
    ),
    tool(
        "mcp_call_tool",
        "Call one tool on one of the task's MCP app servers.",
        server="string",
        tool="string",
        arguments="string",
    ),
]


def clip(text: str) -> str:
    """Middle-truncates `text` when it exceeds RESULT_CHARS."""
    if len(text) <= RESULT_CHARS:
        return text
    half = RESULT_CHARS // 2
    return (
        f"{text[:half]}\n[... {len(text) - RESULT_CHARS} characters cut"
        f" ...]\n{text[-half:]}"
    )


def _mcp_client(session: Session, clients: dict, server_name) -> MCPClient:
    """Returns the cached client for one MCP server, by name."""
    servers = session.mcp_servers or []
    if not servers:
        raise TaskError("this task has no MCP servers")
    if server_name:
        match = [s for s in servers if s.get("name") == server_name]
        if not match:
            names = ", ".join(s.get("name", "?") for s in servers)
            raise TaskError(
                f"no MCP server named {server_name} (available: {names})"
            )
        server = match[0]
    elif len(servers) == 1:
        server = servers[0]
    else:
        names = ", ".join(s.get("name", "?") for s in servers)
        raise TaskError(
            f"this task has several MCP servers ({names}); name one with "
            "the server argument"
        )
    name = server.get("name", "?")
    if name not in clients:
        clients[name] = MCPClient(session, name, server.get("url", ""))
    return clients[name]


def run_tool(session: Session, fn: dict, mcp_clients: dict) -> str:
    """Executes one model tool call in the task container."""
    name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
        if not isinstance(args, dict):
            raise TypeError("not a JSON object")
        fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
        fn["arguments"] = "{}"
        return (
            f"error: the arguments are not a JSON object ({exc}); send the "
            "call again"
        )
    try:
        if name == "bash":
            result = session.exec(str(args["command"]))
            return clip(
                f"exit code {result.get('exit_code')}\n"
                f"{result.get('output', '')}"
            )
        if name == "read_file":
            return clip(session.read_text(str(args["path"])))
        if name == "write_file":
            n = session.write_file(str(args["path"]), str(args["content"]))
            session.delivered.append(str(args["path"]))
            return f"wrote {n} bytes to {args['path']}"
        if name == "mcp_list_tools":
            client = _mcp_client(session, mcp_clients, args.get("server"))
            return clip(client.list_tools())
        if name == "mcp_call_tool":
            client = _mcp_client(session, mcp_clients, args.get("server"))
            tool_args = args.get("arguments") or {}
            if isinstance(tool_args, str):
                tool_args = json.loads(tool_args)
            return clip(client.call_tool(str(args["tool"]), tool_args))
        return f"error: there is no tool named {name}"
    except (TaskError, KeyError, ValueError, TypeError) as exc:
        return f"error: {type(exc).__name__}: {exc}"


def shorten(session: Session, messages: list[dict]) -> bool:
    """Truncates the older half of long tool results; True if any were cut."""
    long = [
        n
        for n, m in enumerate(messages)
        if m.get("role") == "tool" and len(m.get("content") or "") > 2 * CUT_KEEP
    ]
    if not long:
        return False
    cut = long[: max(1, len(long) // 2)]
    for n in cut:
        messages[n]["content"] = (
            messages[n]["content"][:CUT_KEEP]
            + "\n[... cut to save context; run the tool again if needed]"
        )
    session.log(f"context full: cut {len(cut)} old tool results")
    return True


def recover(session: Session, messages: list[dict], exc: BaseException,
            waits, until: int) -> bool:
    """Decides whether a failed model call is retried; True means retry."""
    if model.is_context_full(exc):
        return shorten(session, messages)
    wait = next(waits, None)
    if wait is None or not model.retryable(exc):
        return False
    left = session.time_left()
    if left is not None and left > until:
        wait = min(wait, left - until)
    session.log(f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s")
    time.sleep(wait)
    return True


def solve(session: Session) -> str:
    """Runs the tool-calling loop until the model answers without a tool.

    Returns the final summary message (sent as `done` by the caller).
    """
    messages = [
        {"role": "system",
         "content": prompts.SYSTEM.format(workdir=session.workdir)},
        {"role": "user", "content": session.instruction},
    ]
    mcp_clients: dict = {}
    nudges, head, waits = 0, "", iter(model.backoff_waits())
    try:
        while True:
            left = session.time_left()
            wrap_up = left is not None and left < WRAP_UP_SEC
            if wrap_up and messages[-1:] != [prompts.WRAP_UP]:
                messages.append(dict(prompts.WRAP_UP))
            try:
                reply, usage = model.chat(
                    messages,
                    tools=TOOLS,
                    tool_choice="none" if wrap_up else "auto",
                    cancel_event=session.cancel_event,
                )
            except (model.ModelError, model.ModelConnectionError) as exc:
                if recover(session, messages, exc, waits, WRAP_UP_SEC):
                    continue
                raise
            waits = iter(model.backoff_waits())
            if usage:
                inp, out, cached = model.usage_numbers(usage)
                session.usage(model.MODEL, inp, out, cached)
            cut = reply.pop("finish_reason", None) == "length"
            text = head + (reply.get("content") or "")
            if text:
                # what is sent if the time runs out first
                session.final_message = text
            tool_calls = reply.get("tool_calls") or []
            if wrap_up or not tool_calls:
                if wrap_up or (reply.get("content") and not cut) \
                        or nudges == MAX_NUDGES:
                    return session.final_message
                nudges, head = nudges + 1, text
                if reply.get("content"):
                    messages.append(reply)
                messages.append({
                    "role": "user",
                    "content": (
                        prompts.CONTINUE_CUT if cut
                        else prompts.CONTINUE_EMPTY
                    ),
                })
                continue
            nudges, head = 0, ""
            messages.append(reply)
            for call in tool_calls:
                fn = call.get("function") or {}
                session.log(
                    f"{fn.get('name')} {(fn.get('arguments') or '')[:200]}"
                )
                content = run_tool(session, fn, mcp_clients)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": content,
                })
            left = session.time_left()
            if left is not None:
                messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
    except CancelledError:
        return session.cancel_summary()
