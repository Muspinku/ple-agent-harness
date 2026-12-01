"""OpenAI-compatible chat client (Python standard library only).

Talks to the model endpoint the evaluator injects via environment variables
(OPENAI_BASE_URL / OPENAI_API_KEY, mirrored from MODEL_BASE_URL /
MODEL_API_KEY for every sponsored model). Always streams, so the egress
proxy's 30-minute idle limit is never hit by a long reasoning turn, and so a
`cancel` from the evaluator can abort a call mid-stream.

Model notes (from kit/docs/models.md):
- Claude Opus 5.5 rejects temperature / top_p / top_k / thinking budgets /
  forced tool choice: none are ever sent. max_tokens defaults to 32000.
- Claude caches a prompt prefix only at explicit cache breakpoints: the
  system prompt and the newest message are marked ephemeral (2 of 4 marks).
  Other providers cache prefixes automatically.
- Reasoning level defaults to the gateway's maximum (max for Claude/GLM,
  high for the rest); REASONING_EFFORT overrides it.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from ple_ws import CancelledError

MODEL = os.environ.get("MODEL_NAME", "")
BASE_URL = (
    os.environ.get("OPENAI_BASE_URL")
    or os.environ.get("MODEL_BASE_URL")
    or ""
).rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("MODEL_API_KEY") or ""

MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()
# 30-minute egress idle limit: keep every request under it.
HTTP_TIMEOUT = 1800

CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)


class ModelError(Exception):
    """The model endpoint answered with an HTTP error."""

    def __init__(self, status: int | None, body: str):
        super().__init__(f"model HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class ModelConnectionError(Exception):
    """No HTTP answer at all (timeout, DNS, dropped connection)."""


def is_context_full(exc: BaseException) -> bool:
    return isinstance(exc, ModelError) and exc.status == 400 and bool(
        CONTEXT_FULL.search(exc.body or str(exc))
    )


def marked(messages: list[dict]) -> list[dict]:
    """Returns the messages for this call (Claude cache marks applied).

    For Claude, the system prompt and the newest message carry an ephemeral
    cache breakpoint. The stored conversation is untouched, so each call
    marks its own newest message.
    """
    if not CACHE_MARK or not messages:
        return messages
    out = list(messages)
    for i in {0, len(out) - 1}:
        m = out[i]
        content = m.get("content")
        if isinstance(content, str) and content:
            out[i] = {
                **m,
                "content": [{
                    "type": "text",
                    "text": content,
                    "cache_control": {"type": "ephemeral"},
                }],
            }
        else:
            out[i] = {**m, "cache_control": {"type": "ephemeral"}}
    return out


def _merge_delta(message: dict, delta: dict) -> None:
    """Merges one streaming delta into the accumulating message dict.

    Content appends; tool calls merge by index; any other key (e.g. a
    provider's thought signature) is kept verbatim so the turn stays valid
    when it is sent back.
    """
    for key, value in delta.items():
        if key == "content" and isinstance(value, str):
            message["content"] = (message.get("content") or "") + value
        elif key == "tool_calls" and isinstance(value, list):
            calls = message.setdefault("tool_calls", [])
            for frag in value:
                idx = frag.get("index", 0)
                while len(calls) <= idx:
                    calls.append({
                        "id": "", "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                slot = calls[idx]
                if frag.get("id"):
                    slot["id"] = frag["id"]
                if frag.get("type"):
                    slot["type"] = frag["type"]
                fn = frag.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
        elif key == "role":
            message["role"] = value
        else:
            message[key] = value


def chat(messages: list[dict], tools: list[dict] | None = None,
         tool_choice: str = "auto", cancel_event=None) -> tuple[dict, dict | None]:
    """One streaming chat-completions call.

    Returns (assistant_message_dict, usage_dict|None). Raises ModelError on
    an HTTP error, ModelConnectionError when nothing answers, and
    CancelledError when `cancel_event` is set mid-stream.
    """
    if not BASE_URL:
        raise ModelError(None, "no model base URL in environment")
    url = BASE_URL + "/chat/completions"
    payload: dict = {
        "model": MODEL,
        "messages": marked(messages),
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": EFFORT,
        "max_completion_tokens": MAX_OUTPUT_TOKENS,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {API_KEY}",
        },
        method="POST",
    )
    try:
        resp = urllib.request.urlopen(req, timeout=HTTP_TIMEOUT)
    except urllib.error.HTTPError as exc:
        raise ModelError(exc.code, exc.read().decode("utf-8", "replace")) from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ModelConnectionError(str(exc)) from None

    message: dict = {"role": "assistant", "content": ""}
    usage: dict | None = None
    finish_reason: str | None = None
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("cancelled during model call")
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").strip()
            if not text.startswith("data:"):
                continue
            data = text[5:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
                continue
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            _merge_delta(message, choice.get("delta") or {})
    except CancelledError:
        raise
    except (OSError, TimeoutError) as exc:
        raise ModelConnectionError(str(exc)) from None
    finally:
        try:
            resp.close()
        except OSError:
            pass
    if not message.get("content") and not message.get("tool_calls"):
        raise ModelConnectionError("empty stream: no message and no tool calls")
    # Kept for the caller: it decides whether the reply was cut off at the
    # output limit ("length"). The caller pops it before appending the
    # message to the conversation history.
    message["finish_reason"] = finish_reason
    # Normalise tool calls: drop empty slots a fragmented stream can leave.
    calls = [
        c for c in message.get("tool_calls") or []
        if (c.get("function") or {}).get("name")
    ]
    if calls:
        message["tool_calls"] = calls
    else:
        message.pop("tool_calls", None)
    if not message.get("content"):
        message.pop("content", None)
    return message, usage


def usage_numbers(usage: dict | None) -> tuple[int, int, int]:
    """(input_tokens, output_tokens, cache_read_tokens) from a usage dict."""
    if not usage:
        return 0, 0, 0
    details = usage.get("prompt_tokens_details") or {}
    return (
        int(usage.get("prompt_tokens") or 0),
        int(usage.get("completion_tokens") or 0),
        int(details.get("cached_tokens") or 0),
    )


def retryable(exc: BaseException) -> bool:
    """Whether a failed call is worth retrying (never retry a plain 400)."""
    if isinstance(exc, ModelConnectionError):
        return True
    if isinstance(exc, ModelError):
        return exc.status is None or exc.status in (408, 409, 429) \
            or (exc.status is not None and exc.status >= 500)
    return False


def backoff_waits() -> tuple[float, ...]:
    return (5.0, 15.0, 30.0, 60.0, 120.0)
