"""Entry point: serves one task over WebSocket, then exits.

The evaluator starts this command in a fresh container per task and connects
once. The agent loop runs, `done` is sent with its summary, and the process
exits. A crash before `done` (or a socket that closes first) fails the task,
so unexpected errors are reported with `error` instead of dying silently.
"""

import os
import sys

from ple_agent import solve
from ple_ws import serve_once

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"muspinku-ple-harness listening on 0.0.0.0:{port}", flush=True)
    try:
        serve_once(port, solve)
    except Exception as exc:  # noqa: BLE001 - already reported via `error`
        print(f"harness failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
    print("task done", flush=True)
