"""WebSocket server and PLE protocol client (Python standard library only).

Implements the competition protocol (see kit/docs/protocol.md) from scratch:
a WebSocket server that speaks RFC 6455 over a plain socket (handshake, frame
codec, fragmentation, ping/pong, close) plus a Session that sends action
requests (exec / read_file / write_file / http) and one-way messages
(log / usage / done / error) to the evaluator.

Design notes:
- One connection serves one task. A background reader thread dispatches
  `result` frames to the request that waits for them and records `cancel`
  frames on an event, so a long model call can be aborted promptly.
- Requests are sent sequentially (one in flight at a time). The evaluator
  allows up to 8 concurrent requests, but sequential calls are simpler and
  fast enough: the bottleneck is the model, not the protocol.
- No keepalive pings are sent (the evaluator asks for ping_interval=None);
  the reader answers pings from the evaluator with pongs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import queue
import socket
import struct
import threading
import time

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_FRAME = 16 * 1024 * 1024  # 16 MiB, the protocol limit
MAX_ID_LEN = 128


class ProtocolError(Exception):
    """The other side broke the protocol (bad frame, bad JSON, ...)."""


class CancelledError(Exception):
    """The evaluator cancelled the task (time is up)."""


class TaskError(Exception):
    """A protocol action failed inside the task container."""


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """Reads exactly n bytes or raises ConnectionError."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("socket closed while reading")
        buf.extend(chunk)
    return bytes(buf)


class WSConnection:
    """A single WebSocket connection, server side, over a plain socket."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.sock.settimeout(None)
        self._send_lock = threading.Lock()
        self.closed = False

    # -- handshake ------------------------------------------------------
    def handshake(self) -> None:
        """Reads the HTTP Upgrade request and answers 101."""
        data = bytearray()
        while b"\r\n\r\n" not in data:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("socket closed during handshake")
            data.extend(chunk)
            if len(data) > 65536:
                raise ProtocolError("handshake request too large")
        head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1")
        headers = {}
        for line in head.split("\r\n")[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        key = headers.get("sec-websocket-key")
        if not key:
            raise ProtocolError("missing Sec-WebSocket-Key")
        accept = base64.b64encode(
            hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        )
        self.sock.sendall(resp.encode("ascii"))

    # -- frames ---------------------------------------------------------
    def _read_frame(self):
        """Reads one raw frame; returns (fin, opcode, payload)."""
        b1, b2 = _recv_exact(self.sock, 2)
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack(">H", _recv_exact(self.sock, 2))[0]
        elif length == 127:
            length = struct.unpack(">Q", _recv_exact(self.sock, 8))[0]
        if length > MAX_FRAME:
            raise ProtocolError(f"frame of {length} bytes exceeds 16 MiB")
        mask = _recv_exact(self.sock, 4) if masked else None
        payload = _recv_exact(self.sock, length) if length else b""
        if mask is not None:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def recv_message(self) -> str:
        """Reads one complete text message, answering pings on the way."""
        fragments = []
        while True:
            fin, opcode, payload = self._read_frame()
            if opcode == 0x9:  # ping -> pong with the same payload
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong: ignore
                continue
            if opcode == 0x8:  # close: echo and mark closed
                try:
                    self._send_frame(0x8, payload)
                except OSError:
                    pass
                self.closed = True
                raise ConnectionError("websocket closed by peer")
            if opcode in (0x1, 0x2):  # text / binary start
                fragments.append(payload)
                if fin:
                    break
            elif opcode == 0x0:  # continuation
                fragments.append(payload)
                if fin:
                    break
            else:
                raise ProtocolError(f"unknown opcode {opcode}")
        raw = b"".join(fragments)
        return raw.decode("utf-8")

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        """Sends one unmasked frame (server side never masks)."""
        header = bytearray([0x80 | opcode])
        n = len(payload)
        if n < 126:
            header.append(n)
        elif n < 65536:
            header.append(126)
            header.extend(struct.pack(">H", n))
        else:
            header.append(127)
            header.extend(struct.pack(">Q", n))
        with self._send_lock:
            self.sock.sendall(bytes(header) + payload)

    def send_text(self, text: str) -> None:
        data = text.encode("utf-8")
        if len(data) > MAX_FRAME:
            raise ProtocolError("outgoing frame exceeds 16 MiB")
        self._send_frame(0x1, data)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self._send_frame(0x8, b"")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


class Session:
    """One task session: sends protocol requests, awaits their results.

    The constructor takes the already-accepted WSConnection, starts the
    reader thread, and waits for the opening `task` message.
    """

    def __init__(self, conn: WSConnection):
        self.conn = conn
        self._pending: dict[str, queue.Queue] = {}
        self._pending_lock = threading.Lock()
        self._next_id = 0
        self._cancelled = threading.Event()
        self.cancel_reason: str | None = None
        self.task: dict | None = None
        self.instruction: str = ""
        self.workdir: str = "/app"
        self.limits: dict = {}
        self.mcp_servers: list = []
        self.agent_timeout_sec: float | None = None
        self._deadline: float | None = None
        self.final_message: str = "Nothing delivered yet."
        self.delivered: list[str] = []  # paths successfully written so far
        self._task_event = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        if not self._task_event.wait(timeout=120):
            raise ProtocolError("evaluator did not send the task message")
        task = self.task or {}
        self.instruction = task.get("instruction", "")
        self.workdir = task.get("workdir", "/app")
        self.limits = task.get("limits") or {}
        self.mcp_servers = task.get("mcp_servers") or []
        timeout = self.limits.get("agent_timeout_sec")
        if isinstance(timeout, (int, float)) and timeout:
            self.agent_timeout_sec = float(timeout)
            self._deadline = time.monotonic() + float(timeout)

    # -- inbound --------------------------------------------------------
    def _read_loop(self) -> None:
        try:
            while not self.conn.closed:
                try:
                    text = self.conn.recv_message()
                except (ConnectionError, ProtocolError, UnicodeDecodeError):
                    break
                try:
                    msg = json.loads(text)
                except ValueError:
                    continue
                mtype = msg.get("type")
                if mtype == "task":
                    self.task = msg
                    self._task_event.set()
                elif mtype == "result":
                    q = None
                    with self._pending_lock:
                        q = self._pending.get(str(msg.get("id")))
                    if q is not None:
                        q.put(msg)
                elif mtype == "cancel":
                    self.cancel_reason = str(msg.get("reason", ""))
                    self._cancelled.set()
                    # unblock every waiter so the loop can finish
                    with self._pending_lock:
                        for q in self._pending.values():
                            q.put({"type": "cancel"})
        finally:
            self._cancelled.set()
            self._task_event.set()
            with self._pending_lock:
                for q in self._pending.values():
                    q.put({"type": "closed"})

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    @property
    def cancel_event(self) -> threading.Event:
        """The event set when the evaluator cancels the task."""
        return self._cancelled

    def time_left(self) -> float | None:
        """Seconds until the task deadline, or None when untimed."""
        if self._deadline is None:
            return None
        return max(0.0, self._deadline - time.monotonic())

    # -- outbound -------------------------------------------------------
    def _send(self, obj: dict) -> None:
        self.conn.send_text(json.dumps(obj, ensure_ascii=False))

    def call(self, request: dict, timeout_sec: float | None = None) -> dict:
        """Sends one request and awaits its matching result."""
        self._next_id += 1
        rid = str(self._next_id)
        if len(rid) > MAX_ID_LEN:
            raise ProtocolError("request id too long")
        q: queue.Queue = queue.Queue()
        with self._pending_lock:
            self._pending[rid] = q
        try:
            self._send({**request, "id": rid})
            left = self.time_left()
            if timeout_sec is None:
                wait = left if left is not None else 600.0
            else:
                wait = timeout_sec + 120.0
                if left is not None:
                    wait = min(wait, max(1.0, left))
            try:
                msg = q.get(timeout=max(1.0, wait))
            except queue.Empty:
                raise TaskError(f"no result for request {rid} within {wait:.0f}s")
            if msg.get("type") == "cancel" or self._cancelled.is_set():
                raise CancelledError(self.cancel_reason or "cancelled")
            if msg.get("type") == "closed":
                raise ConnectionError("websocket closed while waiting")
            return msg
        finally:
            with self._pending_lock:
                self._pending.pop(rid, None)

    def exec(self, command: str, timeout_sec: int = 120) -> dict:
        """Runs bash -c <command> in the task container; returns its result."""
        if self.cancelled:
            raise CancelledError(self.cancel_reason or "cancelled")
        msg = self.call(
            {"type": "exec", "command": command, "timeout_sec": timeout_sec},
            timeout_sec=float(timeout_sec),
        )
        if not msg.get("ok", True) and "error" in msg:
            raise TaskError(str(msg.get("error")))
        return msg

    def read_file(self, path: str) -> bytes:
        """Reads a file from the task container; returns raw bytes."""
        if self.cancelled:
            raise CancelledError(self.cancel_reason or "cancelled")
        msg = self.call({"type": "read_file", "path": path})
        if not msg.get("ok"):
            raise TaskError(str(msg.get("error", f"cannot read {path}")))
        return base64.b64decode(msg.get("content_b64") or "")

    def read_text(self, path: str, max_chars: int = 200_000) -> str:
        """Reads a text file, middle-clipped when it is very long."""
        raw = self.read_file(path)
        text = raw.decode("utf-8", "replace")
        if len(text) <= max_chars:
            return text
        half = max_chars // 2
        return (
            f"{text[:half]}\n[... {len(text) - max_chars} characters cut ...]\n"
            f"{text[-half:]}"
        )

    def write_file(self, path: str, content: bytes | str, append: bool = False) -> int:
        """Writes a file in the task container; returns bytes written."""
        if self.cancelled:
            raise CancelledError(self.cancel_reason or "cancelled")
        if isinstance(content, str):
            content = content.encode("utf-8")
        if len(content) > 10 * 1024 * 1024:
            raise ValueError("write_file payload exceeds 10 MiB per call")
        msg = self.call({
            "type": "write_file",
            "path": path,
            "content_b64": base64.b64encode(content).decode("ascii"),
            "append": append,
        })
        if not msg.get("ok"):
            raise TaskError(str(msg.get("error", f"cannot write {path}")))
        return int(msg.get("size", len(content)))

    def http(self, method: str, url: str, headers: dict | None = None,
             body: bytes | None = None, timeout_sec: int = 120) -> dict:
        """Sends an HTTP request from inside the task container (MCP only)."""
        if self.cancelled:
            raise CancelledError(self.cancel_reason or "cancelled")
        req: dict = {"type": "http", "method": method, "url": url,
                     "timeout_sec": timeout_sec}
        if headers:
            req["headers"] = headers
        if body is not None:
            req["body_b64"] = base64.b64encode(body).decode("ascii")
        msg = self.call(req, timeout_sec=float(timeout_sec))
        if not msg.get("ok"):
            raise TaskError(str(msg.get("error", f"http {method} {url} failed")))
        raw = base64.b64decode(msg.get("body_b64") or "")
        return {
            "status": int(msg.get("status", 0)),
            "headers": msg.get("headers") or {},
            "body": raw,
            "truncated": bool(msg.get("truncated")),
        }

    def log(self, text: str) -> None:
        try:
            self._send({"type": "log", "text": text[:4000]})
        except (OSError, ProtocolError):
            pass

    def usage(self, model: str, input_tokens: int, output_tokens: int,
              cache_read_tokens: int = 0) -> None:
        try:
            self._send({
                "type": "usage",
                "model": model,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cache_read_tokens": int(cache_read_tokens),
            })
        except (OSError, ProtocolError):
            pass

    def cancel_summary(self) -> str:
        """Best summary to send when the task is cancelled early."""
        if self.final_message != "Nothing delivered yet.":
            return self.final_message
        if self.delivered:
            files = ", ".join(dict.fromkeys(self.delivered))
            return f"Stopped early (cancelled). Files written so far: {files}."
        return "Stopped early (cancelled) before any deliverable was written."

    def done(self, final_message: str) -> None:
        self.final_message = final_message
        self._send({"type": "done", "final_message": final_message})

    def error(self, message: str) -> None:
        try:
            self._send({"type": "error", "message": message[:4000]})
        except (OSError, ProtocolError):
            pass


def serve_once(port: int, handler) -> None:
    """Binds 0.0.0.0:port, accepts one connection, runs handler(session).

    `handler` receives the Session and returns the final message. `done` is
    sent here so the handler only has to produce the summary.
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    srv.settimeout(300)  # no evaluator in 5 min: exit so it can retry us
    try:
        conn_sock, _addr = srv.accept()
    finally:
        srv.close()
    conn = WSConnection(conn_sock)
    session = None
    try:
        conn.handshake()
        session = Session(conn)
        final = handler(session)
        session.done(final)
    except CancelledError:
        if session is not None:
            try:
                session.done(session.cancel_summary())
            except (OSError, ProtocolError):
                pass
    except Exception as exc:  # never die silently: end the task with a reason
        if session is not None:
            try:
                session.error(f"{type(exc).__name__}: {exc}")
            except (OSError, ProtocolError):
                pass
        raise
    finally:
        conn.close()
