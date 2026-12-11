"""JSON-RPC 2.0 transports for Epistia: persistent stdio subprocess and Streamable HTTP."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .types import BinaryNotFoundError, EpistiaError

PROTOCOL_VERSION = "2025-03-26"


def find_epistia_binary(explicit: str | os.PathLike[str] | None = None) -> str:
    """Locate the `epistia-mcp` engine binary across standard install & dev paths."""
    candidates: list[Path] = []
    if explicit is not None:
        p = Path(explicit).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        raise BinaryNotFoundError(f"Explicit epistia-mcp binary is not executable: {p}")

    env_bin = os.environ.get("EPISTIA_MCP_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)

    which = shutil.which("epistia-mcp")
    if which:
        return which

    home = Path.home()
    candidates.extend([
        home / ".local" / "bin" / "epistia-mcp",
        home / ".cargo" / "bin" / "epistia-mcp",
    ])
    # Also check workspace builds relative to package location or CWD
    pkg_root = Path(__file__).resolve().parents[3]
    for base in (Path.cwd(), pkg_root, pkg_root.parent):
        candidates.append(base / "target" / "release" / "epistia-mcp")
        candidates.append(base / "target" / "debug" / "epistia-mcp")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)

    raise BinaryNotFoundError(
        "Could not find the `epistia-mcp` binary. Install it via `cargo install epistia-mcp` "
        "(or `cargo build --release -p epistia-mcp`), add it to PATH, or pass `binary=...`."
    )


def _decode_tool_result(result: dict[str, Any]) -> Any:
    """Extract parsed JSON payload from an MCP `tools/call` response."""
    is_error = bool(result.get("isError", False))
    content = result.get("content") or []
    text_parts = [
        item.get("text", "")
        for item in content
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    combined = "\n".join(text_parts).strip()
    if is_error:
        raise EpistiaError(combined or f"Epistia tool error: {result}")
    if not combined:
        return result
    try:
        return json.loads(combined)
    except json.JSONDecodeError:
        return combined


class StdioTransport:
    """Persistent local `epistia-mcp` subprocess transport over newline-delimited JSON-RPC 2.0."""

    def __init__(
        self,
        *,
        db: str | os.PathLike[str] | None = None,
        db_dir: str | os.PathLike[str] | None = None,
        aliases: dict[str, str | os.PathLike[str]] | None = None,
        default_db: str | None = None,
        namespace: str | None = None,
        binary: str | os.PathLike[str] | None = None,
        env: dict[str, str] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._bin = find_epistia_binary(binary)
        self._on_progress = on_progress
        self._lock = threading.Lock()
        self._next_id = 1
        self._closed = False

        cmd = [self._bin]
        if db is not None:
            cmd.append(str(Path(db).expanduser()))
        if db_dir is not None:
            cmd.extend(["--db-dir", str(Path(db_dir).expanduser())])
        if aliases:
            for name, path in aliases.items():
                cmd.extend(["--db", f"{name}={Path(path).expanduser()}"])
        if default_db is not None:
            cmd.extend(["--default", default_db])
        if namespace is not None:
            cmd.extend(["--namespace", namespace])

        proc_env = os.environ.copy()
        if env:
            proc_env.update(env)

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=proc_env,
        )
        # Drain stderr on a daemon thread so the child never blocks on a full pipe buffer
        self._stderr_tail: list[str] = []
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

        # Perform MCP initialize handshake
        self.server_info = self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "epistia-python", "version": "0.5.0"},
            },
        )
        self._notify("notifications/initialized", {})

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            self._stderr_tail.append(line.rstrip())
            if len(self._stderr_tail) > 40:
                self._stderr_tail.pop(0)

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        frame = json.dumps({"jsonrpc": "2.0", "method": method, "params": params}, ensure_ascii=False)
        assert self._proc.stdin is not None
        self._proc.stdin.write(frame + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            if self._closed:
                raise EpistiaError("Epistia client is closed")
            if self._proc.poll() is not None:
                tail = "\n".join(self._stderr_tail[-10:])
                raise EpistiaError(
                    f"epistia-mcp exited unexpectedly (code={self._proc.returncode}):\n{tail}"
                )
            req_id = self._next_id
            self._next_id += 1
            rpc_params = dict(params)
            if self._on_progress is not None and method == "tools/call":
                meta = dict(rpc_params.get("_meta") or {})
                meta.setdefault("progressToken", f"py-{req_id}")
                rpc_params["_meta"] = meta
            frame = json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": rpc_params},
                ensure_ascii=False,
            )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(frame + "\n")
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if not line:
                    tail = "\n".join(self._stderr_tail[-10:])
                    raise EpistiaError(
                        f"epistia-mcp closed stdout unexpectedly (code={self._proc.poll()}):\n{tail}"
                    )
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                # Interleaved server notification (e.g. notifications/progress)
                if "id" not in msg:
                    if self._on_progress and msg.get("method") == "notifications/progress":
                        self._on_progress(msg.get("params") or {})
                    continue
                if msg.get("id") != req_id:
                    continue
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    raise EpistiaError(f"JSON-RPC error {err.get('code')}: {err.get('message')}")
                return msg.get("result")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return _decode_tool_result(res)

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._rpc("tools/list", {})
        return list(res.get("tools") or [])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        self._stderr_thread.join(timeout=1.0)
        for pipe in (self._proc.stdout, self._proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except OSError:
                pass


class HttpTransport:
    """Remote Streamable HTTP MCP (2025-03-26) client for `epistia-mcp --http HOST:PORT`."""

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 120.0,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._url = url
        self._token = token
        self._timeout = timeout
        self._on_progress = on_progress
        self._lock = threading.Lock()
        self._next_id = 1
        self._session_id: str | None = None

        self.server_info = self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "epistia-python", "version": "0.5.0"},
            },
        )

    def _parse_response(self, content_type: str, raw: str, req_id: int) -> dict[str, Any]:
        """Parse either plain JSON or Streamable HTTP SSE (`text/event-stream`) frames."""
        if "text/event-stream" not in content_type.lower() and not raw.lstrip().startswith(("event:", "data:")):
            return json.loads(raw)

        final_msg: dict[str, Any] | None = None
        for block in raw.split("\n\n"):
            data_lines = [
                line[5:].lstrip()
                for line in block.splitlines()
                if line.startswith("data:")
            ]
            if not data_lines:
                continue
            payload = "\n".join(data_lines).strip()
            if not payload:
                continue
            msg = json.loads(payload)
            if "id" not in msg:
                if self._on_progress and msg.get("method") == "notifications/progress":
                    self._on_progress(msg.get("params") or {})
                continue
            if msg.get("id") == req_id:
                final_msg = msg
        if final_msg is None:
            raise EpistiaError(f"SSE stream from {self._url} did not contain JSON-RPC response id={req_id}")
        return final_msg

    def _rpc(self, method: str, params: dict[str, Any]) -> Any:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            rpc_params = dict(params)
            if self._on_progress is not None and method == "tools/call":
                meta = dict(rpc_params.get("_meta") or {})
                meta.setdefault("progressToken", f"py-{req_id}")
                rpc_params["_meta"] = meta
            payload = json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": rpc_params},
                ensure_ascii=False,
            ).encode("utf-8")
            accept = (
                "application/json, text/event-stream"
                if self._on_progress is not None
                else "application/json"
            )
            headers = {
                "Content-Type": "application/json",
                "Accept": accept,
            }
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"
            if self._session_id:
                headers["Mcp-Session-Id"] = self._session_id

            req = urllib.request.Request(self._url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    sid = resp.headers.get("Mcp-Session-Id")
                    if sid:
                        self._session_id = sid
                    content_type = resp.headers.get("Content-Type", "")
                    raw = resp.read().decode("utf-8")
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")[:400]
                e.close()
                raise EpistiaError(f"HTTP {e.code} from {self._url}: {body}") from e
            except Exception as e:
                raise EpistiaError(f"Connection error to {self._url}: {e}") from e

            msg = self._parse_response(content_type, raw, req_id)
            if "error" in msg and msg["error"] is not None:
                err = msg["error"]
                raise EpistiaError(f"JSON-RPC error {err.get('code')}: {err.get('message')}")
            return msg.get("result")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return _decode_tool_result(res)

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._rpc("tools/list", {})
        return list(res.get("tools") or [])

    def close(self) -> None:
        return None
