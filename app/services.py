import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from app.config import get_settings

logger = logging.getLogger("rag.services")

INSPECTOR_URL = re.compile(r"https?://\S*MCP_(?:INSPECTOR_API|PROXY_AUTH)_TOKEN=\S+")
START_TIMEOUT_S = 30
STOP_TIMEOUT_S = 5


class ServiceError(Exception):
    """A start or stop that cannot be done; the message is shown to the user."""


@dataclass
class Service:
    name: str
    label: str
    process: subprocess.Popen | None = None
    started_at: float | None = None
    url: str | None = None
    error: str | None = None
    stop_requested: bool = False
    log: deque = field(default_factory=lambda: deque(maxlen=40))
    lock: threading.Lock = field(default_factory=threading.Lock)

    # ---- state ------------------------------------------------------------------
    def _alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def state(self) -> str:
        if self._alive():
            return "running" if self._ready() else "starting"
        if self.process is not None and self.process.returncode not in (0, None) and self.error:
            return "failed"
        return "stopped"

    def _ready(self) -> bool:
        if self.name == "mcp":
            s = get_settings()
            return _port_open(_connect_host(s.mcp_host), s.mcp_port)
        return self.url is not None

    def snapshot(self) -> dict:
        with self.lock:
            if self.process is not None and not self._alive() and self.error is None and self.process.returncode and not self.stop_requested:
                self.error = self._failure_message()
            state = self.state()
            if state == "starting" and self.started_at and time.time() - self.started_at > START_TIMEOUT_S:
                self.error = f"{self.label} did not become ready in {START_TIMEOUT_S} s."
            return {
                "name": self.name,
                "label": self.label,
                "state": state,
                "running": state in ("starting", "running"),
                "pid": self.process.pid if self._alive() else None,
                "url": self.url if state == "running" else None,
                "error": self.error,
                "log": list(self.log)[-8:],
            }

    def _failure_message(self) -> str:
        tail = " ".join(list(self.log)[-3:]).strip()
        return f"{self.label} stopped with exit code {self.process.returncode}." + (f" {tail}" if tail else "")

    # ---- start / stop -----------------------------------------------------------
    def start(self, argv: list[str], env: dict[str, str], url: str | None) -> None:
        with self.lock:
            if self._alive():
                return
            self.error, self.log, self.url, self.stop_requested = None, deque(maxlen=40), url, False
            kwargs: dict = {}
            if os.name == "nt":
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            try:
                self.process = subprocess.Popen(
                    argv,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **kwargs,
                )
            except OSError as exc:
                self.process = None
                raise ServiceError(f"Could not start {self.label}: {exc}") from exc
            self.started_at = time.time()
            threading.Thread(target=self._drain, args=(self.process,), daemon=True).start()
            logger.info("started %s (pid %s)", self.name, self.process.pid)

    def _drain(self, process: subprocess.Popen) -> None:
        """Read the output so the child never blocks on a full pipe; the Inspector prints its link here."""
        for line in process.stdout:
            line = line.rstrip()
            if not line:
                continue
            self.log.append(line[:300])
            if self.name == "inspector" and self.url is None:
                match = INSPECTOR_URL.search(line)
                if match:
                    self.url = match.group(0)

    def stop(self) -> None:
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None:
                return
            self.stop_requested = True
            _kill_tree(process)
            self.url, self.error = None, None
            logger.info("stopped %s", self.name)


def _kill_tree(process: subprocess.Popen) -> None:
    """Stop the process and everything it started (npx starts node, which does the real work)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            try:
                os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.kill()
        process.wait(timeout=STOP_TIMEOUT_S)


def _connect_host(host: str) -> str:
    return "127.0.0.1" if host in ("0.0.0.0", "::", "") else host


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


SERVICES: dict[str, Service] = {
    "mcp": Service("mcp", "MCP server"),
    "inspector": Service("inspector", "MCP Inspector"),
}


def enabled() -> bool:
    return get_settings().process_control


def _get(name: str) -> Service:
    if name not in SERVICES:
        raise ServiceError(f"Unknown service '{name}'. Available: {', '.join(SERVICES)}.")
    return SERVICES[name]


def list_services() -> list[dict]:
    return [service.snapshot() for service in SERVICES.values()]


def start_service(name: str) -> dict:
    service = _get(name)
    settings = get_settings()
    if name == "mcp":
        token = settings.mcp_http_token
        if token is None or not token.get_secret_value():
            raise ServiceError("MCP_HTTP_TOKEN is not set in .env. The HTTP server will not start without a token.")
        if _port_open(_connect_host(settings.mcp_host), settings.mcp_port) and not service._alive():
            raise ServiceError(f"Port {settings.mcp_port} is already in use (is the MCP server already running elsewhere?).")
        argv = [sys.executable, "-m", "app.mcp_server", "--transport", "http",
                "--host", settings.mcp_host, "--port", str(settings.mcp_port)]
        service.start(argv, os.environ.copy(), url=f"http://{_connect_host(settings.mcp_host)}:{settings.mcp_port}/mcp")
    else:
        npx = shutil.which("npx")
        if npx is None:
            raise ServiceError("npx was not found. Install Node.js on the machine that runs the API to use the Inspector.")
        env = os.environ.copy()
        env.update({
            "HOST": "127.0.0.1",
            "CLIENT_PORT": str(settings.inspector_client_port),
            "SERVER_PORT": str(settings.inspector_server_port),
            "MCP_AUTO_OPEN_ENABLED": "false",
        })
        service.start([npx, "-y", "@modelcontextprotocol/inspector"], env, url=None)
    return service.snapshot()


def stop_service(name: str) -> dict:
    service = _get(name)
    service.stop()
    return service.snapshot()


def stop_all() -> None:
    for service in SERVICES.values():
        try:
            service.stop()
        except Exception:  # shutting down: never block the exit
            logger.exception("could not stop %s", service.name)