"""The sidebar switches: starting and stopping the MCP server and Inspector (app/services.py)."""
import sys
import time

import pytest
from fastapi.testclient import TestClient

from app import api, services
from app.config import get_settings


def wait_for(predicate, seconds=5):
    end = time.time() + seconds
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def svc():
    service = services.Service("inspector", "MCP Inspector")
    yield service
    service.stop()


def test_inspector_link_is_read_from_output(svc):
    code = "import time; print('Starting', flush=True); print('open http://localhost:6274/?MCP_PROXY_AUTH_TOKEN=abc123', flush=True); time.sleep(30)"
    svc.start([sys.executable, "-c", code], env={}, url=None)
    assert wait_for(lambda: svc.snapshot()["state"] == "running")
    assert svc.snapshot()["url"] == "http://localhost:6274/?MCP_PROXY_AUTH_TOKEN=abc123"


def test_stop_ends_the_process_and_is_not_reported_as_a_failure(svc):
    svc.start([sys.executable, "-c", "import time; time.sleep(30)"], env={}, url="x")
    assert svc.snapshot()["running"]
    svc.stop()
    snap = svc.snapshot()
    assert snap["state"] == "stopped" and snap["error"] is None and snap["pid"] is None


def test_a_crash_is_reported_with_its_last_output(svc):
    svc.start([sys.executable, "-c", "print('boom: bad config'); raise SystemExit(2)"], env={}, url=None)
    assert wait_for(lambda: svc.snapshot()["state"] == "failed")
    assert "exit code 2" in svc.snapshot()["error"] and "boom: bad config" in svc.snapshot()["error"]


def test_starting_twice_keeps_one_process(svc):
    svc.start([sys.executable, "-c", "import time; time.sleep(30)"], env={}, url="x")
    pid = svc.process.pid
    svc.start([sys.executable, "-c", "import time; time.sleep(30)"], env={}, url="x")
    assert svc.process.pid == pid

def test_inspector_link_with_all_addresses_is_made_openable(svc):
    code = "import time; print('   http://0.0.0.0:6274?MCP_INSPECTOR_API_TOKEN=t1', flush=True); time.sleep(30)"
    svc.start([sys.executable, "-c", code], env={}, url=None)
    assert wait_for(lambda: svc.snapshot()["state"] == "running")
    assert svc.snapshot()["url"] == "http://localhost:6274?MCP_INSPECTOR_API_TOKEN=t1"

def _captured_inspector_env(monkeypatch, host):
    captured = {}
    monkeypatch.setattr(get_settings(), "inspector_host", host)
    monkeypatch.setattr(services.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(services.SERVICES["inspector"], "start", lambda argv, env, url: captured.update(env=env))
    monkeypatch.setattr(services.SERVICES["inspector"], "snapshot", lambda: {})
    services.start_service("inspector")
    return captured["env"]


def test_inspector_binds_loopback_by_default(monkeypatch):
    env = _captured_inspector_env(monkeypatch, "127.0.0.1")
    assert env["HOST"] == "127.0.0.1" and "DANGEROUSLY_BIND_ALL_INTERFACES" not in env


def test_inspector_all_interfaces_is_explicit(monkeypatch):
    env = _captured_inspector_env(monkeypatch, "0.0.0.0")
    assert env["HOST"] == "0.0.0.0" and env["DANGEROUSLY_BIND_ALL_INTERFACES"] == "true"

    
def test_mcp_needs_a_token(monkeypatch):
    monkeypatch.setattr(get_settings(), "mcp_http_token", None)
    with pytest.raises(services.ServiceError, match="MCP_HTTP_TOKEN"):
        services.start_service("mcp")


def test_inspector_needs_node(monkeypatch):
    monkeypatch.setattr(services.shutil, "which", lambda _: None)
    with pytest.raises(services.ServiceError, match="Node.js"):
        services.start_service("inspector")


def test_unknown_service():
    with pytest.raises(services.ServiceError, match="Unknown service"):
        services.start_service("rm -rf")


# ---- the API ----------------------------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "_warm_up", lambda app: None)
    monkeypatch.setattr(get_settings(), "api_token", None)
    return TestClient(api.app)


def test_listing_says_disabled_by_default(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "process_control", False)
    assert client.get("/services").json() == {"enabled": False, "services": []}


def test_start_is_refused_when_disabled(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "process_control", False)
    response = client.post("/services/mcp/start")
    assert response.status_code == 403 and "PROCESS_CONTROL" in response.json()["detail"]


def test_listing_when_enabled(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "process_control", True)
    body = client.get("/services").json()
    assert body["enabled"] and [s["name"] for s in body["services"]] == ["mcp", "inspector"]


def test_errors_map_to_status_codes(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "process_control", True)
    monkeypatch.setattr(get_settings(), "mcp_http_token", None)
    assert client.post("/services/mcp/start").status_code == 409
    assert client.post("/services/nope/start").status_code == 404
    assert client.post("/services/mcp/restart").status_code == 422


def test_token_is_required(client, monkeypatch):
    from pydantic import SecretStr
    monkeypatch.setattr(get_settings(), "process_control", True)
    monkeypatch.setattr(get_settings(), "api_token", SecretStr("secret"))
    assert client.get("/services").status_code == 401
    assert client.post("/services/mcp/stop").status_code == 401
    assert client.get("/services", headers={"Authorization": "Bearer secret"}).status_code == 200

def test_inspector_link_new_format(svc):
    code = (
        "import time\n"
        "print('MCP Inspector Web is up and running at:', flush=True)\n"
        "print('   http://127.0.0.1:6274?MCP_INSPECTOR_API_TOKEN=abc123', flush=True)\n"
        "print('   Secrets: OS keychain', flush=True)\n"
        "time.sleep(30)\n"
    )
    svc.start([sys.executable, "-c", code], env={}, url=None)
    assert wait_for(lambda: svc.snapshot()["state"] == "running")
    assert svc.snapshot()["url"] == "http://127.0.0.1:6274?MCP_INSPECTOR_API_TOKEN=abc123"