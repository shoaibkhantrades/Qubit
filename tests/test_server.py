import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from qubit.server import create_app  # noqa: E402

PORT, TOKEN = 8765, "test-token"
H = {"X-Qubit-Token": TOKEN}


@pytest.fixture()
def client(tmp_path):
    ws, fe = tmp_path / "ws", tmp_path / "fe"
    ws.mkdir(), fe.mkdir()
    (fe / "index.html").write_text('<meta name="qubit-token" content="__TOKEN__">', encoding="utf-8")
    (ws / "ok.py").write_text("print('from ws')\n", encoding="utf-8")
    app = create_app(ws, TOKEN, PORT, vendor=tmp_path / "vendor", frontend=fe)
    return TestClient(app, base_url=f"http://127.0.0.1:{PORT}")


def test_health_is_public(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["ok"] is True


def test_api_requires_token(client):
    assert client.get("/api/tree").status_code == 401
    assert client.get("/api/tree", headers={"X-Qubit-Token": "nope"}).status_code == 401
    assert client.get("/api/tree", headers=H).status_code == 200


def test_host_and_origin_checked(client):
    assert client.get("/api/health", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/health", headers={"Origin": "http://evil.example"}).status_code == 403


def test_index_needs_token_and_embeds_it(client):
    assert client.get("/").status_code == 403
    assert TOKEN in client.get(f"/?t={TOKEN}").text


def test_file_roundtrip_and_traversal(client):
    assert client.put("/api/file", headers=H, json={"path": "d/new.py", "content": "a\r\nb"}).status_code == 200
    assert client.get("/api/file", headers=H, params={"path": "d/new.py"}).json()["content"] == "a\nb"
    for bad in ("../x.py", "..\\x.py", "C:/x.py"):
        assert client.put("/api/file", headers=H, json={"path": bad, "content": "x"}).status_code == 400
        assert client.get("/api/file", headers=H, params={"path": bad}).status_code == 400


def test_create_rename_delete(client):
    assert client.post("/api/create", headers=H, json={"path": "n.py"}).status_code == 200
    assert client.post("/api/create", headers=H, json={"path": "n.py"}).status_code == 409
    assert client.post("/api/rename", headers=H, json={"src": "n.py", "dst": "m.py"}).status_code == 200
    assert client.delete("/api/file", headers=H, params={"path": "m.py"}).status_code == 200
    assert client.delete("/api/file", headers=H, params={"path": ""}).status_code in (400, 404)


def test_body_too_large(client):
    r = client.put("/api/file", headers=H, json={"path": "big.txt", "content": "x" * 2_100_000})
    assert r.status_code == 413


def test_ws_rejects_bad_token_and_runs_script(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws?token=bad"):
            pass
    with client.websocket_connect(f"/ws?token={TOKEN}") as ws:
        ws.send_json({"type": "run", "path": "ok.py"})
        msgs = []
        while not msgs or msgs[-1]["type"] != "exit":
            msgs.append(ws.receive_json())
    assert msgs[-1]["code"] == 0
    assert "from ws" in "".join(m.get("data", "") for m in msgs)
