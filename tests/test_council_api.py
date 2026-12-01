"""HTTP lifecycle, persistence and interruption handling for Council decisions."""
import json
from threading import Event
from time import monotonic, sleep
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from wsbench.assist import council
from wsbench.assist.council_tasks import CouncilTasks
from wsbench.server import app as server


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.delenv("WSB_COUNCIL_URL", raising=False)
    monkeypatch.setattr(server, "council_tasks", CouncilTasks())
    with TestClient(server.app) as client:
        yield client


def start(client, text):
    response = client.post("/api/council/start", json={"text": text})
    assert response.status_code == 200
    return response.json()["council_id"]


def finish(client, task_id):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        response = client.get("/api/council/" + task_id)
        assert response.status_code == 200
        record = response.json()
        if record["status"] != "running":
            return record
        sleep(.01)
    pytest.fail("The Council did not finish")


def test_result_handoff_and_latest_are_durable(client, monkeypatch, tmp_path):
    entered, release = Event(), Event()
    conversation_id = str(uuid4())

    def deliberate(text, remember):
        remember(conversation_id)
        if text == "first question":
            entered.set()
            assert release.wait(5)
        return {"stage1": [{"model": "member", "response": text}], "stage2": [],
                "stage3": {"model": "chair", "response": text}, "metadata": {"aggregate_rankings": []}}

    monkeypatch.setattr(council, "deliberate", deliberate)
    assert client.get("/api/council/latest").json() == {"council": None}
    first = start(client, " first question ")
    try:
        assert entered.wait(5)
        path = tmp_path / "council_history" / f"{first}.json"
        running = client.get("/api/council/" + first).json()
        assert json.loads(path.read_text()) == running
        assert (running["status"], running["conversation_id"], running["mode"]) == ("running", conversation_id, "mock")
        second = start(client, "second question")
        recent = finish(client, second)
        assert recent["status"] == "done"
    finally:
        release.set()
    finished = finish(client, first)
    assert finished["result"]["stage3"]["response"] == finished["text"] == "first question"
    assert finished["status"] == "done" and finished["error"] is None
    assert json.loads(path.read_text()) == finished
    monkeypatch.setattr(server, "council_tasks", CouncilTasks())
    assert client.get("/api/council/" + first).json() == finished
    assert client.get("/api/council/latest").json() == {"council": recent}


def test_failed_or_interrupted_council_keeps_conversation_reference(client, monkeypatch, tmp_path):
    conversation_id = str(uuid4())
    calls = []

    def deliberate(text, remember):
        calls.append(text)
        remember(conversation_id)
        raise council.CouncilError("The synthesis failed.")

    monkeypatch.setattr(council, "deliberate", deliberate)
    task_id = start(client, "A question")
    failed = finish(client, task_id)
    assert failed["error"] == {"code": "E_COUNCIL", "message": "The synthesis failed."}
    assert failed["status"] == "error" and failed["result"] is None and failed["conversation_id"] == conversation_id
    # Simulate the last checkpoint of a process that stopped after opening the conversation.
    path = tmp_path / "council_history" / f"{task_id}.json"
    path.write_text(json.dumps({**failed, "status": "running", "error": None}))
    monkeypatch.setattr(server, "council_tasks", CouncilTasks())
    interrupted = client.get("/api/council/latest").json()["council"]
    assert interrupted["status"] == "error" and interrupted["error"]["code"] == "E_INTERRUPTED"
    assert interrupted["conversation_id"] == conversation_id and interrupted["result"] is None
    assert client.get("/api/council/" + task_id).json() == interrupted
    assert calls == ["A question"]


def test_invalid_or_unconfigured_requests_never_start(client, monkeypatch):
    for payload in ({}, {"text": " \t"}, {"text": "x" * 32001}):
        response = client.post("/api/council/start", json=payload)
        assert response.status_code == 400 and response.json()["error"]["code"] == "E_BAD_REQUEST"
    monkeypatch.delenv("WSB_LLM")
    assert client.get("/api/health").json()["council"] == "unconfigured"
    response = client.post("/api/council/start", json={"text": "question"})
    assert response.status_code == 503 and response.json()["error"]["code"] == "E_COUNCIL_UNCONFIGURED"
    assert client.get("/api/council/latest").json() == {"council": None}
    assert client.get("/api/council/unknown").status_code == 404


def test_unwritable_history_fails_before_deliberation(client, monkeypatch, tmp_path):
    (tmp_path / "council_history").write_text("not a directory")
    monkeypatch.setattr(council, "deliberate", lambda *_: pytest.fail("unexpected Council call"))
    response = client.post("/api/council/start", json={"text": "question"})
    assert response.status_code == 500 and response.json()["error"]["code"] == "E_STORAGE"
