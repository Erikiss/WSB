"""Council HTTP API: validation, lifecycle with and without measurement, storage, restart, cancel, exports.

Offline: the tests/test_api.py client fixture (WSB_HOME=tmp_path, WSB_LLM=mock, both API keys removed), with a fresh
CouncilTasks per test. The measuring test runs neox-tiny on the shared job queue (torch, a few seconds).
"""
import json
from copy import deepcopy
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from wsbench.assist import mock, openrouter
from wsbench.council import export, store, tally
from wsbench.server import app as app_module
from wsbench.server.app import app

FIXTURES = Path(__file__).parent / "fixtures" / "golf_mini"
FABLE, SOL, NEON = openrouter.DEFAULT_ROLES.values()
ROW_FIELDS = set("""council_id created idea model id author_label author_model claim statement kind random_draw
duplicate_of keep reviews majority selected rule_selected chair_selected chair_predict predictions_by_member
council_predict measured status measured_class dloss rel control_ratio passed total error agree agree_chair
decided_by seal""".split())


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.setenv("WSB_GOLF_DIR", str(FIXTURES))
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(app_module, "council_tasks", store.CouncilTasks())
    with TestClient(app) as test_client:
        yield test_client


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error"} and body["error"]["code"] == code and body["error"]["message"]


def start(client, **body):
    response = client.post("/api/council/start", json={"text": mock.SOURCE_TEXT, "model": "neox-tiny", **body})
    assert response.status_code == 200, response.text
    assert set(response.json()) == {"council_id"}
    return response.json()["council_id"]


def wait(client, council_id, until=("done", "cancelled", "error")):
    deadline = monotonic() + 60
    while True:
        record = client.get(f"/api/council/{council_id}").json()
        if record["status"] in until:
            return record
        assert monotonic() < deadline, record["stage"]
        sleep(0.05)


def label_of(record, model_id):
    return next(label for label, m in record["labels"].items() if m == model_id)


def test_council_rejects_bad_requests_and_unknown_ids(client, monkeypatch):
    for body in ({}, {"text": ""}, {"text": "x", "model": "modadd"}, {"text": "x", "members": [SOL]},
                 {"text": "x", "members": [SOL, SOL]}, {"text": "x", "members": ["a", "b", "c", "d", "e", "f"]},
                 {"text": "x", "members": [SOL, 5]}, {"text": "x", "chairman": ""}, {"text": "x", "budget_usd": 0},
                 {"text": "x", "budget_usd": 50}, {"text": "x", "execute": "yes"}, {"text": "x", "light": [NEON + "x"]},
                 {"text": "x", "chairman": FABLE}, {"text": "x", "members": [SOL, NEON], "chairman": FABLE},
                 {"text": "x" * 32_001}):
        assert_error(client.post("/api/council/start", json=body), 400, "E_BAD_REQUEST")
    assert_error(client.post("/api/council/start", json=["text"]), 400, "E_BAD_REQUEST")
    monkeypatch.delenv("WSB_LLM")                     # live mode, and neither key is set
    response = client.post("/api/council/start", json={"text": "x"})
    assert_error(response, 400, "E_BAD_REQUEST")
    assert "at least two members must be callable" in response.json()["error"]["message"]
    for council_id in ("0" * 32, "..%2Fsecret", "not-an-id", "0" * 31 + "g"):
        for suffix in ("", "/rows", "/brief"):
            assert_error(client.get(f"/api/council/{council_id}{suffix}"), 404, "E_NOT_FOUND")
        assert_error(client.post(f"/api/council/{council_id}/cancel"), 404, "E_NOT_FOUND")
    for limit in (0, 201, "x"):
        assert_error(client.get(f"/api/council?limit={limit}"), 400, "E_BAD_REQUEST")
    assert client.get("/api/council").json() == {"councils": []}
    assert client.get("/api/council/latest").json() == {"council": None}


def test_config_gives_the_defaults_and_limits(client):
    config = client.get("/api/council/config").json()
    assert config["members"] == [FABLE, SOL, NEON] and config["light"] == [FABLE] and config["chairman"] == SOL
    assert config["fable_warning"] == "Fable may refuse prompts that contain other models' output."
    assert (config["min_members"], config["max_members"], config["max_budget_usd"]) == (2, 5, 5.0)
    assert (config["max_statements"], config["max_selected"], config["max_measured"]) == (8, 8, 16)
    assert config["schema"] == "wsbench.council/1" and config["models"] == ["pythia-14m", "neox-tiny"]


def test_council_decides_without_measuring(client, tmp_path):
    council_id = start(client, execute=False)
    record = wait(client, council_id)
    assert record["status"] == "done" and record["stage"] == "finished" and record["error"] is None
    assert record["storage_error"] is None and record["run"] is None and record["scores"] is None
    assert record["request"] == dict(text=mock.SOURCE_TEXT, model="neox-tiny", members=[FABLE, SOL, NEON], light=[FABLE],
                                     chairman=SOL, allow_light_chair=False, budget_usd=1.0, execute=False,
                                     conclude=True)
    assert sorted(record["labels"].values()) == sorted([FABLE, SOL, NEON]) and len(record["proposals"]) == 3
    assert all(r["reviewer"] not in r["shown"] for r in record["reviews"])
    candidates = {s["id"] for p in record["proposals"] for s in p["statements"] if s["duplicate_of"] is None}
    assert {row["id"] for row in record["decision"]["selected"]} <= candidates
    assert record["decision"]["by"] == "chairman" and record["seal"] == tally.seal(tally.seal_payload(record))
    assert record["provenance"]["llm"] == "mock" and len(record["provenance"]["card_sha256"]) == 64
    assert set(record["provenance"]["prompt_sha256"]) == {"propose", "review", "predict", "decide", "conclude"}
    stored = json.loads((tmp_path / "council" / f"council-{council_id}.json").read_text("utf-8"))
    assert stored == record == store.CouncilTasks().get(council_id)      # a new process reads the same record
    listed = client.get("/api/council?limit=5").json()["councils"]
    assert [row["council_id"] for row in listed] == [council_id]
    assert listed[0]["decided_by"] == "chairman" and listed[0]["selected"] == len(record["decision"]["selected"])
    assert client.get("/api/council/latest").json()["council"] == record
    assert client.post(f"/api/council/{council_id}/cancel").json() == {"ok": True}    # finished: nothing to cancel
    assert client.get(f"/api/council/{council_id}").json()["status"] == "done"


def test_council_measures_the_pool_and_scores_every_predictor(client):
    council_id = start(client)
    record = wait(client, council_id)
    assert record["status"] == "done" and record["stopped"] is None
    run = record["run"]
    stored_run = client.get(f"/api/runs/{run['run_id']}").json()
    assert stored_run["source"] == "council" and stored_run["script"] == run["script"]
    status = {v["source"]: v["status"] for v in run["verdicts"]}
    assert status == {
        "gauge fold_ln(); center_writers(); ln_to_rms(); rotate(resid, orth)": "CONFIRMED",
        "gauge rotate(resid, orth)": "REFUTED",
        "edit rotate(resid, orth, layers=[2], embed=false, unembed=false)": "MEASURED",
        "gauge fold_ln(); rotate(resid, orth1)": "CONFIRMED", "edit delete(L[mid])": "MEASURED",
        "gauge permute(L[1].mlp, randperm)": "CONFIRMED", "approx(0.001) scale(resid, 2)": "CONFIRMED"}
    assert all(set(v) == {"line", "label", "source", "model", "claim", "tol", "status", "measured", "metrics", "hints",
                          "warnings", "error", "elapsed_ms", "predicted", "agree"} for v in run["verdicts"])
    chosen = record["decision"]["predictions"]
    for v in run["verdicts"]:
        expected = chosen.get(v["label"], record["tally"]["statements"][v["label"]]["majority"])
        assert v["predicted"] == expected and v["agree"] == "agree"
    scores = record["scores"]
    neon, sol, fable = (scores["members"][label_of(record, m)] for m in (NEON, SOL, FABLE))
    assert (neon["agree"], neon["disagree"], neon["trivial"]) == (4, 1, 2)
    assert neon["by_kind"]["gauge"]["disagree"] == 1 and neon["hit_rate_nontrivial"] == pytest.approx(2 / 3, abs=1e-6)
    assert (sol["agree"], sol["disagree"], sol["coverage"]) == (4, 0, 1.0) and sol["own"]["n_asked"] == 0
    assert fable["light"] and fable["own"]["agree"] == 3 and fable["others"]["n_asked"] == 0
    assert scores["chairman"]["hit_rate"] == 1.0 and scores["chairman"]["n_predicted"] == 6
    assert (scores["majority"]["agree"], scores["majority"]["disagree"]) == (6, 1)
    assert scores["statuses"] == {"CONFIRMED": 4, "REFUTED": 1, "MEASURED": 2} and scores["n_measured"] == 7
    assert scores["by_kind"] == {"gauge": {"measured": 4, "statuses": {"CONFIRMED": 3, "REFUTED": 1}},
                                 "approx": {"measured": 1, "statuses": {"CONFIRMED": 1}},
                                 "edit": {"measured": 2, "statuses": {"MEASURED": 2}}}
    conclusion = record["conclusion"]
    assert conclusion["kind"] == "interpretation" and conclusion["text"] == mock.COUNCIL_CONCLUSION
    assert conclusion["table_text"].splitlines()[0] == "id | statement | status | measured | predicted | agree"
    assert "Single random draw" in conclusion["table_text"] and export.seal_ok(record)
    rows = client.get(f"/api/council/{council_id}/rows").json()["rows"]
    assert len(rows) == 8 and all(set(row) == ROW_FIELDS for row in rows)
    (dup,) = [row for row in rows if row["duplicate_of"]]
    twin = next(row for row in rows if row["id"] == dup["duplicate_of"])
    for key in ("status", "measured_class", "dloss", "majority", "keep", "selected", "predictions_by_member"):
        assert dup[key] == twin[key]
    assert all(row["measured"] and row["seal"] == record["seal"] for row in rows)
    assert {row["predictions_by_member"].get(NEON) for row in rows if row["statement"] == "gauge rotate(resid, orth)"} \
        == {"exact"}
    assert client.get("/api/health").json() == {"version": "0.1.0", "ok": True, "llm": "mock", "arc_local": True,
                                                "models_local": {"pythia-14m": False}, "anthropic": False,
                                                "agent": True}


def test_brief_has_no_model_prose_unless_asked(client):
    council_id = start(client)
    record = wait(client, council_id)
    text = client.get(f"/api/council/{council_id}/brief").json()["text"]
    assert text == export.brief(record) and mock.SOURCE_TEXT in text and council_id in text
    assert all(f"{row['id']}: {row['source']} | predicted {row['predict']}" in text
               for row in record["decision"]["selected"])
    prose = [record["decision"]["text"], record["decision"]["open"], record["conclusion"]["text"],
             *(r["note"] for r in record["reviews"]), *(s["claim"] for p in record["proposals"] for s in p["statements"])]
    assert not any(piece in text for piece in prose)
    assert text.endswith(export.CONTINUE) and "Single random draw" in text
    with_prose = client.get(f"/api/council/{council_id}/brief?prose=1").json()["text"]
    assert all(piece in with_prose for piece in prose[:3]) and "Model-written texts" in with_prose
    assert export.brief(record) == export.brief(deepcopy(record))        # deterministic


def test_light_member_chair_runs_only_when_allowed(client, monkeypatch):
    calls = []
    real_chat = openrouter.chat

    def spy(role, model_id, system, messages):
        calls.append((role, model_id))
        return real_chat(role, model_id, system, messages)

    monkeypatch.setattr(openrouter, "chat", spy)
    assert_error(client.post("/api/council/start", json={"text": "x", "model": "neox-tiny", "chairman": FABLE}),
                 400, "E_BAD_REQUEST")
    record = wait(client, start(client, chairman=FABLE, allow_light_chair=True, execute=False))
    assert record["decision"]["by"] == "chairman" and record["decision"]["model"] == FABLE
    assert ("council-decide", FABLE) in calls and ("council-review", FABLE) not in calls
    calls.clear()
    record = wait(client, start(client, light=[], execute=False))
    assert record["light"] == [] and ("council-review", FABLE) in calls


def test_cancel_reaches_a_terminal_status(client, monkeypatch):
    entered, release = Event(), Event()
    real_chat = openrouter.chat
    roles = []

    def slow_chat(role, model_id, system, messages):
        roles.append(role)
        if role == "council-propose":
            entered.set()
            release.wait(10)
        return real_chat(role, model_id, system, messages)

    monkeypatch.setattr(openrouter, "chat", slow_chat)
    council_id = start(client)
    assert entered.wait(10)
    assert client.get(f"/api/council/{council_id}").json()["status"] == "running"
    assert client.get("/api/council/latest").json()["council"]["council_id"] == council_id
    assert client.post(f"/api/council/{council_id}/cancel").json() == {"ok": True}
    pending = client.get(f"/api/council/{council_id}").json()          # what a reloaded tab reads
    assert pending["status"] == "running" and pending["cancel_requested"] is True
    release.set()
    record = wait(client, council_id)
    assert record["status"] == "cancelled" and record["stopped"] == "cancelled" and record["finished"]
    assert set(roles) == {"council-propose"} and record["decision"] is None and "cancel_requested" not in record
    assert store.load(council_id)["status"] == "cancelled"


def test_an_interrupted_council_is_an_error_that_keeps_its_decision(client, tmp_path):
    record = wait(client, start(client, execute=False))
    record.update(council_id="0" * 31 + "7", status="running", stage="measure", finished=None, created=1.0)
    folder = tmp_path / "council"
    (folder / f"council-{record['council_id']}.json").write_text(json.dumps(record), "utf-8")
    loaded = client.get(f"/api/council/{record['council_id']}").json()
    assert loaded["status"] == "error" and loaded["stage"] == "measure"
    assert loaded["error"] == {"code": "E_RUNTIME", "message": "interrupted: the server restarted"}
    assert loaded["decision"] == record["decision"] and loaded["seal"] == record["seal"]
    fresh = store.CouncilTasks()                     # a restarted server: nothing in memory
    assert fresh.get(record["council_id"])["status"] == "error"
    assert [row["status"] for row in fresh.list()] == ["done", "error"]
    assert fresh.latest()["status"] == "done"        # the stored council created last
    assert json.loads((folder / f"council-{record['council_id']}.json").read_text())["status"] == "running"


def test_a_failed_write_is_reported_as_storage_error(client, tmp_path):
    (tmp_path / "council").write_text("a file where the folder should be")
    council_id = start(client, execute=False)
    record = wait(client, council_id)
    assert record["status"] == "done" and record["storage_error"]
    assert client.get("/api/council/latest").json()["council"]["storage_error"] == record["storage_error"]
    assert client.get("/api/council").json()["councils"][0]["storage_error"] == record["storage_error"]
    assert store.load(council_id) is None


def test_text_that_cannot_be_stored_as_utf8_is_rejected(client):
    body = b'{"text": "Rotation \\ud83d of the residual stream", "model": "neox-tiny", "execute": false}'
    response = client.post("/api/council/start", content=body, headers={"content-type": "application/json"})
    assert_error(response, 400, "E_BAD_REQUEST")
    assert "broken character" in response.json()["error"]["message"]
    assert client.get("/api/council").json() == {"councils": []}
    idea = "Die Rotation ändert nichts 🙂"
    record = wait(client, start(client, text=idea, execute=False))
    assert record["request"]["text"] == idea and record["storage_error"] is None
    assert store.load(record["council_id"]) == record
    record["decision"]["text"] = "a model reply can still carry a lone surrogate \udce4"
    assert store.save(record) is None
    assert store.load(record["council_id"])["decision"]["text"] == record["decision"]["text"]


def test_a_council_just_started_is_never_reported_as_interrupted(client, monkeypatch):
    tasks, seen, real_save = app_module.council_tasks, [], store.save

    def save(record):
        problem = real_save(record)                 # from here on the file is on disk
        if not seen:
            seen.append((tasks.latest()["status"], [row["status"] for row in tasks.list()]))
        return problem

    monkeypatch.setattr(store, "save", save)
    record = wait(client, start(client, execute=False))
    assert record["status"] == "done" and seen == [("running", ["running"])]


def test_latest_and_list_read_stored_files_once(client, monkeypatch):
    first = wait(client, start(client, execute=False))
    second = wait(client, start(client, execute=False))
    fresh = store.CouncilTasks()
    loads = []
    real_load = store.load
    monkeypatch.setattr(store, "load", lambda council_id: loads.append(council_id) or real_load(council_id))
    assert [row["council_id"] for row in fresh.list()] == [second["council_id"], first["council_id"]]
    assert fresh.latest()["council_id"] == second["council_id"]
    assert sorted(loads) == sorted([first["council_id"], second["council_id"], second["council_id"]])
    loads.clear()
    fresh.list()
    fresh.latest()
    assert loads == [second["council_id"]]            # summaries are cached; latest loads only the newest record


def test_a_broken_character_in_a_model_reply_is_cleaned_and_the_record_stays_readable(client, monkeypatch):
    # A provider can send a JSON-escaped unpaired surrogate. The record must still be stored and returned as UTF-8.
    real_chat = openrouter.chat

    def broken(role, model_id, system, messages):
        reply = real_chat(role, model_id, system, messages)
        if role == "council-review":
            reply = dict(reply, text=reply["text"] + "\ud800")
        return reply

    monkeypatch.setattr(openrouter, "chat", broken)
    council_id = start(client, execute=False)
    record = wait(client, council_id)
    assert record["status"] == "done" and record.get("storage_error") is None
    texts = [review["reply"]["text"] for review in record["reviews"] if review.get("reply")]
    assert texts and all("�" in text for text in texts)
    for path in (f"/api/council/{council_id}", "/api/council/latest", f"/api/council/{council_id}/rows",
                 f"/api/council/{council_id}/brief", "/api/council"):
        assert client.get(path).status_code == 200, path
