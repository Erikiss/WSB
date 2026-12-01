"""The Council tab's static contract: tab order, the element ids app.js uses, the council endpoints it calls, the Fable
warning and the credits line.

Offline and torch-free (the tests/test_api.py client fixture pattern); only the page and its static files are requested.
The behaviour in a browser was checked by hand in Chromium against a mock-mode server (NOTES.md, Council).
"""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wsbench.server.app import app

FIXTURES = Path(__file__).parent / "fixtures" / "golf_mini"
FABLE_WARNING = "Fable may refuse prompts that contain other models' output."
CREDITS = "Council pattern after karpathy/llm-council (published without a licence; no code or prompt text copied)."


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.setenv("WSB_GOLF_DIR", str(FIXTURES))
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def page(client):
    return client.get("/").text, client.get("/static/app.js").text


def test_the_council_tab_sits_between_explore_and_agent(page):
    html, script = page
    tabs = ["editor", "arc", "assist", "explore", "council", "agent", "language"]
    assert re.findall(r'<a href="#(\w+)" data-icon', html) == tabs
    assert re.findall(r'<section id="(\w+)" class="tab-page"', html) == tabs
    assert "[" + ",".join(f"'{tab}'" for tab in tabs) + "]" in script            # navigate() knows the tab


def test_every_element_id_used_by_the_script_exists(page):
    html, script = page
    used = set(re.findall(r"\$\('([^']+)'\)", script))
    present = set(re.findall(r'\bid="([^"]+)"', html)) | set(re.findall(r"\.id\s*=\s*'([^']+)'", script))
    assert {"council-form", "council-idea", "council-members", "council-light", "council-chairman", "council-budget",
            "council-run", "council-decide", "council-cancel", "council-output", "agent-prefill"} <= used
    assert used <= present, sorted(used - present)


def test_the_council_endpoints_the_page_calls_exist(page):
    _, script = page
    routes = {(method, route.path) for route in app.routes for method in getattr(route, "methods", ())}
    assert {("POST", "/api/council/start"), ("GET", "/api/council/config"), ("GET", "/api/council/latest"),
            ("GET", "/api/council/{council_id}"), ("GET", "/api/council/{council_id}/rows"),
            ("GET", "/api/council/{council_id}/brief"), ("POST", "/api/council/{council_id}/cancel")} <= routes
    assert set(re.findall(r"'(/api/council[^']*)'", script)) == {
        "/api/council/", "/api/council/config", "/api/council/latest", "/api/council/start"}
    assert set(re.findall(r"'/api/council/' \+ [\w.()]+ \+ '(/\w+)'", script)) == {"/rows", "/brief", "/cancel"}


def test_the_page_carries_the_fable_warning_the_buttons_and_the_credits(page):
    html, script = page
    council = html[html.index('<section id="council"'):html.index('<section id="agent"')]
    assert FABLE_WARNING in council and 'id="council-fable-warning"' in council
    for label in ("Convene &amp; measure", "Decide only", "Cancel"):
        assert label in council
    assert "first stage always runs" in council
    assert CREDITS in html
    for label in ("Download record (JSON)", "Download rows (JSON)", "Prepare agent message", "Bring to Council"):
        assert label in script
    assert "/api/agent/" not in script[script.index("async function prepareAgentMessage"):script.index("function agentSendTarget")]


def test_a_reloaded_tab_shows_a_requested_cancel(page):
    _, script = page
    draw = script[script.index("function drawCouncil"):script.index("async function followCouncil")]
    assert "record.cancel_requested" in draw       # GET /api/council/{id} marks a council whose cancel is pending
