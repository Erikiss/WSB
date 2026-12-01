import json
from uuid import uuid4

import httpx
import pytest

from wsbench.assist import council


@pytest.fixture
def service(monkeypatch):
    monkeypatch.delenv("WSB_LLM", raising=False)
    monkeypatch.setenv("WSB_COUNCIL_URL", "http://council.test/sidecar/")
    real_client = httpx.Client

    def connect(handler):
        monkeypatch.setattr(council.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))

    return connect


def test_upstream_workflow_keeps_record_and_announces_id_before_sending_text(service):
    conversation_id = str(uuid4())
    order = []
    question = "Welche Hypothese prüfen wir?"
    result = {
        "stage1": [{"model": "a", "response": "Opinion"}],
        "stage2": [{"model": "b", "ranking": "Review", "parsed_ranking": ["Response A"]}],
        "stage3": {"model": "c", "response": "Full synthesis\n"},
        "metadata": {"label_to_model": {"Response A": "a"}, "aggregate_rankings": [
            {"model": "a", "average_rank": 1.0, "rankings_count": 1},
        ]},
    }

    def respond(request):
        assert request.method == "POST"
        base = "/sidecar/api/conversations"
        if request.url.path == base:
            assert json.loads(request.content) == {}
            order.append("create")
            return httpx.Response(200, json={"id": conversation_id, "messages": []})
        assert request.url.path == f"{base}/{conversation_id}/message"
        assert json.loads(request.content) == {"content": question}
        order.append("message")
        return httpx.Response(200, json=result)

    service(respond)
    assert council.mode() == "service"
    assert council.deliberate(question, order.append) == result
    assert order == ["create", conversation_id, "message"]


def test_mock_has_every_stage_and_never_opens_connection(monkeypatch):
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.setenv("WSB_COUNCIL_URL", "https://council.test")
    monkeypatch.setattr(httpx, "Client", lambda **kw: pytest.fail("unexpected connection"))
    assert council.mode() == "mock"
    result = council.deliberate("Question?", pytest.fail)
    assert result == council.deliberate("Question?", pytest.fail)
    assert len(result["stage1"]) == len(result["stage2"]) == 2
    assert "Mock decision" in result["stage3"]["response"]
    assert "Question?" in result["stage3"]["response"]
    assert result["metadata"]["label_to_model"]["Response A"] == result["stage1"][0]["model"]


def test_unconfigured_has_actionable_error(monkeypatch):
    monkeypatch.delenv("WSB_LLM", raising=False)
    monkeypatch.delenv("WSB_COUNCIL_URL", raising=False)
    assert council.mode() == "unconfigured"
    with pytest.raises(council.CouncilError, match="WSB_COUNCIL_URL"):
        council.deliberate("Question?", pytest.fail)


@pytest.mark.parametrize("created", [None, {}, {"id": "../other"}, {"id": 1234}])
def test_invalid_creation_response_stops_before_message(service, created):
    calls = []

    def respond(request):
        calls.append(request.url.path)
        return httpx.Response(200, content=json.dumps(created))

    service(respond)
    with pytest.raises(council.CouncilError, match="conversation ID"):
        council.deliberate("Question?", pytest.fail)
    assert calls == ["/sidecar/api/conversations"]


@pytest.mark.parametrize(("field", "invalid", "message"), [
    ("stage1", [], "individual responses"),
    ("stage2", {}, "peer reviews"),
    ("stage3", {"model": "error", "response": "All models failed to respond. Please try again."}, "no model responses"),
    ("stage3", {"model": "chair", "response": "Error: Unable to generate final synthesis."}, "could not generate"),
    ("stage3", {"model": "chair", "response": " "}, "synthesis"),
    ("metadata", [], "metadata"),
])
def test_invalid_decision_returns_error_even_with_http_200(service, field, invalid, message):
    conversation_id = str(uuid4())
    conversations = []
    result = {**council._mock_result("Question?"), field: invalid}
    service(lambda req: httpx.Response(200, json=result if req.url.path.endswith("/message") else {"id": conversation_id}))
    with pytest.raises(council.CouncilError, match=message):
        council.deliberate("Question?", conversations.append)
    assert conversations == [conversation_id]


def test_failed_message_reports_status_without_exposing_provider_details_or_retrying(service):
    conversation_id = str(uuid4())
    conversations = []
    calls = []

    def respond(request):
        calls.append(request.url.path)
        if request.url.path.endswith("/message"):
            return httpx.Response(503, text="Example sensitive upstream error.")
        return httpx.Response(200, json={"id": conversation_id})

    service(respond)
    with pytest.raises(council.CouncilError, match="HTTP 503") as err:
        council.deliberate("Question?", conversations.append)
    assert conversations == [conversation_id] and len(calls) == 2
    assert "sensitive" not in str(err.value) and "council.test" not in str(err.value)


@pytest.mark.parametrize(("failure", "message"), [
    (httpx.ConnectError, "reach"),
    (httpx.ReadTimeout, "Timed out"),
])
def test_transport_errors_omit_url_and_credentials(service, failure, message):
    def respond(request):
        raise failure("connection failed with https://secret-token.example", request=request)

    service(respond)
    with pytest.raises(council.CouncilError, match=message) as err:
        council.deliberate("Question?", pytest.fail)
    assert "secret-token" not in str(err.value)


@pytest.mark.parametrize("port", ["xyz", "-1", "65536"])
def test_invalid_configured_port_fails_before_network(service, monkeypatch, port):
    service(lambda req: pytest.fail("unexpected request"))
    monkeypatch.setenv("WSB_COUNCIL_URL", f"https://secret-token.example:{port}")
    with pytest.raises(council.CouncilError, match="Invalid WSB_COUNCIL_URL") as err:
        council.deliberate("Question?", pytest.fail)
    assert "secret-token" not in str(err.value)


def test_empty_reviews_and_rankings_are_valid():
    result = council._mock_result("Question?")
    result["stage2"] = []
    result["metadata"]["aggregate_rankings"] = []
    assert council._result(result) == result


@pytest.mark.parametrize("parsed", [None, "Response A", ["Response A", None]])
def test_malformed_parsed_ranking(parsed):
    result = council._mock_result("Question?")
    result["stage2"][0]["parsed_ranking"] = parsed
    with pytest.raises(council.CouncilError, match="parsed peer ranking"):
        council._result(result)


@pytest.mark.parametrize(("field", "value"), [
    ("label_to_model", []),
    ("label_to_model", {"Response A": None}),
    ("aggregate_rankings", [None]),
    ("aggregate_rankings", [{"model": "m", "average_rank": "1", "rankings_count": 1}]),
    ("aggregate_rankings", [{"model": "m", "average_rank": float("inf"), "rankings_count": 1}]),
    ("aggregate_rankings", [{"model": "m", "average_rank": 1.0, "rankings_count": True}]),
])
def test_malformed_ranking_metadata(field, value):
    result = council._mock_result("Question?")
    result["metadata"][field] = value
    with pytest.raises(council.CouncilError, match="metadata"):
        council._result(result)


@pytest.mark.parametrize("invalid", [b'{"extra": 1e309}', br'{"extra": "\udc80"}'])
def test_nonportable_json_cannot_enter_record(service, invalid):
    service(lambda req: httpx.Response(200, content=invalid))
    with pytest.raises(council.CouncilError, match="invalid JSON"):
        council.deliberate("Question?", pytest.fail)
