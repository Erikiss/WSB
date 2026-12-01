"""Client for the three-stage Erikiss/llm-council API."""

import json
import math
import os
from collections.abc import Callable
from uuid import UUID

import httpx


class CouncilError(RuntimeError):
    """The configured council could not return a decision."""


def mode() -> str:
    if os.getenv("WSB_LLM") == "mock":
        return "mock"
    return "service" if os.getenv("WSB_COUNCIL_URL", "").strip() else "unconfigured"


def _base_url() -> httpx.URL:
    try:
        url = httpx.URL(os.getenv("WSB_COUNCIL_URL", "").strip())
        if (url.scheme not in {"http", "https"} or not url.host or url.query or url.fragment
                or (url.port is not None and not 1 <= url.port <= 65535)):
            raise ValueError
    except (httpx.InvalidURL, ValueError):
        raise CouncilError("Invalid WSB_COUNCIL_URL. Use an HTTP or HTTPS service URL.") from None
    return url


def _post(client, path, body):
    try:
        response = client.post(path, json=body)
        response.raise_for_status()
    except httpx.TimeoutException:
        raise CouncilError("Timed out waiting for the Council service.") from None
    except httpx.HTTPStatusError as exc:
        raise CouncilError(f"Council service returned HTTP {exc.response.status_code}.") from None
    except httpx.RequestError:
        raise CouncilError("Could not reach the Council service. Check WSB_COUNCIL_URL and the service.") from None
    try:
        payload = response.json()
        # The history file, API response and downloadable record must all support the original JSON as UTF-8.
        json.dumps(payload, allow_nan=False, ensure_ascii=False).encode("utf-8")
        return payload
    except (ValueError, RecursionError):
        raise CouncilError("Council service returned invalid JSON.") from None


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _entries(values, text_field):
    return isinstance(values, list) and all(
        isinstance(row, dict) and _nonempty(row.get("model")) and isinstance(row.get(text_field), str)
        for row in values
    )


def _aggregate_entry(entry):
    if not isinstance(entry, dict) or not _nonempty(entry.get("model")):
        return False
    rank, count = entry.get("average_rank"), entry.get("rankings_count")
    return (type(rank) in (float, int) and rank >= 1 and rank < math.inf
            and type(count) is int and count >= 1)


def _valid_metadata(metadata):
    if not isinstance(metadata, dict):
        return False
    labels = metadata.get("label_to_model")
    aggregate = metadata.get("aggregate_rankings")
    return (isinstance(labels, dict) and all(_nonempty(k) and _nonempty(v) for k, v in labels.items())
            and isinstance(aggregate, list) and all(_aggregate_entry(entry) for entry in aggregate))


def _result(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("stage3"), dict):
        raise CouncilError("Council service returned an invalid synthesis.")
    decision = payload["stage3"]
    if decision.get("model") == "error":
        raise CouncilError("The Council received no model responses.")
    if not _nonempty(decision.get("model")) or not _nonempty(decision.get("response")):
        raise CouncilError("Council service returned an empty or invalid synthesis.")
    if decision["response"].strip() == "Error: Unable to generate final synthesis.":
        raise CouncilError("The Council chair could not generate a final synthesis.")

    opinions, reviews = payload.get("stage1"), payload.get("stage2")
    if not _entries(opinions, "response") or not any(_nonempty(row["response"]) for row in opinions):
        raise CouncilError("Council service returned missing or invalid individual responses.")
    if not _entries(reviews, "ranking"):
        raise CouncilError("Council service returned invalid peer reviews.")
    for review in reviews:
        labels = review.get("parsed_ranking")
        if not isinstance(labels, list) or not all(_nonempty(label) for label in labels):
            raise CouncilError("Council service returned an invalid parsed peer ranking.")
    if not _valid_metadata(payload.get("metadata")):
        raise CouncilError("Council service returned invalid Council metadata.")
    return payload


def _mock_result(text):
    models = ["mock/researcher", "mock/reviewer"]
    ranking = ["Response B", "Response A"]
    review = "Mock review: the baseline makes the comparison clearer.\nFINAL RANKING:\n1. Response B\n2. Response A"
    decision = f"Mock decision: specify a baseline and a measurable outcome before investigating the question.\n\n{text}"
    return {
        "stage1": [
            {"model": models[0], "response": f"Mock opinion: define a measurable outcome for this question.\n{text}"},
            {"model": models[1], "response": "Mock opinion: specify a baseline for comparison."},
        ],
        "stage2": [{"model": model, "ranking": review, "parsed_ranking": ranking.copy()} for model in models],
        "stage3": {"model": "mock/chair", "response": decision},
        "metadata": {
            "label_to_model": {"Response A": models[0], "Response B": models[1]},
            "aggregate_rankings": [
                {"model": models[1], "average_rank": 1.0, "rankings_count": 2},
                {"model": models[0], "average_rank": 2.0, "rankings_count": 2},
            ],
        },
    }


def deliberate(text: str, on_conversation: Callable[[str], None]) -> dict:
    """Submit one question and return the upstream result, reporting its conversation ID as soon as available."""
    current_mode = mode()
    if current_mode == "mock":
        return _mock_result(text)
    if current_mode == "unconfigured":
        raise CouncilError("Set WSB_COUNCIL_URL to the running LLM Council service.")

    # The non-streaming endpoint waits for the title and all three model stages.
    timeout = httpx.Timeout(15.0, read=480.0)
    with httpx.Client(base_url=_base_url(), timeout=timeout) as client:
        created = _post(client, "api/conversations", {})
        conversation_id = created.get("id") if isinstance(created, dict) else None
        try:
            if not isinstance(conversation_id, str) or str(UUID(conversation_id)) != conversation_id:
                raise ValueError
        except ValueError:
            raise CouncilError("Council service returned an invalid conversation ID.") from None
        on_conversation(conversation_id)
        payload = _post(client, f"api/conversations/{conversation_id}/message", {"content": text})
    return _result(payload)
