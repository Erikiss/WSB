"""The one optional live council check. Paid: run it only with the owner's approval, by hand:

    pytest -s -m live tests/test_council_live.py

It is deselected by default (pyproject addopts) and skipped without OPENROUTER_API_KEY. Like the live translation
test, it prints only stage, model, outcome and cost per call, never model text.
"""
import os
from uuid import uuid4

import pytest

from wsbench.assist import mock
from wsbench.council import engine


def _outcome(call):
    if call["ok"]:
        return "completion"
    if call["finish_reason"] in ("content_filter", "refusal"):
        return call["finish_reason"]
    code = (call["error"] or "").partition(":")[0].removeprefix("HTTP ")
    return f"HTTP {code}" if code.isdigit() else "no usable response"


@pytest.mark.live
def test_live_council_decides(tmp_path, monkeypatch):
    if not os.getenv("OPENROUTER_API_KEY"):
        pytest.skip("requires OPENROUTER_API_KEY")
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.delenv("WSB_LLM", raising=False)
    record = engine.council({"text": mock.SOURCE_TEXT, "model": "pythia-14m", "execute": False}, None, None, None,
                            council_id=uuid4().hex)
    for call in record["calls"]:
        estimated = " (estimated)" if call["cost_estimated"] else ""
        print(f"{call['stage']} | {call['model']} | {_outcome(call)} | cost USD {call['cost_usd']:.6f}{estimated}")
    print(f"decided by {record['decision'] and record['decision']['by']} | total USD {record['cost_usd']:.6f}")
    assert record["status"] == "done" and record["decision"] is not None
    assert record["cost_usd"] < record["budget_usd"]
