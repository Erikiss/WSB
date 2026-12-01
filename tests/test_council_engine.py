"""The council engine with a spy in place of openrouter.chat and a stand-in job queue.

Offline: WSB_LLM=mock, both API keys removed, no torch (the stand-in queue measures nothing).
"""
import os
import random
import re
import subprocess
import sys
import textwrap
import threading
from copy import deepcopy

import pytest

from wsbench.assist import mock, openrouter
from wsbench.assist.pipeline import AssistRequestError
from wsbench.assist.prompts import TRANSLATE_SYSTEM
from wsbench.council import engine, export, store, tally
from wsbench.council.prompts import TEMPLATES
from wsbench.exec.verdict import agreement, failed, prepare
from wsbench.lang.ast import reserved
from wsbench.lang.card import LANGUAGE_CARD

CID = "0123456789abcdef0123456789abcdef"
IDEA = "Rotating the residual stream after converting LayerNorm is an exact symmetry; rotating one layer is not."
FABLE, SOL, NEON = openrouter.DEFAULT_ROLES.values()
BANNED = re.compile(r"reason|think|scratchpad|chain of thought", re.IGNORECASE)
TAG = re.compile(r"</?[A-Za-z][^<>]*>")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


class Spy:
    """Records every chat() call and answers with the mock; `change(role, model_id, messages, reply)` may replace
    the reply, or raise."""

    def __init__(self, monkeypatch, change=None, cost=0.0):
        self.calls, self.change, self.cost = [], change, cost
        monkeypatch.setattr(openrouter, "chat", self)

    def __call__(self, role, model_id, system, messages):
        self.calls.append(dict(role=role, model=model_id, system=system, messages=deepcopy(messages)))
        reply = dict(ok=True, text=mock.reply(role, messages, model_id), model=model_id, prompt_tokens=10,
                     completion_tokens=5, cost_usd=self.cost, error=None, finish_reason="stop")
        if self.change is not None:
            reply = self.change(role, model_id, messages, reply) or reply
        return reply

    def roles(self):
        return [call["role"] for call in self.calls]

    def to(self, model_id, role=None):
        return [c for c in self.calls if c["model"] == model_id and (role is None or c["role"] == role)]


class Queue:
    """The job queue's submit, snapshot and cancel. Each statement 'measures' what the canned statements measure on
    neox-tiny (mock.council_expected). With hold=True a run stays running until it is cancelled."""

    def __init__(self, hold=False):
        self.runs, self.cancelled, self.hold = {}, [], hold

    def submit(self, script, predictions=None):
        _, pending = prepare(script, predictions)
        verdicts = deepcopy(pending)
        for v in verdicts:
            measured = mock.council_expected(v["source"])
            status = ("MEASURED" if v["claim"] == "edit" else "CONFIRMED" if measured in ("exact", "near")
                      else "REFUTED")
            v.update(status=status, measured=measured)
            agreement(v, predictions)
        run_id = f"{len(self.runs) + 1:032x}"
        self.runs[run_id] = dict(script=script, predictions=predictions, pending=pending, verdicts=verdicts)
        return run_id

    def snapshot(self, run_id):
        run = self.runs[run_id]
        if run_id in self.cancelled:
            return {"status": "cancelled", "verdicts": deepcopy(run["verdicts"])}
        if self.hold:
            return {"status": "running", "verdicts": deepcopy(run["pending"])}
        return {"status": "done", "verdicts": deepcopy(run["verdicts"])}

    def cancel(self, run_id):
        self.cancelled.append(run_id)
        return {"ok": True}


def convene(request=None, queue=None, council_id=CID, **kwargs):
    queue = queue or Queue()
    record = engine.council({"text": IDEA, "model": "neox-tiny", **(request or {})}, queue.submit, queue.snapshot,
                            queue.cancel, council_id=council_id, sleep=lambda seconds: None, **kwargs)
    return record, queue


def label_of(record, model_id):
    return next(label for label, m in record["labels"].items() if m == model_id)


def proposal_of(record, model_id):
    return next(p for p in record["proposals"] if p["model"] == model_id)


def test_defaults_validation_and_the_light_chair_rule(monkeypatch):
    params = engine.parameters({"text": "idea"})
    assert params == dict(text="idea", model="pythia-14m", members=[FABLE, SOL, NEON], light=[FABLE], chairman=SOL,
                          allow_light_chair=False, budget_usd=1.0, execute=True, conclude=True)
    assert engine.parameters(params) == params                           # validated requests stay valid
    assert engine.parameters({"text": "x", "members": [" a/b ", "c/d"]})["light"] == []
    allowed = engine.parameters({"text": "x", "chairman": FABLE, "allow_light_chair": True})
    assert allowed["chairman"] == FABLE and allowed["light"] == [FABLE]
    assert engine.parameters({"text": "x", "light": []})["light"] == []
    for bad in ({"text": " "}, {"text": 5}, {"text": "x" * 32_001}, {"text": "x", "model": "modadd"},
                {"text": "x", "members": [SOL]}, {"text": "x", "members": ["a", "b", "c", "d", "e", "f"]},
                {"text": "x", "members": [SOL, SOL]}, {"text": "x", "members": [SOL, ""]},
                {"text": "x", "members": [SOL, 3]}, {"text": "x", "members": "a,b"},
                {"text": "x", "members": [SOL, "two words"]}, {"text": "x", "light": FABLE},
                {"text": "x", "light": ["not/a-member"]}, {"text": "x", "chairman": ""},
                {"text": "x", "chairman": FABLE}, {"text": "x", "members": [SOL, NEON], "chairman": FABLE},
                {"text": "x", "budget_usd": 0}, {"text": "x", "budget_usd": 5.01}, {"text": "x", "budget_usd": True},
                {"text": "x", "budget_usd": "1"}, {"text": "x", "execute": "yes"}, {"text": "x", "conclude": 1},
                {"text": "x", "allow_light_chair": "yes"}, ["not", "a", "dict"],
                {"text": "half an emoji \ud83d"}, {"text": "x", "members": [SOL, "x/model\udc80"]},
                {"text": "x", "chairman": "x/chair\udce4"}):          # a lone surrogate cannot be stored as UTF-8
        with pytest.raises(AssistRequestError):
            engine.parameters(bad)
    monkeypatch.delenv("WSB_LLM")                                        # live mode without any key
    with pytest.raises(AssistRequestError, match="at least two members must be callable"):
        engine.parameters({"text": "x"})
    monkeypatch.setattr(engine, "_callable", lambda model_id: model_id != NEON)
    assert engine.parameters({"text": "x"})["members"] == [FABLE, SOL, NEON]


def test_labels_avoid_reserved_names_and_are_stable_per_council_id():
    params = engine.parameters({"text": "x", "members": [f"m/{n}" for n in range(5)]})
    orders = set()
    for n in range(40):
        council_id = f"{n:032x}"
        labels = engine.new_record(params, council_id)["labels"]
        assert list(labels) == list("ABCDE") and sorted(labels.values()) == params["members"]
        assert labels == engine.new_record(params, council_id)["labels"]
        assert not any(reserved(label) or reserved(f"{label}{i}") for label in labels for i in range(1, 9))
        orders.add(tuple(labels.values()))
    assert len(orders) > 10


def test_default_council_with_mock_members(monkeypatch):
    spy = Spy(monkeypatch)
    record, queue = convene()
    assert record["status"] == "done" and record["stage"] == "finished" and record["stopped"] is None
    assert record["schema"] == "wsbench.council/1" and record["light"] == [label_of(record, FABLE)]
    neon = proposal_of(record, NEON)
    assert neon["repaired"] and neon["first_text"] == mock.COUNCIL_PROPOSE_BROKEN and neon["parse_errors"] == []
    assert len(spy.to(NEON, "council-propose")) == 2
    claims = [s["claim"] for p in record["proposals"] for s in p["statements"]]
    assert claims[0] and all(claims) and not any(c.startswith("claim") for c in claims)
    # the light member predicted its own statements and reviewed nothing
    assert [c["role"] for c in spy.to(FABLE)] == ["council-propose", "council-predict"]
    assert [entry["member"] for entry in record["own_predictions"]] == [label_of(record, FABLE)]
    assert sorted(r["reviewer"] for r in record["reviews"]) == sorted([label_of(record, SOL), label_of(record, NEON)])
    for review in record["reviews"]:
        own = {s["source"] for s in proposal_of(record, review["model"])["statements"]}
        assert review["reviewer"] not in review["shown"] and review["ok"]
        assert not own & {s["source"] for p in record["proposals"] for s in p["statements"]
                          if s["id"] in review["shown_ids"]}
    assert all(0 <= row["score"] <= 1 for row in record["tally"]["proposals"])
    decision = record["decision"]
    assert decision["by"] == "chairman" and decision["text"] == mock.COUNCIL_DECISION
    assert decision["chair_label"] == label_of(record, SOL)
    assert decision["chair_vs_rule"]["predictions_changed"]                # the chair corrected the wrong majority
    assert record["seal"] == tally.seal(tally.seal_payload(record)) and export.seal_ok(record)
    run = record["run"]
    candidates = [s["id"] for p in record["proposals"] for s in p["statements"] if s["duplicate_of"] is None]
    assert sorted(run["measured"]) == sorted(candidates) and run["not_measured"] == []
    assert run["measured"][:len(decision["selected"])] == [row["id"] for row in decision["selected"]]
    assert run["script"] == queue.runs[run["run_id"]]["script"]
    assert run["script"].splitlines()[0] == "model neox-tiny"
    scores = record["scores"]
    assert scores["members"][label_of(record, NEON)]["disagree"] == 1        # the planted wrong prediction
    assert scores["members"][label_of(record, SOL)]["disagree"] == 0
    assert scores["chairman"]["hit_rate"] == 1.0 and scores["majority"]["disagree"] == 1
    assert record["conclusion"]["text"] == mock.COUNCIL_CONCLUSION
    assert record["conclusion"]["kind"] == "interpretation" and record["conclusion"]["table_text"].count("\n") >= 7
    assert spy.roles().count("council-decide") == spy.roles().count("council-conclude") == 1
    assert [c["stage"] for c in record["calls"]].count("propose") == 4 and record["cost_usd"] == 0


def test_duplicates_are_one_candidate_and_share_the_outcome(monkeypatch):
    for council_id, copy in ((CID, SOL), ("1" * 32, FABLE)):   # labels decide whose copy is the duplicate
        Spy(monkeypatch)
        record, _ = convene(council_id=council_id)
        statements = {s["id"]: s for p in record["proposals"] for s in p["statements"]}
        (dup,) = [s for s in statements.values() if s["duplicate_of"]]
        twin = dup["duplicate_of"]
        assert dup["id"][0] == label_of(record, copy)
        assert dup["source"] == statements[twin]["source"] == "gauge rotate(resid, orth)"
        assert not any(dup["id"] in review["shown_ids"] for review in record["reviews"])
        assert f"{dup['id']}:" not in record["run"]["script"] and dup["id"] not in record["tally"]["statements"]
        assert record["scores"]["outcomes"][dup["id"]] == record["scores"]["outcomes"][twin] == "edit"
        rows = {row["id"]: row for row in export.rows(record)}
        assert rows[dup["id"]]["status"] == rows[twin]["status"] == "REFUTED"
        # the light member's own prediction counts on the candidate, whichever id it holds
        assert record["scores"]["members"][label_of(record, FABLE)]["n_asked"] == 3


def test_each_reviewer_sees_the_others_in_its_own_shuffled_order(monkeypatch):
    def distinct(role, model_id, messages, reply):
        if role == "council-propose":
            n = int(model_id[-1])
            reply["text"] = f"```wsl\nmodel neox-tiny\nedit delete(L[{n}])\ngauge permute(L[{n}].mlp, randperm)\n```"

    members = [f"m/{n}" for n in range(4)]
    disagreements = 0
    for council_id in (CID, "a" * 32, "b" * 32, "c" * 32):
        spy = Spy(monkeypatch, distinct)
        record, _ = convene({"members": members, "chairman": "m/0", "execute": False}, council_id=council_id)
        orders = {}
        for call in spy.calls:
            if call["role"] == "council-review":
                label = label_of(record, call["model"])
                shown = re.findall(r"^Proposal ([A-E]):$", call["messages"][0]["content"], re.MULTILINE)
                expected = [other for other in "ABCD" if other != label]
                random.Random(f"{council_id}:{label}").shuffle(expected)
                assert shown == expected
                orders[label] = shown
        assert len(orders) == 4
        # one shared order would rank every pair of proposals the same way for every reviewer
        for a in orders.values():
            for b in orders.values():
                common = [x for x in a if x in b]
                disagreements += common != [x for x in b if x in a]
    assert disagreements > 0


def test_a_light_member_sees_only_the_idea_and_its_own_statements(monkeypatch):
    spy = Spy(monkeypatch)
    record, _ = convene()
    own = {s["source"] for s in proposal_of(record, FABLE)["statements"]}
    others = {s["source"] for p in record["proposals"] for s in p["statements"]} - own
    assert others
    for call in spy.to(FABLE):
        text = call["system"] + "".join(m["content"] for m in call["messages"])
        assert not any(source in text for source in others), call["role"]
    propose = spy.to(FABLE, "council-propose")[0]
    assert propose["messages"] == [{"role": "user", "content": f"Source text:\n<<<\n{IDEA}\n>>>"}]
    assert propose["system"] == TRANSLATE_SYSTEM.replace("{LANGUAGE_CARD}", LANGUAGE_CARD).replace("{MODEL}",
                                                                                                    "neox-tiny")
    spy = Spy(monkeypatch)                                               # opting Fable in as a full member
    convene({"light": []})
    assert [c["role"] for c in spy.to(FABLE)] == ["council-propose", "council-review"]


def test_no_model_prose_reaches_another_model(monkeypatch):
    spy = Spy(monkeypatch)
    record, _ = convene()
    prose = [review["note"] for review in record["reviews"]]
    prose += [s["claim"] for p in record["proposals"] for s in p["statements"]]
    prose += [record["decision"]["text"], record["decision"]["open"], record["conclusion"]["text"]]
    prose += [p["reply"]["text"] for p in record["proposals"]] + [r["reply"]["text"] for r in record["reviews"]]
    assert all(prose)
    member_ids = list(record["labels"].values())
    for call in spy.calls:
        if call["role"] == "council-propose":                           # only the idea, or its own earlier reply
            assert call["messages"][0] == {"role": "user", "content": f"Source text:\n<<<\n{IDEA}\n>>>"}
            if len(call["messages"]) > 1:
                assert call["messages"][1]["content"] == proposal_of(record, call["model"])["first_text"]
            continue
        text = call["system"] + "\n".join(m["content"] for m in call["messages"])
        assert len(call["messages"]) == 1
        assert not any(piece in text for piece in prose), call["role"]
        assert "# claim" not in text and not any(model_id in text for model_id in member_ids)
        assert not BANNED.search(text) and not TAG.search(text), call["role"]
        assert "{LANGUAGE_CARD}" not in text and "{MODEL}" not in text and LANGUAGE_CARD in call["system"]
    assert {c["role"] for c in spy.calls} == {"council-propose", "council-predict", "council-review", "council-decide",
                                             "council-conclude"}
    assert set(TEMPLATES) == {"review", "predict", "decide", "conclude"}


def test_a_failing_member_is_a_missing_vote_and_the_council_finishes(monkeypatch):
    def fail(role, model_id, messages, reply):
        if role == "council-review" and model_id == NEON:
            raise RuntimeError("SDK exploded")
        if role == "council-predict":
            raise KeyError(role)                                           # like an unmapped mock role

    real_translate = engine.translate_statements

    def translate(call, text, model):
        models = []

        def observed(messages):
            reply = call(messages)
            models.append(reply["model"])
            return reply

        result = real_translate(observed, text, model)
        if models[0] == SOL:                                               # a parser bug in one member's worker
            raise RecursionError("maximum recursion depth exceeded")
        return result

    Spy(monkeypatch, fail)
    monkeypatch.setattr(engine, "translate_statements", translate)
    record, _ = convene()
    assert record["status"] == "done" and record["decision"]["by"] == "chairman"
    sol = proposal_of(record, SOL)
    assert sol["statements"] == [] and not sol["ok"] and sol["reply"]["error"].startswith("E_INTERNAL: RecursionError")
    neon_review = next(r for r in record["reviews"] if r["model"] == NEON)
    assert not neon_review["ok"] and neon_review["reply"]["error"] == "E_INTERNAL: RuntimeError: SDK exploded"
    assert neon_review["predictions"] == {} and neon_review["parse_errors"][0]["message"].startswith("E_INTERNAL")
    (own,) = record["own_predictions"]
    assert not own["ok"] and own["reply"]["error"].startswith("E_INTERNAL: KeyError")
    sol_review = next(r for r in record["reviews"] if r["model"] == SOL)
    assert sol_review["ok"] and all(row["reviews"] <= 1 for row in record["tally"]["statements"].values())

    def broken_parser(text, shown_ids, shown_labels):
        raise AttributeError("parser bug")

    monkeypatch.setattr(engine, "translate_statements", real_translate)
    monkeypatch.setattr(engine, "parse_review", broken_parser)
    Spy(monkeypatch)
    record, _ = convene({"execute": False})
    assert record["status"] == "done" and record["reviews"] and not any(r["ok"] for r in record["reviews"])
    assert all(r["reply"]["error"] == "E_INTERNAL: AttributeError: parser bug" for r in record["reviews"])
    assert record["decision"]["by"] == "chairman"


@pytest.mark.parametrize("answer, why", [
    (dict(ok=False, text="", error="refusal (cyber)"), "chairman failed: refusal (cyber)"),
    (dict(ok=True, text="I would measure everything.", error=None), "unusable reply: the decision has no json block"),
    (dict(ok=True, text='```json\n{"selected": [{"id": "Z9"}]}\n```', error=None),
     "unusable reply: selected names no known candidate"),
])
def test_the_rule_decides_when_the_chair_fails(monkeypatch, answer, why):
    Spy(monkeypatch, lambda role, model_id, messages, reply: {**reply, **answer} if role == "council-decide" else None)
    record, _ = convene()
    decision = record["decision"]
    assert decision["by"] == "rule" and decision["why_rule"] == why and decision["chair_vs_rule"] is None
    assert [{"id": row["id"], "predict": row["predict"]} for row in decision["selected"]] == decision["rule"]
    statements = record["tally"]["statements"]
    assert all(row["predict"] == statements[row["id"]]["majority"] for row in decision["selected"])
    assert all(statements[row["id"]]["keep_ratio"] >= 0.5 for row in decision["selected"])
    assert record["status"] == "done" and record["scores"]["chairman"] is None and record["run"]["verdicts"]


def test_an_empty_selection_is_a_deliberate_no_decision_and_the_pool_is_still_measured(monkeypatch):
    empty = '```json\n{"selected": [], "decision": "Nothing here tests the idea.", "open": "All of it."}\n```'
    Spy(monkeypatch, lambda role, model_id, messages, reply: {**reply, "text": empty}
        if role == "council-decide" else None)
    record, _ = convene()
    assert record["decision"]["by"] == "chairman" and record["decision"]["selected"] == []
    assert record["decision"]["text"] == "Nothing here tests the idea." and record["stopped"] is None
    assert len(record["run"]["verdicts"]) == len(record["tally"]["statements"])
    assert all(v["predicted"] == record["tally"]["statements"][v["label"]]["majority"] for v in record["run"]["verdicts"])


def test_the_budget_stops_paid_stages_and_measurement_still_runs(monkeypatch):
    spy = Spy(monkeypatch, cost=0.1)
    record, _ = convene({"budget_usd": 0.55})       # proposals cost 0.4; 3 review calls would reach 0.7
    assert spy.roles() == ["council-propose"] * 4 and record["cost_usd"] == pytest.approx(0.4)
    assert record["stopped"] == "budget" and record["status"] == "done"
    assert record["decision"]["by"] == "rule" and record["decision"]["why_rule"] == "budget"
    assert record["reviews"] == [] and len(record["decision"]["selected"]) == len(record["tally"]["statements"]) == 7
    assert record["run"]["verdicts"] and record["scores"]["majority"]["n_predicted"] == 0
    assert record["conclusion"]["skipped"] == "budget" and record["conclusion"]["table_text"]

    spy = Spy(monkeypatch, cost=0.1)
    record, _ = convene({"budget_usd": 0.75})       # review fits (0.7), the chair would not (0.8)
    assert spy.roles().count("council-review") == 2 and "council-decide" not in spy.roles()
    assert record["decision"]["by"] == "rule" and record["stopped"] == "budget"
    assert all(record["tally"]["statements"][row["id"]]["keep_ratio"] >= 0.5 for row in record["decision"]["selected"])
    assert record["run"]["verdicts"] and record["cost_usd"] == pytest.approx(0.7)

    spy = Spy(monkeypatch, cost=0.4)
    record, _ = convene({"budget_usd": 0.05})       # the first stage always runs, and overshoots
    assert spy.roles() == ["council-propose"] * 4 and record["cost_usd"] == pytest.approx(1.6)


def test_cancel_between_stages_and_during_the_measurement(monkeypatch):
    spy = Spy(monkeypatch)
    record, _ = convene(should_stop=lambda: True)
    assert record["status"] == "cancelled" and record["stopped"] == "cancelled" and record["stage"] == "propose"
    assert set(spy.roles()) == {"council-propose"} and record["finished"] and record["decision"] is None

    queue = Queue(hold=True)
    spy = Spy(monkeypatch)
    record, _ = convene(queue=queue, should_stop=lambda: bool(queue.runs))
    assert record["status"] == "cancelled" and record["stage"] == "measure"
    assert queue.cancelled == [record["run"]["run_id"]] and record["run"]["status"] == "cancelled"
    assert "council-conclude" not in spy.roles() and record["scores"]
    assert record["conclusion"]["skipped"] == "cancelled" and record["conclusion"]["text"] is None
    assert record["conclusion"]["table_text"].startswith("id | statement")


def test_a_cancel_during_the_chairmans_conclusion_ends_cancelled(monkeypatch):
    stop = threading.Event()

    def conclude(role, model_id, messages, reply):
        if role == "council-conclude":
            stop.set()                                 # the cancel arrives while this call is in flight

    spy = Spy(monkeypatch, conclude)
    record, _ = convene(should_stop=stop.is_set)
    assert (record["status"], record["stopped"], record["stage"]) == ("cancelled", "cancelled", "conclude")
    assert record["conclusion"]["text"] == mock.COUNCIL_CONCLUSION and spy.roles()[-1] == "council-conclude"


def test_a_cancel_during_the_proposals_wins_over_nothing_testable(monkeypatch):
    stop = threading.Event()
    empty = "```wsl\nmodel neox-tiny\n# claim: this is about rounding, not weights.\n```"

    def propose(role, model_id, messages, reply):
        stop.set()                                     # the cancel arrives while the proposals are written
        return {**reply, "text": empty}

    spy = Spy(monkeypatch, propose)
    record, _ = convene(should_stop=stop.is_set)
    assert (record["status"], record["stopped"], record["stage"]) == ("cancelled", "cancelled", "propose")
    assert set(spy.roles()) == {"council-propose"} and record["decision"] is None


def test_nothing_testable_stops_before_any_further_call(monkeypatch):
    empty = "```wsl\nmodel neox-tiny\n# claim: this is about rounding, not weights.\n```"
    spy = Spy(monkeypatch, lambda role, model_id, messages, reply: {**reply, "text": empty})
    record, _ = convene()
    assert record["status"] == "done" and record["stopped"] == "no testable statement"
    assert set(spy.roles()) == {"council-propose"} and record["decision"] is None and record["run"] is None
    assert all(p["parse_errors"][-1]["message"].startswith("no testable statement") for p in record["proposals"])


def test_fallback_answers_are_recorded_and_not_scored_for_the_member(monkeypatch):
    def substitute(role, model_id, messages, reply):
        if (role == "council-review" and model_id == NEON) or role == "council-decide":
            return {**reply, "served_by": "fallback-model"}

    Spy(monkeypatch, substitute)
    record, _ = convene()
    neon = label_of(record, NEON)
    assert record["scores"]["members"][neon]["n_asked"] == 0 and record["scores"]["chairman"] is None
    assert [(e["member"], e["stage"], e["served_by"]) for e in record["scores"]["substituted"]] == [
        (neon, "review", "fallback-model"), (label_of(record, SOL), "decide", "fallback-model")]
    assert [c["served_by"] for c in record["calls"] if c["stage"] == "decide"] == ["fallback-model"]
    assert record["tally"]["statements"]            # the council itself still used the answers


def test_live_calls_without_a_reported_cost_are_repriced(monkeypatch):
    monkeypatch.setenv("WSB_LLM", "live")
    monkeypatch.setattr(engine, "_callable", lambda model_id: True)
    Spy(monkeypatch, lambda role, model_id, messages, reply: {**reply, "prompt_tokens": 1000, "completion_tokens": 500})
    record, _ = convene({"members": [FABLE, SOL, "x/unknown"], "execute": False})
    expected = {FABLE: 0.028, SOL: 0.007, "x/unknown": 0.035}
    assert all(call["cost_estimated"] and call["cost_usd"] == pytest.approx(expected[call["model"]])
               for call in record["calls"])
    assert record["cost_estimated"] and record["provenance"]["llm"] == "live"
    reply = dict(ok=False, text="", prompt_tokens=0, completion_tokens=0, cost_usd=0.0, error="no-key")
    assert engine.estimate(reply, SOL, "s", []) == (reply, False)       # nothing was used, nothing is billed
    silent = dict(ok=True, text="x" * 400, prompt_tokens=0, completion_tokens=0, cost_usd=0.0, error=None)
    priced, estimated = engine.estimate(silent, "x/unknown", "s" * 3999, [{"role": "user", "content": "u"}])
    assert estimated and priced["cost_usd"] == pytest.approx((1000 * 10 + 100 * 50) / 1e6)


def test_a_council_with_a_grid_target_proposes_solve_statements(monkeypatch):
    def solve(role, model_id, messages, reply):
        if role == "council-propose":
            reply["text"] = "```wsl\nmodel grid:task150\n# claim: a mirror solves it.\nsolve prim(vmirror)\n```"

    Spy(monkeypatch, solve)
    record, _ = convene({"model": "grid:task150", "members": [SOL, NEON], "execute": False})
    (statement,) = [s for p in record["proposals"] for s in p["statements"] if not s["duplicate_of"]]
    assert statement["kind"] == "solve" and not statement["random_draw"] and record["status"] == "done"


def test_five_members_and_the_sixteen_statement_cap(monkeypatch):
    def many(role, model_id, messages, reply):
        if role == "council-propose":
            n = int(model_id[-1])
            lines = "\n".join(f"edit scale(resid, {10 * n + k + 2})" for k in range(4))
            reply["text"] = f"```wsl\nmodel neox-tiny\n{lines}\n```"

    spy = Spy(monkeypatch, many)
    record, queue = convene({"members": [f"m/{n}" for n in range(5)], "chairman": "x/chair"})
    assert list(record["labels"]) == list("ABCDE") and record["light"] == []
    assert len(record["tally"]["statements"]) == 20 and len(spy.to("x/chair", "council-decide")) == 1
    selected = [row["id"] for row in record["decision"]["selected"]]
    run = record["run"]
    assert len(selected) == 8 and len(run["measured"]) == 16 and len(run["not_measured"]) == 4
    assert run["measured"][:8] == selected and not set(run["measured"]) & set(run["not_measured"])
    assert len(queue.runs[run["run_id"]]["script"].splitlines()) == 17 and len(run["verdicts"]) == 16
    assert record["decision"]["chair_label"] is None
    assert {c["label"] for c in record["calls"] if c["stage"] in ("decide", "conclude")} == {None}
    assert record["scores"]["chairman"]["n_asked"] == 8 and record["scores"]["n_measured"] == 16
    assert sum(entry["selected"] for entry in record["decision"]["by_author"].values()) == 8


def test_a_council_of_light_members_has_no_reviews_and_the_chair_sees_no_votes(monkeypatch):
    spy = Spy(monkeypatch)
    record, _ = convene({"members": [FABLE, NEON], "light": [FABLE, NEON], "chairman": SOL})
    assert record["reviews"] == [] and len(record["own_predictions"]) == 2
    assert set(spy.roles()) == {"council-propose", "council-predict", "council-decide", "council-conclude"}
    (decide,) = spy.to(SOL, "council-decide")
    assert "| keep 0/0 | no prediction" in decide["messages"][0]["content"]
    assert all(row["majority"] == "unknown" and row["own"] for row in record["tally"]["statements"].values()
               if row["own"])
    rule = record["decision"]["rule"]
    assert len(rule) == len(record["tally"]["statements"]) and all(row["predict"] == "unknown" for row in rule)
    assert record["scores"]["majority"]["n_predicted"] == 0
    assert all(member["own"]["n_asked"] > 0 for member in record["scores"]["members"].values())


def test_error_verdicts_are_not_counted_as_measured(monkeypatch):
    class Unfetched(Queue):                            # every line but the first fails, as without the weights
        def submit(self, script, predictions=None):
            run_id = super().submit(script, predictions)
            for verdict in self.runs[run_id]["verdicts"][1:]:
                failed(verdict, "E_DOWNLOAD", "the weights are not downloaded")
                agreement(verdict, predictions)
            return run_id

    Spy(monkeypatch)
    record, _ = convene(queue=Unfetched())
    first, scores = record["run"]["verdicts"][0]["label"], record["scores"]
    assert scores["n_measured"] == scores["majority"]["n_asked"] == 1 and scores["statuses"]["ERROR"] == 6
    assert sum(row["measured"] for row in scores["by_kind"].values()) == 1
    assert sum(row["statuses"].get("ERROR", 0) for row in scores["by_kind"].values()) == 6
    assert {row["duplicate_of"] or row["id"] for row in export.rows(record) if row["measured"]} == {first}
    assert store.summary(record)["measured"] == 1


def test_an_exiting_process_does_not_wait_for_member_calls_in_flight(tmp_path):
    code = textwrap.dedent("""
        import threading, time
        from wsbench.assist import openrouter
        from wsbench.council import engine

        entered = threading.Event()

        def slow(role, model_id, system, messages):    # a member call that takes a minute
            entered.set()
            time.sleep(60)

        openrouter.chat = slow
        request = {"text": "x", "model": "neox-tiny", "execute": False}
        threading.Thread(target=engine.council, args=(request, None, None, None), kwargs={"council_id": "0" * 32},
                         daemon=True).start()
        assert entered.wait(30)
        """)
    env = {k: v for k, v in os.environ.items() if k not in ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")}
    env.update(WSB_HOME=str(tmp_path), WSB_LLM="mock")
    try:
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=40)
    except subprocess.TimeoutExpired:
        pytest.fail("the process waited for the member calls in flight")
    assert result.returncode == 0, result.stderr
