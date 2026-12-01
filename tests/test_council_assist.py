"""assist() is unchanged by the extraction of translate_statements(), and mock.reply keeps its two-argument form.

Offline: WSB_LLM=mock, both API keys removed, no torch needed.
"""
from copy import deepcopy

import pytest

from wsbench.assist import mock, openrouter, pipeline
from wsbench.assist.pipeline import (_TEMPLATES, _block, _check, _critic_entries, _parameters, _syntax,
                                     translate_statements)
from wsbench.lang.card import LANGUAGE_CARD
from wsbench.lang.printer import print_statement


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("WSB_HOME", str(tmp_path))
    monkeypatch.setenv("WSB_LLM", "mock")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


def _assist_before(request: dict, submit) -> dict:
    """assist() exactly as it was before the extraction (main at cb37e4f), kept here as the reference."""
    text, model, roles, execute = _parameters(request)
    result = {
        "script": f"model {model}", "run_id": None, "cost_usd": 0.0,
        "roles": dict.fromkeys(roles), "predictions": {}, "parse_errors": [],
    }

    def call(role, messages):
        system = _TEMPLATES[role].replace("{LANGUAGE_CARD}", LANGUAGE_CARD).replace("{MODEL}", model)
        reply = openrouter.chat(role, roles[role], system, messages)
        result["roles"][role] = reply
        result["cost_usd"] += reply["cost_usd"]
        return reply

    def record(role, errors):
        result["parse_errors"].extend({"role": role, **error} for error in errors)

    source = f"Source text:\n<<<\n{text}\n>>>"
    messages = [{"role": "user", "content": source}]
    for attempt in range(2):
        reply = call("translate", messages)
        block = _block(reply["text"], "wsl") if reply["ok"] else None
        if block is None:
            record("translate", [_syntax(reply["error"] or "missing wsl block")])
            return result
        statements, errors = _check(model, block)
        if errors and attempt == 0:
            diagnostics = "\n".join("line {line} col {col} {code} {message}".format(**e) for e in errors)
            messages = [
                *messages, {"role": "assistant", "content": reply["text"]},
                {"role": "user", "content": f"Your WSL did not parse. Errors:\n{diagnostics}\n"
                                            "Return the corrected wsl block only."},
            ]
            continue
        record("translate", errors)
        break
    if not statements:
        record("translate", [_syntax("no testable statement: the translator found no claim that the available operations can check")])
        return result

    proposed = [print_statement(stmt, with_label=False) for stmt in statements[:8]]
    numbered = "\n".join(f"{n}. {statement}" for n, statement in enumerate(proposed, 1))
    lines = [f"t{n}: {statement}" for n, statement in enumerate(proposed, 1)]
    critic = call("critic", [{"role": "user", "content": f"Model: {model}\nStatements:\n{numbered}"}])
    if critic["ok"]:
        try:
            entries = _critic_entries(critic["text"], len(proposed))
        except (ValueError, RecursionError) as exc:
            record("critic", [_syntax(str(exc))])
            entries = []
        for n, entry in entries:
            result["predictions"][f"t{n}"] = entry["predict"]
            if entry["fix"].strip():
                fixes, errors = _check(model, entry["fix"])
                if errors or len(fixes) != 1:
                    record("critic", errors or [_syntax("fix must give exactly one statement")])
                else:
                    lines.append(f"fix{n}: " + print_statement(fixes[0], with_label=False))

    alternatives = call("alternatives", [{
        "role": "user", "content": f"{source}\nModel: {model}\nStatements already proposed:\n{numbered}",
    }])
    if alternatives["ok"]:
        block = _block(alternatives["text"], "wsl")
        if block is None:
            record("alternatives", [_syntax("missing wsl block")])
        else:
            extra, errors = _check(model, block)
            record("alternatives", errors)
            for n, stmt in enumerate(extra[:3], 1):
                lines.append(f"alt{n}: " + print_statement(stmt, with_label=False))
    result["script"] = "\n".join([result["script"], *lines])
    if execute:
        result["run_id"] = submit(result["script"], result["predictions"])
    return result


FENCE = "`" * 3
BROKEN = f"{FENCE}wsl\nmodel neox-tiny\ngauge rotate(resid, orth\n{FENCE}"
HALF_BROKEN = f"{FENCE}wsl\nmodel neox-tiny\ngauge fold_ln()\ngauge bad()\n{FENCE}"
EMPTY = f"{FENCE}wsl\nmodel neox-tiny\n# claim: the text is about rounding, not about weights.\n{FENCE}"


def _translate_replies(first, second=None):
    """A translator whose first reply is `first` and whose repair reply is `second` ((ok, text, error) each)."""
    def reply(role, messages):
        if role != "translate":
            return True, mock.reply(role, messages), None
        return first if len(messages) == 1 else (second or first)
    return reply


SCENARIOS = {
    "mock": (mock.SOURCE_TEXT, None),
    "mock repair": (mock.SOURCE_TEXT + " [[mock-syntax-error]]", None),
    "no key": ("x", _translate_replies((False, "", "no-key"))),
    "no block": ("x", _translate_replies((True, "plain text without a block", None))),
    "nothing testable": ("x", _translate_replies((True, EMPTY, None))),
    "repair refused": ("x", _translate_replies((True, BROKEN, None), (False, "", "refusal"))),
    "repair still broken": ("x", _translate_replies((True, BROKEN, None), (True, HALF_BROKEN, None))),
    "repair empty": ("x", _translate_replies((True, BROKEN, None), (True, BROKEN, None))),
}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_assist_is_unchanged_by_the_extraction(name, monkeypatch):
    text, replies = SCENARIOS[name]
    real_chat = openrouter.chat
    outcomes = []
    for implementation in (_assist_before, pipeline.assist):
        calls, submitted = [], []

        def chat(role, model_id, system, messages):
            calls.append((role, model_id, system, deepcopy(messages)))
            if replies is None:
                return {**real_chat(role, model_id, system, messages), "cost_usd": 0.25}
            ok, reply_text, error = replies(role, messages)
            return dict(ok=ok, text=reply_text, model=model_id, prompt_tokens=3, completion_tokens=4, cost_usd=0.25,
                        error=error, finish_reason="stop")

        monkeypatch.setattr(openrouter, "chat", chat)
        result = implementation({"text": text, "model": "neox-tiny"},
                                lambda script, predictions: submitted.append((script, predictions)) or "run-1")
        outcomes.append((result, calls, submitted))
    assert outcomes[0] == outcomes[1]
    result, calls, _ = outcomes[1]
    if name == "mock":
        assert [c[0] for c in calls] == ["translate", "critic", "alternatives"] and result["run_id"] == "run-1"
    if name == "mock repair":
        assert [c[0] for c in calls] == ["translate", "translate", "critic", "alternatives"]
        assert result["parse_errors"] == [] and result["cost_usd"] == 1.0
    if name == "repair empty":
        assert result["parse_errors"][-1]["message"].startswith("no testable statement")


def test_translate_statements_reports_block_and_repair():
    def call(messages):
        return openrouter.chat("translate", "anthropic/claude-fable-5.2", "system", messages)

    statements, errors, block, repaired = translate_statements(call, mock.SOURCE_TEXT, "neox-tiny")
    assert [print_statement(s, with_label=False) for s in statements] == [
        "gauge fold_ln(); center_writers(); ln_to_rms(); rotate(resid, orth)", "gauge rotate(resid, orth)",
        "edit rotate(resid, orth, layers=[2], embed=false, unembed=false)"]
    assert errors == [] and repaired is False and block == _block(mock.TRANSLATE, "wsl")
    statements, errors, block, repaired = translate_statements(call, "x [[mock-syntax-error]]", "neox-tiny")
    assert len(statements) == 3 and errors == [] and repaired is True

    failed = translate_statements(lambda messages: dict(ok=False, text="", error="no-key"), "x", "neox-tiny")
    assert failed == ([], [_syntax("no-key")], None, False)
    nothing = translate_statements(lambda messages: dict(ok=True, text=EMPTY, error=None), "x", "neox-tiny")
    assert nothing[0] == [] and nothing[1] == [_syntax(pipeline.NO_TESTABLE)] and nothing[2] is not None


def test_mock_reply_stays_compatible_and_varies_by_member():
    messages = [{"role": "user", "content": "Source text:\n<<<\nidea\n>>>"}]
    assert mock.reply("translate", messages) == mock.TRANSLATE          # the old two-argument form
    assert mock.reply("critic", messages) == mock.CRITIC
    with pytest.raises(KeyError):
        mock.reply("unknown-role", messages)
    texts = {model_id: openrouter.chat("council-propose", model_id, "s", messages)["text"]
             for model_id in openrouter.DEFAULT_ROLES.values()}
    assert len(set(texts.values())) == 3                                # each member proposes something else
    assert texts["google/gemini-4-neon"] == mock.COUNCIL_PROPOSE_BROKEN  # its first answer needs the repair turn
    repair = [*messages, {"role": "assistant", "content": "x"}, {"role": "user", "content": "fix it"}]
    assert mock.reply("council-propose", repair, "google/gemini-4-neon") == mock.COUNCIL_PROPOSE[2]
    assert mock.reply("council-propose", messages, "custom/model") in mock.COUNCIL_PROPOSE
