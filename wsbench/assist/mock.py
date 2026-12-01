import json
import re
import zlib

SOURCE_TEXT = """SliceGPT shows that the residual stream of a transformer can be rotated by any orthogonal matrix without changing its outputs, once LayerNorm is converted to RMSNorm. Rotating only one layer's weights, however, breaks the model."""

TRANSLATE = """```wsl
model pythia-14m
# claim: a global residual rotation is a symmetry after converting LayerNorm (SliceGPT).
gauge fold_ln(); center_writers(); ln_to_rms(); rotate(resid, orth)
# claim: without converting LayerNorm, the same rotation is not a symmetry.
gauge rotate(resid, orth)
# claim: rotating only one layer breaks the model.
edit rotate(resid, orth, layers=[2], embed=false, unembed=false)
```"""

BROKEN_TRANSLATE = """```wsl
model pythia-14m
gauge rotate(resid, orth
```"""

CRITIC = """```json
[{"n": 1, "predict": "exact", "reason": "Computational invariance after LayerNorm is converted.", "fix": ""},
 {"n": 2, "predict": "edit", "reason": "LayerNorm gains and centring pin the basis.", "fix": "gauge fold_ln(); rotate(resid, orth1)"},
 {"n": 3, "predict": "edit", "reason": "The other layers' readers and writers are not compensated.", "fix": ""}]
```"""

ALTERNATIVES = """```wsl
model pythia-14m
# control: rotation restricted to matrices fixing the all-ones vector, LayerNorm kept.
gauge fold_ln(); rotate(resid, orth1)
```"""


PLAN_FIRST = """```json
{"question": "A global rotation of the residual stream is a symmetry once LayerNorm is converted to RMSNorm. Without the conversion it is not, and rotating one layer alone breaks the model.", "note": "Direct test of the rotation idea.", "ask_user": "", "done": false}
```"""

PLAN_DONE = """```json
{"question": "", "note": "The first round answered the idea.", "ask_user": "", "done": true}
```"""

PLAN_ASK = """```json
{"question": "", "note": "", "ask_user": "Rotation or permutation first?", "done": false}
```"""

REPORT = "Confirmed: the global rotation after the LayerNorm conversion. Refuted: the rotation without it. Open: larger models."


# ---- council roles (wsbench/council) ----------------------------------------------------------------------------
# The replies depend on the member's model ID: each default model has its own proposal, any other ID gets one of them
# by crc32. Member 2 needs a repair turn, members 0 and 1 propose one identical statement, and member 2 predicts
# "exact" for every gauge statement it reviews, which is wrong once ("gauge rotate(resid, orth)" measures edit).
COUNCIL_MODELS = ("anthropic/claude-fable-5.2", "openai/gpt-6.2-sol", "google/gemini-4-neon")

COUNCIL_PROPOSE = (TRANSLATE, """```wsl
model pythia-14m
# claim: after fold_ln, a residual rotation that fixes the all-ones vector is an exact symmetry.
gauge fold_ln(); rotate(resid, orth1)
# claim: deleting the middle layer changes the loss.
edit delete(L[mid])
# claim: without converting LayerNorm, a residual rotation is not a symmetry.
gauge rotate(resid, orth)
```""", """```wsl
model pythia-14m
# claim: permuting MLP neurons is an exact symmetry, a control for the rotation claims.
gauge permute(L[1].mlp, randperm)
# claim: scaling the residual stream changes the logits only through the LayerNorm epsilon.
approx(1e-3) scale(resid, 2)
```""")

COUNCIL_PROPOSE_BROKEN = """```wsl
model pythia-14m
# claim: permuting MLP neurons is an exact symmetry, a control for the rotation claims.
gauge permute(L[1].mlp, randperm
```"""

COUNCIL_DECISION = "Measure the rotation claims with and without the LayerNorm conversion, each next to a control."
COUNCIL_OPEN = "Whether the same symmetries hold on a larger model."
COUNCIL_CONCLUSION = "Mock conclusion: the measured statuses decide each statement; this text only interprets them."

_COUNCIL_ID = re.compile(r"^([A-Z][0-9]+): (.+)$", re.MULTILINE)
_COUNCIL_PROPOSAL = re.compile(r"^Proposal ([A-Z]):$", re.MULTILINE)


def council_member(model_id):
    """Index of the canned council behaviour for a member model ID."""
    if model_id in COUNCIL_MODELS:
        return COUNCIL_MODELS.index(model_id)
    return zlib.crc32(model_id.encode("utf-8")) % len(COUNCIL_MODELS)


def council_expected(statement):
    """What the machine measures for the canned council statements on the NeoX models."""
    if statement.startswith("solve"):
        return "pass"
    if statement.startswith("approx"):
        return "near"
    if statement.startswith("edit"):
        return "edit"
    return "exact" if "fold_ln" in statement or "permute" in statement else "edit"


def _council_items(content):
    return [(sid, rest.split(" | ")[0]) for sid, rest in _COUNCIL_ID.findall(content)]


def _json_reply(value):
    return "```json\n" + json.dumps(value) + "\n```"


def _council_reply(role, messages, model_id):
    member = council_member(model_id)
    content = messages[0]["content"]
    if role == "council-propose":
        return COUNCIL_PROPOSE_BROKEN if member == 2 and len(messages) == 1 else COUNCIL_PROPOSE[member]
    items = _council_items(content)
    if role == "council-review":
        rows = [{"id": sid, "predict": "exact" if member == 2 and source.startswith("gauge") else council_expected(source),
                 "keep": not (member == 1 and source.startswith("approx"))} for sid, source in items]
        labels = _COUNCIL_PROPOSAL.findall(content)
        ranking = sorted(labels, key=lambda label: (-sum(sid[0] == label for sid, _ in items), label))
        note = f"Review note of member {member}: every edit needs a control of equal size."
        return _json_reply({"statements": rows, "ranking": ranking, "note": note})
    if role == "council-predict":
        return _json_reply({"statements": [{"id": sid, "predict": council_expected(source)} for sid, source in items]})
    if role == "council-decide":
        selected = [{"id": sid, "predict": council_expected(source)} for sid, source in items
                    if not source.startswith("approx")]
        return _json_reply({"selected": selected[:8], "decision": COUNCIL_DECISION, "open": COUNCIL_OPEN})
    if role == "council-conclude":
        return COUNCIL_CONCLUSION
    raise KeyError(role)


def reply(role: str, messages: list[dict], model_id: str = "") -> str:
    if role.startswith("council-"):
        return _council_reply(role, messages, model_id)
    if (role == "translate" and len(messages) == 1
            and "[[mock-syntax-error]]" in messages[0]["content"]):
        return BROKEN_TRANSLATE
    if role == "planner":
        content = messages[0]["content"]
        if "[[mock-ask]]" in content and "The researcher answered:" not in content:
            return PLAN_ASK
        return PLAN_DONE if "Round 1 question:" in content else PLAN_FIRST
    if role == "report":
        return REPORT
    return {"translate": TRANSLATE, "critic": CRITIC, "alternatives": ALTERNATIVES}[role]
