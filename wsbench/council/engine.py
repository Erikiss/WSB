"""The council engine: one synchronous function in the style of explore().

council() runs propose -> review (and predict for light members) -> decide -> seal -> measure -> score -> conclude for
one idea and returns the record (schema wsbench.council/1). `submit`, `snapshot` and `cancel_run` are the job queue's
functions. Every model call goes through openrouter.chat. Between models only canonical WSL statements, ids, labels
and numbers travel; review notes, '# claim:' lines and the chair's texts stay in the record for the researcher.
"""
import hashlib
import json
import math
import os
import random
import re
import subprocess
import time
from collections import Counter
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from threading import Thread

from wsbench import __version__
from wsbench.assist import anthropic_api, openrouter
from wsbench.assist.explore import MAX_BUDGET_USD, digest
from wsbench.assist.pipeline import AssistRequestError, _block, _syntax, translate_statements
from wsbench.assist.prompts import TRANSLATE_SYSTEM
from wsbench.lang.ast import Assignment, Call
from wsbench.lang.card import LANGUAGE_CARD
from wsbench.lang.printer import print_statement
from wsbench.models.fetch import REVISION as PYTHIA_REVISION
from wsbench.models.registry import SHAPES

from . import tally
from .prompts import (COUNCIL_CONCLUDE_SYSTEM, COUNCIL_DECIDE_SYSTEM, COUNCIL_PREDICT_SYSTEM, COUNCIL_REVIEW_SYSTEM,
                      TEMPLATES)

SCHEMA = "wsbench.council/1"
FABLE = "anthropic/claude-fable-5.2"
FABLE_WARNING = "Fable may refuse prompts that contain other models' output."
LABELS = "ABCDE"              # H and L are reserved WSL labels (lang/ast.py), so a council has at most five members
MIN_MEMBERS, MAX_MEMBERS = 2, 5
MAX_TEXT = 32_000
MAX_STATEMENTS = 8            # kept per proposal, as in Assist
MAX_NOTE, MAX_DECISION, MAX_OPEN, MAX_CONCLUSION, MAX_CLAIM = 2000, 4000, 1000, 6000, 1000
DEFAULT_MODEL = "pythia-14m"
TARGETS = ("pythia-14m", "neox-tiny")
UNKNOWN_PRICE = (10, 50)      # USD per 1M tokens for a model without a known price: deliberately high
POLL_S = 0.3
RANDOM_DRAWS = {"orth", "orth1", "gl", "randperm"}
_COMMENT = re.compile(r"^\s*#(.*)$")
_PROPOSAL_LABEL = re.compile(r"(?:proposal\s*)?([a-e])", re.IGNORECASE)


# ---- request --------------------------------------------------------------------------------------------------------

def default_members():
    return list(openrouter.DEFAULT_ROLES.values())


def default_chairman():
    return openrouter.DEFAULT_ROLES["critic"]


def live():
    return os.getenv("WSB_LLM") != "mock"


def _callable(model_id):
    """Whether a live call can reach this model: OpenRouter for any ID, the Anthropic API for anthropic/ IDs."""
    return bool(os.getenv("OPENROUTER_API_KEY")) or anthropic_api.handles(model_id)


def _utf8(text):
    """Whether the text can be stored and sent as UTF-8: a lone UTF-16 surrogate cannot."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _model_id(value, what):
    model_id = value.strip() if isinstance(value, str) else ""
    if not model_id or len(model_id) > 200 or any(c.isspace() for c in model_id) or not _utf8(model_id):
        raise AssistRequestError(f"{what} must be a model ID")
    return model_id


def _flag(request, key, default):
    value = request.get(key, default)
    if not isinstance(value, bool):
        raise AssistRequestError(f"{key} must be a boolean")
    return value


def parameters(request):
    """Validate a council request and fill in the defaults. Raises AssistRequestError (HTTP 400)."""
    if not isinstance(request, dict):
        raise AssistRequestError("the request must be a JSON object")
    text = request.get("text")
    if not isinstance(text, str) or not text.strip():
        raise AssistRequestError("text must be a non-empty string")
    if len(text) > MAX_TEXT:
        raise AssistRequestError(f"text must be at most {MAX_TEXT} characters")
    if not _utf8(text):
        raise AssistRequestError("text contains a broken character (an unpaired UTF-16 surrogate)")
    model = request.get("model", DEFAULT_MODEL)
    if not isinstance(model, str) or SHAPES.get(model, {}).get("family") not in {"neox", "grid"}:
        raise AssistRequestError("model must be a NeoX model or grid:task001 through grid:task400")
    members = request.get("members", default_members())
    if not isinstance(members, list) or not MIN_MEMBERS <= len(members) <= MAX_MEMBERS:
        raise AssistRequestError(f"members must be a list of {MIN_MEMBERS} to {MAX_MEMBERS} model IDs")
    members = [_model_id(m, "every member") for m in members]
    if len(set(members)) != len(members):
        raise AssistRequestError("members must be unique")
    light = request.get("light")
    if light is None:
        light = [m for m in members if m == FABLE]
    if not isinstance(light, list):
        raise AssistRequestError("light must be a list of member IDs")
    light = [_model_id(m, "every light member") for m in light]
    if any(m not in members for m in light):
        raise AssistRequestError("light must list members only")
    light = [m for m in members if m in light]
    chairman = _model_id(request.get("chairman", default_chairman()), "chairman")
    allow_light_chair = _flag(request, "allow_light_chair", False)
    if (chairman in light or (chairman == FABLE and chairman not in members)) and not allow_light_chair:
        raise AssistRequestError(f"the chairman {chairman} would see other members' statements, which a light member "
                                 "never does: choose another chairman or set allow_light_chair")
    budget = request.get("budget_usd", 1.0)
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or not 0 < budget <= MAX_BUDGET_USD:
        raise AssistRequestError(f"budget_usd must be a number above 0 and at most {MAX_BUDGET_USD}")
    execute, conclude = _flag(request, "execute", True), _flag(request, "conclude", True)
    if live() and sum(map(_callable, members)) < 2:
        raise AssistRequestError("at least two members must be callable: set OPENROUTER_API_KEY, or ANTHROPIC_API_KEY "
                                 "for anthropic/ models")
    return dict(text=text, model=model, members=members, light=light, chairman=chairman,
                allow_light_chair=allow_light_chair, budget_usd=float(budget), execute=execute, conclude=conclude)


def config():
    """Defaults and limits for the Council tab and other clients."""
    members = default_members()
    return dict(schema=SCHEMA, model=DEFAULT_MODEL, models=list(TARGETS), members=members,
                light=[m for m in members if m == FABLE], chairman=default_chairman(), fable=FABLE,
                fable_warning=FABLE_WARNING, budget_usd=1.0, max_budget_usd=MAX_BUDGET_USD,
                min_members=MIN_MEMBERS, max_members=MAX_MEMBERS, labels=LABELS, max_text=MAX_TEXT,
                max_statements=MAX_STATEMENTS, max_selected=tally.MAX_SELECTED, max_measured=tally.MAX_MEASURED,
                execute=True, conclude=True)


# ---- record ---------------------------------------------------------------------------------------------------------

def _sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _git_commit():
    """The checkout's commit when WSBench runs from a git checkout; None otherwise (best effort)."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    commit = out.stdout.strip()
    return commit if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", commit) else None


def provenance():
    try:
        torch_version = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch_version = None
    prompts = {"propose": _sha256(TRANSLATE_SYSTEM), **{name: _sha256(text) for name, text in TEMPLATES.items()}}
    return dict(wsbench=__version__, llm="live" if live() else "mock", card_sha256=_sha256(LANGUAGE_CARD),
                prompt_sha256=prompts, git_commit=_git_commit(), torch_version=torch_version,
                pythia_revision=PYTHIA_REVISION)


def new_record(params, council_id):
    """The record before any model call. Members are shuffled with the council id and labelled A..E."""
    order = list(params["members"])
    random.Random(council_id).shuffle(order)
    labels = {LABELS[n]: model_id for n, model_id in enumerate(order)}
    return dict(schema=SCHEMA, council_id=council_id, status="running", stage="propose", stopped=None, revision=0,
                created=time.time(), finished=None, error=None, storage_error=None, request=dict(params),
                labels=labels, light=[label for label, m in labels.items() if m in params["light"]],
                proposals=[], reviews=[], own_predictions=[], tally=None, decision=None, seal=None, run=None,
                scores=None, conclusion=None, cost_usd=0.0, cost_estimated=False, budget_usd=params["budget_usd"],
                calls=[], provenance=provenance())


# ---- replies --------------------------------------------------------------------------------------------------------

def _count(value):
    return value if type(value) is int and value >= 0 else 0


def _money(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) and value > 0 else 0.0


def _failed(model_id, exc):
    return dict(ok=False, text="", model=model_id, prompt_tokens=0, completion_tokens=0, cost_usd=0.0,
                error=f"E_INTERNAL: {type(exc).__name__}: {exc}"[:500], finish_reason=None)


def _clean(text):
    """Replace unpaired UTF-16 surrogates (a provider can send them JSON-escaped) with U+FFFD, so a reply can be
    stored and returned by the API as UTF-8."""
    return text if _utf8(text) else text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _normalise(raw, model_id):
    if not isinstance(raw, dict):
        raise TypeError(f"chat() returned {type(raw).__name__}, not a reply dict")
    reply = dict(raw)
    reply.update(ok=raw.get("ok") is True, text=_clean(raw["text"]) if isinstance(raw.get("text"), str) else "",
                 model=raw.get("model") or model_id,
                 error=None if raw.get("error") is None else _clean(str(raw["error"])),
                 finish_reason=raw.get("finish_reason"), prompt_tokens=_count(raw.get("prompt_tokens")),
                 completion_tokens=_count(raw.get("completion_tokens")), cost_usd=_money(raw.get("cost_usd")))
    return reply


def price(model_id):
    """USD per 1M tokens (input, output) for re-pricing a call that reported no cost."""
    if model_id in openrouter.PRICES:
        return openrouter.PRICES[model_id]
    if model_id.startswith("anthropic/") and anthropic_api.native_id(model_id) in anthropic_api.PRICES:
        return anthropic_api.PRICES[anthropic_api.native_id(model_id)]
    return UNKNOWN_PRICE


def estimate(reply, model_id, system, messages):
    """Re-price a live call that reported cost 0: from its token counts (or from the text length when no counts were
    reported) and the price table, or conservatively for unknown models. Returns (reply, estimated)."""
    prompt, completion = reply["prompt_tokens"], reply["completion_tokens"]
    if not reply["ok"] and not prompt and not completion:
        return reply, False                       # a failed call that reported no usage
    if not prompt:
        prompt = math.ceil((len(system) + sum(len(str(m.get("content", ""))) for m in messages)) / 4)
    if not completion:
        completion = math.ceil(len(reply["text"]) / 4)
    in_price, out_price = price(model_id)
    return {**reply, "cost_usd": (prompt * in_price + completion * out_price) / 1_000_000, "cost_estimated": True}, True


def _safe(work, model_id):
    """Run one member's work in a pool thread. Any exception becomes a failed reply dict: a missing proposal or vote,
    never a dead council. Returns (result, None) or (None, failed reply)."""
    try:
        return work(), None
    except Exception as exc:                      # SDK errors, mock KeyError, parser bugs, RecursionError, TypeError
        return None, _failed(model_id, exc)


def _json_object(text, what):
    block = _block(text, "json")
    if block is None:
        raise ValueError(f"the {what} has no json block")
    data = json.loads(block)
    if not isinstance(data, dict):
        raise ValueError(f"the {what} is not a JSON object")
    return data


def _id(value):
    return value.strip().upper() if isinstance(value, str) else None


def _prediction(value):
    return value.strip().lower() if isinstance(value, str) else None


def _shown_entries(data, shown_ids, problems):
    rows = data.get("statements")
    if not isinstance(rows, list):
        problems.append(_syntax("statements must be a list"))
        return []
    seen, out = set(), []
    for row in rows:
        if not isinstance(row, dict):
            problems.append(_syntax("ignored a statement entry that is not an object"))
            continue
        sid = _id(row.get("id"))
        if sid not in shown_ids:
            problems.append(_syntax(f"ignored unknown id {str(row.get('id'))[:40]!r}"))
        elif sid in seen:
            problems.append(_syntax(f"ignored repeated id {sid}"))
        else:
            seen.add(sid)
            out.append((sid, row))
    return out


def _ranking(value, shown_labels):
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        return None
    labels = []
    for entry in value:
        match = _PROPOSAL_LABEL.fullmatch(entry.strip())
        if match is None:
            return None
        labels.append(match.group(1).upper())
    return labels if sorted(labels) == sorted(shown_labels) else None


def parse_review(text, shown_ids, shown_labels):
    """Tolerant review parse: unknown or repeated ids and invalid values are dropped and listed as problems; a
    ranking that is not a permutation of the shown proposals becomes None. No block or bad JSON raises ValueError."""
    data = _json_object(text, "review")
    problems, predictions, keep = [], {}, {}
    for sid, row in _shown_entries(data, set(shown_ids), problems):
        predict = _prediction(row.get("predict"))
        if predict in tally.PREDICTIONS:
            predictions[sid] = predict
        else:
            problems.append(_syntax(f"{sid}: ignored predict {str(row.get('predict'))[:40]!r}"))
        if isinstance(row.get("keep"), bool):
            keep[sid] = row["keep"]
        else:
            problems.append(_syntax(f"{sid}: ignored keep {str(row.get('keep'))[:40]!r}"))
    ranking = _ranking(data.get("ranking"), shown_labels)
    if ranking is None:
        problems.append(_syntax("ranking is not a permutation of the shown proposals"))
    note = data.get("note")
    return dict(predictions=predictions, keep=keep, ranking=ranking,
                note=note.strip()[:MAX_NOTE] if isinstance(note, str) else ""), problems


def parse_predictions(text, shown_ids):
    """A light member's predictions of its own statements."""
    data = _json_object(text, "prediction")
    problems, predictions = [], {}
    for sid, row in _shown_entries(data, set(shown_ids), problems):
        predict = _prediction(row.get("predict"))
        if predict in tally.PREDICTIONS:
            predictions[sid] = predict
        else:
            problems.append(_syntax(f"{sid}: ignored predict {str(row.get('predict'))[:40]!r}"))
    return dict(predictions=predictions), problems


def parse_decision(text, candidate_ids):
    """The chair's selection: unknown ids dropped, repeats removed, at most 8, invalid predict -> unknown. An empty
    list is a deliberate no-decision; a non-empty list without any known id raises ValueError (the rule decides)."""
    data = _json_object(text, "decision")
    rows = data.get("selected")
    if not isinstance(rows, list):
        raise ValueError("selected must be a list")
    chosen, skipped = [], []
    for row in rows:
        row = {"id": row} if isinstance(row, str) else row
        if not isinstance(row, dict):
            skipped.append({"id": None, "why": "not an object"})
            continue
        sid = _id(row.get("id"))
        if sid not in candidate_ids:
            skipped.append({"id": str(row.get("id"))[:40], "why": "unknown id"})
        elif any(entry["id"] == sid for entry in chosen):
            skipped.append({"id": sid, "why": "repeated"})
        elif len(chosen) >= tally.MAX_SELECTED:
            skipped.append({"id": sid, "why": f"more than {tally.MAX_SELECTED}"})
        else:
            predict = _prediction(row.get("predict"))
            chosen.append({"id": sid, "predict": predict if predict in tally.PREDICTIONS else "unknown"})
    if rows and not chosen:
        raise ValueError("selected names no known candidate")
    decision, open_question = data.get("decision"), data.get("open")
    return dict(selected=chosen, skipped=skipped,
                text=decision.strip()[:MAX_DECISION] if isinstance(decision, str) else "",
                open=open_question.strip()[:MAX_OPEN] if isinstance(open_question, str) else "")


# ---- statements -----------------------------------------------------------------------------------------------------

def _claims(block, statements):
    """The comment line before each statement in the member's wsl block (its '# claim:'), by statement index."""
    lines = block.splitlines()
    out = {}
    for n, stmt in enumerate(statements):
        j = stmt.line - 3              # parse line 1 is the injected model line; block line i is parse line i + 1
        while 0 <= j < len(lines) and not lines[j].strip():
            j -= 1
        match = _COMMENT.match(lines[j]) if 0 <= j < len(lines) else None
        if match:
            text = re.sub(r"(?i)^\s*claim\s*:\s*", "", match.group(1)).strip()
            if text:
                out[n] = text[:MAX_CLAIM]
    return out


def random_draw(stmt):
    """True when the statement's result depends on one random draw (orth, orth1, gl, randperm or uniform(...))."""
    def walk(value):
        if isinstance(value, Call):
            return value.name == "uniform" or any(walk(arg.value) for arg in value.arguments)
        if isinstance(value, Assignment):
            return walk(value.expr)
        if isinstance(value, list):
            return any(walk(item) for item in value)
        return type(value) is str and value in RANDOM_DRAWS
    return any(walk(op) for op in stmt.ops)


def _score_text(score):
    return "not ranked" if score is None else f"{score:.2f}"


def table_text(verdicts, random_ids=()):
    """One line per measured statement: id, statement, status, measured, prediction, agree. Built by code."""
    lines = ["id | statement | status | measured | predicted | agree"]
    for v in verdicts:
        status = v["status"] + (f" {v['error']['code']}" if v.get("error") else "")
        lines.append(f"{v['label']} | {v['source']} | {status} | {tally.outcome(v) or '-'} | "
                     f"{v.get('predicted') or '-'} | {v.get('agree') or 'n/a'}")
    drawn = [v["label"] for v in verdicts if v["label"] in random_ids]
    if drawn:
        lines.append("Single random draw, indicative only: " + ", ".join(drawn))
    return "\n".join(lines)


# ---- the council ----------------------------------------------------------------------------------------------------

def council(request, submit, snapshot, cancel_run, *, council_id, on_update=lambda record: None,
            should_stop=lambda: False, sleep=time.sleep):
    """Run one council synchronously and return its record. on_update(record) is called on this thread after every
    change (the record's revision is already incremented); should_stop() is checked between stages and while the
    script is measured. A model call in flight is not interrupted."""
    params = parameters(request)
    return _Council(new_record(params, council_id), params, submit, snapshot, cancel_run, on_update, should_stop,
                    sleep).run()


class _Council:
    def __init__(self, record, params, submit, snapshot, cancel_run, on_update, should_stop, sleep):
        self.record, self.params = record, params
        self.submit, self.snapshot, self.cancel_run = submit, snapshot, cancel_run
        self.on_update, self.should_stop, self.sleep = on_update, should_stop, sleep
        self.idea, self.model, self.live = params["text"], params["model"], live()
        self.labels, self.light = record["labels"], set(record["light"])
        self.budget_stopped = False

    # -- bookkeeping ----------------------------------------------------------------------------------------------

    def update(self):
        self.record["revision"] += 1
        self.on_update(self.record)

    def stage(self, name):
        self.record["stage"] = name
        self.update()

    def finish(self, status, stopped=None):
        self.record.update(status=status, finished=time.time())
        if stopped is not None:
            self.record["stopped"] = stopped
        if status == "done":
            self.record["stage"] = "finished"
        self.update()
        return self.record

    def cancelled(self):
        if self.should_stop():
            self.finish("cancelled", "cancelled")
            return True
        return False

    def system(self, template):
        return template.replace("{LANGUAGE_CARD}", LANGUAGE_CARD).replace("{MODEL}", self.model)

    def chat(self, log, stage, label, model_id, role, system, messages):
        """One model call from a pool thread; the call is logged in `log`, merged later on the council thread."""
        started = time.monotonic()
        try:
            reply = _normalise(openrouter.chat(role, model_id, system, messages), model_id)
        except Exception as exc:                  # a failed call is a missing contribution
            reply = _failed(model_id, exc)
        estimated = False
        if self.live and reply["cost_usd"] <= 0:
            reply, estimated = estimate(reply, model_id, system, messages)
        log.append(dict(stage=stage, label=label, model=model_id, provider=reply.get("provider"),
                        served_by=reply.get("served_by"), ok=reply["ok"], error=reply["error"],
                        finish_reason=reply.get("finish_reason"), cost_usd=reply["cost_usd"],
                        cost_estimated=estimated, prompt_tokens=reply["prompt_tokens"],
                        completion_tokens=reply["completion_tokens"], seconds=round(time.monotonic() - started, 3)))
        return reply

    def merge(self, log):
        for call in log:
            self.record["calls"].append(call)
            self.record["cost_usd"] += call["cost_usd"]
            self.record["cost_estimated"] = self.record["cost_estimated"] or call["cost_estimated"]

    def affordable(self, calls):
        """Budget guard before a paid stage: spent + calls x the most expensive call so far must stay in budget."""
        worst = max((call["cost_usd"] for call in self.record["calls"]), default=0.0)
        if self.record["cost_usd"] + calls * worst <= self.record["budget_usd"]:
            return True
        self.budget_stopped = True
        self.record["stopped"] = "budget"
        return False

    @staticmethod
    def parallel(work, items):
        """work(item) for every item at once, each on its own daemon thread; the results in item order. Not a
        ThreadPoolExecutor: the interpreter joins pool workers at exit, so a server shutdown or the CLI's second
        Ctrl-C would wait for the model calls in flight and even start their repair turns."""
        results = [(None, None)] * len(items)

        def run(n, item):
            try:
                results[n] = (work(item), None)
            except BaseException as exc:          # re-raised on the council thread, as pool.map does
                results[n] = (None, exc)

        threads = [Thread(target=run, args=(n, item), name=f"wsbench-council-{n}", daemon=True)
                   for n, item in enumerate(items)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for _, exc in results:
            if exc is not None:
                raise exc
        return [value for value, _ in results]

    def reply_problem(self, reply, parse):
        """(parsed, problems) for a reply; a failed call or an unusable reply gives (None, [problem])."""
        if not reply["ok"]:
            return None, [_syntax(reply["error"] or "the call failed")]
        try:
            return parse(reply["text"])
        except (ValueError, TypeError, RecursionError) as exc:
            return None, [_syntax(str(exc) or type(exc).__name__)]

    # -- stages ---------------------------------------------------------------------------------------------------

    def run(self):
        self.update()
        self.propose()
        if self.cancelled():                      # a cancel wins over "no testable statement"
            return self.record
        if not self.candidates:
            return self.finish("done", "no testable statement")
        self.review()
        if self.cancelled():
            return self.record
        self.decide()
        if self.cancelled():
            return self.record
        if not self.params["execute"]:
            return self.finish("done")
        cancelled = self.measure()
        self.score()
        if cancelled or self.should_stop():
            self.record["conclusion"] = self.new_conclusion(skipped="cancelled")
            return self.finish("cancelled", "cancelled")
        self.conclude()
        if self.cancelled():                      # a cancel sent while the chairman's conclude call was in flight
            return self.record
        return self.finish("done")

    def propose(self):
        system = self.system(TRANSLATE_SYSTEM)

        def work(label):
            model_id, log, replies = self.labels[label], [], []

            def call(messages):
                reply = self.chat(log, "propose", label, model_id, "council-propose", system, messages)
                replies.append(reply)
                return reply

            def translate():
                statements, errors, block, repaired = translate_statements(call, self.idea, self.model)
                kept = statements[:MAX_STATEMENTS]
                claims = _claims(block, kept) if block is not None else {}
                return dict(errors=errors, block=block, repaired=repaired, statements=[
                    dict(source=print_statement(stmt, with_label=False), claim=claims.get(n),
                         kind=tally.kind(stmt.claim), random_draw=random_draw(stmt)) for n, stmt in enumerate(kept)])

            result, failure = _safe(translate, model_id)
            return label, result, failure, replies, log

        for label, result, failure, replies, log in self.parallel(work, list(self.labels)):
            self.merge(log)
            if failure is not None:
                result = dict(errors=[_syntax(failure["error"])], block=None, repaired=False, statements=[])
            entries = [dict(id=f"{label}{n}", **row, duplicate_of=None) for n, row in enumerate(result["statements"], 1)]
            self.record["proposals"].append(dict(
                label=label, model=self.labels[label], light=label in self.light, ok=bool(entries),
                repaired=result["repaired"], statements=entries, parse_errors=result["errors"], block=result["block"],
                first_text=replies[0]["text"] if result["repaired"] and replies else None,
                reply=failure or (replies[-1] if replies else None)))
        twins = tally.duplicates([(s["id"], s["source"]) for p in self.record["proposals"] for s in p["statements"]])
        for proposal in self.record["proposals"]:
            for statement in proposal["statements"]:
                statement["duplicate_of"] = twins[statement["id"]]
        self.index()
        self.update()

    def index(self):
        statements = [(p["label"], s) for p in self.record["proposals"] for s in p["statements"]]
        self.source = {s["id"]: s["source"] for _, s in statements}
        self.owner = {s["id"]: label for label, s in statements}
        self.canonical = {s["id"]: s["duplicate_of"] or s["id"] for _, s in statements}
        self.candidates = [s["id"] for _, s in statements if s["duplicate_of"] is None]
        self.kinds = {s["id"]: s["kind"] for _, s in statements}
        self.random_ids = {s["id"] for _, s in statements if s["random_draw"]}
        self.authors = {sid: [] for sid in self.candidates}
        for sid, cid in self.canonical.items():
            if self.owner[sid] not in self.authors[cid]:
                self.authors[cid].append(self.owner[sid])

    def review_jobs(self):
        council_id, jobs = self.record["council_id"], []
        for label in self.labels:
            if label in self.light:            # a light member sees only the idea and its own statements
                own, seen = [], set()
                for sid, owner in self.owner.items():
                    if owner == label and self.source[sid] not in seen:
                        seen.add(self.source[sid])
                        own.append(sid)
                if own:
                    jobs.append(("predict", label, [(label, own)]))
                continue
            blocks = []                         # the other members' candidates, never a statement it proposed
            for proposal in self.record["proposals"]:
                ids = [sid for sid in self.candidates
                       if self.owner[sid] == proposal["label"] != label and label not in self.authors[sid]]
                if ids:
                    blocks.append((proposal["label"], ids))
            random.Random(f"{council_id}:{label}").shuffle(blocks)
            if blocks:
                jobs.append(("review", label, blocks))
        return jobs

    def review(self):
        jobs = self.review_jobs()
        if jobs and self.affordable(len(jobs)):
            self.stage("review")
            idea = f"Research idea:\n<<<\n{self.idea}\n>>>"
            systems = {"review": self.system(COUNCIL_REVIEW_SYSTEM), "predict": self.system(COUNCIL_PREDICT_SYSTEM)}

            def work(job):
                kind, label, blocks = job
                model_id, log = self.labels[label], []
                shown_ids = [sid for _, ids in blocks for sid in ids]
                if kind == "review":
                    body = "\n\n".join(f"Proposal {p}:\n" + "\n".join(f"{sid}: {self.source[sid]}" for sid in ids)
                                       for p, ids in blocks)
                    parse = lambda text: parse_review(text, shown_ids, [p for p, _ in blocks])   # noqa: E731
                else:
                    body = "Statements:\n" + "\n".join(f"{sid}: {self.source[sid]}" for sid in shown_ids)
                    parse = lambda text: parse_predictions(text, shown_ids)                     # noqa: E731

                def ask():
                    reply = self.chat(log, kind, label, model_id, f"council-{kind}", systems[kind],
                                      [{"role": "user", "content": f"{idea}\n\n{body}"}])
                    return reply, self.reply_problem(reply, parse)

                result, failure = _safe(ask, model_id)
                reply, (parsed, problems) = result if failure is None else (failure, (None, [_syntax(failure["error"])]))
                return kind, label, blocks, shown_ids, reply, parsed, problems, log

            for kind, label, blocks, shown_ids, reply, parsed, problems, log in self.parallel(work, jobs):
                self.merge(log)
                entry = dict(model=self.labels[label], ok=parsed is not None, shown_ids=shown_ids,
                             predictions=(parsed or {}).get("predictions", {}), parse_errors=problems, reply=reply)
                if kind == "review":
                    self.record["reviews"].append(dict(
                        reviewer=label, **entry, shown=[p for p, _ in blocks], ranking=(parsed or {}).get("ranking"),
                        keep=(parsed or {}).get("keep", {}), note=(parsed or {}).get("note", "")))
                else:
                    self.record["own_predictions"].append(dict(member=label, own=True, **entry))
        self.count()
        self.update()

    def count(self):
        valid = [r for r in self.record["reviews"] if r["ok"]]
        own = [{"member": e["member"], "predictions": tally.first_predictions(e["predictions"], self.canonical)}
               for e in self.record["own_predictions"] if e["ok"]]
        ranked = [p["label"] for p in self.record["proposals"] if any(s["duplicate_of"] is None for s in p["statements"])]
        proposals = tally.borda([r["ranking"] for r in valid if r["ranking"]], ranked)
        self.record["tally"] = dict(rule=tally.RULE, proposals=proposals,
                                    statements=tally.statements(self.candidates, valid, own))
        self.scores_by_label = {row["label"]: row["score"] for row in proposals}

    def decide_message(self):
        rows = self.record["tally"]["statements"]
        lines = []
        for sid in self.candidates:
            split = Counter(rows[sid]["predictions"].values())
            votes = ", ".join(f"{p} {n}" for p, n in sorted(split.items(), key=lambda kv: (-kv[1], kv[0])))
            lines.append(f"{sid}: {self.source[sid]} | keep {rows[sid]['keep']}/{rows[sid]['reviews']} | "
                         f"{votes or 'no prediction'}")
        scores = ", ".join(f"{row['label']} {_score_text(row['score'])}" for row in self.record["tally"]["proposals"])
        return (f"Research idea:\n<<<\n{self.idea}\n>>>\n\nCandidates:\n" + "\n".join(lines)
                + f"\n\nProposal scores: {scores}")

    def decide(self):
        statements = self.record["tally"]["statements"]
        chair = self.params["chairman"]
        chair_label = next((label for label, m in self.labels.items() if m == chair), None)
        rule = tally.rule_selection(self.candidates, statements, self.scores_by_label, self.owner)
        decision = dict(by=None, model=chair, chair_label=chair_label, why_rule=None, selected=[], skipped=[],
                        rule=rule, chair_vs_rule=None, text=None, open=None, predictions={}, reply=None,
                        parse_errors=[], by_author=None)
        self.stage("decide")
        chosen, why = None, "budget"
        if not self.budget_stopped and self.affordable(1):
            log = []

            def ask():
                reply = self.chat(log, "decide", chair_label, chair, "council-decide", self.system(COUNCIL_DECIDE_SYSTEM),
                                  [{"role": "user", "content": self.decide_message()}])
                return reply, self.reply_problem(reply, lambda text: (parse_decision(text, set(self.candidates)), []))

            result, failure = _safe(ask, chair)
            reply, (parsed, problems) = result if failure is None else (failure, (None, [_syntax(failure["error"])]))
            self.merge(log)
            decision.update(reply=reply, parse_errors=problems)
            if not reply["ok"]:
                why = f"chairman failed: {reply['error']}"
            elif parsed is None:
                why = "unusable reply: " + "; ".join(p["message"] for p in problems)
            else:
                chosen = parsed
        if chosen is None:
            decision.update(by="rule", why_rule=why, selected=rule)
        else:
            decision.update(by="chairman", selected=chosen["selected"], skipped=chosen["skipped"],
                            text=chosen["text"], open=chosen["open"],
                            chair_vs_rule=tally.compare(chosen["selected"], rule))
        decision["selected"] = [dict(id=row["id"], source=self.source[row["id"]], author=self.owner[row["id"]],
                                     authors=self.authors[row["id"]], predict=row["predict"],
                                     keep=statements[row["id"]]["keep"], reviews=statements[row["id"]]["reviews"],
                                     majority=statements[row["id"]]["majority"]) for row in decision["selected"]]
        decision["predictions"] = {row["id"]: row["predict"] for row in decision["selected"]}
        decision["by_author"] = tally.by_author({row["id"] for row in decision["selected"]}, self.authors,
                                                list(self.labels))
        self.record["decision"] = decision
        self.record["seal"] = tally.seal(tally.seal_payload(self.record))
        self.update()

    def measure(self):
        """Measure the whole deduplicated pool (at most 16 statements). Returns True if the council was cancelled."""
        statements, decision = self.record["tally"]["statements"], self.record["decision"]
        selected = [row["id"] for row in decision["selected"]]
        measured, not_measured = tally.measure_order(selected, self.candidates, statements, self.scores_by_label,
                                                     self.owner)
        predictions = {sid: decision["predictions"][sid] if sid in decision["predictions"]
                       else statements[sid]["majority"] for sid in measured}
        script = "\n".join([f"model {self.model}", *(f"{sid}: {self.source[sid]}" for sid in measured)])
        run = dict(run_id=None, status="queued", script=script, predictions=predictions, measured=measured,
                   not_measured=not_measured, verdicts=[])
        self.record["run"] = run
        self.stage("measure")
        run["run_id"] = self.submit(script, predictions)
        self.update()
        stop_sent, last = False, None
        while True:
            current = self.snapshot(run["run_id"])
            run.update(status=current["status"], verdicts=current["verdicts"])
            if current["status"] in ("done", "cancelled"):
                break
            if not stop_sent and self.should_stop():
                stop_sent = True
                try:
                    self.cancel_run(run["run_id"])
                except Exception:              # the run may have ended meanwhile; polling continues either way
                    pass
            progress = [(v["status"], v["measured"]) for v in current["verdicts"]]
            if progress != last:
                last = progress
                self.update()
            self.sleep(POLL_S)
        self.update()
        return stop_sent

    def score(self):
        record = self.record
        verdicts = {v["label"]: v for v in record["run"]["verdicts"]}
        measured = {sid: verdicts.get(sid) for sid in self.candidates}
        kinds = {sid: self.kinds[sid] for sid in self.candidates}
        substituted, members = [], {}
        for label, model_id in self.labels.items():
            parts = {}
            for name, entry, stage in (
                    ("own", next((e for e in record["own_predictions"] if e["member"] == label), None), "predict"),
                    ("others", next((e for e in record["reviews"] if e["reviewer"] == label), None), "review")):
                served = ((entry or {}).get("reply") or {}).get("served_by")
                if entry is not None and served:        # answered by a fallback model: not this member's prediction
                    substituted.append(dict(member=label, model=model_id, stage=stage, served_by=served,
                                            predictions=len(entry["predictions"])))
                    entry = None
                parts[name] = ({} if entry is None else entry["predictions"],
                               [] if entry is None else entry["shown_ids"])
            combined = {**parts["own"][0], **parts["others"][0]}
            asked = {self.canonical[sid] for sid in [*parts["own"][1], *parts["others"][1]]}
            mine = [sid for sid in self.candidates if label in self.authors[sid]]
            members[label] = dict(
                model=model_id, light=label in self.light,
                **tally.predictor(tally.first_predictions(combined, self.canonical), asked, measured, kinds),
                own=tally.predictor(tally.first_predictions(parts["own"][0], self.canonical),
                                    {self.canonical[sid] for sid in parts["own"][1]}, measured, kinds),
                others=tally.predictor(tally.first_predictions(parts["others"][0], self.canonical),
                                       {self.canonical[sid] for sid in parts["others"][1]}, measured, kinds),
                proposed=sum(owner == label for owner in self.owner.values()), candidates=len(mine),
                selected=sum(sid in record["decision"]["predictions"] for sid in mine),
                statuses=dict(Counter(measured[sid]["status"] for sid in mine if measured[sid] is not None)))
        decision, chairman = record["decision"], None
        if decision["by"] == "chairman":
            served = (decision["reply"] or {}).get("served_by")
            if served:
                substituted.append(dict(member=decision["chair_label"], model=decision["model"], stage="decide",
                                        served_by=served, predictions=len(decision["predictions"])))
            else:
                chairman = dict(model=decision["model"], label=decision["chair_label"],
                                **tally.predictor(decision["predictions"], list(decision["predictions"]), measured,
                                                  kinds))
        statements = record["tally"]["statements"]
        by_kind = {}
        for sid in self.candidates:
            if measured[sid] is not None:
                row = by_kind.setdefault(kinds[sid], {"measured": 0, "statuses": {}})
                row["measured"] += tally.outcome(measured[sid]) is not None      # an ERROR verdict has no outcome
                row["statuses"][measured[sid]["status"]] = row["statuses"].get(measured[sid]["status"], 0) + 1
        record["scores"] = dict(
            n_measured=sum(tally.outcome(v) is not None for v in measured.values()),
            statuses=dict(Counter(v["status"] for v in measured.values() if v is not None)),
            outcomes={sid: tally.outcome(measured.get(cid)) for sid, cid in self.canonical.items()},
            members=members, chairman=chairman,
            majority=tally.predictor({sid: statements[sid]["majority"] for sid in self.candidates}, self.candidates,
                                     measured, kinds),
            by_kind={k: by_kind[k] for k in tally.KINDS if k in by_kind}, substituted=substituted)
        self.update()

    def new_conclusion(self, skipped=None):
        """The deterministic part of the conclusion: one table line per measured statement, built by code."""
        return dict(text=None, kind="interpretation", model=self.record["decision"]["model"],
                    table_text=table_text(self.record["run"]["verdicts"], self.random_ids), skipped=skipped, error=None,
                    reply=None)

    def conclude(self):
        record, decision = self.record, self.record["decision"]
        verdicts = record["run"]["verdicts"]
        conclusion = record["conclusion"] = self.new_conclusion()
        if not self.params["conclude"]:
            conclusion["skipped"] = "not requested"
        elif not any(tally.outcome(v) is not None for v in verdicts):
            conclusion["skipped"] = "nothing was measured"
        elif self.budget_stopped or not self.affordable(1):
            conclusion["skipped"] = "budget"
        else:
            self.stage("conclude")
            rows = digest(verdicts)
            for row in rows:
                if row["label"] in self.random_ids:
                    row["single_draw"] = True
            selected = "\n".join(f"{row['id']}: {row['predict']}" for row in decision["selected"]) or "(none)"
            user = (f"Research idea:\n<<<\n{self.idea}\n>>>\n\nSelected before the measurement (id: predicted outcome):\n"
                    f"{selected}\n\nMeasured results (JSON):\n{json.dumps(rows, ensure_ascii=False)}")
            log = []
            reply, failure = _safe(lambda: self.chat(log, "conclude", decision["chair_label"], decision["model"],
                                                     "council-conclude", self.system(COUNCIL_CONCLUDE_SYSTEM),
                                                     [{"role": "user", "content": user}]), decision["model"])
            reply = failure or reply
            self.merge(log)
            conclusion["reply"] = reply
            if reply["ok"] and reply["text"].strip():
                conclusion["text"] = reply["text"].strip()[:MAX_CONCLUSION]
            else:
                conclusion["error"] = reply["error"] or "empty text"
        self.update()
