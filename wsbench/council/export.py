"""Council records for later processing: one flat row per statement, NDJSON, and a deterministic brief.

The brief is plain text for the Claude agent (or any reader). By default it contains no model prose: only the idea,
canonical statements, labels, model IDs, predictions, measured numbers and scores. The chair's texts are added only
when asked for (prose=True), labelled as model-written.
"""
import json

from wsbench.assist.explore import digest

from . import tally

CONTINUE = "Continue from this decision: test what remains open with wsl_check and wsl_run."


def _canonical(record):
    return {s["id"]: s.get("duplicate_of") or s["id"] for p in record.get("proposals") or [] for s in p["statements"]}


def predictions_by_member(record):
    """{candidate id: {member model ID: prediction}} from the valid reviews and the light members' own predictions."""
    labels, canonical, out = record.get("labels") or {}, _canonical(record), {}
    for review in record.get("reviews") or []:
        if review.get("ok"):
            for sid, predict in review["predictions"].items():
                out.setdefault(canonical.get(sid, sid), {})[labels.get(review["reviewer"], review["reviewer"])] = predict
    for entry in record.get("own_predictions") or []:
        if entry.get("ok"):
            for cid, predict in tally.first_predictions(entry["predictions"], canonical).items():
                out.setdefault(cid, {}).setdefault(labels.get(entry["member"], entry["member"]), predict)
    return out


def rows(record):
    """One flat row per proposed statement (duplicates included; they share their twin's review and outcome)."""
    request, decision = record.get("request") or {}, record.get("decision") or {}
    statements = (record.get("tally") or {}).get("statements") or {}
    run = record.get("run") or {}
    verdicts = {v["label"]: v for v in run.get("verdicts") or []}
    selected = {row["id"]: row["predict"] for row in decision.get("selected") or []}
    rule = {row["id"] for row in decision.get("rule") or []}
    by_chair = decision.get("by") == "chairman"
    by_member, canonical, out = predictions_by_member(record), _canonical(record), []
    for proposal in record.get("proposals") or []:
        for s in proposal["statements"]:
            cid = canonical[s["id"]]
            row, verdict = statements.get(cid) or {}, verdicts.get(cid)
            metrics = (verdict or {}).get("metrics") or {}
            chair_predict = selected.get(cid) if by_chair else None
            out.append(dict(
                council_id=record.get("council_id"), created=record.get("created"),
                idea=(request.get("text") or "")[:200], model=request.get("model"), id=s["id"],
                author_label=proposal["label"], author_model=proposal["model"], claim=s.get("claim"),
                statement=s["source"], kind=s.get("kind"), random_draw=s.get("random_draw"),
                duplicate_of=s.get("duplicate_of"), keep=row.get("keep"), reviews=row.get("reviews"),
                majority=row.get("majority"), selected=cid in selected, rule_selected=cid in rule,
                chair_selected=by_chair and cid in selected, chair_predict=chair_predict,
                predictions_by_member=by_member.get(cid, {}), council_predict=(run.get("predictions") or {}).get(cid),
                measured=tally.outcome(verdict) is not None, status=(verdict or {}).get("status"),
                measured_class=tally.outcome(verdict), dloss=metrics.get("dloss"), rel=metrics.get("rel"),
                control_ratio=(metrics.get("control") or {}).get("ratio"), passed=metrics.get("passed"),
                total=metrics.get("total"), error=((verdict or {}).get("error") or {}).get("code"),
                agree=(verdict or {}).get("agree"),
                agree_chair=tally.judge(verdict, chair_predict) if verdict and chair_predict else None,
                decided_by=decision.get("by"), seal=record.get("seal")))
    return out


def ndjson(items):
    """One JSON document per line."""
    return "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items)


def seal_ok(record):
    """Whether the stored seal still matches the sealed part of the record (None if the record has no seal)."""
    if not record.get("seal") or not record.get("decision"):
        return None
    return record["seal"] == tally.seal(tally.seal_payload(record))


def rate_text(stats):
    if not stats or not stats.get("n_asked"):
        return "nothing to check"
    text = f"{stats['agree']}/{stats['agree'] + stats['disagree']} agree, coverage {stats['coverage']:.2f}"
    if stats.get("trivial"):
        hard = stats["agree"] + stats["disagree"] - stats["trivial"]
        text += f", {stats['agree'] - stats['trivial']}/{hard} without {stats['trivial']} trivial"
    return text


def _open_items(record):
    """What remains open, computed from the record: disagreements, no majority, errors, single draws, unmeasured."""
    run, statements = record.get("run") or {}, (record.get("tally") or {}).get("statements") or {}
    verdicts = run.get("verdicts") or []
    random_ids = {s["id"] for p in record.get("proposals") or [] for s in p["statements"] if s.get("random_draw")}
    items = []
    wrong = [f"{v['label']} (predicted {v['predicted']}, measured {tally.outcome(v)})" for v in verdicts
             if v.get("agree") == "disagree"]
    if wrong:
        items.append("Measured against the council's prediction: " + ", ".join(wrong) + ".")
    split = [sid for sid, row in statements.items() if row.get("majority") == "unknown"]
    if split:
        items.append("No majority among the reviewers before the measurement: " + ", ".join(split) + ".")
    errors = [f"{v['label']} {v['error']['code']}" for v in verdicts if v.get("error")]
    if errors:
        items.append("Not measured because of an error: " + ", ".join(errors) + ".")
    drawn = [v["label"] for v in verdicts if v["label"] in random_ids and tally.outcome(v) is not None]
    if drawn:
        items.append("Single random draw, numbers indicative only: " + ", ".join(drawn) + ".")
    if run.get("not_measured"):
        items.append("Candidates beyond the measurement cap: " + ", ".join(run["not_measured"]) + ".")
    return items


def brief(record, prose=False):
    """Deterministic plain text that hands a council's result to the Claude agent."""
    request, labels = record.get("request") or {}, record.get("labels") or {}
    light, decision, run, scores = record.get("light") or [], record.get("decision"), record.get("run"), record.get("scores")
    council_id, status = record.get("council_id"), str(record.get("status"))
    state = status + (f", stopped: {record['stopped']}" if record.get("stopped") else "")
    if record.get("error"):
        state += f", {record['error'].get('code')}: {record['error'].get('message')}"
    lines = [f"WSBench council {council_id} on {request.get('model')} ({state}).",
             "Members: " + ", ".join(f"{label} {m}" + (" (light)" if label in light else "") for label, m in labels.items())
             + f". Chairman: {request.get('chairman')}.",
             "", "Researcher's idea:", "<<<", request.get("text") or "", ">>>", ""]
    if decision is None and status == "running":
        lines.append(f"No decision yet: the council is at the {record.get('stage')} stage.")
    elif decision is None:
        lines.append("No decision was made" + (f": {record['stopped']}." if record.get("stopped") else "."))
    else:
        who = (f"the chairman {decision['model']}" if decision["by"] == "chairman"
               else f"rule ({decision.get('why_rule')})")
        lines.append(f"Decision by {who}; seal {record.get('seal')}. Selected before the measurement:")
        lines += [f"{row['id']}: {row['source']} | predicted {row['predict']}" for row in decision["selected"]] or [
            "(no statement selected)"]
    lines.append("")
    if run and run.get("verdicts"):
        lines.append(f"Measured results of run {run['run_id']} ({run['status']}), as JSON rows; predicted is the "
                     "council's prediction:")
        lines.append(json.dumps(digest(run["verdicts"]), ensure_ascii=False))
    else:
        lines.append("Not measured.")
    if scores:
        lines += ["", "Prediction scores against the measurement (an edit prediction on an edit statement that "
                      "measured edit is a trivial hit):"]
        for label, member in scores["members"].items():
            lines.append(f"{label} {member['model']}" + (" (own statements)" if member["light"] else "")
                         + f": {rate_text(member)}")
        if scores.get("chairman"):
            lines.append(f"chairman {scores['chairman']['model']}: {rate_text(scores['chairman'])}")
        lines.append(f"reviewer majority: {rate_text(scores['majority'])}")
        for entry in scores.get("substituted") or []:
            lines.append(f"{entry['member']} {entry['model']}: {entry['stage']} answered by {entry['served_by']}, "
                         "not scored")
    items = _open_items(record)
    if items:
        lines += ["", "Open:", *items]
    if prose and decision is not None:
        conclusion = record.get("conclusion") or {}
        texts = [("Chair's decision text", decision.get("text")), ("Chair's open question", decision.get("open")),
                 ("Chair's interpretation after the measurement", conclusion.get("text"))]
        texts = [(name, text) for name, text in texts if text]
        if texts:
            lines += ["", "Model-written texts (not checked by the machine):"]
            lines += [f"{name}: {text}" for name, text in texts]
    lines += ["", f"Full record: GET /api/council/{council_id}, or: wsbench council show {council_id} --json -", CONTINUE]
    return "\n".join(lines)
