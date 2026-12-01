"""Deterministic council arithmetic. Pure functions over plain data: no I/O, no clock and no model calls.

Rule (stored in each record as RULE):
- proposal score: mean over reviewers of the normalised Borda position (k-1-pos)/(k-1) in each valid ranking, where k
  is the number of proposals that reviewer ranked; rankings with k=1 carry no information and are skipped;
- statement support: keep votes / reviews that gave a keep vote for the statement;
- majority: plurality of the reviewers' non-unknown predictions (reviewers never see their own statements, so these
  are non-authors); a tie or no prediction gives "unknown";
- rule selection: candidates with support >= 0.5 or without any keep vote, ordered by support, proposal score and id
  (missing values last), at most 8, each with the majority prediction.
"""
import hashlib
import json
from collections import Counter

from wsbench.exec.verdict import agreement

RULE = "wsbench.council.tally/1"
PREDICTIONS = ("exact", "near", "edit", "pass", "fail", "unknown")
KINDS = ("gauge", "reparam", "approx", "edit", "solve", "other")
MAX_SELECTED = 8
MAX_MEASURED = 16


def id_key(statement_id):
    """Sort key for statement ids: A2 before A10, then by label."""
    label, number = statement_id[:1], statement_id[1:]
    return label, int(number) if number.isdigit() else -1, statement_id


def kind(claim):
    return claim if claim in KINDS else "other"


def duplicates(statements):
    """statements: [(id, canonical source)] in label and statement order. Returns {id: id of the first identical
    statement, or None for the first one}; identical statements become one candidate."""
    first, out = {}, {}
    for statement_id, source in statements:
        out[statement_id] = first.get(source)
        first.setdefault(source, statement_id)
    return out


def borda(rankings, labels):
    """rankings: valid rankings, best first, one per reviewer. Returns [{label, score, rankings}] best first; a
    proposal nobody ranked has score None and comes last. Ties are broken by label."""
    points = {label: [] for label in labels}
    for ranking in rankings:
        k = len(ranking)
        if k < 2:
            continue
        for position, label in enumerate(ranking):
            if label in points:
                points[label].append((k - 1 - position) / (k - 1))
    rows = [{"label": label, "score": round(sum(values) / len(values), 6) if values else None,
             "rankings": len(values)} for label, values in points.items()]
    return sorted(rows, key=lambda row: (row["score"] is None, -(row["score"] or 0.0), row["label"]))


def majority(predictions):
    """Plurality of the non-unknown predictions; a tie or no prediction gives unknown."""
    counts = Counter(p for p in predictions if p in PREDICTIONS and p != "unknown").most_common()
    if not counts or (len(counts) > 1 and counts[0][1] == counts[1][1]):
        return "unknown"
    return counts[0][0]


def statements(candidate_ids, reviews, own=()):
    """reviews: valid reviews [{reviewer, predictions{id: p}, keep{id: bool}}] (ids are candidate ids). own: the light
    members' predictions of their own statements [{member, predictions{candidate id: p}}]; they are shown but never
    counted in the majority, because their authors made them."""
    out = {}
    for sid in candidate_ids:
        keeps = [r["keep"][sid] for r in reviews if sid in r["keep"]]
        predicted = {r["reviewer"]: r["predictions"][sid] for r in reviews if sid in r["predictions"]}
        out[sid] = dict(keep=sum(keeps), reviews=len(keeps),
                        keep_ratio=round(sum(keeps) / len(keeps), 6) if keeps else None,
                        predictions=predicted, split=dict(sorted(Counter(predicted.values()).items())),
                        majority=majority(predicted.values()),
                        own={o["member"]: o["predictions"][sid] for o in own if sid in o["predictions"]})
    return out


def _order(candidate_ids, statement_tally, scores, author):
    def key(sid):
        ratio, score = statement_tally[sid]["keep_ratio"], scores.get(author[sid])
        return ratio is None, -(ratio or 0.0), score is None, -(score or 0.0), id_key(sid)
    return sorted(candidate_ids, key=key)


def rule_selection(candidate_ids, statement_tally, scores, author, limit=MAX_SELECTED):
    """The free fallback decision. scores: {proposal label: score or None}; author: {candidate id: label}."""
    eligible = [sid for sid in candidate_ids
                if statement_tally[sid]["keep_ratio"] is None or statement_tally[sid]["keep_ratio"] >= 0.5]
    return [{"id": sid, "predict": statement_tally[sid]["majority"]}
            for sid in _order(eligible, statement_tally, scores, author)[:limit]]


def measure_order(selected_ids, candidate_ids, statement_tally, scores, author, limit=MAX_MEASURED):
    """The whole pool, selected statements first, then by support, score and id. Returns (measured, not_measured)."""
    rest = [sid for sid in _order(candidate_ids, statement_tally, scores, author) if sid not in selected_ids]
    order = [*selected_ids, *rest]
    return order[:limit], order[limit:]


def compare(chair, rule):
    """Every difference between the chair's selection and the rule's selection ([{id, predict}] each)."""
    chair_ids, rule_ids = [row["id"] for row in chair], [row["id"] for row in rule]
    chair_p, rule_p = {row["id"]: row["predict"] for row in chair}, {row["id"]: row["predict"] for row in rule}
    common = [sid for sid in chair_ids if sid in rule_p]
    return {
        "same": chair_ids == rule_ids and chair_p == rule_p,
        "only_chair": [sid for sid in chair_ids if sid not in rule_p],
        "only_rule": [sid for sid in rule_ids if sid not in chair_p],
        "order_changed": common != [sid for sid in rule_ids if sid in chair_p],
        "predictions_changed": [{"id": sid, "chair": chair_p[sid], "rule": rule_p[sid]}
                                for sid in common if chair_p[sid] != rule_p[sid]],
    }


def by_author(selected_ids, authors, labels):
    """How many candidates of each member the decision selected (self-preference when the chair is a member).
    authors: {candidate id: [labels that proposed this statement]}."""
    out = {label: {"candidates": 0, "selected": 0} for label in labels}
    for sid, names in authors.items():
        for label in names:
            out[label]["candidates"] += 1
            out[label]["selected"] += sid in selected_ids
    return out


# ---- seal -------------------------------------------------------------------------------------------------------

def seal_payload(record):
    """What the seal covers: candidates, every member's predictions, the majority and the decision."""
    candidates = {s["id"]: s["source"] for p in record["proposals"] for s in p["statements"] if s["duplicate_of"] is None}
    predictions = {}
    for review in record["reviews"]:
        predictions.setdefault(review["reviewer"], {}).update(review["predictions"])
    for entry in record["own_predictions"]:
        predictions.setdefault(entry["member"], {}).update(entry["predictions"])
    decision = record["decision"]
    return {"candidates": candidates, "predictions": predictions,
            "majority": {sid: row["majority"] for sid, row in record["tally"]["statements"].items()},
            "decided_by": decision["by"],
            "selected": [{"id": row["id"], "predict": row["predict"]} for row in decision["selected"]]}


def seal(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---- scores -----------------------------------------------------------------------------------------------------

def outcome(verdict):
    """What a prediction is compared with (exec.verdict.agreement semantics); None if nothing was measured."""
    if verdict is None or verdict.get("status") not in ("CONFIRMED", "REFUTED", "MEASURED"):
        return None
    if verdict.get("claim") == "solve":
        return "pass" if verdict["status"] == "CONFIRMED" else "fail"
    return verdict.get("measured")


def judge(verdict, predict):
    """agree, disagree or n/a, decided by exec.verdict.agreement itself."""
    probe = dict(verdict, label="x")
    agreement(probe, {"x": predict})
    return probe["agree"]


def _counts():
    return dict(n_asked=0, n_predicted=0, agree=0, disagree=0, trivial=0)


def _finish(row):
    checked = row["agree"] + row["disagree"]
    hard = checked - row["trivial"]
    row.update(hit_rate=round(row["agree"] / checked, 6) if checked else None,
               coverage=round(row["n_predicted"] / row["n_asked"], 6) if row["n_asked"] else None,
               hit_rate_nontrivial=round((row["agree"] - row["trivial"]) / hard, 6) if hard else None)
    return row


def first_predictions(predictions, canonical):
    """{candidate id: prediction}: per candidate, the first non-unknown prediction over its ids in id order.
    predictions: {statement id: prediction}; canonical: {statement id: candidate id} (duplicates map to their twin)."""
    out = {}
    for sid in sorted(predictions, key=id_key):
        cid = canonical.get(sid)
        if cid is not None and out.get(cid, "unknown") == "unknown":
            out[cid] = predictions[sid]
    return out


def predictor(predictions, asked, verdicts, kinds):
    """Scores of one predictor. predictions: {candidate id: prediction}; asked: candidate ids it was asked about;
    verdicts: {candidate id: verdict}; kinds: {candidate id: kind}. Only measured candidates count. A trivial hit is
    an "edit" prediction on an edit statement that measured edit: every non-symmetry edit measures edit."""
    total, groups = _counts(), {}
    for cid in sorted(set(asked), key=id_key):
        verdict = verdicts.get(cid)
        if outcome(verdict) is None:
            continue
        group = groups.setdefault(kinds[cid], _counts())
        predict = predictions.get(cid, "unknown")
        result = judge(verdict, predict) if predict in PREDICTIONS else "n/a"
        trivial = result == "agree" and kinds[cid] == "edit" and predict == "edit"
        for row in (total, group):
            row["n_asked"] += 1
            if result in ("agree", "disagree"):
                row["n_predicted"] += 1
                row[result] += 1
                row["trivial"] += trivial
    _finish(total)
    total["by_kind"] = {k: _finish(groups[k]) for k in KINDS if k in groups}
    return total
