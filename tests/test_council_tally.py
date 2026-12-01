"""Pure council functions: Borda, majority, dedup, rule selection, scoring by kind, seal, and the reply parsers.

No model calls, no files, no torch.
"""
import json

import pytest

from wsbench.assist.pipeline import _check
from wsbench.council import engine, tally
from wsbench.council.engine import parse_decision, parse_predictions, parse_review
from wsbench.lang.parser import parse

FENCE = "`" * 3


def block(value):
    return f"{FENCE}json\n{json.dumps(value)}\n{FENCE}"


def test_borda_normalises_positions_skips_single_rankings_and_breaks_ties_by_label():
    rows = tally.borda([["C", "A", "B"], ["A", "C"], ["B"]], ["A", "B", "C", "D"])
    assert rows == [
        {"label": "A", "score": 0.75, "rankings": 2},      # (0.5 + 1) / 2
        {"label": "C", "score": 0.5, "rankings": 2},       # (1 + 0) / 2
        {"label": "B", "score": 0.0, "rankings": 1},       # the k=1 ranking ["B"] carries no information
        {"label": "D", "score": None, "rankings": 0},      # never ranked: last
    ]
    tied = tally.borda([["B", "A"], ["A", "B"]], ["B", "A"])
    assert [row["label"] for row in tied] == ["A", "B"] and tied[0]["score"] == tied[1]["score"] == 0.5
    assert tally.borda([], ["A"]) == [{"label": "A", "score": None, "rankings": 0}]


def test_majority_is_a_plurality_of_known_predictions_and_a_tie_is_unknown():
    assert tally.majority(["edit", "edit", "exact"]) == "edit"
    assert tally.majority(["edit", "exact"]) == "unknown"
    assert tally.majority(["unknown", "unknown", "near"]) == "near"
    assert tally.majority(["unknown"]) == "unknown"
    assert tally.majority([]) == "unknown"
    assert tally.majority(["edit", "exact", "exact", "edit", "near"]) == "unknown"


def test_statement_tally_counts_keep_votes_and_keeps_own_predictions_out_of_the_majority():
    reviews = [{"reviewer": "B", "predictions": {"A1": "exact", "A2": "edit"}, "keep": {"A1": True, "A2": False}},
               {"reviewer": "C", "predictions": {"A1": "edit"}, "keep": {"A1": True}}]
    own = [{"member": "A", "predictions": {"A1": "exact", "A2": "edit"}}]
    rows = tally.statements(["A1", "A2", "A3"], reviews, own)
    assert rows["A1"] == dict(keep=2, reviews=2, keep_ratio=1.0, predictions={"B": "exact", "C": "edit"},
                              split={"edit": 1, "exact": 1}, majority="unknown", own={"A": "exact"})
    assert rows["A2"]["keep_ratio"] == 0.0 and rows["A2"]["majority"] == "edit"
    assert rows["A3"] == dict(keep=0, reviews=0, keep_ratio=None, predictions={}, split={}, majority="unknown", own={})


def test_duplicates_point_to_the_first_identical_statement():
    twins = tally.duplicates([("A1", "x"), ("A2", "y"), ("B1", "y"), ("B2", "x"), ("C1", "y")])
    assert twins == {"A1": None, "A2": None, "B1": "A2", "B2": "A1", "C1": "A2"}


def test_rule_selection_and_measure_order():
    rows = {"A1": {"keep_ratio": 1.0, "majority": "exact"}, "A2": {"keep_ratio": 0.4, "majority": "edit"},
            "B1": {"keep_ratio": 1.0, "majority": "edit"}, "B2": {"keep_ratio": None, "majority": "unknown"},
            "C1": {"keep_ratio": 0.5, "majority": "near"}}
    author = {sid: sid[0] for sid in rows}
    scores = {"A": 0.0, "B": 1.0, "C": None}
    rule = tally.rule_selection(list(rows), rows, scores, author)
    # support first, then the proposal score (B before A), then unreviewed statements; A2 (0.4) is left out
    assert rule == [{"id": "B1", "predict": "edit"}, {"id": "A1", "predict": "exact"},
                    {"id": "C1", "predict": "near"}, {"id": "B2", "predict": "unknown"}]
    assert len(tally.rule_selection([f"A{n}" for n in range(1, 12)],
                                    {f"A{n}": {"keep_ratio": None, "majority": "edit"} for n in range(1, 12)},
                                    {}, {f"A{n}": "A" for n in range(1, 12)})) == 8
    measured, rest = tally.measure_order(["C1"], list(rows), rows, scores, author, limit=3)
    assert measured == ["C1", "B1", "A1"] and rest == ["A2", "B2"]
    assert tally.id_key("A2") < tally.id_key("A10") < tally.id_key("B1")


def test_compare_records_every_difference_between_chair_and_rule():
    chair = [{"id": "A1", "predict": "edit"}, {"id": "B1", "predict": "exact"}, {"id": "C1", "predict": "edit"}]
    rule = [{"id": "B1", "predict": "exact"}, {"id": "A1", "predict": "exact"}, {"id": "A2", "predict": "edit"}]
    assert tally.compare(chair, rule) == {
        "same": False, "only_chair": ["C1"], "only_rule": ["A2"], "order_changed": True,
        "predictions_changed": [{"id": "A1", "chair": "edit", "rule": "exact"}]}
    assert tally.compare(rule, rule)["same"] is True


def test_by_author_counts_selections_for_every_author_of_a_statement():
    authors = {"A1": ["A", "B"], "A2": ["A"], "C1": ["C"]}
    assert tally.by_author({"A1", "C1"}, authors, ["A", "B", "C"]) == {
        "A": {"candidates": 2, "selected": 1}, "B": {"candidates": 1, "selected": 1},
        "C": {"candidates": 1, "selected": 1}}


def verdict(label, claim, status, measured):
    return dict(line=2, label=label, source="", model="neox-tiny", claim=claim, tol=None, status=status,
                measured=measured, metrics={}, hints=[], warnings=[], error=None, elapsed_ms=0, predicted=None,
                agree=None)


def test_scoring_by_kind_with_trivial_hits_and_unmeasured_statements():
    verdicts = {"A1": verdict("A1", "gauge", "CONFIRMED", "exact"), "A2": verdict("A2", "edit", "MEASURED", "edit"),
                "A3": verdict("A3", "gauge", "REFUTED", "edit"), "A4": verdict("A4", "solve", "REFUTED", None),
                "A5": verdict("A5", "approx", "ERROR", None), "A6": None}
    kinds = {"A1": "gauge", "A2": "edit", "A3": "gauge", "A4": "solve", "A5": "approx", "A6": "edit"}
    predictions = {"A1": "exact", "A2": "edit", "A3": "exact", "A4": "fail", "A5": "near", "A6": "edit"}
    stats = tally.predictor(predictions, list(kinds), verdicts, kinds)
    # A5 errored and A6 was not measured: neither counts; A4 is a solve statement that failed
    assert {k: stats[k] for k in ("n_asked", "n_predicted", "agree", "disagree", "trivial")} == dict(
        n_asked=4, n_predicted=4, agree=3, disagree=1, trivial=1)
    assert stats["hit_rate"] == 0.75 and stats["hit_rate_nontrivial"] == pytest.approx(2 / 3, abs=1e-6)
    assert stats["coverage"] == 1.0
    assert stats["by_kind"]["gauge"]["agree"] == 1 and stats["by_kind"]["gauge"]["disagree"] == 1
    assert stats["by_kind"]["edit"] == dict(n_asked=1, n_predicted=1, agree=1, disagree=0, trivial=1, hit_rate=1.0,
                                            coverage=1.0, hit_rate_nontrivial=None)
    assert stats["by_kind"]["solve"]["agree"] == 1 and "approx" not in stats["by_kind"]
    hedged = tally.predictor({"A1": "unknown", "A3": "edit"}, ["A1", "A2", "A3"], verdicts, kinds)
    assert hedged["n_asked"] == 3 and hedged["n_predicted"] == 1 and hedged["coverage"] == pytest.approx(1 / 3, abs=1e-6)
    empty = tally.predictor({}, [], verdicts, kinds)
    assert empty["hit_rate"] is None and empty["coverage"] is None and empty["by_kind"] == {}


def test_first_non_unknown_prediction_counts_and_duplicates_map_to_their_twin():
    canonical = {"A1": "A1", "B2": "A1", "B3": "A1", "C1": "C1"}
    assert tally.first_predictions({"B3": "edit", "B2": "unknown", "C1": "exact"}, canonical) == {
        "A1": "edit", "C1": "exact"}
    assert tally.first_predictions({"A1": "exact", "B2": "edit"}, canonical) == {"A1": "exact"}
    assert tally.outcome(verdict("x", "solve", "CONFIRMED", None)) == "pass"
    assert tally.outcome(verdict("x", "edit", "ERROR", None)) is None
    assert tally.judge(verdict("x", "gauge", "REFUTED", "edit"), "exact") == "disagree"
    assert tally.judge(verdict("x", "gauge", "REFUTED", "edit"), "unknown") == "n/a"


def test_seal_is_stable_and_covers_the_decision():
    record = {
        "proposals": [{"statements": [{"id": "A1", "source": "edit delete(L[0])", "duplicate_of": None},
                                      {"id": "A2", "source": "edit delete(L[1])", "duplicate_of": None}]}],
        "reviews": [{"reviewer": "B", "predictions": {"A1": "edit"}}],
        "own_predictions": [{"member": "A", "predictions": {"A2": "edit"}}],
        "tally": {"statements": {"A1": {"majority": "edit"}, "A2": {"majority": "unknown"}}},
        "decision": {"by": "chairman", "selected": [{"id": "A1", "predict": "edit", "source": "ignored"}]},
        "run": {"verdicts": ["not sealed"]},
    }
    payload = tally.seal_payload(record)
    assert payload == {"candidates": {"A1": "edit delete(L[0])", "A2": "edit delete(L[1])"},
                       "predictions": {"B": {"A1": "edit"}, "A": {"A2": "edit"}},
                       "majority": {"A1": "edit", "A2": "unknown"}, "decided_by": "chairman",
                       "selected": [{"id": "A1", "predict": "edit"}]}
    seal = tally.seal(payload)
    assert len(seal) == 64 and seal == tally.seal(json.loads(json.dumps(payload)))
    record["run"] = {"verdicts": ["measured later"]}
    assert tally.seal(tally.seal_payload(record)) == seal          # the measurement does not change the seal
    record["decision"]["selected"][0]["predict"] = "exact"
    assert tally.seal(tally.seal_payload(record)) != seal


def test_review_parse_is_tolerant():
    text = block({"statements": [
        {"id": "B1", "predict": "Exact", "keep": True}, {"id": "b2", "predict": "edit", "keep": "yes"},
        {"id": "B1", "predict": "edit", "keep": False}, {"id": "Z9", "predict": "edit", "keep": True},
        {"id": "C1", "predict": "maybe", "keep": False}, "not an object"],
        "ranking": ["Proposal C", "b"], "note": "x" * 3000})
    parsed, problems = parse_review(text, ["B1", "B2", "C1"], ["B", "C"])
    assert parsed["predictions"] == {"B1": "exact", "B2": "edit"}
    assert parsed["keep"] == {"B1": True, "C1": False}
    assert parsed["ranking"] == ["C", "B"] and len(parsed["note"]) == 2000
    assert len(problems) == 5 and all(p["code"] == "E_SYNTAX" for p in problems)
    for ranking in (["B"], ["B", "B"], ["B", "C", "D"], "B,C", [1, 2]):
        parsed, problems = parse_review(block({"statements": [], "ranking": ranking}), [], ["B", "C"])
        assert parsed["ranking"] is None
    for bad in ("no block here", f"{FENCE}json\n[1, 2]\n{FENCE}", f"{FENCE}json\n{{broken\n{FENCE}"):
        with pytest.raises(ValueError):
            parse_review(bad, ["B1"], ["B"])
    parsed, problems = parse_predictions(block({"statements": [{"id": "A1", "predict": "near"},
                                                                {"id": "A2", "predict": "big"}]}), ["A1", "A2"])
    assert parsed == {"predictions": {"A1": "near"}} and len(problems) == 1


def test_decision_parse_drops_unknown_and_repeated_ids_and_keeps_at_most_eight():
    candidates = {f"A{n}" for n in range(1, 11)} | {"B1"}
    rows = [{"id": "Z1", "predict": "edit"}, "B1", {"id": "a1", "predict": "EDIT"}, {"id": "A1", "predict": "near"},
            *({"id": f"A{n}", "predict": "guess"} for n in range(2, 10)), 7]
    parsed = parse_decision(block({"selected": rows, "decision": "  Measure it. ", "open": 5}), candidates)
    assert [row["id"] for row in parsed["selected"]] == ["B1", "A1", "A2", "A3", "A4", "A5", "A6", "A7"]
    assert parsed["selected"][0] == {"id": "B1", "predict": "unknown"}
    assert parsed["selected"][1] == {"id": "A1", "predict": "edit"}
    assert {row["why"] for row in parsed["skipped"]} == {"unknown id", "repeated", "more than 8", "not an object"}
    assert parsed["text"] == "Measure it." and parsed["open"] == ""
    nothing = parse_decision(block({"selected": [], "decision": "Nothing tests the idea.", "open": ""}), candidates)
    assert nothing["selected"] == [] and nothing["text"] == "Nothing tests the idea."
    for bad in (block({"selected": [{"id": "Z9"}]}), block({"selected": "A1"}), block({"decision": "x"}), "prose"):
        with pytest.raises(ValueError):
            parse_decision(bad, candidates)


def test_claims_and_random_draws_come_from_the_members_block():
    wsl = ("model pythia-14m\n# claim: a symmetry.\ngauge fold_ln(); rotate(resid, orth1)\n\n"
           "# claim: deleting costs loss.\n\nedit delete(L[1])\nedit swap(L[1], L[2])\n"
           "#   a plain comment\nedit scale(L[0].mlp, uniform(0.5, 2))")
    statements, errors = _check("neox-tiny", wsl)
    assert errors == []
    assert engine._claims(wsl, statements) == {0: "a symmetry.", 1: "deleting costs loss.", 3: "a plain comment"}
    assert [engine.random_draw(s) for s in statements] == [True, False, False, True]
    (vo,), _ = parse("model neox-tiny\ngauge vo(L[0].H[1], gl)")
    (perm,), _ = parse("model neox-tiny\ngauge permute(L[0].mlp, perm([1, 0, 2, 3]))")
    assert engine.random_draw(vo) and not engine.random_draw(perm)
