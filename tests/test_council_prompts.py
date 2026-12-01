"""Wording and licence guard for the council: own prompt text only, no llm-council phrases, the cutoffmix rule.

The sent prompts of a whole council are checked in tests/test_council_engine.py (test_no_model_prose_...).
"""
import re
from pathlib import Path

import pytest

import wsbench
from wsbench.council import prompts
from wsbench.lang.card import LANGUAGE_CARD

LLM_COUNCIL = ("FINAL RANKING:", "Response A", "Chairman of an LLM Council", "Street Cred")
BANNED = re.compile(r"reason|think|scratchpad|chain of thought", re.IGNORECASE)
TAG = re.compile(r"</?[A-Za-z][^<>]*>")
PACKAGE = Path(wsbench.__file__).parent


@pytest.mark.parametrize("name", sorted(prompts.TEMPLATES))
def test_council_prompts_follow_the_wording_rule(name):
    template = prompts.TEMPLATES[name]
    assert "{LANGUAGE_CARD}" in template and "{MODEL}" in template
    filled = template.replace("{LANGUAGE_CARD}", LANGUAGE_CARD).replace("{MODEL}", "pythia-14m")
    for text in (template, filled):
        assert not BANNED.search(text), BANNED.findall(text)
        assert not TAG.search(text), TAG.findall(text)
        assert not any(phrase.lower() in text.lower() for phrase in LLM_COUNCIL)
    assert "{" not in filled.replace('{"', "").replace("{}", "")        # only literal JSON braces remain


def test_no_llm_council_text_in_the_sources():
    files = [*PACKAGE.glob("council/*.py"), PACKAGE / "assist" / "mock.py", PACKAGE / "assist" / "pipeline.py",
             PACKAGE / "server" / "app.py", PACKAGE / "cli.py", *PACKAGE.glob("server/static/*"),
             PACKAGE.parent / "NOTES.md"]
    assert len(files) > 10
    for path in files:
        text = path.read_text("utf-8")
        assert not any(phrase in text for phrase in LLM_COUNCIL), path
