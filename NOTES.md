# WSBench Phase 1

## Running the workbench

From the source directory, install the CPU wheel and WSBench with Python 3.11 or newer.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4'
python -m pip install -e .
wsbench fetch all
wsbench serve
```

Open `http://127.0.0.1:8765/` on the same computer. The tiny model works on a fresh offline installation. The default data directory is `~/.cache/wsbench`. Set `WSB_HOME` to choose another directory.

```sh
wsbench check tests/data/tiny_battery.wsl
wsbench run tests/data/tiny_battery.wsl --json /tmp/tiny-verdicts.json
pytest -q
```

Set `WSB_LLM=mock` for the offline assist demonstration. A live session reads `OPENROUTER_API_KEY` from its environment. Run the optional acceptance suites with `pytest -m network`, `pytest -m slow`, and `pytest -m live`. To repeat the three live checks on GitHub, manually dispatch the **OpenRouter live tests** workflow with the `OPENROUTER_API_KEY` Actions repository secret configured.

## Implementation decisions

- The editor opens with a short runnable example for the bundled tiny model.
- The workbench displays implicit statement names as `line<N>` in the API and UI.
- Each synchronous progress callback receives a snapshot that remains valid as subsequent statements run.
- Numeric overflow produces a diagnostic for the affected statement so a run remains JSON-serializable.
- The two-column grid catalogue supplies the descriptions for the Language tab and leaves its arguments column empty.
- The executor retains changed tensors for the five most recently submitted scripts, counting queued and cancelled scripts.
- The assist uses OpenRouter's reported cost when available and the dossier prices for known models. A custom model without either source of pricing contributes zero to the estimate.
- Code Golf fixture subsets use the upstream Apache-2.0 licence in `tests/fixtures/golf_mini/LICENSE`.
- NeoX uses one torch thread for the tiny model and two for Pythia and restores the caller's thread count afterward.

## Run history

- Every script run is stored as a JSON file in `WSB_HOME/history/` (the 50 newest are kept): script, verdicts, status and source (`editor`, `arc`, `vr`, `assist`, `explore`, `council` or `agent`). A running script is saved at most every two seconds and when it ends.
- `GET /api/runs` lists the 20 newest runs. `GET /api/runs/{run_id}` also answers for runs of an earlier server process, and adds `script`, `source` and `created` to the response.
- After a page reload the Editor shows its most recent run again, including one that is still running, and the Assist tab shows its most recent measured script.
- A run that was in progress when the server stopped is shown as `cancelled`; its unfinished statements get `E_RUNTIME` with the message `interrupted: the server restarted before this statement finished`.
- The Assist tab starts a request with `POST /api/assist/start` and reads its state from `GET /api/assist/{assist_id}` once a second, so no HTTP request stays open while the models answer. Each request is stored in `WSB_HOME/assist_history/` with the model replies (the 20 newest are kept), and `GET /api/assist/latest` returns the newest one, which the tab shows again after a reload. `POST /api/assist` still answers synchronously.
- When the translator finds no testable claim, the Assist tab opens the translator's reply and reports `no testable statement`.
- Tensor views need the edited weights, which are kept in memory only. For a run of an earlier server process they answer 410 `E_EXPIRED`.

## Explore loop

- The Explore tab runs several assist rounds for one idea. A planner model (default: the translate model) writes one testable question per round, sees a digest of the measured verdicts (statements and numbers, no model prose) and writes the next question. A final call writes a short report in the language of the idea.
- The loop stops when the planner sets `done`, after the requested rounds (1–8, default 3), before a round that would probably exceed the budget (default $1, at most $5; the estimate is the most expensive round so far), or on cancel. The first round always runs, and the report call comes on top of the budget.
- The planner may ask the researcher at most two questions per loop. The loop then has status `waiting` until `POST /api/explore/{id}/answer` arrives.
- If the planner model fails or refuses, the critic model is tried for that call.
- Endpoints: `POST /api/explore/start`, `GET /api/explore/{id}`, `GET /api/explore/latest`, `POST /api/explore/{id}/answer`, `POST /api/explore/{id}/cancel`. State is stored in `WSB_HOME/explore_history/` (the 20 newest are kept) and restored after a reload. A loop that was running when the server stopped is reported as interrupted and does not resume.
- Live check on pythia-14m (two rounds, a German idea about interchangeable middle layers): 22 statements measured in 94 s for $0.35; the planner model accepted the measured results as input both times.

## Model providers

- With `ANTHROPIC_API_KEY` set, every model ID that starts with `anthropic/` is called through the Anthropic API with the official `anthropic` package: the Explore planner and report, and the Assist translator. The ID is mapped to the Anthropic form (`anthropic/claude-fable-5.2` → `claude-fable-5-2`). All other models, and Claude models when the key is missing, go through OpenRouter.
- The Anthropic call sends `output_config.effort = low`, no `thinking` and no sampling parameters, and opts into the server-side refusal fallback (`fallbacks="default"`, beta `server-side-fallback-2026-07-01`). When a fallback model answered, the reply carries `served_by` and the cost uses that model's price.
- Costs for Anthropic calls are computed from the token usage and a price table (Fable 5.2: $8 / $40 per 1M tokens); prompt caching is not used, so the estimate is an upper bound.
- `/api/health` reports `anthropic: true|false`, the header shows it as `Claude direct`, and each reply carries `provider`.
- Not verified live: this path was tested with a stand-in client only. No Anthropic key was available in the development environment.

## Research agent (Claude Platform)

- The Agent tab talks to a Claude Managed Agent (beta). Anthropic hosts the agent loop; WSBench executes the agent's tool calls locally, so every measurement is the same deterministic executor the Editor uses. This is the high-agency layer: the agent decides what to test, writes WSL itself and converses over several turns. The Explore tab is the fixed loop in between, and the Editor is fully manual.
- Agent definition (`wsbench/agent/spec.py`): model `claude-fable-5-2` at effort `medium`, a system prompt with the language card, and four custom tools: `wsl_check`, `wsl_run`, `arc_tasks`, `arc_task`. No sandbox tools and no web access.
- The environment and the agent are created once and their IDs are stored in `WSB_HOME/agent.json`; the agent is updated in place when the definition changes. Each conversation is one session with a hard budget (default $2, at most $20), set as a session budget in cents.
- A turn opens the event stream before it sends the message, answers `agent.custom_tool_use` events with `user.custom_tool_result`, ends on an idle event whose stop reason is not `requires_action`, and after a dropped stream reads the missed events from the event list. Stop sends `user.interrupt` and cancels a running script.
- Transcripts are stored in `WSB_HOME/agent_history/` and shown again after a reload. After a server restart a conversation is shown as `closed`: the session still exists on the Claude Platform, but this server cannot continue it.
- A fifth tool, `arxiv_paper`, lets the agent read a paper from arXiv: part 0 gives title, authors, abstract and section headings, parts 1..n give the full text from arXiv's HTML version in pieces of 15,000 characters. The server contacts only arXiv, only for a well-formed arXiv identifier, and caches the text in `WSB_HOME/papers/`. Papers without an HTML version yield the abstract only.
- `lesswrong_post` reads a LessWrong or Alignment Forum post through the forum's GraphQL API (cached in `WSB_HOME/posts/`). `github_repo` clones a public repository once (shallow, into `WSB_HOME/repos/`) and then lists folders, reads files in parts and searches text. Repository code is only read, never executed or imported; paths outside the checkout and the `.git` folder are refused. These three tools are the agent's only access to outside material.
- First real run (2026-11-25, from the owner's Codespace): one turn with `wsl_check` and `wsl_run`, 52 s, $0.19 list cost.
- A conversation survives the server. The session lives on the Claude Platform, so after a server restart or a failed turn the next message first re-attaches: it reads the session's whole event history (all pages), shows what the agent said meanwhile, and settles tool calls nobody answered (a new message is refused while a call is pending). Only a terminated session or a spent budget ends a conversation.
- A tool result counts as delivered only after the platform accepted it. If sending fails, the stored result is sent again after the reconnect, and the tool is not run twice. Sending retries connection errors and overload (408, 409, 429, 5xx) with a growing pause. `retries_exhausted` and `refusal` end the turn but keep the session usable; a refusal shows its category.
- Stop sends `user.interrupt`. If a tool is running at that moment, its result is sent when it finishes and the agent is interrupted again; a result that the platform refuses because the interrupt closed the call is dropped.
- The IDs of the environment and the agent are stored in `WSB_HOME/agent.json` together with a fingerprint of the API key. Another key means another workspace, so the IDs are ignored. They are written after each create, an existing resource of the same name is reused before a new one is created, and a deleted or archived resource is replaced once. Mock mode never touches this file.
- The link to the session in the Claude Console uses the workspace named in `WSB_ANTHROPIC_WORKSPACE` (default `default`).
- With `WSB_LLM=mock` a scripted stand-in platform answers, for offline use.
- Not verified live: no Anthropic key was available in the development environment. Tested with stand-in platforms only (event handling, tool execution, budget, errors, storage) and in Chromium in mock mode.

## Council

- The Council tab, between Explore and Agent, convenes 2–5 member models on one idea, so that the choice of what to measure is not made by one model alone. It follows the council pattern: independent proposals, anonymous peer review and a chairman. WSBench then measures, and the machine decides every status. The same engine runs from `wsbench council run`. The code is in `wsbench/council/` (engine, tally, store, export, prompts).
- Between models only canonical WSL statements, ids, labels and numbers travel. Review notes, `# claim:` lines and the chairman's texts stay in the record for the researcher and never reach another model. Every model call goes through `openrouter.chat`. Every member call is contained: any exception becomes a failed reply, that is a missing proposal or vote, and the council goes on.

### Stages

- Propose, in parallel: each member makes exactly the Assist translate call (the unchanged translator prompt, one repair turn) from the idea alone. Its first 8 valid statements are kept, printed canonically; the `# claim:` line before each statement and the raw reply stay in the record. Identical statements become one candidate, and later copies carry `duplicate_of`. Without any candidate the council ends as `done` with `stopped: "no testable statement"` and calls no other model.
- Labels: the members are shuffled with the council id and labelled A to E. H and L are reserved WSL labels, so a council has at most five members. Statement ids such as `A1` are the verdict labels. The key `labels` (label → model ID) is for the researcher; the models never see names.
- Review, in parallel: each full member gets the idea and the other members' candidates as `Proposal B:` blocks of `B1: <statement>` lines, in an order shuffled for that reviewer. It never sees its own statements, nor an identical statement that it also proposed. It sees no names, no prose and no other predictions. It answers in one JSON block: per statement a prediction (exact, near, edit, pass, fail or unknown) and a keep vote, then a ranking of the proposals and a note. The parse is tolerant and has no repair turn; a reply without a usable block is a missing vote.
- Light members do not review: in a separate call they predict their own statements only (`own_predictions`, `own: true`).
- Tally, by code (`tally.py`):
  - A proposal's score is the mean normalised Borda position `(k-1-pos)/(k-1)` over the valid rankings; rankings of a single proposal are skipped, and ties are broken by label.
  - A statement's support is its keep votes divided by the reviews that voted on it.
  - The majority is the plurality of the reviewers' non-unknown predictions, and a tie gives unknown. Reviewers never predict their own statements, and the light members' own predictions are shown but never counted.
- Decide: the chairman gets the idea, every candidate as `A1: <statement> | keep 2/2 | edit 1, exact 1`, and the proposal scores. It selects at most 8 candidates with a prediction each, and writes a decision and an open question in the idea's language for the researcher. An empty selection is a deliberate no-decision, and the pool is still measured. Entries of its reply that were dropped (unknown id, repeated, more than 8) are listed in `decision.skipped`.
- Rule fallback: if the chairman fails, refuses or answers unusably, or if the budget stops it, a free rule decides (`decision.by: "rule"`, with `why_rule`). It takes the candidates that at least half of their reviewers kept, or that nobody reviewed, orders them by keep ratio, proposal score and id, keeps at most 8, and gives each the majority prediction.
- `decision.chair_vs_rule` records every difference between the chairman's selection and the rule's. `decision.by_author` counts the selected candidates per proposing member, as a check on self-preference, because the default chairman is also a member.
- Seal: before the measurement, `seal` is the sha256 of the canonical JSON of the candidates, every member's predictions, the majority and the decision. `wsbench.council.export.seal_ok(record)` recomputes it. There is no wall-clock check.
- Measure (unless "Decide only"): the whole deduplicated pool is measured as one script on the shared job queue, with source `council`:
  - Order: the selected statements first, then the rest by support, score and id; at most 16 statements, and the rest are listed in `run.not_measured`.
  - Script: `model <target>`, then `A1: <statement>` lines.
  - Predicted is the chairman's prediction for a selected statement, otherwise the majority.
  - The record keeps the exact script and the full 15-field verdicts, because run files are pruned after 50 runs and random draws are seeded by line number.
- Conclude: the chairman gets the idea, the selection with its predictions, and a digest of the measured verdicts (statements, statuses and numbers; no model prose). It writes a short interpretation, `conclusion.text` with `kind: "interpretation"`, which cannot change a status.
  - This step runs only when it is requested, something was measured and the budget allows.
  - `conclusion.table_text`, one line per measured statement, is always written by code, also after a cancel during the measurement (with `skipped: "cancelled"`).

### Defaults, limits and the light rule

- Defaults (`GET /api/council/config`, which the tab reads):
  - members: the three Assist models (`anthropic/claude-fable-5.2`, `openai/gpt-6.2-sol`, `google/gemini-4-neon`);
  - light: every member equal to `anthropic/claude-fable-5.2`;
  - chairman: `openai/gpt-6.2-sol`, which is also a member by default;
  - budget $1, measurement and conclusion on.
- Limits: 2–5 unique members, an idea of at most 32,000 characters that can be written as UTF-8 (a lone surrogate gets HTTP 400, and the CLI refuses an idea that is not UTF-8), a budget above $0 and at most $5, 8 statements per proposal, 8 selected, 16 measured. The tab offers pythia-14m and neox-tiny; the API and the CLI also take the grid targets `grid:task001` to `grid:task400`. In live mode at least two members must be callable (an `anthropic/` ID with `ANTHROPIC_API_KEY`, or any ID with `OPENROUTER_API_KEY`), otherwise the request gets HTTP 400.
- Light rule: the dossier rule says Fable's input filter can refuse prompts that contain another model's output, so by default the Fable member is light. It proposes from the idea alone, predicts only its own statements, never reviews, and never sees another member's statements. A light member as chairman, and a Fable chairman who is not a member, gets HTTP 400 unless `allow_light_chair` is true. In the tab that is the tick "Let this light member chair"; in the CLI it is `--allow-light-chair`. A refusal is an ordinary failed call: a missing vote, or the rule decides.
- The tab shows the existing warning "Fable may refuse prompts that contain other models' output.", with the reason, in three cases: Fable is made a full member, Fable chairs, or the idea carries Explore text (see "Bring to Council"). The warning shows in the form before the start, and again on the record of such a council.

### Budget and cancel

- Before each paid stage (review, decide, conclude) the guard computes: spent + calls in the next stage × the most expensive call so far. If that would exceed the budget, the remaining paid stages are skipped (`stopped: "budget"`), the rule decides if the chairman has not, and the free measurement still runs. `stopped` is also `budget` when only the conclusion was skipped.
- The first stage always runs, repair turns included, and can overshoot. In a test with calls priced at $0.40 and a budget of $0.05, the proposals spent $1.60: three members and one repair turn.
- In live mode, a call that reports a cost of 0 is re-priced from its token counts with the price tables, and flagged `cost_estimated`:
  - without token counts, the tokens are estimated at 4 characters per token;
  - an unknown model is priced at $10 / $50 per 1M tokens;
  - a failed call that reported no usage stays at $0.
- The guard is a heuristic, like Explore's. With the default members a council makes about 8 calls; the estimate is $0.15–0.25, which was not measured live.
- Cancel is checked between stages and during the measurement, where it cancels the running script. A model call in flight is not interrupted: it can block for up to 180 s, and the Anthropic client retries. An accepted cancel always ends `cancelled`, also when it arrives during the chairman's conclusion (whose text is kept) or during proposals that yield nothing testable. While it is pending, `GET /api/council/{id}` adds `cancel_requested: true` to the running record (never stored), so the tab shows "cancelling…" until the record reaches `cancelled`, also after a reload. Cancelling a finished council answers `{ok: true}`.

### Record, endpoints and command line

- One JSON file per council: `WSB_HOME/council/council-<council_id>.json` (32 hex characters), with schema key `wsbench.council/1`.
  - The files are never pruned.
  - Only the council's own thread writes the file, atomically (tmp + `os.replace`), after every change.
  - A measured mock council is about 43 KB; a decide-only one is about 15 KB.
  - `stage` is `finished` only for a done council; a cancelled or failed one keeps the stage where it stopped.
- The record contains:
  - the validated request with defaults filled in, `labels` and `light`;
  - the proposals, reviews and own predictions with their raw replies and parse problems;
  - `tally`, `decision`, `seal`, `run` (script, predictions, verdicts, `not_measured`), `scores` and `conclusion`;
  - `calls` (stage, member, model, provider, `served_by`, cost, tokens, seconds), `cost_usd` and `cost_estimated`;
  - `provenance`: WSBench version, mock or live, sha256 of the language card and of every prompt, the git commit (read once per process; a dirty tree is not recorded), the torch version and the Pythia revision.
- A record that is still `running` when it is loaded has lost its process. It is reported as `status: error` with `E_RUNTIME interrupted: the server restarted`, and everything it saved, such as the decision and the seal, is kept. The file itself is not rewritten. The server also reports a council that a CLI process is still running this way, until that process has finished it.
- A failed write sets `storage_error` on the in-memory record. The API, the list and the tab show it, and the tab suggests downloading the record. At most 20 councils are kept in memory, and the others are read from disk; councils that are running or have a storage error are never evicted.
- `latest` and `list` do not parse every stored file: they keep an index in memory, list the folder, and parse a stored file once per modification.
- Endpoints, mirroring Explore:
  - `POST /api/council/start`
  - `GET /api/council?limit=20` (1–200, otherwise 400)
  - `GET /api/council/config`
  - `GET /api/council/latest`
  - `GET /api/council/{id}`, `/{id}/rows` and `/{id}/brief` (`?prose=1` adds the chairman's texts)
  - `POST /api/council/{id}/cancel`
  - Unknown or malformed ids get 404 `E_NOT_FOUND`. Council runs appear in `/api/runs` with source `council`; `/api/run` and `/api/health` are unchanged.
- CLI, without the web server: a decide-only run imports neither fastapi nor torch.
  - `wsbench council run IDEA.txt|- --model pythia-14m [--members a,b,c] [--light x] [--chairman X] [--allow-light-chair] [--budget 1.0] [--no-execute] [--no-conclude] [--json OUT|-]` runs in the foreground with the same store. It prints the id, the decision, one line per verdict and the scores. Ctrl-C cancels, and a second Ctrl-C quits at once: the member calls run on daemon threads, so neither this nor stopping the server waits for calls in flight, whose cost is then not recorded. Exit codes: 0 when done; 1 on an error, a cancel, a storage error or a bad request; 130 after a second Ctrl-C.
  - `wsbench council list [--limit 20]`
  - `wsbench council show ID|latest [--json OUT|-] [--brief [--prose]] [--rows]`
  - `wsbench council export --all|ID... [--rows] [--out FILE]`, which writes NDJSON with one record or row per line.

### The tab

- The members field takes comma-separated model IDs. The light field lists members only; leave it empty for no light member.
- "Convene & measure" runs the whole council; "Decide only" stops after the decision.
- The output is redrawn from the record when its revision changes, one section at a time: proposals, the anonymous review, the decision, the measurement, the scores, the conclusion, and the calls with provenance.
  - Proposals are shown with label, model and provider for the researcher.
  - The measurement uses the verdict table with Predicted and Agree, and a click opens the tensor views as in the editor.
- The latest council is restored after a reload, and polling stops at a terminal status.
- "Download record (JSON)" and "Download rows (JSON)" save `/api/council/{id}` and `/api/council/{id}/rows`. "Open selection in editor" turns the selected statements into a script.
- "Prepare agent message" puts the brief into the Agent tab's message box and switches to that tab. It never sends. A note says whether Send continues the open agent conversation or starts a new one, because Send continues the open conversation when there is one.
- On a finished Explore run, "Bring to Council" fills the council idea with the Explore idea, the report and a compact digest of the measured rounds, capped at 32,000 characters, for the researcher to edit. Nothing starts by itself. The report and the round questions are model-written, and every member receives the idea, so the Fable warning appears while that text is in the idea.
- Below 510 px the tab bar hides its icons and may wrap, so that seven tabs fit.

### Export for later processing

- The record file is the primary output, and its keys are stable (`wsbench.council/1`).
- `rows(record)` gives one flat row per proposed statement. Duplicates are included and share their twin's review and outcome. The columns are:
  - council_id, created, idea (first 200 characters), model, id, author label and model, claim, statement, kind, random_draw, duplicate_of;
  - keep, reviews, majority, selected, rule_selected, chair_selected, chair_predict, council_predict;
  - predictions_by_member, keyed by member model ID so that rows aggregate across councils;
  - measured, status, measured_class, dloss, rel, control_ratio, passed, total, error, agree, agree_chair, decided_by, seal.
  - chair_selected, chair_predict and agree_chair refer to the chairman only; they are False or None when the rule decided.
  - measured is true only for a verdict with an outcome (CONFIRMED, REFUTED or MEASURED). An ERROR row, such as missing weights or a line cancelled before it ran, keeps its status and error with measured false. `scores.n_measured`, `scores.by_kind[kind].measured` and the list summary count the same way.
  - Ways to get the rows: `GET /api/council/{id}/rows`, `show --rows`, `export --rows`.
- `brief(record)` is deterministic plain text for the Claude agent: the idea, the decision (ids, statements, predictions), the measured results as digest rows, the scores, and what remains open. What remains open is computed: disagreements with the prediction, statements without a majority, errors, single-draw statements and unmeasured candidates. It contains no model prose unless `prose=1` or `--prose` is given.
- Random draws: statements that use orth, orth1, gl, randperm or uniform(...) are flagged `random_draw`. Their numbers come from a single draw and are indicative only. The random control behind every edit's `control_ratio` is also a single draw and is not flagged. Nothing in the council uses `control_ratio`, but later processing must guard its sign.

### Scores

- Scores are kept for each member, for the chairman and for the reviewer majority. Per measured candidate the first non-unknown prediction counts. Agreement follows `exec.verdict.agreement`: exact, near or edit for gauge, reparam, approx and edit statements, and pass or fail for solve. An unknown prediction is not applicable.
- Each scored predictor reports n_asked, n_predicted, agree, disagree, hit_rate and coverage. Coverage is n_predicted divided by the measured candidates the predictor was asked about:
  - for a reviewer, the shown candidates;
  - for a light member, its own;
  - for the chairman, its selection;
  - for the majority, all candidates.
- Scores are split by statement kind (gauge, reparam, approx, edit, solve, other). An edit prediction on an edit statement that measured edit is a trivial hit, because every non-symmetry edit measures edit. Hit rates are given with and without trivial hits.
- Each member has `own` predictions (a light member's own statements) and `others` predictions (the other members' statements).
- A reply answered by Anthropic's server-side fallback model (`served_by` set) is not scored for the member, or for the chairman, and is listed in `scores.substituted`. Duplicates share their twin's outcome.
- One council rests on a handful of statements, so its rates are anecdotes. Calibration across councils is deferred.

### Attribution

- The council pattern follows karpathy/llm-council, which is published without a licence. Only the pattern is reimplemented: no code and no prompt text were copied, and a test keeps that project's distinctive phrases out of WSBench's sources. The Language tab carries the credits line.
- Draft PR #11, which called an external council service, was an idea source for the Explore hand-off and the JSON download only. WSBench does not depend on any council service.

### Verified offline, not verified live

- Offline tests: 72 council tests, mock only, with both API keys removed. The full suite passed 197 tests, 9 deselected. The tests cover:
  - validation and the light-chair rule;
  - the lifecycle through the API with and without a measurement;
  - labels and shuffles;
  - the prompts of light members, and that no model prose reaches another model;
  - contained failures, a failing chairman and the budget stop;
  - cancel, restart and storage errors;
  - dedup, Borda, majority, scoring and the seal;
  - rows, brief, NDJSON and the CLI;
  - `assist()` unchanged after the translate step was extracted, and `/api/health` unchanged;
  - the prompt wording and licence guard;
  - the tab's static contract: tab order, element ids, endpoints, the warning and the credits line.
- A mock council with the default members on neox-tiny: 8 proposed statements, 7 candidates, 9 calls including one repair turn, and all 7 statements measured in about 1.8 s.
- Checked in Chromium (Playwright) against a mock-mode server with no API keys:
  - restore after a reload, the three warning cases and the light-chair tick;
  - a server 400 shown in the form;
  - "Decide only" and "Open selection in editor";
  - a full council with every section and a verdict detail with tensor views;
  - both downloads;
  - "Prepare agent message": it filled the box and sent nothing;
  - cancel: "cancelling…", then `cancelled` during the measurement, and "cancelling…" kept across a reload;
  - "Bring to Council" from a mock Explore run;
  - the credits line;
  - crafted records: a failing chairman with a missing review and a fallback substitution, a budget stop, nothing testable, an interrupted record, and a light chairman with no decision and a storage error;
  - no horizontal scrolling at 390 px and 320 px, and no JavaScript errors.
- Not verified live: no paid call was made. It is unknown whether real models keep the review, prediction and decision JSON contracts, how often they refuse (Fable in particular, when it is made a full member or the chairman), and what a council really costs and how long it takes. `tests/test_council_live.py` runs one decide-only council on pythia-14m. It is deselected by default and is ready for a manual run with the owner's approval.
- Deferred:
  - the Explore planner or the Assist translator replaced by a council;
  - an agent tool `council_decision` (it changes the hosted agent's definition);
  - replicates over seeds;
  - model judges for statuses;
  - the solo-arm synergy bench (DESIGN_weightspace §4.8);
  - calibration across councils;
  - an external llm-council service mode.

## Acceptance measurements

- The pinned Pythia download matched all three SHA-256 values. The 76-tensor model yielded 149 probe tokens, loss 4.3176623 and maximum absolute logit 25.84748.
- All 28 Pythia statements passed the specified numeric and verdict checks in 13.32 s with training paused. Running independent training and browser experiments concurrently increased the time to 55.99 s.
- The tiny battery reproduced all 19 statuses and classes, including the 7.1558e-6 relative logit change and the −0.3300 layer-interpolation loss delta.

### Modular-addition experiment

The four-thread CPU run used the unmodified float32 trainer. The validation process used passive OpenMP waits and allocator reuse. The table records the first evaluation that reached each threshold.

| Run | Train ≥99% | Test ≥50% | Test ≥90% | Test ≥99% | Wall seconds |
|---|---:|---:|---:|---:|---:|
| A, seed 0 | 150 | 500 | 1,250 | 1,450 | 173.08 |
| F, seed 0 with Grokfast | 200 | 200 | 1,000 | 1,200 | 145.15 |
| B, seed 1 | 150 | 250 | 650 | 850 | 142.75 |
| S, seed 0 with intervention | 150 | 250 | 750 | 850 | 129.15 |

- Grokfast used 20% fewer steps to reach 90% test accuracy. The observed speed-up was 1,250 / 1,000 = 1.25×.
- On P1, test accuracy was 0.4895 at t=0 and 1.0000 at t=1. Training accuracy dipped to 0.7851 at t=0.25.
- Transplanting A's direction into B on P2 gave test accuracy 0.01743 at t=1. C1 measured a cosine of −0.001801 between the two seeds' directions.
- The HTTP cancellation check observed a running train statement through two evaluations, stopped it within two seconds, and verified that it wrote no run.
- Each run stores effective training arguments in `run.json` and publishes its completed checkpoint set by directory rename.
- The complete D.3 script passed all numerical acceptance checks in 593.13 seconds.

### ARC and Code Golf

- The pinned archive supplied 400 task files, 400 raw solutions and 400 submitted solutions.
- All seven single-primitive tasks matched the Appendix F counts for primitive, fixed and gated execution.
- The sequential 400-task Code Golf test confirmed 397/400 in 652.45 seconds. Tasks 157, 205 and 286 returned `error: timeout` at the 60-second limit.
- Some ARC-GEN inputs exceed the compiler's 30×30 canvas. The task browser and primitive and golf evaluators preserve those inputs. Compiled evaluation records an out-of-canvas input as a failed example.

### Browser checklist

| Check | Observed in Chromium |
|---|---|
| Load and run the four examples | D.1, D.2 and D.4 completed. D.3 produced live charts and was cancelled for the UI check. The slow suite runs the full D.3 experiment separately. |
| Inspect R11 | Opened the three heatmaps and switched the selected 16×16 block to three ARC decile grids. |
| Insert a block edit | Inserted a rotation at the editor cursor and obtained a MEASURED verdict. |
| Open task150 and compare networks | Golf passed 266/266. The fixed mirror network passed 39/266. The gated network passed 266/266 and offered seven input shapes. |
| Open task087 in the editor | The selected ARC program opened with its task directive and solve statement. |
| Inspect training and path charts | The D.3 accuracy and log-loss SVGs rendered. Verified a three-point path chart, then the full D.3 P1 chart on the measured A@200 and A@2000 checkpoints. |
| Use Assist | Verified the missing-key response and the mock repair, raw replies, five predicted/measured rows, and combined-script editor action. |
| Narrow display | At 390 px the document fit the viewport. No JavaScript errors occurred during these flows. |

### Assist and final checks

- The mocked three-role pipeline returned all five expected labels, verdicts and agreement values. Its syntax-repair case made one repair call.
- On 2026-11-25, all three default models returned a live completion through OpenRouter in 35.90 seconds. The test reported USD 0.046960 for `anthropic/claude-fable-5.2`, USD 0.000000 for `openai/gpt-6.2-sol` and USD 0.024789 for `google/gemini-4-neon`, totaling USD 0.071749. [GitHub Actions run](https://github.com/Erikiss/WSB/actions/runs/45612629646)
- The complete offline suite passed 97 tests. The three Appendix A–C kernel files matched the supplied source byte for byte. A wheel installation check loaded the CLI, bundled WSL examples and static application.
- The Cloud preview on port 3000 uses mock Assist. The verified modular-addition checkpoints are available in this Cloud computer's default cache; the source archive can regenerate them by running the D.3 example.

## 3D / VR view

- `/vr` (linked in the header as "3D / VR view") shows a transformer target as a tower: one slab per layer with its heads and its MLP, the residual stream as a column, embed and unembed as blocks. It works with a mouse, with touch and in WebXR (Meta Quest: controllers or hand pinch). The code is `wsbench/server/static/vr.html` and `vr.js`.
- Every drag adds one op to a single WSL statement, and the statement is measured after each gesture with `POST /api/run` (source `vr`), so the Editor's executor decides every status:
  - a layer onto another layer: `swap(L[i], L[j])`; a layer into the bin: `delete(L[i])`;
  - a head onto a head of the same layer: `permute(L[i].heads, perm([...]))`;
  - a tool chip onto the stream: `fold_ln()`, `center_writers()`, `ln_to_rms()`, `rotate(resid, orth1)`, `rotate(resid, orth)`, `scale(resid, 2)`; "rotate (any R)" onto one layer: `rotate(resid, orth, layers=[i], embed=false, unembed=false)`;
  - a chip onto an MLP: `permute`, `rotate` or `scale(…, uniform(0.5, 2))`; onto a head: `vo(…, gl)` or `qk(…, gl, dims=pass)`.
- Indices are positions in the current arrangement: after a swap, `L[1]` is the layer that now sits in slot 1, and `H[h]` is the head that now sits at place h. The tower stays in the edited arrangement; Undo drops the last op, Reset all.
- The claim is chosen automatically: `edit` if any op is a swap, a delete or a one-layer rotation; `reparam` if all ops are `fold_ln`, `center_writers` or `ln_to_rms`; otherwise `gauge`. The "claim" button overrides it (`gauge`, `reparam`, `approx(0.05)`, `edit`).
- After a measurement the parts whose tensors changed glow in the status colour, the left panel shows the verdict and its numbers, and the small panel shows `after − before` of the most changed weight matrix (`/api/tensor`, at most 64 × 64 cells).
- `GET /api/models` returns the geometry of neox-tiny and pythia-14m and whether each is available locally.
- three.js r187 (MIT) is vendored as one minified file as `static/three.min.js` (licence beside it), built with `esbuild --bundle --format=esm --minify` from `three/build/three.module.js`. The page loads nothing from another host.
- On a Quest: WebXR needs HTTPS or localhost. Either open the Codespace address (`https://<name>-8765.app.github.dev/vr`) in the Meta Quest Browser and sign in to GitHub there, or connect the headset by USB and run `adb reverse tcp:8765 tcp:8765`, then open `http://localhost:8765/vr`. "Enter passthrough" appears when the browser offers `immersive-ar`.
- Not verified on a headset: no Quest was available in the development environment. Checked in headless Chromium on neox-tiny and pythia-14m: mouse drags for every gesture kind, Undo and Reset, and the ray-based grab that the controllers share with the mouse. Session start, controller poses and hand pinch are untested.
- `registry.py` compiles the tokenizer when `tokenizers` 1.0 is installed, where only the compiled tokenizer encodes; with 1.0 pythia-14m failed with `E_RUNTIME` before. The base loss is unchanged (4.3177).
