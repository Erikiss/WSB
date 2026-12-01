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

- Every script run is stored as a JSON file in `WSB_HOME/history/` (the 50 newest are kept): script, verdicts, status and source (`editor`, `arc` or `assist`). A running script is saved at most every two seconds and when it ends.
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

## LLM Council

Open the **Council** tab to submit a research question. You can also bring a completed Explore report into the tab, edit the question and then submit it. The Council collects independent answers, asks the members to rank the anonymized answers, and gives both stages to its chair for a final decision. WSBench shows the decision and lets you download the full deliberation as JSON.

A question you can try comes from the linked J-Lens study. “In grid-world reasoning traces, J-Lens loudness is the log probability mass assigned to direction tokens at an activation. How should we compare direction-probe accuracy on positions selected by J-Lens, Logit-Lens and random sampling? Specify a held-out test and a control for token position.” [J-Lens experiment](https://github.com/Erikiss/Model-Internals-Speak-Volumes-J-Lens-Loudness-Predicts-Decodability)

WSBench calls the HTTP API of [Erikiss/llm-council](https://github.com/Erikiss/llm-council). To use it locally, start the Council backend in a separate terminal with `uv` installed and `OPENROUTER_API_KEY` set in that terminal or the Council checkout's `.env` file.

```sh
git clone https://github.com/Erikiss/llm-council.git
cd llm-council
uv run --locked uvicorn backend.main:app --host 127.0.0.1 --port 8010
```

In the WSBench terminal, point the workbench at that service and start it.

```sh
WSB_COUNCIL_URL=http://127.0.0.1:8010 wsbench serve
```

An existing Council backend also works. Set `WSB_COUNCIL_URL` to its base URL. Council membership, the chair model and OpenRouter billing are configured in the Council backend. The Claude Managed Agent is available separately in the **Agent** tab. For an offline demonstration, start WSBench with `WSB_LLM=mock wsbench serve`.

### Reading a decision

1. Send `POST /api/council/start` with `{"text":"Which hypothesis should we test next, and why?"}`. The response contains a `council_id`.
2. Read `GET /api/council/{council_id}` until `status` is `done` or `error`. A successful record contains the chair's decision in `result.stage3.response` and the chair's model ID in `result.stage3.model`.
3. Use the same URL or the tab's JSON download for the full record. It contains the submitted text, the original model replies (`result.stage1`), peer reviews (`result.stage2`), anonymous label mapping and aggregate rankings (`result.metadata`). The IDs identify the WSBench record (`council_id`) and the upstream conversation (`conversation_id`).

WSBench keeps the records under `WSB_HOME/council_history/`. `GET /api/council/latest` returns the most recently started request. An interrupted request retains its ID and reports an error on restart. Submitting a new question starts a new deliberation.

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
