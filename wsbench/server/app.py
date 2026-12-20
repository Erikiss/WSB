"""HTTP entry points for the local WSBench application."""
import os
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from wsbench import __version__
from wsbench.arc.data import ArcError, arc_local, compiled_preview, list_tasks, task_detail
from wsbench.arc.render import tensor_view
from wsbench.assist.pipeline import AssistRequestError, assist
from wsbench.agent.sessions import AgentError, sessions as agent_sessions
from wsbench.agent.sessions import available as agent_sessions_available
from wsbench.assist.explore_tasks import tasks as explore_tasks
from wsbench.assist.tasks import tasks as assist_tasks
from wsbench.council import engine as council_engine, export as council_export
from wsbench.council.store import tasks as council_tasks
from wsbench.exec.jobs import JobError, jobs
from wsbench.lang.card import LANGUAGE_CARD
from wsbench.lang.hints import hints
from wsbench.lang.parser import parse
from wsbench.lang.printer import print_statement
from wsbench.lang.validate import validate
from wsbench.models.fetch import pythia_local
from ._catalog import OPS

app = FastAPI(title="WSBench", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
STATIC = Path(__file__).parent / "static"
EXAMPLES = Path(__file__).parents[1] / "examples"


class Script(BaseModel):
    script: str
    source: str = "editor"


def error(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


@app.exception_handler(AgentError)
@app.exception_handler(JobError)
@app.exception_handler(ArcError)
@app.exception_handler(AssistRequestError)
async def domain_error(request, exc):
    return error(getattr(exc, "status_code", 400), exc.code, str(exc))


@app.exception_handler(RequestValidationError)
async def bad_request(request, exc):
    return error(400, "E_BAD_REQUEST", "; ".join(e["msg"] for e in exc.errors()))


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return error(exc.status_code, "E_NOT_FOUND" if exc.status_code == 404 else "E_BAD_REQUEST", str(exc.detail))


@app.get("/api/health")
def health():
    llm = "mock" if os.getenv("WSB_LLM") == "mock" else "live" if os.getenv("OPENROUTER_API_KEY") else "no-key"
    from wsbench.assist import anthropic_api
    if llm == "no-key" and anthropic_api.available():
        llm = "live"
    return {"ok": True, "version": __version__, "llm": llm, "anthropic": anthropic_api.available(),
            "agent": agent_sessions_available(),
            "models_local": {"pythia-14m": pythia_local()}, "arc_local": arc_local()}


@app.get("/api/language")
def language():
    names = ("rotate_middle_layer", "antisymmetric_pair", "grokking_steerable", "arc_mirror")
    return {"card": LANGUAGE_CARD, "ops": OPS,
            "examples": [{"name": name + ".wsl", "script": (EXAMPLES / (name + ".wsl")).read_text("utf-8")}
                         for name in names]}


@app.get("/api/models")
def models():
    """The transformer targets with their geometry, for views that draw the model (the VR page)."""
    from wsbench.models.registry import SHAPES
    local = {"neox-tiny": True, "pythia-14m": pythia_local()}
    return [dict(name=name, local=local[name], **{k: SHAPES[name][k] for k in ("n_layers", "n_heads", "d", "d_mlp")})
            for name in local]


@app.post("/api/parse")
def check(payload: Script):
    statements, errors = parse(payload.script)
    return {"statements": [dict(line=s.line, label=s.display_label, claim=s.claim,
                                source=print_statement(s, with_label=False), family=s.family) for s in statements],
            "errors": sorted(errors + validate(statements), key=lambda e: (e["line"], e["col"])),
            "hints": hints(statements)}


@app.post("/api/run")
def run(payload: Script):
    source = payload.source if payload.source in ("editor", "arc", "vr") else "editor"
    return {"run_id": jobs.submit(payload.script, source=source)}


@app.get("/api/runs")
def recent_runs():
    return jobs.recent()


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    return jobs.snapshot(run_id)


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str):
    return jobs.cancel(run_id)


@app.get("/api/tensor")
def tensor(run_id: str, line: int, name: str, which: str, max_size: int = Query(256, alias="max"),
           view: str = "heatmap", r0: int | None = None, r1: int | None = None,
           c0: int | None = None, c1: int | None = None):
    before, after = jobs.tensors(run_id, line, name)
    return tensor_view(name, before, after, which, max_size, view, r0, r1, c0, c1)


@app.get("/api/arc/tasks")
def arc_tasks():
    return list_tasks()


@app.get("/api/arc/task/{task}")
def arc_task(task: str):
    return task_detail(task)


@app.get("/api/arc/compiled")
def arc_compiled(task: str, prim: str, size: str = "fixed", source: str = Query("all", alias="from"),
                 shape: str | None = None):
    return compiled_preview(task, prim, size, source, shape)


@app.post("/api/assist")
def assist_request(payload: dict):
    return assist(payload, _assist_submit)


def _assist_submit(script, predictions=None):
    return jobs.submit(script, predictions, source="assist")


@app.post("/api/assist/start")
def assist_start(payload: dict):
    return {"assist_id": assist_tasks.start(payload, _assist_submit)}


@app.get("/api/assist/latest")
def assist_latest():
    return {"assist": assist_tasks.latest()}


@app.get("/api/assist/{assist_id}")
def assist_status(assist_id: str):
    record = assist_tasks.get(assist_id)
    if record is None:
        return error(404, "E_NOT_FOUND", "unknown assist request")
    return record


class Answer(BaseModel):
    answer: str


def _explore_submit(script, predictions=None):
    return jobs.submit(script, predictions, source="explore")


@app.post("/api/explore/start")
def explore_start(payload: dict):
    return {"explore_id": explore_tasks.start(payload, _explore_submit, jobs.snapshot, jobs.cancel)}


@app.get("/api/explore/latest")
def explore_latest():
    return {"explore": explore_tasks.latest()}


@app.get("/api/explore/{explore_id}")
def explore_status(explore_id: str):
    record = explore_tasks.get(explore_id)
    if record is None:
        return error(404, "E_NOT_FOUND", "unknown explore request")
    return record


@app.post("/api/explore/{explore_id}/answer")
def explore_answer(explore_id: str, payload: Answer):
    outcome = explore_tasks.answer(explore_id, payload.answer)
    if outcome is None:
        return error(404, "E_NOT_FOUND", "unknown explore request")
    if outcome is False:
        return error(400, "E_BAD_REQUEST", "this explore request is not waiting for an answer")
    return {"ok": True}


@app.post("/api/explore/{explore_id}/cancel")
def explore_cancel(explore_id: str):
    if not explore_tasks.cancel(explore_id):
        return error(404, "E_NOT_FOUND", "unknown explore request")
    return {"ok": True}


def _council_submit(script, predictions=None):
    return jobs.submit(script, predictions, source="council")


@app.post("/api/council/start")
def council_start(payload: dict):
    return {"council_id": council_tasks.start(payload, _council_submit, jobs.snapshot, jobs.cancel)}


@app.get("/api/council")
def council_list(limit: int = Query(20, ge=1, le=200)):
    return {"councils": council_tasks.list(limit)}


@app.get("/api/council/config")
def council_config():
    return council_engine.config()


@app.get("/api/council/latest")
def council_latest():
    return {"council": council_tasks.latest()}


def _unknown_council():
    return error(404, "E_NOT_FOUND", "unknown council")


@app.get("/api/council/{council_id}")
def council_status(council_id: str):
    record = council_tasks.get(council_id)
    return _unknown_council() if record is None else record


@app.get("/api/council/{council_id}/rows")
def council_rows(council_id: str):
    record = council_tasks.get(council_id)
    return _unknown_council() if record is None else {"rows": council_export.rows(record)}


@app.get("/api/council/{council_id}/brief")
def council_brief(council_id: str, prose: bool = False):
    record = council_tasks.get(council_id)
    return _unknown_council() if record is None else {"text": council_export.brief(record, prose=prose)}


@app.post("/api/council/{council_id}/cancel")
def council_cancel(council_id: str):
    return {"ok": True} if council_tasks.cancel(council_id) else _unknown_council()


class AgentStart(BaseModel):
    text: str
    budget_usd: float = 2.0


class AgentMessage(BaseModel):
    text: str


@app.post("/api/agent/start")
def agent_start(payload: AgentStart):
    return {"agent_conv_id": agent_sessions.start(payload.text, payload.budget_usd, jobs)}


@app.get("/api/agent/latest")
def agent_latest():
    return {"agent": agent_sessions.latest()}


@app.get("/api/agent/{conv_id}")
def agent_status(conv_id: str):
    record = agent_sessions.get(conv_id)
    if record is None:
        return error(404, "E_NOT_FOUND", "unknown conversation")
    return record


@app.post("/api/agent/{conv_id}/message")
def agent_message(conv_id: str, payload: AgentMessage):
    return agent_sessions.message(conv_id, payload.text, jobs)


@app.post("/api/agent/{conv_id}/interrupt")
def agent_interrupt(conv_id: str):
    return agent_sessions.interrupt(conv_id)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/vr")
def vr():
    return FileResponse(STATIC / "vr.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
