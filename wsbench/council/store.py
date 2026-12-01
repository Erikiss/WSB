"""Background councils and their records: WSB_HOME/council/council-<council_id>.json, one file per council.

Records are never pruned. Only the council's own thread writes its record (atomically, tmp + os.replace); HTTP
handlers and the CLI only read. A record that a process left 'running' is reported as an interrupted error when it
is loaded; the file itself is not changed.
"""
import json
import os
import re
import threading
import time
from collections import Counter
from copy import deepcopy
from threading import Event, Lock, Thread
from uuid import uuid4

from wsbench.paths import home

from . import tally
from .engine import council, new_record, parameters

COUNCIL_ID = re.compile(r"[0-9a-f]{32}")
FILE_NAME = re.compile(r"council-([0-9a-f]{32})\.json")
INTERRUPTED = "interrupted: the server restarted"
KEEP_IN_MEMORY = 20            # finished councils kept in memory; running ones always are


def folder():
    return home() / "council"


def path(council_id):
    return folder() / f"council-{council_id}.json"


def save(record):
    """Write one record atomically. Returns None, or the reason the write failed."""
    tmp = None
    try:
        target = folder()
        target.mkdir(parents=True, exist_ok=True)
        tmp = target / f".council-{record['council_id']}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(record), "utf-8")       # ASCII escapes: a lone surrogate in a reply is stored too
        os.replace(tmp, path(record["council_id"]))
        return None
    except (OSError, TypeError, ValueError) as exc:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return f"{type(exc).__name__}: {exc}"


def load(council_id):
    """A stored record, or None for an unknown or malformed id. A record still 'running' was written by a process
    that no longer runs it: it is returned as an interrupted error, with everything it saved."""
    if not isinstance(council_id, str) or not COUNCIL_ID.fullmatch(council_id):
        return None
    try:
        record = json.loads(path(council_id).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("council_id") != council_id:
        return None
    if record.get("status") == "running":
        record.update(status="error", error={"code": "E_RUNTIME", "message": INTERRUPTED})
    return record


def stored():
    """[(council_id, mtime_ns)] of the stored records, from one directory listing (no file is parsed)."""
    out = []
    try:
        with os.scandir(folder()) as entries:
            for entry in entries:
                match = FILE_NAME.fullmatch(entry.name)
                if match:
                    try:
                        out.append((match.group(1), entry.stat().st_mtime_ns))
                    except OSError:
                        pass
    except OSError:
        pass
    return out


def records():
    """Every stored record, oldest first. Parses every file: for exports, not for polling."""
    loaded = [record for record in (load(council_id) for council_id, _ in stored()) if record is not None]
    return sorted(loaded, key=lambda r: (r.get("created") or 0, r["council_id"]))


def summary(record):
    """The list view of one record."""
    request, decision, run = record.get("request") or {}, record.get("decision") or {}, record.get("run") or {}
    verdicts = run.get("verdicts") or []
    return dict(council_id=record.get("council_id"), created=record.get("created"), finished=record.get("finished"),
                status=record.get("status"), stage=record.get("stage"), stopped=record.get("stopped"),
                model=request.get("model"), idea=(request.get("text") or "")[:200], members=request.get("members"),
                chairman=request.get("chairman"), decided_by=decision.get("by"),
                selected=len(decision.get("selected") or []),
                measured=sum(tally.outcome(v) is not None for v in verdicts),
                statuses=dict(Counter(v.get("status") for v in verdicts)), cost_usd=record.get("cost_usd"),
                run_id=run.get("run_id"), error=record.get("error"), storage_error=record.get("storage_error"))


class CouncilTasks:
    """Councils running in background threads, the newest records in memory, and cached summaries of stored ones."""

    def __init__(self):
        self._records = {}         # council_id -> copy of the council thread's latest record
        self._control = {}         # council_id -> {"stop": Event, "ready": Event, "thread": Thread}
        self._summaries = {}       # council_id -> (mtime_ns, summary) of stored records
        self._lock = Lock()

    def start(self, request, submit, snapshot, cancel_run):
        params = parameters(request)               # a bad request fails here, with HTTP 400
        council_id = uuid4().hex
        control = dict(stop=Event(), ready=Event(), thread=None)
        control["thread"] = Thread(target=self._run, args=(council_id, params, submit, snapshot, cancel_run, control),
                                   name="wsbench-council", daemon=True)
        with self._lock:
            self._control[council_id] = control
        control["thread"].start()
        control["ready"].wait(30)                  # the council thread has published its first record
        return council_id

    def _publish(self, council_id, record, control):
        """On the council thread only: write the record and keep a copy for readers."""
        copy = deepcopy(record)
        copy["storage_error"] = None
        # A new council is in memory before its file exists, so that readers never load it as interrupted.
        if record["status"] == "running":
            with self._lock:
                self._records.setdefault(council_id, copy)
        problem = save(copy)
        with self._lock:
            copy["storage_error"] = record["storage_error"] = problem
            self._records[council_id] = copy
            self._evict()
        control["ready"].set()

    def _run(self, council_id, params, submit, snapshot, cancel_run, control):
        try:
            council(params, submit, snapshot, cancel_run, council_id=council_id,
                    on_update=lambda record: self._publish(council_id, record, control),
                    should_stop=control["stop"].is_set)
        except Exception as exc:                   # the record must always reach a terminal status
            with self._lock:
                record = deepcopy(self._records.get(council_id))
            if record is None:
                record = new_record(params, council_id)
            record.update(status="error", finished=time.time(), revision=record.get("revision", 0) + 1,
                          error={"code": getattr(exc, "code", "E_RUNTIME"), "message": f"{type(exc).__name__}: {exc}"})
            self._publish(council_id, record, control)
        finally:
            control["ready"].set()

    def _evict(self):
        """With the lock held: forget the oldest finished councils beyond KEEP_IN_MEMORY (they are on disk)."""
        if len(self._records) <= KEEP_IN_MEMORY:
            return
        finished = sorted((r["created"], cid) for cid, r in self._records.items()
                          if r["status"] != "running" and not r.get("storage_error"))
        for _, cid in finished[:len(self._records) - KEEP_IN_MEMORY]:
            del self._records[cid]
            self._control.pop(cid, None)

    def get(self, council_id):
        with self._lock:
            record, control = self._records.get(council_id), self._control.get(council_id)
            if record is not None:
                record = deepcopy(record)
                if record["status"] == "running" and control is not None and control["stop"].is_set():
                    record["cancel_requested"] = True    # the council thread may be waiting on a model call
                return record
        return load(council_id)

    def wait(self, council_id, timeout=None):
        """Block until a council of this process has finished; returns its record."""
        with self._lock:
            control = self._control.get(council_id)
        if control is not None:
            control["thread"].join(timeout)
        return self.get(council_id)

    def cancel(self, council_id):
        """Ask a running council to stop. False only for an unknown council."""
        with self._lock:
            control, record = self._control.get(council_id), self._records.get(council_id)
        if control is not None and record is not None and record["status"] == "running":
            control["stop"].set()
            return True
        return record is not None or load(council_id) is not None

    def _summary(self, council_id, mtime):
        with self._lock:
            cached = self._summaries.get(council_id)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        record = load(council_id)
        if record is None:
            return None
        info = summary(record)
        with self._lock:
            self._summaries[council_id] = (mtime, info)
        return info

    def latest(self):
        """The most recently created council. Stored files are only listed; a file is parsed only if it was written
        after the newest council in memory was created (once per modification, through the summary cache)."""
        with self._lock:
            live = set(self._records)
            best = max(self._records.values(), key=lambda r: r["created"], default=None)
            best = deepcopy(best)
        floor = best["created"] if best is not None else float("-inf")
        for council_id, mtime in sorted(stored(), key=lambda item: item[1], reverse=True):
            if mtime / 1e9 < floor - 2:            # written before the best one was created, so created earlier
                break
            if council_id in live:
                continue
            info = self._summary(council_id, mtime)
            if info is not None and (info["created"] or 0) > floor:
                record = load(council_id)
                if record is not None:
                    best, floor = record, record.get("created") or 0
        return best

    def list(self, limit=20):
        """Summaries, newest first. Stored files are parsed once per modification (summary cache)."""
        with self._lock:
            rows = {cid: summary(r) for cid, r in self._records.items()}
        for council_id, mtime in stored():
            if council_id not in rows:
                info = self._summary(council_id, mtime)
                if info is not None:
                    rows[council_id] = info
        return sorted(rows.values(), key=lambda r: (r["created"] or 0, r["council_id"]), reverse=True)[:limit]


tasks = CouncilTasks()
