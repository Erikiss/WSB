"""One-shot Council requests and their durable JSON handoffs."""
import json
import re
import time
from threading import Lock, Thread
from uuid import uuid4

from wsbench.paths import home

from . import council


TASK_ID = re.compile(r"[0-9]{20}-[0-9a-f]{32}")


class CouncilRequestError(Exception):
    def __init__(self, status_code, code, message):
        super().__init__(message)
        self.status_code, self.code = status_code, code


def _folder():
    return home() / "council_history"


def _write(path, record):
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class CouncilTasks:
    def __init__(self):
        self._active = {}
        self._lock = Lock()

    def start(self, text):
        text = text.strip()
        if not 1 <= len(text) <= 32_000:
            raise CouncilRequestError(400, "E_BAD_REQUEST", "Enter a Council question of 1–32,000 characters.")
        mode = council.mode()
        if mode == "unconfigured":
            raise CouncilRequestError(503, "E_COUNCIL_UNCONFIGURED", "Set WSB_COUNCIL_URL to the Council backend URL.")
        started = time.time_ns()
        # Sorting filenames gives the newest submission even if an older Council finishes later.
        task_id = f"{started:020d}-{uuid4().hex}"
        path = _folder() / f"{task_id}.json"
        record = dict(council_id=task_id, created=started / 1e9, text=text, mode=mode,
                      conversation_id=None, status="running", result=None, error=None)
        with self._lock:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                _write(path, record)
            except OSError as exc:
                raise CouncilRequestError(500, "E_STORAGE", "Could not save the Council request.") from exc
            self._active[path] = record
        worker = Thread(target=self._run, args=(path, record), name="wsbench-council", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            self._finish(path, record, error={"code": "E_RUNTIME", "message": "Could not start the Council worker."})
        return task_id

    def _run(self, path, record):
        def remember(conversation_id):
            with self._lock:
                record["conversation_id"] = conversation_id
                _write(path, record)

        try:
            result = council.deliberate(record["text"], remember)
        except council.CouncilError as exc:
            self._finish(path, record, error={"code": "E_COUNCIL", "message": str(exc)})
        except OSError:
            self._finish(path, record, error={"code": "E_STORAGE", "message": "Could not save the Council conversation ID."})
        except Exception:
            self._finish(path, record, error={"code": "E_RUNTIME", "message": "Unexpected Council worker error."})
        else:
            self._finish(path, record, result=result)

    def _finish(self, path, record, result=None, error=None):
        with self._lock:
            record.update(status="error" if error else "done", error=error, result=result)
            try:
                _write(path, record)
            except (OSError, ValueError):
                # Keep the upstream result retrievable from this process if the disk fills mid-run.
                record.update(status="error", error={"code": "E_STORAGE", "message": "Could not save the Council result to disk."})
            else:
                del self._active[path]

    def get(self, task_id):
        if not TASK_ID.fullmatch(task_id):
            return None
        path = _folder() / f"{task_id}.json"
        with self._lock:
            if path in self._active:
                return dict(self._active[path])
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return None
            except (OSError, ValueError) as exc:
                raise CouncilRequestError(500, "E_STORAGE", "Could not read the Council record.") from exc
        if record["status"] == "running":
            record.update(status="error", error={"code": "E_INTERRUPTED", "message": "WSBench restarted during deliberation."})
        return record

    def latest(self):
        latest_id = max((path.stem for path in _folder().glob("*.json") if TASK_ID.fullmatch(path.stem)), default=None)
        return self.get(latest_id) if latest_id else None


tasks = CouncilTasks()
