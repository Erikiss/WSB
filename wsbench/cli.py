"""Command-line interface to the local workbench."""
import argparse
import json
import sys
import time
from pathlib import Path


def _line(verdict):
    row = "{label} (line {line}): {status}".format_map(verdict)
    metrics = verdict["metrics"]
    if verdict["error"]:
        return row + " {code}: {message}".format_map(verdict["error"])
    if verdict["measured"]:
        row += " measured=" + verdict["measured"]
    if "dloss" in metrics:
        row += f" dloss={metrics['dloss']:+.4f}"
    if "passed" in metrics:
        row += " passed={passed}/{total}".format_map(metrics)
    return row


def _council_parser(commands):
    council = commands.add_parser("council", help="convene a council of models on an idea, or read stored councils")
    actions = council.add_subparsers(dest="council_command", required=True)
    run = actions.add_parser("run", help="run one council in the foreground and store its record")
    run.add_argument("idea", help="a text file with the idea, or - to read standard input")
    run.add_argument("--model", default="pythia-14m", help="target model (default: pythia-14m)")
    run.add_argument("--members", metavar="A,B,C", help="2 to 5 comma-separated member model IDs")
    run.add_argument("--light", metavar="X,Y", help="members that see only the idea and their own statements "
                                                   "(default: the Fable member; '' for none)")
    run.add_argument("--chairman", metavar="MODEL", help="chairman model ID")
    run.add_argument("--allow-light-chair", action="store_true",
                     help="let a light member chair; it then sees the other members' statements")
    run.add_argument("--budget", type=float, metavar="USD", help="budget in USD (default 1.0, at most 5)")
    run.add_argument("--no-execute", action="store_true", help="decide only; measure nothing")
    run.add_argument("--no-conclude", action="store_true", help="no chair text after the measurement")
    run.add_argument("--json", metavar="OUT|-", help="also write the record as JSON (- for standard output)")
    listing = actions.add_parser("list", help="list stored councils, newest first")
    listing.add_argument("--limit", type=int, default=20)
    show = actions.add_parser("show", help="show one stored council")
    show.add_argument("id", help="a council id, or latest")
    output = show.add_mutually_exclusive_group()
    output.add_argument("--json", metavar="OUT|-", help="write the full record as JSON (- for standard output)")
    output.add_argument("--brief", action="store_true", help="print the agent brief")
    output.add_argument("--rows", action="store_true", help="print one JSON row per statement (NDJSON)")
    show.add_argument("--prose", action="store_true", help="with --brief: add the chair's texts")
    export = actions.add_parser("export", help="export stored councils as NDJSON, one record per line")
    export.add_argument("ids", nargs="*", metavar="ID")
    export.add_argument("--all", action="store_true", help="every stored council")
    export.add_argument("--rows", action="store_true", help="one row per statement instead of one record per council")
    export.add_argument("--out", type=Path, metavar="FILE", help="write to FILE instead of standard output")


def _model_ids(text):
    return [part.strip() for part in text.split(",") if part.strip()]


def _write_json(value, target):
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if target == "-":
        sys.stdout.write(text)
    else:
        Path(target).write_text(text, encoding="utf-8")


def _council_line(row):
    created = time.strftime("%Y-%m-%d %H:%M", time.localtime(row["created"])) if row.get("created") else "-"
    statuses = ",".join(f"{status}:{n}" for status, n in sorted(row["statuses"].items())) or "-"
    idea = " ".join((row.get("idea") or "").split())[:60]
    return (f"{row['council_id']}  {created}  {row['status']:<9}  {row['model']}  {row['decided_by'] or '-':<8}  "
            f"selected {row['selected']}  {statuses}  ${row['cost_usd'] or 0:.4f}  {idea}")


def _print_council(record, out):
    from .council.export import rate_text
    request, decision = record.get("request") or {}, record.get("decision")
    stopped = f", stopped: {record['stopped']}" if record.get("stopped") else ""
    print(f"council {record['council_id']} on {request.get('model')}: {record['status']}{stopped}", file=out)
    members = ", ".join(f"{label} {m}" + (" (light)" if label in record.get("light", []) else "")
                        for label, m in (record.get("labels") or {}).items())
    print(f"members: {members}; chairman {request.get('chairman')}", file=out)
    if decision is not None:
        who = f"chairman {decision['model']}" if decision["by"] == "chairman" else f"rule ({decision['why_rule']})"
        chosen = ", ".join(f"{row['id']} ({row['predict']})" for row in decision["selected"]) or "nothing"
        print(f"decision by {who}: {chosen}", file=out)
    for verdict in (record.get("run") or {}).get("verdicts") or []:
        print(_line(verdict) + (f" predicted={verdict['predicted']} {verdict['agree']}" if verdict["predicted"] else ""),
              file=out)
    scores = record.get("scores")
    if scores:
        for label, member in scores["members"].items():
            own = " (own statements)" if member["light"] else ""
            print(f"score {label} {member['model']}{own}: {rate_text(member)}", file=out)
        if scores.get("chairman"):
            print(f"score chairman {scores['chairman']['model']}: {rate_text(scores['chairman'])}", file=out)
        print(f"score majority: {rate_text(scores['majority'])}", file=out)
    estimated = " (estimated)" if record.get("cost_estimated") else ""
    print(f"cost ${record.get('cost_usd') or 0:.4f}{estimated} of ${record.get('budget_usd') or 0:.2f}", file=out)
    if record.get("error"):
        print("error: {code} {message}".format_map(record["error"]), file=out)


def _council_run(args, tasks):
    from .assist.pipeline import AssistRequestError
    from .exec.jobs import jobs
    try:
        text = sys.stdin.read() if args.idea == "-" else Path(args.idea).read_text(encoding="utf-8")
        text.encode("utf-8")              # stdin may decode with surrogateescape: reject bytes that are not UTF-8
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    except UnicodeError as exc:
        print(f"the idea is not UTF-8 text: {exc}", file=sys.stderr)
        return 1
    request = {"text": text, "model": args.model, "execute": not args.no_execute, "conclude": not args.no_conclude,
               "allow_light_chair": args.allow_light_chair}
    if args.members is not None:
        request["members"] = _model_ids(args.members)
    if args.light is not None:
        request["light"] = _model_ids(args.light)
    if args.chairman is not None:
        request["chairman"] = args.chairman
    if args.budget is not None:
        request["budget_usd"] = args.budget
    try:
        council_id = tasks.start(request, lambda script, predictions=None: jobs.submit(script, predictions,
                                                                                      source="council"),
                                 jobs.snapshot, jobs.cancel)
    except AssistRequestError as exc:
        print(f"{exc.code} {exc}", file=sys.stderr)
        return 1
    out = sys.stderr if args.json == "-" else sys.stdout
    print(f"council {council_id}", file=out, flush=True)
    stage, cancelling = None, False
    while True:
        try:
            record = tasks.wait(council_id, timeout=0.5)
        except KeyboardInterrupt:              # Ctrl-C cancels at the next stage; a second Ctrl-C quits at once
            if cancelling:
                return 130
            cancelling = True
            print("cancelling after the calls in flight (Ctrl-C again to quit now) ...", file=sys.stderr, flush=True)
            tasks.cancel(council_id)
            continue
        if record["status"] != "running":
            break
        if record["stage"] != stage:
            stage = record["stage"]
            print(f"{stage} ...", file=sys.stderr, flush=True)
    _print_council(record, out)
    if args.json:
        try:
            _write_json(record, args.json)
        except OSError as exc:
            print(exc, file=sys.stderr)
            return 1
    if record.get("storage_error"):
        print(f"the record was not stored: {record['storage_error']}", file=sys.stderr)
    return 0 if record["status"] == "done" and not record.get("storage_error") else 1


def _council(args):
    from .council import export, store
    tasks = store.CouncilTasks()
    if args.council_command == "run":
        return _council_run(args, tasks)
    if args.council_command == "list":
        for row in tasks.list(max(1, args.limit)):
            print(_council_line(row))
        return 0
    if args.council_command == "show":
        record = tasks.latest() if args.id == "latest" else tasks.get(args.id)
        if record is None:
            print(f"E_NOT_FOUND unknown council {args.id}", file=sys.stderr)
            return 1
        if args.json:
            try:
                _write_json(record, args.json)
            except OSError as exc:
                print(exc, file=sys.stderr)
                return 1
        elif args.brief:
            print(export.brief(record, prose=args.prose))
        elif args.rows:
            sys.stdout.write(export.ndjson(export.rows(record)))
        else:
            _print_council(record, sys.stdout)
        return 0
    if args.all == bool(args.ids):
        print("give --all or one or more council ids", file=sys.stderr)
        return 1
    records = store.records() if args.all else [tasks.get(council_id) for council_id in args.ids]
    if any(record is None for record in records):
        missing = [i for i, record in zip(args.ids, records) if record is None]
        print("E_NOT_FOUND unknown council " + ", ".join(missing), file=sys.stderr)
        return 1
    text = export.ndjson([row for record in records for row in export.rows(record)] if args.rows else records)
    try:
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wsbench", description="Execute weight-space experiments.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the local web app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    run = commands.add_parser("run", help="execute a WSL script")
    run.add_argument("file", type=Path)
    run.add_argument("--json", type=Path, metavar="OUT.json")
    check = commands.add_parser("check", help="check WSL syntax, types and hints")
    check.add_argument("file", type=Path)
    fetch = commands.add_parser("fetch", help="download the pinned model or ARC corpus")
    fetch.add_argument("what", choices=["pythia-14m", "arc", "all"])
    _council_parser(commands)
    args = parser.parse_args(argv)
    if args.command == "council":
        return _council(args)
    if args.command == "serve":
        import uvicorn
        uvicorn.run("wsbench.server.app:app", host=args.host, port=args.port)
        return 0
    if args.command == "fetch":
        try:
            if args.what in ("all", "pythia-14m"):
                from .models.fetch import fetch_pythia
                fetch_pythia()
            if args.what in ("all", "arc"):
                from .arc.data import fetch_arc
                fetch_arc()
            return 0
        except Exception as exc:
            print(f"E_DOWNLOAD {exc}", file=sys.stderr)
            return 1
    try:
        script = args.file.read_text(encoding="utf-8")
        if args.command == "check":
            from .lang.hints import hints
            from .lang.parser import parse
            from .lang.validate import validate
            statements, issues = parse(script)
            errors = issues + validate(statements)
            problems = [(e, "error") for e in errors] + [(h, "warning") for h in hints(statements)]
            for entry, kind in sorted(problems, key=lambda item: (item[0]["line"], item[0]["col"])):
                print(f"{args.file}:{entry['line']}:{entry['col']}: {kind}: {entry['code']} {entry['message']}")
            return int(bool(errors))
        from .exec.executor import run_script
        results = run_script(script)
        for verdict in results:
            print(_line(verdict))
        if args.json:
            args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return int(any(v["status"] == "ERROR" for v in results))
    except OSError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
