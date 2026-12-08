"""Command line: probe · ask · tool · serve · eval · report · replay."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import load_config


def _print_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def cmd_probe(args) -> int:
    from .probe import run_probe

    config = load_config(args.config)
    print(f"probing {config.provider.base_url} model={config.provider.model} "
          f"interval={args.interval if args.interval is not None else config.provider.min_interval_seconds}s")
    result = run_probe(config.provider, rounds=args.rounds, interval=args.interval)
    out = Path(args.out or f"runs/probe-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    _print_json(result["summary"])
    print(f"saved {out}")
    return 0 if result["summary"]["ok"] else 1


def _use_index(config, index: str | None) -> str | None:
    """Point the retrieval server at an index built by `harness ingest`. Returns the knowledge base
    name (used to rewrite the prompts' domain sentence), or None to keep the configured corpus."""
    if not index:
        return None
    from pathlib import Path

    meta_path = Path(index) / "kb.json"
    if not meta_path.is_file():
        raise RuntimeError(f"{index} is not a knowledge base built by `harness ingest` (no kb.json)")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    config.retrieval.index_path = str(index)
    config.retrieval.embedder = "hash" if str(meta.get("embedder", {}).get("model", "")).startswith("hash") else "http"
    config.retrieval.server_command = []
    return meta.get("name") or Path(index).name


def _k(n) -> str:
    n = n or 0
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class StepPrinter:
    """What `harness ask` prints while it runs: each model call and tool call, the citation check, and the
    streamed answer. Text a model writes before calling a tool stays visible as its own line (it is the model
    thinking aloud), but only the last call's text counts as the answer. ASCII only: the output may be piped
    to a console that is not UTF-8."""

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.in_text = False
        self.call_text: list[str] = []   # text streamed by the model call in progress
        self.last_text = ""              # text of the most recent finished model call
        self.models = 0

    def _write(self, text: str) -> None:
        self.out.write(text)
        self.out.flush()

    def end_text(self) -> None:
        if self.in_text:
            self._write("\n")
            self.in_text = False

    def line(self, text: str) -> None:
        self.end_text()
        self._write(text + "\n")

    def on_text(self, delta: str) -> None:
        if not self.in_text:
            self._write("\n")
            self.in_text = True
        self.call_text.append(delta)
        self._write(delta)

    def on_event(self, event: dict) -> None:
        from .web.server import ui_event

        view = ui_event(event)
        if not view:
            return
        kind = view["kind"]
        if kind == "model_call":
            self.models += 1
            self.last_text, self.call_text = "".join(self.call_text), []
            tools = view.get("tool_calls") or []
            usage = view.get("usage") or {}
            meta = f"{view.get('latency') or 0:.1f}s, {_k(usage.get('input_tokens'))} in / {_k(usage.get('output_tokens'))} out"
            self.line(f"  [model #{self.models}] -> {', '.join(tools) if tools else 'answer'}   ({meta})")
        elif kind == "tool_call":
            args = json.dumps(view.get("arguments") or {}, ensure_ascii=False)
            args = args if len(args) <= 90 else args[:87] + "..."
            ids = view.get("doc_ids") or []
            outcome = view.get("outcome")
            result = f"{len(ids)} doc{'' if len(ids) == 1 else 's'}" if ids else (outcome or "")
            took = f", {view['duration_seconds']:.2f}s" if view.get("duration_seconds") is not None else ""
            flag = "" if outcome in (None, "ok") else f" [{outcome}]"
            self.line(f"  {view.get('name')} {args} -> {result}{took}{flag}")
            if ids:
                shown = ", ".join(ids[:3]) + (f", +{len(ids) - 3} more" if len(ids) > 3 else "")
                self.line(f"      {shown}")
        elif kind == "context":
            name = view.get("event")
            if name == "compaction":
                text = (f"compaction ({view.get('strategy')}): {_k(view.get('before_tokens'))} -> "
                        f"{_k(view.get('after_tokens'))} tokens, {view.get('masked_messages')} old results masked")
            elif name == "retrieve_first":
                text = "answered without retrieving -> sent back to search first"
            elif name == "force_final":
                text = f"asked the model to answer from the evidence so far ({view.get('reason')})"
            else:
                text = str(name)
            self.line(f"  context: {text}")
        elif kind == "validation":
            if view.get("ok"):
                text = ("declared insufficient evidence (allowed)" if view.get("abstained")
                        else f"passed, {len(view.get('cited') or [])} citations, all retrieved in this run")
            else:
                unknown = view.get("unknown") or []
                text = f"failed: {view.get('reason')}" + (f" (never retrieved: {', '.join(unknown)})" if unknown else "")
            self.line(f"  citation check: {text}")


def cmd_ask(args) -> int:
    from .session import Session

    config = load_config(args.config)
    if args.permission:
        config.agent.permission_mode = args.permission
    domain = _use_index(config, args.index)
    printer = StepPrinter()

    with Session(config, retrieval=not args.no_retrieval, interactive=True) as session:
        for warning in session.warnings:
            print(f"warning: {warning}")
        session.domain = domain
        runner = session.runner(args.condition, on_text=None if args.no_stream else printer.on_text,
                                on_event=printer.on_event)
        result = runner.run(args.question)
    printer.end_text()
    answer = printer.last_text.strip()
    if not answer:
        print("\n" + result.answer + "\n")
    elif result.repairs or answer != result.answer.strip():
        print("\n--- final answer (after citation check) ---\n" + result.answer + "\n")
    else:
        print()
    print(f"status={result.status} model_calls={result.model_calls} tools="
          f"{[c['name'] for c in result.tool_calls]} latency={result.latency_seconds}s wait={result.wait_seconds}s")
    print(f"trace: {result.trace_path}")
    return 0 if result.status in ("answered", "abstained") else 1


def cmd_tool(args) -> int:
    """Call a retrieval tool directly through MCP — zero model cost, good smoke test."""
    from .session import Session

    config = load_config(args.config)
    _use_index(config, args.index)
    with Session(config, model=_NoModel()) as session:
        if args.name == "list":
            for tool in session.registry._tools.values():
                print(f"{tool.name:<15} [{tool.risk}] {tool.description.splitlines()[0]}")
            return 0
        execution = session.registry.execute(args.name, json.loads(args.arguments or "{}"))
    print(execution.output.text[: args.max_chars])
    print(f"\n({execution.duration_seconds:.3f}s, error={execution.output.is_error})")
    return 1 if execution.output.is_error else 0


def cmd_eval(args) -> int:
    from .eval.dataset import load_questions, load_split
    from .eval.report import write_report
    from .eval.runner import EvalRunner
    from .runtime.budget import CostLedger
    from .session import Session

    config = load_config(args.config)
    questions = load_questions(config.eval.queries_path)
    split = load_split(config.eval.split_path)
    qids = args.ids.split(",") if args.ids else split[args.split]
    if args.limit:
        qids = qids[: args.limit]
    conditions = args.conditions.split(",")
    out = Path(args.out or Path(config.eval.output_dir) / f"{args.split}")
    from .eval.meta import check_and_record
    config.provider.api_key()  # fail fast before starting the retrieval server
    check_and_record(out, config, conditions, allow_mixed=args.allow_mixed)
    ledger = CostLedger(max_calls=args.max_calls or config.eval.max_total_model_calls,
                        input_price=config.provider.input_price_per_million,
                        output_price=config.provider.output_price_per_million, path=out / "ledger.json")
    with Session(config, ledger=ledger) as session:
        runner = EvalRunner(session, questions, out, judge=config.eval.judge and not args.no_judge,
                            cooldown_seconds=config.eval.cooldown_seconds, max_cooldowns=config.eval.max_cooldowns,
                            workers=args.workers)
        summary = runner.run(qids, conditions)
    if config.eval.second_judge_model and config.eval.judge and not args.no_judge and not summary["stopped"]:
        from .eval.rejudge import rejudge
        judge, name = _judge_client(config, ledger, config.eval.second_judge_model)
        try:
            summary["second_judge"] = rejudge(out, questions, judge, mode="failed", target="judge2",
                                              judge_name=name, conditions=conditions, workers=args.workers)
        finally:
            judge.close()
        summary["ledger"] = ledger.snapshot()
    _print_json(summary)
    report = write_report(out)
    print((out / "report.md").read_text(encoding="utf-8"))
    return 0 if not summary["stopped"] and report else 1


def _judge_client(config, ledger, model_id: str | None = None):
    """The judge endpoint (judge_provider, else provider), optionally with another model id."""
    from dataclasses import replace

    from .llm.client import OpenAICompatClient

    base = config.judge_provider or config.provider
    provider = replace(base, model=model_id) if model_id else base
    return OpenAICompatClient(provider, ledger=ledger), provider.model


def cmd_rejudge(args) -> int:
    from .eval.dataset import load_questions
    from .eval.rejudge import rejudge
    from .eval.report import write_report
    from .runtime.budget import CostLedger
    from .session import Session

    config = load_config(args.config)
    config.provider.api_key()
    questions = load_questions(config.eval.queries_path)
    target = getattr(args, "as_")
    model_id = args.judge_model or (config.eval.second_judge_model if target == "judge2" else None)
    if target == "judge2" and not model_id:
        raise RuntimeError("--as judge2 needs --judge-model or eval.second_judge_model in the config")
    ledger = CostLedger(max_calls=args.max_calls, path=Path(args.run_dir) / f"rejudge-{target}-ledger.json")
    judge, name = _judge_client(config, ledger, model_id)
    try:
        summary = rejudge(args.run_dir, questions, judge, mode=args.mode, target=target, judge_name=name,
                          conditions=args.conditions.split(",") if args.conditions else None,
                          workers=args.workers)
    finally:
        judge.close()
    summary["ledger"] = ledger.snapshot()
    _print_json(summary)
    write_report(args.run_dir, baseline=args.baseline)
    print((Path(args.run_dir) / "report.md").read_text(encoding="utf-8"))
    return 0


def cmd_report(args) -> int:
    from .eval.report import write_report

    write_report(args.run_dir, baseline=args.baseline)
    print((Path(args.run_dir) / "report.md").read_text(encoding="utf-8"))
    return 0


def cmd_replay(args) -> int:
    from .trace import load_trace, summarize_trace

    if args.rerun:
        from .replay import replay_trace

        result = replay_trace(args.trace)
        _print_json(result)
        return 0 if result["matched"] else 1
    _print_json(summarize_trace(load_trace(args.trace)))
    return 0


def cmd_ingest(args) -> int:
    from .retrieval.ingest import ingest_folder, make_embedder

    config = load_config(args.config)
    try:
        embedder = make_embedder(args.embedder, config.retrieval.embedder_url)
    except Exception as exc:
        raise RuntimeError(f"embedder '{args.embedder}' unavailable ({exc}); start the GPU service (see "
                           "docs/PROGRESS.md 8.2) or use --embedder hash") from exc
    summary = ingest_folder(args.folder, args.out, embedder, name=args.name, chunk_chars=args.chunk_chars,
                            overlap=args.overlap, log=lambda message: print(message, flush=True))
    embedder_info = summary.get("embedder", {})
    _print_json({**summary, "embedder": {k: embedder_info[k] for k in ("model", "dimension") if k in embedder_info}})
    print(f'use it: harness ask "your question" --index {args.out}   (or upload the same files in the web UI)')
    return 0


def cmd_serve(args) -> int:
    from .session import Session
    from .web.server import serve

    config = load_config(args.config)
    config.provider.api_key()  # fail fast with a clear message before starting the retrieval server
    with Session(config) as session:
        for warning in session.warnings:
            print(f"warning: {warning}")

        def ready(url: str) -> None:
            print(f"agent-harness web UI: {url}   (Ctrl+C to stop)", flush=True)
            if args.open:
                import webbrowser
                webbrowser.open(url)

        serve(session, host=args.host, port=args.port, trace_dir=args.trace_dir, ready=ready,
              kb_root=None if args.no_kb else args.kb_root)
    return 0


class _NoModel:
    def complete(self, *a, **k):
        raise RuntimeError("no model in this command")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description="Lightweight agent harness")
    parser.add_argument("--config", "-c", default=None, help="JSON config file")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("probe", help="test tool-calling support, latency and rate limits of the endpoint")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--interval", type=float, default=None, help="override min seconds between requests")
    p.add_argument("--out")
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--condition", default="A2", help="A2 | A1 | R0 | R0-wide | A2-tight | A2-ctx | general")
    p.add_argument("--index", help="answer from a knowledge base built by `harness ingest` instead of the corpus")
    p.add_argument("--permission", choices=["read-only", "ask", "auto"])
    p.add_argument("--no-retrieval", action="store_true", help="do not start the retrieval MCP server")
    p.add_argument("--no-stream", action="store_true", help="print the answer only when complete")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("tool", help="call a retrieval tool directly (no model): tool list | tool NAME 'JSON'")
    p.add_argument("name")
    p.add_argument("arguments", nargs="?")
    p.add_argument("--max-chars", type=int, default=4000)
    p.add_argument("--index", help="query a knowledge base built by `harness ingest` instead of the corpus")
    p.set_defaults(func=cmd_tool)

    p = sub.add_parser("serve", help="local web UI: ask questions, watch tool calls and citations live")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--trace-dir", default=None, help="where runs from the UI write traces (default: config trace_dir)")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    p.add_argument("--kb-root", default="kb", help="where uploaded knowledge bases live (default: ./kb)")
    p.add_argument("--no-kb", action="store_true", help="disable uploading your own knowledge bases")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("ingest", help="build a knowledge base (index) from a folder of your own files")
    p.add_argument("folder")
    p.add_argument("--out", required=True, help="new folder for the index, e.g. indexes/my-docs")
    p.add_argument("--name", help="knowledge base name used in doc ids (default: the --out folder name)")
    p.add_argument("--embedder", choices=["http", "hash"], default="http",
                   help="http: the local GPU embedding service (same model as the corpus); hash: CPU-only")
    p.add_argument("--chunk-chars", type=int, default=2400)
    p.add_argument("--overlap", type=int, default=200)
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("eval", help="run conditions over a split (resumable)")
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--conditions", default="R0,A2")
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", help="comma-separated question ids (overrides split)")
    p.add_argument("--out")
    p.add_argument("--max-calls", type=int)
    p.add_argument("--no-judge", action="store_true")
    p.add_argument("--workers", type=int, default=1, help="questions run in parallel (default 1)")
    p.add_argument("--allow-mixed", action="store_true",
                   help="resume into a folder produced by a different prompt/config version")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("report", help="rebuild report.md from records.jsonl")
    p.add_argument("run_dir")
    p.add_argument("--baseline", default="R0")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("rejudge", help="re-run only the judge over an existing run's answers, then rebuild the report")
    p.add_argument("run_dir")
    p.add_argument("--mode", choices=["failed", "all"], default="failed",
                   help="failed: only records whose judgement is missing (default); all: every record")
    p.add_argument("--max-calls", type=int, default=600)
    p.add_argument("--conditions", help="comma-separated conditions to rejudge (default: all)")
    p.add_argument("--as", dest="as_", choices=["judge", "judge2"], default="judge",
                   help="judge: replace the primary judgement; judge2: store a second, independent judgement")
    p.add_argument("--judge-model", help="model id for this pass (default: the configured judge)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--baseline", default="R0")
    p.set_defaults(func=cmd_rejudge)

    p = sub.add_parser("replay", help="summarize a trace, or --rerun it offline to check determinism")
    p.add_argument("trace")
    p.add_argument("--rerun", action="store_true")
    p.set_defaults(func=cmd_replay)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:  # configuration problems: show one clear line instead of a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
