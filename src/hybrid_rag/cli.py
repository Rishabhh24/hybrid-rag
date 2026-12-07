"""Command-line interface for hybrid retrieval, reranking, answering and evaluation.

examples:
  hybrid-rag search "pod keeps restarting" -k 5
  hybrid-rag answer "what does allkeys-lru do" --config configs/hybrid_claude.yaml
  hybrid-rag eval   --config configs/hybrid_crossencoder.yaml --dataset data/beir/scifact
  hybrid-rag serve  --config configs/hybrid_heuristic.yaml --port 8000   # web UI at /
  hybrid-rag mock   --out data/mock                 # synthetic corpus + labelled queries
  hybrid-rag ingest data/mock/docs --query "TMO-1234"
  hybrid-rag download-beir scifact

With no --config, a fully offline pipeline is used (BM25 + hashing dense, RRF fusion,
heuristic reranker, extractive answers) on the bundled 44-document sample.
Run `hybrid-rag COMMAND --help` for the options of each command.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import socket
import sys
import textwrap
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .evaluation import evaluate, group_metrics, to_markdown
from .evaluation.datasets import RetrievalDataset
from .evaluation.metrics import METRICS
from .factory import build_pipeline, load_config
from .ingest import SUFFIXES, ingest_path
from .mock import (
    PROBLEMS,
    generate_mock_dataset,
    load_dataset,
    write_beir,
    write_markdown,
)
from .pipeline import RAGPipeline
from .types import SearchResult

DEFAULT_CONFIG = {
    "retriever": {"type": "hybrid", "fusion": "rrf",
                  "components": {"bm25": {"type": "bm25"}, "dense": {"type": "dense"}}},
    "reranker": {"type": "heuristic"},
    "generator": {"type": "extractive"},
    "pipeline": {"retrieve_k": 50, "rerank_k": 5},
}
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"
BEIR_NAMES = "scifact, nfcorpus, fiqa, arguana, scidocs, trec-covid, quora, ..."
_METRIC = re.compile(r"^([a-z_]+)@(\d+)$")
_DATASET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")

log = logging.getLogger("hybrid_rag.cli")


class CLIError(Exception):
    """An error the user can fix; printed as a message (plus optional hint), no traceback."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.hint = hint


# --------------------------------------------------------------------------- output


class Style:
    """ANSI styling that switches itself off for pipes, files, NO_COLOR and TERM=dumb."""

    CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
             "blue": "34", "cyan": "36"}

    def __init__(self, enabled: bool):
        self.enabled = enabled

    @classmethod
    def for_stream(cls, stream: TextIO, mode: str = "auto") -> Style:
        if mode == "always":
            return cls(True)
        if mode == "never":
            return cls(False)
        if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
            return cls(False)
        return cls(bool(getattr(stream, "isatty", lambda: False)()))

    def __call__(self, text: str, *styles: str) -> str:
        if not self.enabled or not styles:
            return text
        codes = ";".join(self.CODES[s] for s in styles)
        return f"\033[{codes}m{text}\033[0m"


_out = Style(False)
_err = Style(False)


def _width() -> int:
    return max(60, min(shutil.get_terminal_size((100, 24)).columns, 120))


def _status(msg: str) -> None:
    """Transient progress line on an interactive stderr; silent when piped or in tests."""
    if sys.stderr.isatty():
        sys.stderr.write("\r\033[K" + _err(msg, "dim"))
        sys.stderr.flush()


def _clear_status() -> None:
    if sys.stderr.isatty():
        sys.stderr.write("\r\033[K")
        sys.stderr.flush()


def _snippet(text: str, width: int, lines: int = 2) -> str:
    text = " ".join(text.split())
    return textwrap.shorten(text, width=width * lines, placeholder=" …")


def _wrap(text: str, indent: int, width: int, max_lines: int | None = None) -> str:
    """Indent and wrap ``text``; with ``max_lines``, cut it to that many lines plus "…"."""
    pad = " " * indent
    lines = textwrap.wrap(" ".join(text.split()), width=width, initial_indent=pad,
                          subsequent_indent=pad, break_on_hyphens=False)
    if max_lines and len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        if len(last) + 2 > width:
            last = last[: last.rstrip().rfind(" ")]
        lines[-1] = last + " …"
    return "\n".join(lines)


def _rank_trail(r: SearchResult) -> str:
    stages = list(r.ranks.items())
    parts = []
    for i, (stage, rank) in enumerate(stages):
        part = f"{stage} #{rank}"
        parts.append(_out(part, "cyan") if i == len(stages) - 1 else part)
    return _out(" → ", "dim").join(parts)


def _timings(resp: Any) -> str:
    items = sorted(resp.timings_ms.items(), key=lambda kv: kv[0] == "total")  # total last
    return " · ".join(f"{k} {v:.1f} ms" for k, v in items)


def print_results(results: list[SearchResult], full: bool = False) -> None:
    width = _width()
    for i, r in enumerate(results, 1):
        title = r.document.title or _snippet(r.text, width - 20, 1)
        print(f"{_out(f'{i:>2}.', 'dim')} {_out(title, 'bold')}  {_out(f'[{r.id}]', 'dim')}")
        score = _out(f"score {r.score:.3g}", "dim")
        trail = _rank_trail(r)
        print(f"    {trail}   {score}" if trail else f"    {score}")
        if r.text.strip():
            print(_wrap(r.text, 4, width, None if full else 2))
        print()


# --------------------------------------------------------------------------- helpers


def _positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def _config(path: str | None) -> dict[str, Any]:
    return load_config(path) if path else DEFAULT_CONFIG


def _build(args: argparse.Namespace) -> RAGPipeline:
    return build_pipeline(_config(getattr(args, "config", None)))


def _index(pipe: RAGPipeline, ds: RetrievalDataset) -> RAGPipeline:
    _status(f"indexing {len(ds.corpus):,} documents from {ds.name} …")
    try:
        return pipe.index(ds.corpus)
    finally:
        _clear_status()


def _load(args: argparse.Namespace) -> RetrievalDataset:
    ds = load_dataset(args.dataset or "sample")
    if not ds.corpus:
        raise CLIError(f"dataset {args.dataset!r} contains no documents")
    return ds


def _pipeline(args: argparse.Namespace) -> tuple[RAGPipeline, RetrievalDataset]:
    pipe = _build(args)
    ds = _load(args)
    return _index(pipe, ds), ds


def _parse_metrics(metrics: list[str]) -> int:
    """Validate ``name@k`` metrics up front; return the deepest k needed."""
    ks = []
    for m in metrics:
        match = _METRIC.match(m)
        if not match or match.group(1) not in METRICS:
            raise CLIError(f"invalid metric {m!r}",
                           hint=f"use NAME@K with NAME one of {', '.join(METRICS)} "
                                "(e.g. ndcg@10 recall@100)")
        ks.append(int(match.group(2)))
    return max(ks)


# --------------------------------------------------------------------------- commands


def cmd_search(args: argparse.Namespace) -> None:
    pipe, _ = _pipeline(args)
    resp = pipe.search(args.query, rerank_k=args.k)
    if args.json:
        print(json.dumps(resp.to_dict(), indent=2))
        return
    if not resp.results:
        print("No results. Try different wording, or check what --dataset contains.")
        return
    print()
    print_results(resp.results, full=args.full)
    print(_out(f"{len(resp.results)} of {resp.candidates} candidates · {_timings(resp)}", "dim"))


def cmd_answer(args: argparse.Namespace) -> None:
    pipe = _build(args)
    if pipe.generator is None:
        raise CLIError(f"the config {args.config!r} has no generator, so it cannot answer",
                       hint="add a `generator:` section (e.g. `generator: {type: extractive}`)"
                            " or use `hybrid-rag search` instead")
    _index(pipe, _load(args))
    _status("generating answer …")
    try:
        resp = pipe.answer(args.query, rerank_k=args.k)
    finally:
        _clear_status()
    if args.json:
        print(json.dumps(resp.to_dict(include_text=False), indent=2))
        return
    if resp.answer is None:  # pragma: no cover - generators always return an Answer
        raise CLIError("the generator returned no answer")
    width = _width()
    titles = {r.id: r.document.title for r in resp.results}
    print("\n" + _out("Answer", "bold"))
    for para in resp.answer.text.split("\n"):
        print(_wrap(para, 2, width) if para.strip() else "")
    if resp.answer.citations:
        print("\n" + _out("Sources", "bold"))
        for c in resp.answer.citations:
            title = c.title or titles.get(c.doc_id) or ""
            print(f"  {_out(f'[{c.doc_id}]', 'cyan')} {title}".rstrip())
            if c.cited_text.strip():
                print(_out(_wrap(f'"{c.cited_text.strip()}"', 6, width, 2), "dim"))
    print("\n" + _out(f"{len(resp.results)} passages · {_timings(resp)}", "dim"))


def cmd_eval(args: argparse.Namespace) -> None:
    k = _parse_metrics(args.metrics)
    ds = _load(args)
    if not ds.queries:
        raise CLIError(
            f"dataset {args.dataset!r} has no labelled queries, so there is nothing to score",
            hint="eval needs a BEIR-format folder (corpus.jsonl, queries.jsonl, qrels/test.tsv),"
                 " 'sample' or 'mock'. Create one with `hybrid-rag mock` or "
                 "`hybrid-rag download-beir scifact`.")
    if args.limit:
        ds = ds.subset(args.limit)
    pipe = _index(_build(args), ds)
    system = Path(args.config).stem if args.config else "default"
    _status(f"evaluating {len(ds.queries)} queries …")
    try:
        report = evaluate(lambda q: pipe.search(q, rerank_k=k).results, ds, args.metrics,
                          system=system)
    finally:
        _clear_status()
    if args.json:
        out = report.to_dict()
        out["dataset"] = {"name": ds.name, "documents": len(ds.corpus),
                          "queries": len(ds.queries)}
        if ds.query_types:
            out["by_query_type"] = group_metrics(report, ds.query_types)
        print(json.dumps(out, indent=2))
        return
    print(f"{ds}\n")
    print(to_markdown([report]))
    if ds.query_types:
        print("\nBy query type:")
        for label, m in group_metrics(report, ds.query_types).items():
            cells = "  ".join(f"{k}={v:.3f}" for k, v in m.items() if k != "n")
            print(f"  {label:<11} n={int(m['n']):<3} {cells}")


def cmd_mock(args: argparse.Namespace) -> None:
    if not 1 <= args.problems <= len(PROBLEMS):
        raise CLIError(f"--problems must be between 1 and {len(PROBLEMS)}, got {args.problems}")
    ds = generate_mock_dataset(args.services, args.problems, args.queries, args.seed)
    out = Path(args.out)
    write_beir(ds, out)
    write_markdown(ds, out / "docs")
    kinds: dict[str, int] = {}
    for t in ds.query_types.values():
        kinds[t] = kinds.get(t, 0) + 1
    print(f"{ds}\n  BEIR files : {out}/{{corpus,queries}}.jsonl, qrels/test.tsv"
          f"\n  Markdown   : {out}/docs/ ({len(ds.corpus)} files, YAML front matter)"
          f"\n  query kinds: {kinds}")
    print(_out(f"\nnext: hybrid-rag eval --dataset {out}"
               f"\n      hybrid-rag ingest {out / 'docs'} --query \"...\"", "dim"))


def cmd_ingest(args: argparse.Namespace) -> None:
    pipe = _build(args)
    _status(f"ingesting {args.path} …")
    try:
        stats = ingest_path(pipe, args.path)
    finally:
        _clear_status()
    print(f"ingested {stats.summary()}")
    for err in stats.errors[:10]:
        print(_err(f"  ! {err}", "yellow"), file=sys.stderr)
    if len(stats.errors) > 10:
        print(_err(f"  ! … and {len(stats.errors) - 10} more", "yellow"), file=sys.stderr)
    for q in args.query or []:
        resp = pipe.search(q, rerank_k=args.k)
        print(f"\n{_out('Q:', 'bold')} {q}")
        if not resp.results:
            print("   no results")
        for i, r in enumerate(resp.results, 1):
            title = r.document.title or _snippet(r.text, 60, 1)
            print(f"{i:>2}. [{r.id}] {title}  " + _out(f"({r.score:.3g})", "dim"))


def _port_free(host: str, port: int) -> bool:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # same as uvicorn
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def _check_port(host: str, port: int) -> None:
    if _port_free(host, port):
        return
    alt = next((p for p in range(port + 1, port + 50) if _port_free(host, p)), None)
    raise CLIError(f"port {port} on {host} is already in use by another program",
                   hint=f"run with --port {alt}" if alt else "choose another --port")


def cmd_serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ImportError as e:
        raise ImportError("pip install 'hybrid-rag[api]' to use `hybrid-rag serve`") from e

    from .api import create_app

    _check_port(args.host, args.port)   # fail before indexing and before printing URLs
    pipe, ds = _pipeline(args)
    app = create_app(pipe, cors_origins=args.cors_origin)
    host = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    base = f"http://{host}:{args.port}"
    print(_err(f"\nhybrid-rag {__version__} · {len(pipe.retriever):,} passages indexed from "
               f"{ds.name}", "bold"), file=sys.stderr)
    print(f"  search page  {_err(base + '/', 'cyan')}", file=sys.stderr)
    print(f"  API docs     {_err(base + '/docs', 'cyan')}\n", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port,
                log_level="info" if args.verbose else "warning")


def _progress(name: str):
    def hook(blocks: int, block_size: int, total: int) -> None:
        done = blocks * block_size
        if total > 0:
            done = min(done, total)
            _status(f"downloading {name}  {done / 1e6:.1f} / {total / 1e6:.1f} MB  "
                    f"{100 * done / total:3.0f}%")
        else:
            _status(f"downloading {name}  {done / 1e6:.1f} MB")
    return hook


def cmd_download(args: argparse.Namespace) -> None:
    if not _DATASET_NAME.match(args.name) or ".." in args.name:
        raise CLIError(f"invalid dataset name {args.name!r}", hint=f"e.g. {BEIR_NAMES}")
    out = Path(args.out)
    target = out / args.name
    if target.exists():
        print(f"already downloaded: {target}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        zpath = out / f"{args.name}.zip"
        url = BEIR_URL.format(name=args.name)
        print(f"downloading {url}", file=sys.stderr)
        try:
            urllib.request.urlretrieve(url, zpath, reporthook=_progress(f"{args.name}.zip"))
            _clear_status()
            _status(f"extracting {zpath.name} …")
            with zipfile.ZipFile(zpath) as z:
                root = out.resolve()
                for member in z.namelist():  # refuse path traversal
                    if not (root / member).resolve().is_relative_to(root):
                        raise RuntimeError(f"unsafe path in archive: {member}")
                z.extractall(out)
        except urllib.error.HTTPError as e:
            raise CLIError(f"download failed: HTTP {e.code} for {url}",
                           hint=f"check the dataset name (e.g. {BEIR_NAMES})"
                           if e.code == 404 else None) from e
        except urllib.error.URLError as e:
            raise CLIError(f"download failed: {e.reason}",
                           hint="check your internet connection") from e
        except zipfile.BadZipFile as e:
            raise CLIError(f"the downloaded file is not a valid zip archive: {zpath}") from e
        finally:
            _clear_status()
            zpath.unlink(missing_ok=True)
        if not target.exists():
            raise CLIError(f"the archive did not contain a {args.name}/ folder")
        print(f"ready: {target}")
    print(_out(f"next: hybrid-rag eval --dataset {target}", "dim"))


# --------------------------------------------------------------------------- errors


def _report(e: BaseException) -> None:
    """Print an exception as a short, actionable message."""
    hint = None
    if isinstance(e, CLIError):
        msg, hint = str(e), e.hint
    elif isinstance(e, FileNotFoundError):
        if e.filename:
            msg = f"no such file or folder: {e.filename}"
        else:
            msg = str(e) if "not found" in str(e) else f"no such file or folder: {e}"
    elif isinstance(e, ImportError) and "pip install" in str(e):
        msg = "a required optional dependency is not installed"
        m = re.search(r"pip install '[^']+'", str(e))
        hint = f"install it with: {m.group(0) if m else str(e)}"
    elif type(e).__name__ == "LLMError":
        msg = f"the Claude request failed: {e}"
        if "ANTHROPIC_API_KEY" not in msg:
            hint = "check ANTHROPIC_API_KEY (or run `ant auth login`) and your network"
    elif type(e).__module__.startswith("anthropic"):
        msg = f"Claude client error: {e}"
        hint = "set ANTHROPIC_API_KEY (or run `ant auth login`)"
    elif isinstance(e, (ValueError, KeyError, RuntimeError, OSError)):
        msg = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
    else:
        msg = f"unexpected {type(e).__name__}: {e}"
        hint = "rerun with -v for the full traceback"
    print(f"{_err('error:', 'bold', 'red')} {msg}", file=sys.stderr)
    if hint:
        text = textwrap.fill(hint, width=_width() - 7, subsequent_indent=" " * 7,
                             break_on_hyphens=False)
        print(f"{_err('hint:', 'yellow')}  {text}", file=sys.stderr)


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    fmt = argparse.RawDescriptionHelpFormatter
    p = argparse.ArgumentParser(prog="hybrid-rag", description=__doc__, formatter_class=fmt)
    p.add_argument("--version", action="version", version=f"hybrid-rag {__version__}")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show debug logs and full tracebacks on errors")
    p.add_argument("--color", choices=("auto", "always", "never"), default="auto",
                   help="colour output (default: auto - on for terminals, off when piped "
                        "or NO_COLOR is set)")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    # options every subcommand accepts after the command name too
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                        help="show debug logs and full tracebacks on errors")

    def add(name: str, help: str, description: str, fn) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help, description=description, parents=[shared],
                            formatter_class=fmt)
        sp.set_defaults(fn=fn)
        return sp

    def pipeline_opts(sp: argparse.ArgumentParser, dataset: bool = True) -> None:
        sp.add_argument("--config", metavar="YAML",
                        help="pipeline config, e.g. configs/hybrid_crossencoder.yaml "
                             "(default: offline hybrid RRF + heuristic reranker)")
        if dataset:
            sp.add_argument("--dataset", default="sample", metavar="SPEC",
                            help="what to index: 'sample' (bundled, default), 'mock', a BEIR "
                                 "folder, or a folder/file of .md .txt .jsonl .json .csv")

    sp = add("search", "retrieve and rerank passages for a query",
             "Search the indexed dataset and print the top results with the rank each "
             "stage gave them (e.g. bm25 #3 → dense #1 → rrf #1 → heuristic #1).", cmd_search)
    sp.add_argument("query", help="the search query (quote it)")
    sp.add_argument("-k", type=_positive_int, default=5, metavar="N",
                    help="number of results to show (default: 5)")
    sp.add_argument("--full", action="store_true",
                    help="print each passage's full text instead of a snippet")
    sp.add_argument("--json", action="store_true",
                    help="print the full response as JSON (scores, ranks, timings)")
    pipeline_opts(sp)

    sp = add("answer", "search, then generate an answer with citations",
             "Search, then answer from the top passages. The default config uses an offline "
             "extractive generator; configs/hybrid_claude.yaml uses Claude with native "
             "citations (needs ANTHROPIC_API_KEY).", cmd_answer)
    sp.add_argument("query", help="the question (quote it)")
    sp.add_argument("-k", type=_positive_int, default=5, metavar="N",
                    help="number of passages given to the generator (default: 5)")
    sp.add_argument("--json", action="store_true",
                    help="print the answer, citations and ranking as JSON")
    pipeline_opts(sp)

    sp = add("eval", "score a pipeline against labelled queries",
             "Run every labelled query in the dataset through the pipeline and report "
             "ranking metrics and latency. Needs a dataset with queries and relevance "
             "judgments ('sample', 'mock' or a BEIR folder).", cmd_eval)
    pipeline_opts(sp)
    sp.add_argument("--metrics", nargs="+", metavar="NAME@K",
                    default=["ndcg@10", "mrr@10", "recall@10", "hit_rate@1"],
                    help=f"metrics to report; NAME is one of {', '.join(METRICS)} "
                         "(default: ndcg@10 mrr@10 recall@10 hit_rate@1)")
    sp.add_argument("--limit", type=_positive_int, metavar="N",
                    help="evaluate on a fixed random subset of N queries (faster)")
    sp.add_argument("--json", action="store_true", help="print the report as JSON")

    sp = add("mock", "generate a synthetic corpus with labelled queries",
             "Write a deterministic synthetic engineering knowledge base: BEIR files "
             "(corpus.jsonl, queries.jsonl, qrels/test.tsv) plus one Markdown file per "
             "document, with exact / paraphrase / typo queries.", cmd_mock)
    sp.add_argument("--out", default="data/mock", metavar="DIR",
                    help="output folder (default: data/mock)")
    sp.add_argument("--services", type=_positive_int, default=12, metavar="N",
                    help="number of fictional services (default: 12)")
    sp.add_argument("--problems", type=_positive_int, default=len(PROBLEMS), metavar="N",
                    help=f"problems per service, 1-{len(PROBLEMS)} (default: {len(PROBLEMS)})")
    sp.add_argument("--queries", type=_positive_int, default=80, metavar="N",
                    help="number of labelled queries (default: 80)")
    sp.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")

    sp = add("ingest", "index your own files and optionally query them",
             f"Load a file or folder ({', '.join(sorted(SUFFIXES))}), chunk and index it, "
             "print ingestion stats, then run any --query searches.", cmd_ingest)
    sp.add_argument("path", help="file or folder to ingest (hidden folders are skipped)")
    pipeline_opts(sp, dataset=False)
    sp.add_argument("--query", action="append", metavar="TEXT",
                    help="search after ingesting (repeat for several queries)")
    sp.add_argument("-k", type=_positive_int, default=3, metavar="N",
                    help="results per query (default: 3)")

    sp = add("serve", "start the web search page and REST API",
             "Index the dataset and serve it: a search page at / , interactive API docs at "
             "/docs, and POST /search, /answer, /index.", cmd_serve)
    pipeline_opts(sp)
    sp.add_argument("--host", default="127.0.0.1",
                    help="interface to bind (default: 127.0.0.1; use 0.0.0.0 in containers)")
    sp.add_argument("--port", type=int, default=8000, help="port (default: 8000)")
    sp.add_argument("--cors-origin", action="append", metavar="ORIGIN",
                    help="allow browser calls from this origin, e.g. http://localhost:3000 "
                         "(repeatable; '*' allows any)")

    sp = add("download-beir", "download a BEIR benchmark dataset",
             "Download and unpack a BEIR dataset for `eval` (e.g. scifact: 5k docs, 300 "
             "queries, ~3 MB).", cmd_download)
    sp.add_argument("name", help=f"dataset name, e.g. {BEIR_NAMES}")
    sp.add_argument("--out", default="data/beir", metavar="DIR",
                    help="download folder (default: data/beir)")
    return p


def main(argv: list[str] | None = None) -> int:
    global _out, _err
    args = build_parser().parse_args(argv)
    _out = Style.for_stream(sys.stdout, args.color)
    _err = Style.for_stream(sys.stderr, args.color)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        args.fn(args)
    except KeyboardInterrupt:
        _clear_status()
        print("\ninterrupted", file=sys.stderr)
        return 130
    except Exception as e:  # every error becomes a readable message (-v: traceback)
        _clear_status()
        if args.verbose:
            raise
        _report(e)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
