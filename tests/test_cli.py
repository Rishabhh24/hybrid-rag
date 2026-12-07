import json

from hybrid_rag.cli import main


def test_cli_mock_then_ingest_then_eval(tmp_path, capsys):
    out = tmp_path / "m"
    main(["mock", "--out", str(out), "--services", "4", "--problems", "3", "--queries", "12"])
    assert "36 files" in capsys.readouterr().out
    assert (out / "corpus.jsonl").exists() and len(list((out / "docs").rglob("*.md"))) == 36

    code = json.loads((out / "corpus.jsonl").read_text().splitlines()[0])["metadata"]["error_code"]
    main(["ingest", str(out / "docs"), "--query", code, "-k", "1"])
    text = capsys.readouterr().out
    assert "ingested 36 files, 36 documents" in text and f"Q: {code}" in text

    main(["eval", "--dataset", str(out), "--metrics", "ndcg@10"])
    text = capsys.readouterr().out
    assert "By query type:" in text and "exact" in text and "paraphrase" in text



def test_cli_search_json(capsys):
    main(["search", "allkeys-lru eviction", "-k", "2", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["results"][0]["id"] == "d09" and len(out["results"]) == 2
    assert {"retrieve", "rerank", "total"} <= set(out["timings_ms"])


def test_cli_answer_prints_text_and_citations(capsys):
    main(["answer", "what does allkeys-lru do", "-k", "2"])
    out = capsys.readouterr().out
    assert "allkeys-lru" in out and "[d09]" in out


def test_cli_eval_default_pipeline_on_sample(capsys):
    main(["eval", "--metrics", "ndcg@10", "hit_rate@1"])
    out = capsys.readouterr().out
    assert "sample-kb" in out and "| default |" in out


# --------------------------------------------------------------------- UX / errors

import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from hybrid_rag import cli  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.startswith("hybrid-rag ")


def test_every_command_and_option_is_documented():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if a.dest == "cmd")
    helps = {c.dest: c.help for c in sub._choices_actions}
    assert set(helps) == set(sub.choices)
    for name, sp in sub.choices.items():
        assert helps[name] and sp.description, name
        for action in sp._actions:
            assert action.help, f"{name} {action.option_strings or action.dest}"


def test_search_shows_rank_trail_snippet_and_timings(capsys):
    assert main(["search", "allkeys-lru eviction", "-k", "2"]) == 0
    out = capsys.readouterr().out
    assert "Redis eviction policies  [d09]" in out
    assert "bm25 #1 → dense #" in out and "heuristic #1" in out
    assert "maxmemory" in out and "2 of 44 candidates" in out and "total" in out
    assert "\033[" not in out          # not a terminal -> no colour codes


def test_search_full_prints_whole_passage(capsys, sample):
    main(["search", "allkeys-lru eviction", "-k", "1", "--full"])
    full = " ".join(next(d for d in sample.corpus if d.id == "d09").text.split())
    assert full.split()[-1] in capsys.readouterr().out


def test_colour_flag_and_no_color(capsys, monkeypatch):
    main(["--color", "always", "search", "redis", "-k", "1"])
    assert "\033[" in capsys.readouterr().out

    class TTY:
        def isatty(self):
            return True

    assert cli.Style.for_stream(TTY()).enabled
    monkeypatch.setenv("NO_COLOR", "1")
    assert not cli.Style.for_stream(TTY()).enabled
    assert cli.Style.for_stream(TTY(), "always").enabled


def test_answer_lists_sources_with_titles(capsys):
    main(["answer", "what does allkeys-lru do", "-k", "2"])
    out = capsys.readouterr().out
    assert "Answer" in out and "Sources" in out and "[d09] Redis eviction policies" in out
    assert out.rstrip().endswith("ms") and out.index("generate") < out.index("total")


def test_eval_json(capsys):
    assert main(["eval", "--json", "--limit", "5", "--metrics", "ndcg@10"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dataset"]["queries"] == 5 and 0 <= out["metrics"]["ndcg@10"] <= 1


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


@pytest.mark.parametrize("argv, message", [
    (["search", "x", "--config", "nope.yaml"], "config file not found: nope.yaml"),
    (["search", "x", "--dataset", "/definitely/missing"], "no such file or folder"),
    (["eval", "--metrics", "ndcg"], "invalid metric 'ndcg'"),
    (["eval", "--metrics", "bogus@10"], "invalid metric 'bogus@10'"),
    (["answer", "x", "--config", str(CONFIGS / "bm25.yaml")], "has no generator"),
    (["ingest", "/definitely/missing"], "no such file or folder"),
    (["mock", "--problems", "99"], "--problems must be between 1 and"),
    (["download-beir", "../etc"], "invalid dataset name"),
])
def test_cli_errors_are_one_line_messages(argv, message, capsys):
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "Traceback" not in err


def test_cli_config_errors(tmp_path, capsys):
    assert main(["search", "x", "--config", _write(tmp_path, "b.yaml", "a: [x\n")]) == 1
    assert "invalid YAML" in capsys.readouterr().err
    assert main(["search", "x", "--config", _write(tmp_path, "r.yaml", "pipeline: {}\n")]) == 1
    assert "'retriever' section" in capsys.readouterr().err


def test_eval_without_labelled_queries_explains(tmp_path, capsys):
    (tmp_path / "note.md").write_text("# Note\nsome text")
    assert main(["eval", "--dataset", str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "no labelled queries" in err and "hint:" in err


def test_missing_extra_and_llm_errors_get_hints(monkeypatch, capsys):
    from hybrid_rag.llm import LLMError

    def boom(exc):
        def build(_cfg):
            raise exc
        return build

    monkeypatch.setattr(cli, "build_pipeline",
                        boom(ImportError("pip install 'hybrid-rag[models]' to use X")))
    assert main(["search", "x"]) == 1
    assert "install it with: pip install 'hybrid-rag[models]'" in capsys.readouterr().err

    monkeypatch.setattr(cli, "build_pipeline", boom(LLMError("API error 401: invalid key")))
    assert main(["search", "x"]) == 1
    err = capsys.readouterr().err
    assert "Claude request failed: API error 401" in err and "ANTHROPIC_API_KEY" in err

    monkeypatch.setattr(cli, "build_pipeline", boom(ZeroDivisionError("odd")))
    assert main(["search", "x"]) == 1
    assert "rerun with -v" in capsys.readouterr().err
    with pytest.raises(ZeroDivisionError):          # -v shows the real traceback
        main(["search", "x", "-v"])


def test_invalid_k_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as e:
        main(["search", "x", "-k", "0"])
    assert e.value.code == 2 and "must be at least 1" in capsys.readouterr().err


def _zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)


def test_download_beir_extracts_and_cleans_up(tmp_path, monkeypatch, capsys):
    src = tmp_path / "src"
    src.mkdir()
    _zip(src / "tiny.zip", {"tiny/corpus.jsonl": '{"_id": "1", "text": "hello"}\n'})
    monkeypatch.setattr(cli, "BEIR_URL", src.as_uri() + "/{name}.zip")
    out = tmp_path / "beir"
    assert main(["download-beir", "tiny", "--out", str(out)]) == 0
    assert (out / "tiny" / "corpus.jsonl").exists() and not (out / "tiny.zip").exists()
    assert "ready:" in capsys.readouterr().out
    assert main(["download-beir", "tiny", "--out", str(out)]) == 0
    assert "already downloaded" in capsys.readouterr().out


def test_download_beir_failures(tmp_path, monkeypatch, capsys):
    src = tmp_path / "src"
    src.mkdir()
    _zip(src / "evil.zip", {"../escape.txt": "x"})
    (src / "broken.zip").write_text("not a zip")
    monkeypatch.setattr(cli, "BEIR_URL", src.as_uri() + "/{name}.zip")
    out = tmp_path / "beir"
    for name, message in [("evil", "unsafe path"), ("broken", "not a valid zip"),
                          ("absent", "download failed")]:
        assert main(["download-beir", name, "--out", str(out)]) == 1
        assert message in capsys.readouterr().err
        assert not (out / f"{name}.zip").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_serve_reports_busy_port_before_indexing(capsys):
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert main(["serve", "--port", str(port)]) == 1
    err = capsys.readouterr().err
    assert f"port {port} on 127.0.0.1 is already in use" in err and "--port" in err
    assert "search page" not in err
