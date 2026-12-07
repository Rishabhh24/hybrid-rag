from pathlib import Path

import pytest

from hybrid_rag import build_pipeline, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("name", ["bm25", "hybrid_heuristic", "hybrid_weighted_dynamic"])
def test_offline_configs_build_and_run(sample, name):
    pipe = build_pipeline(load_config(CONFIGS / f"{name}.yaml")).index(sample.corpus)
    assert pipe.search("too many clients already").results[0].id == "d02"


def test_load_config_errors_name_the_problem(tmp_path):
    with pytest.raises(FileNotFoundError, match="config file not found"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("retriever: [oops\n")
    with pytest.raises(ValueError, match=r"invalid YAML in .*bad\.yaml \(line 2"):
        load_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just a string\n")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(scalar)


def test_build_pipeline_validates_structure():
    with pytest.raises(ValueError, match="'retriever' section"):
        build_pipeline({"reranker": {"type": "heuristic"}})
    with pytest.raises(ValueError, match="needs a 'type' key"):
        build_pipeline({"retriever": {"k1": 1.2}})
