import json
import runpy
import sys
import types

import pytest
import torch

import configs
import evaluate
import metrics
import run


@pytest.fixture
def env(monkeypatch, model, tok, tmp_path):
    calls = {"apply": [], "summary": [], "load": []}
    fq = types.SimpleNamespace(apply=lambda m, cfg: calls["apply"].append(cfg))

    def summary(m, cfg, base_bits=32, scale_bits=16):
        assert scale_bits == base_bits
        calls["summary"].append((cfg, base_bits))
        return {"body_bpw": 4.5, "total_bytes": 10, "by_group": {}}

    monkeypatch.setitem(sys.modules, "fakequant", fq)
    monkeypatch.setitem(sys.modules, "bits", types.SimpleNamespace(summary=summary))
    monkeypatch.setattr(evaluate.convert_t5, "load", lambda p: calls["load"].append(p) or (model, tok, "mtok", None))
    monkeypatch.setattr(run, "load_eval", lambda d: [{}] * 5000)
    monkeypatch.setattr(metrics, "measure", lambda m, t, rows: {"eval": {"rows": len(rows)}, "tok": t,
                                                               "dtype": str(next(m.parameters()).dtype)})
    calls["out"] = tmp_path
    return calls


def go(env, tmp_path, *args):
    evaluate.main(["--checkpoint", str(tmp_path), "--checkpoint-id", "R1", "--out", str(tmp_path / "o"), *args])


def read(tmp_path, name):
    return json.loads((tmp_path / "o" / f"{name}.json").read_text())


def test_a_config(env, tmp_path):
    go(env, tmp_path, "--config", "A3", "--calib", "data/c.json")
    r = read(tmp_path, "R1-A3-sim")
    assert env["apply"] == [configs.CONFIGS["A3"]] and env["summary"] == [(configs.CONFIGS["A3"], 32)]
    assert r["id"] == "R1-A3-sim" and r["checkpoint"] == "R1" and r["config"] == "A3" and r["mode"] == "sim"
    assert r["quant"] == configs.CONFIGS["A3"] and r["calibrated"] is False and r["tok"] == "mtok"
    assert r["bits"] == {"body_bpw": 4.5, "total_bytes": 10, "by_group": {}, "mlpackage_bytes": None}
    assert r["calibration"] == {"file": "data/c.json"} and r["eval"]["rows"] == 5000


def test_a0(env, tmp_path):
    go(env, tmp_path, "--config", "A0")
    r = read(tmp_path, "R1-A0-sim")
    assert r["dtype"] == "torch.float16" and r["note"] == "PyTorch fp16 sim" and env["apply"] == []
    assert env["summary"][0][1] == 16 and r["calibration"] is None


def test_none(env, tmp_path):
    go(env, tmp_path, "--config", "none")
    r = read(tmp_path, "R1-fp32-sim")
    assert r["config"] == "fp32" and r["quant"] is None and env["apply"] == [] and env["summary"] == [({}, 32)]


def test_b_needs_marker(env, tmp_path):
    with pytest.raises(SystemExit, match="gptq.json"):
        go(env, tmp_path, "--config", "B1")
    (tmp_path / "gptq.json").write_text("{}")
    go(env, tmp_path, "--config", "B1")
    r = read(tmp_path, "R1-B1-sim")
    assert r["calibrated"] is True and env["apply"] == []


def test_row_guard(env, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "load_eval", lambda d: [{}] * 10)
    with pytest.raises(SystemExit, match="5000"):
        go(env, tmp_path, "--config", "A1")
    go(env, tmp_path, "--config", "A1", "--rows", "4")
    assert read(tmp_path, "R1-A1-sim")["eval"]["rows"] == 4


def test_cuda_move(env, tmp_path, monkeypatch):
    moved = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, d: moved.append(d) or self)
    go(env, tmp_path, "--config", "none")
    assert moved == ["cuda"]


def test_record_real_measure(model, tok, rows, monkeypatch):
    monkeypatch.setitem(sys.modules, "bits", types.SimpleNamespace(summary=lambda m, c, base_bits=32, scale_bits=16: {"body_bpw": 1}))
    monkeypatch.setattr(metrics, "measure", lambda m, t, r: {"eval": {}})
    rec = evaluate.record(model, tok, rows, variant_id="v", checkpoint="c", cfg_id="A1", calibrated=False,
                          mode="sim", extra={"x": 1})
    assert rec["x"] == 1 and rec["quant"] == configs.CONFIGS["A1"]


def test_script_entry(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--checkpoint", str(tmp_path), "--checkpoint-id", "R1",
                                      "--config", "none", "--out", str(tmp_path / "o")])
    runpy.run_path(str(evaluate.__file__), run_name="__main__")
    assert (tmp_path / "o" / "R1-fp32-sim.json").exists()
