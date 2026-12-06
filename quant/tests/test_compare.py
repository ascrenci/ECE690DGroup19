import json
import runpy
import sys
from pathlib import Path

import pytest

import compare as report

SRC = Path(report.__file__)


def rec(ckpt, cfg, mode, exact, pkg=None, cal=False):
    return {"id": f"{ckpt}-{cfg}-{mode}", "checkpoint": ckpt, "config": cfg, "mode": mode, "calibrated": cal,
            "eval": {"exact_match": exact, "char_similarity": 0.9, "loss": 0.5}, "latency_ms": {"cpu": 12.0},
            "bits": {"body_bpw": 4.5, "total_bytes": 2e6, "mlpackage_bytes": pkg}}


@pytest.fixture
def mdir(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    for r in [rec("R1", "A3", "sim", 0.80), rec("R1", "fp32", "sim", 0.90), rec("R1", "B1", "sim", 0.85, cal=True),
              rec("R1", "A1", "coreml1000", 0.70, pkg=3e6), rec("R0", "A1", "sim", 0.5), rec("R1", "ZZ", "sim", 0.1),
              rec("R1", "fp32", "coreml1000", 0.75)]:
        if r["mode"] == "coreml1000":  # coreml_eval has no torch model: no bpw, total bytes or loss
            r["bits"].update(body_bpw=None, total_bytes=None)
            r["eval"]["loss"] = None
        (d / f"{r['id']}.json").write_text(json.dumps(r))
    (d / "audit.json").write_text(json.dumps({"groups": {}}))
    return d


def test_nanoquant_record_without_mlpackage(mdir):
    r = rec("R1", "C2", "nanoquant-sim", 0.3, cal=True)
    del r["bits"]["mlpackage_bytes"]  # nanoquant/run.py writes its own bits summary
    (mdir / "R1-C2-nanoquant-sim.json").write_text(json.dumps(r))
    table = report.rows(report.load(mdir))
    by = {row[0]: row for row in table}
    assert by["R1-C2-nanoquant-sim"][6] == "n/a"
    assert by["R1-C2-nanoquant-sim"][8] == "-60.0 pt"  # vs the sim fp32 row: same eval protocol
    ids = [row[0] for row in table]
    assert ids.index("R1-B1-sim") < ids.index("R1-C2-nanoquant-sim") < ids.index("R1-ZZ-sim")


def test_order_and_reference(mdir):
    table = report.rows(report.load(mdir))
    assert [r[0] for r in table] == ["R0-A1-sim", "R1-fp32-coreml1000", "R1-A1-coreml1000", "R1-fp32-sim", "R1-A3-sim",
                                     "R1-B1-sim", "R1-ZZ-sim"]
    by = {r[0]: r for r in table}
    assert by["R1-A3-sim"][8] == "-10.0 pt"  # vs sim fp32, not the coreml row
    assert by["R1-A1-coreml1000"][8] == "-5.0 pt" and by["R1-A1-coreml1000"][6] == "3.0"
    assert by["R1-A1-coreml1000"][4:6] == ["n/a", "n/a"] and by["R1-A1-coreml1000"][10] == "n/a"
    assert by["R1-A3-sim"][4:6] == ["4.50", "2.0"] and by["R1-A3-sim"][10] == "0.500"
    assert by["R0-A1-sim"][8] == "n/a" and by["R0-A1-sim"][6] == "n/a"
    assert by["R1-B1-sim"][3] == "yes" and by["R1-A3-sim"][3] == "no"


def test_main(mdir, tmp_path, capsys):
    report.main(["--metrics", str(mdir), "--out", str(tmp_path)])
    md = (tmp_path / "comparison-quant.md").read_text()
    assert md.startswith("| id | checkpoint | method") and "R1-A3-sim" in md
    assert (tmp_path / "comparison-quant.csv").read_text().splitlines()[0].startswith("id,checkpoint,method")
    assert "R1-A3-sim" in capsys.readouterr().out


def test_script_entry(mdir, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["compare.py", "--metrics", str(mdir), "--out", str(tmp_path)])
    runpy.run_path(str(SRC), run_name="__main__")
    assert (tmp_path / "comparison-quant.md").exists()
