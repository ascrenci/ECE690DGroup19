import json
import sys
import types

import numpy as np
import pytest

import audit


class Meta:
    def __init__(self, val):
        self.val = val


def fake_ct(monkeypatch, consts):
    seen = {}

    def get(model, threshold):
        seen["threshold"] = threshold
        return {n: Meta(v) for n, v in consts.items()}

    def mlmodel(path, skip_model_load):
        assert skip_model_load
        return path

    ct = types.SimpleNamespace(optimize=types.SimpleNamespace(coreml=types.SimpleNamespace(get_weights_metadata=get)),
                               models=types.SimpleNamespace(MLModel=mlmodel))
    monkeypatch.setitem(sys.modules, "coremltools", ct)
    return seen


def make_pkg(root, name, weight_bytes):
    d = root / f"{name}.mlpackage" / "Data" / "com.apple.CoreML" / "weights"
    d.mkdir(parents=True)
    (d / "weight.bin").write_bytes(b"0" * weight_bytes)
    (root / f"{name}.mlpackage" / "Manifest.json").write_text("{}")


def test_torch_report(model):
    r = audit.torch_report(model)
    n = sum(p.numel() for p in model.parameters())
    assert sum(g["fp32_bytes"] for g in r["by_group"].values()) == n * 4
    assert sum(g["fp16_bytes"] for g in r["by_group"].values()) == n * 2
    assert {"embed", "lm_head", "attn", "ffn", "other"} == set(r["by_group"])
    assert r["tied"] is False and r["lm_head_shares_shared"] is False and r["embed_shared"] is True
    t = next(t for t in r["tensors"] if t["name"] == "shared.weight")
    assert t["shape"] == [64, 16] and t["dtype"] == "float32" and t["group"] == "embed"


def test_torch_report_tied(model):
    model.config.tie_word_embeddings = True
    model.lm_head.weight = model.shared.weight
    r = audit.torch_report(model)
    assert r["tied"] and r["lm_head_shares_shared"]


def test_coreml_report(tmp_path, monkeypatch):
    make_pkg(tmp_path, "T5Encoder", 100)
    make_pkg(tmp_path, "T5Decoder", 50)
    seen = fake_ct(monkeypatch, {"emb": np.zeros((64, 16), np.float32), "head": np.zeros((16, 64), np.float32),
                                 "small": np.zeros((3, 3), np.float16)})
    r = audit.coreml_report(tmp_path, 64, 16)
    assert seen["threshold"] == 0
    assert list(r["packages"]) == ["T5Decoder", "T5Encoder"]
    enc = r["packages"]["T5Encoder"]
    assert enc["weight_bin"] == 100 and enc["bytes"] == 102
    assert enc["consts"][0] == {"name": "emb", "shape": [64, 16], "dtype": "float32", "bytes": 4096}
    assert r["precision"] == "fp32" and r["embedding_copies"] == 4


def test_coreml_report_fp16_and_empty(tmp_path, monkeypatch):
    make_pkg(tmp_path, "P", 1)
    fake_ct(monkeypatch, {"emb": np.zeros((64, 16), np.float16)})
    assert audit.coreml_report(tmp_path, 64, 16)["precision"] == "fp16"
    fake_ct(monkeypatch, {"w": np.zeros((2, 2), np.int8)})
    assert audit.coreml_report(tmp_path, 64, 16)["precision"] == "int8"
    assert audit.coreml_report(tmp_path / "none", 64, 16) == {"precision": None, "packages": {}, "embedding_copies": 0}


def test_audit_without_coreml(model):
    e = audit.audit(model, "ckpt")
    assert e["checkpoint"] == "ckpt" and e["coreml"] is None and e["ipa_bytes"] is None


def test_merge(tmp_path):
    p = tmp_path / "sub" / "audit.json"
    audit.merge(p, "R1", {"a": 1})
    audit.merge(p, "R0", {"b": 2})
    audit.merge(p, "R1", {"a": 3})
    assert json.loads(p.read_text()) == {"R1": {"a": 3}, "R0": {"b": 2}}
    assert p.read_text().startswith('{\n  "R1"')


def test_main(tmp_path, model, monkeypatch):
    monkeypatch.setitem(sys.modules, "convert_t5", types.SimpleNamespace(load=lambda p: (model, None, None, None)))
    out = tmp_path / "audit.json"
    audit.main(["--checkpoint", str(tmp_path / "t5-math-v3"), "--id", "R1", "--out", str(out)])
    assert json.loads(out.read_text())["R1"]["checkpoint"] == "t5-math-v3"
    assert audit.OUT.name == "audit.json"


def test_audit_with_coreml(model, tmp_path, monkeypatch):
    make_pkg(tmp_path, "T5Encoder", 10)
    fake_ct(monkeypatch, {"emb": np.zeros((64, 16), np.float32)})
    assert audit.audit(model, "c", tmp_path)["coreml"]["embedding_copies"] == 1


def test_script_entry(tmp_path, model, monkeypatch):
    import runpy

    monkeypatch.setitem(sys.modules, "convert_t5", types.SimpleNamespace(load=lambda p: (model, None, None, None)))
    out = tmp_path / "a.json"
    monkeypatch.setattr(sys, "argv", ["audit.py", "--checkpoint", "x", "--id", "R1", "--out", str(out)])
    runpy.run_path(audit.__file__, run_name="__main__")
    assert out.exists()


def test_script_finds_model_without_pythonpath():
    import subprocess
    from pathlib import Path
    quant = str(Path(audit.__file__).parent)  # what `python quant/audit.py` puts on sys.path, and nothing else
    code = f"import sys; sys.path.insert(0, {quant!r}); import audit, convert_t5"
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
