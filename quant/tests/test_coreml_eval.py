import json
import runpy
import sys
import types

import numpy as np
import pytest
import torch
from torch import nn

import coreml_eval
import latex_chars
import train_t5

VOCAB = 64
X, BANG, TWO, PLUS = 9, 15, 16, 12  # ids in the conftest tokenizer


def meta(**kw):
    return {"prompt": latex_chars.PROMPT, "maxEncoderLength": 16, "maxDecoderLength": 8, "padTokenId": 0,
            "eosTokenId": 1, "decoderStartTokenId": 0, "latexDecode": [list(s) for s in latex_chars.DECODE_STEPS],
            "keptIds": None, **kw}


class FakeEnc:
    def predict(self, inputs):
        self.inputs = inputs
        return {"last_hidden_state": np.zeros((1, 16, 4), dtype=np.float32)}


class FakeDec:
    """Emits `script` one token per step, then </s>."""

    def __init__(self, script):
        self.script = script
        self.calls = []

    def predict(self, inputs):
        step = int(inputs["position"][0])
        self.calls.append((step, inputs["decoder_input_ids"][0, : step + 1].tolist()))
        logits = np.zeros((1, VOCAB), dtype=np.float32)
        logits[0, self.script[step] if step < len(self.script) else 1] = 1.0
        return {"logits": logits}


def test_encoder_ids_pads_and_marks_mask(tok):
    ids, mask = coreml_eval.encoder_ids(tok, meta(), "x plus x")
    prompt = tok(latex_chars.PROMPT, add_special_tokens=False).input_ids
    n = len(prompt) + 3
    assert ids.dtype == mask.dtype == np.int32 and ids.shape == mask.shape == (1, 16)
    assert ids[0, : n + 1].tolist() == prompt + [X, PLUS, X, 1] and ids[0, n + 1 :].tolist() == [0] * (16 - n - 1)
    assert mask[0].tolist() == [1] * (n + 1) + [0] * (16 - n - 1)


@pytest.mark.parametrize("spoken", ["  x   plus\tx. ", "x plus x ;, :", "x plus x"])
def test_normalize_spoken_parity_with_swift(tok, spoken):
    # T5Translator.normalizeSpoken: collapse whitespace, drop trailing . , ; : and spaces
    assert np.array_equal(coreml_eval.encoder_ids(tok, meta(), spoken)[0], coreml_eval.encoder_ids(tok, meta(), "x plus x")[0])


def test_encoder_ids_truncates_keeping_eos(tok):
    ids, mask = coreml_eval.encoder_ids(tok, meta(maxEncoderLength=5), "x plus x plus x")
    assert ids[0, -1] == 1 and mask.sum() == 5


def test_encoder_ids_remaps_to_pruned_vocab(tok):
    prompt = tok(latex_chars.PROMPT, add_special_tokens=False).input_ids
    kept = [0, 1, 2, X]  # only "x" survives; everything else is unk (id 2)
    ids, _ = coreml_eval.encoder_ids(tok, meta(keptIds=kept), "x plus")
    assert ids[0, : len(prompt) + 3].tolist() == [coreml_eval.UNK_ID] * len(prompt) + [3, coreml_eval.UNK_ID, 1]


def test_to_latex_applies_meta_steps_and_pruned_ids(tok):
    assert coreml_eval.to_latex(tok, meta(), [X, BANG, TWO]) == "x \\ 2".replace("\\", "^")
    assert coreml_eval.to_latex(tok, meta(keptIds=[0, 1, 2, X, BANG, TWO]), [3, 4, 5]) == "x ^ 2"
    assert coreml_eval.to_latex(tok, meta(), []) == ""


def test_translate_greedy_loop(tok):
    enc, dec, times = FakeEnc(), FakeDec([X, BANG, TWO]), []
    assert coreml_eval.translate(enc, dec, tok, meta(), "x squared", times) == "x ^ 2"
    assert len(times) == 4 and all(t >= 0 for t in times)  # eos step counted, not emitted
    assert dec.calls[0] == (0, [0]) and dec.calls[3] == (3, [0, X, BANG, TWO])
    assert enc.inputs["input_ids"].dtype == np.int32


def test_translate_stops_at_decoder_length(tok):
    dec, times = FakeDec([X] * 20), []
    assert coreml_eval.translate(FakeEnc(), dec, tok, meta(maxDecoderLength=3), "x", times) == "x x"
    assert len(times) == 2


def test_score_matches_train_t5_evaluate(model, tok, rows):
    """Same formulas as train_t5.evaluate, on a model whose generate() returns fixed ids."""
    outs = [[0, X, BANG, TWO, 1], [0, 10, 22, TWO, 1], [0, 23, 18, X, 1]]  # row 0 right, row 1 wrong, row 2 right
    out = nn.Module()
    out.p = nn.Parameter(torch.zeros(1))
    out.generate = lambda **kw: torch.tensor(outs)
    want = train_t5.evaluate(out, tok, rows, 32, 8, batch_size=3, show=0)
    preds = [latex_chars.decode(t) for t in tok.batch_decode(torch.tensor(outs), skip_special_tokens=True,
                                                             clean_up_tokenization_spaces=False)]
    got = coreml_eval.score(preds, rows)
    assert got == pytest.approx(want) and 0 < got["exact_match"] < 1


def test_package_bytes(tmp_path):
    for name, size in (("T5Encoder", 3), ("T5Decoder", 5)):
        (tmp_path / f"{name}.mlpackage" / "Data").mkdir(parents=True)
        (tmp_path / f"{name}.mlpackage" / "Data" / "w.bin").write_bytes(b"x" * size)
    assert coreml_eval.package_bytes(tmp_path) == 8


def test_load_models_cpu_only(tmp_path, monkeypatch):
    seen = []
    ct = types.SimpleNamespace(ComputeUnit=types.SimpleNamespace(CPU_ONLY="cpu"),
                               models=types.SimpleNamespace(MLModel=lambda p, compute_units: seen.append((p, compute_units)) or p))
    monkeypatch.setitem(sys.modules, "coremltools", ct)
    enc, dec = coreml_eval.load_models(tmp_path)
    assert enc.endswith("T5Encoder.mlpackage") and dec.endswith("T5Decoder.mlpackage")
    assert {c for _, c in seen} == {"cpu"}


def make_models(tmp_path, tok, **kw):
    folder = tmp_path / "m"
    tok.save_pretrained(folder / "t5_tokenizer")
    (folder / "t5_tokenizer" / "t5_meta.json").write_text(json.dumps(meta(**kw)))
    for name in ("T5Encoder", "T5Decoder"):
        (folder / f"{name}.mlpackage").mkdir()
        (folder / f"{name}.mlpackage" / "w.bin").write_bytes(b"123")
    return folder


def test_main_writes_record(tmp_path, tok, monkeypatch, capsys):
    rows = [{"spoken": "x squared", "latex": "x ^ 2"}, {"spoken": "y", "latex": "y"}]
    folder = make_models(tmp_path, tok)
    data = tmp_path / "data"
    data.mkdir()
    (data / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(coreml_eval, "load_models", lambda m: (FakeEnc(), FakeDec([X, BANG, TWO])))
    out = tmp_path / "out"
    coreml_eval.main(["--models", str(folder), "--data", str(data), "--rows", "2", "--id", "R1-A3-coreml1000",
                      "--checkpoint-id", "R1", "--config", "A3", "--out", str(out)])
    rec = json.loads((out / "R1-A3-coreml1000.json").read_text())
    assert rec["mode"] == "coreml2" and rec["eval"]["rows"] == 2 and rec["eval"]["loss"] is None
    assert rec["eval"]["exact_match"] == 0.5  # the fake decoder says "x ^ 2" for both rows
    assert rec["quant"]["body"]["bits"] == 4 and rec["bits"]["mlpackage_bytes"] == 6
    assert rec["checkpoint"] == "R1" and rec["config"] == "A3" and rec["calibrated"] is False
    assert rec["latency_ms"]["cpu"] > 0 and rec["ms_per_decode_step"] > 0
    assert "ms/step" in capsys.readouterr().out


def test_record_fp32_reference_and_single_row():
    rows = [{"spoken": "s", "latex": "x"}]
    rec = coreml_eval.record(variant_id="R1-fp32-coreml1", checkpoint="R1", config="none", preds=["x"], rows=rows,
                             sentence_times=[0.5], step_times=[0.25], mlpackage_bytes=1)
    assert rec["config"] == "fp32" and rec["quant"] is None and rec["eval"]["exact_match"] == 1 and rec["latency_ms"]["cpu"] == 500


def test_run_single_row_keeps_its_timing(tmp_path, tok, monkeypatch):
    folder = make_models(tmp_path, tok)
    monkeypatch.setattr(coreml_eval, "load_models", lambda m: (FakeEnc(), FakeDec([X])))
    preds, sentence_times, step_times = coreml_eval.run(folder, [{"spoken": "x"}])
    assert preds == ["x"] and len(sentence_times) == 1 and len(step_times) == 2


def test_run_skips_first_sentence_in_timings(tmp_path, tok, monkeypatch):
    folder = make_models(tmp_path, tok)
    monkeypatch.setattr(coreml_eval, "load_models", lambda m: (FakeEnc(), FakeDec([X])))
    _, sentence_times, step_times = coreml_eval.run(folder, [{"spoken": "x"}] * 3)
    assert len(sentence_times) == 2 and len(step_times) == 4


def test_script_entry(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["coreml_eval.py", "--help"])
    with pytest.raises(SystemExit):
        runpy.run_path(coreml_eval.__file__, run_name="__main__")
