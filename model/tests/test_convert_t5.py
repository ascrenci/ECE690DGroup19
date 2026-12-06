import json
import runpy
import sys
import types

import numpy as np
import pytest
from conftest import FakeModel, FakeTokenizer, _arr, converts, opt_calls, weight_names

import convert_t5

V, D = 8, 4


def test_encoder_wrapper_returns_hidden_states():
    out = convert_t5.EncoderWrapper(FakeModel(d_model=D)).forward(np.zeros((1, 3)), np.ones((1, 3)))
    assert out.shape == (1, 3, D)


@pytest.mark.parametrize("tied, scale", [(False, 1.0), (True, D**-0.5)])
def test_decoder_wrapper_selects_position_and_rescales_when_tied(tied, scale):
    model = FakeModel(d_model=D, tied=tied)
    model.lm_head = lambda h: h  # identity so the scale is visible
    out = convert_t5.DecoderWrapper(model).forward(np.zeros((1, 5)), np.zeros((1, 3, D)), np.ones((1, 3)), np.array([1]))
    assert out.shape == (1, D)
    assert np.allclose(out, scale)


def test_convert_saves_encoder_and_decoder(tmp_path, coreml):
    _, saved = coreml
    convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path)
    assert [p.rsplit("T5", 1)[1] for p in saved] == ["Encoder.mlpackage", "Decoder.mlpackage"]


def test_convert_default_is_fp32_ios17_without_quant(tmp_path, coreml):
    convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path)
    assert {(k["minimum_deployment_target"], k["compute_precision"], k["convert_to"]) for k in converts} == {
        ("iOS17", "fp32", "mlprogram")
    }
    assert not opt_calls


def test_convert_fp16(tmp_path, coreml):
    convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path, "fp16")
    assert {(k["minimum_deployment_target"], k["compute_precision"]) for k in converts} == {("iOS17", "fp16")}


@pytest.mark.parametrize("cid, target", [("A1", "iOS17"), ("A2", "iOS18"), ("A5", "iOS18"), ("A3", "iOS18")])
def test_convert_target_follows_the_config(tmp_path, coreml, cid, target):
    weight_names[:] = NAMES
    convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path, "fp32", convert_t5.configs.CONFIGS[cid])
    assert {k["minimum_deployment_target"] for k in converts} == {target}


NAMES = [
    "encoder_embed_tokens_weight", "decoder_embed_tokens_weight", "lm_head_weight",
    "encoder_block_0_layer_0_SelfAttention_q_weight", "decoder_block_1_layer_1_EncDecAttention_o_weight",
    "encoder_block_0_layer_1_DenseReluDense_wi_0_weight", "decoder_block_0_layer_2_DenseReluDense_wo_weight",
    "encoder_block_0_layer_0_layer_norm_weight", "encoder_block_0_layer_0_SelfAttention_relative_attention_bias_weight",
    "x_1",
]


def test_coreml_group():
    assert [convert_t5.coreml_group(n) for n in NAMES] == [
        "embed", "embed", "lm_head", "attn", "attn", "ffn", "ffn", None, None, None,
    ]


@pytest.mark.parametrize(
    "cid, plan",
    [
        ("A1", [("linear", set(NAMES[:7]))]),
        ("A3", [("linear", set(NAMES[:7]))]),
        ("A4", [("linear", set(NAMES[:7]))]),
        ("A5", [("palettize", set(NAMES[5:7])), ("linear", set(NAMES[:5]))]),
    ],
)
def test_optimization_plan_groups_weights_by_kind(cid, plan):
    got = convert_t5.optimization_plan(convert_t5.configs.CONFIGS[cid], NAMES)
    assert [(kind, set(specs)) for kind, specs in got] == plan


def test_optimization_plan_gives_mixed_specs_per_group():
    specs = dict(convert_t5.optimization_plan(convert_t5.configs.CONFIGS["A4"], NAMES))["linear"]
    assert specs[NAMES[0]]["bits"] == 8 and specs[NAMES[3]]["bits"] == 4 and specs[NAMES[6]]["bits"] == 4


def test_optimization_plan_is_empty_when_nothing_is_quantized():
    assert convert_t5.optimization_plan(convert_t5.configs.CONFIGS["A0"], NAMES) == []


def test_convert_quantizes_between_convert_and_save(tmp_path, coreml):
    weight_names[:] = NAMES
    convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path, "fp32", convert_t5.configs.CONFIGS["A5"])
    assert [name for name, _ in opt_calls] == ["palettize", "linear"] * 2 and len(coreml[1]) == 2
    pal, lin = opt_calls[0][1].op_name_configs, opt_calls[1][1].op_name_configs
    assert set(pal) == set(NAMES[5:7]) and set(lin) == set(NAMES[:5])
    p, l = pal[NAMES[5]], lin[NAMES[0]]
    assert (p.cls, p.mode, p.nbits, p.granularity, p.weight_threshold) == ("palettize", "kmeans", 6, "per_tensor", 2048)
    assert (l.cls, l.mode, l.dtype, l.granularity, l.block_size) == ("linear", "linear_symmetric", "int8", "per_channel", 32)


def test_convert_int4_per_block(tmp_path, coreml):
    weight_names[:] = NAMES
    convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path, "fp32", convert_t5.configs.CONFIGS["A3"])
    c = opt_calls[0][1].op_name_configs[NAMES[3]]
    assert (c.dtype, c.granularity, c.block_size) == ("int4", "per_block", 32)


def test_convert_fails_when_a_quantized_group_matches_no_const(tmp_path, coreml):
    weight_names[:] = NAMES[:5]  # no FFN consts
    with pytest.raises(ValueError, match="ffn"):
        convert_t5.convert(FakeModel(d_model=D), 3, 5, tmp_path, "fp32", convert_t5.configs.CONFIGS["A4"])


def make_predictor(coreml, peak, tokens):
    """Encoder returns ones; decoder returns `peak` at the next token in `tokens` each call."""
    ct, _ = coreml
    calls = iter(tokens)

    def predict(path, feed):
        if "Encoder" in path:
            return {"last_hidden_state": np.ones((1, 3, D))}
        logits = np.zeros((1, V))
        logits[0, next(calls)] = peak
        return {"logits": logits}

    ct.models.MLModel.predictor = staticmethod(predict)


def fake_model(generated, tied=False):
    model = FakeModel(vocab=V, d_model=D, tied=tied, generated=generated)
    model.logits = _arr(np.zeros((1, 1, V)))
    return model


def run_validate(tmp_path, generated, dec_len=6, tied=False, fq=None):
    model = fake_model(generated, tied)
    convert_t5.validate(model, convert_t5.AutoTokenizer.from_pretrained(), 128, dec_len, tmp_path, fq)


def test_validate_skips_off_macos(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(convert_t5.platform, "system", lambda: "Linux")
    run_validate(tmp_path, (0, 5, 1))
    assert "skipping validation" in capsys.readouterr().out


def test_validate_passes_when_core_ml_matches_pytorch(tmp_path, monkeypatch, coreml, capsys):
    monkeypatch.setattr(convert_t5.platform, "system", lambda: "Darwin")
    make_predictor(coreml, 0.01, [5, 1])  # emits 5, then EOS -> stops early
    run_validate(tmp_path, (0, 5, 1))
    out = capsys.readouterr().out
    assert "Core ML :" in out and "WARNING" not in out


def test_validate_warns_when_greedy_outputs_differ(tmp_path, monkeypatch, coreml, capsys):
    monkeypatch.setattr(convert_t5.platform, "system", lambda: "Darwin")
    make_predictor(coreml, 0.01, [5, 5])  # never emits EOS: runs out of steps
    run_validate(tmp_path, (0, 7, 1), dec_len=3)
    assert "WARNING: greedy outputs differ" in capsys.readouterr().out


def test_validate_fails_when_logits_diverge(tmp_path, monkeypatch, coreml):
    monkeypatch.setattr(convert_t5.platform, "system", lambda: "Darwin")
    make_predictor(coreml, 1.0, [5, 1])
    with pytest.raises(SystemExit, match="validation failed"):
        run_validate(tmp_path, (0, 5, 1))


def test_validate_quant_prints_diffs_and_passes_when_it_matches_fake_quant(tmp_path, monkeypatch, coreml, capsys):
    monkeypatch.setattr(convert_t5.platform, "system", lambda: "Darwin")
    make_predictor(coreml, 1.0, [5, 1])  # logits far from fp32, and greedy differs from fp32: still ok
    run_validate(tmp_path, (0, 7, 1), fq=fake_model((0, 5, 1)))
    out = capsys.readouterr().out
    assert "vs fake-quant: 1.00000" in out and "agrees with PyTorch: False" in out and "agrees with fake-quant: True" in out


def test_validate_quant_fails_when_greedy_differs_from_fake_quant(tmp_path, monkeypatch, coreml):
    monkeypatch.setattr(convert_t5.platform, "system", lambda: "Darwin")
    make_predictor(coreml, 0.01, [5, 1])
    with pytest.raises(SystemExit, match="fake-quant"):
        run_validate(tmp_path, (0, 5, 1), fq=fake_model((0, 7, 1)))


@pytest.fixture
def recorded(monkeypatch):
    calls = []
    monkeypatch.setattr(convert_t5, "convert", lambda *a, **k: calls.append("convert"))
    monkeypatch.setattr(convert_t5, "validate", lambda *a: calls.append("validate"))
    return calls


@pytest.mark.parametrize("extra, expected", [([], ["convert", "validate"]), (["--no-validate"], ["convert"])])
def test_main_writes_tokenizer_meta_and_converts(tmp_path, monkeypatch, recorded, extra, expected):
    monkeypatch.setattr(sys, "argv", ["convert_t5.py", "--out", str(tmp_path), *extra])
    convert_t5.main()
    assert recorded == expected
    meta = json.loads((tmp_path / "t5_tokenizer" / "t5_meta.json").read_text())
    assert meta["prompt"] == convert_t5.PROMPT
    assert meta["latexDecode"][0] == ["@lt", "<"]
    assert (tmp_path / "t5_tokenizer" / "config.json").exists()
    assert meta["keptIds"] is None
    assert meta["precision"] == "fp32" and meta["quant"] is None


def test_load_plain_checkpoint(tmp_path):
    model, tok, model_tok, kept = convert_t5.load(tmp_path)
    assert isinstance(model, FakeModel) and model_tok is tok and kept is None


@pytest.fixture
def pruned(tmp_path, monkeypatch):
    """A folder with spec.json; fake surgery/vocab modules record what load() asks of them."""
    (tmp_path / "spec.json").write_text("{}")
    model = FakeModel(vocab=V)
    monkeypatch.setattr(convert_t5, "T5ForConditionalGeneration", lambda config: model)
    surgery = types.SimpleNamespace(kept=None)
    surgery.load = lambda m, path: surgery.kept
    vocab = types.SimpleNamespace(Remapped=lambda tok, kept, old: ("remapped", tok, kept, old))
    monkeypatch.setitem(sys.modules, "surgery", surgery)
    monkeypatch.setitem(sys.modules, "vocab", vocab)
    return tmp_path, model, surgery


def test_load_pruned_remaps_tokenizer_over_its_full_vocab(pruned):
    path, model, surgery = pruned
    surgery.kept = [0, 1, 2]
    got, tok, model_tok, kept = convert_t5.load(path)
    assert got is model and kept == [0, 1, 2]
    assert model_tok == ("remapped", tok, [0, 1, 2], 127)


def test_load_pruned_without_vocab_pruning_keeps_tokenizer(pruned):
    path, _, _ = pruned
    _, tok, model_tok, kept = convert_t5.load(path)
    assert model_tok is tok and kept is None


def test_main_writes_kept_ids_and_validates_in_model_id_space(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(convert_t5, "load", lambda path: (FakeModel(), FakeTokenizer(), "model_tok", [0, 1, 2, 9]))
    monkeypatch.setattr(convert_t5, "convert", lambda *a: None)
    monkeypatch.setattr(convert_t5, "validate", lambda model, tok, *a: calls.append(tok))
    monkeypatch.setattr(sys, "argv", ["convert_t5.py", "--out", str(tmp_path)])
    convert_t5.main()
    assert calls == ["model_tok"]
    assert json.loads((tmp_path / "t5_tokenizer" / "t5_meta.json").read_text())["keptIds"] == [0, 1, 2, 9]


@pytest.fixture
def main_with_quant(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(convert_t5, "load", lambda path: (FakeModel(), FakeTokenizer(), "model_tok", None))
    monkeypatch.setattr(convert_t5, "convert", lambda *a: seen.update(convert=a[3:]))
    monkeypatch.setattr(convert_t5, "validate", lambda *a: seen.update(fq=a[5]))
    fakequant = types.SimpleNamespace(apply=lambda model, cfg: seen.update(applied=(model, cfg)))
    monkeypatch.setitem(sys.modules, "fakequant", fakequant)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["convert_t5.py", "--out", str(tmp_path), *args])
        convert_t5.main()
        return seen

    return run


def test_main_quant_converts_and_validates_against_a_fake_quant_copy(tmp_path, main_with_quant):
    seen = main_with_quant("--precision", "fp16", "--quant", "A4")
    cfg = convert_t5.configs.CONFIGS["A4"]
    assert seen["convert"] == (tmp_path, "fp16", cfg)
    assert seen["applied"] == (seen["fq"], cfg)
    meta = json.loads((tmp_path / "t5_tokenizer" / "t5_meta.json").read_text())
    assert meta["precision"] == "fp16" and meta["quant"] == "A4"


def test_main_quant_without_validation_skips_the_fake_quant_copy(main_with_quant):
    seen = main_with_quant("--quant", "A1", "--no-validate")
    assert "applied" not in seen and "fq" not in seen


@pytest.mark.parametrize("bad", ["A0", "B1", "B3", "Z9"])
def test_main_rejects_non_a_configs(main_with_quant, bad):
    with pytest.raises(SystemExit):
        main_with_quant("--quant", bad)


@pytest.fixture
def gptq_ckpt(tmp_path, monkeypatch):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "gptq.json").write_text(json.dumps({"config": "B2"}))
    restored = []
    monkeypatch.setitem(sys.modules, "gptq", types.SimpleNamespace(restore=lambda m, p: restored.append(p)))
    return ckpt, restored


def test_main_gptq_restores_buffers_and_quantizes_only_embed_and_lm_head(tmp_path, main_with_quant, gptq_ckpt):
    ckpt, restored = gptq_ckpt
    seen = main_with_quant("--model", str(ckpt))
    cfg = {**convert_t5.configs.CONFIGS["B2"], "attn": None, "ffn": None}
    assert restored == [str(ckpt)]
    assert seen["convert"] == (tmp_path, "fp32", cfg) and seen["applied"] == (seen["fq"], cfg)
    assert json.loads((tmp_path / "t5_tokenizer" / "t5_meta.json").read_text())["quant"] == "B2"


def test_main_gptq_rejects_quant_flag(main_with_quant, gptq_ckpt):
    with pytest.raises(SystemExit):
        main_with_quant("--model", str(gptq_ckpt[0]), "--quant", "A3")


def test_runs_as_script(tmp_path, monkeypatch, coreml):
    monkeypatch.setattr(sys, "argv", ["convert_t5.py", "--out", str(tmp_path), "--no-validate"])
    runpy.run_module("convert_t5", run_name="__main__")
    assert len(coreml[1]) == 2
