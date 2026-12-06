import json
import sys
import types

import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

import configs
import convert_t5
import gptq
import surgery

B4 = {"kind": "linear", "bits": 4, "granularity": "per_block", "block_size": 32}
CFG = {"body": B4, "embed": {"kind": "linear", "bits": 8, "granularity": "per_channel"}, "lm_head": None,
       "calibrated": "gptq"}


@pytest.fixture
def big(make_model):  # d_model 64 so block size 32 divides every input width
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=64, d_model=64, d_kv=16, d_ff=128, num_layers=2, num_decoder_layers=2, num_heads=4,
                   relative_attention_num_buckets=8, feed_forward_proj="gated-gelu", tie_word_embeddings=False,
                   pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
    return T5ForConditionalGeneration(cfg).eval()


@pytest.fixture(autouse=True)
def fake_fakequant(monkeypatch):
    """Stand-in for WP4's fakequant: int8 per-row grid."""
    def quantize_tensor(w, spec):
        s = w.abs().amax(-1, keepdim=True) / 127
        return (w / s).round() * s

    monkeypatch.setitem(sys.modules, "fakequant", types.SimpleNamespace(quantize_tensor=quantize_tensor))


def bufs(model):
    return {k: v.clone() for k, v in model.state_dict().items() if gptq.TAG in k and "metadata" not in k}


def test_compress_quantizes_body_with_buffers_and_plain_model(big, tok, rows):
    emb_before = big.shared.weight.clone()
    out = gptq.compress(big, tok, rows, CFG)
    assert out is big and isinstance(big.encoder.block[0], type(T5ForConditionalGeneration(big.config).encoder.block[0]))
    q = big.decoder.block[0].layer[1].EncDecAttention.q
    assert q.weight.shape[1] == 64
    levels = q.weight.detach().reshape(64, 2, 32)
    scale = dict(q.named_buffers())[f"{gptq.TAG}/weight/quantization_scale"].reshape(64, 2, 1)
    assert torch.allclose((levels / scale).round() * scale, levels, atol=1e-5)
    assert all(row.unique().numel() <= 16 for blk in levels for row in blk)
    assert len(bufs(big)) == 4 * (2 * (4 + 3) + 2 * (8 + 3))  # 4 buffers per Linear: encoder 7, decoder 11 per block
    assert not torch.equal(big.shared.weight, emb_before)  # data-free int8 embed
    assert big.config.use_cache


def test_compress_rejects_non_gptq_and_unsupported_and_skipped(big, tok, rows, make_model):
    with pytest.raises(ValueError, match="not a GPTQ"):
        gptq.compress(big, tok, rows, configs.CONFIGS["A3"])
    with pytest.raises(ValueError, match="cannot do palettize"):
        gptq.compress(big, tok, rows, {"body": {"kind": "palettize", "bits": 6, "granularity": "per_tensor"},
                                       "calibrated": "gptq"})
    with pytest.raises(ValueError, match="skipped"):  # d_model 16 is not divisible by block size 32
        gptq.compress(make_model(), tok, rows, CFG)
    assert not any(k for k in bufs(big))  # failed passes left the model untouched and unwrapped


def test_save_load_restore_round_trip_keeps_scales(big, tok, rows, tmp_path):
    gptq.compress(big, tok, rows, CFG)
    expected, weights = bufs(big), {k: v.clone() for k, v in big.state_dict().items() if gptq.TAG not in k}
    gptq.save(big, tmp_path / "o", "B1", "calib.json", tok)
    assert json.loads((tmp_path / "o/gptq.json").read_text()) == {"config": "B1", "calibration": "calib.json",
                                                                   "coremltools": "8.1"}
    model, _, _, kept = convert_t5.load(tmp_path / "o")
    assert kept is None and not bufs(model)  # load drops the buffers
    gptq.restore(model, tmp_path / "o")
    got = bufs(model)
    assert got.keys() == expected.keys() and all(torch.equal(got[k], expected[k]) for k in got)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in weights.items())


def test_pruned_vocab_keeps_kept_ids(big, tok, rows, tmp_path):
    kept = list(range(20))
    surgery.prune_vocab(big, torch.tensor(kept))
    big.config.vocab_size = 20
    gptq.save(big, tmp_path / "p", "B1", "c.json", tok, kept)
    model, _, model_tok, got = convert_t5.load(tmp_path / "p")
    assert got == kept and model.config.vocab_size == 20 and model_tok is not tok


def test_main_wires_load_calib_compress_save(big, tok, rows, tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text(json.dumps(rows[0]) + "\n")
    seen = {}
    monkeypatch.setitem(sys.modules, "calib", types.SimpleNamespace(
        load=lambda path, train: seen.update(path=path, train=train) or rows))
    monkeypatch.setattr(convert_t5, "load", lambda p: (big, tok, tok, None))
    gptq.main(["--checkpoint", "ck", "--config", "B1", "--calib", "c.json", "--data", str(data),
               "--out", str(tmp_path / "out")])
    assert seen["train"] == [rows[0]] and (tmp_path / "out/gptq.json").exists()
    with pytest.raises(SystemExit):
        gptq.main(["--checkpoint", "ck", "--config", "A3", "--calib", "c", "--out", "o"])


def test_script_entrypoint(monkeypatch):
    import runpy
    monkeypatch.setattr(sys, "argv", ["gptq.py"])
    with pytest.raises(SystemExit):
        runpy.run_path(gptq.__file__, run_name="__main__")
