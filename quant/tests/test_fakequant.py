import pytest
import torch

import configs
import fakequant
from conftest import logits
from transformers import T5Config, T5ForConditionalGeneration

I8 = configs.CONFIGS["A1"]["body"]
B4 = configs.CONFIGS["A3"]["body"]
I4 = {"kind": "linear", "bits": 4, "granularity": "per_channel"}
PAL = {"kind": "palettize", "bits": 4, "granularity": "per_tensor"}


@pytest.fixture
def big():
    """Tiny T5 whose embeddings and FFN weights exceed WEIGHT_THRESHOLD (conftest's model is below it)."""
    torch.manual_seed(0)
    cfg = T5Config(vocab_size=160, d_model=32, d_kv=8, d_ff=96, num_layers=1, num_decoder_layers=1, num_heads=4,
                   relative_attention_num_buckets=8, feed_forward_proj="gated-gelu", tie_word_embeddings=False,
                   pad_token_id=0, eos_token_id=1, decoder_start_token_id=0)
    return T5ForConditionalGeneration(cfg).eval()


def test_int8_per_channel_exact():
    w = torch.tensor([[127.0, -63.5, 0.5, 0.0], [2.0, 1.0, -2.0, 0.4]])
    dq = fakequant.quantize_tensor(w, I8)
    # row 0: scale 1 -> 0.5 rounds half to even to 0, -63.5 to -64; row 1: scale 2/127
    assert dq[0].tolist() == [127.0, -64.0, 0.0, 0.0]
    s = 2.0 / 127
    assert torch.allclose(dq[1], torch.tensor([127 * s, 64 * s, -127 * s, round(0.4 / s) * s]), atol=1e-6)


def test_int4_per_channel_exact():
    w = torch.tensor([[7.0, -3.4, 0.6, -7.0]])
    assert fakequant.quantize_tensor(w, I4).tolist() == [[7.0, -3.0, 1.0, -7.0]]


def test_per_block_exact():
    spec = {"kind": "linear", "bits": 4, "granularity": "per_block", "block_size": 2}
    w = torch.tensor([[7.0, 1.0, 0.7, 0.2]])  # block scales 1 and 0.1
    assert torch.allclose(fakequant.quantize_tensor(w, spec), torch.tensor([[7.0, 1.0, 0.7, 0.2]]))
    assert fakequant.quantize_tensor(w, {**spec, "block_size": 4}).tolist() == [[7.0, 1.0, 1.0, 0.0]]


def test_per_block_indivisible_untouched():
    w = torch.randn(4, 6)
    assert torch.equal(fakequant.quantize_tensor(w, B4), w)


def test_zero_block_stays_zero():
    assert fakequant.quantize_tensor(torch.zeros(2, 32), B4).eq(0).all()


@pytest.mark.parametrize("spec", [I8, I4, B4])
def test_error_bound_and_idempotent(spec):
    w = torch.randn(8, 64)
    dq = fakequant.quantize_tensor(w, spec)
    bs = spec.get("block_size", 64)
    scale = (w.reshape(8, -1, bs).abs().amax(-1, keepdim=True) / (2 ** (spec["bits"] - 1) - 1))
    assert ((w - dq).reshape(8, -1, bs).abs() <= scale / 2 + 1e-6).all()
    assert torch.allclose(fakequant.quantize_tensor(dq, spec), dq, atol=1e-6)


def test_palettize_unique_values():
    w = torch.randn(64, 64)
    dq = fakequant.quantize_tensor(w, PAL)
    assert dq.unique().numel() <= 16
    assert (dq - w).abs().mean() < w.abs().mean() / 4
    assert fakequant.quantize_tensor(dq, PAL).unique().numel() <= 16  # k-means re-run is not exactly idempotent


def test_palettize_few_distinct_values():
    w = torch.tensor([1.0, 2.0] * 32).reshape(8, 8)
    assert torch.allclose(fakequant.quantize_tensor(w, PAL), w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_palettize_on_cuda():
    w = torch.randn(64, 64, device="cuda")
    assert fakequant.quantize_tensor(w, PAL).device == w.device


def test_a0_noop(big):
    before = logits(big)
    assert fakequant.apply(big, configs.CONFIGS["A0"]) == {}
    assert torch.equal(logits(big), before)


def test_threshold_skip(big):
    rep = fakequant.apply(big, configs.CONFIGS["A1"])
    assert not any("layer_norm" in n or "relative_attention_bias" in n for n in rep)
    assert all(big.get_parameter(n).numel() > configs.WEIGHT_THRESHOLD for n in rep)
    assert "encoder.block.0.layer.0.SelfAttention.q.weight" not in rep  # 32x32 = 1024 elements
    assert "encoder.block.0.layer.1.DenseReluDense.wi_0.weight" in rep  # 96x32 = 3072
    edge = torch.nn.Module()  # exactly 2048 elements: coremltools needs size > threshold
    edge.lm_head = torch.nn.Linear(32, 64, bias=False)
    assert fakequant.apply(edge, configs.CONFIGS["A1"]) == {}


def test_group_selection(big):
    rep = fakequant.apply(big, configs.CONFIGS["A4"])
    assert {r["group"] for r in rep.values()} <= {"embed", "lm_head", "ffn"}
    assert rep["shared.weight"]["spec"]["bits"] == 8 and rep["lm_head.weight"]["spec"]["bits"] == 8
    ffn = [r for r in rep.values() if r["group"] == "ffn"]
    assert ffn and all(r["spec"]["bits"] == 4 for r in ffn)


def test_shared_embedding_once_and_calibrated(big):
    rep = fakequant.apply(big, configs.CONFIGS["B1"])
    assert list(rep).count("shared.weight") == 1 and "decoder.embed_tokens.weight" not in rep
    assert all(r["calibrated"] == "gptq" for r in rep.values())
    assert big.encoder.embed_tokens.weight is big.decoder.embed_tokens.weight
    assert rep["shared.weight"]["shape"] == (160, 32)


def test_palettize_config_and_generate(big):
    rep = fakequant.apply(big, configs.CONFIGS["A5"])
    assert any(r["spec"]["kind"] == "palettize" for r in rep.values())
    out = big.generate(torch.tensor([[5, 6, 7, 1]]), max_new_tokens=4, do_sample=False)
    assert out.shape[0] == 1
