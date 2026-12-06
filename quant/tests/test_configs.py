import pytest

import configs
from configs import CONFIGS, GROUPS, group_of, needs_ios18, spec_for


def test_group_of_tiny_t5(model):
    got = {n: group_of(n) for n, _ in model.named_parameters(remove_duplicate=False)}
    assert got["shared.weight"] == "embed"
    assert got["encoder.embed_tokens.weight"] == "embed"
    assert got["lm_head.weight"] == "lm_head"
    assert got["encoder.block.0.layer.0.SelfAttention.q.weight"] == "attn"
    assert got["decoder.block.0.layer.1.EncDecAttention.o.weight"] == "attn"
    assert got["encoder.block.0.layer.1.DenseReluDense.wi_0.weight"] == "ffn"
    assert got["decoder.block.1.layer.2.DenseReluDense.wo.weight"] == "ffn"
    assert got["encoder.block.0.layer.0.layer_norm.weight"] is None
    assert got["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] is None
    assert set(got.values()) == {*GROUPS, None}


def test_group_of_non_gated_and_decoder_embed():
    assert group_of("encoder.block.0.layer.1.DenseReluDense.wi.weight") == "ffn"
    assert group_of("decoder.embed_tokens.weight") == "embed"


def test_threshold_testable(model):
    big = [n for n, p in model.named_parameters() if p.numel() >= configs.WEIGHT_THRESHOLD]
    assert any(group_of(n) == "ffn" for n in big)
    assert any(p.numel() < configs.WEIGHT_THRESHOLD for p in model.parameters())


@pytest.mark.parametrize("cid", [c for c in CONFIGS if c != "B3"])
def test_configs_resolve(cid):
    for g in GROUPS:
        spec = spec_for(CONFIGS[cid], g)
        assert spec is None or spec["kind"] in ("linear", "palettize")


def test_spec_for_resolution():
    assert spec_for(CONFIGS["A4"], "attn") == {"kind": "linear", "bits": 4, "granularity": "per_block", "block_size": 32}
    assert spec_for(CONFIGS["A4"], "embed")["bits"] == 8
    assert spec_for(CONFIGS["A3"], "ffn")["bits"] == 4
    assert spec_for(CONFIGS["A5"], "ffn")["kind"] == "palettize"
    assert spec_for(CONFIGS["A5"], "attn")["bits"] == 8
    assert spec_for(CONFIGS["A0"], "ffn") is None
    assert spec_for(CONFIGS["A0"], "embed") is None
    assert CONFIGS["B1"]["calibrated"] == "gptq" and CONFIGS["B2"]["calibrated"] == "gptq"


def test_needs_ios18():
    assert not needs_ios18(CONFIGS["A0"])
    assert not needs_ios18(CONFIGS["A1"])
    assert needs_ios18(CONFIGS["A2"])
    assert needs_ios18(CONFIGS["A3"])
    assert needs_ios18(CONFIGS["A4"])
    assert needs_ios18(CONFIGS["A5"])
    assert needs_ios18({"body": {"kind": "linear", "bits": 4, "granularity": "per_channel"}})
    assert needs_ios18({**CONFIGS["B2"], "attn": None, "ffn": None})


def test_b3_placeholder_raises():
    with pytest.raises(ValueError):
        spec_for(CONFIGS["B3"], "attn")
    with pytest.raises(ValueError):
        needs_ios18(CONFIGS["B3"])
