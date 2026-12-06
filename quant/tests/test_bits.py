import pytest

import bits
import configs
from configs import CONFIGS

I8 = {"kind": "linear", "bits": 8, "granularity": "per_channel"}
B4 = {"kind": "linear", "bits": 4, "granularity": "per_block", "block_size": 32}
P6 = {"kind": "palettize", "bits": 6, "granularity": "per_tensor"}


def test_unquantized_and_threshold_edge():
    assert bits.tensor_bits((64, 32), None) == 2048 * 32
    assert bits.tensor_bits((2048,), I8) == 2048 * 32  # exactly at the threshold stays unquantized
    assert bits.tensor_bits((1, 2049), I8, base_bits=16) == 2049 * 8 + 16  # just over it is quantized


def test_per_channel():
    assert bits.tensor_bits((128, 32), I8) == 4096 * 8 + 128 * 16
    assert bits.tensor_bits((128, 32), I8, scale_bits=32) == 4096 * 8 + 128 * 32


def test_per_block_ceil():
    assert bits.tensor_bits((128, 32), B4) == 4096 * 4 + 128 * 1 * 16
    assert bits.tensor_bits((40, 100), B4) == 4000 * 4 + 40 * 4 * 16  # ceil(100/32) = 4


def test_palettize():
    assert bits.tensor_bits((128, 32), P6) == 4096 * 6 + 64 * 16


def expected(model, cfg):
    tot = {}
    for n, p in model.named_parameters():
        g = configs.group_of(n)
        tot[g] = tot.get(g, 0) + bits.tensor_bits(tuple(p.shape), None if g is None else configs.spec_for(cfg, g))
    return tot


@pytest.mark.parametrize("cid", ["A1", "A3", "A4", "A5"])
def test_summary(model, cid):
    s = bits.summary(model, CONFIGS[cid])
    tot = expected(model, CONFIGS[cid])
    numel = {g: sum(p.numel() for n, p in model.named_parameters() if configs.group_of(n) == g) for g in ("attn", "ffn")}
    assert s["body_bpw"] == pytest.approx((tot["attn"] + tot["ffn"]) / (numel["attn"] + numel["ffn"]))
    assert s["total_bytes"] == sum(tot.values()) / 8
    assert s["by_group"]["embed"] == tot["embed"] / 8
    assert s["by_group"]["None"] == tot[None] / 8
    assert s["coreml_total_bytes"] == s["total_bytes"] + tot["embed"] / 8
    assert bits.summary(model, CONFIGS[cid], embed_copies=3)["coreml_total_bytes"] == s["total_bytes"] + tot["embed"] / 4


def test_summary_counts_tied_weight_once(model):
    assert sum(1 for n, _ in model.named_parameters() if configs.group_of(n) == "embed") == 1
