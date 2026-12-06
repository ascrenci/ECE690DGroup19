"""NanoQuant port: ADMM, module, statistics, bit accounting, T5 adapter, CLI (tiny random T5, CPU)."""
import json
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import metrics
from nanoquant import admm, bits, recon, run, stats
from nanoquant import t5 as nqt5
from nanoquant.linear import NanoQuantLinear, binary_ste

FAST = {"nonfact_epochs": 1, "fact_epochs": 1, "admm_outer_iters": 3, "model_kd_epochs": 1}


@pytest.fixture
def samples(tok, rows):
    return [next(metrics.batches(tok, [r], batch_size=1)) for r in rows[:2]]


def weighted_err(W, f):
    U, V = binary_ste(f["A"].mT), binary_ste(f["B"])
    W_hat = (U @ V) * f["scale_post"].view(-1, 1) * f["scale_pre"]
    return ((W - W_hat).square() * torch.ones(W.shape[0], 1) * torch.linspace(0.5, 2, W.shape[1])).sum().item()


def test_admm_init_beats_random_binary():
    torch.manual_seed(0)
    W = torch.randn(24, 40)
    i_norm, o_norm = torch.linspace(0.5, 2, 40), torch.ones(24)
    random_err = sum(weighted_err(W, admm.factorize_admm_nanoquant(W, i_norm, o_norm, 8, 0)) for _ in range(5))
    admm_err = sum(weighted_err(W, admm.factorize_admm_nanoquant(W, i_norm, o_norm, 8, 30)) for _ in range(5))
    assert admm_err < random_err


@pytest.mark.parametrize("shape", [(24, 40), (40, 24)])
def test_factor_shapes_match_rank(shape):
    out, inp = shape
    f = admm.factorize_admm_nanoquant(torch.randn(*shape), torch.ones(inp), torch.ones(out), 8, 2,
                                      is_transpose=out < inp)
    assert f["A"].shape == (8, out) and f["B"].shape == (8, inp)
    assert f["A_latent"].shape == (8, out) and f["B_latent"].shape == (8, inp)
    assert f["scale_pre"].shape == (1, inp) and f["scale_post"].shape == (1, out)
    assert f["W_final"].shape == shape


def test_admm_solve_falls_back_when_cholesky_fails(monkeypatch):
    X, Y = torch.randn(10, 3), torch.randn(10, 4)
    expected = admm._admm_solve_step(X, Y, torch.zeros(3, 4), torch.zeros(3, 4), 0.1, 0.1)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", lambda a, upper: (None, torch.tensor(1)))
    got = admm._admm_solve_step(X, Y, torch.zeros(3, 4), torch.zeros(3, 4), 0.1, 0.1)
    assert torch.allclose(got, expected, atol=1e-4)


def test_linear_ste_finalize_and_dense():
    f = admm.factorize_admm_nanoquant(torch.randn(6, 10), torch.ones(10), torch.ones(6), 4, 2)
    lin = NanoQuantLinear(f)
    x = torch.randn(2, 3, 10)
    lin(x).sum().backward()
    assert lin.V.grad is not None and lin.scale_pre.grad is not None
    lin.finalize()
    assert set(lin.V.unique().tolist()) <= {-1.0, 1.0} and not lin.V.requires_grad
    assert torch.allclose(lin.dense()(x), lin(x), atol=1e-5)
    frozen = NanoQuantLinear(f, train=False)
    assert not frozen.do_train and torch.allclose(frozen(x).abs().sum(), frozen(x).abs().sum())
    assert binary_ste(torch.tensor([0.0, -2.0, 3.0])).tolist() == [1.0, -1.0, 1.0]


def test_rank_for():
    assert nqt5.rank_for(512, 1024, 1.0) == 320
    assert nqt5.rank_for(512, 192, 0.55) == 32  # floor of 32
    assert nqt5.rank_for(512, 2048, 1.0) == 384
    assert nqt5.rank_for(16, 128, 2.0) == 16  # capped by the smaller dim
    assert nqt5.rank_for(512, 256, 100.0) == 256


def test_bits_known_shapes(model):
    assert bits.matrix_bits(512, 1024, 320) == (320 + 16) * 1536
    ranks = {"encoder.block.0.layer.0.SelfAttention.q": 8}
    s = bits.summary(model, ranks)
    assert s["body_bpw"] == bits.matrix_bits(16, 16, 8) / 256
    n_embed = sum(p.numel() for n, p in model.named_parameters() if n in ("shared.weight", "lm_head.weight"))
    assert s["by_group"]["embed"]["bits"] == model.shared.weight.numel() * 16
    assert s["by_group"]["lm_head"]["params"] == n_embed - model.shared.weight.numel()
    assert "other" in s["by_group"]
    assert bits.summary(model, ranks, embed_bits=8)["total_bytes"] < s["total_bytes"]
    assert s["total_bytes"] == sum(g["bits"] for g in s["by_group"].values()) / 8


def test_collect_stats_and_shrink(model, samples):
    linears = nqt5.target_linears(model)
    st = stats.collect_stats(model, samples, linears)
    for n, m in linears.items():
        assert st["i_norm"][n].shape == (m.in_features,) and st["o_norm"][n].shape == (m.out_features,)
        assert (st["i_norm"][n] > 0).all() and (st["o_norm"][n] > 0).all()
    assert all(p.requires_grad for p in model.parameters())  # flags restored
    flat = stats.shrink(st, 1.0)
    n = next(iter(linears))
    assert torch.allclose(flat["i_norm"][n], st["i_norm"][n].mean().expand_as(st["i_norm"][n]))


def test_online_hook_rescales_on_growing_clip():
    st = {"i_norm": {"l": torch.zeros(2)}, "o_norm": {}}
    state = {("l", "i_norm"): None}
    small, big = torch.ones(1, 1000, 2), torch.ones(1, 1000, 2) * 10
    for x in (small, big, small):
        stats._online_hook(None, (x,), None, "l", st, state, True)
    assert state[("l", "i_norm")] > 10 and (st["i_norm"]["l"] > 0).all()


def test_target_linears_only_attn_and_ffn(model):
    names = set(nqt5.target_linears(model))
    assert not any("lm_head" in n or "relative" in n for n in names)
    assert len(names) == 2 * 4 + 2 * 8 + 2 * 3 + 2 * 3  # enc attn + dec self/cross attn + enc/dec ffn (gated: 3)
    assert "decoder.block.0.layer.1.EncDecAttention.k" in names


def test_decoder_stream_gets_encoder_output(model, samples):
    cache, logits = nqt5.capture(model, samples)
    enc, labels = samples[0]
    with torch.no_grad():
        enc_out = model.encoder(**enc).last_hidden_state
    for blk in model.decoder.block:
        assert torch.allclose(cache[blk][0][1]["encoder_hidden_states"], enc_out, atol=1e-5)
    assert all(k["encoder_hidden_states"] is None for _, k in cache[model.encoder.block[0]])
    assert len(logits) == len(samples) and len(cache[model.decoder.block[1]]) == len(samples)
    assert not model.encoder.block[0]._forward_pre_hooks


@pytest.mark.parametrize("cfg", [
    FAST,
    {**FAST, "tune_nonfact": False, "tune_fact": False, "tune_model": False},
])
def test_quantize_end_to_end(model, tok, samples, cfg, capsys):
    before = {n: p.clone() for n, p in model.named_parameters()}
    q, ranks = nqt5.quantize(model, samples, 1.0, cfg)
    log = capsys.readouterr().out
    assert "encoder block 1/" in log and "decoder block 1/" in log
    assert ("distilling scales" in log) == cfg.get("tune_model", True)
    targets = set(nqt5.target_linears(model))
    assert set(ranks) == targets
    for n, p in model.named_parameters():  # input model untouched
        assert torch.equal(p, before[n])
    changed = {n for n, p in q.named_parameters() if not torch.equal(p, before[n])}
    assert changed == {n + ".weight" for n in targets}  # only the listed modules change
    assert not any(isinstance(m, NanoQuantLinear) for m in q.modules())
    assert all(type(q.get_submodule(n)) is nn.Linear for n in targets)
    out = q.generate(**samples[0][0], max_new_tokens=4, do_sample=False)
    assert out.shape[0] == 1 and out.shape[1] >= 1


def test_block_tuning_lowers_loss(model, samples):
    cfg = {**recon.DEFAULTS, "nonfact_lr": 1e-2, "nonfact_epochs": 3, "nonfact_batch_size": 1}
    cache, _ = nqt5.capture(model, samples)
    blk = model.encoder.block[0]
    kw = [k for _, k in cache[blk]]
    ins = [h for h, _ in cache[blk]]
    tgt = [torch.zeros_like(blk(h, **k)[0]) for h, k in zip(ins, kw)]  # arbitrary target to fit
    imp = torch.ones(16)
    first = recon.tune_nonfact(blk, ins, tgt, kw, imp, {**cfg, "nonfact_epochs": 1})
    last = recon.tune_nonfact(blk, ins, tgt, kw, imp, cfg)
    assert last < first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_quantize_on_cuda(model, samples):
    model.to("cuda")
    samples = [(enc.to("cuda"), labels.to("cuda")) for enc, labels in samples]
    q, _ = nqt5.quantize(model, samples, 1.0, FAST)
    assert all(p.is_cuda for p in q.parameters())


def test_run_main(monkeypatch, tmp_path, model, tok, rows, capsys):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("train.jsonl", "eval.jsonl"):
        (data / name).write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(run.convert_t5, "load", lambda path: (model, tok, tok, None))
    seen = {}

    def record(m, tk, eval_rows, **kw):
        seen.update(kw, model=m, n_eval=len(eval_rows))
        return {"id": kw["variant_id"], **kw["extra"]}

    monkeypatch.setitem(sys.modules, "calib", types.SimpleNamespace(load=lambda path, train: train))
    monkeypatch.setitem(sys.modules, "evaluate", types.SimpleNamespace(record=record))
    out = tmp_path / "out"
    rec = run.main(["--checkpoint", "ck", "--checkpoint-id", "R1", "--target-bpw", "1.0", "--calib", "c.json",
                    "--data", str(data), "--out", str(out), "--num-calib", "2", "--nonfact-epochs", "1",
                    "--fact-epochs", "1", "--admm-outer-iters", "2", "--kd-epochs", "1"])
    assert rec["id"] == "R1-C2-nanoquant-sim" and seen["mode"] == "nanoquant-sim" and seen["calibrated"]
    assert seen["n_eval"] == 3 and rec["calibration"]["samples"] == 2
    assert "evaluating on 3 rows" in capsys.readouterr().out
    assert json.loads((out / "R1-C2-nanoquant-sim.json").read_text())["bits"]["body_bpw"] > 0
    run.main(["--checkpoint", "ck", "--checkpoint-id", "R1", "--target-bpw", "1.3", "--calib", "c.json",
              "--data", str(data), "--out", str(out), "--num-calib", "1", "--nonfact-epochs", "1",
              "--fact-epochs", "1", "--admm-outer-iters", "1", "--kd-epochs", "1"])
    assert seen["cfg_id"] == "C-1.3"


def test_run_as_script(monkeypatch):
    import runpy
    monkeypatch.setattr(sys, "argv", ["nanoquant.run", "--help"])
    with pytest.raises(SystemExit) as e:
        runpy.run_module("nanoquant.run", run_name="__main__")
    assert e.value.code == 0
