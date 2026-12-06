"""T5 adapter for the NanoQuant port (the upstream wrappers are decoder-only).

Quantized: attention q, k, v, o (self and cross) and FFN wi/wi_0/wi_1/wo in every encoder and decoder block (picked
with configs.group_of). Embeddings, lm_head, layer norms and the relative position bias are untouched.
Two calibration streams: encoder blocks see the embedded inputs; decoder blocks see the teacher-forced target
embeddings plus the full-precision encoder output (recorded from a teacher pass, as the cross-attention keys/values).
Block target = the full-precision block's output on the full-precision stream; the student stream is the output of
the already-quantized previous blocks. Then KL on the decoder logits tunes the scales.
"""
import copy
import time

import torch
import torch.nn as nn

import configs

from . import recon
from .linear import NanoQuantLinear
from .stats import collect_stats, shrink


def target_linears(model):
    return {
        n: m for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and configs.group_of(n + ".weight") in ("attn", "ffn")
    }


def rank_for(out_features, in_features, bpw):
    """Largest multiple of 32 (min 32, max min(shape)) whose factors plus two fp16 scale vectors fit `bpw`:
    bpw * out * in = (rank + 16) * (out + in)."""
    rank = int(bpw * out_features * in_features / (out_features + in_features) - 16) // 32 * 32
    return min(max(rank, 32), out_features, in_features)


@torch.no_grad()
def capture(model, samples):
    """Teacher-forced pass per sample; {block: [(hidden input, kwargs)]} exactly as T5Stack calls each block."""
    blocks = [*model.encoder.block, *model.decoder.block]
    cache = {b: [] for b in blocks}
    handles = [
        b.register_forward_pre_hook(lambda m, a, kw: cache[m].append((a[0], dict(kw))), with_kwargs=True)
        for b in blocks
    ]
    try:
        model.eval()
        logits = [model(**enc, labels=labels, use_cache=False).logits for enc, labels in samples]
    finally:
        for h in handles:
            h.remove()
    return cache, logits


def _quantize_block(block, prefix, inputs, targets, kwargs, stats, bpw, cfg):
    names = [n for n, m in block.named_modules() if isinstance(m, nn.Linear)]
    importance = stats["o_norm"][prefix + next(n for n in names if n.endswith("DenseReluDense.wo"))]
    ranks = {}
    for name in names:
        if cfg["tune_nonfact"]:
            recon.tune_nonfact(block, inputs, targets, kwargs, importance, cfg)
        lin = block.get_submodule(name)
        rank = ranks[prefix + name] = rank_for(lin.out_features, lin.in_features, bpw)
        new = recon.factorize_and_replace(block, name, rank, stats["i_norm"][prefix + name],
                                          stats["o_norm"][prefix + name], cfg, train=cfg["tune_fact"])
        if cfg["tune_fact"]:
            recon.tune_fact(block, new, inputs, targets, kwargs, importance, cfg)
    return ranks


def _progress(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def quantize(fp_model, samples, bpw, cfg=None):
    """NanoQuant-quantize a copy of `fp_model`; returns (dense fp32 model with reconstructed weights, ranks).
    `samples` are (encoded inputs, labels) pairs; `ranks` maps full linear name -> rank."""
    cfg = {**recon.DEFAULTS, **(cfg or {})}
    fp_model.eval().requires_grad_(False)
    model = copy.deepcopy(fp_model)
    cache, teacher_logits = capture(fp_model, samples)
    stats = shrink(collect_stats(fp_model, samples, target_linears(fp_model)), cfg["shrinkage"])
    ranks = {}
    for stack in ("encoder", "decoder"):
        fp_blocks, q_blocks = getattr(fp_model, stack).block, getattr(model, stack).block
        stream = [h for h, _ in cache[fp_blocks[0]]]
        for i, (fb, qb) in enumerate(zip(fp_blocks, q_blocks)):
            _progress(f"{stack} block {i + 1}/{len(fp_blocks)}")
            kwargs = [k for _, k in cache[fb]]
            with torch.no_grad():
                targets = [fb(h, **k)[0] for h, k in cache[fb]]
            ranks.update(_quantize_block(qb, f"{stack}.block.{i}.", stream, targets, kwargs, stats, bpw, cfg))
            with torch.no_grad():
                stream = [qb(h, **k)[0] for h, k in zip(stream, kwargs)]
    if cfg["tune_model"]:
        _progress("distilling scales")
        recon.kd_tune_scales(model, samples, teacher_logits, cfg)
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, NanoQuantLinear):
                setattr(parent, child_name, child.dense())
    return model, ranks
