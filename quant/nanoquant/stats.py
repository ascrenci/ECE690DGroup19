# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Ported from SamsungLabs/NanoQuant src/nanoquant/core/importance.py (trimmed: the default "online" strategy only;
# T5 seq2seq loss instead of the causal-LM loss; the true-Fisher, two-phase, DBF and offload paths are dropped).
from functools import partial

import torch

GRAD_SCALE_FACTOR = 1e6  # keeps tiny output gradients out of underflow
PERCENTILE = 0.999  # robust max: ignores outlier tokens


def _robust_tau(norms):
    k = max(1, int(norms.numel() * (1.0 - PERCENTILE)))
    return torch.topk(norms.reshape(-1), k).values[-1]


def _online_hook(module, inputs, outputs, name, stats, state, is_forward):
    """Accumulate the clipped mean square of the layer input (forward) or output gradient (backward)."""
    key = "i_norm" if is_forward else "o_norm"
    x = (inputs[0] if is_forward else outputs[0]).detach().flatten(0, -2).float()
    if not is_forward:
        x = x * GRAD_SCALE_FACTOR
    norms = torch.norm(x, dim=1, keepdim=True)
    tau = _robust_tau(norms)
    gmax = state[(name, key)]
    if gmax is None:
        gmax = tau
    elif tau > gmax:  # running max grew: rescale what was accumulated under the old clip level
        stats[key][name].mul_((tau / (gmax + 1e-8)).square())
        gmax = tau
    state[(name, key)] = gmax
    update = (x * torch.clamp(gmax / (norms + 1e-8), max=1.0)).square().mean(dim=0)
    if not is_forward:
        update = update / GRAD_SCALE_FACTOR
    stats[key][name].add_(update)


def collect_stats(model, samples, linears):
    """Diagonal input / output-gradient second moments of every linear in `linears` ({name: nn.Linear}),
    averaged over `samples` ((encoded inputs, labels) pairs, teacher-forced seq2seq loss)."""
    stats = {"i_norm": {}, "o_norm": {}}
    state = {}
    handles = []
    for n, m in linears.items():
        stats["i_norm"][n] = torch.zeros(m.in_features, device=m.weight.device)
        stats["o_norm"][n] = torch.zeros(m.out_features, device=m.weight.device)
        state[(n, "i_norm")] = state[(n, "o_norm")] = None
        handles.append(m.register_forward_hook(partial(_online_hook, name=n, stats=stats, state=state, is_forward=True)))
        handles.append(
            m.register_full_backward_hook(partial(_online_hook, name=n, stats=stats, state=state, is_forward=False)))
    model.eval()
    flags = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(True)  # backward hooks need a graph; only the hooks read the gradients
    try:
        for enc, labels in samples:
            model(**enc, labels=labels, use_cache=False).loss.backward()
            model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()
        for p, f in zip(model.parameters(), flags):
            p.requires_grad_(f)
    return {k: {n: v / len(samples) for n, v in stats[k].items()} for k in stats}


def shrink(stats, shrinkage):
    """H <- (1 - s) H + s mean(H), per layer (covariance shrinkage)."""
    return {k: {n: (1 - shrinkage) * v + shrinkage * v.mean() for n, v in d.items()} for k, d in stats.items()}
