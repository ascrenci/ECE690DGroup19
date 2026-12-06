# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Ported from SamsungLabs/NanoQuant src/nanoquant/core/compress_block.py and compress_model.py (trimmed: generic
# block / model tuning, CPU, per-sample kwargs; the decoder-only block loop lives in t5.py instead).
import math
import random
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .admm import factorize_admm_nanoquant
from .linear import NanoQuantLinear

# Upstream README / CLI defaults. num_calib_samples is len(samples).
DEFAULTS = {
    "seed": 0, "shrinkage": 0.4,
    "tune_nonfact": True, "nonfact_lr": 1e-4, "nonfact_batch_size": 4, "nonfact_epochs": 8,
    "admm_outer_iters": 400, "admm_inner_iters": 5, "admm_reg": 3e-2,
    "tune_fact": True, "fact_binary_lr": 1e-5, "fact_scale_lr": 1e-5, "fact_batch_size": 1, "fact_epochs": 8,
    "tune_model": True, "model_kd_lr": 1e-5, "model_kd_epochs": 8,
}  # yapf: disable


def weighted_mse(pred, tgt, importance):
    return ((pred.float() - tgt.float()).square() * importance).sum()


def _tune(block, groups, inputs, targets, kwargs, importance, epochs, batch_size, eta_min):
    """Block reconstruction: minimise the importance-weighted MSE to the fp32 block output with AdamW + cosine LR.
    Returns the last epoch's mean loss per element."""
    n = len(inputs)
    opt = torch.optim.AdamW(groups, weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=math.ceil(n / batch_size) * epochs, eta_min=eta_min)
    loss_sum = 0.0
    for _ in range(epochs):
        loss_sum = 0.0
        for i, idx in enumerate(torch.randperm(n).tolist()):
            loss = weighted_mse(block(inputs[idx], **kwargs[idx])[0], targets[idx], importance)
            (loss / batch_size).backward()
            if (i + 1) % batch_size == 0 or i + 1 == n:
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            loss_sum += loss.item()
    return loss_sum / sum(t.numel() for t in targets)


@torch.enable_grad()
def tune_nonfact(block, inputs, targets, kwargs, importance, cfg):
    """Let the still-dense linears absorb the error of the already-quantized ones."""
    weights = [m.weight for m in block.modules() if isinstance(m, nn.Linear)]
    for w in weights:
        w.requires_grad_(True)
    loss = _tune(block, [{"params": weights, "lr": cfg["nonfact_lr"]}], inputs, targets, kwargs, importance,
                 cfg["nonfact_epochs"], cfg["nonfact_batch_size"], 1e-4 * cfg["nonfact_lr"])
    for w in weights:
        w.requires_grad_(False)
    return loss


@torch.enable_grad()
def tune_fact(block, target, inputs, targets, kwargs, importance, cfg):
    """STE-tune the latent binary factors and scales of the block, then harden `target`."""
    groups = defaultdict(list)
    for p in block.parameters():
        if p.requires_grad and hasattr(p, "optim_group"):
            groups[p.optim_group].append(p)
    lrs = {"binary": cfg["fact_binary_lr"], "scale": cfg["fact_scale_lr"]}
    loss = _tune(block, [{"params": ps, "lr": lrs[g]} for g, ps in groups.items()], inputs, targets, kwargs,
                 importance, cfg["fact_epochs"], cfg["fact_batch_size"], 1e-4 * cfg["fact_scale_lr"])
    target.finalize()
    return loss


@torch.no_grad()
def factorize_and_replace(block, name, rank, i_norm, o_norm, cfg, train=True):
    """ADMM-initialise the low-rank binary factors of `block.<name>` and swap in a NanoQuantLinear."""
    torch.manual_seed(cfg["seed"])
    parent_name, _, child = name.rpartition(".")
    parent = block.get_submodule(parent_name)
    W = getattr(parent, child).weight.data.clone()
    factors = factorize_admm_nanoquant(W, i_norm, o_norm, rank, cfg["admm_outer_iters"], cfg["admm_inner_iters"],
                                       cfg["admm_reg"], is_transpose=W.shape[0] < W.shape[1])
    new = NanoQuantLinear(factors, train=train)
    setattr(parent, child, new)
    return new


def kd_tune_scales(model, samples, teacher_logits, cfg):
    """Model-level calibration: train only the scale vectors so the student's logits match the teacher's (KL)."""
    params = [p for m in model.modules() if isinstance(m, NanoQuantLinear) for p in (m.scale_pre, m.scale_post)]
    for p in params:
        p.requires_grad_(True)
    epochs = cfg["model_kd_epochs"]
    opt = torch.optim.AdamW(params, lr=cfg["model_kd_lr"], weight_decay=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(samples))
    rng = random.Random(cfg["seed"])
    order = list(range(len(samples)))
    model.eval()
    with torch.enable_grad():
        for _ in range(epochs):
            rng.shuffle(order)
            for idx in order:
                enc, labels = samples[idx]
                logits = model(**enc, labels=labels, use_cache=False).logits
                loss = -(F.softmax(teacher_logits[idx], dim=-1) * F.log_softmax(logits, dim=-1)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
    for p in params:
        p.requires_grad_(False)
