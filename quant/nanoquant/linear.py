# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Ported from SamsungLabs/NanoQuant src/nanoquant/modules/linear.py (trimmed: dense simulation only, no bias,
# no kernels or packing, fp32).
import torch
import torch.nn as nn
import torch.nn.functional as F


def binary_ste(x):
    """sign(x) forward (0 -> +1), identity gradient."""
    y = x.sign()
    y[y == 0] = 1
    return (y - x).detach() + x


class NanoQuantLinear(nn.Module):
    """y = scale_post * U (V (scale_pre * x)) with U (out, rank) and V (rank, in) binary (+-1).
    Latent real-valued U/V are trained through the STE until finalize()."""

    def __init__(self, factors, train=True):
        super().__init__()
        self.register_parameter("weight", None)  # HF T5 reads wo.weight.dtype
        self.rank, self.in_features = factors["B"].shape
        self.out_features = factors["A"].shape[1]
        self.do_train = train
        self.scale_pre = nn.Parameter(factors["scale_pre"].float())
        self.scale_post = nn.Parameter(factors["scale_post"].float())
        V, U = (factors["B_latent"], factors["A_latent"].mT) if train else (factors["B"], factors["A"].mT)
        self.V = nn.Parameter(V.float().clone())
        self.U = nn.Parameter(U.float().clone())
        for p in (self.scale_pre, self.scale_post):
            p.optim_group = "scale"
        for p in (self.V, self.U):
            p.optim_group = "binary"
        if not train:
            self.finalize()

    def forward(self, x):
        V, U = (binary_ste(self.V), binary_ste(self.U)) if self.do_train else (self.V, self.U)
        return F.linear(F.linear(x * self.scale_pre, V), U) * self.scale_post

    @torch.no_grad()
    def finalize(self):
        """Harden latent weights to +-1 and freeze everything."""
        for p in (self.V, self.U):
            p.copy_(binary_ste(p))
        self.do_train = False
        self.requires_grad_(False)

    @torch.no_grad()
    def dense(self):
        """The reconstructed (out, in) weight as an nn.Linear (call after finalize())."""
        lin = nn.Linear(self.in_features, self.out_features, bias=False, device=self.U.device)
        lin.weight.copy_((self.U @ self.V) * self.scale_post.view(-1, 1) * self.scale_pre)
        return lin
