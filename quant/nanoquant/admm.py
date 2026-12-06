# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Ported from SamsungLabs/NanoQuant src/nanoquant/core/admm_nq.py (trimmed: linear rho schedule only, no logging).
import torch
import torch.nn.functional as F


@torch.no_grad()
def power_iteration(A, num_iters=5):
    """Top singular triplet (u, sigma, v) of A."""
    v = torch.randn(A.shape[1], device=A.device, dtype=A.dtype)
    v = v / torch.norm(v)
    for _ in range(num_iters):
        u = torch.mv(A, v)
        u = u / u.norm()
        v = torch.mv(A.mT, u)
        v = v / v.norm()
    u_unnorm = torch.mv(A, v)
    sigma = torch.norm(u_unnorm)
    return u_unnorm / sigma, sigma, v


@torch.no_grad()
def rank1_approx(W, inner_iters=5):
    """Rank-1 approximation sign(W) * (u v^T) of |W| (the SVID step)."""
    sg = W.sign()
    sg[sg == 0] = 1
    u, s, v = power_iteration(W.abs(), inner_iters)
    return torch.outer(u * s, v) * sg


@torch.no_grad()
def _admm_solve_step(X, Y, Z, U, rho, reg, eps=1e-12):
    """Solve (X^T X + stabilizer I) F = X^T Y + rho (Z - U) with a stabilized Cholesky."""
    Xt = X.mT
    system = Xt @ X
    system = 0.5 * (system + system.mT)
    system.diagonal().add_(torch.clamp(rho * system.diagonal().mean().abs() + reg, min=eps))
    rhs = (Xt @ Y) + rho * (Z - U)
    L, info = torch.linalg.cholesky_ex(system, upper=False)
    return torch.cholesky_solve(rhs, L, upper=False) if info.item() == 0 else torch.linalg.solve(system, rhs)


@torch.no_grad()
def factorize_admm_nanoquant(W, i_norm, o_norm, mid_rank, outer_iters=400, inner_iters=5, reg=3e-2, is_transpose=False,
                             eps=1e-12):
    """W (out, in) ~ diag(scale_post) A^T B diag(scale_pre) with A, B sign-compatible, via ADMM on the
    Hessian-preconditioned matrix. i_norm / o_norm are the input / output importance vectors.
    outer_iters=0 skips ADMM and returns the random init (used as the baseline in tests)."""
    if is_transpose:
        r = factorize_admm_nanoquant(W.mT, o_norm, i_norm, mid_rank, outer_iters, inner_iters, reg, False, eps)
        return {
            "W_final": r["W_final"].mT, "A": r["B"], "B": r["A"], "A_latent": r["B_latent"], "B_latent": r["A_latent"],
            "scale_pre": r["scale_post"], "scale_post": r["scale_pre"]
        }

    out_features, in_features = W.shape
    norm_i = i_norm.sqrt().clamp(eps)
    norm_o = o_norm.sqrt().clamp(eps).unsqueeze(1)
    W_norm = W * norm_i.unsqueeze(0) * norm_o

    A_ls = torch.randn((out_features, mid_rank), device=W.device, dtype=W.dtype)
    B_ls = torch.randn((mid_rank, in_features), device=W.device, dtype=W.dtype)
    A_z, B_z = A_ls, B_ls
    if outer_iters > 0:
        A_z = rank1_approx(A_ls, inner_iters)
        B_z = rank1_approx(B_ls, inner_iters)
    A_u, B_u = A_ls - A_z, B_ls - B_z

    for itt in range(outer_iters):
        rho = itt / outer_iters  # linear schedule (upstream CLI default)
        X_A = B_z.mT / B_z.norm(dim=1).clamp(eps)
        A_ls = _admm_solve_step(X_A, W_norm.mT, A_z.mT, A_u.mT, rho, reg, eps).mT
        X_B = A_z / A_z.norm(dim=0).clamp(eps)
        B_ls = _admm_solve_step(X_B, W_norm, B_z, B_u, rho, reg, eps)
        A_z = rank1_approx(A_ls + A_u, inner_iters)
        B_z = rank1_approx(B_ls + B_u, inner_iters)
        A_u.add_(A_ls - A_z)
        B_u.add_(B_ls - B_z)

    A_unb, B_unb = A_z / norm_o, B_z / norm_i
    A_lat_unb, B_lat_unb = (A_ls + A_u) / norm_o, (B_ls + B_u) / norm_i
    balance = (B_unb.norm().clamp(eps) / A_unb.norm().clamp(eps)).sqrt()
    A_final, B_final = A_unb * balance, B_unb / balance
    A_latent, B_latent = A_lat_unb * balance, B_lat_unb / balance
    if outer_iters > 0:
        A_final = A_final / A_z.norm(dim=0).clamp(eps)

    return {
        "W_final": F.linear(A_final, B_final.mT),
        "A": A_final.mT,  # (mid, out)
        "B": B_final,  # (mid, in)
        "A_latent": A_latent.mT,
        "B_latent": B_latent,
        "scale_pre": B_final.abs().mean(dim=0).view(1, -1),
        "scale_post": A_final.abs().mean(dim=1).view(1, -1),
    }
