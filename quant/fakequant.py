"""Simulates coremltools 8.1 data-free weight compression (screening reference for Core ML numbers)."""
import torch

import configs

_KMEANS_ITERS = 20


def _linear(w, spec):
    # Mirrors optimize/coreml/_utils.py compute_qparams/quantize_weight (LINEAR_SYMMETRIC, signed): range
    # [-(2^(b-1)-1), 2^(b-1)-1], scale = 2*maxabs/(qmax-qmin), np.round (half to even, same as torch.round).
    # Channel axis 0 (linear and gather consts), blocks along axis 1.
    out, inp = w.shape
    bs = spec["block_size"] if spec["granularity"] == "per_block" else inp
    if inp % bs:  # coremltools warns and leaves the weight untouched
        return w
    qmax = 2 ** (spec["bits"] - 1) - 1
    blocks = w.reshape(out, inp // bs, bs)
    maxabs = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (2 * maxabs / (2 * qmax)).to(w.dtype)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)  # all-zero block: coremltools yields NaN
    return ((blocks / scale).round().clamp(-qmax, qmax) * scale).reshape(w.shape)


def _palettize(w, spec):
    # Approximate: 1-D Lloyd k-means (quantile init) instead of coremltools' sklearn k-means.
    k = 2 ** spec["bits"]
    flat = w.reshape(-1).float()
    srt = flat.sort().values
    centers = srt[((torch.arange(k) + 0.5) / k * (srt.numel() - 1)).long()]
    for _ in range(_KMEANS_ITERS):
        centers = centers.sort().values
        idx = torch.bucketize(flat, (centers[1:] + centers[:-1]) / 2)
        sums = torch.zeros(k, device=flat.device).index_add_(0, idx, flat)
        counts = torch.bincount(idx, minlength=k)
        centers = torch.where(counts > 0, sums / counts.clamp(min=1), centers)
    idx = torch.bucketize(flat, (centers[1:] + centers[:-1]) / 2)
    return centers[idx].reshape(w.shape).to(w.dtype)


def quantize_tensor(w, spec):
    return (_linear if spec["kind"] == "linear" else _palettize)(w, spec)


def apply(model, cfg):
    report = {}
    with torch.no_grad():
        # named_parameters() lists tied/shared tensors once, so the shared embedding is quantized once.
        for name, p in model.named_parameters():
            group = configs.group_of(name)
            spec = group and configs.spec_for(cfg, group)
            # coremltools quantizes only tensors with size > threshold
            if not spec or p.numel() <= configs.WEIGHT_THRESHOLD:
                continue
            p.data.copy_(quantize_tensor(p.data, spec))
            report[name] = {"group": group, "shape": tuple(p.shape), "spec": spec}
            if "calibrated" in cfg:  # GPTQ is WP6's job: simulated here as the data-free base spec
                report[name]["calibrated"] = cfg["calibrated"]
    return report
