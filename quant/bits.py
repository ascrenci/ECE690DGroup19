"""Analytic bit accounting for a quantization config (no real quantization)."""
import math

import configs


def tensor_bits(shape, spec, base_bits=32, scale_bits=16):
    # coremltools 8.1 stores scales and LUTs in the weight dtype (scale.astype(weight.dtype)), so scale_bits is 16 for
    # fp16 conversion and 32 for fp32; LINEAR_SYMMETRIC has no zero point.
    numel = math.prod(shape)
    if spec is None or numel <= configs.WEIGHT_THRESHOLD:
        return numel * base_bits
    bits = spec["bits"]
    if spec["kind"] == "palettize":
        return numel * bits + 2**bits * scale_bits
    out, inp = shape[0], numel // shape[0]
    blocks = 1 if spec["granularity"] == "per_channel" else math.ceil(inp / spec["block_size"])
    return numel * bits + out * blocks * scale_bits


def summary(model, cfg, base_bits=32, scale_bits=16, embed_copies=2):
    """embed_copies: Core ML copies of the embedding table (encoder + decoder); lm_head is its own parameter."""
    bits, numel = {}, {}
    for name, p in model.named_parameters():  # yields shared tensors once
        group = configs.group_of(name)
        spec = None if group is None else configs.spec_for(cfg, group)
        bits[group] = bits.get(group, 0) + tensor_bits(tuple(p.shape), spec, base_bits, scale_bits)
        numel[group] = numel.get(group, 0) + p.numel()
    body = ("attn", "ffn")
    total_bytes = sum(bits.values()) / 8
    return {
        "body_bpw": sum(bits.get(g, 0) for g in body) / sum(numel.get(g, 0) for g in body),
        "total_bytes": total_bytes,
        "coreml_total_bytes": total_bytes + (embed_copies - 1) * bits.get("embed", 0) / 8,
        "by_group": {str(g): b / 8 for g, b in bits.items()},
    }
