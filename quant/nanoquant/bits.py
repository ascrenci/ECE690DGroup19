"""Analytic bits per weight for NanoQuant ranks (nothing is packed; simulation only).

A quantized matrix (out, in) at rank r stores two binary factors, r * (out + in) bits, and two fp16 scale
vectors, 16 * (out + in) bits. No other metadata. Everything else keeps `other_bits` (16 = fp16 default)."""
import configs

SCALE_BITS = 16


def matrix_bits(out_features, in_features, rank):
    return (rank + SCALE_BITS) * (out_features + in_features)


def summary(model, ranks, embed_bits=16, other_bits=16):
    """Same shape as quant/bits.summary: {"body_bpw", "total_bytes", "by_group"}; `model` is the fp (or dense
    reconstructed) model, `ranks` maps a quantized linear's module name to its rank."""
    by_group = {}
    body_bits = body_weights = 0
    for name, p in model.named_parameters():
        group = configs.group_of(name)
        if name[:-len(".weight")] in ranks:
            bits = matrix_bits(*p.shape, ranks[name[:-len(".weight")]])
            body_bits, body_weights = body_bits + bits, body_weights + p.numel()
        else:
            bits = p.numel() * (embed_bits if group in ("embed", "lm_head") else other_bits)
        g = by_group.setdefault(group or "other", {"params": 0, "bits": 0})
        g["params"] += p.numel()
        g["bits"] += bits
    return {
        "body_bpw": body_bits / body_weights,
        "total_bytes": sum(g["bits"] for g in by_group.values()) / 8,
        "by_group": by_group,
    }
