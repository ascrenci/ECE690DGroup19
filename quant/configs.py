"""Quantization config table and the T5 parameter -> group mapping (shared contract for all quant/ modules)."""
import re

GROUPS = ("embed", "lm_head", "attn", "ffn")
WEIGHT_THRESHOLD = 2048  # tensors with this many elements or fewer stay unquantized (coremltools: size > threshold)

_EMBED = {"shared.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight"}
_ATTN = re.compile(r"\.(SelfAttention|EncDecAttention)\.[qkvo]\.weight$")
_FFN = re.compile(r"\.DenseReluDense\.(wi_0|wi_1|wi|wo)\.weight$")


def group_of(param_name):
    if param_name in _EMBED:
        return "embed"
    if param_name == "lm_head.weight":
        return "lm_head"
    if _ATTN.search(param_name):
        return "attn"
    if _FFN.search(param_name):
        return "ffn"
    return None


def _lin(bits, granularity="per_channel"):
    spec = {"kind": "linear", "bits": bits, "granularity": granularity}
    if granularity == "per_block":
        spec["block_size"] = 32
    return spec


_I8, _B8, _B4 = _lin(8), _lin(8, "per_block"), _lin(4, "per_block")
_A3 = {"body": _B4, "embed": _B4, "lm_head": _B4}
_A4 = {"body": None, "embed": _I8, "lm_head": _I8, "attn": _B4, "ffn": _B4}

CONFIGS = {
    "A0": {"precision": "fp16"},
    "A1": {"body": _I8, "embed": _I8, "lm_head": _I8},
    "A2": {"body": _B8, "embed": _B8, "lm_head": _B8},
    "A3": _A3,
    "A4": _A4,
    "A5": {"body": _I8, "embed": _I8, "lm_head": _I8,
           "ffn": {"kind": "palettize", "bits": 6, "granularity": "per_tensor"}},
    "B1": {**_A3, "calibrated": "gptq"},
    "B2": {**_A4, "calibrated": "gptq"},
    "B3": {"todo": "int3 of best of B1/B2"},
}


def spec_for(cfg, group):
    if "todo" in cfg:
        raise ValueError(f"placeholder config: {cfg['todo']}")
    if group in cfg:
        return cfg[group]
    return cfg.get("body") if group in ("attn", "ffn") else None


def needs_ios18(cfg):
    specs = (spec_for(cfg, g) for g in GROUPS)
    # GPTQ output is always per-block constexprs, even where the remaining specs are per_channel
    return "calibrated" in cfg or any(s and (s["granularity"] == "per_block" or s["bits"] < 8) for s in specs)
