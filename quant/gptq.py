"""Calibrated low-bit quantization of a T5 via coremltools 8.1 layerwise GPTQ (Track B).

GPTQ (8.1) is sequential-only and cannot walk a T5 block (tuple output, cross-attention kwargs), so each block
is wrapped in a tensor-in/tensor-out adapter and encoder and decoder are compressed as two separate passes.
It leaves `_COREML_/...` buffers (scales, zero points) on every compressed Linear; ct.convert turns those into
native 4-bit weights, but only if they reach conversion. save() stores them next to the weights and restore()
re-attaches them after convert_t5.load, which drops them.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

import configs

ROOT = Path(__file__).resolve().parent.parent
for _p in ("model", "pruning"):
    sys.path.insert(0, str(ROOT / _p))
import convert_t5  # noqa: E402
import metrics  # noqa: E402
import surgery  # noqa: E402

TAG = "_COREML_"
BUFFERS = "gptq_buffers.pt"


class _Block(nn.Module):
    """A T5Block as tensor in, tensor out. T5 passes position_bias from block 0 to the rest through its outputs."""

    def __init__(self, block, state, first):
        super().__init__()
        self.blk, self.state, self.first = block, state, first

    def forward(self, hidden, **kw):
        if not self.first:
            kw["position_bias"] = self.state["pb"]
            kw["encoder_decoder_position_bias"] = self.state.get("epb")
        out = self.blk(hidden, **kw)
        self.state["pb"] = out[1]
        if len(out) > 2:
            self.state["epb"] = out[2]
        return out[0]


class _Forward(nn.Module):
    def __init__(self, t5):
        super().__init__()
        self.t5 = t5

    def forward(self, batch):
        return self.t5(**batch)


class _Batch(dict):
    def to(self, device):
        return self


def _gptq_cfg(spec):
    from coremltools.optimize.torch.layerwise_compression import ModuleGPTQConfig

    if spec["kind"] != "linear":
        raise ValueError(f"GPTQ cannot do {spec['kind']}")
    block = spec["granularity"] == "per_block"
    return ModuleGPTQConfig(weight_dtype=f"uint{spec['bits']}", granularity=spec["granularity"],
                            block_size=spec["block_size"] if block else None)


def _pass(wrapper, stack, spec_by_group):
    from coremltools.optimize.torch.layerwise_compression import LayerwiseCompressor, LayerwiseCompressorConfig

    name = f"t5.{stack}.block"
    targets = {}
    for n, m in wrapper.named_modules():
        group = configs.group_of(n + ".weight")
        if n.startswith(name) and isinstance(m, nn.Linear) and group in spec_by_group:
            targets[n] = _gptq_cfg(spec_by_group[group])
    cfg = LayerwiseCompressorConfig(layers=[rf"t5\.{stack}\.block\.\d+"], module_name_configs=targets,
                                    input_cacher="gpt", calibration_nsamples=1)
    LayerwiseCompressor(wrapper, cfg).compress([_Batch(wrapper.batch)], device="cpu", inplace=True)
    done = {n for n, m in wrapper.named_modules() if any(k.startswith(TAG) for k in dict(m.named_buffers(recurse=False)))}
    if set(targets) - done:  # GPTQ silently skips layers it cannot handle, e.g. block size not dividing the width
        raise ValueError(f"GPTQ skipped {sorted(set(targets) - done)}")


def compress(model, tok, calib_rows, cfg):
    """GPTQ the attention and FFN weights, data-free quantize embed and lm_head. In place; returns `model`.
    `tok` must be the tokenizer in the model's id space. All rows go in one padded batch because 8.1 keeps only
    the last batch's kwargs (masks, encoder output); padded tokens are not masked out of the Hessian (8.1 offers no hook)."""
    if cfg.get("calibrated") != "gptq":
        raise ValueError("config is not a GPTQ config")
    import fakequant

    specs = {g: configs.spec_for(cfg, g) for g in configs.GROUPS}
    enc, labels = next(metrics.batches(tok, calib_rows, batch_size=len(calib_rows)))
    wrapper = _Forward(model)
    wrapper.batch = {**enc, "labels": labels}
    use_cache, model.config.use_cache = model.config.use_cache, False  # 8.1 needs a plain forward
    body = {g: s for g, s in specs.items() if g in ("attn", "ffn") and s}
    for stack in ("encoder", "decoder"):
        blocks = getattr(model, stack).block
        state = {}
        getattr(model, stack).block = nn.ModuleList(_Block(b, state, i == 0) for i, b in enumerate(blocks))
        try:
            _pass(wrapper, stack, body)
        finally:
            getattr(model, stack).block = nn.ModuleList(b.blk for b in getattr(model, stack).block)
    model.config.use_cache = use_cache
    for n, p in model.named_parameters():
        spec = specs.get(configs.group_of(n))
        if spec and configs.group_of(n) in ("embed", "lm_head"):
            p.data.copy_(fakequant.quantize_tensor(p.data, spec))
    return model


def _buffers(model):
    return {k: v for k, v in model.state_dict().items() if TAG in k}


def save(model, out, cfg_id, calib_file, tok, kept=None):
    """Write a dir convert_t5.load reads (surgery format + config + tokenizer), the compression buffers in
    gptq_buffers.pt, and the gptq.json marker. `tok` is the original (unremapped) tokenizer; `kept` the vocab ids."""
    out = Path(out)
    surgery.save(model, out, kept)
    state = torch.load(out / "model.pt", weights_only=True)
    torch.save({k: v for k, v in state.items() if TAG not in k}, out / "model.pt")
    torch.save(_buffers(model), out / BUFFERS)
    model.config.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "gptq.json").write_text(json.dumps({"config": cfg_id, "calibration": str(calib_file), "coremltools": "8.1"}))


def restore(model, ckpt):
    """Re-attach the saved compression buffers to a model from convert_t5.load(ckpt)."""
    for key, value in torch.load(Path(ckpt) / BUFFERS, weights_only=True).items():
        path, _, name = key.rpartition(".")
        model.get_submodule(path).register_buffer(name, value)
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", required=True, choices=sorted(c for c, v in configs.CONFIGS.items() if v.get("calibrated")))
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("model/data"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    import calib

    model, tok, model_tok, kept = convert_t5.load(args.checkpoint)
    train = [json.loads(line) for line in open(args.data / "train.jsonl", encoding="utf-8")]
    rows = calib.load(args.calib, train)
    compress(model, model_tok, rows, configs.CONFIGS[args.config])
    save(model, args.out, args.config, args.calib, tok, kept)


if __name__ == "__main__":
    main()
