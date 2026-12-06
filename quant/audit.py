"""Size audit: bytes per tensor and per Core ML package.

python quant/audit.py --checkpoint <dir> --id R1 [--coreml <dir with .mlpackage>]
Merges the entry into data/metrics-quant/audit.json.
"""
import argparse
import json
import sys
from pathlib import Path

import configs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))  # convert_t5

OUT = Path(__file__).resolve().parent.parent / "data" / "metrics-quant" / "audit.json"


def torch_report(model):
    tensors = [{"name": n, "shape": list(p.shape), "dtype": str(p.dtype).removeprefix("torch."),
                "group": configs.group_of(n), "fp32_bytes": p.numel() * 4, "fp16_bytes": p.numel() * 2}
               for n, p in model.named_parameters()]
    by_group = {}
    for t in tensors:
        g = by_group.setdefault(t["group"] or "other", {"fp32_bytes": 0, "fp16_bytes": 0})
        g["fp32_bytes"] += t["fp32_bytes"]
        g["fp16_bytes"] += t["fp16_bytes"]
    ptrs = {model.shared.weight.data_ptr(), model.encoder.embed_tokens.weight.data_ptr(),
            model.decoder.embed_tokens.weight.data_ptr()}
    return {"by_group": by_group, "tensors": tensors, "tied": bool(model.config.tie_word_embeddings),
            "lm_head_shares_shared": model.lm_head.weight.data_ptr() == model.shared.weight.data_ptr(),
            "embed_shared": len(ptrs) == 1}


def package_report(path):
    import coremltools as ct

    # skip_model_load: reads the weights without compiling or running, so this also works off macOS
    meta = ct.optimize.coreml.get_weights_metadata(ct.models.MLModel(str(path), skip_model_load=True), 0)
    return {"bytes": sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()),
            "weight_bin": sum(f.stat().st_size for f in Path(path).rglob("weight.bin")),
            "consts": [{"name": n, "shape": list(m.val.shape), "dtype": str(m.val.dtype), "bytes": int(m.val.nbytes)}
                       for n, m in meta.items()]}


def coreml_report(directory, vocab, d_model):
    packages = {p.stem: package_report(p) for p in sorted(Path(directory).glob("*.mlpackage"))}
    consts = [c for p in packages.values() for c in p["consts"]]
    big = max(consts, key=lambda c: c["bytes"])["dtype"] if consts else None
    return {"precision": {"float32": "fp32", "float16": "fp16"}.get(big, big), "packages": packages,
            "embedding_copies": sum(sorted(c["shape"]) == sorted([vocab, d_model]) for c in consts)}


def audit(model, name, coreml_dir=None):
    entry = {"checkpoint": name, "torch": torch_report(model), "coreml": None, "ipa_bytes": None}
    if coreml_dir:
        entry["coreml"] = coreml_report(coreml_dir, model.config.vocab_size, model.config.d_model)
    return entry


def merge(path, key, entry):
    data = json.loads(path.read_text()) if path.exists() else {}
    data[key] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--coreml", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    import convert_t5

    model = convert_t5.load(args.checkpoint)[0]
    merge(args.out, args.id, audit(model, Path(args.checkpoint).name, args.coreml))


if __name__ == "__main__":
    main()
