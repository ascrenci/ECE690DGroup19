#!/usr/bin/env python3
"""Evaluate one quantization variant with the shared protocol -> data/metrics-quant/<ckpt>-<config>-sim.json.

  python quant/evaluate.py --checkpoint <dir> --checkpoint-id R1 --config A3 [--calib data/metrics-quant/calib-0-512.json]
  python quant/evaluate.py --checkpoint <dir> --checkpoint-id R1 --config none     # fp32 reference row ("fp32")
Config B* needs a GPTQ output dir (WP6 writes gptq.json there); nothing is applied, the weights are already quantized.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))  # convert_t5, latex_chars
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pruning"))  # metrics, run

import configs  # noqa: E402
import convert_t5  # noqa: E402
import metrics  # noqa: E402
import run  # noqa: E402

EVAL_ROWS = 5000
GPTQ_MARKER = "gptq.json"


def record(model, tok, eval_rows, *, variant_id, checkpoint, cfg_id, calibrated, mode, extra=None):
    import bits  # WP3, imported lazily so this module loads without it

    cfg = configs.CONFIGS.get(cfg_id)
    fp16 = bool(cfg) and cfg.get("precision") == "fp16"
    width = 16 if fp16 else 32  # coremltools stores scales in the weight dtype
    summary = bits.summary(model, cfg or {}, base_bits=width, scale_bits=width)
    return {**metrics.measure(model, tok, eval_rows), "id": variant_id, "checkpoint": checkpoint, "config": cfg_id,
            "quant": cfg, "calibrated": calibrated, "mode": mode, "bits": {**summary, "mlpackage_bytes": None},
            "calibration": None, **(extra or {})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-id", required=True)
    ap.add_argument("--config", required=True, choices=["none", *configs.CONFIGS])
    ap.add_argument("--data", type=Path, default=Path("model/data"))
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--rows", type=int, help="quick check only: truncate the eval rows")
    ap.add_argument("--out", type=Path, default=Path("data/metrics-quant"))
    args = ap.parse_args(argv)

    cfg_id = "fp32" if args.config == "none" else args.config
    cfg = configs.CONFIGS.get(cfg_id)
    calibrated = bool(cfg) and "calibrated" in cfg
    if calibrated and not (args.checkpoint / GPTQ_MARKER).exists():
        sys.exit(f"{args.config} needs a GPTQ checkpoint ({GPTQ_MARKER} missing in {args.checkpoint})")
    eval_rows = run.load_eval(args.data)
    if args.rows is None and len(eval_rows) != EVAL_ROWS:
        sys.exit(f"expected {EVAL_ROWS} eval rows, got {len(eval_rows)}: wrong model/data? (--rows N to override)")
    eval_rows = eval_rows[: args.rows]

    model, _, tok, _ = convert_t5.load(args.checkpoint)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    extra = {}
    if cfg_id == "A0":
        model.half()
        extra["note"] = "PyTorch fp16 sim"
    elif cfg and not calibrated:
        import fakequant  # WP4

        fakequant.apply(model, cfg)

    vid = f"{args.checkpoint_id}-{cfg_id}-sim"
    rec = record(model, tok, eval_rows, variant_id=vid, checkpoint=args.checkpoint_id, cfg_id=cfg_id,
                 calibrated=calibrated, mode="sim", extra=extra)
    if args.calib:
        rec["calibration"] = {"file": args.calib.as_posix()}
    metrics.write(args.out / f"{vid}.json", rec)
    print(f"wrote {args.out / f'{vid}.json'}")


if __name__ == "__main__":
    main()
