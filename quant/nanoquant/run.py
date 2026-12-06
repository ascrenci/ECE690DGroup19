"""Simulated NanoQuant on a T5 checkpoint (dense fp32 with reconstructed weights, analytic bits only).

  cd quant && python -m nanoquant.run --checkpoint <dir> --checkpoint-id R1 --target-bpw 1.0 \
      --calib data/metrics-quant/calib-0-512.json --data model/data --out data/metrics-quant

--target-bpw picks each matrix's rank from its shape. Named targets: C1 ~2.0, C2 1.0, C3 ~0.8, C4 ~0.55 (BPW).
Upstream defaults: 128 calibration samples, 8 non-factored epochs, 8 factored epochs, 400 ADMM outer iterations.

Stop rule: if C2 exact < 0.5 x R1 exact, run C1 and C3 once to confirm the trend, then stop.
"""
import argparse
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
for _d in ("model", "pruning"):  # convert_t5 / metrics / pruning run live outside quant/
    sys.path.insert(0, str(REPO / _d))

import convert_t5  # noqa: E402
import metrics  # noqa: E402
from run import load_eval, read_rows  # noqa: E402  (pruning/run.py)

from . import bits  # noqa: E402
from .t5 import _progress, quantize  # noqa: E402

BPW = {"C1": 2.0, "C2": 1.0, "C3": 0.8, "C4": 0.55}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="HF dir or pruned dir (model.pt + spec.json)")
    ap.add_argument("--checkpoint-id", required=True, help="e.g. R1")
    ap.add_argument("--target-bpw", type=float, required=True)
    ap.add_argument("--calib", required=True, help="calibration file written by quant/calib.py")
    ap.add_argument("--data", type=Path, default=Path("model/data"))
    ap.add_argument("--out", type=Path, default=Path("data/metrics-quant"))
    ap.add_argument("--num-calib", type=int, default=128)
    ap.add_argument("--nonfact-epochs", type=int, default=8)
    ap.add_argument("--fact-epochs", type=int, default=8)
    ap.add_argument("--admm-outer-iters", type=int, default=400)
    ap.add_argument("--kd-epochs", type=int, default=8)
    ap.add_argument("--embed-bits", type=int, default=16, help="bits per embedding / lm_head weight in total_bytes")
    args = ap.parse_args(argv)

    import calib  # noqa: E402  (WP3)
    import evaluate  # noqa: E402  (WP5)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, tok, _ = convert_t5.load(args.checkpoint)
    model.to(device)
    rows = calib.load(args.calib, read_rows(args.data / "train.jsonl"))[:args.num_calib]
    samples = [(enc.to(device), labels.to(device)) for enc, labels in
               (next(metrics.batches(tok, [r], batch_size=1)) for r in rows)]
    cfg = {
        "nonfact_epochs": args.nonfact_epochs, "fact_epochs": args.fact_epochs,
        "admm_outer_iters": args.admm_outer_iters, "model_kd_epochs": args.kd_epochs,
    }  # yapf: disable
    qmodel, ranks = quantize(model, samples, args.target_bpw, cfg)

    cfg_id = next((k for k, v in BPW.items() if v == args.target_bpw), f"C-{args.target_bpw}")
    summary = bits.summary(model, ranks, args.embed_bits)
    eval_rows = load_eval(args.data)
    _progress(f"evaluating on {len(eval_rows)} rows")
    record = evaluate.record(
        qmodel, tok, eval_rows, variant_id=f"{args.checkpoint_id}-{cfg_id}-nanoquant-sim",
        checkpoint=args.checkpoint_id, cfg_id=cfg_id, calibrated=True, mode="nanoquant-sim",
        extra={"bits": summary, "calibration": {"file": args.calib, "samples": len(samples)},
               "nanoquant": {"target_bpw": args.target_bpw, **cfg, "ranks": ranks}})  # yapf: disable
    metrics.write(args.out / f"{record['id']}.json", record)
    return record


if __name__ == "__main__":
    main()
