#!/usr/bin/env python3
"""Quantization comparison table (python quant/compare.py): data/metrics-quant/*.json -> data/comparison-quant.{md,csv} (audit.json skipped)."""
import argparse
import csv
import io
import json
from pathlib import Path

ORDER = ["fp32", "A0", "A1", "A2", "A3", "A4", "A5", "B1", "B2", "B3", "C1", "C2", "C3", "C4"]
SAME_AS = {"nanoquant-sim": "sim"}  # same PyTorch eval on the same rows, so it shares the sim fp32 reference
COLUMNS = ["id", "checkpoint", "method", "calibrated", "body bpw", "total MB", ".mlpackage MB", "exact", "exact change",
           "char sim", "loss", "CPU ms", "mode"]


def load(metrics_dir):
    """Run records (those with an `eval`), sorted by checkpoint, mode, then ORDER."""
    records = [json.loads(p.read_text()) for p in Path(metrics_dir).glob("*.json")]
    rank = {name: i for i, name in enumerate(ORDER)}
    return sorted((r for r in records if "eval" in r),
                  key=lambda r: (r["checkpoint"], _mode(r), rank.get(r["config"], len(ORDER)), r["id"]))


def _mode(r):
    return SAME_AS.get(r["mode"], r["mode"])


def fmt(value, spec):
    return "n/a" if value is None else format(value, spec)


def rows(records):
    ref = {(r["checkpoint"], r["mode"]): r["eval"]["exact_match"] for r in records if r["config"] == "fp32"}
    out = []
    for r in records:
        exact, b = r["eval"]["exact_match"], r["bits"]
        base = ref.get((r["checkpoint"], _mode(r)))
        pkg = b.get("mlpackage_bytes")
        out.append([
            r["id"], r["checkpoint"], r["config"], "yes" if r["calibrated"] else "no",
            fmt(b["body_bpw"], ".2f"), fmt(b["total_bytes"] and b["total_bytes"] / 1e6, ".1f"),
            fmt(pkg and pkg / 1e6, ".1f"),
            f"{100 * exact:.1f}%", "n/a" if base is None else f"{100 * (exact - base):+.1f} pt",
            f"{r['eval']['char_similarity']:.3f}", fmt(r["eval"]["loss"], ".3f"), f"{r['latency_ms']['cpu']:.0f}", r["mode"],
        ])
    return out


def markdown(table):
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in table]
    return "\n".join(lines) + "\n"


def to_csv(table):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([COLUMNS, *table])
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, default=Path("data/metrics-quant"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args(argv)
    table = rows(load(args.metrics))
    (args.out / "comparison-quant.md").write_text(markdown(table), encoding="utf-8")
    (args.out / "comparison-quant.csv").write_text(to_csv(table), encoding="utf-8")
    print(markdown(table))


if __name__ == "__main__":
    main()
