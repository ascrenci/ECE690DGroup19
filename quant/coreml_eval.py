#!/usr/bin/env python3
"""Greedy-decode the first N eval rows through the converted Core ML packages, exactly like T5Translator.swift.

  python quant/coreml_eval.py --models <dir with T5Encoder/T5Decoder.mlpackage + t5_tokenizer> --data model/data \
      --rows 1000 --id R1-A3-coreml1000 --checkpoint-id R1 --config A3

Needs macOS (Core ML runtime). Latency is desktop macOS runner CPU, not iPhone. The teacher-forced loss
is null: Core ML gives no cheap one. Writes data/metrics-quant/<id>.json (mode coreml<rows>, never mixed with sim).
"""
import argparse
import difflib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
import latex_chars  # noqa: E402
from configs import CONFIGS  # noqa: E402

UNK_ID = 2  # pruning keeps ids 0, 1, 2 (T5Translator.unkId)
MAX_NEW = 127


def encoder_ids(tok, meta, spoken):
    """Prompt + normalized text, truncated to leave room for </s>, remapped into the pruned vocab, padded."""
    n = meta["maxEncoderLength"]
    ids = tok(meta["prompt"] + latex_chars.normalize_spoken(spoken), add_special_tokens=False).input_ids[: n - 1]
    if meta["keptIds"] is not None:
        lookup = {t: i for i, t in enumerate(meta["keptIds"])}
        ids = [lookup.get(t, UNK_ID) for t in ids]
    ids = ids + [meta["eosTokenId"]]
    pad = n - len(ids)
    return (np.array([ids + [meta["padTokenId"]] * pad], dtype=np.int32),
            np.array([[1] * len(ids) + [0] * pad], dtype=np.int32))


def to_latex(tok, meta, generated):
    kept = meta["keptIds"]
    text = tok.decode([g if kept is None else kept[g] for g in generated], skip_special_tokens=True,
                      clean_up_tokenization_spaces=False)
    for src, dst in meta["latexDecode"]:
        text = text.replace(src, dst)
    return text.strip()


def translate(enc, dec, tok, meta, spoken, step_times):
    """One sentence, greedy, no KV cache (the decoder re-runs the padded prefix); appends each step's seconds."""
    ids, mask = encoder_ids(tok, meta, spoken)
    hidden = enc.predict({"input_ids": ids, "attention_mask": mask})["last_hidden_state"]
    dec_len = meta["maxDecoderLength"]
    dec_in = np.zeros((1, dec_len), dtype=np.int32)
    last, generated = meta["decoderStartTokenId"], []
    for step in range(min(MAX_NEW, dec_len - 1)):
        dec_in[0, step] = last
        start = time.perf_counter()
        logits = dec.predict({"decoder_input_ids": dec_in, "encoder_hidden_states": hidden,
                              "encoder_attention_mask": mask, "position": np.array([step], dtype=np.int32)})["logits"]
        step_times.append(time.perf_counter() - start)
        last = int(np.argmax(logits[0]))
        if last == meta["eosTokenId"]:
            break
        generated.append(last)
    return to_latex(tok, meta, generated)


def load_models(models):
    import coremltools as ct

    cpu = ct.ComputeUnit.CPU_ONLY  # the comparable number; GPU batch-1 isn't trustworthy
    return tuple(ct.models.MLModel(str(models / f"{n}.mlpackage"), compute_units=cpu) for n in ("T5Encoder", "T5Decoder"))


def score(preds, rows):
    """Same two formulas as train_t5.evaluate."""
    exact = sum(p == r["latex"] for p, r in zip(preds, rows)) / len(rows)
    sim = sum(difflib.SequenceMatcher(None, p, r["latex"]).ratio() for p, r in zip(preds, rows)) / len(rows)
    return {"exact_match": exact, "char_similarity": sim}


def package_bytes(models):
    return sum(f.stat().st_size for n in ("T5Encoder", "T5Decoder") for f in (models / f"{n}.mlpackage").rglob("*") if f.is_file())


def run(models, rows):
    """(predictions, per-sentence seconds, per-step seconds); the first sentence is dropped from both timings."""
    meta = json.loads((models / "t5_tokenizer" / "t5_meta.json").read_text())
    tok = AutoTokenizer.from_pretrained(models / "t5_tokenizer", clean_up_tokenization_spaces=False)
    enc, dec = load_models(models)
    preds, sentence_times, step_times = [], [], []
    for row in rows:
        steps = []
        start = time.perf_counter()
        preds.append(translate(enc, dec, tok, meta, row["spoken"], steps))
        sentence_times.append(time.perf_counter() - start)
        step_times.append(steps)
    return preds, sentence_times[1:] or sentence_times, [t for s in step_times[1:] or step_times for t in s]


def record(*, variant_id, checkpoint, config, preds, rows, sentence_times, step_times, mlpackage_bytes):
    return {
        "id": variant_id, "checkpoint": checkpoint, "config": "fp32" if config == "none" else config,
        "quant": CONFIGS[config] if config != "none" else None, "calibrated": False,
        "mode": f"coreml{len(rows)}",
        "eval": {**score(preds, rows), "loss": None, "rows": len(rows)},
        "latency_ms": {"cpu": 1000 * statistics.fmean(sentence_times)},
        "latency_note": "desktop macOS runner CPU (Core ML CPU_ONLY), not iPhone; first sentence skipped",
        "ms_per_decode_step": 1000 * statistics.fmean(step_times),
        "bits": {"body_bpw": None, "total_bytes": None, "mlpackage_bytes": mlpackage_bytes, "by_group": None},
        "calibration": None,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("model/data"))
    ap.add_argument("--rows", type=int, default=1000, help="first N rows of eval.jsonl")
    ap.add_argument("--id", required=True)
    ap.add_argument("--checkpoint-id", required=True)
    ap.add_argument("--config", required=True, choices=[*CONFIGS, "none"])
    ap.add_argument("--out", type=Path, default=Path("data/metrics-quant"))
    args = ap.parse_args(argv)

    with open(args.data / "eval.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][: args.rows]
    preds, sentence_times, step_times = run(args.models, rows)
    rec = record(variant_id=args.id, checkpoint=args.checkpoint_id, config=args.config, preds=preds, rows=rows,
                 sentence_times=sentence_times, step_times=step_times, mlpackage_bytes=package_bytes(args.models))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.id}.json").write_text(json.dumps(rec, indent=2))
    print(f"{args.id}: exact {rec['eval']['exact_match']:.3f} | char sim {rec['eval']['char_similarity']:.3f} | "
          f"{rec['latency_ms']['cpu']:.0f} ms/sentence | {rec['ms_per_decode_step']:.1f} ms/step")


if __name__ == "__main__":
    main()
