"""Calibration row sampler: seeded, never overlaps eval, never uses the pruning proxy tail."""
import json
import random
from pathlib import Path

from run import PROXY_ROWS


def _key(r):
    return r["spoken"], r["latex"]


def sample(train_rows, eval_rows, n=512, seed=0):
    pool = len(train_rows) - PROXY_ROWS
    indices = sorted(random.Random(seed).sample(range(pool), n))
    held = {_key(r) for r in eval_rows}
    if any(_key(train_rows[i]) in held for i in indices):
        raise ValueError("calibration sample overlaps eval rows")
    return indices, [train_rows[i] for i in indices]


def save(path, indices, seed, n, train_len):
    Path(path).write_text(json.dumps({"seed": seed, "n": n, "indices": indices, "train_rows": train_len}))


def load(path, train_rows):
    saved = json.loads(Path(path).read_text())
    assert saved["train_rows"] == len(train_rows), "train set changed since calibration file was written"
    return [train_rows[i] for i in saved["indices"]]
