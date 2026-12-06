import pytest

import calib
from run import PROXY_ROWS


def mk(n):
    return [{"spoken": f"s{i}", "latex": f"l{i}"} for i in range(n)]


def test_sample_deterministic_sorted_and_skips_proxy():
    train = mk(PROXY_ROWS + 100)
    idx, rows = calib.sample(train, [], n=50, seed=1)
    assert idx == calib.sample(train, [], n=50, seed=1)[0]
    assert idx != calib.sample(train, [], n=50, seed=2)[0]
    assert idx == sorted(idx) and len(set(idx)) == 50 and max(idx) < 100
    assert rows == [train[i] for i in idx]


def test_sample_all_rows_covers_pool_but_never_proxy():
    train = mk(PROXY_ROWS + 10)
    assert calib.sample(train, [], n=10)[0] == list(range(10))


def test_overlap_raises():
    train = mk(PROXY_ROWS + 10)
    with pytest.raises(ValueError, match="overlaps"):
        calib.sample(train, [train[3]], n=10)


def test_proxy_overlap_with_eval_is_ignored():
    train = mk(PROXY_ROWS + 10)
    calib.sample(train, [train[-1]], n=10)


def test_save_load_roundtrip_and_size_mismatch(tmp_path):
    train = mk(PROXY_ROWS + 10)
    idx, rows = calib.sample(train, [], n=5)
    p = tmp_path / "calib-0-5.json"
    calib.save(p, idx, 0, 5, len(train))
    assert calib.load(p, train) == rows
    with pytest.raises(AssertionError):
        calib.load(p, mk(PROXY_ROWS + 11))
