"""Tests for the residual arm's baseline, targets and decoding.

Run: uv run --no-sync --with pytest python -m pytest tests -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from ProVoice.models import residual as rs
from ProVoice.training_scripts.baseline_lookup import build_table, predict


def _driver(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    marks = np.zeros((n, 5))
    marks[np.arange(n), rng.integers(0, 5, n)] = 1
    extra = rng.random(n) < 0.15
    marks[extra, rng.integers(0, 5, extra.sum())] = 1
    fns = [f"f{x}" for x in rng.integers(0, 4, n)]
    return marks, fns


def test_window_starts():
    ids = [
        "s|win000p1",
        "s|win000p2",
        "s|win001p1",
        "s|win002p1",
        "s|win002p2",
        "t|win000p1",
    ]
    assert rs.window_starts(ids).tolist() == [0, 0, 2, 3, 3, 5]
    with pytest.raises(ValueError, match="contiguous"):
        rs.window_starts(["s|win000p1", "s|win001p1", "s|win000p2"])
    with pytest.raises(ValueError):
        rs.window_starts(["bad"])


def test_baseline_matrix_equals_lookup_predict():
    marks, fns = _driver(40)
    B = rs.baseline_matrix(marks, fns)
    df = pd.DataFrame({"functionname": fns, "marks": list(marks)})
    assert (B[0] == -1).all()
    for s in range(1, 41):
        table, driver_c = build_table(df.iloc[:s], min_cell=1)
        pred, _ = predict(df, table, driver_c, "driver_function")
        assert B[s].tolist() == pred.tolist()


def test_prefix_baseline_ignores_later_labels():
    marks, fns = _driver(30, seed=1)
    B = rs.baseline_matrix(marks, fns)
    marks2 = marks.copy()
    marks2[12:] = np.roll(marks2[12:], 1, axis=1)  # change every label from 12 on
    B2 = rs.baseline_matrix(marks2, fns)
    assert (B[:13] == B2[:13]).all()  # prefixes of length <= 12 are unchanged
    assert (B[13:] != B2[13:]).any()


def test_residual_levels_and_decode_roundtrip():
    marks = np.array([[0, 1, 0, 1, 0], [1, 0, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=float)
    b = np.array([2, 4, 0])
    r = rs.residual_levels(marks, b)
    assert r.shape == (3, 9)
    assert np.nonzero(r[0])[0].tolist() == [3, 5]  # shifts -1, +1
    assert np.nonzero(r[1])[0].tolist() == [0]  # shift -4
    assert np.nonzero(r[2])[0].tolist() == [8]  # shift +4
    with pytest.raises(ValueError):
        rs.residual_levels(marks, np.array([2, -1, 0]))


def _logits_for_shift(d: int) -> torch.Tensor:
    """CORN logits whose rank decoding is exactly shift d."""
    k = d + rs.SHIFT0
    return torch.tensor([[10.0 if j < k else -10.0 for j in range(rs.N_RES - 1)]])


@pytest.mark.parametrize(
    ("b", "d", "want"),
    [(2, 0, 2), (2, 1, 3), (1, -3, 0), (4, 3, 4), (0, -4, 0), (0, 4, 4)],
)
def test_decode_adds_and_clips(b, d, want):
    assert rs.decode(_logits_for_shift(d), torch.tensor([b])).item() == want


def test_model_shapes():
    m = rs.ResidualXLSTM(context_length=12).eval()
    x = torch.randn(3, 12, rs.D_IN)
    out = m(x, torch.tensor([12, 5, 1]), torch.tensor([0, 2, 4]))
    assert out.shape == (3, rs.N_RES - 1)
    assert m.head.in_features == 64 + rs.N_LOA
