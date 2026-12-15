"""Learned residual over the driver-history lookup (arms R-real and R-null).

The baseline for a segment is the existing driver-only lookup
(``baseline_lookup``, variant ``driver_function``, ``min_cell=1``): the
set-MAE-optimal constant of the driver's (function) cell in a history prefix,
with the constant of the whole prefix as the fallback. The model predicts the
shift ``d = y - b`` on the 9 ordinal levels -4..+4 with a soft-CORN head whose
input is ``[z | one-hot(b)]``, and the prediction is ``clip(b + d, 0, 4)``.

History is always a PREFIX of the driver's labelled segments in chronological
(file first-appearance) order, which is the form of the stage-3 support set.
At training time the prefix of segment i is ``segs[:min(K, start_i)]``, where
``start_i`` is the position of the first segment of i's prompt window, so a
segment never sees its own label or the label of its paired prompt.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ProVoice.models.xlstm_model import D_IN, XLSTMSequenceClassifier, logits_to_label
from ProVoice.training_scripts.baseline_lookup import build_table

N_LOA = 5
N_RES = 2 * N_LOA - 1  # shifts -4..+4
SHIFT0 = N_LOA - 1  # index of shift 0

_WIN_RE = re.compile(r"^(?P<win>.+\|win\d+)p\d+$")


def window_starts(segment_ids: list[str]) -> np.ndarray:
    """Position of the first segment of each segment's prompt window.

    ``segment_ids`` is one driver's labelled segments in chronological order.
    A window's prompts must be contiguous, or a later prompt could precede an
    earlier one's history boundary.
    """
    wins = []
    for s in segment_ids:
        m = _WIN_RE.match(s)
        if m is None:
            raise ValueError(f"segment_id {s!r} is not '<session>|winNNNpM'")
        wins.append(m["win"])
    start, first, closed = np.empty(len(wins), dtype=int), {}, set()
    for i, w in enumerate(wins):
        if w in closed:
            raise ValueError(f"window {w} is not contiguous")
        first.setdefault(w, i)
        start[i] = first[w]
        if i + 1 < len(wins) and wins[i + 1] != w:
            closed.add(w)
    return start


def baseline_matrix(marks: np.ndarray, functions: list[str]) -> np.ndarray:
    """``B[s, i]``: lookup prediction for segment i from the prefix ``segs[:s]``.

    Row 0 (empty history) is -1. Built with ``baseline_lookup.build_table``, so
    ``B[K, query]`` is exactly arm A0's prediction at support size K.
    """
    n = len(functions)
    fns = [str(f) for f in functions]
    df = pd.DataFrame(
        {"functionname": fns, "marks": list(np.asarray(marks, dtype=float))}
    )
    B = np.full((n + 1, n), -1, dtype=np.int64)
    for s in range(1, n + 1):
        table, driver_c = build_table(df.iloc[:s], min_cell=1)
        B[s] = [table.get(f, driver_c) for f in fns]
    return B


def residual_levels(marks: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multi-hot (n, 5) marks shifted by baseline b -> multi-hot (n, 9) over -4..+4."""
    marks = np.asarray(marks, dtype=np.float32)
    b = np.asarray(b, dtype=np.int64)
    if (b < 0).any() or (b >= N_LOA).any():
        raise ValueError("baseline outside 0..4 (empty history?)")
    out = np.zeros((len(b), N_RES), dtype=np.float32)
    rows, levels = np.nonzero(marks)
    out[rows, levels - b[rows] + SHIFT0] = 1.0
    return out


def decode(logits: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """CORN rank decoding of the shift, added to the baseline and clipped to 0..4."""
    d = logits_to_label(logits, "corn") - SHIFT0
    return (b.to(d.device) + d).clamp(0, N_LOA - 1)


class ResidualXLSTM(nn.Module):
    """Same input projection and xLSTM stack as the D arms; head on ``[z | one-hot(b)]``."""

    def __init__(
        self,
        d_in: int = D_IN,
        embedding_dim: int = 64,
        num_blocks: int = 2,
        num_heads: int = 4,
        context_length: int = 200,
        dropout: float = 0.0,
    ):
        super().__init__()
        base = XLSTMSequenceClassifier(
            d_in=d_in,
            n_classes=N_RES,
            embedding_dim=embedding_dim,
            num_blocks=num_blocks,
            num_heads=num_heads,
            context_length=context_length,
            head_type="corn",
            dropout=dropout,
        )
        self.in_proj, self.backbone = base.in_proj, base.backbone
        self.head = nn.Linear(embedding_dim + N_LOA, N_RES - 1)

    def embed(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Hidden state at the last real frame of right-padded input."""
        h = self.backbone(self.in_proj(x.to(torch.float32)))
        idx = (lengths.to(h.device).long() - 1).clamp(min=0)
        return h[torch.arange(h.size(0), device=h.device), idx]

    def head_logits(self, z: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.head(
            torch.cat([z, F.one_hot(b.to(z.device).long(), N_LOA).to(z.dtype)], dim=1)
        )

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        return self.head_logits(self.embed(x, lengths), b)
