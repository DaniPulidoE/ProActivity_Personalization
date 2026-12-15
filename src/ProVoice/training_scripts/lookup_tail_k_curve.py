"""Arm A0: the driver-only lookup, scored on the exact stage-3 split.

The lookup rule is ``baseline_lookup`` unchanged: the set-MAE-optimal constant
per (driver, function) cell of the first K labels, with the driver constant of
all K labels as the fallback for a function absent from the support.

The split is the one ``sweep_l2sp_tau.sweep_driver`` uses, so A0 and every
learned arm are scored on the same query segments at the same K:

* segments are a driver's labelled segments in JSONL first-appearance order,
  skipping missing or all-zero ``Level_*`` labels (as ``build_segments`` does);
* query = the last ``max(1, round(0.3 * n))`` segments, pool = the rest;
* K follows ``pick_sweep_points(len(pool), 0, k_cap)``, support = pool[:K].

``--check-against`` asserts that n_val and the K grid match a stage-3 CSV for
every driver, which fails loudly if the two protocols ever drift apart.

Usage::

    uv run --no-sync python -m ProVoice.training_scripts.lookup_tail_k_curve \\
        --in data/labeled_data.jsonl --outdir results/ablations/A0_lookup \\
        --check-against results/l2sp_sweep/l2sp_tau_sweep.csv
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from ProVoice.models.train_XLSTM import (
    iter_jsonl,
    normalize_row,
    set_accuracy,
    set_macro_f1,
    set_mae,
    set_qwk,
)
from ProVoice.training_scripts.baseline_lookup import build_table, predict

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
from sweep_train_frac import pick_sweep_points

LEVELS = [f"Level_{i}" for i in range(1, 6)]
COLUMNS = [
    "pid",
    "k",
    "set_mae",
    "set_acc",
    "set_qwk",
    "set_macro_f1",
    "n_val",
    "n_support",
    "n_fallback",
]


def labelled_segments(src: pathlib.Path) -> pd.DataFrame:
    """One row per labelled segment: pid, functionname, marks, in file order."""
    seen: dict[str, dict | None] = {}
    for raw in iter_jsonl(src):
        r = normalize_row(raw)
        sid = str(r["segment_id"])
        if sid in seen:
            continue
        lv = np.asarray([r.get(k, np.nan) for k in LEVELS], dtype=float)
        ok = not np.isnan(lv).any() and lv.sum() > 0
        seen[sid] = (
            {
                "segment_id": sid,
                "pid": str(r["participantid"]),
                "functionname": str(r["functionname"]),
                "marks": (lv > 0).astype(float),
            }
            if ok
            else None
        )
    rows = [v for v in seen.values() if v is not None]
    print(
        f"[A0] {len(rows)} labelled segments ({len(seen) - len(rows)} skipped) from {src}"
    )
    return pd.DataFrame(rows)


def score_driver(g: pd.DataFrame, val_frac: float, k_cap: int) -> list[dict]:
    g = g.reset_index(drop=True)
    n = len(g)
    if n < 3:  # sweep_driver returns no rows below 3 segments
        return []
    n_val = max(1, round(val_frac * n))
    pool, query = g.iloc[: n - n_val], g.iloc[n - n_val :]
    lv = np.stack(query["marks"].to_numpy())
    out = []
    for k in pick_sweep_points(len(pool), 0, k_cap):
        support = pool.iloc[:k]
        table, driver_c = build_table(support, min_cell=1)
        pred, n_fb = predict(query, table, driver_c, "driver_function")
        out.append(
            {
                "pid": g["pid"].iat[0],
                "k": k,
                "set_mae": set_mae(lv, pred),
                "set_acc": set_accuracy(lv, pred),
                "set_qwk": set_qwk(lv, pred, 5),
                "set_macro_f1": set_macro_f1(lv, pred, 5),
                "n_val": n_val,
                "n_support": k,
                "n_fallback": n_fb,
            }
        )
    return out


def check_against(res: pd.DataFrame, ref_csv: pathlib.Path) -> None:
    """Same drivers, same n_val and same K grid as a stage-3 CSV, or exit."""
    ref = pd.read_csv(ref_csv, dtype={"pid": str})
    bad = []
    for pid, r in ref.groupby("pid"):
        mine = res[res["pid"] == pid]
        if set(r["n_val"]) != set(mine["n_val"]) or set(r["k"]) != set(mine["k"]):
            bad.append((pid, sorted(set(r["n_val"])), sorted(set(mine["n_val"]))))
    if set(ref["pid"]) != set(res["pid"]) or bad:
        raise SystemExit(
            f"[A0] split mismatch against {ref_csv}: {bad or 'driver sets differ'}"
        )
    print(
        f"[A0] n_val and K grid match {ref_csv.name} for all {ref['pid'].nunique()} drivers"
    )


def summarize(res: pd.DataFrame, k_max: int) -> dict:
    """Primary endpoint: per-driver mean set-MAE over 1 <= K <= k_max, then mean."""
    per = res[res["k"].between(1, k_max)].groupby("pid")["set_mae"].mean()
    return {
        "arm": "A0_lookup_driver_function",
        "k_range": [1, k_max],
        "mean_set_mae": float(per.mean()),
        "between_driver_sd": float(per.std(ddof=1)),
        "n_drivers": int(per.size),
        "per_driver": {p: float(v) for p, v in per.items()},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--in",
        dest="src",
        type=pathlib.Path,
        default=pathlib.Path("data/labeled_data.jsonl"),
    )
    ap.add_argument(
        "--outdir",
        type=pathlib.Path,
        default=pathlib.Path("results/ablations/A0_lookup"),
    )
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--k-cap", type=int, default=60)
    ap.add_argument("--check-against", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    segs = labelled_segments(args.src)
    rows = [
        r
        for _, g in segs.groupby("pid", sort=True)
        for r in score_driver(g, args.val_frac, args.k_cap)
    ]
    res = pd.DataFrame(rows, columns=COLUMNS)
    if args.check_against is not None:
        check_against(res, args.check_against)
    args.outdir.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.outdir / "lookup_tail_k_curve.csv", index=False)
    summ = summarize(res, args.k_cap)
    (args.outdir / "summary.json").write_text(
        json.dumps(summ, indent=1), encoding="utf-8"
    )
    print(
        f"[A0] mean set-MAE over 1<=K<={args.k_cap}: {summ['mean_set_mae']:.4f} ({summ['n_drivers']} drivers)"
    )


if __name__ == "__main__":
    main()
