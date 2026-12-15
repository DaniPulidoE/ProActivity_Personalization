"""Primary endpoint of the state ablations, and the reproduction check.

Endpoint: per-driver mean set-MAE over 1 <= K <= 60 on the stage-3 split,
averaged over seeds within a driver, then over drivers. Arms are stage-3 CSVs
(``sweep_l2sp_tau`` or ``lookup_tail_k_curve`` output); a ``tau`` column, when
present, is filtered to ``--tau``.

Usage::

    # one arm, several seeds
    uv run --no-sync python -m ProVoice.training_scripts.ablation_endpoint \\
        --arm results/ablations/D-real/seed*/l2sp/l2sp_tau_sweep.csv

    # reproduction check of a retrained arm against the reference run
    uv run --no-sync python -m ProVoice.training_scripts.ablation_endpoint \\
        --arm results/ablations/D-real/seed0/l2sp/l2sp_tau_sweep.csv \\
        --ref results/l2sp_sweep/l2sp_tau_sweep.csv \\
        --lodo results/ablations/D-real/seed0/lodo/lodo_population.csv \\
        --lodo-ref results/lodo/lodo_population.csv

    # paired comparison of two arms (difference = --vs minus --arm)
    uv run --no-sync python -m ProVoice.training_scripts.ablation_endpoint \
        --arm results/ablations/D-real/seed*/l2sp/l2sp_tau_sweep.csv \
        --vs results/ablations/D-null/seed*/l2sp/l2sp_tau_sweep.csv
"""

from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import pandas as pd


def per_driver(paths: list[str], tau: float = 1.0, k_max: int = 60) -> pd.DataFrame:
    """Rows = drivers, columns = one per CSV (seed), values = mean set-MAE over K."""
    cols = {}
    for p in paths:
        df = pd.read_csv(p, dtype={"pid": str})
        if "tau" in df.columns:
            df = df[np.isclose(df["tau"], tau)]
        cols[p] = df[df["k"].between(1, k_max)].groupby("pid")["set_mae"].mean()
    return pd.DataFrame(cols)


def endpoint(paths: list[str], tau: float = 1.0, k_max: int = 60) -> pd.Series:
    """Per-driver endpoint with seeds averaged within driver."""
    return per_driver(paths, tau, k_max).mean(axis=1)


def compare(
    base: pd.Series, other: pd.Series, margins: tuple[float, ...] = (0.10, 0.15)
) -> dict:
    """Paired per-driver test of other - base: Wilcoxon, paired t 90% CI, TOST."""
    from scipy.stats import t, wilcoxon
    from statsmodels.stats.weightstats import ttost_paired

    both = pd.concat({"base": base, "other": other}, axis=1).dropna()
    d = both["other"] - both["base"]
    n, se = len(d), d.std(ddof=1) / np.sqrt(len(d))
    half = t.ppf(0.95, n - 1) * se
    out = {
        "n_drivers": n,
        "base_mean": float(both["base"].mean()),
        "other_mean": float(both["other"].mean()),
        "mean_diff": float(d.mean()),
        "se": float(se),
        "ci90": [float(d.mean() - half), float(d.mean() + half)],
        "n_other_worse": int((d > 0).sum()),
        "identical": bool((d.abs() < 1e-12).all()),
    }
    if out["identical"]:
        # Both tests are undefined at zero variance; the arms are the same model.
        out["wilcoxon_p"] = 1.0
        out.update({f"tost_p_margin_{m:g}": 0.0 for m in margins})
        return out
    out["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    for m in margins:
        out[f"tost_p_margin_{m:g}"] = float(
            ttost_paired(both["other"].to_numpy(), both["base"].to_numpy(), -m, m)[0]
        )
    return out


def _expand(patterns: list[str]) -> list[str]:
    out = [p for pat in patterns for p in sorted(glob.glob(pat))]
    if not out:
        raise SystemExit(f"no files match {patterns}")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--arm",
        nargs="+",
        required=True,
        help="stage-3 CSV(s) of one arm, one per seed",
    )
    ap.add_argument(
        "--ref", default=None, help="reference stage-3 CSV for a reproduction check"
    )
    ap.add_argument("--lodo", default=None, help="retrained lodo_population.csv")
    ap.add_argument("--lodo-ref", default=None, help="reference lodo_population.csv")
    ap.add_argument(
        "--vs",
        nargs="+",
        default=None,
        help="second arm's CSV(s); reports --vs minus --arm",
    )
    ap.add_argument(
        "--margins",
        default="0.10,0.15",
        help="TOST equivalence margins in set-MAE units",
    )
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--k-max", type=int, default=60)
    args = ap.parse_args(argv)

    seeds = per_driver(_expand(args.arm), args.tau, args.k_max)
    ep = seeds.mean(axis=1)
    print(
        f"[endpoint] {seeds.shape[1]} seed(s), {ep.size} drivers: mean {ep.mean():.4f}, "
        f"between-driver SD {ep.std(ddof=1):.4f}"
    )
    if seeds.shape[1] > 1:
        print(
            f"[endpoint] per-seed means: {np.round(seeds.mean().to_numpy(), 4).tolist()}"
        )

    if args.vs:
        other = endpoint(_expand(args.vs), args.tau, args.k_max)
        res = compare(ep, other, tuple(float(m) for m in args.margins.split(",")))
        print("[compare] " + json.dumps(res, indent=1))

    if args.ref:
        ref = endpoint([args.ref], args.tau, args.k_max)
        d = (ep - ref).dropna()
        print(
            f"[repro] stage 3: new {ep.mean():.4f} vs ref {ref.mean():.4f}; per-driver |diff| "
            f"max {d.abs().max():.4f}, mean diff {d.mean():+.4f}"
        )
        print(
            pd.DataFrame({"new": ep, "ref": ref, "diff": ep - ref}).round(4).to_string()
        )
    if args.lodo and args.lodo_ref:
        new = pd.read_csv(args.lodo, dtype={"pid": str}).set_index("pid")[
            "tail_set_mae"
        ]
        ref = pd.read_csv(args.lodo_ref, dtype={"pid": str}).set_index("pid")[
            "tail_set_mae"
        ]
        d = (new - ref).dropna()
        print(
            f"[repro] stage 2 unadapted tail: new {new.mean():.4f} vs ref {ref.mean():.4f}; "
            f"per-driver |diff| max {d.abs().max():.4f}"
        )


if __name__ == "__main__":
    main()
