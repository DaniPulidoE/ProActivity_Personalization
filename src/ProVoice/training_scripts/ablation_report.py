"""M5 report of the state ablations: arm endpoints, C1-C3 with Holm, K curves.

Arms (stage-3 split, mean set-MAE over 1 <= K <= 60, seeds averaged within
driver):

* A0      driver-only lookup (deterministic)
* D-real  xLSTM, L2-SP head adaptation at tau = 1
* D-null  D-real on the within-session state scramble
* R-real  xLSTM residual over the lookup, trained from scratch
* R-null  R-real on the within-session state scramble

Confirmatory family (Holm over three tests, separately for the Wilcoxon and
for each TOST margin):

* C1  D-null - D-real   does the state stream help the adapted model?
* C2  R-real - A0       does the learned residual improve on the lookup?
* C3  R-null - R-real   does the state stream help the residual?

``D-real - A0`` is reported as a descriptive contrast outside the family.

Usage::

    uv run --no-sync python -m ProVoice.training_scripts.ablation_report
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from ProVoice.training_scripts.ablation_endpoint import _expand, compare, per_driver

ROOT = "results/ablations"
ARMS = {
    "A0": f"{ROOT}/A0_lookup/lookup_tail_k_curve.csv",
    "D-real": f"{ROOT}/D-real/seed*/l2sp/l2sp_tau_sweep.csv",
    "D-null": f"{ROOT}/D-null/seed*/l2sp/l2sp_tau_sweep.csv",
    "R-real": f"{ROOT}/R-real/seed*/residual_k_curve.csv",
    "R-null": f"{ROOT}/R-null/seed*/residual_k_curve.csv",
}
FAMILY = {
    "C1": ("D-real", "D-null"),
    "C2": ("A0", "R-real"),
    "C3": ("R-real", "R-null"),
}
DESCRIPTIVE = {"D-real vs A0": ("A0", "D-real")}


def k_curve(paths: list[str], k_max: int, tau: float = 1.0) -> pd.Series:
    """Mean set-MAE per K: seeds averaged within driver, then drivers averaged."""
    frames = []
    for p in paths:
        df = pd.read_csv(p, dtype={"pid": str})
        if "tau" in df.columns:
            df = df[np.isclose(df["tau"], tau)]
        frames.append(df[df["k"].between(1, k_max)][["pid", "k", "set_mae"]])
    allr = pd.concat(frames)
    return allr.groupby(["pid", "k"])["set_mae"].mean().groupby("k").mean()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", default=ROOT)
    ap.add_argument("--k-max", type=int, default=60)
    ap.add_argument("--margins", default="0.10,0.15")
    a = ap.parse_args(argv)
    margins = tuple(float(m) for m in a.margins.split(","))

    files = {arm: _expand([pat]) for arm, pat in ARMS.items()}
    seeds = {arm: per_driver(f, k_max=a.k_max) for arm, f in files.items()}
    ep = {arm: s.mean(axis=1) for arm, s in seeds.items()}

    arms = {
        arm: {
            "n_seeds": s.shape[1],
            "n_drivers": int(ep[arm].size),
            "mean": float(ep[arm].mean()),
            "between_driver_sd": float(ep[arm].std(ddof=1)),
            "per_seed_mean": [float(v) for v in s.mean().to_numpy()],
            "files": files[arm],
        }
        for arm, s in seeds.items()
    }
    comps = {
        c: compare(ep[b], ep[o], margins) | {"base": b, "other": o}
        for c, (b, o) in FAMILY.items()
    }
    keys = ["wilcoxon_p"] + [f"tost_p_margin_{m:g}" for m in margins]
    for key in keys:
        adj = multipletests([comps[c][key] for c in FAMILY], method="holm")[1]
        for c, p in zip(FAMILY, adj):
            comps[c][f"{key}_holm"] = float(p)
    desc = {
        c: compare(ep[b], ep[o], margins) | {"base": b, "other": o}
        for c, (b, o) in DESCRIPTIVE.items()
    }

    out = pathlib.Path(a.outdir)
    curves = pd.DataFrame({arm: k_curve(f, a.k_max) for arm, f in files.items()})
    curves.to_csv(out / "report_k_curve.csv")
    per = pd.DataFrame(ep)
    per.to_csv(out / "report_per_driver.csv")
    rep = {
        "k_range": [1, a.k_max],
        "margins": margins,
        "arms": arms,
        "family": comps,
        "descriptive": desc,
    }
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")

    print("arm      seeds  mean    SD     per-seed")
    for arm, r in arms.items():
        print(
            f"{arm:8s} {r['n_seeds']:>5d}  {r['mean']:.4f} {r['between_driver_sd']:.4f} {np.round(r['per_seed_mean'], 4).tolist()}"
        )
    print(
        "\ncontrast             diff     SE      90% CI             worse  Wilcoxon(Holm)   "
        + "  ".join(f"TOST{m:g}(Holm)" for m in margins)
    )
    for c, r in {**comps, **desc}.items():
        tost = "  ".join(
            f"{r[f'tost_p_margin_{m:g}']:.3f}({r.get(f'tost_p_margin_{m:g}_holm', float('nan')):.3f})"
            for m in margins
        )
        print(
            f"{c:5s} {r['other']:>6s}-{r['base']:<7s} {r['mean_diff']:+.4f} {r['se']:.4f} "
            f"[{r['ci90'][0]:+.3f}, {r['ci90'][1]:+.3f}]  {r['n_other_worse']:>2d}/{r['n_drivers']}  "
            f"{r['wilcoxon_p']:.3f}({r.get('wilcoxon_p_holm', float('nan')):.3f})       {tost}"
        )
    print(f"\nK curve (mean set-MAE):\n{curves.round(3).T.to_string()}")
    print(f"\n-> {out / 'report.json'}, report_k_curve.csv, report_per_driver.csv")


if __name__ == "__main__":
    main()
