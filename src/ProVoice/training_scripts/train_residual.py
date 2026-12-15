"""Train and score the residual arms (R-real, R-null) of the state ablations.

The backbone is trained from scratch on residual targets (``models/residual``).
Optimizer, batch size, warmup, gradient clipping, weight-decay groups, learning
rate and dropout mirror ``train_XLSTM`` at the FINAL population config, so the
only differences from arm D are the target, the head input and the epoch count.

Subcommands:

``select``  6 validation folds x seeds, up to ``--epochs`` epochs each. After
            every epoch the validation drivers are scored on the stage-3
            protocol (mean set-MAE over 1 <= K <= 60). E* is the smallest epoch
            whose fold-mean is within one fold-level SE of the minimum.
``lodo``    12 held-out-driver models at E*, each scored on its held-out driver
            on the stage-3 split. Output CSV has the stage-3 schema, so
            ``ablation_endpoint`` reads it directly. No head adaptation: the
            driver's K labels enter only through the lookup baseline.

Usage::

    uv run --no-sync python -m ProVoice.training_scripts.train_residual select \\
        --in data/labeled_data.jsonl --outdir results/ablations/R-select
    uv run --no-sync python -m ProVoice.training_scripts.train_residual lodo \\
        --in data/labeled_data.jsonl --epochs-from results/ablations/R-select/selected_residual.json \\
        --seed 0 --ckpt-dir trained_models/ablations/R-real/seed0 --outdir results/ablations/R-real/seed0
"""

from __future__ import annotations

import argparse
import glob
import json
import pathlib
import sys
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ProVoice.models.residual import (
    N_LOA,
    ResidualXLSTM,
    baseline_matrix,
    decode,
    residual_levels,
    window_starts,
)
from ProVoice.models.train_XLSTM import (
    iter_jsonl,
    normalize_row,
    set_accuracy,
    set_macro_f1,
    set_mae,
    set_qwk,
    set_seed,
)
from ProVoice.models.xlstm_model import D_IN, soft_corn_loss
from ProVoice.training_scripts.folds import ALL_PIDS, VALIDATION_FOLDS

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
from sweep_train_frac import K_GRID_BASE, build_segments, pick_sweep_points

VAL_FRAC = 0.3
K_CAP = 60
TRAIN_KS = np.asarray([k for k in K_GRID_BASE if k <= K_CAP])
# train_XLSTM defaults that run_lodo_population does not override.
BATCH, WEIGHT_DECAY, GRAD_CLIP, WARMUP_EPOCHS = 16, 1e-4, 1.0, 3.0


@dataclass
class Data:
    X: torch.Tensor  # (N, T, D_IN), right-padded
    L: torch.Tensor  # (N,) true lengths
    marks: np.ndarray  # (N, 5) multi-hot
    by_pid: dict  # pid -> {"idx", "start", "B"}
    source: dict


def load_data(src: pathlib.Path, window_seconds: float, hz: float, device: str) -> Data:
    """Encode every labelled segment once (stage-3 encode path), cached by file identity."""
    st = src.stat()
    ident = {
        "path": str(src),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "window": window_seconds,
        "hz": hz,
    }
    cache = (
        pathlib.Path("data/cache")
        / f"residual_{src.stem}_w{window_seconds:g}_hz{hz:g}.npz"
    )
    T = round(window_seconds * hz)
    if cache.exists() and json.loads(str(np.load(cache)["meta"])) == ident:
        z = np.load(cache)
        X, L, marks, pid, fn, sid = (
            z[k] for k in ("X", "L", "marks", "pid", "fn", "sid")
        )
        print(f"[data] cache hit {cache}")
    else:
        t0 = time.time()
        df = pd.DataFrame([normalize_row(r) for r in iter_jsonl(src)])
        first = df.drop_duplicates("segment_id").set_index("segment_id")
        gids, Xs, vs = build_segments(df, window_seconds=window_seconds, resample_hz=hz)
        del df
        X = np.zeros((len(Xs), T, D_IN), dtype=np.float32)
        L = np.zeros(len(Xs), dtype=np.int64)
        for i, x in enumerate(Xs):
            x = x[-T:]
            X[i, : len(x)], L[i] = x, len(x)
        marks = np.stack(vs).astype(np.float32)
        pid = np.asarray(first.loc[gids, "participantid"], dtype=str)
        fn = np.asarray(first.loc[gids, "functionname"], dtype=str)
        sid = np.asarray(gids, dtype=str)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache,
            X=X,
            L=L,
            marks=marks,
            pid=pid,
            fn=fn,
            sid=sid,
            meta=json.dumps(ident),
        )
        print(
            f"[data] encoded {len(gids)} segments in {time.time() - t0:.0f} s -> {cache}"
        )
    by_pid = {}
    for p in sorted(set(pid)):
        idx = np.flatnonzero(pid == p)  # file order = chronological within driver
        by_pid[p] = {
            "idx": idx,
            "start": window_starts(list(sid[idx])),
            "B": baseline_matrix(marks[idx], list(fn[idx])),
        }
    return Data(
        torch.from_numpy(X).to(device),
        torch.from_numpy(L).to(device),
        marks,
        by_pid,
        ident,
    )


def driver_rows(
    model: ResidualXLSTM,
    data: Data,
    pid: str,
    k_cap: int = K_CAP,
    above_cap: bool = True,
) -> list[dict]:
    """Stage-3 split for one driver: query = last 30 %, support = pool[:K]."""
    d = data.by_pid[pid]
    n = len(d["idx"])
    if n < 3:
        return []
    n_val = max(1, round(VAL_FRAC * n))
    q = np.arange(n - n_val, n)
    lv = data.marks[d["idx"][q]]
    model.eval()
    with torch.no_grad():
        gq = torch.as_tensor(d["idx"][q], device=data.X.device)
        z = model.embed(data.X[gq], data.L[gq])
        rows = []
        for k in pick_sweep_points(n - n_val, 0, k_cap):
            if k > k_cap and not above_cap:
                continue
            b = torch.as_tensor(d["B"][k, q], device=z.device)
            pred = decode(model.head_logits(z, b), b).cpu().numpy()
            b_np = d["B"][k, q]
            rows.append(
                {
                    "pid": pid,
                    "k": k,
                    "set_mae": set_mae(lv, pred),
                    "set_acc": set_accuracy(lv, pred),
                    "set_qwk": set_qwk(lv, pred, N_LOA),
                    "set_macro_f1": set_macro_f1(lv, pred, N_LOA),
                    "n_val": n_val,
                    "base_set_mae": set_mae(lv, b_np),
                    "frac_shifted": float(np.mean(pred != b_np)),
                }
            )
    return rows


def fit(
    data: Data,
    train_pids,
    epochs: int,
    seed: int,
    lr: float,
    dropout: float,
    val_pids=(),
) -> tuple:
    """Train from scratch; return (model, per-epoch curve on val_pids)."""
    set_seed(seed)
    dev = data.X.device
    model = ResidualXLSTM(context_length=data.X.shape[1], dropout=dropout).to(dev)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (
            no_decay if name.endswith(".bias") or "learnable_skip" in name else decay
        ).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": WEIGHT_DECAY},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )
    # Training items: every segment of a training driver that has a non-empty history.
    items = [
        (p, i) for p in train_pids for i in np.flatnonzero(data.by_pid[p]["start"] > 0)
    ]
    gidx = np.asarray([data.by_pid[p]["idx"][i] for p, i in items])
    start = np.asarray([data.by_pid[p]["start"][i] for p, i in items])
    steps = int(np.ceil(len(items) / BATCH))
    warm = round(WARMUP_EPOCHS * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    rng = np.random.default_rng(seed)
    curve = []
    for ep in range(1, epochs + 1):
        # Fresh history size per item and epoch, uniform over the evaluation grid.
        s = np.minimum(rng.choice(TRAIN_KS, len(items)), start)
        b = np.asarray([data.by_pid[p]["B"][s_j, i] for (p, i), s_j in zip(items, s)])
        tgt = torch.from_numpy(residual_levels(data.marks[gidx], b)).to(dev)
        bt = torch.from_numpy(b).to(dev)
        gt = torch.from_numpy(gidx).to(dev)
        model.train()
        tot = 0.0
        for j in torch.randperm(len(items), device=dev).split(BATCH):
            loss = soft_corn_loss(model(data.X[gt[j]], data.L[gt[j]], bt[j]), tgt[j])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            tot += loss.item() * len(j)
        row = {"epoch": ep, "train_loss": tot / len(items)}
        for p in val_pids:
            r = pd.DataFrame(driver_rows(model, data, p, above_cap=False))
            row[f"val_{p}"], row[f"base_{p}"] = (
                r["set_mae"].mean(),
                r["base_set_mae"].mean(),
            )
        if val_pids:
            row["val_endpoint"] = float(np.mean([row[f"val_{p}"] for p in val_pids]))
            row["base_endpoint"] = float(np.mean([row[f"base_{p}"] for p in val_pids]))
        curve.append(row)
        print(
            f"  [ep {ep:02d}] loss {row['train_loss']:.4f}"
            + (
                f"  val {row['val_endpoint']:.4f} (lookup {row['base_endpoint']:.4f})"
                if val_pids
                else ""
            ),
            flush=True,
        )
    return model, curve


def one_se_epoch(curves: pd.DataFrame) -> dict:
    """Seeds averaged within fold; E* = first epoch within 1 fold-SE of the minimum."""
    per_fold = curves.groupby(["fold", "epoch"])["val_endpoint"].mean().unstack("epoch")
    m = per_fold.mean()
    se = per_fold.std(ddof=1) / np.sqrt(len(per_fold))
    e_min = int(m.idxmin())
    e_star = int(m.index[m <= m[e_min] + se[e_min]].min())
    return {
        "epochs": e_star,
        "epoch_min": e_min,
        "val_at_min": float(m[e_min]),
        "se_at_min": float(se[e_min]),
        "val_at_estar": float(m[e_star]),
        "lookup_val": float(curves.groupby("fold")["base_endpoint"].first().mean()),
        "n_folds": len(per_fold),
        "rule": "seeds averaged within fold; smallest epoch with fold-mean <= min + fold-level SE at min",
        "curve_mean": {int(k): float(v) for k, v in m.items()},
    }


def _config(path: str) -> dict:
    cfg = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return {
        "lr": float(cfg["lr"]),
        "dropout": float(cfg["dropout"]),
        "window_seconds": float(cfg["window_seconds"]),
    }


def cmd_select(a) -> None:
    cfg = _config(a.selected)
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(pathlib.Path(a.src), cfg["window_seconds"], a.hz, a.device)
    folds = (
        [int(f) for f in a.folds.split(",")]
        if a.folds
        else range(len(VALIDATION_FOLDS))
    )
    for fi in folds:
        val = list(VALIDATION_FOLDS[fi])
        train = [p for p in ALL_PIDS if p not in val]
        for seed in (int(s) for s in a.seeds.split(",")):
            f = out / f"curve_f{fi}_s{seed}.csv"
            if f.exists():
                continue
            print(f"[select] fold {fi} val={val} seed {seed}", flush=True)
            _, curve = fit(
                data, train, a.epochs, seed, cfg["lr"], cfg["dropout"], val_pids=val
            )
            pd.DataFrame(curve).assign(fold=fi, seed=seed).to_csv(f, index=False)
    files = sorted(glob.glob(str(out / "curve_f*_s*.csv")))
    curves = pd.concat([pd.read_csv(f) for f in files])
    if curves["fold"].nunique() < len(VALIDATION_FOLDS):
        print(
            f"[select] {curves['fold'].nunique()} of {len(VALIDATION_FOLDS)} folds present; no selection yet"
        )
        return
    sel = {
        **one_se_epoch(curves),
        **cfg,
        "seeds": sorted(curves["seed"].unique().tolist()),
        "source": data.source,
    }
    (out / "selected_residual.json").write_text(
        json.dumps(sel, indent=1), encoding="utf-8"
    )
    print(
        f"[select] E* = {sel['epochs']} (min at {sel['epoch_min']}: {sel['val_at_min']:.4f} +- {sel['se_at_min']:.4f};"
        f" lookup {sel['lookup_val']:.4f})"
    )


def cmd_lodo(a) -> None:
    cfg = _config(a.selected)
    epochs = (
        a.epochs
        or json.loads(pathlib.Path(a.epochs_from).read_text(encoding="utf-8"))["epochs"]
    )
    ck, out = pathlib.Path(a.ckpt_dir), pathlib.Path(a.outdir)
    ck.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(pathlib.Path(a.src), cfg["window_seconds"], a.hz, a.device)
    rows = []
    for pid in [p for p in ALL_PIDS if not a.pids or p in a.pids.split(",")]:
        f = ck / f"res_heldout_{pid}.pt"
        if f.exists():
            blob = torch.load(f, map_location=a.device, weights_only=False)
            model = ResidualXLSTM(**blob["arch"]).to(a.device)
            model.load_state_dict(blob["state_dict"])
        else:
            print(
                f"[lodo] {pid}: training on 11 drivers, {epochs} epochs, seed {a.seed}",
                flush=True,
            )
            model, _ = fit(
                data,
                [p for p in ALL_PIDS if p != pid],
                epochs,
                a.seed,
                cfg["lr"],
                cfg["dropout"],
            )
            arch = {"context_length": int(data.X.shape[1]), "dropout": cfg["dropout"]}
            meta = {
                "heldout": pid,
                "epochs": epochs,
                "seed": a.seed,
                **cfg,
                "source": data.source,
            }
            torch.save(
                {"arch": arch, "state_dict": model.state_dict(), "meta": meta}, f
            )
        r = driver_rows(model, data, pid)
        rows += r
        e = pd.DataFrame(r)
        e = e[e["k"] <= K_CAP]
        print(
            f"[lodo] {pid}: set-MAE {e['set_mae'].mean():.4f} vs lookup {e['base_set_mae'].mean():.4f}",
            flush=True,
        )
    res = pd.DataFrame(rows)
    res.to_csv(out / "residual_k_curve.csv", index=False)
    e = res[res["k"] <= K_CAP].groupby("pid")[["set_mae", "base_set_mae"]].mean().mean()
    print(
        f"[lodo] endpoint {e['set_mae']:.4f} vs lookup {e['base_set_mae']:.4f} -> {out / 'residual_k_curve.csv'}"
    )


def compare_curves(dir_a: str, dir_b: str) -> tuple[pd.DataFrame, dict]:
    """Per-epoch paired difference b - a of two selection-curve sets.

    Runs are paired by (fold, seed) and seeds are averaged within fold, so the
    SE and the 90 % CI are over the 6 validation folds.
    """
    from scipy.stats import t

    def load(d: str) -> pd.DataFrame:
        files = sorted(glob.glob(str(pathlib.Path(d) / "curve_f*_s*.csv")))
        if not files:
            raise SystemExit(f"no curve files in {d}")
        return pd.concat([pd.read_csv(f) for f in files])

    ca, cb = load(dir_a), load(dir_b)
    runs_a, runs_b = (
        set(map(tuple, c[["fold", "seed"]].drop_duplicates().to_numpy()))
        for c in (ca, cb)
    )
    if runs_a != runs_b:
        raise SystemExit(f"unpaired runs: {sorted(runs_a ^ runs_b)}")
    a, b = (
        c.groupby(["fold", "epoch"])["val_endpoint"].mean().unstack("epoch")
        for c in (ca, cb)
    )
    d = b - a
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    half = t.ppf(0.95, n - 1) * se
    table = pd.DataFrame(
        {
            "a": a.mean(),
            "b": b.mean(),
            "diff": d.mean(),
            "se": se,
            "ci90_lo": d.mean() - half,
            "ci90_hi": d.mean() + half,
            "n_folds_b_worse": (d > 0).sum(),
        }
    )
    summ = {}
    for name, cols in (
        ("all_epochs", d.columns),
        ("epochs_2_plus", d.columns[d.columns >= 2]),
    ):
        x = d[cols].mean(axis=1)  # per-fold mean over epochs
        sx = x.std(ddof=1) / np.sqrt(n)
        summ[name] = {
            "diff": float(x.mean()),
            "se": float(sx),
            "ci90": [
                float(x.mean() - t.ppf(0.95, n - 1) * sx),
                float(x.mean() + t.ppf(0.95, n - 1) * sx),
            ],
            "n_folds_b_worse": int((x > 0).sum()),
        }
    return table, summ


def cmd_compare(a) -> None:
    table, summ = compare_curves(a.a, a.b)
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "curve_comparison.csv")
    (out / "curve_comparison.json").write_text(
        json.dumps({"a": a.a, "b": a.b, **summ}, indent=1), encoding="utf-8"
    )
    print(table.round(4).to_string())
    print(json.dumps(summ, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "lodo"):
        p = sub.add_parser(name)
        p.add_argument("--in", dest="src", default="data/labeled_data.jsonl")
        p.add_argument(
            "--selected",
            default="results/pop_adapt_full/selected_population_FINAL.json",
        )
        p.add_argument("--hz", type=float, default=10.0)
        p.add_argument(
            "--device", default="cuda" if torch.cuda.is_available() else "cpu"
        )
        p.add_argument("--outdir", required=True)
    s = sub.choices["select"]
    s.add_argument("--epochs", type=int, default=30)
    s.add_argument("--seeds", default="0,1")
    s.add_argument(
        "--folds", default="", help="comma-separated fold indices; default all six"
    )
    lo = sub.choices["lodo"]
    lo.add_argument("--epochs", type=int, default=0, help="overrides --epochs-from")
    lo.add_argument(
        "--epochs-from", default="results/ablations/R-select/selected_residual.json"
    )
    lo.add_argument("--seed", type=int, default=0)
    lo.add_argument("--ckpt-dir", required=True)
    lo.add_argument("--pids", default="")
    c = sub.add_parser(
        "compare",
        help="paired per-epoch comparison of two selection-curve dirs (b - a)",
    )
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--outdir", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        cmd_compare(a)
        return
    print(
        f"[device] {a.device}"
        + (f" ({torch.cuda.get_device_name(0)})" if a.device == "cuda" else "")
    )
    {"select": cmd_select, "lodo": cmd_lodo}[a.cmd](a)


if __name__ == "__main__":
    main()
