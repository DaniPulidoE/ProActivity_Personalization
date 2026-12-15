"""State-null ablation input: scramble the per-frame stream within (driver, session).

Each prompt window receives the frames of a different window from the same
driver and session, drawn by a seeded derangement. Both prompts of a window get
the same donor, because both prompts of a window share their frames in the
source. Every recipient segment keeps its identity, function and label fields
(``KEEP_FIELDS``). The encoded FCD block (columns 0-11) is a function of
``functionname`` only, so it stays the recipient's. Every per-frame column
(12-32: driver state, vehicle, emotion, lab) comes from the donor window.

The scrambled JSONL is a drop-in ``--in`` for ``run_lodo_population`` and
``sweep_l2sp_tau``. Segment first-appearance order, which defines chronology
and the stage-3 support/query split, is preserved. Within a segment the donor's
frames keep their own order and timestamps, so window truncation and
resampling see a real, internally consistent 20 s stream.

Usage::

    uv run --no-sync python -m ProVoice.training_scripts.state_null \\
        --in data/labeled_data.jsonl --seeds 0,1,2 --outdir data/ablations

    # optional end-to-end check on the encoded tensors (about 1 min per seed)
    uv run --no-sync python -m ProVoice.training_scripts.state_null \\
        --in data/labeled_data.jsonl --verify data/ablations/state_null_within_s0.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
from dataclasses import dataclass, field

import numpy as np

LEVELS = [f"Level_{i}" for i in range(1, 6)]

# Constant within a segment in the source (checked by build_index). Taken from
# the recipient, so the label, the function and the bookkeeping never move.
KEEP_FIELDS = (
    "segment_id",
    "participantid",
    "session_id",
    "functionname",
    "FCD",
    "user_loa",
    "LoA",
    *LEVELS,
    "environment",
    "secondary_task",
)

# Columns of the encoded tensor that come from the recipient (FCD) and from the
# donor (everything per-frame). Used by verify_encoded.
FCD_COLS = slice(0, 12)
FRAME_COLS = slice(12, None)

_SEG_RE = re.compile(r"^(?P<session>.+)\|(?P<win>win\d+)p(?P<prompt>\d+)$")


def window_key(segment_id: str) -> tuple[str, str]:
    """Return ``(session, '<session>|winNNN')`` for ``<session>|winNNNpM``."""
    m = _SEG_RE.match(segment_id)
    if m is None:
        raise ValueError(f"segment_id {segment_id!r} is not '<session>|winNNNpM'")
    return m["session"], f"{m['session']}|{m['win']}"


@dataclass
class SourceIndex:
    """Byte-level index of the source JSONL. Built once, shared by all seeds."""

    seg_order: list[str] = field(default_factory=list)
    lines: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    identity: dict[str, dict] = field(default_factory=dict)
    window_of: dict[str, str] = field(default_factory=dict)
    first_seg_of_window: dict[str, str] = field(default_factory=dict)
    groups: dict[tuple[str, str], list[str]] = field(default_factory=dict)


def build_index(path: pathlib.Path) -> SourceIndex:
    """One streaming pass: line offsets, segment order, identity, window groups."""
    idx = SourceIndex()
    group_of_window: dict[str, tuple[str, str]] = {}
    with open(path, "rb") as fh:
        off = 0
        for raw in fh:
            n = len(raw)
            if raw.strip():
                obj = json.loads(raw)
                sid = str(obj["segment_id"])
                ident = {k: obj[k] for k in KEEP_FIELDS if k in obj}
                if sid not in idx.lines:
                    pid = str(obj["participantid"])
                    session, win = window_key(sid)
                    idx.seg_order.append(sid)
                    idx.lines[sid] = []
                    idx.identity[sid] = ident
                    idx.window_of[sid] = win
                    if win not in group_of_window:
                        group_of_window[win] = (pid, session)
                        idx.first_seg_of_window[win] = sid
                        idx.groups.setdefault((pid, session), []).append(win)
                    elif group_of_window[win] != (pid, session):
                        raise ValueError(
                            f"window {win} spans drivers {group_of_window[win]} and {pid}"
                        )
                elif ident != idx.identity[sid]:
                    bad = sorted(
                        k
                        for k in set(ident) | set(idx.identity[sid])
                        if ident.get(k) != idx.identity[sid].get(k)
                    )
                    raise ValueError(
                        f"segment {sid}: KEEP_FIELDS {bad} vary within the segment"
                    )
                idx.lines[sid].append((off, n))
            off += n
    return idx


def derange(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random derangement of ``range(n)`` by rejection (about e draws)."""
    if n < 2:
        raise ValueError(f"cannot derange a group of {n} window(s)")
    ar = np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == ar):
            return p


def make_mapping(idx: SourceIndex, seed: int) -> dict[str, str]:
    """Recipient window -> donor window. Groups are visited in sorted order."""
    rng = np.random.default_rng(seed)
    mapping: dict[str, str] = {}
    for key in sorted(idx.groups):
        wins = idx.groups[key]
        perm = derange(len(wins), rng)
        mapping.update({wins[i]: wins[j] for i, j in enumerate(perm)})
    return mapping


def write_scrambled(
    src: pathlib.Path, idx: SourceIndex, mapping: dict[str, str], out: pathlib.Path
) -> int:
    """Write recipients in source segment order; return the number of lines."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    n_lines = 0
    with open(src, "rb") as fin, open(tmp, "w", encoding="utf-8", newline="\n") as fout:
        for sid in idx.seg_order:
            donor = idx.first_seg_of_window[mapping[idx.window_of[sid]]]
            ident = idx.identity[sid]
            for off, n in idx.lines[donor]:
                fin.seek(off)
                obj = json.loads(fin.read(n))
                for k in KEEP_FIELDS:
                    if k in ident:
                        obj[k] = ident[k]
                    else:
                        obj.pop(k, None)
                fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                n_lines += 1
    os.replace(tmp, out)
    return n_lines


def sha256(path: pathlib.Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _git_state() -> dict:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "dirty": bool(run("git", "status", "--porcelain")),
    }


def scramble(
    src: pathlib.Path,
    seeds: list[int],
    outdir: pathlib.Path,
    idx: SourceIndex | None = None,
) -> list[dict]:
    """Write one scrambled JSONL and one manifest per seed; return the manifests."""
    idx = idx or build_index(src)
    src_info = {"path": str(src), "size": src.stat().st_size, "sha256": sha256(src)}
    manifests = []
    for seed in seeds:
        mapping = make_mapping(idx, seed)
        out = outdir / f"state_null_within_s{seed}.jsonl"
        n_lines = write_scrambled(src, idx, mapping, out)
        man = {
            "ablation": "state_null_within_session",
            "seed": seed,
            "source": src_info,
            "output": {"path": str(out), "n_lines": n_lines, "sha256": sha256(out)},
            "n_segments": len(idx.seg_order),
            "n_windows": len(mapping),
            "n_groups": len(idx.groups),
            "keep_fields": list(KEEP_FIELDS),
            "git": _git_state(),
            "mapping": mapping,
        }
        out.with_suffix(".manifest.json").write_text(
            json.dumps(man, indent=1), encoding="utf-8"
        )
        print(
            f"[state-null] seed {seed}: {len(mapping)} windows in {len(idx.groups)} sessions -> {out}"
        )
        manifests.append(man)
    return manifests


def verify_encoded(
    src: pathlib.Path,
    scrambled: pathlib.Path,
    window_seconds: float = 20.0,
    hz: float = 10.0,
) -> dict:
    """Encode both files and check the column contract on every labelled segment.

    Recipient FCD columns must equal the recipient's original encoding, and the
    per-frame columns must equal the donor window's original encoding exactly.
    """
    import sys

    import pandas as pd

    from ProVoice.models.train_XLSTM import iter_jsonl, normalize_row

    # Same encode path as stage 3 (sweep_l2sp_tau imports it the same way).
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts"))
    from sweep_train_frac import build_segments

    man = json.loads(
        scrambled.with_suffix(".manifest.json").read_text(encoding="utf-8")
    )
    enc = {}
    for name, p in (("orig", src), ("scr", scrambled)):
        df = pd.DataFrame([normalize_row(r) for r in iter_jsonl(p)])
        gids, xs, vs = build_segments(df, window_seconds, hz)
        enc[name] = {g: (x, v) for g, x, v in zip(gids, xs, vs)}
    if list(enc["orig"]) != list(enc["scr"]):
        raise AssertionError(
            "labelled segment order differs between source and scrambled file"
        )
    n_fail = 0
    for sid, (x_s, v_s) in enc["scr"].items():
        x_o, v_o = enc["orig"][sid]
        donor_win = man["mapping"][window_key(sid)[1]]
        donor_sid = next(s for s in enc["orig"] if window_key(s)[1] == donor_win)
        x_d = enc["orig"][donor_sid][0]
        ok = (
            np.array_equal(v_s, v_o)
            and x_s.shape == x_d.shape
            and np.array_equal(x_s[:, FRAME_COLS], x_d[:, FRAME_COLS])
            and np.allclose(x_s[:, FCD_COLS], x_o[0, FCD_COLS])
        )
        n_fail += not ok
    res = {"n_segments": len(enc["scr"]), "n_fail": n_fail}
    print(f"[state-null][verify] {res}")
    if n_fail:
        raise AssertionError(f"{n_fail} segment(s) violate the column contract")
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--in",
        dest="src",
        type=pathlib.Path,
        default=pathlib.Path("data/labeled_data.jsonl"),
    )
    ap.add_argument(
        "--seeds", default="0,1,2", help="comma-separated derangement seeds"
    )
    ap.add_argument(
        "--outdir", type=pathlib.Path, default=pathlib.Path("data/ablations")
    )
    ap.add_argument(
        "--verify",
        type=pathlib.Path,
        default=None,
        help="check an existing scrambled file and exit",
    )
    args = ap.parse_args(argv)
    if args.verify is not None:
        verify_encoded(args.src, args.verify)
        return
    scramble(args.src, [int(s) for s in args.seeds.split(",")], args.outdir)


if __name__ == "__main__":
    main()
