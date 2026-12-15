"""Tests for the state-null scramble on a synthetic interleaved JSONL.

Run: uv run --no-sync --with pytest python -m pytest tests -q
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pytest

from ProVoice.training_scripts import state_null as sn

# (pid, session, n_windows); frame counts vary per window so a count mismatch shows.
LAYOUT = [("001", "sessA", 4), ("001", "sessB", 3), ("002", "sessC", 5)]


def _frames(win_no: int) -> int:
    return 3 + win_no % 3


def _write_source(path):
    """p1/p2 lines interleaved per frame, both prompts with identical frames."""
    lines = []
    for pid, sess, n_win in LAYOUT:
        for w in range(n_win):
            for f in range(_frames(w)):
                for p in (1, 2):
                    lines.append(
                        {
                            "timestamp": f"10:{w:02d}:{f:02d}.000",
                            "perclos": float(f"{w}.{f}"),
                            "speed_ratio_max": 0.1 * f,
                            "session_id": sess,
                            "participantid": pid,
                            "functionname": f"func{(w + p) % 3}",
                            "FCD": {"x": w},
                            "LoA": None,
                            "environment": "city",
                            "secondary_task": "none",
                            "segment_id": f"{sess}|win{w:03d}p{p}",
                            "user_loa": str((w + p) % 5),
                            **{
                                f"Level_{i}": int(i - 1 == (w + p) % 5)
                                for i in range(1, 6)
                            },
                        }
                    )
    path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    return lines


def _by_segment(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["segment_id"]].append(r)
    return out


def _read(path):
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


@pytest.fixture
def scrambled(tmp_path):
    src = tmp_path / "src.jsonl"
    rows = _write_source(src)
    mans = sn.scramble(src, [0, 1], tmp_path / "out")
    out = {
        m["seed"]: _read(tmp_path / "out" / f"state_null_within_s{m['seed']}.jsonl")
        for m in mans
    }
    return rows, {m["seed"]: m for m in mans}, out


def _first_appearance(rows):
    return list(dict.fromkeys(r["segment_id"] for r in rows))


def test_donor_is_other_window_same_session(scrambled):
    _, mans, _ = scrambled
    for man in mans.values():
        for rec, don in man["mapping"].items():
            assert rec != don
            assert rec.split("|")[0] == don.split("|")[0]


def test_mapping_is_bijection_per_session(scrambled):
    _, mans, _ = scrambled
    for man in mans.values():
        by_sess = defaultdict(lambda: ([], []))
        for rec, don in man["mapping"].items():
            by_sess[rec.split("|")[0]][0].append(rec)
            by_sess[rec.split("|")[0]][1].append(don)
        for recs, dons in by_sess.values():
            assert sorted(recs) == sorted(dons)


def test_frames_come_from_donor_and_both_prompts_share_them(scrambled):
    rows, mans, out = scrambled
    src = _by_segment(rows)
    for seed, scr_rows in out.items():
        scr = _by_segment(scr_rows)
        for sid, frames in scr.items():
            win = sid.rsplit("p", 1)[0]
            donor = src[f"{man_donor(mans[seed], win)}p1"]
            assert len(frames) == len(donor)
            for a, b in zip(frames, donor):
                assert (a["perclos"], a["timestamp"], a["speed_ratio_max"]) == (
                    b["perclos"],
                    b["timestamp"],
                    b["speed_ratio_max"],
                )
        for sid in scr:
            if sid.endswith("p1"):
                p2 = sid[:-1] + "2"
                assert [f["perclos"] for f in scr[sid]] == [
                    f["perclos"] for f in scr[p2]
                ]


def man_donor(man, win):
    return man["mapping"][win]


def test_identity_and_labels_unchanged(scrambled):
    rows, _, out = scrambled
    src = _by_segment(rows)
    for scr_rows in out.values():
        for sid, frames in _by_segment(scr_rows).items():
            want = {k: src[sid][0][k] for k in sn.KEEP_FIELDS}
            for f in frames:
                assert {k: f[k] for k in sn.KEEP_FIELDS} == want


def test_segment_order_preserved(scrambled):
    rows, _, out = scrambled
    for scr_rows in out.values():
        assert _first_appearance(scr_rows) == _first_appearance(rows)


def test_seed_determinism(scrambled, tmp_path):
    _, mans, _ = scrambled
    again = sn.scramble(tmp_path / "src.jsonl", [0], tmp_path / "again")[0]
    assert again["mapping"] == mans[0]["mapping"]
    assert again["output"]["sha256"] == mans[0]["output"]["sha256"]
    assert mans[0]["mapping"] != mans[1]["mapping"]


def test_derange_has_no_fixed_points():
    rng = np.random.default_rng(0)
    for n in range(2, 40):
        p = sn.derange(n, rng)
        assert sorted(p) == list(range(n))
        assert not np.any(p == np.arange(n))
    with pytest.raises(ValueError):
        sn.derange(1, rng)


def test_varying_label_within_segment_raises(tmp_path):
    src = tmp_path / "bad.jsonl"
    rows = _write_source(src)
    rows[2]["Level_1"] = 1 - rows[2]["Level_1"]  # same segment as rows[0], frame 1
    assert rows[2]["segment_id"] == rows[0]["segment_id"]
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vary within the segment"):
        sn.build_index(src)


def test_bad_segment_id_raises():
    with pytest.raises(ValueError):
        sn.window_key("no-window-suffix")
