"""Why does the player that thinks on still go wrong (scripts/check_mistakes.py)? The tool from end to end with a made-up network and the real Stockfish, for both ways of thinking (chessr/thinking.py and wider.py)."""
import json
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import check_mistakes as cm  # noqa: E402
import label_candidates  # noqa: E402
import make_practice  # noqa: E402
import record_thoughts as rt  # noqa: E402
import record_wider as rw  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402
from chessr.thinking import packed  # noqa: E402
from test_record_thoughts import boards, made_up as made_up_before  # noqa: E402
from test_record_wider import made_up  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")
RULE = wider.Rule(own=0.128, soft=0.0175, prior=0.149, trust=0.00393, doubt=1.55, least=0.008, theirs=0.9, ours=0.9, share=0.9, enough=0.002, candidates=8)


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    folder = tmp_path_factory.mktemp("runs")
    bs = [b for b in boards(60, 1, (6, 24)) if len(list(b.legal_moves)) > 5][:30]
    n, rng = len(bs), np.random.default_rng(2)
    d = {"tokens": np.stack([enc.encode_board(b) for b in bs]), "group": np.arange(n), "moves": np.stack([rng.permutation(enc.legal_move_indices(b))[:4] for b in bs]), "sf": rng.random((n, 4))}
    make_practice._start(500, 1, False)
    (folder / "eight").mkdir()
    (folder / "labels").mkdir()
    np.savez(folder / "eight/positions.npz", **d)
    for part in range(2):
        x, _ = rw.block(d, np.arange(part, n, 2), made_up, 8)
        np.savez(folder / f"eight/wider_{part:02d}.npz", **wider.packed(x))
        np.savez(folder / f"labels/labels_{part}.npz", index=x["index"], moves=x["moves"], sf=np.array([label_candidates.values((d["tokens"][i], m, 500)) for i, m in zip(x["index"], x["moves"])]), nodes=500)
    (folder / "rule.json").write_text(json.dumps({"rule": vars(RULE), "rounds": 5}))
    return folder, d


def test_the_boards_it_says_were_pictured_are_those_of_the_rule(record):
    folder, d = record
    with np.load(folder / "eight/wider_00.npz") as z:
        x = wider.unpacked(dict(z))
    rec = wider.Record(x)
    *_, (s, count, m) = wider.loops(rec, RULE, 5)
    names = cm.pictured(rec, m)
    assert names.shape == m.v.shape
    for i in range(rec.n):                                                                        # the values at these names are the ones the rule saw
        for b, k in enumerate(names[i]):
            v = np.nan if k < 0 else x["v0"][i, k] if k < 8 else x["w2"][i, (k - 8) // 9].reshape(-1)[(k - 8) % 9]
            assert np.array_equal(v, m.v[i, b], equal_nan=True) or k < 0 and np.isnan(m.v[i, b])
        assert np.isfinite(m.v[i]).sum() + np.isfinite(m.v1[i]).sum() + 1 == count[i]


def test_from_end_to_end(record, monkeypatch, capsys):
    folder, d = record
    monkeypatch.setattr(rw, "looker", lambda a: made_up)
    monkeypatch.setattr(paths, "RUNS", folder)
    monkeypatch.setattr(sys, "argv", ["check_mistakes.py", "--record", str(folder / "eight"), "--labels", str(folder / "labels"), "--judge", "made up", "--think", str(folder / "rule.json"), "--run", "why",
                                      "--nodes", "3000", "--workers", "2", "--n", "14", "--least", "0.01", "--deep", "6"])
    cm.main()
    said, x = capsys.readouterr().out, json.loads((folder / "why/mistakes.json").read_text())
    assert "real mistakes" in said and len(x["mistakes"]) >= 5 and len({y["cause"] for y in x["mistakes"]}) > 1 and sum(map(len, x["causes"].values())) == len(x["mistakes"])
    for y in x["mistakes"]:
        b = chess.Board(y["board"])
        likeliest = {int(m) for m in enc.legal_move_indices(b)[np.argsort(-made_up(enc.encode_board(b)[None], [enc.legal_move_indices(b)], True)[4][0][:len(list(b.legal_moves))])[:8]]}
        assert all(enc.move_to_index(chess.Move.from_uci(y[k]), b.turn) in likeliest for k in ("chosen", "best"))                    # both are among the eight
        if y["cause"] in ("not proposed", "second look", "not reached"):
            assert {"not proposed": y["rank"] > 6, "second look": 4 <= y["rank"] <= 6, "not reached": y["rank"] <= 3}[y["cause"]]


def test_the_way_of_thinking_before(record, tmp_path, monkeypatch, capsys):
    """Four candidates from the practice and the rule of configs/think.json."""
    _, d = record
    make_practice._start(500, 1, False)
    d = d | {"sf": np.array([label_candidates.values((t, m, 500)) for t, m in zip(d["tokens"], d["moves"])])}
    (tmp_path / "before").mkdir()
    np.savez(tmp_path / "before/positions.npz", **d)
    x, _ = rt.block(d, np.arange(len(d["tokens"])), made_up_before)
    np.savez(tmp_path / "before/thoughts_00.npz", **packed(x))
    monkeypatch.setattr(rt, "looker", lambda a: made_up_before)
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["check_mistakes.py", "--record", str(tmp_path / "before"), "--judge", "made up", "--think", str(ROOT / "configs/think.json"), "--run", "why", "--nodes", "2000", "--workers", "2",
                                      "--n", "10", "--least", "0.01", "--deep", "5"])
    cm.main()
    said, x = capsys.readouterr().out, json.loads((tmp_path / "why/mistakes.json").read_text())
    assert "real mistakes" in said and len(x["mistakes"]) >= 3 and sum(map(len, x["causes"].values())) == len(x["mistakes"]) and not x["causes"].get("second look")
