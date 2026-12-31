"""A match shared by several machines: the result of all parts together, and none while something is missing."""
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import join_match  # noqa: E402


def part(folder, k, n, openings=6, **args):
    folder.mkdir()
    (folder / "args.json").write_text(json.dumps({"new": "a", "old": "b", "part": f"{k}/{n}", "precision": "float32", **args}))
    with gzip.open(folder / "new_vs_old.jsonl.gz", "wt") as f:
        for i in range(k, openings, n):
            for w in (True, False):                                   # the new one wins with White and draws with Black
                f.write(json.dumps({"opening": i, "white": w, "uid": 2 * i + (not w), "nodes": 0, "fen": str(i), "score": 1.0 if w else 0.5,
                                    "reason": "checkmate" if w else "repetition", "plies": 40, "moves": f"{i} {w}"}) + "\n")
    return str(folder)


def join(monkeypatch, tmp_path, *parts):
    monkeypatch.setattr(join_match.paths, "MATCHES", tmp_path)
    monkeypatch.setattr(sys, "argv", ["join_match.py", "--name", "whole", "--openings", "6", "--parts", *parts])
    join_match.main()
    return json.loads((tmp_path / "whole/summary.json").read_text())["players"]["new_vs_old"]


def test_parts_make_the_whole_match(monkeypatch, tmp_path):
    res = join(monkeypatch, tmp_path, part(tmp_path / "x", 1, 2), part(tmp_path / "y", 0, 2))
    assert res["n"] == res["distinct_games"] == 12 and res["rungs"]["0"]["score"] == 0.75
    assert res["rungs"]["0"]["win"] == res["rungs"]["0"]["draw"] == 0.5


def test_no_result_from_a_part(monkeypatch, tmp_path):
    x, y = part(tmp_path / "x", 0, 2), part(tmp_path / "y", 1, 2)
    for parts in ([x], [x, y, y]):
        with pytest.raises(SystemExit, match="no result"):
            join(monkeypatch, tmp_path, *parts)
    assert not (tmp_path / "whole").exists()


@pytest.mark.parametrize("other", [{"new": "c"}, {"think": "second.json"}, {"old_thinks": True}, {"old_think": "think.json"}])
def test_other_players_are_not_mixed_in(monkeypatch, tmp_path, other):
    with pytest.raises(AssertionError, match="different players"):
        join(monkeypatch, tmp_path, part(tmp_path / "x", 0, 2), part(tmp_path / "y", 1, 2, **other))
