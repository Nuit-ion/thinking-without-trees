"""Two networks think about the same moves and confer (scripts/two_minds.py)."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import think_longer as tl  # noqa: E402
import two_minds as tm  # noqa: E402
from chessr import paths, wider  # noqa: E402
from test_check_mistakes import RULE, record  # noqa: E402, F401
from test_record_wider import made_up  # noqa: E402
from test_think_longer import run  # noqa: E402


def test_the_share_is_found_on_other_openings():
    """Verdicts = the truth + what both get wrong + what each gets wrong by itself. The best share of the surer one follows from the two errors of its own, and the mix beats both."""
    rng, n = np.random.default_rng(0), 30_000
    sf = np.clip(rng.normal(0.5, 0.05, (n, 4)), 0, 1)
    both, one, two = (rng.normal(0, s, (n, 4)) for s in (0.03, 0.06, 0.03))
    a, b, yes = sf + both + one, sf + both + two, np.ones((n, 4), bool)
    lost, shares, L = tm.conferred((a, yes), (b, yes), sf, np.arange(n) // 10)
    assert len(shares) == 3 and all(0.65 <= s <= 0.95 for s in shares)                               # 0.8 = 6² / (6² + 3²)
    assert lost.mean() < L[-1].mean() - 0.05 and L[-1].mean() < L[0].mean() and len(lost) == n
    # a move that only one of them has thought about may be played, one that neither has may not
    sf = np.array([[0.9, 0.5, 0.4], [0.9, 0.5, 0.4]])
    says = np.array([[0.9, 0.5, 0.4]] * 2)
    know = np.array([[False, True, True], [False, True, True]]), np.array([[False, True, False], [True, True, False]])
    _, _, L = tm.conferred((says, know[0]), (says, know[1]), sf, np.arange(2))
    assert np.allclose(L[10], [40, 0]) and np.allclose(L[0], 40) and np.allclose(L[-1], [40, 0])


@pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")
def test_both_are_put_side_by_side_move_by_move(record, monkeypatch, capsys):                       # noqa: F811
    (folder, d), before = record, made_up

    def other(tokens, ids, whole=False):
        """The same network, but its likeliest moves come last: the candidates stand in another order."""
        w, e, which, best, lp = before(tokens, ids, True)
        lp = np.where(np.isfinite(lp), -np.arange(lp.shape[1])[::-1] * 0.1, -np.inf)
        order = np.argsort(-lp, 1, kind="stable")[:, :6]
        out = (w, e, order, np.take_along_axis(lp, order, 1))
        return [*out, lp] if whole else list(out)
    ask = ["think", "--record", folder / "eight", "--judge", "made up", "--think", folder / "rule.json", "--block", 30, "--rounds", 12]
    run(monkeypatch, folder, *ask, "--price", 0.1, "--run", "one")
    monkeypatch.setattr(sys.modules["test_think_longer"], "made_up", other)
    run(monkeypatch, folder, *ask, "--price", 1, "--run", "two", "--same-moves")
    run(monkeypatch, folder, *ask, "--price", 0.1, "--run", "far", "--same-moves")
    one, two = tm.gathered(folder / "one", [(RULE, 12), (RULE, 0)], 1), tm.gathered(folder / "two", [(RULE, 12)], 1)
    x = tl.taken(folder / "two")
    assert np.allclose(np.where(two["begun"][0], two["said"][0], -np.inf), x["worth"][-1], atol=3e-3) and np.array_equal(two["boards"][0], x["boards"][-1])      # as the run itself has written it down
    a, b, sf = tm.side_by_side(one, two, folder / "labels")
    assert len(sf) == len(one["index"]) and not np.array_equal(one["moves"], two["moves"])
    for r in range(len(sf)):                                                                         # every verdict stands beside the move it is about
        j = int(np.flatnonzero(two["index"] == a["index"][r])[0])
        for k, mv in enumerate(a["moves"][r]):
            if mv >= 0:
                at = int(np.flatnonzero(two["moves"][j] == mv)[0])
                assert b["said"][0, r, k] == two["said"][0, j, at] and b["begun"][0, r, k] == two["begun"][0, j, at]
    monkeypatch.setattr(sys, "argv", ["two_minds.py", "--one", str(folder / "one"), "--two", str(folder / "two"), "--labels", str(folder / "labels"), "--think", str(folder / "rule.json"), "--workers", "1"])
    capsys.readouterr()
    tm.main()
    said = capsys.readouterr().out
    assert said.count("both together") == len(tm.PRICES) and said.count("PASSED") + said.count("MISSED") == 1 and f"{len(sf)} positions" in said
    absent = [[float(x) for x in t.split("a position: ")[1].split(", ")] for t in said.splitlines() if "not recorded" in t]
    assert [len(x) for x in absent] == [len(tm.PRICES), 1] and absent[1] == [0] and max(absent[0]) < 1                                              # (nearly) all that they wanted to think was there
    # beside the second one alone that thinks longer: it needs recordings that go on so far
    longer = dict(asdict(RULE), enough=RULE.enough * 0.2, soft=RULE.soft / 2)
    (folder / "long.json").write_text(json.dumps({"rule": longer, "rounds": 12}))
    monkeypatch.setattr(sys, "argv", [*sys.argv[:4], str(folder / "far"), *sys.argv[5:], "--long", str(folder / "long.json")])
    tm.main()
    more = capsys.readouterr().out
    alone = tm.given_away(*(x["said"][0] for x in [tm.side_by_side(one, tm.gathered(folder / "far", [wider.read_rule(folder / "long.json")], 1), folder / "labels")[1]]), *(x["begun"][0] for x in [tm.side_by_side(one, tm.gathered(
        folder / "far", [wider.read_rule(folder / "long.json")], 1), folder / "labels")[1]]), sf)
    assert more.count("both together") == len(tm.PRICES) + 2 and more.count("PASSED") + more.count("MISSED") == 2 and f"gives away {alone.mean():.3f}, less than by rule.json" in more
    boards = [int(t.split("long.json: ")[1].split(" boards")[0]) for t in more.splitlines() if t.startswith("the second one alone by")]
    assert boards[0] > two["boards"][0].mean() + 5
    first = [t for t in said.splitlines() if "the first one thinks" in t], [t for t in more.splitlines() if "the first one thinks" in t]
    assert [t.split("; the second")[0] for t in first[0]] == [t.split("; the second")[0] for t in first[1]]
