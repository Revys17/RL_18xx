"""1871's stock rounds against the REAL Ruby engine (tobymao/18xx master, the port's reference).

For each vendored Ruby fixture (tests/fixtures/1871), every stock round is played from Ruby's state at its start (the
operating round is a later stage of the port: `g1871_load_for_stock_round` loads the state Ruby has as it starts the
round, tests/fixtures/1871_setup/ruby_sr.jsonl.gz, written by scripts/g1871_ruby_sr.rb in the site's image over a
tobymao clone), then the engine builds and sets up the round itself and plays its recorded actions, the whole state
compared with Ruby's after each and at the round's end (scripts/g1871_sr_check.py, which checks the whole scrape the
same way: docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)"). Buys from the market and from a split parent's
treasury, sales in blocks, pars into the tranches, the Union Bank's purchases, the exchanges, the PEIR hand-off, the
presidency swaps, the pass order and the priority deal, the sold-out moves. A round with a split stops at it (the
split is a later stage).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from tests.title_replay_harness import supported_titles

TITLE = "The Old Prince 1871"

pytestmark = pytest.mark.skipif(TITLE not in supported_titles(), reason="engine lacks 1871")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1871"
RUBY = HERE / "fixtures" / "1871_setup" / "ruby_sr.jsonl.gz"
ROWS = [json.loads(line) for line in gzip.open(RUBY, "rt")] if RUBY.exists() else []
ROUNDS = [(row, rnd) for row in ROWS for rnd in row["rounds"]]


@pytest.mark.parametrize("row,rnd", ROUNDS, ids=[f"{r['file']}-SR{x['n']}" for r, x in ROUNDS])
def test_stock_round_matches_ruby(row, rnd):
    from scripts.g1871_setup_check import _actions_with_fids
    from scripts.g1871_sr_check import check_round

    game = json.loads((FIXTURES / row["file"]).read_text())
    res = check_round(game, rnd, _actions_with_fids(game))
    if res["status"] == "stopped":
        # (a split: the split is a later stage)
        assert res["reason"].startswith("split:"), res
    else:
        assert res["status"] == "equal", res
        assert res.get("leniencies") == [], res


def test_every_fixture_has_rubys_stock_rounds():
    assert sorted(r["file"] for r in ROWS) == sorted(p.name for p in FIXTURES.glob("*.json"))
    # 13 stock rounds: 11 played to their end, 2 to a split
    assert len(ROUNDS) == 13
