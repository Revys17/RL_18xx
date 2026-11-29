"""1817's first stock round against the REAL Ruby engine (the site's fork), and its generator's wire path.

For each vendored Ruby fixture (tests/fixtures/1817), the engine replays the auction and the first stock round
and its state after every file action of that stock round, up to the first operating round's first state, must
equal Ruby's (tests/fixtures/1817_stock/ruby_sr1.jsonl.gz, vendored from scripts/ruby_dump.rb's dumps by
scripts/g1817_vendor_ruby_rows.py; compared with scripts/ruby_diff.py's 1817 arm: round, step, acting entity,
players' cash, order and passes, every corporation's price, cash, size, certificates with Ruby's ids, loans,
tokens and president, the companies' owners, the rate, the loans left, the bank). The whole scrape
(human_games/scrape_2026_10/1817) is checked the same way by `scripts/ruby_diff.py --title 1817`;
docs/RUST_PORT_1817_1871_1846.md "Port log" has the result.

The generator's moves, as 18xx.games dicts (`g1817_legal_moves_json`), go back through `process_action` (the path a
replay uses) on random walks from the setup to the first operating round.
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import pytest

import engine_rs
from tests.title_replay_harness import supported_titles

pytestmark = pytest.mark.skipif("1817" not in supported_titles(), reason="engine lacks 1817")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1817"
RUBY = HERE / "fixtures" / "1817_stock" / "ruby_sr1.jsonl.gz"
ROWS = [json.loads(line) for line in gzip.open(RUBY, "rt").read().splitlines()] if RUBY.exists() else []


@pytest.mark.parametrize("entry", ROWS, ids=[r["file"] for r in ROWS])
def test_first_stock_round_matches_ruby(entry):
    from scripts.ruby_diff import diffs, rust_dump, split

    game = json.loads((FIXTURES / entry["file"]).read_text())
    states, _final, _exc = split(rust_dump(game))
    assert entry["rows"][-1]["round"] == "Operating"
    for rb in entry["rows"]:
        assert rb["id"] in states, f"the engine stopped before file action {rb['id']}"
        assert diffs(states[rb["id"]], rb, "1817") == [], f"file action {rb['id']}"


def test_every_fixture_has_rubys_rows():
    assert sorted(r["file"] for r in ROWS) == sorted(p.name for p in FIXTURES.glob("*.json"))


def _walk(players: int, seed: int, rules: list[str], policy: str | None) -> tuple[engine_rs.BaseGame, int]:
    g = engine_rs.BaseGame.new_titled("1817", {i: f"Player {i}" for i in range(1, players + 1)}, rules or None, seed)
    rng = random.Random(seed)
    n = 0
    while g.g1817_round_ported() and not g.finished and n < 6000:
        moves = json.loads(g.g1817_legal_moves_json(policy))
        assert moves, f"no move at {n}"
        busy = [m for m in moves if m["wire"]["type"] != "pass"]
        m = rng.choice(busy) if busy and rng.random() < 0.75 else rng.choice(moves)
        wire = dict(m["wire"])
        if m["range"]:
            lo, hi, step = m["range"]
            wire["price"] = lo + rng.randint(0, (hi - lo) // step) * step
        g.process_action(wire)
        n += 1
    return g, n


@pytest.mark.parametrize("players", [3, 4, 5, 6, 8, 12])
@pytest.mark.parametrize("rules", [[], ["volatility"], ["short_squeeze", "five_shorts", "modern_trains"]])
def test_generated_moves_apply_through_the_wire(players, rules):
    # (every round is ported since the operating round's stage: the walks play whole games)
    for policy in (None, "rules"):
        g, n = _walk(players, 1817 + players, rules, policy)
        assert g.finished, n


def test_generator_status_table():
    assert engine_rs.BaseGame.g1817_generator_status("BuySellParShares", "short") == "generated"
    assert engine_rs.BaseGame.g1817_generator_status("HomeToken", "place_token") == "generated"
    assert engine_rs.BaseGame.g1817_generator_status("SelectionAuction", "bid") == "generated"
    # every round is ported since the operating round's stage
    for step, kind in [("BuyTrain", "buy_train"), ("Track", "lay_tile"), ("Route", "run_routes"),
                       ("Dividend", "dividend"), ("Conversion", "merge"), ("Acquire", "bid"), ("Bankrupt", "bankrupt")]:
        assert engine_rs.BaseGame.g1817_generator_status(step, kind) == "generated", (step, kind)
    assert engine_rs.BaseGame.g1817_generator_status("BuyTrain", "sell_shares").startswith("replay_only")
    assert engine_rs.BaseGame.g1817_generator_status("BuySellParShares", "par").startswith("replay_only")
