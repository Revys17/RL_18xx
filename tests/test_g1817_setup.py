"""1817's setup and initial auction against the REAL Ruby engine (the site's fork, the port's reference).

For each vendored Ruby fixture (tests/fixtures/1817, scripts/vendor_ruby_fixture.py), the engine's state at
action 0 and once the initial auction has ended must equal Ruby's, field by field
(tests/fixtures/1817_setup/ruby_setup.jsonl, written by scripts/g1817_ruby_setup.rb in the site's image):
players' order and cash, the bank, the cert limit, the companies in Ruby's order, the volatility pyramid and
the seed money, every corporation's certificates with Ruby's ids, `@_shares`' order, the market, the loans and
interest, the depot and the map as built (scripts/g1817_setup_check.py compares). The whole scrape
(human_games/scrape_2026_10/1817) is checked the same way by that script; docs/RUST_PORT_1817_1871_1846.md
"Port log" has the result.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import engine_rs
from tests.title_replay_harness import supported_titles

pytestmark = pytest.mark.skipif("1817" not in supported_titles(), reason="engine lacks 1817")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1817"
RUBY = HERE / "fixtures" / "1817_setup" / "ruby_setup.jsonl"
ROWS = [json.loads(line) for line in RUBY.read_text().splitlines()] if RUBY.exists() else []


@pytest.mark.parametrize("row", ROWS, ids=[r["file"] for r in ROWS])
def test_setup_and_auction_match_ruby(row):
    from scripts.g1817_setup_check import compare_game

    game = json.loads((FIXTURES / row["file"]).read_text())
    assert compare_game(game, row) == []


def test_every_fixture_has_rubys_state():
    assert sorted(r["file"] for r in ROWS) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_player_range_is_rubys():
    """meta.rb PLAYER_RANGE [3, 12]: nothing in the engine caps 1817 at six."""
    for n in range(3, 13):
        g = engine_rs.BaseGame.new_titled("1817", {i: f"P{i}" for i in range(1, n + 1)}, None, 1)
        assert len(g.players) == n
    for n in (2, 13):
        with pytest.raises(ValueError, match="unsupported player count"):
            engine_rs.BaseGame.new_titled("1817", {i: f"P{i}" for i in range(1, n + 1)}, None, 1)


def test_optional_rules_are_rubys():
    rules = ["short_squeeze", "five_shorts", "modern_trains", "volatility"]
    g = engine_rs.BaseGame.new_titled("1817", {1: "a", 2: "b", 3: "c"}, rules, 7)
    snap = json.loads(g.g1817_snapshot())
    assert [len(row) for row in snap["auction"]["tiered"]] == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError):
        engine_rs.BaseGame.new_titled("1817", {1: "a", 2: "b", 3: "c"}, ["no_such_rule"], 7)
