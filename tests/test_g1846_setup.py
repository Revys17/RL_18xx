"""1846's setup and draft against the REAL Ruby engine (the site's fork, the port's reference).

For each vendored Ruby fixture (tests/fixtures/1846, scripts/vendor_ruby_fixture.py), the engine's state at action
0, after every action of the draft and once the draft has ended must equal Ruby's, field by field
(tests/fixtures/1846_setup/ruby_setup.jsonl.gz, written by scripts/g1846_ruby_setup.rb in the site's image): the
deck's order and every player's picks, the removals, Ruby's RNG state, the companies with their prices and owners,
the corporations' certificates, the minors' trains, tokens and treasuries, the cities' tokens and reservations, the
cert limit, the depot and the map as built (scripts/g1846_setup_check.py compares). The whole scrape
(human_games/scrape_2026_10/1846) is checked the same way by that script; docs/RUST_PORT_1817_1871_1846.md "Port log
(1846)" has the result.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import engine_rs
from tests.title_replay_harness import supported_titles

pytestmark = pytest.mark.skipif("1846" not in supported_titles(), reason="engine lacks 1846")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1846"
RUBY = HERE / "fixtures" / "1846_setup" / "ruby_setup.jsonl.gz"
ROWS = [json.loads(line) for line in gzip.open(RUBY, "rt")] if RUBY.exists() else []


@pytest.mark.parametrize("row", ROWS, ids=[r["file"] for r in ROWS])
def test_setup_and_draft_match_ruby(row):
    from scripts.g1846_setup_check import compare_game

    game = json.loads((FIXTURES / row["file"]).read_text())
    assert row.get("after_draft") is not None
    assert compare_game(game, row) == []


def test_every_fixture_has_rubys_state():
    assert sorted(r["file"] for r in ROWS) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_player_range_is_rubys():
    """meta.rb PLAYER_RANGE [3, 5]."""
    for n in range(3, 6):
        g = engine_rs.BaseGame.new_titled("1846", {i: f"P{i}" for i in range(1, n + 1)}, None, 1)
        assert len(g.players) == n
    for n in (2, 6):
        with pytest.raises(ValueError, match="unsupported player count"):
            engine_rs.BaseGame.new_titled("1846", {i: f"P{i}" for i in range(1, n + 1)}, None, 1)


def test_optional_rules_are_rubys():
    """first_ed and second_ed_co, mutually exclusive (meta.rb MUTEX_RULES); the 2p variant's two_player refused
    (base 1846 only)."""
    players = {1: "a", 2: "b", 3: "c"}
    for rules in (["first_ed"], ["second_ed_co"]):
        g = engine_rs.BaseGame.new_titled("1846", players, rules, 7)
        assert g.title == "1846"
    with pytest.raises(ValueError, match="mutually exclusive"):
        engine_rs.BaseGame.new_titled("1846", players, ["first_ed", "second_ed_co"], 7)
    for bad in (["two_player"], ["no_such_rule"]):
        with pytest.raises(ValueError):
            engine_rs.BaseGame.new_titled("1846", players, bad, 7)
    with pytest.raises(ValueError):
        engine_rs.BaseGame.new_titled("1846 2p Variant", {1: "a", 2: "b"}, None, 7)


def test_the_draft_offers_the_chooser_their_cards():
    """`g1846_draft_offer`: the top players + 2 cards for the acting player, nothing once the draft is over."""
    g = engine_rs.BaseGame.new_titled("1846", {1: "a", 2: "b", 3: "c", 4: "d"}, None, 1846)
    snap = json.loads(g.g1846_snapshot())
    offer = g.g1846_draft_offer()
    assert offer == snap["draft"]["deck"][:6]
    assert g.g1846_acting_player() == 4  # Round::Draft: reverse order
    assert g.g1846_legal_types() == ["bid"]
