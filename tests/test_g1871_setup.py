"""1871's setup, initial auction and first stock round against the REAL Ruby engine (tobymao/18xx master, the port's
reference).

For each vendored Ruby fixture (tests/fixtures/1871, scripts/vendor_ruby_fixture.py; `borrow_from` renumbered in seat
order as `entity` is), the engine's state at action 0, after every action of the auction, once the auction has ended,
after every action of the first stock round and at its end (the engine parked at the operating round's start, a
later stage) must equal Ruby's, field by field (tests/fixtures/1871_setup/ruby_setup.jsonl.gz, written by
scripts/g1871_ruby_setup.rb in the site's image over a tobymao clone): Ruby's RNG state, the corporation order (the
Mainline, the Shortline, the Union Bank's random share), the piles and the auction, the companies' owners and values,
the corporations' certificates and presidents, the Union Bank's shares, the PEIR's tokens and shares, the tranches, the
cities' tokens and reservations, the first stock round's order and who acts in it, and the map as built
(scripts/g1871_setup_check.py compares). The whole scrape (human_games/scrape_2026_10/The_Old_Prince_1871) is checked
the same way by that script; docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)" has the result.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

import engine_rs
from tests.title_replay_harness import supported_titles

TITLE = "The Old Prince 1871"

pytestmark = pytest.mark.skipif(TITLE not in supported_titles(), reason="engine lacks 1871")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1871"
RUBY = HERE / "fixtures" / "1871_setup" / "ruby_setup.jsonl.gz"
ROWS = [json.loads(line) for line in gzip.open(RUBY, "rt")] if RUBY.exists() else []


@pytest.mark.parametrize("row", ROWS, ids=[r["file"] for r in ROWS])
def test_setup_and_auction_match_ruby(row):
    from scripts.g1871_setup_check import compare_game

    game = json.loads((FIXTURES / row["file"]).read_text())
    assert row.get("after_auction") is not None
    assert compare_game(game, row) == []


def test_every_fixture_has_rubys_state():
    assert sorted(r["file"] for r in ROWS) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_player_range_is_rubys():
    """meta.rb PLAYER_RANGE [3, 4]."""
    for n in (3, 4):
        g = engine_rs.BaseGame.new_titled(TITLE, {i: f"P{i}" for i in range(1, n + 1)}, None, 1)
        assert len(g.players) == n
    for n in (2, 5):
        with pytest.raises(ValueError, match="unsupported player count"):
            engine_rs.BaseGame.new_titled(TITLE, {i: f"P{i}" for i in range(1, n + 1)}, None, 1)


def test_optional_rules_are_the_printed_rules_differences():
    """Ruby has no optional rules for 1871; the engine's are the PDF's readings (`pdf_<x>`) and Ruby's (`code_<x>`)
    of each difference it implements; one not implemented yet, an unknown one, or both readings of one are
    refused."""
    players = {1: "a", 2: "b", 3: "c"}
    implemented = [s for s, _default, done in engine_rs.BaseGame.g1871_pdf_rules() if done]
    assert "km_revenue" in implemented and "bid_multiple_of_5" in implemented
    for s in implemented:
        for name in (f"pdf_{s}", f"code_{s}"):
            g = engine_rs.BaseGame.new_titled(TITLE, players, [name], 7)
            assert g.title == TITLE
    not_yet = [s for s, _default, done in engine_rs.BaseGame.g1871_pdf_rules() if not done]
    for bad in [[f"pdf_{s}"] for s in not_yet] + [["no_such_rule"], ["pdf_km_revenue", "code_km_revenue"]]:
        with pytest.raises(ValueError):
            engine_rs.BaseGame.new_titled(TITLE, players, bad, 7)
    km = lambda g: next(c for c in json.loads(g.g1871_snapshot())["companies"] if c["sym"] == "KM")["revenue"]
    assert km(engine_rs.BaseGame.new_titled(TITLE, players, None, 7)) == 80
    assert km(engine_rs.BaseGame.new_titled(TITLE, players, ["pdf_km_revenue"], 7)) == 60


def test_pdf_starting_cash_and_private_values():
    """The PDF's setup chart (4 players: $460) and company cards (RF $140, SB $70, HSE $130, SBC $120, UB $160), the
    values before the designer's own 2023 change (upstream e9dd351ea); the code's 480 and 120 / 90 / 110 / 100 / 120
    by default."""
    four = {1: "a", 2: "b", 3: "c", 4: "d"}

    def snap(rules):
        return json.loads(engine_rs.BaseGame.new_titled(TITLE, four, rules, 7).g1871_snapshot())

    def values(s):
        return {c["sym"]: c["value"] for c in s["companies"] if c["sym"] in ("RF", "SB", "HSE", "SBC", "UB", "RA")}

    code = snap(None)
    assert [p["cash"] for p in code["players"]] == [480] * 4
    assert values(code) == {"RA": 110, "RF": 120, "SB": 90, "HSE": 110, "SBC": 100, "UB": 120}
    pdf = snap(["pdf_starting_cash", "pdf_private_values"])
    assert [p["cash"] for p in pdf["players"]] == [460] * 4
    assert values(pdf) == {"RA": 110, "RF": 140, "SB": 70, "HSE": 130, "SBC": 120, "UB": 160}
    three = json.loads(engine_rs.BaseGame.new_titled(TITLE, {1: "a", 2: "b", 3: "c"}, ["pdf_starting_cash"], 7).g1871_snapshot())
    assert [p["cash"] for p in three["players"]] == [580] * 3


def test_the_auction_starts_with_seat_one_offering():
    """The first auctioneer is the first seat; its legal types are `offer`; the Union Bank (-1) is no seat."""
    g = engine_rs.BaseGame.new_titled(TITLE, {1: "a", 2: "b", 3: "c", 4: "d"}, None, 1871)
    snap = json.loads(g.g1871_snapshot())
    assert snap["round"] == "Auction" and snap["step"] == "Auction" and snap["ent"] == "player:1"
    assert g.g1871_acting_player() == 1
    assert g.g1871_legal_types() == ["offer"]
    assert [p["id"] for p in snap["players"]] == [1, 2, 3, 4]
    assert sorted(len(v) for v in snap["piles"].values()) == [4, 4, 4, 4]
    assert len(snap["ub"]["shares"]) == 2
