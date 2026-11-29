"""1817's Ruby dead ends, where the engine follows the printed rules (docs/RUST_PORT_1817_1871_1846.md §0.1
decision 5 and the port log's list of them).

Each case is a generator walk (scripts/g1817_fuzz.py) that reached the dead end, vendored under
tests/fixtures/1817_games/dead_ends/: the engine replays every action before it as Ruby does (checked once with
scripts/ruby_diff.py --title 1817, which reports `rust rejects` at the last action and no divergence before it),
refuses the action that leads Ruby into the dead end, and its generator no longer offers it.

* ipo_without_open_city_6p: the last action opens a new company IPO (J at $100) while no city has an open slot.
  Ruby accepts the bid and leaves J's home token pending with no hex (HomeToken waits for a place_token that every
  hex refuses: the game cannot go on). The printed rules (5.5): "A new company IPO may not occur if there are no
  open city locations to place a starting station marker".
* acquire_bid_out_of_auction_3p (a walk of scripts/g1817_fuzz.py --pick ma, seed 503, cut where player 3 has just
  passed in the acquisition auction of Bess): the last action is player 3's bid of $10 for Bess. Ruby's Acquire takes
  a bid from anyone; with two bidders left, its `active_entities` then raises (NoMethodError: the highest bidder is
  not among the active bidders). The printed rules: a player who passed is out of the auction. The engine refuses
  the bid, and neither the generator nor the out-of-turn moves offer one by player 3.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from tests.title_replay_harness import supported_titles

pytestmark = pytest.mark.skipif("1817" not in supported_titles(), reason="engine lacks 1817")

DEAD_ENDS = Path(__file__).parent / "fixtures" / "1817_games" / "dead_ends"


def _load(name: str) -> dict:
    return json.loads(gzip.open(DEAD_ENDS / f"{name}.json.gz", "rt").read())


def _replay(game: dict, upto: int):
    import engine_rs

    ids = {p["id"]: p["name"] for p in game["players"]}
    settings = game["settings"]
    g = engine_rs.BaseGame.new_titled("1817", ids, settings["optional_rules"] or None, settings["seed"])
    for a in game["actions"][:upto]:
        g.process_action(dict(a))
    return g


def test_ipo_without_open_city_is_refused():
    game = _load("ipo_without_open_city_6p")
    last = game["actions"][-1]
    assert last["type"] == "bid" and last["corporation"] == "J"
    g = _replay(game, len(game["actions"]) - 1)
    snap = json.loads(g.g1817_snapshot())
    assert snap["round"] == "Stock" and snap["step"] == "BuySellParShares"
    # no city anywhere has an open slot
    assert g.g1817_home_token_hexes("J") == []
    with pytest.raises(BaseException, match="no open city location for J"):
        g.process_action(dict(last))
    # the refusal changes nothing, and the generator offers no IPO (bids only on a corporation up for auction)
    assert json.loads(g.g1817_snapshot()) == snap
    moves = json.loads(g.g1817_legal_moves_json("rules"))
    assert moves, "the player still has moves"
    assert not [m for m in moves if m["wire"]["type"] == "bid"]
    assert any(m["wire"]["type"] == "pass" for m in moves)
    for m in moves:
        w = dict(m["wire"])
        w["id"] = len(game["actions"])
        g.pickle_clone().process_action(w)


def test_acquisition_bid_out_of_the_auction_is_refused():
    game = _load("acquire_bid_out_of_auction_3p")
    last = game["actions"][-1]
    assert last["type"] == "bid" and last["entity"] == 3 and last["corporation"] == "Bess"
    g = _replay(game, len(game["actions"]) - 1)
    snap = json.loads(g.g1817_snapshot())
    assert snap["round"] == "Acquisition" and snap["step"] == "Acquire"
    assert game["actions"][-2] == {"entity": 3, "entity_type": "player", "type": "pass", "id": 94}
    with pytest.raises(BaseException, match="Player 3 is out of the auction for Bess"):
        g.process_action(dict(last))
    assert json.loads(g.g1817_snapshot()) == snap
    # the two bidders left bid on (the acting one in the generator's moves, the other out of turn); player 3 doesn't
    moves = json.loads(g.g1817_legal_moves_json("rules"))
    others = json.loads(g.g1817_out_of_turn_moves_json("rules"))
    bidders = {m["wire"]["entity"] for m in moves + others if m["wire"]["type"] == "bid"}
    assert len(bidders) == 2 and 3 not in bidders
    for m in moves + others:
        w = dict(m["wire"])
        w["id"] = len(game["actions"])
        g.pickle_clone().process_action(w)
