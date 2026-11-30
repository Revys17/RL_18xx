"""1846's first stock round against the REAL Ruby engine (the site's fork), and its generator's wire path.

For each vendored Ruby fixture (tests/fixtures/1846), the engine replays the draft and the first stock round and its
state after every file action of that stock round, up to the first operating round's first state, must equal Ruby's
(tests/fixtures/1846_stock/ruby_sr1.jsonl.gz, vendored from scripts/ruby_dump.rb's dumps by
scripts/g1846_vendor_ruby_rows.py; compared with scripts/ruby_diff.py's 1846 arm: round, step, acting entity, players'
cash, order and passes, every corporation's price, cash, certificates with Ruby's ids and owners, `share_holders`,
president, tokens, par state and place in its market cell, the companies' owners and prices, the minors, the cert
limit, the bank). The whole scrape (human_games/scrape_2026_10/1846) is checked the same way by
`scripts/ruby_diff.py --title 1846`; docs/RUST_PORT_1817_1871_1846.md "Port log (1846)" has the result.

The generator's moves, as 18xx.games dicts (`g1846_legal_moves_json`), go back through `process_action` (the path a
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

pytestmark = pytest.mark.skipif("1846" not in supported_titles(), reason="engine lacks 1846")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1846"
RUBY = HERE / "fixtures" / "1846_stock" / "ruby_sr1.jsonl.gz"
ROWS = [json.loads(line) for line in gzip.open(RUBY, "rt").read().splitlines()] if RUBY.exists() else []
REG_DIR = HERE / "fixtures" / "1846_stock" / "regression"
REG_RUBY = HERE / "fixtures" / "1846_stock" / "regression_rows.jsonl.gz"
REG = [json.loads(line) for line in gzip.open(REG_RUBY, "rt").read().splitlines()] if REG_RUBY.exists() else []


@pytest.mark.parametrize("entry", ROWS, ids=[r["file"] for r in ROWS])
def test_first_stock_round_matches_ruby(entry):
    from scripts.ruby_diff import diffs, rust_dump, split

    game = json.loads((FIXTURES / entry["file"]).read_text())
    states, _final, _exc = split(rust_dump(game))
    assert entry["rows"][-1]["round"] == "Operating"
    for rb in entry["rows"]:
        assert rb["id"] in states, f"the engine stopped before file action {rb['id']}"
        assert diffs(states[rb["id"]], rb, "1846") == [], f"file action {rb['id']}"


@pytest.mark.parametrize("entry", REG, ids=[r["file"] for r in REG])
def test_close_cell_walks_match_ruby(entry):
    """Two generator walks (scripts/g1846_fuzz.py) where a corporation closes on the close cell in the stock round,
    replayed in Ruby (scripts/g1846_vendor_ruby_rows.py --regression). Ruby's memoized active step cuts the round's
    turn order to one step there: in `close_ends_round_without_finish` the last players pass in that step and the
    round ends without `finish_round` (no pool moves), as in Ruby; in `close_leaves_ruby_stuck` a player who has not
    passed is left and Ruby's round has no step (a dead end): the engine goes on by the printed rules (the operating
    round starts) and says so (`g1846_ruby_dead_end`), and Ruby's row at that last move is the only one that differs."""
    from scripts.ruby_diff import diffs, rust_dump, split

    game = json.loads((REG_DIR / entry["file"]).read_text())
    states, _final, _exc = split(rust_dump(game))
    rows = [r for r in entry["rows"] if "round" in r]
    stuck = entry["file"].startswith("close_leaves_ruby_stuck")
    for rb in rows[:-1] if stuck else rows:
        assert diffs(states[rb["id"]], rb, "1846") == [], f"file action {rb['id']}"
    g = engine_rs.BaseGame.new_titled(
        "1846", {p["id"]: p["name"] for p in game["players"]}, game["settings"]["optional_rules"] or None,
        game["settings"]["seed"],
    )
    for a in game["actions"]:
        assert not g.g1846_ruby_dead_end()
        g.process_action(dict(a))
    assert json.loads(g.g1846_snapshot())["round"] == "Operating"
    if stuck:
        # (Ruby's dump names the stale memo's step, BuySellParShares, though no step of the round is active)
        assert rows[-1]["round"] == "Stock"
        assert "printed rules" in g.g1846_ruby_dead_end()
    else:
        assert g.g1846_ruby_dead_end() is None


def test_generator_holds_back_the_sale_into_the_close_cell_dead_end():
    """In `close_leaves_ruby_stuck` the walk's last move sells C&O into the close cell while its seller and the next
    player have nothing left to do, so Ruby's round has no active step (a dead end, which the engine goes on from by
    the printed rules). The generator now holds that sale back while another move is left, under both policies;
    replay still takes it and records the dead end."""
    game = json.loads((REG_DIR / "close_leaves_ruby_stuck.json").read_text())
    g = engine_rs.BaseGame.new_titled(
        "1846", {p["id"]: p["name"] for p in game["players"]}, game["settings"]["optional_rules"] or None,
        game["settings"]["seed"],
    )
    for a in game["actions"][:-1]:
        g.process_action(dict(a))
    sale = {k: v for k, v in game["actions"][-1].items() if k != "id"}
    assert sale["type"] == "sell_shares"
    for policy in (None, "rules"):
        moves = json.loads(g.g1846_legal_moves_json(policy))
        assert moves and all({k: v for k, v in m["wire"].items() if k != "id"} != sale for m in moves)
        # (the same corporation's other sales close it too: none is offered)
        assert not any(m["wire"]["type"] == "sell_shares" and m["wire"]["shares"][0].startswith("C&O_") for m in moves)
    assert g.g1846_ruby_dead_end() is None
    g.process_action(dict(game["actions"][-1]))
    assert "printed rules" in g.g1846_ruby_dead_end()


def test_every_fixture_has_rubys_rows():
    assert sorted(r["file"] for r in ROWS) == sorted(p.name for p in FIXTURES.glob("*.json"))


def _walk(players: int, seed: int, rules: list[str], policy: str | None) -> tuple[engine_rs.BaseGame, int]:
    g = engine_rs.BaseGame.new_titled("1846", {i: f"Player {i}" for i in range(1, players + 1)}, rules or None, seed)
    rng = random.Random(seed)
    n = 0
    # to the first operating round (the whole game's walks are test_g1846_games.py's and the crate's fuzz)
    while not g.finished and n < 3000 and json.loads(g.g1846_snapshot())["round"] != "Operating":
        moves = json.loads(g.g1846_legal_moves_json(policy))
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


@pytest.mark.parametrize("players", [3, 4, 5])
@pytest.mark.parametrize("rules", [[], ["first_ed"], ["second_ed_co"]])
def test_generated_moves_apply_through_the_wire(players, rules):
    for policy in (None, "rules"):
        g, n = _walk(players, 1846 + players, rules, policy)
        assert json.loads(g.g1846_snapshot())["round"] == "Operating", n


def test_the_draft_offers_only_affordable_cards_and_the_chooser_s_own():
    g = engine_rs.BaseGame.new_titled("1846", {1: "a", 2: "b", 3: "c", 4: "d"}, None, 1846)
    offer = set(g.g1846_draft_offer())
    moves = json.loads(g.g1846_legal_moves_json())
    assert {m["wire"]["company"] for m in moves} <= offer
    assert {m["wire"]["entity"] for m in moves} == {g.g1846_acting_player()}


def test_generator_status_table():
    s = engine_rs.BaseGame.g1846_generator_status
    for step, kind in [("DraftDistribution", "bid"), ("DraftDistribution", "pass"), ("BuySellParShares", "par"),
                       ("BuySellParShares", "buy_shares"), ("BuySellParShares", "sell_shares"),
                       ("BuySellParShares", "pass")]:
        assert s(step, kind) == "generated", (step, kind)
    assert s("BuySellParShares", "buy_company").startswith("replay_only")
    # the operating round (stage 3): every step's actions, but two passes no 1846 step offers
    for step, kind in [("TrackAndToken", "lay_tile"), ("TrackAndToken", "place_token"), ("Route", "run_routes"),
                       ("Dividend", "dividend"), ("BuyTrain", "buy_train"), ("BuyTrain", "sell_shares"),
                       ("Assign", "assign"), ("SpecialTrack", "lay_tile"), ("SpecialToken", "place_token"),
                       ("BuyCompany", "buy_company"), ("IssueShares", "buy_shares"), ("IssueShares", "sell_shares"),
                       ("DiscardTrain", "discard_train"), ("Bankrupt", "bankrupt")]:
        assert s(step, kind) == "generated", (step, kind)
    assert s("IssueShares", "pass").startswith("replay_only")
    assert s("SpecialToken", "pass").startswith("replay_only")
