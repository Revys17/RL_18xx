"""1846's whole games against the REAL Ruby engine (the site's fork): every round, every action.

For each vendored fixture (tests/fixtures/1846), the engine replays the whole game and its state after every file
action must equal Ruby's (tests/fixtures/1846_games/ruby_rows.jsonl.gz, vendored from scripts/ruby_dump.rb's dumps by
`scripts/g1846_vendor_ruby_rows.py --full`; compared with scripts/ruby_diff.py's 1846 arm: round, step, acting
entity, phase, players' cash, order and passes, the draft's deck and picks, the removals, Ruby's RNG state, every
corporation's price, cash, certificates with Ruby's ids, `share_holders`, president, tokens, trains by id and market
place, the minors, the companies' owners and prices, the cert limit, the depot and its discards, the laid tiles, the
hexes' and the corporations' assignments, the bank), and the final scores must be Ruby's. The fixtures cover the
draft, the stock rounds, the operating rounds (the Steamboat's assignments, the company lays, track and tokens,
issues and redemptions, the routes priced from their connections, dividends, trains, rusting and discards, the
emergency issue, receivership, bankruptcy) and every end (the bank, all closed, a bankruptcy, dnf, by hand). The whole
scrape is checked the same way by `scripts/ruby_diff.py --title 1846`; docs/RUST_PORT_1817_1871_1846.md "Port log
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
RUBY = HERE / "fixtures" / "1846_games" / "ruby_rows.jsonl.gz"
GAMES = [json.loads(line) for line in gzip.open(RUBY, "rt").read().splitlines()] if RUBY.exists() else []
# generator walks (scripts/g1846_fuzz.py) of every round that once diverged from Ruby, with Ruby's rows
# (scripts/g1846_vendor_ruby_rows.py --full --regression)
REGRESSION = HERE / "fixtures" / "1846_games" / "regression"
REG_RUBY = HERE / "fixtures" / "1846_games" / "regression_rows.jsonl.gz"
REG_GAMES = [json.loads(line) for line in gzip.open(REG_RUBY, "rt").read().splitlines()] if REG_RUBY.exists() else []


def _compare(game: dict, rows: list[dict]) -> None:
    from scripts.ruby_diff import diffs, rust_dump, split

    states, final, exc = split(rust_dump(game))
    rb_states, rb_final, rb_exc = split(rows)
    kinds = {a["id"]: a["type"] for a in game["actions"]}
    if rb_exc is not None:
        # Ruby refuses the record here: the engine must refuse it at the same action
        assert exc is not None and exc["id"] == rb_exc["id"], (exc, rb_exc)
    else:
        assert exc is None, exc
    for fid, rb in rb_states.items():
        if fid not in states:
            # actions the harness drops (a program without auto actions, end_game, log): Ruby's state there
            # changes nothing the engine keeps
            assert kinds.get(fid, "").startswith("program_") or kinds.get(fid) in ("end_game", "log", "message"), (
                f"the engine stopped before file action {fid}"
            )
            continue
        assert diffs(states[fid], rb, "1846") == [], f"file action {fid}"
    if rb_exc is None:
        assert final["result"] == {str(k): v for k, v in rb_final["result"].items()}


@pytest.mark.parametrize("entry", GAMES, ids=[g["file"] for g in GAMES])
def test_whole_game_matches_ruby(entry):
    _compare(json.loads((FIXTURES / entry["file"]).read_text()), entry["rows"])


def test_every_fixture_has_rubys_game():
    assert sorted(g["file"] for g in GAMES) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_the_fixtures_reach_every_round_and_every_end():
    rounds = {r["round"] for g in GAMES for r in g["rows"] if "round" in r}
    assert rounds == {"Draft", "Stock", "Operating"}
    ends = {r.get("game_end_reason") for g in GAMES for r in g["rows"] if r.get("final")}
    assert {"bank", "all_closed", "bankrupt", "dnf", "manually_ended"} <= ends


STUCK = "closed_last_operator_ruby_stuck.json"


@pytest.mark.parametrize("entry", [g for g in REG_GAMES if g["file"] != STUCK],
                         ids=[g["file"] for g in REG_GAMES if g["file"] != STUCK])
def test_regression_walk_matches_ruby(entry):
    _compare(json.loads((REGRESSION / entry["file"]).read_text()), entry["rows"])


def test_closed_last_operator_follows_the_printed_rules():
    """A generator walk where the operating round's last corporation (GT) closes as its turn begins: its president
    sold its share at $10 in B&O's BuyTrain, which ended B&O's turn. Ruby's round is left on the closed GT with a stale
    memoized step and no move for anyone (a dead end); the engine matches every Ruby row before that last move, then
    ends the round by the printed rules (a closed corporation does not operate) and says so."""
    from scripts.ruby_diff import diffs, rust_dump, split

    entry = next(g for g in REG_GAMES if g["file"] == STUCK)
    game = json.loads((REGRESSION / STUCK).read_text())
    states, _final, exc = split(rust_dump(game))
    rb_states, _rb_final, rb_exc = split(entry["rows"])
    assert exc is None and rb_exc is None
    last = game["actions"][-1]["id"]
    for fid, rb in rb_states.items():
        if fid != last:
            assert diffs(states[fid], rb, "1846") == [], f"file action {fid}"
    rb = rb_states[last]
    assert rb["round"] == "Operating" and rb["ent"] == "GT" and "GT" not in rb["corps"]
    g = engine_rs.BaseGame.new_titled(
        "1846", {p["id"]: p["name"] for p in game["players"]}, game["settings"]["optional_rules"] or None,
        game["settings"]["seed"],
    )
    for a in game["actions"]:
        assert g.g1846_ruby_dead_end() is None
        g.process_action(dict(a))
    assert "printed rules" in g.g1846_ruby_dead_end()
    snap = json.loads(g.g1846_snapshot())
    assert (snap["round"], snap["round_num"], snap["ent"]) == ("Operating", 2, "B&O")
    assert json.loads(g.g1846_legal_moves_json("rules"))
