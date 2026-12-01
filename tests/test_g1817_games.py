"""1817's whole games against the REAL Ruby engine (the site's fork): every round, every action.

For each vendored Ruby fixture (tests/fixtures/1817), the engine replays the whole game and its state after every
file action must equal Ruby's (tests/fixtures/1817_games/ruby_rows.jsonl.gz, vendored from scripts/ruby_dump.rb's
dumps by `scripts/g1817_vendor_ruby_rows.py --full`; compared with scripts/ruby_diff.py's 1817 arm: round, step,
acting entity, phase, players' cash, order and passes, every corporation's price, cash, size, certificates with
Ruby's ids, loans, trains by id, tokens and president, the laid tiles, the hexes' assignments, the depot, the
companies' owners, the rate, the loans left, the bank), and the final scores must be Ruby's. The fixtures cover
the private auction, the stock rounds (sizes, shorts, buys, sales, redemptions), the operating rounds (track,
tokens, the routes priced from their connections, dividends, trains and rusting, loans and interest), the merger
and acquisition rounds and both natural ends (the final phase; a bankruptcy). The whole scrape is checked the same
way by `scripts/ruby_diff.py --title 1817`; docs/RUST_PORT_1817_1871_1846.md "Port log" has the result.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from tests.title_replay_harness import supported_titles

pytestmark = pytest.mark.skipif("1817" not in supported_titles(), reason="engine lacks 1817")

HERE = Path(__file__).parent
FIXTURES = HERE / "fixtures" / "1817"
RUBY = HERE / "fixtures" / "1817_games" / "ruby_rows.jsonl.gz"
GAMES = [json.loads(line) for line in gzip.open(RUBY, "rt").read().splitlines()] if RUBY.exists() else []
# generator walks (scripts/g1817_fuzz.py) that once diverged from Ruby, kept with Ruby's rows
# (scripts/g1817_vendor_ruby_rows.py --regression): a corporation's trains left with its old object when the bank
# liquidates it (Depot#available still counts them: the buyer's BuyTrain step stays open), the round loop that
# keeps the end check of the action that started it (every corporation gone: Ruby cycles to turn 100, dnf), a lay
# refused against the connected hexes Ruby kept from before a liquidation (no Graph#clear), and the exported 2s
# rusting on the first 4 (an exported train stays the depot's: its rust pays the Inventor's corporation), and two
# bankruptcies in the acquisition round while the bank auctions a liquidated corporation: Acquire's re-checks (a
# bankrupt next bidder passes; all passed, the bank liquidates) wait until no cash crisis is left (a chain of four
# at 10 players; one that ends the game at 5)
REGRESSION = HERE / "fixtures" / "1817_games" / "regression"
REG_RUBY = HERE / "fixtures" / "1817_games" / "regression_rows.jsonl.gz"
REG_GAMES = [json.loads(line) for line in gzip.open(REG_RUBY, "rt").read().splitlines()] if REG_RUBY.exists() else []


@pytest.mark.parametrize("entry", GAMES, ids=[g["file"] for g in GAMES])
def test_whole_game_matches_ruby(entry):
    from scripts.ruby_diff import diffs, rust_dump, split

    game = json.loads((FIXTURES / entry["file"]).read_text())
    states, final, exc = split(rust_dump(game))
    assert exc is None, exc
    rb_states, rb_final, rb_exc = split(entry["rows"])
    assert rb_exc is None
    kinds = {a["id"]: a["type"] for a in game["actions"]}
    for fid, rb in rb_states.items():
        if fid not in states:
            # actions the harness drops (a program without auto actions, end_game, log): Ruby's state there
            # changes nothing the engine keeps
            assert kinds.get(fid, "").startswith("program_") or kinds.get(fid) in ("end_game", "log"), (
                f"the engine stopped before file action {fid}"
            )
            continue
        assert diffs(states[fid], rb, "1817") == [], f"file action {fid}"
    assert final["result"] == {str(k): v for k, v in rb_final["result"].items()}


def test_every_fixture_has_rubys_game():
    assert sorted(g["file"] for g in GAMES) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_the_fixtures_reach_every_round_and_both_ends():
    rounds = {r["round"] for g in GAMES for r in g["rows"] if "round" in r}
    assert rounds == {"Auction", "Stock", "Operating", "Merger", "Acquisition"}
    ends = {r.get("game_end_reason") for g in GAMES for r in g["rows"] if r.get("final")}
    assert {"final_phase", "bankrupt"} <= ends


# Caleb's rules decisions (2026-12-01; docs/RUST_PORT_1817_1871_1846.md §11.48): where the printed rules differ from
# Ruby, the engine follows them, so these walks are Ruby's only up to the first such rule: file -> the file action.
# There (rules 7.4) a bankrupt player's private companies are placed in the open market, where Ruby leaves them with
# the player (who is still paid their revenue), and its leftover shares raise no cash; and (rules 8) privates count
# nothing in the final scores. After it the walk must still replay as Ruby's does (the same refusal, if any).
RAW_1817 = {
    "dnf_after_bankruptcies_5p.json": 51,
    "ghost_trains_3p.json": 59,
    "bankruptcy_chain_acquisition_10p.json": 204,
}


@pytest.mark.parametrize("entry", REG_GAMES, ids=[g["file"] for g in REG_GAMES])
def test_regression_walk_matches_ruby(entry):
    from scripts.ruby_diff import diffs, rust_dump, split

    game = json.loads((REGRESSION / entry["file"]).read_text())
    states, final, exc = split(rust_dump(game))
    rb_states, rb_final, rb_exc = split(entry["rows"])
    # Ruby's refusals are the engine's: the same action, the same message
    assert (exc or {}).get("id") == (rb_exc or {}).get("id")
    if rb_exc:
        ours = exc["exception"].split(" (entity")[0]
        assert ours == rb_exc["exception"].split(" at ")[0].replace("Buy Trains", "BuyTrain")
    raw = RAW_1817.get(entry["file"])
    for fid, rb in rb_states.items():
        assert fid in states, f"the engine stopped before file action {fid}"
        if raw is not None and fid >= raw:
            if fid == raw:
                d = diffs(states[fid], rb, "1817")
                assert d and all(x.startswith("companies ") for x in d) and "'market'" in d[0], d
            continue
        assert diffs(states[fid], rb, "1817") == [], f"file action {fid}"
    if raw is not None:
        return
    if rb_final and not rb_exc:
        assert final["result"] == {str(k): v for k, v in rb_final["result"].items()}
        import engine_rs

        g = engine_rs.BaseGame.new_titled(
            "1817", {p["id"]: p["name"] for p in game["players"]}, game["settings"]["optional_rules"] or None,
            game["settings"]["seed"],
        )
        for a in game["actions"]:
            g.process_action(dict(a))
        assert json.loads(g.g1817_snapshot())["game_end_reason"] == rb_final["game_end_reason"]


def test_the_regression_walks_cover_their_quirks():
    by = {g["file"]: g for g in REG_GAMES}
    assert set(by) == {p.name for p in REGRESSION.glob("*.json")}
    ends = {f: [r for r in g["rows"] if r.get("final")] for f, g in by.items()}
    assert ends["dnf_after_bankruptcies_5p.json"][0]["game_end_reason"] == "dnf"
    refused = next(r for r in by["stale_connected_hexes_6p.json"]["rows"] if "exception" in r)
    assert "not legally rotated" in refused["exception"]
    # the first 4 exported (WT, owning the Inventor, gets $40) rusts the 2s the depot exported before WT owned it:
    # $20 more
    rows = {r["id"]: r for r in by["exported_trains_inventor_3p.json"]["rows"] if "id" in r}
    assert (rows[361]["corps"]["WT"]["cash"], rows[362]["corps"]["WT"]["cash"]) == (5, 65)
    assert (rows[361]["phase"], rows[362]["phase"]) == ("3", "4")
    # UR, liquidated, up for the bank's auction: kept at $0 in the market with its trains and token through the
    # chain's first three bankruptcies; the bank liquidates it at the last
    rows = {r["id"]: r for r in by["bankruptcy_chain_acquisition_10p.json"]["rows"] if "id" in r}
    for fid in (203, 204, 205):
        ur = rows[fid]["corps"]["UR"]
        assert (rows[fid]["step"], ur["p"], ur["shares"][0][2], len(ur["tr"])) == ("CashCrisis", 0, "market", 3)
    assert rows[206]["corps"]["UR"]["p"] is None and rows[206]["corps"]["UR"]["tr"] == []
    rows = {r["id"]: r for r in by["bankruptcy_ends_in_acquisition_5p.json"]["rows"] if "id" in r}
    pw = rows[270]["corps"]["PW"]
    assert rows[270]["finished"] and (pw["p"], pw["shares"][0][2]) == (0, "market")
    assert ends["bankruptcy_ends_in_acquisition_5p.json"][0]["game_end_reason"] == "bankrupt"
