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


# Caleb's rules decisions (2026-12-01; docs/RUST_PORT_1817_1871_1846.md §12.53): where the printed rules (or the
# designer's ruling) differ from Ruby, the engine follows them. A bankrupt player's private companies are the bank's,
# inert until phase III, where Ruby closes them: the engine's `bank` owner is read here as Ruby's closed company (what
# it still does -- a block, C&WI's slot -- would show as a later difference). The generator walks that meet another
# such rule are Ruby's only up to it: file -> (the file action, the engine's words there). (Rules 7.13: no player may
# sell a receivership corporation's shares; the old generator held such a sale back and offered it where nothing
# else was left, and Ruby takes it.)
RAW_1846 = {
    "stale_can_token_after_close.json": (123, "1846 rules 7.13"),
    "closed_last_operator_ruby_stuck.json": (205, "1846 rules 7.13"),
}


def _inert_as_closed(states: dict) -> None:
    """The engine's inert privates (owner `bank`) as Ruby's closed ones: out of `companies` and `prices`."""
    for st in states.values():
        inert = [c for c, o in (st.get("companies") or {}).items() if o == "bank"]
        for c in inert:
            st["companies"].pop(c, None)
            (st.get("prices") or {}).pop(c, None)


def _compare(game: dict, rows: list[dict], file: str = "") -> None:
    from scripts.ruby_diff import diffs, rust_dump, split

    states, final, exc = split(rust_dump(game))
    _inert_as_closed(states)
    rb_states, rb_final, rb_exc = split(rows)
    kinds = {a["id"]: a["type"] for a in game["actions"]}
    if file in RAW_1846:
        at, words = RAW_1846[file]
        assert exc is not None and exc["id"] == at and words in exc["exception"], exc
        for fid, rb in rb_states.items():
            if fid < at:
                assert diffs(states[fid], rb, "1846") == [], f"file action {fid}"
        return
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
    _compare(json.loads((FIXTURES / entry["file"]).read_text()), entry["rows"], entry["file"])


def test_every_fixture_has_rubys_game():
    assert sorted(g["file"] for g in GAMES) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_the_fixtures_reach_every_round_and_every_end():
    rounds = {r["round"] for g in GAMES for r in g["rows"] if "round" in r}
    assert rounds == {"Draft", "Stock", "Operating"}
    ends = {r.get("game_end_reason") for g in GAMES for r in g["rows"] if r.get("final")}
    assert {"bank", "all_closed", "bankrupt", "dnf", "manually_ended"} <= ends


STUCK = "closed_last_operator_ruby_stuck.json"
# Ruby's round left on a stale memoized step (docs/RUST_PORT_1817_1871_1846.md §12.31 finding 1, §12.35): the walk's
# last move leaves the round's last operator with no step blocking while Ruby's `finished?` reads the memo
STALE_MEMO = {
    # another corporation (ERIE) closes on the close cell after the president's $10 sale in C&O's BuyTrain
    "stale_memo_close_in_buy_train.json": "C&O",
    # GT's turn starts on a memoized BuyCompany that skipping the earlier steps left with nothing to do
    "stale_memo_turn_start.json": "GT",
    # GT's turn starts on a memoized BuyTrain; the generator then offered the president's sale, which Ruby raises on
    "stale_memo_ruby_raises_on_sale.json": "GT",
}
# Ruby's dead end after a president's emergency sale (§12.31 finding 2, §12.35): `must_spend` leaves no train the
# money reaches; the operating corporation, and how many sales from the walk's end the one the generator now holds
# back is (a partial president's certificate when the cash sufficed; a whole 20% certificate when its 10% would do; a
# sale toward a 5-train the money cannot reach; a sale whose only continuation is such a sale)
EBUY_STUCK = {
    "ebuy_partial_president_cert.json": ("PRR", 1),
    "ebuy_whole_president_cert.json": ("ERIE", 1),
    "ebuy_sale_toward_unreachable_train.json": ("IC", 1),
    "ebuy_sale_chain_into_dead_end.json": ("GT", 2),
}
# The stock round's last corporation, left on the close cell by its president's bankruptcy in the operating round
# before, closes at the round's next action, whatever it is (Ruby's close_corporations_in_close_cell!): after a $0 buy
# of its share Ruby's round has no active step and its game does not end (a dead end); after a pass it ends, all closed
# (docs/RUST_PORT_1817_1871_1846.md §12.41)
LONE_CLOSE = "close_cell_lone_corporation_buy.json"
NOT_RUBYS = {STUCK, *STALE_MEMO, LONE_CLOSE}


def _engine(game: dict):
    return engine_rs.BaseGame.new_titled(
        "1846", {p["id"]: p["name"] for p in game["players"]}, game["settings"]["optional_rules"] or None,
        game["settings"]["seed"],
    )


@pytest.mark.parametrize("entry", [g for g in REG_GAMES if g["file"] not in NOT_RUBYS],
                         ids=[g["file"] for g in REG_GAMES if g["file"] not in NOT_RUBYS])
def test_regression_walk_matches_ruby(entry):
    _compare(json.loads((REGRESSION / entry["file"]).read_text()), entry["rows"], entry["file"])


def test_closed_last_operator_follows_the_printed_rules():
    """A generator walk where the operating round's last corporation (GT) closes as its turn begins: its president
    sold its share at $10 in B&O's BuyTrain, which ended B&O's turn. Ruby's round is left on the closed GT with a stale
    memoized step and no move for anyone (a dead end); the engine matches every Ruby row before that last move, then
    ends the round by the printed rules (a closed corporation does not operate) and says so.

    Since rules 7.13 (2026-12-01: no player sells a receivership corporation's shares) the walk stops earlier, at its
    action 205, a receivership sale the old generator offered where nothing else was left: the engine refuses it in
    the printed rules' words and matches every Ruby row before it (the dead end itself stays the engine's,
    `g1846_or_closed_last_entity`, no longer reached by this walk)."""
    from scripts.ruby_diff import diffs, rust_dump, split

    entry = next(g for g in REG_GAMES if g["file"] == STUCK)
    game = json.loads((REGRESSION / STUCK).read_text())
    if STUCK in RAW_1846:
        _compare(game, entry["rows"], STUCK)
        return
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


@pytest.mark.parametrize("name", sorted(STALE_MEMO))
def test_stale_memo_turn_ends_by_the_printed_rules(name):
    """The round's last operator is left on Ruby's memoized step with no step blocking: Ruby's `finished?` reads the
    memo, so Ruby's game stops (every action "No step found"). The engine matches every Ruby row before that last move,
    then ends the turn — and the round — by the printed rules, says so, and the next round has moves."""
    from scripts.ruby_diff import diffs, rust_dump, split

    entry = next(g for g in REG_GAMES if g["file"] == name)
    game = json.loads((REGRESSION / name).read_text())
    states, _final, exc = split(rust_dump(game))
    rb_states, _rb_final, rb_exc = split(entry["rows"])
    assert exc is None and rb_exc is None
    last = game["actions"][-1]["id"]
    for fid, rb in rb_states.items():
        if fid != last:
            assert diffs(states[fid], rb, "1846") == [], f"file action {fid}"
    rb = rb_states[last]
    assert rb["round"] == "Operating" and rb["ent"] == STALE_MEMO[name]
    g = _engine(game)
    for a in game["actions"]:
        assert g.g1846_ruby_dead_end() is None
        g.process_action(dict(a))
    assert "memoized step" in g.g1846_ruby_dead_end() and "printed rules" in g.g1846_ruby_dead_end()
    assert json.loads(g.g1846_snapshot())["round"] == "Stock"
    assert json.loads(g.g1846_legal_moves_json("rules"))


@pytest.mark.parametrize("name", sorted(EBUY_STUCK))
def test_emergency_sale_dead_end_lifts_the_variant_rule(name):
    """After the president's sale Ruby's `must_spend` leaves the corporation no variant of the depot's train, no
    bankruptcy and no pass (both engines' states equal Ruby's to the end: test_regression_walk_matches_ruby). The engine
    records the dead end and, by the printed rules, lets the corporation buy a depot train its money reaches."""
    game = json.loads((REGRESSION / name).read_text())
    g = _engine(game)
    for a in game["actions"]:
        assert g.g1846_ruby_dead_end() is None
        g.process_action(dict(a))
    assert "must_spend" in g.g1846_ruby_dead_end()
    corp = EBUY_STUCK[name][0]
    for policy in ("rules", "restricted"):
        moves = json.loads(g.g1846_legal_moves_json(policy))
        assert moves and all(m["wire"]["type"] == "buy_train" and m["wire"]["entity"] == corp for m in moves)
    buy = json.loads(g.g1846_legal_moves_json("rules"))[0]["wire"]
    g.process_action(dict(buy, id=game["actions"][-1]["id"] + 1))
    assert json.loads(g.g1846_snapshot())["corps"][corp]["tr"]


def test_restricted_policy_falls_back_to_the_cross_player_moves():
    """A RESTRICTED walk where, after a needed president's emergency sale, `must_spend` rules out the depot's trains and
    only other presidents' trains are left (§12.31 finding 3): RESTRICTED offers those (g1822's and g1867's fallback)
    instead of nothing, and they are the rules policy's moves."""
    game = json.loads((REGRESSION / "restricted_fallback.json").read_text())
    g = _engine(game)
    for a in game["actions"]:
        g.process_action(dict(a))
    assert g.g1846_ruby_dead_end() is None
    restricted = json.loads(g.g1846_legal_moves_json("restricted"))
    rules = json.loads(g.g1846_legal_moves_json("rules"))
    assert restricted and restricted == rules
    assert all(m["wire"]["type"] == "buy_train" and m["range"] for m in restricted)


@pytest.mark.parametrize("name", sorted(EBUY_STUCK))
def test_generator_holds_back_the_sale_into_the_dead_end(name):
    """The sale that led the walk into Ruby's must_spend dead end is no longer generated where it was played: the
    printed rules allow a president's sale only as an emergency sale of the shares needed, and the generator holds back
    a sale after which Ruby leaves no way on (one further sale looked at) while another move is left."""
    game = json.loads((REGRESSION / name).read_text())
    back = EBUY_STUCK[name][1]
    g = _engine(game)
    for a in game["actions"][:-back]:
        g.process_action(dict(a))
    sale = {k: v for k, v in game["actions"][-back].items() if k != "id"}
    assert sale["type"] == "sell_shares" and sale["entity_type"] == "player"
    moves = json.loads(g.g1846_legal_moves_json("rules"))
    assert moves and all({k: v for k, v in m["wire"].items() if k != "id"} != sale for m in moves)


def test_receivership_with_no_valid_route_runs_nothing():
    """A receivership corporation (IC) whose graph has a route available, so Route blocks, but no valid route: its
    tokens are a Chicago city and a city it cannot leave (Ruby's own AutoRouter#path walk finds no route either). Every
    Ruby row matches (test_regression_walk_matches_ruby); then the generator's one move is the router's run, empty.
    Ruby refuses it (its round's receivership withhold finds no step after the Dividend's skip) and has no other move;
    the engine takes it by the printed rules (nothing earned, the withhold done by the skip) and says so."""
    game = json.loads((REGRESSION / "receivership_no_valid_route.json").read_text())
    g = _engine(game)
    for a in game["actions"]:
        g.process_action(dict(a))
    assert g.g1846_ruby_dead_end() is None
    snap = json.loads(g.g1846_snapshot())
    assert (snap["round"], snap["ent"], snap["corps"]["IC"]["owner"]) == ("Operating", "IC", "market")
    price = snap["corps"]["IC"]["p"]
    for policy in ("rules", "restricted"):
        moves = json.loads(g.g1846_legal_moves_json(policy))
        assert [m["wire"] for m in moves] == [
            {"entity": "IC", "entity_type": "corporation", "routes": [], "type": "run_routes"}
        ]
    g.process_action(dict(moves[0]["wire"], id=game["actions"][-1]["id"] + 1))
    assert "no valid route" in g.g1846_ruby_dead_end() and "printed rules" in g.g1846_ruby_dead_end()
    snap = json.loads(g.g1846_snapshot())
    assert snap["corps"]["IC"]["p"] < price and snap["ent"] != "IC"
    assert json.loads(g.g1846_legal_moves_json("rules"))


def test_generator_holds_back_the_buy_into_the_lone_close_cell_dead_end():
    """A generator walk (fix round 2's wire fuzz, before the stock-round moves were held back) whose last move buys a $0
    share of GT, the last corporation, which its president's bankruptcy left on the close cell. The engine matches every
    Ruby row before that move; Ruby then closes GT, its round is left with no active step and its game never ends. The
    engine records the dead end and ends the game by the printed rules (every corporation closed). The generator now
    holds that buy (and the other $0 buy) back under both policies and offers the pass, after which Ruby's game ends
    too; replay still takes the buy."""
    from scripts.ruby_diff import diffs, rust_dump, split

    entry = next(g for g in REG_GAMES if g["file"] == LONE_CLOSE)
    game = json.loads((REGRESSION / LONE_CLOSE).read_text())
    states, _final, exc = split(rust_dump(game))
    rb_states, rb_final, rb_exc = split(entry["rows"])
    assert exc is None and rb_exc is None
    last = game["actions"][-1]["id"]
    for fid, rb in rb_states.items():
        if fid != last:
            assert diffs(states[fid], rb, "1846") == [], f"file action {fid}"
    assert rb_states[last]["corps"] == {} and not rb_final["finished"]
    g = _engine(game)
    for a in game["actions"][:-1]:
        g.process_action(dict(a))
    snap = json.loads(g.g1846_snapshot())
    assert snap["round"] == "Stock" and list(snap["corps"]) == ["GT"] and snap["corps"]["GT"]["p"] == 0
    buy = game["actions"][-1]
    assert buy["type"] == "buy_shares" and buy["shares"][0].startswith("GT_")
    for policy in ("rules", "restricted"):
        moves = json.loads(g.g1846_legal_moves_json(policy))
        assert [m["wire"]["type"] for m in moves] == ["pass"]
    assert g.g1846_ruby_dead_end() is None
    g.process_action(dict(buy))
    assert "printed rules" in g.g1846_ruby_dead_end() and g.finished
    h = _engine(game)
    for a in game["actions"][:-1]:
        h.process_action(dict(a))
    h.process_action(dict(json.loads(h.g1846_legal_moves_json("rules"))[0]["wire"], id=last))
    assert h.g1846_ruby_dead_end() is None and h.finished
