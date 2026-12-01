"""1871's whole games against the REAL Ruby engine (tobymao/18xx master): every round, every action.

For each vendored fixture (tests/fixtures/1871: a game ended by a bankruptcy and one by the final phase's last set of
operating rounds), the engine replays the whole game and its state after every file action must equal Ruby's
(tests/fixtures/1871_games/ruby_rows.jsonl.gz, vendored from scripts/ruby_dump.rb's dumps by
`scripts/g1871_vendor_ruby_rows.py`; compared with scripts/ruby_diff.py's 1871 arm: the round, step and acting
entity, the phase, the players' cash, order and passes, Ruby's RNG state, the piles and the auction, the companies'
owners and values, the Union Bank, every corporation's price, cash, certificates with Ruby's ids, `share_holders`,
president, ipoed, market place, trains by id, tokens and companies, the PEIR's shares, the tranches, the par prices,
the depot, the laid tiles, every city's tokens, the closed and operated corporations, the bankrupt players, the
split's state, the bank), and the final scores must be Ruby's. The fixtures cover the auction, the stock rounds with
the Union Bank's purchases, exchanges and splits, the operating rounds (track, tokens, routes, dividends, the
Hunslet sold to a company, trains with their phases, rusting and the 4+'s events, the emergency money) and both ends. The whole scrape
is checked the same way by `scripts/ruby_diff.py --title 1871` (docs/RUST_PORT_1817_1871_1846.md "13. Port log
(1871)").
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
RUBY = HERE / "fixtures" / "1871_games" / "ruby_rows.jsonl.gz"
GAMES = [json.loads(line) for line in gzip.open(RUBY, "rt").read().splitlines()] if RUBY.exists() else []


def _compare(game: dict, rows: list[dict]) -> None:
    from scripts.ruby_diff import diffs, rust_dump, split

    states, final, exc = split(rust_dump(game))
    rb_states, rb_final, rb_exc = split(rows)
    kinds = {a["id"]: a["type"] for a in game["actions"]}
    assert rb_exc is None and exc is None, (exc, rb_exc)
    for fid, rb in rb_states.items():
        if fid not in states:
            # actions the harness drops (a program without auto actions, end_game, log): Ruby's state there
            # changes nothing the engine keeps
            assert kinds.get(fid, "").startswith("program_") or kinds.get(fid) in ("end_game", "log", "message"), (
                f"the engine stopped before file action {fid}"
            )
            continue
        assert diffs(states[fid], rb, TITLE) == [], f"file action {fid}"
    assert final["result"] == {str(k): v for k, v in rb_final["result"].items()}


@pytest.mark.parametrize("entry", GAMES, ids=[g["file"] for g in GAMES])
def test_whole_game_matches_ruby(entry):
    _compare(json.loads((FIXTURES / entry["file"]).read_text()), entry["rows"])


def test_every_fixture_has_rubys_game():
    assert sorted(g["file"] for g in GAMES) == sorted(p.name for p in FIXTURES.glob("*.json"))


def test_the_fixtures_reach_every_round_and_both_ends():
    rounds = {r["round"] for g in GAMES for r in g["rows"] if "round" in r}
    assert rounds == {"Auction", "Stock", "Operating"}
    ends = {r.get("game_end_reason") for g in GAMES for r in g["rows"] if r.get("final")}
    assert ends == {"bankrupt", "final_phase"}
    kinds = {a["type"] for p in FIXTURES.glob("*.json") for a in json.loads(p.read_text())["actions"]}
    assert {"split", "choose", "buy_company", "bankrupt", "run_routes", "lay_tile", "place_token", "buy_train"} <= kinds


# -- Ruby's dead end at a Union-Bank-presided forced train buy (docs/RUST_PORT_1817_1871_1846.md §13.23) ----------------

DEAD_END = HERE / "fixtures" / "1871_games" / "ub_emr_dead_end.json"


def test_the_union_banks_forced_buy_dead_end_takes_the_printed_rules_bankruptcy():
    """A generator walk (scripts/g1871_fuzz.py --full --pick long, 4 players, seed 8) that reaches Ruby's dead end:
    So, which the Union Bank presides, must buy a train that it, the Union Bank and the owner can't pay together;
    Ruby takes no move there (scripts/g1871_dead_end_probe.rb: every train, every bundle of the owner, the Union
    Bank and the corporation, the pass, all refused) and refuses the bankruptcy (its test counts So's money twice,
    upstream #8831). Ruby replays the walk equal to the engine up to that action (scripts/ruby_diff.py). The engine
    follows the printed rules there: the bankruptcy, noted in ``ruby_dead_ends``."""
    import engine_rs

    game = json.loads(DEAD_END.read_text())
    ids = {p["id"]: p["name"] for p in game["players"]}
    g = engine_rs.BaseGame.new_titled(TITLE, ids, None, game["settings"]["seed"])
    for a in game["actions"][:-1]:
        g.process_action(dict(a))
    last = game["actions"][-1]
    assert last["type"] == "bankrupt"
    for policy in (None, "rules"):
        moves = json.loads(g.g1871_legal_moves_json(policy))
        assert [m["wire"]["type"] for m in moves] == ["bankrupt"], policy
    assert json.loads(g.g1871_snapshot(False))["ruby_dead_ends"] == []
    g.process_action(dict(last))
    snap = json.loads(g.g1871_snapshot(False))
    assert g.finished and snap["game_end_reason"] == "bankrupt"
    assert len(snap["ruby_dead_ends"]) == 1 and "printed rules" in snap["ruby_dead_ends"][0]


def test_under_pdf_ub_emr_order_the_bankruptcy_is_the_rule_not_a_dead_end():
    """Under ``pdf_ub_emr_order`` (the Union Bank card's order) the same position's bankruptcy is the printed rules'
    money test itself (each party's money once), so nothing is noted as a dead end."""
    import engine_rs

    game = json.loads(DEAD_END.read_text())
    ids = {p["id"]: p["name"] for p in game["players"]}
    g = engine_rs.BaseGame.new_titled(TITLE, ids, ["pdf_ub_emr_order"], game["settings"]["seed"])
    for a in game["actions"]:
        g.process_action(dict(a))
    snap = json.loads(g.g1871_snapshot(False))
    assert g.finished and snap["game_end_reason"] == "bankrupt"
    assert snap["ruby_dead_ends"] == []


# -- pdf_vr_owner_only: the printed rules' consent on N18 read strictly (§13.24) -------------------------------------

VR_GAME = HERE / "fixtures" / "1871_games" / "vr_n18_lay_234524.json.gz"


def test_pdf_vr_owner_only_refuses_another_players_lay_on_n18():
    """Scraped game 234524: C, which the Vernon River Bridge's owner does not preside, lays on N18 while VR is open
    (file action 65). Ruby's engine never blocks N18 (the site asks the layer to confirm the VR owner's consent), so
    the code's reading replays the whole game; under ``pdf_vr_owner_only`` (consent assumed refused) the lay is
    refused. 8 of the scrape's games have such a lay (§13.24)."""
    from tests.title_replay_harness import ReplayError, replay_game

    game = json.loads(gzip.open(VR_GAME, "rt").read())
    assert replay_game(game).finished
    strict = dict(game, settings=dict(game.get("settings") or {}))
    strict["settings"]["optional_rules"] = list(strict["settings"].get("optional_rules") or []) + ["pdf_vr_owner_only"]
    with pytest.raises(ReplayError, match="N18 is blocked by Vernon River Bridge"):
        replay_game(strict)


# -- fix round 1 (docs/RUST_PORT_1817_1871_1846.md §13.35) -------------------------------------------------------------


class _Stop(Exception):
    def __init__(self, rust):
        super().__init__("stop")
        self.rust = rust


def _engine_before(game: dict, match):
    """The engine just before the first harness action ``match(action)`` holds (that action not applied)."""
    from tests.title_replay_harness import replay_game

    def on_action(rust, _i, action):
        if match(action):
            raise _Stop(rust)

    try:
        replay_game(game, on_action=on_action)
    except _Stop as stop:
        return stop.rust
    raise AssertionError("the action was not reached")


def _wires(g, policy=None) -> list[dict]:
    return [m["wire"] for m in json.loads(g.g1871_legal_moves_json(policy))]


SPLIT_EXCHANGE = HERE / "fixtures" / "1871_games" / "split_exchange_256132.json.gz"


def test_an_exchange_during_a_split_is_generated():
    """Scraped game 256132, file action 121: while Player 2 splits a company (G1871's SplitCorporation blocking), the
    Isle Bridge exchanges itself for HRB_3. Ruby's Exchange step comes first in the stock round and does not block,
    so ``actions_for(IB)`` is ``["buy_shares"]`` during the split, and both engines take it; the generator offers it
    beside the split's choices (6 such recorded decisions in the scrape)."""
    game = json.loads(gzip.open(SPLIT_EXCHANGE, "rt").read())
    g = _engine_before(game, lambda a: a.get("type") == "buy_shares" and a.get("entity") == "IB")
    snap = json.loads(g.g1871_snapshot(False))
    assert snap["step"] == "SplitCorporation", snap["step"]
    for policy in (None, "rules", "restricted"):
        moves = _wires(g, policy)
        assert any(m["type"] == "choose" for m in moves), policy
        ex = [m for m in moves if m["type"] == "buy_shares" and m["entity"] == "IB"]
        assert [(m["entity_type"], m["shares"], m["percent"]) for m in ex] == [("company", ["HRB_3"], 10)], policy
    from tests.title_replay_harness import replay_game

    assert replay_game(game).finished


TREASURY_DEAD_END = HERE / "fixtures" / "1871_games" / "treasury_dead_end.json.gz"


def test_the_treasury_dead_end_takes_the_printed_rules_sale():
    """A generator walk (scripts/g1871_fuzz.py --full --pick long, 3 players, seed 132, the code's rules) that reaches
    the other form of Ruby's forced-buy dead end: C must buy the $500 7; its president sold a C share after C's
    emergency issue, so C is in the turn's shared ``corporations_sold`` and ``can_sell?`` refuses its last treasury
    share C_8; Ruby's money test (``emergency_issuable_cash``) still counts C_8 ($172 + $322 + $55 >= $500), so the
    bankruptcy is refused and every other move too (validation probe ``probe_end.rb``). The printed rules (7.6.4: the
    company first sells all its treasury shares) take that sale: the generator offers it, noted in ``ruby_dead_ends``,
    and the train is then bought with the president's money."""
    import engine_rs

    game = json.loads(gzip.open(TREASURY_DEAD_END, "rt").read())
    ids = {p["id"]: p["name"] for p in game["players"]}
    g = engine_rs.BaseGame.new_titled(TITLE, ids, None, game["settings"]["seed"])
    for a in game["actions"]:
        g.process_action(dict(a))
    for policy in (None, "rules", "restricted"):
        assert _wires(g, policy) == [
            {"type": "sell_shares", "entity": "C", "entity_type": "corporation", "shares": ["C_8"], "percent": 10}
        ], policy
    snap = json.loads(g.g1871_snapshot(False))
    assert snap["ruby_dead_ends"] == [] and snap["leniencies"] == []
    n = len(game["actions"])
    g.process_action(dict(_wires(g)[0], id=n + 1))
    snap = json.loads(g.g1871_snapshot(False))
    assert len(snap["ruby_dead_ends"]) == 1 and "7.6.4" in snap["ruby_dead_ends"][0]
    buys = [m for m in _wires(g) if m["type"] == "buy_train"]
    assert [(m["train"], m["price"]) for m in buys] == [("7-1", 500)]
    g.process_action(dict(buys[0], id=n + 2))
    snap = json.loads(g.g1871_snapshot(False))
    assert "7-1" in snap["train_ids"]["C"] and not g.finished


AUCTION_STALL = HERE / "fixtures" / "1871_games" / "auction_stall.json"


def test_the_auction_nobody_can_ever_pay_ends_by_the_engines_rule():
    """An in-crate generator walk (3 players, seed 352006, ``pdf_bid_multiple_of_5``): the Union Bank sold for $570,
    P7 and P5 for $580 each, the players hold $0 / $10 / $0 and only privates that pay nothing in the auction (the P
    companies, the Union Bank). Every next lot is forced on the richest player, who can't pay, and the payouts pay
    nothing: PDF 5.2.4 has no way out and Ruby loops forever on any offer. The engine's (``rules::AUCTION_STALL``,
    Caleb's call): the richest player buys it for all their cash, noted in ``ruby_dead_ends``."""
    import engine_rs

    game = json.loads(AUCTION_STALL.read_text())
    ids = {p["id"]: p["name"] for p in game["players"]}
    g = engine_rs.BaseGame.new_titled(TITLE, ids, game["settings"]["optional_rules"], game["settings"]["seed"])
    for a in game["actions"]:
        g.process_action(dict(a))
    offers = _wires(g)
    assert offers and {m["type"] for m in offers} == {"offer"}
    assert json.loads(g.g1871_snapshot(False))["ruby_dead_ends"] == []
    g.process_action(dict(offers[0], id=len(game["actions"]) + 1))
    # neither bidder can bid (Ruby's auto passes), so the lot is forced at once
    snap = json.loads(g.g1871_snapshot(False))
    assert len(snap["ruby_dead_ends"]) == 1 and "loops forever" in snap["ruby_dead_ends"][0], snap["ruby_dead_ends"]
    assert "buys it for $10" in snap["ruby_dead_ends"][0]
    assert snap["leniencies"] == []


FIXTURE_FINAL = FIXTURES / "1871_game_end_final_phase.json"
FIXTURE_BANKRUPT = FIXTURES / "1871_game_end_bankrupt.json"


def test_a_depot_train_off_its_price_is_a_noted_leniency():
    """Fixture 204408 (the final phase's end), file action 203: MS buys the depot's 6H at its $180. Ruby takes any
    price for a depot train (``check_spend`` bounds only another corporation's; validation probe ``cheap.rb``: $1,
    $179 and $230 accepted), the engine too, as a noted leniency (the printed rules, 7.6.4: "at its printed price");
    the generator offers the price only."""
    game = json.loads(FIXTURE_FINAL.read_text())

    def match(a):
        return a.get("type") == "buy_train" and a.get("entity") == "MS" and a.get("price") == 180

    g = _engine_before(game, match)
    act = next(a for a in game["actions"] if match(a))
    depot = [m for m in _wires(g, "rules") if m["type"] == "buy_train" and m["train"] == act["train"]]
    assert [m["price"] for m in depot] == [180]
    assert list(g.g1871_leniencies()) == []
    g.process_action({k: v for k, v in act.items() if k != "auto_actions"} | {"price": 1})
    lens = list(g.g1871_leniencies())
    assert len(lens) == 1 and "not its price $180" in lens[0], lens


def test_a_closed_peirs_train_is_a_noted_leniency_never_generated():
    """Fixture 196091 (the bankruptcy's end), file action 345 (S passes its BuyTrain): the PEIR closed earlier, and
    Ruby's ``remove_train`` kept its trains' owner, so ``Depot#other_trains`` still lists them at $1 .. the cash
    (validation probe ``ghost.rb``: S's $1 buy of 2+-0 accepted there). The printed rules (7.7: "the trains/cash
    remaining in the PEIR are lost forever") have no such train: the engine takes the buy as Ruby does, noted as a
    leniency, and the generator offers it under no policy."""
    from tests.title_replay_harness import ruby_filtered_actions

    game = json.loads(FIXTURE_BANKRUPT.read_text())
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a.get("id")
    at = next(i for i, a in enumerate(ruby_filtered_actions(raw)) if a.get("_fid") == 345)
    g = _engine_before(game, lambda a, n=[0]: n.__setitem__(0, n[0] + 1) or n[0] - 1 == at)
    assert json.loads(g.g1871_snapshot(False))["step"] == "BuyTrain"
    for policy in (None, "rules", "restricted"):
        moves = _wires(g, policy)
        assert any(m["type"] == "pass" for m in moves), policy
        assert not any(m["type"] == "buy_train" and m["train"] == "2+-0" for m in moves), policy
    assert list(g.g1871_leniencies()) == []
    g.process_action(
        {"type": "buy_train", "entity": "S", "entity_type": "corporation", "train": "2+-0", "price": 1, "variant": "2+"}
    )
    lens = list(g.g1871_leniencies())
    assert len(lens) == 1 and "2+-0, a train of the closed PEIR" in lens[0], lens


# -- fix round 2 (docs/RUST_PORT_1817_1871_1846.md §13.39) -------------------------------------------------------------

EMR_ORDER = HERE / "fixtures" / "1871_games" / "emr_order_267157.json.gz"


def test_pdf_emr_treasury_first_the_company_sells_its_treasury_first():
    """Scraped game 267157, its last two file actions: C must buy the $500 7 with $0 and three treasury shares; its
    president (Player 3) sells CB_4 (474) and declares C bankrupt (475), the treasury unsold. Ruby takes both: G1871's
    ``BuyTrain#can_sell?`` never calls the base ``Train#can_sell?``, whose guard (``must_issue_before_ebuy?``, which
    G1871's MUST_EMERGENCY_ISSUE_BEFORE_EBUY switches on) makes the president wait for the company's issue, and Ruby's
    money test counts the unsold treasury. The printed rules (7.6.4: "the company must first sell all of its own
    shares held in its treasury ... If the company still does not have the necessary cash, responsibility for funding
    the train purchase moves to the president") are ``pdf_emr_treasury_first``: the only move is the company's issue
    of its whole treasury (the site's "Emergency Issue" button), the president's sale and the bankruptcy wait for it.
    28 of the scrape's games have such a sale (§13.39); the code's reading replays them all."""
    from tests.title_replay_harness import ReplayError, replay_game

    game = json.loads(gzip.open(EMR_ORDER, "rt").read())
    assert replay_game(game).finished
    pdf = dict(game, settings=dict(game.get("settings") or {}))
    pdf["settings"]["optional_rules"] = ["pdf_emr_treasury_first"]
    with pytest.raises(ReplayError, match="Cannot sell shares of CB"):
        replay_game(pdf)

    def at(a):
        return a.get("type") == "sell_shares" and a.get("shares") == ["CB_4"]

    def sale(entity, entity_type, shares):
        return {"type": "sell_shares", "entity": entity, "entity_type": entity_type, "shares": shares,
                "percent": 10 * len(shares)}  # fmt: skip

    issue = sale("C", "corporation", ["C_2", "C_3", "C_6"])
    code = _wires(_engine_before(game, at), "rules")
    assert issue in code and sale("C", "corporation", ["C_2"]) in code
    assert any(m["type"] == "sell_shares" and m["entity"] == 3 for m in code)
    g = _engine_before(pdf, at)
    for policy in (None, "rules", "restricted"):
        assert _wires(g, policy) == [issue], policy
    with pytest.raises(Exception, match="must first sell its treasury"):
        g.process_action({"type": "bankrupt", "entity": "C", "entity_type": "corporation"})
    with pytest.raises(Exception, match="Cannot sell shares of CB"):
        g.process_action(sale(3, "player", ["CB_4"]))
    g.process_action(dict(issue))
    after = _wires(g)
    assert after and all(m["type"] == "sell_shares" and m["entity"] == 3 for m in after)
    assert sale(3, "player", ["CB_4"]) in after
    snap = json.loads(g.g1871_snapshot(False))
    assert snap["corps"]["C"]["cash"] == 180 and snap["ruby_dead_ends"] == [] and snap["leniencies"] == []
