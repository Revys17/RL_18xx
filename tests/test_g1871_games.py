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


# -- A Union-Bank-presided forced train buy (docs/RUST_PORT_1817_1871_1846.md §13.23, §13.49) -------------------------

UB_EMR = HERE / "fixtures" / "1871_games" / "ub_emr_dead_end.json"


def test_the_union_banks_forced_buy_bankruptcy_counts_each_partys_money_once():
    """A generator walk (scripts/g1871_fuzz.py --full --pick long, 4 players, seed 8): So, which the Union Bank
    presides, must buy a train that it, the Union Bank and the owner can't pay together. Under 0721e11 this was Ruby's
    dead end (its bankruptcy test counted So's money twice, upstream #8831; the engine took the printed rules'
    bankruptcy and noted it). Since upstream cc975d0c8 ("[1871] fixes EMR for Union Bank", 2026-12-15, PR #12685)
    Ruby's own test (G1871#total_emr_buying_power: the Union Bank's, So's and the owner's money once each) allows it:
    the bankruptcy is the only move and nothing is noted, under the code's reading and under ``pdf_ub_emr_order``."""
    import engine_rs

    game = json.loads(UB_EMR.read_text())
    ids = {p["id"]: p["name"] for p in game["players"]}
    last = game["actions"][-1]
    assert last["type"] == "bankrupt"
    for rules in (None, ["pdf_ub_emr_order"]):
        g = engine_rs.BaseGame.new_titled(TITLE, ids, rules, game["settings"]["seed"])
        for a in game["actions"][:-1]:
            g.process_action(dict(a))
        for policy in (None, "rules"):
            moves = json.loads(g.g1871_legal_moves_json(policy))
            assert [m["wire"]["type"] for m in moves] == ["bankrupt"], (rules, policy)
        g.process_action(dict(last))
        snap = json.loads(g.g1871_snapshot(False))
        assert g.finished and snap["game_end_reason"] == "bankrupt", rules
        assert snap["ruby_dead_ends"] == [] and snap["leniencies"] == [], rules


UB_ORDER = HERE / "fixtures" / "1871_games" / "ub_owner_sells_after_ub.json"


def test_the_union_banks_owner_sells_only_after_the_union_bank():
    """A generator walk (scripts/g1871_fuzz.py --full, 3 players, seed 102, the code's rules; replayed by upstream Ruby
    389f41a, §13.49): C, which the Union Bank presides, at its BuyTrain with $72; the Union Bank has $18 and Gt_7 to
    sell, its owner (Player 1) S_3 and S_0. Since upstream cc975d0c8 the owner sells only once the Union Bank has
    nothing left to sell and its cash and C's are short of the cheapest train (``ub_owner_must_help?``): before the
    Union Bank's sale the owner's is neither offered nor taken; after it, it is. Under ``pdf_ub_emr_order`` the order is
    the same; the owner's sale counts the Union Bank's cash too, so only S_3 (the code offers 20% as well)."""
    import engine_rs

    game = json.loads(UB_ORDER.read_text())
    ids = {p["id"]: p["name"] for p in game["players"]}
    ub_sale, owner_sale = game["actions"][168], game["actions"][169]
    assert (ub_sale["entity"], ub_sale["shares"]) == (-1, ["Gt_7"])
    assert (owner_sale["entity"], owner_sale["shares"]) == (1, ["S_3"])
    for rules, after in ((None, [["S_3"], ["S_3", "S_0"]]), (["pdf_ub_emr_order"], [["S_3"]])):
        g = engine_rs.BaseGame.new_titled(TITLE, ids, rules, game["settings"]["seed"])
        for a in game["actions"][:168]:
            g.process_action(dict(a))

        def sales(who):
            return [w["shares"] for w in _wires(g, "rules") if w["type"] == "sell_shares" and w["entity"] == who]

        assert sales(-1) == [["Gt_7"]] and sales(1) == [], rules
        with pytest.raises(Exception):
            g.process_action(dict(owner_sale))
        g.process_action(dict(ub_sale))
        assert sales(-1) == [] and sales(1) == after, rules
        g.process_action(dict(owner_sale))
        snap = json.loads(g.g1871_snapshot(False))
        assert snap["ruby_dead_ends"] == [] and snap["leniencies"] == [], rules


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
    """A generator walk (3 players, seed 77, the code's rules; a pick that issues the fewest treasury shares and then
    sells the president's shares of the same company: the scratch tool of §13.49) that reaches the treasury form of
    Ruby's forced-buy dead end, which upstream cc975d0c8 leaves in place: C must buy the  7; it issued C_5, then
    C_2, and its president (Player 2) then sold C_7 (the issue made, must_issue_before_ebuy? no longer holds), so C
    is in the turn's shared corporations_sold and can_sell? refuses its last treasury shares; Ruby's money test
    (emergency_issuable_cash) still counts them ( >= ), so the bankruptcy is refused, and every other move
    too (upstream 389f41a, probed: the treasury's sales, the bankruptcy, the 7 with the president's , the pass).
    The printed rules (7.6.4: the company first sells all its treasury shares) take that sale: the generator offers
    it, noted in ruby_dead_ends, and the train is then bought with the president's money."""
    import engine_rs

    game = json.loads(gzip.open(TREASURY_DEAD_END, "rt").read())
    ids = {p["id"]: p["name"] for p in game["players"]}
    g = engine_rs.BaseGame.new_titled(TITLE, ids, None, game["settings"]["seed"])
    for a in game["actions"]:
        g.process_action(dict(a))

    def sale(shares):
        return {"type": "sell_shares", "entity": "C", "entity_type": "corporation", "shares": shares,
                "percent": 10 * len(shares)}  # fmt: skip

    for policy in (None, "rules", "restricted"):
        assert _wires(g, policy) == [sale(["C_1"]), sale(["C_1", "C_4"]), sale(["C_1", "C_4", "C_6"])], policy
    snap = json.loads(g.g1871_snapshot(False))
    assert snap["ruby_dead_ends"] == [] and snap["leniencies"] == []
    n = len(game["actions"])
    g.process_action(dict(sale(["C_1"]), id=n + 1))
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


def test_the_company_sells_its_treasury_before_the_president_code_and_pdf():
    """Scraped game 267157, its last two file actions: C must buy the $500 7 with $0 and three treasury shares; its
    president (Player 3) sells CB_4 (474) and declares C bankrupt (475), the treasury unsold. Ruby took both when the
    game was played: G1871's ``BuyTrain#can_sell?`` dropped the base ``Train#can_sell?``'s guard
    (``must_issue_before_ebuy?``). Upstream cc975d0c8 ("[1871] fixes EMR for Union Bank", 2026-12-15) restored it: no
    one but the company sells while its emergency issue is due, so the code refuses the president's sale now, as the
    printed rules do (7.6.4, ``pdf_emr_treasury_first``; the game is "an upstream rules change after the game",
    docs/RUST_PORT_1817_1871_1846.md §13.49). The readings still differ in the company's sale: the code's any part of
    its treasury (the cumulative bundles of its buyable shares), the printed rules' all of it at once (the site's
    "Emergency Issue"). The bankruptcy: Ruby's money test leaves the president's shares out while the issue is due,
    so the code's engine accepts it there (a replay-only opening the generator never offers); the printed rules
    refuse it until the treasury is sold."""
    from tests.title_replay_harness import ReplayError, replay_game

    game = json.loads(gzip.open(EMR_ORDER, "rt").read())
    pdf = dict(game, settings=dict(game.get("settings") or {}))
    pdf["settings"]["optional_rules"] = ["pdf_emr_treasury_first"]
    for record in (game, pdf):
        with pytest.raises(ReplayError, match="Cannot sell shares of CB"):
            replay_game(record)

    def at(a):
        return a.get("type") == "sell_shares" and a.get("shares") == ["CB_4"]

    def sale(entity, entity_type, shares):
        return {"type": "sell_shares", "entity": entity, "entity_type": entity_type, "shares": shares,
                "percent": 10 * len(shares)}  # fmt: skip

    issue = sale("C", "corporation", ["C_2", "C_3", "C_6"])
    code = _engine_before(game, at)
    for policy in (None, "rules", "restricted"):
        assert _wires(code, policy) == [
            sale("C", "corporation", ["C_2"]), sale("C", "corporation", ["C_2", "C_3"]), issue
        ], policy  # fmt: skip
    with pytest.raises(Exception, match="Cannot sell shares of CB"):
        code.process_action(sale(3, "player", ["CB_4"]))
    code.process_action({"type": "bankrupt", "entity": "C", "entity_type": "corporation"})
    assert code.finished
    g = _engine_before(pdf, at)
    for policy in (None, "rules", "restricted"):
        assert _wires(g, policy) == [issue], policy
    with pytest.raises(Exception, match="must first sell its treasury"):
        g.process_action({"type": "bankrupt", "entity": "C", "entity_type": "corporation"})
    with pytest.raises(Exception, match="Cannot sell shares of CB"):
        g.process_action(sale(3, "player", ["CB_4"]))
    for engine in (g, _engine_before(game, at)):
        engine.process_action(dict(issue))
        after = _wires(engine)
        assert after and all(m["type"] == "sell_shares" and m["entity"] == 3 for m in after)
        assert sale(3, "player", ["CB_4"]) in after
        snap = json.loads(engine.g1871_snapshot(False))
        assert snap["corps"]["C"]["cash"] == 180 and snap["ruby_dead_ends"] == [] and snap["leniencies"] == []
