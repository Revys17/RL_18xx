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
