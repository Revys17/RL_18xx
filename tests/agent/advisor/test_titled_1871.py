"""1871 ("The Old Prince 1871") bot seats (rl18xx.agent.advisor.titled): following a site 1871 game in the Rust engine,
the rules and player counts the bots take, the bot's move as the site stores it (the pile auction, stock rounds with
purchases for the Union Bank and splits, operating rounds), the turns of a corporation the Union Bank presides (the
site's view names player -1 and its company's owner as acting), the Vernon River Bridge's hex, the stops, and the local
site's connector posting it -- with a tiny untrained generic checkpoint on CPU, and the real policy (gpg1871 u1000)
where its file is on this machine.

The games: ``tests/fixtures/1871_bots`` were made through the site's own engine (rl18xx-next's ``site_engine move``;
``scripts/make_1846_bot_fixtures.py play --title 1871``), the bots of gpg1871 u1000 on every seat from the empty game to
its end, every move accepted and both engines agreeing on the step and who acts throughout; Ruby's fixtures
(tests/fixtures/1871) are followed too. :func:`site_view` builds the site's bot view (engine-rs's site layer
``g1871::bot_view``) from our engine."""

import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from rl18xx.agent.advisor.app import (
    load_title_policies,
    parse_title_policy,
    parse_title_search,
    titled_analysis_systems,
)
from rl18xx.agent.advisor.autoplay import AutoplayError, SiteView
from rl18xx.agent.advisor.bot_hub import LOCAL, PUBLIC, BotHub
from rl18xx.agent.advisor.site_bots import LocalSite
from rl18xx.agent.advisor.titled import G1871, UNION_BANK, TitledGame, TitledPolicy, describe_action, titled_problem
from tests.title_replay_harness import replay_game

from .conftest import GENERIC_SMALL, stable_init, truncated
from .test_site_bots import FakeLocal, Idle

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
GAMES = {
    "site3p": FIXTURES / "1871_bots" / "site_3p.json",
    "site4p": FIXTURES / "1871_bots" / "site_4p.json",
    "ruby3p": FIXTURES / "1871" / "1871_game_end_final_phase.json",
    "ruby4p": FIXTURES / "1871" / "1871_game_end_bankrupt.json",
    "ub_sells": FIXTURES / "1871_games" / "ub_emr_dead_end.json",
    "vr_owner": FIXTURES / "1871_games" / "emr_order_267157.json.gz",  # the bridge's owner's company beside N18
}
REAL = Path.home() / "longrun" / "work" / "bots" / "gpg1871_20261217" / "learner" / "1000.pth"


def load(name) -> dict:
    path = GAMES[name]
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_text())


def active(game: dict, count: int) -> dict:
    return {**truncated(game, count), "status": "active"}


def tiny_checkpoint(directory: Path, seed: int = 9) -> Path:
    from rl18xx.agent.alphazero import model_generic as mg

    (directory / "config.json").write_text(json.dumps({"learner_temperature": 0.5}))
    model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
    stable_init(model, seed)
    path = directory / "learner" / "1.pth"
    mg.save_checkpoint(model, path, titles=[G1871])
    return path


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> Path:
    return tiny_checkpoint(tmp_path_factory.mktemp("generic_1871_run"))


@pytest.fixture(scope="module")
def policy(checkpoint) -> TitledPolicy:
    return TitledPolicy("1871", checkpoint, seed=0)


def union_bank_turn(live: TitledGame) -> bool:
    kind, entity = live.acting()
    return kind == "corporation" and live._snapshot()["corps"][entity]["owner"] == f"player:{UNION_BANK}"


def site_view(live: TitledGame, game: dict, **overrides) -> dict:
    kind, entity = live.acting()
    actor = live.user_id(live.acting_seat())
    view = {
        "last_id": game["actions"][-1]["id"] if game["actions"] else 0,
        "finished": False,
        "error": None,
        "entity": {
            "id": actor if kind == "player" else entity,
            "type": kind,
            "player": UNION_BANK if union_bank_turn(live) else actor,
        },
        "step": live.step(),
        "actions": ["pass"],
        "acting": [actor],
    }
    view.update(overrides)
    return view


def first(name: str, wanted, start: int = 0) -> dict:
    """The first position of game ``name`` where ``wanted(live)`` holds, as an active site game."""
    game = load(name)
    live = TitledGame(active(game, start))
    for count in range(start, len(game["actions"])):
        live.update(active(game, count))
        if not live.finished and wanted(live):
            return active(game, count)
    raise AssertionError(f"no such position in {name}")


def check_move(game: dict, policy: TitledPolicy) -> dict:
    """``policy``'s move at the end of ``game``: in the site's ids, posted by the deciding seat's user, and replayed
    by the follower once the site serves it back."""
    live = TitledGame(game)
    assert live.error is None and not live.finished
    view = site_view(live, game)
    users = [p["id"] for p in game["players"]]
    result = policy.move(live, SiteView.parse(view), range(1, len(users) + 1))
    action = result["action"]
    assert not {"id", "user", "created_at"} & set(action)
    for key in ("entity", "purchase_for", "borrow_from"):
        if action.get(f"{key}_type") == "player":
            assert action[key] in users + [UNION_BANK]  # the site's ids, never a seat
    assert [result["user"]] == view["acting"]
    after = copy.deepcopy(game)
    after["actions"].append({**action, "id": view["last_id"] + 1, "user": result["user"]})
    assert live.update(after) and live.error is None
    return result


# ------------------------------------------------------------------------------------------------ following
@pytest.mark.parametrize("name", sorted(set(GAMES) - {"vr_owner"}))  # (its later moves: older rules)
def test_following_a_game_replays_it_as_the_harness_does(name):
    game = load(name)
    assert titled_problem(game) is None
    live, report = TitledGame(game), replay_game(game)
    assert live.error is None and report.actions_applied == report.actions_total
    assert live.finished == report.finished and live.base == 0
    if live.finished:
        assert {live.names[live.seat_of(p)]: int(v) for p, v in live.raw.result().items()} == report.result


def test_the_rules_and_player_counts_the_bots_take():
    game = active(load("site4p"), 0)
    ruled = copy.deepcopy(game)
    ruled["settings"]["optional_rules"] = ["pdf_vr_owner_only"]
    assert "pdf_vr_owner_only" in titled_problem(ruled) and "base rules" in titled_problem(ruled)
    for count, ok in ((2, False), (3, True), (4, True), (5, False)):
        players = {**game, "players": [{"id": 900 + i, "name": f"P{i}"} for i in range(count)]}
        assert (titled_problem(players) is None) == ok, count


def test_the_short_name_on_the_command_line(checkpoint):
    from types import SimpleNamespace

    assert parse_title_policy(f"1871={checkpoint}@0.7") == (G1871, str(checkpoint), 0.7)
    title, spec = parse_title_search(f"1871=generic:{checkpoint}#score@16", str(checkpoint))
    assert title == G1871
    with pytest.raises(ValueError, match="policy-only"):
        TitledPolicy("1871", checkpoint, search=spec)
    policies = load_title_policies(SimpleNamespace(title_policy=[f"1871={checkpoint}"], title_search=[]), "cpu")
    assert list(policies) == [G1871] and policies[G1871].title == G1871  # (the hub looks a game up by its title)
    assert titled_analysis_systems({G1871: (str(checkpoint), None, None)}, "cpu") == {}


# ------------------------------------------------------------------------------------------------- the move
@pytest.mark.parametrize(
    "name,counts", [("site4p", range(0, 633, 45)), ("site3p", range(5, 600, 70)), ("ruby4p", [150])]
)
def test_the_bots_move_is_legal_and_the_site_game_feeds_it_back(policy, name, counts):
    for count in counts:
        check_move(active(load(name), count), policy)


def test_a_purchase_for_the_union_bank_names_site_users(policy, monkeypatch):
    game = first("site4p", lambda g: any("purchase_for" in w for w in policy.play.legal(g.raw).wires))
    k = next(i for i, w in enumerate(policy.play.legal(TitledGame(game).raw).wires) if "purchase_for" in w)
    monkeypatch.setattr(policy, "choose", lambda *a, **b: {"k": k, "price": None, "probability": 1.0, "kind": "policy"})
    result = check_move(game, policy)
    assert result["action"]["purchase_for"] == UNION_BANK and result["action"]["borrow_from"] == result["user"]
    assert "for the Union Bank" in result["description"]


def test_a_corporation_of_the_union_bank_is_its_owners(policy):
    game = first("site3p", union_bank_turn)
    live = TitledGame(game)
    view = site_view(live, game)
    assert view["entity"]["player"] == UNION_BANK and live.owner_seat(live.acting()[1]) == live.acting_seat()
    result = check_move(game, policy)
    assert result["user"] == view["acting"][0]
    # its owner a human: not the bots' move
    with pytest.raises(AutoplayError, match="don't play"):
        policy.move(live, SiteView.parse(view), [s for s in range(1, 4) if s != live.acting_seat()])


def test_the_union_banks_own_sale_is_followed(policy):
    """An emergency sale of the Union Bank's shares: the action's entity is -1, in a recorded game and as posted."""
    recorded = load("ub_sells")
    assert any(a.get("entity") == UNION_BANK for a in recorded["actions"]) and TitledGame(recorded).error is None
    live = TitledGame(active(load("site4p"), 0))
    from rl18xx.agent.advisor.titled import to_site_action

    sale = {"type": "sell_shares", "entity": -1, "entity_type": "player", "shares": ["A_1"], "percent": 10}
    assert to_site_action(sale, live) == sale and "for the Union Bank" in describe_action(sale)


def test_the_bots_leave_another_players_vernon_river_bridge_alone(policy):
    """Track on N18 needs the permission of the Vernon River Bridge's owner: never sampled while another player owns
    the open company, as before where the laying player does."""

    def offered(live, own):
        snapshot = live._snapshot()
        owner = next(c["owner"] for c in snapshot["companies"] if c["sym"] == "VR")
        if live.step() != "Track" or (owner == f"player:{live.raw.rl_mover()}") != own or not snapshot["blockers"]:
            return False
        return any(w.get("hex") == "N18" for w in policy.play.legal(live.raw).wires if w["type"] == "lay_tile")

    for name, own in (("site4p", False), ("site3p", False), ("vr_owner", True)):
        raw = TitledGame(first(name, lambda live: offered(live, own), 60)).raw
        legal = policy.play.legal(raw)
        there = np.array([w.get("type") == "lay_tile" and w.get("hex") == "N18" for w in legal.wires])
        playable = policy._playable(raw, legal)
        assert playable[~there].all() and playable[there].all() == own and playable[there].any() == own


# ------------------------------------------------------------------------------------------------- the stops
def test_the_bot_stops_where_the_engines_disagree(policy):
    game = active(load("site4p"), 150)
    live = TitledGame(game)
    view = site_view(live, game)
    other = next(p["id"] for p in game["players"] if p["id"] != view["acting"][0])
    wrong = dict(view, entity={"id": other, "type": "player", "player": other}, acting=[other])
    with pytest.raises(AutoplayError, match="engines disagree"):
        policy.move(live, SiteView.parse(wrong), range(1, 5))


def test_a_purchase_from_another_player_stops_the_bot(policy):
    live = TitledGame(active(load("site4p"), 200))
    corps = live._snapshot()["corps"]
    sym, train = next((s, c["tr"][0]) for s, c in corps.items() if c["tr"])
    owner = live.owner_seat(sym)
    wire = {"type": "buy_train", "entity": "X", "entity_type": "corporation", "train": train, "price": 1}
    assert live.g1871_seller(wire) == (sym, owner)
    with pytest.raises(AutoplayError, match="don't trade with other players"):
        policy._check_own_trade(live, wire, owner % 4 + 1)
    policy._check_own_trade(live, wire, owner)
    depot = {**wire, "train": live._snapshot()["depot"][-1]}
    assert live.g1871_seller(depot) is None
    policy._check_own_trade(live, depot, owner)


# --------------------------------------------------------------------------------------------- the connector
@pytest.fixture
def hub(tmp_path, policy):
    hub = BotHub(None, tmp_path / "bots.json", connectors={LOCAL: Idle, PUBLIC: Idle}, titled={G1871: policy})
    yield hub
    hub.stop()


@pytest.mark.parametrize("bank", [False, True], ids=["own", "union_bank"])
@pytest.mark.parametrize("bot", [True, False], ids=["bot", "human"])
def test_the_local_site_gets_the_1871_bots_move(hub, bank, bot):
    """Also where the view's player is the Union Bank: posted as its owner, and left alone where that is a human."""
    game = first("site3p", union_bank_turn) if bank else active(load("site3p"), 40)
    live = TitledGame(game)
    view = site_view(live, game)
    actor = view["acting"][0]
    site = FakeLocal(
        game, bots=[actor if bot else next(p["id"] for p in game["players"] if p["id"] != actor)], view=view
    )
    hub.settings[LOCAL].update(url=site.url)
    LocalSite(hub, client=site).tick()
    assert [post["user_id"] for post in site.posts] == ([actor] if bot else [])
    assert hub.games[(LOCAL, game["id"])].stuck is None


# ------------------------------------------------------------------------------------- the real policy (u1000)
def test_the_real_policy_plays_legal_moves():
    if not REAL.is_file():
        pytest.skip(f"the real 1871 policy is not on this machine ({REAL})")
    real = TitledPolicy("1871", REAL, seed=0)
    assert real.temperature == 0.5
    for name, count in (("site4p", 0), ("site4p", 60), ("site3p", 200), ("ruby3p", 400)):
        check_move(active(load(name), count), real)
    check_move(first("site3p", union_bank_turn), real)
