"""1822 bot seats (rl18xx.agent.advisor.titled): following a site 1822 game in the Rust engine under its optional
rules, the bot's move as the site stores it, the stops where the engines disagree or the move would trade across
players, and the local site's connector playing it -- on the replay harness's Ruby fixtures (tests/fixtures/1822)
with a tiny untrained generic 1822 checkpoint on CPU."""

import copy
import json
from pathlib import Path

import pytest
import torch

from rl18xx.agent.advisor.app import parse_title_search
from rl18xx.agent.advisor.autoplay import AutoplayError, SiteView
from rl18xx.agent.advisor.bot_hub import LOCAL, PUBLIC, BotHub
from rl18xx.agent.advisor.site_bots import LocalSite
from rl18xx.agent.advisor.titled import TitledGame, TitledPolicy, titled_problem
from tests.title_replay_harness import replay_game

from .conftest import GENERIC_SMALL, truncated
from .test_site_bots import FakeLocal, Idle

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "1822"
PLUS = FIXTURES / "33845.json"  # 4 players, 1822+
MODIFIERS = FIXTURES / "1822_game_end_stock_market.json"  # 4 players, 1822+ with No Removals and Single Stack


@pytest.fixture(scope="module", params=[PLUS, MODIFIERS], ids=["plus", "plus+nr+ss"])
def site_game(request) -> dict:
    return json.loads(request.param.read_text())


@pytest.fixture(scope="module")
def policy(tmp_path_factory) -> TitledPolicy:
    """A tiny untrained generic 1822 checkpoint laid out as a policy-gradient run (learner_temperature 0.5)."""
    from rl18xx.agent.alphazero import model_generic as mg

    run = tmp_path_factory.mktemp("generic_1822_run")
    (run / "config.json").write_text(json.dumps({"learner_temperature": 0.5}))
    torch.manual_seed(5)
    model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    path = run / "learner" / "1.pth"
    mg.save_checkpoint(model, path, titles=["1822"])
    critic = run / "critic" / "1.pth"
    mg.save_checkpoint(model, critic, titles=["1822"])
    return TitledPolicy("1822", path, seed=0)


@pytest.fixture(scope="module")
def searched_policy(policy) -> TitledPolicy:
    critic = Path(policy.path).parent.parent / "critic" / "1.pth"
    _, spec = parse_title_search(f"1822=generic:{critic}#score@16", policy.path)
    return TitledPolicy("1822", policy.path, seed=0, search=spec)


def active(game: dict, count: int) -> dict:
    return {**truncated(game, count), "status": "active"}


def ruby_view(live: TitledGame, game: dict, **overrides) -> dict:
    """The site engine's view (routes/bot.rb ``bot_view``) where it agrees with ours on who moves."""
    kind, entity = live.acting()
    player = live.user_id(live.acting_seat())
    ident = player if kind == "player" else entity
    view = {
        "last_id": game["actions"][-1]["id"] if game["actions"] else 0,
        "finished": False,
        "error": None,
        "entity": {"id": ident, "type": kind, "player": player},
        "step": live.step(),
        "actions": ["pass"],
        "acting": [player],
    }
    view.update(overrides)
    return view


def test_following_a_game_replays_it_as_the_harness_does(site_game):
    live = TitledGame(site_game)
    report = replay_game(site_game)
    assert live.error is None and report.finished and live.finished
    assert live.base == 1000 and sorted(int(p.id) for p in live.raw.players) == [
        1001,
        1002,
        1003,
        1004,
    ]  # (1822 reorders)
    names = {i + 1: p["name"] for i, p in enumerate(site_game["players"])}
    assert live.names == names
    result = live.raw.result()
    assert {names[live.seat_of(pid)]: int(v) for pid, v in result.items()} == report.result
    assert titled_problem(site_game) is None


def test_the_optional_rules_and_player_counts_the_bots_take(site_game):
    rules = site_game["settings"]["optional_rules"]
    assert TitledGame(active(site_game, 0)).optional_rules == tuple(rules)
    # A modifier without 1822+ does nothing in Ruby: the engine plays it canonical (as the policy trained).
    lone = copy.deepcopy(active(site_game, 0))
    lone["settings"]["optional_rules"] = ["plus_expansion_no_removals", "tax_haven_multiple"]
    assert titled_problem(lone) is None and TitledGame(lone).optional_rules == ("tax_haven_multiple",)
    odd = copy.deepcopy(lone)
    odd["settings"]["optional_rules"] = ["some_new_rule"]
    assert "some_new_rule" in titled_problem(odd)
    for count, ok in ((1, False), (2, True), (6, True), (7, False)):
        game = {**active(site_game, 0), "players": [{"id": 900 + i, "name": f"P{i}"} for i in range(count)]}
        assert (titled_problem(game) is None) == ok, count


def check_move(site_game, policy, count) -> dict:
    """``policy``'s move ``count`` actions into the fixture game: legal, in the site's format, and replayed by the
    follower once the site serves it back."""
    game = active(site_game, count)
    live = TitledGame(game)
    assert live.error is None and not live.finished
    view = ruby_view(live, game)
    users = [p["id"] for p in game["players"]]
    result = policy.move(live, SiteView.parse(view), range(1, 5))
    action = result["action"]
    assert not {"id", "user", "created_at"} & set(action)
    if action["entity_type"] == "player":
        assert action["entity"] in users  # a site user id, not the engine's 1001+
    assert result["temperature"] == 0.5 and result["actor"] and result["description"]
    stored = {
        **action,
        "id": (game["actions"][-1]["id"] if game["actions"] else 0) + 1,
        "user": view["entity"]["player"],
    }
    after = copy.deepcopy(game)
    after["actions"].append(stored)
    assert live.update(after) and live.error is None
    logged = dict(live.raw.raw_actions[-1])
    expected = dict(action)
    if action["entity_type"] == "player":
        expected["entity"] = live.base + live.player_mapping[action["entity"]]
    assert {k: v for k, v in logged.items() if k not in ("id", "user")} == expected
    return result


@pytest.mark.parametrize("count", [0, 3, 40, 150, 400, 700, 1000])
def test_the_bots_move_is_legal_and_the_site_game_feeds_it_back(site_game, policy, count):
    check_move(site_game, policy, count)


@pytest.mark.parametrize("count", [0, 150, 700])
def test_the_searched_bots_move_is_legal_and_the_site_game_feeds_it_back(site_game, searched_policy, count):
    result = check_move(site_game, searched_policy, count)
    assert result["kind"] in ("search", "priced", "forced")


def test_the_bot_stops_where_the_engines_disagree(site_game, policy):
    game = active(site_game, 400)
    live = TitledGame(game)
    view = ruby_view(live, game)
    seat = live.acting_seat()
    with pytest.raises(AutoplayError, match="doesn't play|don't play"):
        policy.move(live, SiteView.parse(view), [s for s in range(1, 5) if s != seat])
    # Another player decides on the site's side.
    other = next(p["id"] for p in game["players"] if p["id"] != view["entity"]["player"])
    wrong = dict(view, entity={"id": other, "type": "player", "player": other}, acting=[other])
    with pytest.raises(AutoplayError, match="engines disagree"):
        policy.move(live, SiteView.parse(wrong), range(1, 5))
    # Another corporation moves on the site's side (same president or not).
    for count in range(400, 700, 5):
        game = active(site_game, count)
        live = TitledGame(game)
        if live.acting() and live.acting()[0] == "corporation":
            break
    view = ruby_view(live, game)
    wrong = dict(view, entity={**view["entity"], "id": "LNWR" if live.acting()[1] != "LNWR" else "MR"})
    with pytest.raises(AutoplayError, match="engines disagree"):
        policy.move(live, SiteView.parse(wrong), range(1, 5))


def test_a_train_bought_from_another_players_corporation_stops_the_bot(site_game, policy):
    """The 1822 family's generator falls back to Ruby's full move set where the restricted one is empty; a train
    from another player's corporation is never posted."""
    for count in range(500, 1200, 10):
        live = TitledGame(active(site_game, count))
        if live.finished:
            break
        seat = live.acting_seat()
        for corp in live.raw.corporations:
            president = live.owner_seat(corp.sym)
            if president is None or president == seat or not corp.trains:
                continue
            train = str(corp.trains[0].id)
            assert live.raw.g1822_train_info(train)[1] == corp.sym
            wire = {"type": "buy_train", "entity": "X", "entity_type": "corporation", "train": train, "price": 1}
            with pytest.raises(AutoplayError, match="don't trade with other players"):
                policy._check_own_trade(live, wire, seat)
            policy._check_own_trade(live, wire, president)  # its president's own corporations trade freely
            return
    pytest.skip("no position with another player's train in this fixture's window")


def test_a_first_turn_l_named_l0_is_a_depot_purchase(site_game, policy):
    """A minor's first-turn L (FirstTurnHousekeeping) is offered as "L-0" whoever holds L-0 by then (Ruby's UI
    posts it so, and Ruby buys the depot's next train with it): a fixed-price move, so the guard lets it through
    even where L-0 is another player's minor's (dev game 1306 stopped there, 2026-11-29)."""
    from rl18xx.agent.alphazero.generic_play import title_play

    play = title_play("1822")
    for count in range(30, 400):
        live = TitledGame(active(site_game, count))
        if live.finished or live.acting() is None or live.acting()[0] != "corporation":
            continue
        seat = live.acting_seat()
        legal = play.legal(live.raw)
        for k, wire in enumerate(legal.wires):
            if wire.get("type") != "buy_train" or wire.get("train") != "L-0":
                continue
            _, owner = live.raw.g1822_train_info("L-0")
            president = live.owner_seat(owner) if owner not in ("", "depot") else None
            if president is None or president == seat:
                continue
            assert int(legal.price_range[k][0]) < 0  # fixed price: the depot's L
            policy._check_own_trade(live, wire, seat, ranged=False)
            with pytest.raises(AutoplayError, match="don't trade with other players"):
                policy._check_own_trade(live, wire, seat)  # the same train id as an open-price buy would stop
            return
    pytest.skip("no first-turn L offered while L-0 is another player's minor's in this fixture's window")


@pytest.fixture
def hub(tmp_path, policy):
    hub = BotHub(None, tmp_path / "bots.json", connectors={LOCAL: Idle, PUBLIC: Idle}, titled={"1822": policy})
    yield hub
    hub.stop()


def test_the_local_site_gets_the_1822_bots_move(hub, site_game):
    game = active(site_game, 400)
    live = TitledGame(game)
    view = ruby_view(live, game)
    bot = view["entity"]["player"]
    site = FakeLocal(game, bots=[bot], view=view)
    hub.settings[LOCAL].update(url=site.url)
    bots = LocalSite(hub, client=site)
    assert bots.tick() == 0.0
    [post] = site.posts
    assert post["user_id"] == bot and post["last_id"] == view["last_id"]
    assert hub.games[(LOCAL, game["id"])].last_move["actor"]
    assert hub.events[-1]["level"] == "move"
