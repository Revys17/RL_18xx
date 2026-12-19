"""1822CA bot seats (rl18xx.agent.advisor.titled): following a site 1822CA game in the Rust engine, the player counts
and rules the bots take, the bot's move as the site stores it, and the local site's connector playing it -- on the
replay harness's Ruby fixtures (tests/fixtures/1822CA) with a tiny untrained generic 1822CA checkpoint on CPU."""

import copy
import gzip
import json
from pathlib import Path

import pytest
import torch

from rl18xx.agent.advisor.autoplay import SiteView
from rl18xx.agent.advisor.bot_hub import LOCAL, PUBLIC, BotHub
from rl18xx.agent.advisor.site_bots import LocalSite
from rl18xx.agent.advisor.titled import TitledGame, TitledPolicy, titled_problem
from tests.title_replay_harness import replay_game

from .conftest import GENERIC_SMALL
from .test_site_bots import FakeLocal, Idle
from .test_titled_1822 import active, ruby_view

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "1822CA"
GAMES = {
    "3p": FIXTURES / "1822CA_game_end_stock_market.json",
    "4p": FIXTURES / "1822CA_game_end_bank.json",
    "5p": FIXTURES / "4.json",
}
SEVEN = FIXTURES / "2.json"  # 7 players: people only
# An 18xx.games 1822CA game (anonymized, 3 players) whose phase-7 run of GTP -- both small mail contracts, one train --
# pays $40 under Ruby's small mail contracts and $80 as the card is written (tests/test_g1822ca_small_mail.py).
SMALL_MAIL = FIXTURES.parent / "1822CA_games" / "small_mail_264484.json.gz"
RULE = "small_mail_one_per_train"


@pytest.fixture(scope="module", params=sorted(GAMES), ids=sorted(GAMES))
def site_game(request) -> dict:
    return json.loads(GAMES[request.param].read_text())


@pytest.fixture(scope="module")
def policy(tmp_path_factory) -> TitledPolicy:
    """A tiny untrained generic 1822CA checkpoint laid out as a policy-gradient run (learner_temperature 0.5)."""
    from rl18xx.agent.alphazero import model_generic as mg

    run = tmp_path_factory.mktemp("generic_1822ca_run")
    (run / "config.json").write_text(json.dumps({"learner_temperature": 0.5}))
    torch.manual_seed(7)
    model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.1)
    path = run / "learner" / "1.pth"
    mg.save_checkpoint(model, path, titles=["1822CA"])
    return TitledPolicy("1822CA", path, seed=0)


def test_following_a_game_replays_it_as_the_harness_does(site_game):
    live = TitledGame(site_game)
    report = replay_game(site_game)
    assert live.error is None and report.actions_applied == report.actions_total
    assert live.finished == report.finished  # (the 5-player fixture stops before the game's end)
    count = len(site_game["players"])
    assert live.base == 1000 and sorted(int(p.id) for p in live.raw.players) == list(range(1001, 1001 + count))
    names = {i + 1: p["name"] for i, p in enumerate(site_game["players"])}
    assert live.names == names
    result = live.raw.result()
    assert {names[live.seat_of(pid)]: int(v) for pid, v in result.items()} == report.result
    assert titled_problem(site_game) is None


def test_the_rules_and_player_counts_the_bots_take(site_game):
    assert TitledGame(active(site_game, 0)).optional_rules == ()
    odd = copy.deepcopy(active(site_game, 0))
    odd["settings"]["optional_rules"] = ["some_new_rule"]
    assert "some_new_rule" in titled_problem(odd) and "base rules" in titled_problem(odd)
    for count, ok in ((2, False), (3, True), (6, True), (7, False)):
        game = {**active(site_game, 0), "players": [{"id": 900 + i, "name": f"P{i}"} for i in range(count)]}
        assert (titled_problem(game) is None) == ok, count
    seven = json.loads(SEVEN.read_text())
    assert "3-6 players" in titled_problem(seven)


@pytest.mark.parametrize("count", [0, 3, 40, 150, 400, 700, 950])
def test_the_bots_move_is_legal_and_the_site_game_feeds_it_back(site_game, policy, count):
    game = active(site_game, count)
    live = TitledGame(game)
    assert live.error is None and not live.finished
    seats = range(1, len(game["players"]) + 1)
    view = ruby_view(live, game)
    users = [p["id"] for p in game["players"]]
    result = policy.move(live, SiteView.parse(view), seats)
    action = result["action"]
    assert not {"id", "user", "created_at"} & set(action)
    if action["entity_type"] == "player":
        assert action["entity"] in users  # a site user id, not the engine's 1001+
    assert result["temperature"] == 0.5 and result["actor"] and result["description"]
    assert "£" not in result["description"]  # dollars, unlike 1822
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


@pytest.fixture
def hub(tmp_path, policy):
    hub = BotHub(None, tmp_path / "bots.json", connectors={LOCAL: Idle, PUBLIC: Idle}, titled={"1822CA": policy})
    yield hub
    hub.stop()


def test_the_local_site_gets_the_1822ca_bots_move(hub):
    game = active(json.loads(GAMES["4p"].read_text()), 400)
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


@pytest.fixture(scope="module")
def flagged() -> dict:
    """The small-mail game as the site holds a game begun before the ruling of 2026-12-19: flagged with the engine's
    ``small_mail_one_per_train`` (Ruby's small mail contracts) in ``settings.optional_rules``."""
    game = json.loads(gzip.decompress(SMALL_MAIL.read_bytes()))
    game["settings"] = dict(game.get("settings") or {}, optional_rules=[RULE])
    return game


def test_a_flagged_game_is_followed_with_rubys_small_mail_contracts(flagged):
    assert titled_problem(flagged) is None
    live = TitledGame(flagged)
    assert live.optional_rules == (RULE,) and list(live.raw.optional_rules) == [RULE]
    captured = {}
    report = replay_game(flagged, on_action=lambda rust, i, a: captured.setdefault("g", rust))
    assert live.error is None and live.finished and report.finished
    names = {i + 1: p["name"] for i, p in enumerate(flagged["players"])}
    assert {names[live.seat_of(pid)]: int(v) for pid, v in live.raw.result().items()} == report.result
    cash = lambda raw: {c.id: c.cash for c in raw.corporations}  # noqa: E731
    assert cash(live.raw) == cash(captured["g"])  # Ruby's treasuries
    unflagged = copy.deepcopy(flagged)
    unflagged["settings"]["optional_rules"] = []
    printed = TitledGame(unflagged)  # a game begun after the ruling: the card as written
    assert printed.optional_rules == () and printed.error is None
    assert cash(printed.raw) != cash(live.raw)
    # the rule is 1822CA's alone: an 1822 game naming it is not one the bots take
    assert "isn't supported" in titled_problem({**flagged, "title": "1822"})


@pytest.mark.parametrize("count", [600, 900])
def test_the_bots_play_a_flagged_game(flagged, policy, count):
    game = active(flagged, count)
    live = TitledGame(game)
    assert live.error is None and not live.finished and live.optional_rules == (RULE,)
    view = ruby_view(live, game)
    result = policy.move(live, SiteView.parse(view), range(1, len(game["players"]) + 1))
    action = result["action"]
    stored = {**action, "id": game["actions"][-1]["id"] + 1, "user": view["entity"]["player"]}
    after = copy.deepcopy(game)
    after["actions"].append(stored)
    assert live.update(after) and live.error is None and live.optional_rules == (RULE,)
