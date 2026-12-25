"""1822PNW bot seats (rl18xx.agent.advisor.titled): following a site 1822PNW game in the Rust engine, the player counts
and rules the bots take, the bot's move as the site stores it -- in every kind of round: PNW has a Merger Round, coal
companies, ports and regionals -- and the local site's connector playing it, on the replay harness's Ruby fixtures
(tests/fixtures/1822PNW) with a tiny untrained generic 1822PNW checkpoint on CPU."""

import copy
import json
from pathlib import Path

import pytest

from rl18xx.agent.advisor.autoplay import SiteView
from rl18xx.agent.advisor.bot_hub import LOCAL, PUBLIC, BotHub
from rl18xx.agent.advisor.site_bots import LocalSite
from rl18xx.agent.advisor.titled import TitledGame, TitledPolicy, titled_problem
from tests.title_replay_harness import replay_game

from .conftest import GENERIC_SMALL, stable_init
from .test_site_bots import FakeLocal, Idle
from .test_titled_1822 import active, ruby_view

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "1822PNW"
GAMES = {path.stem: path for path in sorted(FIXTURES.glob("*.json"))}


def load(name) -> dict:
    return json.loads(GAMES[name].read_text())


#: The fixtures the bots would sit at: base rules, 3-5 players.
BASE = [
    n for n in GAMES if not (load(n).get("settings") or {}).get("optional_rules") and 3 <= len(load(n)["players"]) <= 5
]


@pytest.fixture(scope="module")
def policy(tmp_path_factory) -> TitledPolicy:
    from rl18xx.agent.alphazero import model_generic as mg

    run = tmp_path_factory.mktemp("generic_1822pnw_run")
    (run / "config.json").write_text(json.dumps({"learner_temperature": 0.5}))
    model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
    stable_init(model, 7)
    path = run / "learner" / "1.pth"
    mg.save_checkpoint(model, path, titles=["1822PNW"])
    return TitledPolicy("1822PNW", path, seed=0)


def test_there_are_base_rule_fixtures():
    assert len(BASE) >= 8


@pytest.mark.parametrize("name", BASE)
def test_following_a_game_replays_it_as_the_harness_does(name):
    game = load(name)
    live, report = TitledGame(game), replay_game(game)
    assert live.error is None and report.actions_applied == report.actions_total and live.base == 1000
    assert live.finished == report.finished
    if live.finished:
        assert {live.names[live.seat_of(p)]: int(v) for p, v in live.raw.result().items()} == report.result


def test_the_rules_and_player_counts_the_bots_take():
    game = active(load(BASE[0]), 0)
    for rule in ("starting_packet", "remove_two_ls", "remove_three_ls"):
        ruled = {**game, "settings": {**(game.get("settings") or {}), "optional_rules": [rule]}}
        assert rule in titled_problem(ruled) and "base rules" in titled_problem(ruled)
    for count, ok in ((2, False), (3, True), (5, True), (6, False)):
        players = {**game, "players": [{"id": 900 + i, "name": f"P{i}"} for i in range(count)]}
        assert (titled_problem(players) is None) == ok, count


@pytest.mark.parametrize("name", BASE)
def test_the_bots_move_is_legal_and_the_site_game_feeds_it_back(policy, name):
    full = load(name)
    users = [p["id"] for p in full["players"]]
    total = len(full["actions"])
    moved = 0
    for count in sorted({0, total - 1} | set(range(7, total, max(total // 8, 1)))):
        game = active(full, count)
        live = TitledGame(game)
        assert live.error is None
        if live.finished:
            continue
        view = ruby_view(live, game)
        result = policy.move(live, SiteView.parse(view), range(1, len(users) + 1))
        action = result["action"]
        assert not {"id", "user", "created_at"} & set(action) and result["user"] in users
        if action["entity_type"] == "player":
            assert action["entity"] in users  # a site user id, not the engine's 1001+
        after = copy.deepcopy(game)
        after["actions"].append({**action, "id": view["last_id"] + 1, "user": result["user"]})
        assert live.update(after) and live.error is None, (count, action, live.error)
        moved += 1
    assert moved


def test_the_local_site_gets_the_1822pnw_bots_move(tmp_path, policy):
    hub = BotHub(None, tmp_path / "bots.json", connectors={LOCAL: Idle, PUBLIC: Idle}, titled={"1822PNW": policy})
    game = active(load("1822PNW_game_end_bank"), 200)
    view = ruby_view(TitledGame(game), game)
    bot = view["entity"]["player"]
    site = FakeLocal(game, bots=[bot], view=view)
    hub.settings[LOCAL].update(url=site.url)
    assert LocalSite(hub, client=site).tick() == 0.0
    assert [post["user_id"] for post in site.posts] == [bot]
    hub.stop()
