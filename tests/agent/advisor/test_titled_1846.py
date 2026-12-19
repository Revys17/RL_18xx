"""1846 bot seats (rl18xx.agent.advisor.titled): following a site 1846 game in the Rust engine, the rules and player
counts the bots take, the bot's move as the site stores it at many points (the blind draft, stock and operating
rounds, a receivership corporation's discard the site offers every player), the stops (the engines disagree, a
cross-player deal), and the local site's connector posting it -- with a tiny untrained generic 1846 checkpoint on
CPU, and the real policy (gpg1846 u1000) where its file is on this machine.

The games: ``tests/fixtures/1846_bots`` were made through the site's own engine (rl18xx-next's ``site_engine
move``, as its server stores a move: ids, users, times, auto actions -- the receivership's automatic run among
them) under the base rules, i.e. the printed issue timing the bots trained on (``scripts/make_1846_bot_fixtures.py``):
``site_{3,4,5}p.json`` the bots of gpg1846 u1000 on every seat from the empty game to its end, every move accepted
and both engines agreeing on who acts throughout; ``receivership_discard_5p.json`` a walk of the generator steered to
a corporation in receivership that must discard (two players left, the site offering the move to both). Ruby's
base-rule fixtures (tests/fixtures/1846, played under Ruby's issue timing, which the engine replays as recorded)
are followed too. :func:`site_view` builds the site's bot view from our engine; it equals ``site_engine view``'s
entity, step and acting players at every position of these games (checked when they were made)."""

import copy
import json
from pathlib import Path

import pytest
import torch

from rl18xx.agent.advisor.autoplay import AutoplayError, SiteView
from rl18xx.agent.advisor.bot_hub import LOCAL, PUBLIC, BotHub
from rl18xx.agent.advisor.site_bots import LocalSite
from rl18xx.agent.advisor.titled import NotTheBots, TitledGame, TitledPolicy, titled_problem
from tests.title_replay_harness import replay_game

from .conftest import GENERIC_SMALL, stable_init, truncated
from .test_site_bots import FakeLocal, Idle

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
SITE = FIXTURES / "1846_bots"
GAMES = {
    "site3p": SITE / "site_3p.json",
    "site4p": SITE / "site_4p.json",
    "site5p": SITE / "site_5p.json",
    "ruby5p": FIXTURES / "1846" / "1846_game_end_reason_all_closed.json",  # base rules, finished
    "ruby3p": FIXTURES / "1846" / "1846_game_end_reason_dnf.json",
}
RECEIVERSHIP = SITE / "receivership_discard_5p.json"
#: ``site_engine view`` at the receivership fixture's end (its trains and depot left out)
RECEIVERSHIP_VIEW = {
    "acting": [202, 201],
    "actions": ["discard_train"],
    "entity": {"id": "PRR", "player": None, "type": "corporation"},
    "error": None,
    "finished": False,
    "step": "DiscardTrain",
}
FIRST_ED = FIXTURES / "1846" / "10264.json"  # 5 players, first_ed
REAL = Path.home() / "longrun" / "work" / "bots" / "gpg1846_20261217" / "learner" / "1000.pth"


def load(name) -> dict:
    return json.loads((GAMES[name] if name in GAMES else name).read_text())


@pytest.fixture(scope="module", params=sorted(GAMES), ids=sorted(GAMES))
def site_game(request) -> dict:
    return load(request.param)


def tiny_checkpoint(directory: Path, seed: int = 9) -> Path:
    """A tiny untrained generic 1846 checkpoint laid out as a policy-gradient run (learner_temperature 0.5)."""
    from rl18xx.agent.alphazero import model_generic as mg

    (directory / "config.json").write_text(json.dumps({"learner_temperature": 0.5}))
    model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
    stable_init(model, seed)
    path = directory / "learner" / "1.pth"
    mg.save_checkpoint(model, path, titles=["1846"])
    return path


@pytest.fixture(scope="module")
def policy(tmp_path_factory) -> TitledPolicy:
    return TitledPolicy("1846", tiny_checkpoint(tmp_path_factory.mktemp("generic_1846_run")), seed=0)


@pytest.fixture(scope="module")
def real_policy() -> TitledPolicy:
    if not REAL.is_file():
        pytest.skip(f"the real 1846 policy is not on this machine ({REAL})")
    return TitledPolicy("1846", REAL, seed=0)


def active(game: dict, count: int) -> dict:
    return {**truncated(game, count), "status": "active"}


def site_view(live: TitledGame, game: dict, **overrides) -> dict:
    """The site's bot view (rl18xx-next ``routes/bot.rb``; engine-rs's site layer ``g1846::bot_view``) where it
    agrees with ours on who moves: a minor (MS, BIG4: Ruby's ``Engine::Minor``) is an "other" entity, and a
    corporation in receivership has no player behind it and is offered to every player not bankrupt, in the current
    order (Ruby's ``active_players``)."""
    kind, entity = live.acting()
    if live.receivership():
        player = None
        acting = [live.user_id(live.seat_of(p.id)) for p in live.raw.players if not p.bankrupt]
    else:
        player = live.user_id(live.acting_seat())
        acting = [player]
    view = {
        "last_id": game["actions"][-1]["id"] if game["actions"] else 0,
        "finished": False,
        "error": None,
        "entity": {
            "id": player if kind == "player" else entity,
            "type": "other" if entity in ("MS", "BIG4") else kind,
            "player": player,
        },
        "step": live.step(),
        "actions": ["pass"],
        "acting": acting,
    }
    view.update(overrides)
    return view


def check_move(game: dict, policy: TitledPolicy, seats=None) -> dict:
    """``policy``'s move at the end of ``game`` (a site game): legal, in the site's format, posted by the deciding
    seat's user, and replayed by the follower once the site serves it back."""
    live = TitledGame(game)
    assert live.error is None and not live.finished
    view = site_view(live, game)
    users = [p["id"] for p in game["players"]]
    seats = range(1, len(users) + 1) if seats is None else seats
    result = policy.move(live, SiteView.parse(view), seats)
    action = result["action"]
    assert not {"id", "user", "created_at"} & set(action)
    if action["entity_type"] == "player":
        assert action["entity"] in users and action["entity"] == result["user"]  # a site user id
    assert result["user"] in view["acting"] and result["user"] == live.user_id(live.acting_seat())
    assert result["actor"] and result["description"] and "£" not in result["description"]
    stored = {**action, "id": view["last_id"] + 1, "user": result["user"]}
    after = copy.deepcopy(game)
    after["actions"].append(stored)
    assert live.update(after) and live.error is None
    logged = dict(live.raw.raw_actions[-1])
    expected = dict(action)
    if action["entity_type"] == "player":
        expected["entity"] = live.base + live.player_mapping[action["entity"]]
    assert {k: v for k, v in logged.items() if k not in ("id", "user")} == expected
    return result


# ------------------------------------------------------------------------------------------------ following
def test_following_a_game_replays_it_as_the_harness_does(site_game):
    live = TitledGame(site_game)
    report = replay_game(site_game)
    assert live.error is None and report.actions_applied == report.actions_total
    assert live.finished == report.finished
    count = len(site_game["players"])
    # 1846's seats are the 1830 convention's 1..N (its TitleSpec's first_player_id 1); the engine reorders them
    assert live.base == 0 and sorted(int(p.id) for p in live.raw.players) == list(range(1, count + 1))
    names = {i + 1: p["name"] for i, p in enumerate(site_game["players"])}
    assert live.names == names
    result = live.raw.result()
    assert {names[live.seat_of(pid)]: int(v) for pid, v in result.items()} == report.result
    assert titled_problem(site_game) is None


def test_updates_replay_only_new_actions_and_an_undo_replays_the_game():
    game = load("site4p")
    live = TitledGame(active(game, 100))
    raw = live.raw
    assert live.update(active(game, 140)) and live.raw is raw and len(raw.raw_actions) == 140
    assert not live.update(active(game, 140))
    undone = active(game, 140)
    undone["actions"].append({"type": "undo", "entity": 201, "entity_type": "player", "id": 141, "user": 201})
    assert live.update(undone) and live.raw is not raw and len(live.raw.raw_actions) == 139


def test_the_rules_and_player_counts_the_bots_take():
    game = active(load("site4p"), 0)
    assert TitledGame(game).optional_rules == ()
    for rule, words in (
        ("first_ed", "1st Edition Private Companies"),
        ("second_ed_co", "Guarantee 2E and C&O"),
        ("issue_until_dividends", "rules 6.2"),
    ):
        ruled = copy.deepcopy(game)
        ruled["settings"]["optional_rules"] = [rule]
        problem = titled_problem(ruled)
        assert problem and rule in problem and words in problem, problem
    odd = copy.deepcopy(game)
    odd["settings"]["optional_rules"] = ["some_new_rule"]
    assert "some_new_rule" in titled_problem(odd) and "base rules" in titled_problem(odd)
    for count, ok in ((2, False), (3, True), (4, True), (5, True), (6, False)):
        players = {**game, "players": [{"id": 900 + i, "name": f"P{i}"} for i in range(count)]}
        assert (titled_problem(players) is None) == ok, count
    assert "3-5 players" in titled_problem({**game, "players": game["players"] * 2})
    assert "first_ed" in titled_problem(json.loads(FIRST_ED.read_text()))


def test_the_1846_bots_play_policy_only(tmp_path):
    from rl18xx.agent.advisor.app import parse_title_search, titled_analysis_systems

    path = tiny_checkpoint(tmp_path)
    _, spec = parse_title_search(f"1846=generic:{path}#score@16", str(path))
    with pytest.raises(ValueError, match="policy-only"):
        TitledPolicy("1846", path, search=spec)
    # ... and get no analysis: the service refuses their games as a title it doesn't analyse
    assert titled_analysis_systems({"1846": (str(path), None, None)}, "cpu") == {}


# ------------------------------------------------------------------------------------------------ the move
@pytest.mark.parametrize("count", [0, 3, 10, 15, 28, 30, 39, 60, 100, 150, 200, 250, 300, 330])
def test_the_bots_move_is_legal_and_the_site_game_feeds_it_back(policy, count):
    game = active(load("site4p"), count)
    result = check_move(game, policy)
    if count < 11:  # the blind draft: the pick stays hidden in the bots' log, as in the site's
        assert result["action"]["type"] == "bid" and result["action"]["company"]
        assert result["description"] == "draft: chooses a company"
        assert result["action"]["company"] not in result["description"]


@pytest.mark.parametrize("name,counts", [("site3p", [0, 8, 50, 160, 300]), ("site5p", [0, 13, 36, 120, 400])])
def test_the_bots_move_at_other_counts(policy, name, counts):
    for count in counts:
        check_move(active(load(name), count), policy)


@pytest.mark.parametrize("count", [0, 40, 200, 450])
def test_the_bots_move_in_a_ruby_game(policy, count):
    """Ruby's base-rule fixture (its recorded late issues replayed as Ruby took them; the bots play rule 6.2)."""
    check_move(active(load("ruby5p"), count), policy)


def test_a_minors_turn_is_an_other_entity_on_the_site(policy):
    game = active(load("site4p"), 30)
    live = TitledGame(game)
    assert live.acting()[0] == "corporation" and live.acting()[1] in ("MS", "BIG4")
    view = site_view(live, game)
    assert view["entity"]["type"] == "other" and SiteView.parse(view).entity_type == "other"
    result = check_move(game, policy)
    assert result["action"]["entity_type"] == "minor"


# ------------------------------------------------------------------------------------------- receivership
@pytest.fixture(scope="module")
def receivership() -> dict:
    return json.loads(RECEIVERSHIP.read_text())


def test_a_receivership_discard_is_offered_to_every_player_and_the_rl_mover_decides(receivership, policy):
    live = TitledGame(receivership)
    assert live.error is None and live.receivership() and live.step() == "DiscardTrain"
    assert live.acting() == ("corporation", "PRR") and live.raw.g1846_acting_player() is None
    # the RL rule: the first player not bankrupt in the current order (the engine reorders its players)
    first = next(p.id for p in live.raw.players if not p.bankrupt)
    assert live.acting_seat() == live.seat_of(first) == 2
    view = site_view(live, receivership)
    assert {k: view[k] for k in ("entity", "step", "acting")} == {
        k: RECEIVERSHIP_VIEW[k] for k in ("entity", "step", "acting")
    }
    # the seat posts it; not the view's (absent) player, nor another bot the site offers it to
    result = check_move(receivership, policy)
    assert result["action"]["type"] == "discard_train" and result["user"] == 202
    assert "in receivership" in result["actor"]
    result = check_move(receivership, policy, seats=[1, 2])
    assert result["user"] == 202


def test_a_receivership_discard_of_a_humans_seat_is_left_to_them(receivership, policy):
    live = TitledGame(receivership)
    view = SiteView.parse({**RECEIVERSHIP_VIEW, "last_id": receivership["actions"][-1]["id"]})
    with pytest.raises(NotTheBots, match="Player 2's"):
        policy.move(live, view, [1, 3, 4, 5])
    # where the site doesn't offer it to our deciding seat, the engines disagree
    with pytest.raises(AutoplayError, match="engines disagree") as stop:
        policy.move(live, SiteView.parse({**RECEIVERSHIP_VIEW, "acting": [201]}), [1, 2])
    assert not isinstance(stop.value, NotTheBots)
    with pytest.raises(AutoplayError, match="engines disagree"):
        policy.move(
            live, SiteView.parse({**RECEIVERSHIP_VIEW, "entity": {**RECEIVERSHIP_VIEW["entity"], "id": "NYC"}}), [2]
        )


# ------------------------------------------------------------------------------------------------- the stops
def test_the_bot_stops_where_the_engines_disagree(policy):
    game = active(load("site4p"), 150)
    live = TitledGame(game)
    view = site_view(live, game)
    seat = live.acting_seat()
    with pytest.raises(AutoplayError, match="don't play"):
        policy.move(live, SiteView.parse(view), [s for s in range(1, 5) if s != seat])
    other = next(p["id"] for p in game["players"] if p["id"] != view["entity"]["player"])
    wrong = dict(view, entity={"id": other, "type": "player", "player": other}, acting=[other])
    with pytest.raises(AutoplayError, match="engines disagree"):
        policy.move(live, SiteView.parse(wrong), range(1, 5))
    for count in range(150, 300, 3):
        game = active(load("site4p"), count)
        live = TitledGame(game)
        if live.acting()[0] == "corporation" and live.acting()[1] not in ("MS", "BIG4"):
            break
    view = site_view(live, game)
    other_corp = "PRR" if live.acting()[1] != "PRR" else "NYC"
    with pytest.raises(AutoplayError, match="engines disagree"):
        policy.move(live, SiteView.parse(dict(view, entity={**view["entity"], "id": other_corp})), range(1, 5))


def test_a_purchase_from_another_player_stops_the_bot(policy):
    """1846's generator falls back to Ruby's set where the restricted one has no move in an operating round (a train
    of another player's corporation, another player's private or minor); the site's menus never offer those, and
    the bots don't trade with other players."""
    for count in range(60, 341, 10):
        live = TitledGame(active(load("site4p"), count))
        snapshot = json.loads(live.raw.g1846_snapshot())
        seat = live.acting_seat()
        held = [
            (sym, c["tr"][0], live.owner_seat(sym))
            for sym, c in snapshot["corps"].items()
            if c.get("tr") and live.owner_seat(sym) not in (None, seat)
        ]
        if held:
            break
    sym, train, president = held[0]
    wire = {"type": "buy_train", "entity": "X", "entity_type": "corporation", "train": train, "price": 1}
    assert live.g1846_seller(wire) == (sym, president)
    with pytest.raises(AutoplayError, match="don't trade with other players"):
        policy._check_own_trade(live, wire, seat)
    policy._check_own_trade(live, wire, president)  # its president's own corporations trade freely
    depot = {**wire, "train": snapshot["depot"][-1]}
    assert live.g1846_seller(depot) is None
    policy._check_own_trade(live, depot, seat)
    # a private (or minor) another player owns
    for count in range(20, 341, 5):
        live = TitledGame(active(load("site4p"), count))
        snapshot = json.loads(live.raw.g1846_snapshot())
        owned = [c for c in snapshot["companies"] if str(c.get("owner") or "").startswith("player:")]
        if owned:
            break
    owner = live.seat_of(owned[0]["owner"].partition(":")[2])
    buy = {"type": "buy_company", "entity": "X", "entity_type": "corporation", "company": owned[0]["sym"], "price": 1}
    assert live.g1846_seller(buy)[1] == owner
    stranger = next(s for s in range(1, 5) if s != owner)
    with pytest.raises(AutoplayError, match="don't trade with other players"):
        policy._check_own_trade(live, buy, stranger)
    policy._check_own_trade(live, buy, owner)


# ------------------------------------------------------------------------------------------- the connector
@pytest.fixture
def hub(tmp_path, policy):
    hub = BotHub(None, tmp_path / "bots.json", connectors={LOCAL: Idle, PUBLIC: Idle}, titled={"1846": policy})
    yield hub
    hub.stop()


def test_the_local_site_gets_the_1846_bots_move(hub):
    game = active(load("site4p"), 150)
    live = TitledGame(game)
    view = site_view(live, game)
    bot = view["entity"]["player"]
    site = FakeLocal(game, bots=[bot], view=view)
    hub.settings[LOCAL].update(url=site.url)
    assert LocalSite(hub, client=site).tick() == 0.0
    [post] = site.posts
    assert post["user_id"] == bot and post["last_id"] == view["last_id"]
    assert hub.games[(LOCAL, game["id"])].last_move["actor"] and hub.events[-1]["level"] == "move"


def test_the_local_site_gets_a_draft_pick_without_its_company_in_the_log(hub):
    game = active(load("site4p"), 2)
    live = TitledGame(game)
    view = site_view(live, game)
    site = FakeLocal(game, bots=[view["entity"]["player"]], view=view)
    hub.settings[LOCAL].update(url=site.url)
    assert LocalSite(hub, client=site).tick() == 0.0
    [post] = site.posts
    assert post["action"]["type"] == "bid" and post["action"]["company"]
    assert post["action"]["company"] not in hub.events[-1]["message"]


@pytest.mark.parametrize("bots,poster", [([201, 202], 202), ([202], 202), ([201], None), ([203], None)])
def test_the_local_site_posts_a_receivership_discard_as_the_deciding_bot(hub, receivership, bots, poster):
    """The site lists every player not bankrupt as acting (the view's entity has no player): the bots post only for
    the RL rule's player (Player 2, user 202), as that player; another seat's bot leaves it alone, unstuck."""
    view = {**RECEIVERSHIP_VIEW, "last_id": receivership["actions"][-1]["id"]}
    site = FakeLocal(receivership, bots=bots, view=view)
    hub.settings[LOCAL].update(url=site.url)
    bots_on_site = LocalSite(hub, client=site)
    bots_on_site.tick()
    state = hub.games[(LOCAL, receivership["id"])]
    if poster is None:
        assert site.posts == [] and state.stuck is None
        if 201 in bots:  # (the site's list names the bot; the move is Player 2's, a human's here)
            assert state.bot_turn and state.waiting_on == "Player 2 (PRR in receivership)"
            assert not any(event["level"] == "error" for event in hub.events)
    else:
        [post] = site.posts
        assert post["user_id"] == poster and post["action"]["type"] == "discard_train"
        assert post["action"]["entity"] == "PRR" and state.stuck is None


# ------------------------------------------------------------------------------------- the real policy (u1000)
@pytest.mark.parametrize(
    "name,count",
    [("site4p", 0), ("site4p", 6), ("site4p", 20), ("site4p", 30), ("site4p", 150), ("site5p", 300), ("ruby3p", 40)],
)
def test_the_real_policy_plays_legal_moves(real_policy, name, count):
    result = check_move(active(load(name), count), real_policy)
    assert result["temperature"] == 0.5 and 0.0 < result["share"] <= 1.0


def test_the_real_policy_decides_the_receivership_discard(real_policy, receivership):
    result = check_move(receivership, real_policy)
    assert result["action"]["type"] == "discard_train" and result["user"] == 202 and result["num_legal"] == 2
