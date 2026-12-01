"""The whole-game analysis (rl18xx.agent.advisor.analysis): the site's action ids of every position,
checked against the site's own Ruby engine, and the analysis's output with untrained CPU models.

The Ruby digests (tests/fixtures/advisor/analysis_ruby_digests.json) are the state the site's engine
shows at ``?action=N`` for every N the analysis names (``scripts/check_analysis_positions.py
--write-digests``, which replays the games through the site's engine in docker): the site's game page
at ``?action=before_action_id`` must show the analysis's position.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rl18xx.agent.advisor import analysis as A
from rl18xx.agent.advisor.advisor import Advisor, SearchJob
from rl18xx.agent.advisor.analysis import (
    Analyser,
    BadGame,
    SiteGame,
    Walker,
    filter_with_sources,
    ruby_kept_ids,
)
from rl18xx.agent.advisor.live_game import UnsupportedGame
from rl18xx.agent.alphazero.pretraining import filter_actions

from .conftest import assert_rank_matches_best

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
GAMES = {
    # 18xx.games export (4p): 19 programmed actions, undos, a redo, ended with "end game"; result by name.
    "analysis_human_endgame.json": FIXTURES / "advisor" / "analysis_human_endgame.json",
    # The local site (6p): programmed passes, undos; site user ids are not the seats.
    "analysis_local_6p.json": FIXTURES / "advisor" / "analysis_local_6p.json",
    # 18xx.games exports: a consent `log` and undos (3p), many undos (4p), 13 programmed actions (2p).
    "consent_log_undo.json": FIXTURES / "1830" / "consent_log_undo.json",
    "multiple_brown_from_ipo.json": FIXTURES / "1830" / "multiple_brown_from_ipo.json",
    "router_two_d_trains.json": FIXTURES / "1830" / "router_two_d_trains.json",
}
DIGESTS = json.loads((FIXTURES / "advisor" / "analysis_ruby_digests.json").read_text())


def load(name: str) -> dict:
    return json.loads(GAMES[name].read_text())


def digest(state) -> str:
    from scripts.check_analysis_positions import state_digest
    from scripts.ruby_replay_check import rust_snap

    return state_digest(rust_snap(state._game, 0))


def positions_of(sg: SiteGame, final: bool = False):
    """``(entry k, before_action_id, action_id, auto_index, our state digest, programmed)`` of every position,
    labelled as the analysis labels them (:func:`analysis.label_cursors`), and, with ``final``, the final
    state's digest."""
    walker = Walker(sg)
    rows = []
    for visit in walker.visits(capture=digest):
        if visit.applied:
            rows.append(
                {
                    "k": visit.k,
                    "before_action_id": sg.before_action_id(visit.k),
                    "action_id": sg.action_id(visit.k),
                    "auto_index": sg.auto_index(visit.k),
                    "digest": visit.state,
                }
            )
    assert walker.stopped is None
    for r in rows:
        r.setdefault("programmed", r["auto_index"] is not None)
    A.label_cursors(rows)
    out = [
        (r["k"], r["before_action_id"], r["action_id"], r["auto_index"], r["digest"], bool(r.get("programmed")))
        for r in rows
    ]
    return (out, digest(walker.game)) if final else out


# ------------------------------------------------------------------ site action ids
@pytest.mark.parametrize("name", sorted(GAMES))
def test_the_filtered_list_is_the_importers_and_each_entry_knows_its_site_action(name):
    game = load(name)
    filtered, sources = filter_with_sources(game["actions"])
    assert filtered == filter_actions(game["actions"])
    by_id = {a["id"]: a for a in game["actions"]}
    ids = [s[0] for s in sources]
    assert ids == sorted(ids), "entries follow the site's order"
    for entry, (site_id, auto) in zip(filtered, sources):
        site = by_id[site_id]
        if auto is None:
            assert entry["type"] == site["type"]
        else:
            assert entry["type"] == site["auto_actions"][auto]["type"]
    kept = set(ruby_kept_ids(game["actions"]))
    assert set(ids) <= kept, "no entry comes from an undone action"


@pytest.mark.parametrize("name", sorted(GAMES))
def test_the_site_shows_each_position_just_before_its_move(name):
    """Our engine's state at every position the site can show equals the Ruby engine's just before the
    position's own move, at ``?action=<the latest kept action before it>`` (digests recorded from the site's
    engine). The analysis labels it from the move before it on (``label_cursors``): the kept actions in
    between are ones our engine doesn't play."""
    sg = SiteGame(load(name))
    ruby = DIGESTS[name]
    rows, final = positions_of(sg, final=True)
    checked = set()
    for k, label, action_id, auto, ours, _ in rows:
        before = sg.before_action_id(k)
        if auto is not None or before == 0:
            continue
        assert label <= before
        assert ours == ruby[str(before)], f"entry {k}: ?action={before} shows another position"
        checked.add(str(before))
    if name == "analysis_human_endgame.json":
        # Ended with "end game", which the engines don't play: the site's final position is over, ours
        # not (the analysis takes the result from the site); not in the digests.
        assert str(sg.last_action_id) not in ruby
    else:
        assert final == ruby[str(sg.last_action_id)]
        checked.add(str(sg.last_action_id))
    assert checked == set(ruby) and len(checked) > 40


@pytest.mark.parametrize("name", sorted(GAMES))
def test_position_ids_follow_the_rules(name):
    sg = SiteGame(load(name))
    rows = positions_of(sg)
    kept = ruby_kept_ids(sg.game["actions"])
    assert rows[0][1] == 0, "the first position is the start"
    previous_action = 0
    for k, before, action_id, auto, _, programmed in rows:
        assert action_id in kept
        if not programmed:
            # Shown from the move before it on: the kept actions in between are ones our engine doesn't play
            # (the first programmed move of a program_* action included: that action has no move of ours).
            assert before == previous_action
            assert before < action_id
        else:
            # Inside a programmed action: after its site action, which played it.
            assert before == action_id
            assert sg.game["actions"][[a["id"] for a in sg.game["actions"]].index(action_id)]["auto_actions"][auto]
        previous_action = action_id
    assert sg.last_action_id == kept[-1]


@pytest.mark.parametrize("name", sorted(GAMES))
def test_every_cursor_shows_the_position_after_its_move(name):
    """The review's "one move behind" (round 3): at ?action=N the panel showed the position before N's own
    move when the next kept action was one our engine doesn't play. At every kept N, the position shown
    (the last one outside a programmed action with before_action_id <= N) is played from after N."""
    sg = SiteGame(load(name))
    rows = [r for r in positions_of(sg) if not r[5]]
    for n in ruby_kept_ids(sg.game["actions"]):
        shown = [r for r in rows if r[1] <= n]
        if shown and shown[-1] is not rows[-1]:
            assert shown[-1][2] > n, f"?action={n} shows the position of action {shown[-1][2]}"


def test_label_cursors():
    positions = [
        {"before_action_id": 0, "action_id": 3},
        {"before_action_id": 5, "action_id": 6},  # 4 and 5: passes our engine skips
        {"before_action_id": 6, "action_id": 6, "auto_index": 0, "programmed": True},
        {"before_action_id": 6, "action_id": 8},
        {"before_action_id": 9, "action_id": None},  # 9: end_game
    ]
    A.label_cursors(positions)
    assert [p["before_action_id"] for p in positions] == [0, 3, 6, 6, 8]
    assert positions[2]["programmed"]
    # a program_* action (11) whose own move our engine doesn't have: its first programmed move is shown at
    # the cursor before it; a second one is inside it
    positions = [
        {"before_action_id": 0, "action_id": 10},
        {"before_action_id": 11, "action_id": 11, "auto_index": 0, "programmed": True},
        {"before_action_id": 11, "action_id": 11, "auto_index": 1, "programmed": True},
        {"before_action_id": 11, "action_id": 12},
    ]
    A.label_cursors(positions)
    assert [p["before_action_id"] for p in positions] == [0, 10, 11, 11]
    assert [bool(p.get("programmed")) for p in positions] == [False, False, True, False]


def test_programmed_actions_are_positions_inside_their_site_action():
    sg = SiteGame(load("analysis_human_endgame.json"))
    rows = positions_of(sg)
    autos = [r for r in rows if r[3] is not None]
    assert len(autos) >= 10
    # (a site action with a move of its own: a program_* action has none in our engine)
    k, before, action_id, auto, _, _ = next(a for a in autos if any(r[2] == a[2] and r[3] is None for r in rows))
    # The site action's own move comes first, then its programmed actions, then the next site action
    # (shown at ?action=<that site action>, after all of them).
    at = [r for r in rows if r[2] == action_id]
    assert at[0][3] is None and [r[3] for r in at[1:]] == list(range(len(at) - 1))
    after = rows[rows.index(at[-1]) + 1]
    assert after[1] == action_id and after[3] is None


def test_the_cursor_rule_finds_the_shown_position():
    """At cursor N the site shows the last position with before_action_id <= N."""
    sg = SiteGame(load("analysis_human_endgame.json"))
    rows = positions_of(sg)
    ruby = DIGESTS["analysis_human_endgame.json"]
    for n in sorted(int(i) for i in ruby):
        shown = [r for r in rows if r[1] <= n][-1]
        assert shown[4] == ruby[str(n)] or n == sg.last_action_id


def test_ruby_kept_ids_undo_redo_and_messages():
    actions = [
        {"id": 1, "type": "bid"},
        {"id": 2, "type": "message"},
        {"id": 3, "type": "pass"},
        {"id": 4, "type": "undo"},  # undoes 3 (not the message)
        {"id": 5, "type": "redo"},  # brings 3 back
        {"id": 6, "type": "undo", "action_id": 1},  # undoes 3
        {"id": 7, "type": "bid"},
        {"id": 8, "type": "undo"},  # undoes 7
        {"id": 9, "type": "undo", "action_id": 0},  # undoes everything
        {"id": 10, "type": "pass"},
        {"id": 11, "type": "program_auto_pass"},
    ]
    assert ruby_kept_ids(actions) == [10, 11]
    assert ruby_kept_ids(actions[:5]) == [1, 3]
    assert ruby_kept_ids(actions[:7]) == [1, 7]


def test_think_positions_are_the_analysis_positions():
    """The position after site action N (think longer) is the one the analysis labels N."""
    sg = SiteGame(load("analysis_human_endgame.json"))
    ruby = DIGESTS["analysis_human_endgame.json"]
    rows = positions_of(sg)
    autos = {r[2] for r in rows if r[3] is not None}
    picks = sorted(int(i) for i in ruby)[::17] + sorted(autos)[:3]
    for n in picks:
        state = Walker(sg).position_before(sg.entries_through(n))
        assert digest(state) == ruby[str(n)], n


def test_site_ids_are_not_seats():
    sg = SiteGame(load("analysis_local_6p.json"))
    assert [p["id"] for p in sg.players] == [500, 507, 514, 521, 528, 535]
    assert sg.untested
    # A player's move in the site's format names the player by site id.
    action = sg.site_action({"type": "pass", "entity": 3, "entity_type": "player", "id": 9, "user": 3}, 5)
    assert action == {"type": "pass", "entity": 514, "entity_type": "player"}


def test_g19_cities_go_back_to_rubys_numbering_until_a_tile_is_laid():
    sg = SiteGame(load("analysis_local_6p.json"))
    token = {"type": "place_token", "entity": "NYC", "entity_type": "corporation", "city": "G19-0-0", "slot": 0}
    first_lay = sg._first_lay.get("G19")
    assert sg.site_action(token, 0)["city"] == "G19-0-1"
    if first_lay is not None:
        assert sg.site_action(token, first_lay + 1)["city"] == "G19-0-0"


def test_final_shares_from_the_sites_result():
    sg = SiteGame(load("analysis_human_endgame.json"))  # by name: Player 1 has 1163
    assert sg.final_shares(None) == [1.0, 0.0, 0.0, 0.0]
    sg = SiteGame(load("analysis_local_6p.json"))  # by user id: 507 has 6826
    assert sg.final_shares(None) == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def test_bad_and_unsupported_games():
    with pytest.raises(BadGame):
        SiteGame({"id": 1, "players": "x", "actions": []})
    game = load("consent_log_undo.json")
    with pytest.raises(UnsupportedGame):
        SiteGame({**game, "title": "1889"})
    with pytest.raises(UnsupportedGame):
        SiteGame({**game, "status": "archived"})


# ------------------------------------------------------------------ the analysis (untrained models)
@pytest.fixture(scope="module")
def advisor(advisor_models):
    return Advisor(advisor_models)


@pytest.fixture(scope="module")
def analyser(advisor):
    return Analyser(advisor)


@pytest.fixture(scope="module")
def standard(analyser):
    sg = SiteGame(load("consent_log_undo.json"))
    progress = []
    result = analyser.analyse(sg, "standard", progress=progress.append)
    return sg, result, progress


def test_result_shape(standard, advisor_models):
    sg, result, progress = standard
    assert result["version"] == A.ANALYSIS_VERSION and result["readouts"] == A.VERIFY_READOUTS
    assert set(result["models"]) == {"policy", "value", "search_value", "auction_policy", "auction_value"}
    assert result["players"] == [{"seat": i + 1, "id": i + 1, "name": f"Player {i + 1}"} for i in range(3)]
    assert result["untested_player_count"] and result["engine_error"] is None
    positions = result["positions"]
    assert [p["index"] for p in positions] == list(range(len(positions)))
    assert len(positions) == len(positions_of(sg)) + 1
    for p in positions:
        assert set(p) >= {
            "index",
            "before_action_id",
            "action_id",
            "mover",
            "round",
            "forced",
            "win",
            "played",
            "best",
            "verdict",
        }
        assert len(p["win"]) == 3 and sum(p["win"]) == pytest.approx(1.0, abs=1e-3)
    final = positions[-1]
    assert final["action_id"] is None and final["final"]
    assert final["before_action_id"] == positions[-2]["action_id"] <= sg.last_action_id
    for p in positions[:-1]:
        mover = p["mover"]
        assert set(mover) == {"seat", "player_id", "name", "entity", "entity_type"}
        assert mover["player_id"] == sg.players[mover["seat"] - 1]["id"]
        assert mover["entity_type"] in ("player", "corporation", "company")
        assert p["played"]["description"]
        if p["forced"]:
            assert p["verdict"] is None and p["best"] == [] and p["played"]["probability"] == 1.0
        else:
            top = [b for b in p["best"] if b.get("top", True)]
            assert 1 <= len(top) <= 3 and len(p["best"]) <= len(top) + 1
            # beyond the top moves, only the move played (another price, or further down the list)
            assert all(b.get("played") for b in p["best"] if not b.get("top", True))
            for b in p["best"]:
                assert set(b) >= {"description", "probability", "value", "action"}
                assert b["action"]["type"] and "id" not in b["action"]
            probs = [b["probability"] for b in top]
            assert probs == sorted(probs, reverse=True)
            assert 0 <= p["played"]["probability"] <= 1 and p["played"]["rank"] >= 1
            if p["played"]["rank"] > 3 or "model_price" in p["played"]:
                assert any(b.get("played") for b in p["best"]), "the move played has a row of its own"
    assert_rank_matches_best(positions)
    assert [p["round"] for p in positions][:1] == ["Auction"]
    assert any(p["round"] == "Stock Round 1" for p in positions)
    autos = [p for p in positions if p.get("auto_index") is not None]
    assert autos and any(p.get("programmed") for p in autos)
    for p in autos:
        # inside its site action, or the first move of a program_* action (shown at the cursor before it)
        if p.get("programmed"):
            assert p["before_action_id"] == p["action_id"]
        else:
            assert p["before_action_id"] < p["action_id"]
    summary = result["summary"]
    assert [row["seat"] for row in summary] == [1, 2, 3]
    for row in summary:
        assert set(row) >= {"seat", "inaccuracies", "mistakes", "blunders", "avg_loss"}
    assert progress and progress == sorted(progress) and progress[-1] < 1.0
    json.dumps(result)  # plain JSON


def test_price_moves_carry_their_price(standard):
    _, result, _ = standard
    bids = [p for p in result["positions"] if p.get("type") == "bid" and not p["forced"]]
    assert bids
    priced = [p for p in bids if "price" in p["played"]]
    assert priced and all(f"${p['played']['price']}" in p["played"]["description"] for p in priced)


def test_a_price_the_model_would_not_pay_is_not_its_first_choice(standard):
    """The review (round 3): "its first choice" and the agreement score ignored the price. A move the model
    ranks first, played at another price than its price head's, carries ``model_price``, a row of its own
    in ``best``, and doesn't count as agreement."""
    sg, result, _ = standard
    positions = result["positions"]
    for p in positions:
        played = p.get("played") or {}
        if "model_price" not in played:
            continue
        assert played["model_price"] != played["price"]
        mine = [b for b in p["best"] if b.get("played")]
        assert len(mine) == 1 and mine[0]["price"] == played["price"] and mine[0].get("top") is False
        assert any(b.get("price") == played["model_price"] and b.get("top", True) for b in p["best"])
    for row in result["summary"]:
        mine = [
            p
            for p in positions
            if not p.get("forced") and p.get("mover") and p["mover"]["seat"] == row["seat"] and p["played"]["rank"]
        ]
        agree = sum(1 for p in mine if p["played"]["rank"] == 1 and "model_price" not in p["played"])
        if row["decisions"]:
            assert row["agreement"] == round(agree / row["decisions"], 3)


def test_routes_run_are_judged_by_their_revenue():
    """The review (round 3): a played run_routes said "the engine's best routes", whatever was run. The
    analysis reports the revenue run and the engine's routes' revenue at that position."""
    sg = SiteGame(load("router_two_d_trains.json"))
    seen = 0
    for visit in Walker(sg).visits():
        if not visit.applied or visit.action.get("type") != "run_routes":
            continue
        state = visit.state
        legal = [int(x) for x in state._game.factored_legal_indices()]
        row = A._Row(visit=visit, state=state, legal=legal, decision=False, seat=None, entity=None,
                     entity_type="corporation", active_seat=None, system="main")
        routes = Analyser._routes(row)
        assert routes["revenue"] == sum(r["revenue"] for r in visit.action["routes"])
        assert routes["best_revenue"] >= 0
        seen += 1
        if seen >= 12:
            break
    assert seen >= 12
    # a record without revenues (an older export): nothing to report
    visit = A.Visit(k=0, state=None, action={"type": "run_routes", "routes": [{"train": "2-0"}]}, applied=True)
    assert Analyser._routes(A._Row(visit=visit, state=None, legal=[], decision=False, seat=None, entity=None,
                                   entity_type="corporation", active_seat=None, system="main")) is None


def test_untrained_values_judge_nothing(standard):
    """Uniform values: no screen loss, so no search and no verdict at standard depth."""
    _, result, _ = standard
    assert result["stats"]["searched"] == 0
    assert all(p["verdict"] is None for p in result["positions"])


def test_deep_searches_and_verdicts(analyser, monkeypatch):
    monkeypatch.setattr(A, "VERIFY_READOUTS", 8)
    monkeypatch.setattr(A, "VERDICTS", ((-1.0, "blunder"),))  # every searched move gets one (shape test)
    sg = SiteGame(load("consent_log_undo.json"))
    result = analyser.analyse(sg, "deep")
    searched = [p for p in result["positions"] if "search" in p]
    assert searched and result["stats"]["searched"] >= len(searched)
    for p in searched:
        assert not p["forced"]
        v = p["verdict"]
        assert v["class"] == "blunder" and v["loss"] >= 0
        assert set(v["search"]) == {"readouts", "played_q", "best_q", "best"}
        assert v["search"]["readouts"] >= 8 and v["search"]["best"]["description"]
        assert v["search"]["best"]["action"]["type"]
        assert v["loss"] == pytest.approx(max(0.0, 100 * (v["search"]["best_q"] - v["search"]["played_q"])), abs=0.05)
    assert sum(row["blunders"] for row in result["summary"]) == len(searched)


def test_eval_matches_the_analysis(analyser, standard):
    sg, result, _ = standard
    evaluation = analyser.evaluate(sg)
    assert evaluation["players"] == result["players"]
    ours = [(p["before_action_id"], p["action_id"], p["win"]) for p in evaluation["positions"]]
    theirs = [(p["before_action_id"], p["action_id"], p["win"]) for p in result["positions"]]
    assert ours == theirs
    assert evaluation["win"] == result["positions"][-1]["win"]


def test_packed_values_match_the_regular_path(advisor, analyser):
    from rl18xx.agent.alphazero.mcts import _rust_encode

    sg = SiteGame(load("consent_log_undo.json"))
    states = [v.state for v in Walker(sg).visits() if v.applied][::5]
    packed = A.run_values(advisor.models.value, [A.encode(s) for s in states])
    regular = advisor._run_values([_rust_encode(s) for s in states])
    np.testing.assert_allclose(packed[:, :3], regular, atol=1e-5)
    # Many positions, few maps: the map encoder runs once per distinct map.
    parts, order = A._packed_parts([A.encode(s) for s in states])
    assert sorted(order) == list(range(len(states)))
    assert parts[0][1].shape[0] < len(states)


def test_packed_policy_matches_the_regular_path(advisor):
    from rl18xx.agent.alphazero.mcts import _rust_encode

    sg = SiteGame(load("consent_log_undo.json"))
    states = [v.state for v in Walker(sg).visits() if v.applied][::4]
    legal = [[int(x) for x in s._game.factored_legal_indices()] for s in states]
    model = advisor.models.policy
    probs, prices = A.run_policy(model, [A.encode(s) for s in states], legal)
    regular, _, _ = model.run_many_encoded([_rust_encode(s) for s in states])
    regular = regular.detach().numpy()
    for row, ref, ix in zip(probs, regular, legal):
        np.testing.assert_allclose(row[ix] / row[ix].sum(), ref[ix] / ref[ix].sum(), atol=1e-5)
    assert prices is not None and prices.shape[0] == len(states)


def test_think_searches_with_the_phase_play_system(analyser):
    sg = SiteGame(load("consent_log_undo.json"))
    auction = analyser.think(sg, 0, 8, SearchJob("t", sg.game_id, None, 8))
    assert auction["system"] == "auction" and auction["round"] == "Auction"
    assert auction["readouts"] >= 8 and len(auction["win"]) == 3
    assert auction["moves"] and all(
        set(m) >= {"description", "visits", "share", "q", "action"} for m in auction["moves"]
    )
    stock = next(p for p in analyser.analyse(sg)["positions"] if p["round"].startswith("Stock") and not p["forced"])
    main = analyser.think(sg, stock["before_action_id"], 8, SearchJob("t", sg.game_id, None, 8))
    assert main["system"] == "main" and main["round"] == stock["round"]
    assert main["mover"]["seat"] == stock["mover"]["seat"]
    over = SiteGame(load("analysis_local_6p.json"))
    with pytest.raises(ValueError, match="over"):
        analyser.think(over, over.last_action_id, 8, SearchJob("t", over.game_id, None, 8))


def test_think_harder_uses_the_auction_play_system(advisor, game):
    """The extension's "Think harder" from a private-auction position searches with the auction play
    system (it used the advice search, which bid absurdly)."""
    import time

    from rl18xx.agent.advisor.live_game import LiveGame

    from .conftest import truncated

    live = LiveGame(truncated(game, 2))
    assert live.rust._game.round.round_type == "Auction"
    used = []
    original = advisor._grow_tree

    def spy(job, state, play=None, search=True):
        used.append(play)
        return original(job, state, play=play, search=search)

    advisor._grow_tree = spy
    try:
        job = advisor.start_search(live, 8)
        deadline = time.time() + 120
        while job.status == "running" and time.time() < deadline:
            time.sleep(0.05)
    finally:
        del advisor._grow_tree
    assert job.status == "done", job.error
    assert used == ["auction"] and job.result["system"] == "auction"


def test_background_work_waits_for_interactive_searches(advisor):
    import threading
    import time

    entered = threading.Event()
    advisor.interactive_pending(1)
    try:

        def step():
            with advisor.background_turn():
                entered.set()

        thread = threading.Thread(target=step, daemon=True)
        thread.start()
        time.sleep(0.3)
        assert not entered.is_set(), "an analysis step waits while an interactive search waits or runs"
    finally:
        advisor.interactive_pending(-1)
    assert entered.wait(5)
    thread.join(5)


def test_packed_search_network_matches_the_composite(advisor):
    """The searches' packed network (each distinct map once) gives the composite's priors, price rows and
    values, with and without the leaves' legal moves."""
    import threading

    from rl18xx.agent.advisor.advisor import _PackedSearchNetwork
    from rl18xx.agent.alphazero.composite_model import PolicyValueComposite
    from rl18xx.agent.alphazero.mcts import _rust_encode

    sg = SiteGame(load("consent_log_undo.json"))
    states = [v.state for v in Walker(sg).visits() if v.applied][::3]
    assert any(s._game.round.round_type == "Auction" for s in states)
    encoded = [_rust_encode(s) for s in states]
    legal = [[int(x) for x in s._game.factored_legal_indices()] for s in states]
    for play in ("main", "auction"):
        round_policy, value = advisor.models.search_network(play=play)
        assert _PackedSearchNetwork.supported(round_policy, value)
        packed = _PackedSearchNetwork(round_policy, value, threading.RLock())
        composite = PolicyValueComposite(round_policy, value)
        ref_p, _, ref_v = composite.run_many_encoded(encoded)
        ref_price = composite.last_price_components["price_logits"].detach().numpy()
        for hints in (None, legal):
            p, _, v = packed.run_many_encoded(encoded, legal_indices=hints)
            np.testing.assert_allclose(v.numpy(), ref_v.detach().numpy(), atol=1e-5)
            for row, ref, ix in zip(p.numpy(), ref_p.detach().numpy(), legal):
                np.testing.assert_allclose(row[ix], ref[ix], rtol=1e-4, atol=1e-6)
            np.testing.assert_allclose(packed.last_price_components["price_logits"].numpy(), ref_price, atol=1e-4)
        client = packed.client()
        p, _, _ = client.run_many_encoded(encoded, legal_indices=legal)
        assert client.last_price_components is packed.last_price_components


def test_position_cache_keys_name_every_position():
    """The review (round 3): the last positions of a list shared the digest of the whole list, so the live
    eval's tip showed the previous position's value and polls poisoned the cache."""
    sg = SiteGame(load("consent_log_undo.json"))
    n = len(sg.filtered)
    keys = [sg.position_key(k) for k in range(n + 1)]
    assert len(set(keys)) == n + 1


def test_cached_values_are_the_positions_own(advisor):
    """Evals of a game in progress as it grows, sharing one value cache, give every position the value a
    fresh eval gives it (the tip included)."""
    game = load("consent_log_undo.json")
    ids = [a["id"] for a in game["actions"]]
    cuts = [ids.index(SiteGame(game).sources[k][0]) for k in (40, 42, 47)]
    shared = Analyser(advisor)
    for cut in cuts:
        part = {**game, "status": "active", "actions": game["actions"][:cut]}
        polled = shared.evaluate(SiteGame(part))
        fresh = Analyser(advisor).evaluate(SiteGame(part))
        assert [p["win"] for p in polled["positions"]] == [p["win"] for p in fresh["positions"]]


def test_position_cache_keys_cover_the_importers_lookahead():
    """The importer plays an entry looking two entries ahead: the key of the position before entry k
    changes when entries k..k+2 do (the tip of a game in progress), and only then."""
    game = load("consent_log_undo.json")
    full = SiteGame(game)
    n = len(full.filtered)
    cut = SiteGame(
        {**game, "actions": game["actions"][: [a["id"] for a in game["actions"]].index(full.sources[n - 5][0])]}
    )
    m = len(cut.filtered)
    assert m < n
    for k in range(m - 3):
        assert cut.position_key(k) == full.position_key(k)
    assert cut.position_key(m - 1) != full.position_key(m - 1)
