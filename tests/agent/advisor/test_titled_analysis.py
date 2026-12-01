"""The analysis of finished 1867 and 1822 site games (rl18xx.agent.advisor.titled_analysis, analysis_jobs' title
dispatch, the /api/analysis* routes): following the game as Ruby loads it with each entry's site source, the result's
shape (the site's Contract C, policy-only results included), verdicts from searches, think, eval and the refusals --
on the Ruby fixtures with tiny untrained generic checkpoints on CPU."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl18xx.agent.advisor import titled_analysis as TA
from rl18xx.agent.advisor.advisor import Advisor
from rl18xx.agent.advisor.analysis_jobs import AnalysisService, PolicyOnly, Unsupported
from rl18xx.agent.advisor.app import create_app, parse_title_search
from rl18xx.agent.advisor.describe_titled import TitledContext, describe_titled
from tests.title_replay_harness import ruby_filtered_actions

from .conftest import GENERIC_SMALL, assert_rank_matches_best, truncated

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
G1867 = FIXTURES / "1867" / "hs_ahjzadkh_19792.json"  # 4 players, finished (221 actions)
G1822 = FIXTURES / "1822" / "33845.json"  # 4 players, 1822+ (1497 actions)
TOKEN = "t0ken-for-the-tests-0123456789abcdef"
AUTH = {"X-Advisor-Token": TOKEN}


def load(path: Path) -> dict:
    """A fixture as the site serves a game: its action ids increasing along the list (the 1867 hotseat export has
    two actions moved ahead of five earlier-numbered ones; the site numbers every action as it stores it)."""
    game = json.loads(path.read_text())
    ids = [a.get("id") for a in game["actions"] if a.get("id") is not None]
    if ids != sorted(ids):
        renumber = {}
        for i, action in enumerate(game["actions"], start=1):
            renumber[action.get("id")] = i
            action["id"] = i
        for action in game["actions"]:
            if action.get("type") == "undo" and action.get("action_id") is not None:
                action["action_id"] = renumber[action["action_id"]]
    return game


def game_1822(count: int = 260) -> dict:
    """The 1822 fixture's first ``count`` actions (Stock Round 1 into the first operating rounds)."""
    return {**truncated(load(G1822), count), "status": "active"}


@pytest.fixture(scope="module")
def generic_run(tmp_path_factory) -> dict:
    """Untrained tiny generic checkpoints of 1867 and 1822 laid out as a policy-gradient run (3-6 players)."""
    from rl18xx.agent.alphazero import model_generic as mg

    run = tmp_path_factory.mktemp("generic_titled_run")
    config = {"learner_temperature": 0.5, "reward": "placement", "player_mix": {"3": 1, "4": 1, "5": 1, "6": 1}}
    (run / "config.json").write_text(json.dumps(config))
    paths = {}
    for seed, name in ((3, "learner"), (4, "critic")):
        torch.manual_seed(seed)
        model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
        with torch.no_grad():
            for p in model.parameters():
                if p.abs().sum() == 0:
                    p.normal_(0, 0.1)
        path = run / name / "1.pth"
        mg.save_checkpoint(model, path, titles=["1867", "1822"])
        paths[name] = str(path)
    return paths


def system(title: str, run: dict, critic: bool = True, readouts: int = 16) -> TA.TitledSystem:
    search = None
    if critic:
        spec = f"{title}=generic:{run['critic']}#score@{readouts}/0.05:mean=0.2,dedupe,par=8,ptemp=0.5"
        search = parse_title_search(spec, run["learner"])[1]
    return TA.TitledSystem(title, run["learner"], search=search, verify_readouts=readouts)


@pytest.fixture(scope="module")
def advisor():
    from types import SimpleNamespace

    return Advisor(SimpleNamespace(labels={}))  # the locks only: the 1830 models aren't used here


@pytest.fixture(scope="module")
def analyser_1867(advisor, generic_run):
    return TA.TitledAnalyser(advisor, system("1867", generic_run))


@pytest.fixture(scope="module")
def result_1867(analyser_1867):
    np.random.seed(0)
    return analyser_1867.analyse(analyser_1867.site_game(load(G1867)))


# ------------------------------------------------------------------ following the site game
def test_sources_follow_ruby_filtering():
    game = load(G1822)
    filtered, sources = TA.ruby_filtered_with_sources(game["actions"])
    plain = ruby_filtered_actions(copy.deepcopy(game["actions"]))
    assert [{k: v for k, v in a.items() if k != "id"} for a in filtered] == [
        {k: v for k, v in a.items() if k != "id"} for a in plain
    ]
    by_id = {a["id"]: a for a in game["actions"]}
    for entry, (site_id, auto) in zip(filtered, sources):
        source = by_id[site_id]
        if auto is None:
            assert entry["type"] == source["type"]
        else:
            assert entry["type"] == source["auto_actions"][auto]["type"]
    assert any(auto is not None for _, auto in sources)  # the fixture has recorded auto actions


def test_site_game_seats_and_ids():
    game = load(G1822)
    sg = TA.TitledSiteGame(game, trained_counts=(3, 4, 5, 6))
    assert sg.title == "1822" and sg.base == 1000 and sg.optional_rules == ("plus_expansion",)
    assert [p["seat"] for p in sg.players] == [1, 2, 3, 4] and not sg.untested
    assert all(a["entity"] in range(1001, 1005) for a in sg.filtered if a.get("entity_type") == "player")
    assert sg.site_action({"type": "pass", "entity": 1002, "entity_type": "player", "id": 9})["entity"] == (
        game["players"][1]["id"]
    )
    shares = sg.final_shares(None)  # the site's result: the richest player wins
    best = max(game["result"], key=lambda k: game["result"][k])
    assert shares[[str(p["id"]) for p in game["players"]].index(best)] == 1.0
    assert TA.TitledSiteGame(game, trained_counts=(5, 6)).untested


# ------------------------------------------------------------------ the result
def test_result_shape_1867(result_1867):
    r = result_1867
    game = load(G1867)
    n = len(game["players"])
    assert r["title"] == "1867" and r["policy_only"] is False and r["capabilities"]["verdicts"]
    assert r["players"] == [{"seat": i + 1, "id": p["id"], "name": p["name"]} for i, p in enumerate(game["players"])]
    positions = r["positions"]
    assert [p["index"] for p in positions] == list(range(len(positions)))
    assert positions[-1]["final"] and positions[-1]["action_id"] is None
    user_ids = {p["id"] for p in game["players"]}
    previous = 0
    for p in positions:
        assert len(p["win"]) == n and abs(sum(p["win"]) - 1.0) < 1e-3
        assert p["before_action_id"] <= (p["action_id"] or 10**9)
        assert p["before_action_id"] >= previous or p.get("programmed")
        previous = p["before_action_id"]
        if p.get("final"):
            continue
        assert p["mover"]["seat"] in range(1, n + 1)
        assert p["played"]["description"] and "{" not in p["played"]["description"]
        for entry in p["best"]:
            assert entry["description"] and "{" not in entry["description"]
            action = entry["action"]
            assert action is not None and "id" not in action
            if action.get("entity_type") == "player":
                assert action["entity"] in user_ids
        if not p["forced"] and p["played"]["rank"] is not None:
            assert 0.0 <= p["played"]["probability"] <= 1.0
            assert len([b for b in p["best"] if b.get("top", True)]) <= 3
        if p["verdict"] is not None:
            assert p["verdict"]["class"] == TA.verdict_class(p["verdict"]["loss"] / 100.0)
            assert p["search"]["loss"] == p["verdict"]["loss"]
    assert_rank_matches_best(positions)
    assert r["stats"]["decisions"] > 50 and r["stats"]["screened"] > 0 and r["stats"]["searched"] > 0
    assert [row["seat"] for row in r["summary"]] == list(range(1, n + 1))
    json.dumps(r)  # serialisable as it is


def test_rank_breaks_ties_as_best_lists_them():
    from rl18xx.agent.advisor.analysis import _rank

    probs = np.array([0.5, 0.0, 0.3, 0.0, 0.2, 0.0])
    # best: 0.5, 0.3, 0.2, then the zeros in legal-move order
    assert [_rank(probs, j) for j in range(len(probs))] == [1, 4, 2, 5, 3, 6]
    rng = np.random.default_rng(0)
    for _ in range(200):
        probs = rng.choice([0.0, 0.1, 0.25, 0.4], size=int(rng.integers(1, 12)))
        order = list(np.argsort(-probs, kind="stable"))
        assert [_rank(probs, j) for j in range(len(probs))] == [order.index(j) + 1 for j in range(len(probs))]


def test_cross_player_mergers_are_shown_not_judged(result_1867):
    # The fixture's two cross-player mergers are outside the policy's moves (the bots never make them).
    across = [p for p in result_1867["positions"] if "across players" in (p.get("played") or {}).get("description", "")]
    assert across and all(p["played"]["rank"] is None and p["verdict"] is None for p in across)


def test_the_final_position_is_the_sites_result(result_1867):
    game = load(G1867)
    best = max(game["result"], key=lambda k: game["result"][k])
    final = result_1867["positions"][-1]["win"]
    assert final[[str(p["id"]) for p in game["players"]].index(best)] == 1.0


def test_eval_matches_the_analysis(analyser_1867, result_1867):
    ev = analyser_1867.evaluate(analyser_1867.site_game(load(G1867)))
    assert ev["title"] == "1867" and ev["policy_only"] is False
    assert [(p["before_action_id"], p["action_id"]) for p in ev["positions"]] == [
        (p["before_action_id"], p["action_id"]) for p in result_1867["positions"]
    ]
    assert [p["win"] for p in ev["positions"]] == [p["win"] for p in result_1867["positions"]]


def test_value_only_critic_matches_the_full_forward(analyser_1867):
    import threading

    from rl18xx.agent.alphazero import model_generic as mg
    from rl18xx.agent.alphazero.generic_inference import LocalGenericClient, LocalGenericServer

    sg = analyser_1867.site_game(load(G1867))
    games = [v.state for v in TA.TitledWalker(sg).visits(stop=120) if v.k % 10 == 5]
    arrays = mg.build_inputs(games, [mg.legal_actions(g) for g in games], dedupe_maps=True)
    critic = analyser_1867.system.critic
    full = LocalGenericClient(LocalGenericServer(critic))
    fast = TA._ValueOnlyClient(critic, threading.Lock())
    a = full.receive_outputs(full.send_inputs(arrays, compress=False))
    b = fast.receive_outputs(fast.send_inputs(arrays))
    assert np.allclose(a.win, b.win, atol=1e-5) and np.allclose(a.score, b.score, atol=1e-5)


def test_think(analyser_1867):
    from rl18xx.agent.advisor.advisor import SearchJob

    sg = analyser_1867.site_game(load(G1867))
    action_id = sg.action_id(40)
    job = SearchJob("t", sg.game_id, None, 24)
    out = analyser_1867.think(sg, action_id, 24, job)
    assert out["readouts"] >= 24 and job.visits >= 24
    assert out["moves"] and all(m["description"] and m["action"] for m in out["moves"])
    assert len(out["win"]) == len(sg.players) and abs(sum(out["win"]) - 1) < 1e-3
    assert out["round"] and out["mover"]["seat"] in range(1, 5)
    with pytest.raises(ValueError):
        analyser_1867.think(sg, sg.last_action_id, 24, job)  # the game is over there


def test_1822_analysis_and_pounds(advisor, generic_run):
    analyser = TA.TitledAnalyser(advisor, system("1822", generic_run))
    game = game_1822()
    r = analyser.analyse(analyser.site_game(game))
    assert r["title"] == "1822" and len(r["positions"]) > 100
    texts = [p["played"]["description"] for p in r["positions"] if p.get("played")]
    assert any(t.startswith("Bid £") for t in texts) and not any("$" in t for t in texts)
    rounds = {p["round"] for p in r["positions"]}
    assert "Stock Round 1" in rounds and any(x.startswith("Operating Round") for x in rounds)
    assert_rank_matches_best(r["positions"])


def test_policy_only_results(advisor, generic_run):
    analyser = TA.TitledAnalyser(advisor, system("1822", generic_run, critic=False))
    r = analyser.analyse(analyser.site_game(game_1822(160)))
    assert r["policy_only"] is True and r["capabilities"] == {"values": False, "verdicts": False, "think": False}
    assert "summary" not in r and "readouts" not in r
    decisions = [p for p in r["positions"] if not p.get("final") and not p["forced"]]
    assert decisions
    for p in r["positions"]:
        if p.get("final"):
            continue
        assert "win" not in p and "verdict" not in p and "value" not in p["played"]
        assert all("value" not in b for b in p["best"])
    for p in decisions:
        if p["played"]["rank"] is not None:
            assert p["played"]["probability"] is not None and p["best"]


# ------------------------------------------------------------------ the service and the routes
@pytest.fixture
def service(advisor, generic_run, tmp_path):
    titled = {
        "1867": lambda: system("1867", generic_run),
        "1822": lambda: system("1822", generic_run, critic=False),
    }
    service = AnalysisService(advisor, str(tmp_path / "cache"), titled=titled)
    yield service
    service.close()


@pytest.fixture
def client(advisor, service):
    return create_app(advisor, port=5022, api_token=TOKEN, analysis=service).test_client()


def wait(client, path, timeout=600):
    import time

    deadline = time.time() + timeout
    while True:
        response = client.get(path, headers=AUTH)
        body = response.get_json()
        if response.status_code != 200 or body["status"] in ("done", "error") or time.time() > deadline:
            return response, body
        time.sleep(0.2)


def test_routes_1867(client, service):
    game = load(G1867)
    posted = client.post("/api/analysis", json={"game": game}, headers=AUTH)
    assert posted.status_code == 202
    job = posted.get_json()["job"]
    assert client.post("/api/analysis", json={"game": game}, headers=AUTH).get_json()["job"] == job
    _, body = wait(client, f"/api/analysis/{job}")
    assert body["status"] == "done", body.get("error")
    assert body["result"]["title"] == "1867" and body["result"]["positions"]
    ev = client.post("/api/analysis/eval", json={"game": game}, headers=AUTH)
    assert ev.status_code == 200 and ev.get_json()["positions"]
    think = client.post(
        "/api/analysis/think",
        json={"game": game, "action_id": game["actions"][30]["id"], "readouts": 200},
        headers=AUTH,
    )
    assert think.status_code == 202
    _, body = wait(client, f"/api/analysis/think/{think.get_json()['job']}")
    assert body["status"] == "done", body.get("error")
    assert body["result"]["readouts"] >= 200 and body["result"]["moves"]
    health = client.get("/api/health", headers=AUTH).get_json()["analysis"]
    assert health["titles"] == ["1830", "1822", "1867"] and "1867" in health["titled_models"]


def test_refusals(client, service):
    game = load(G1867)
    other = client.post("/api/analysis", json={"game": {**game, "title": "1817"}}, headers=AUTH)
    assert other.status_code == 422 and other.get_json()["reason"] == "unsupported_title"
    rules = {**game, "settings": {**game.get("settings", {}), "optional_rules": ["some_rule"]}}
    refused = client.post("/api/analysis", json={"game": rules}, headers=AUTH)
    assert refused.status_code == 422 and refused.get_json()["reason"] == "unsupported_rules"
    few = {**game, "players": game["players"][:2]}
    refused = client.post("/api/analysis", json={"game": few}, headers=AUTH)
    assert refused.status_code == 422 and refused.get_json()["reason"] == "unsupported_players"
    g1822 = game_1822(80)
    for path, body in (
        ("/api/analysis/eval", {"game": g1822}),
        ("/api/analysis/think", {"game": g1822, "action_id": 10, "readouts": 200}),
    ):
        refused = client.post(path, json=body, headers=AUTH)
        assert refused.status_code == 422 and refused.get_json()["reason"] == "policy_only"
    with pytest.raises(Unsupported):
        service.submit({**game, "title": "1846"})
    with pytest.raises(PolicyOnly):
        service.evaluate(g1822)


def test_1830_job_ids_are_unchanged(advisor, tmp_path):
    from rl18xx.agent.advisor.analysis import ANALYSIS_VERSION, game_digest

    service = AnalysisService(advisor, None, start=False, titled={"1867": lambda: None})
    game = json.loads((FIXTURES / "1830" / "consent_log_undo.json").read_text())
    assert (
        service.analysis_id(game, "standard")
        == game_digest(game, "analysis", "standard", ANALYSIS_VERSION, sorted(service.labels.items()))[:32]
    )


# ------------------------------------------------------------------ descriptions
def test_descriptions_are_plain_words():
    from rl18xx.agent.advisor.titled import TitledGame
    from rl18xx.agent.alphazero import generic_data as gd

    for path, count in ((G1822, 400), (G1867, 221)):
        game = load(path)
        live = TitledGame({**truncated(game, count), "status": "active"})
        raw = live._new_game()
        importer = gd.importer_for(live.title)
        seen = set()
        for action in live._filtered(truncated(game, count)):
            if raw.finished:
                break
            legal = importer.legal_actions(raw)
            ctx = TitledContext.from_game(raw, live.title, live.base, live.names, legal.wires)
            for wire in list(legal.wires) + [action]:
                text = describe_titled(wire, ctx)
                assert text and "{" not in text and "_" not in text.replace("_ipo", ""), (wire, text)
                seen.add(wire["type"])
            raw.process_action(dict(action))
        assert {"bid", "pass", "lay_tile", "run_routes"} <= seen
