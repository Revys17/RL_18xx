"""The advisor's analysis API (/api/analysis*): token auth, job idempotence, the disk cache and the
response shapes, with untrained CPU models."""

import json
import time
from pathlib import Path

import pytest

from rl18xx.agent.advisor import analysis as A
from rl18xx.agent.advisor.advisor import Advisor
from rl18xx.agent.advisor.analysis_jobs import AnalysisService
from rl18xx.agent.advisor.app import create_app, read_token_file

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
TOKEN = "t0ken-for-the-tests-0123456789abcdef"
AUTH = {"X-Advisor-Token": TOKEN}
CHROME = {"Origin": "chrome-extension://abcdefghijklmnop"}


def small_game() -> dict:
    return json.loads((FIXTURES / "1830" / "consent_log_undo.json").read_text())


@pytest.fixture(scope="module")
def advisor(advisor_models):
    return Advisor(advisor_models)


@pytest.fixture
def service(advisor, tmp_path):
    service = AnalysisService(advisor, str(tmp_path / "cache"))
    yield service
    service.close()


@pytest.fixture
def client(advisor, service):
    return create_app(advisor, port=5022, api_token=TOKEN, analysis=service).test_client()


def wait(client, path, timeout=180):
    deadline = time.time() + timeout
    while True:
        response = client.get(path, headers=AUTH)
        body = response.get_json()
        if response.status_code != 200 or body["status"] in ("done", "error") or time.time() > deadline:
            return response, body
        time.sleep(0.1)


# ------------------------------------------------------------------ auth
@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/api/analysis", {"game": {}}),
        ("get", "/api/analysis/0123456789abcdef0123456789abcdef", None),
        ("post", "/api/analysis/think", {"game": {}, "action_id": 0, "readouts": 200}),
        ("get", "/api/analysis/think/0123456789abcdef0123456789abcdef", None),
        ("post", "/api/analysis/eval", {"game": {}}),
    ],
)
@pytest.mark.parametrize("headers", [{}, {"X-Advisor-Token": "wrong"}, CHROME, {"X-Advisor-Token": ""}])
def test_analysis_routes_need_the_token(client, method, path, body, headers):
    response = getattr(client, method)(path, json=body, headers=headers)
    assert response.status_code == 401
    assert "X-Advisor-Token" in response.get_json()["error"]


def test_the_token_replaces_the_origin_and_host_checks(client):
    """The site's server asks from a container: no Origin, Host host.docker.internal."""
    headers = {**AUTH, "Host": "host.docker.internal:5012"}
    response = client.post("/api/analysis/eval", json={"game": small_game()}, headers=headers)
    assert response.status_code == 200
    health = client.get("/api/health", headers=headers)
    assert health.status_code == 200 and health.get_json()["ok"]
    # Other routes keep the extension rules.
    assert client.post("/api/advise", json=small_game(), headers=headers).status_code == 403
    assert client.post("/api/think", json={"game_id": 1}, headers=AUTH).status_code == 403


def test_without_a_token_file_the_analysis_answers_extensions_only(advisor, service):
    client = create_app(advisor, port=5022, analysis=service).test_client()
    assert client.post("/api/analysis/eval", json={"game": small_game()}).status_code == 403
    assert client.post("/api/analysis/eval", json={"game": small_game()}, headers=AUTH).status_code == 403
    assert client.post("/api/analysis/eval", json={"game": small_game()}, headers=CHROME).status_code == 200


def test_require_token_closes_every_route(advisor, service):
    client = create_app(advisor, port=5022, api_token=TOKEN, analysis=service, require_token=True).test_client()
    for path in ("/api/health", "/api/advise", "/api/think", "/api/move", "/api/think/abc"):
        assert client.post(path, json={}, headers=CHROME).status_code == 401, path
    assert client.get("/api/health", headers=AUTH).status_code == 200
    assert client.post("/api/analysis/eval", json={"game": small_game()}, headers=AUTH).status_code == 200
    with pytest.raises(ValueError):
        create_app(advisor, port=5022, analysis=service, require_token=True)


def test_read_token_file(tmp_path):
    path = tmp_path / "token"
    path.write_text(TOKEN + "\n")
    assert read_token_file(path) == TOKEN
    path.write_text("short")
    with pytest.raises(SystemExit) as e:
        read_token_file(path)
    assert "short" not in str(e.value)
    with pytest.raises(SystemExit):
        read_token_file(tmp_path / "missing")


# ------------------------------------------------------------------ analysis jobs
def test_analysis_job_shape_and_idempotence(client, service):
    game = small_game()
    first = client.post("/api/analysis", json={"game": game}, headers=AUTH)
    assert first.status_code == 202
    body = first.get_json()
    assert set(body) >= {"job", "status"} and body["status"] in ("queued", "running")
    job = body["job"]
    again = client.post("/api/analysis", json={"game": game, "depth": "standard"}, headers=AUTH).get_json()
    assert again["job"] == job
    response, status = wait(client, f"/api/analysis/{job}")
    assert response.status_code == 200 and status["status"] == "done", status
    assert status["progress"] == 1.0
    result = status["result"]
    assert result["version"] == A.ANALYSIS_VERSION and result["positions"] and result["summary"]
    assert result["game_id"] == game["id"]
    # Done: the same request answers at once with the same job.
    done = client.post("/api/analysis", json={"game": game}, headers=AUTH)
    assert done.status_code == 202 and done.get_json() == {"job": job, "status": "done"}
    # Another depth, another job; other actions, another job; the same actions renamed id, another.
    deep = client.post("/api/analysis", json={"game": game, "depth": "deep"}, headers=AUTH).get_json()
    shorter = client.post("/api/analysis", json={"game": {**game, "actions": game["actions"][:-1]}}, headers=AUTH)
    other_id = client.post("/api/analysis", json={"game": {**game, "id": "next-1"}}, headers=AUTH)
    assert len({job, deep["job"], shorter.get_json()["job"], other_id.get_json()["job"]}) == 4


def test_results_survive_a_restart(advisor, client, service, tmp_path):
    game = small_game()
    job = client.post("/api/analysis", json={"game": game}, headers=AUTH).get_json()["job"]
    _, status = wait(client, f"/api/analysis/{job}")
    assert status["status"] == "done"
    assert (Path(service.cache_dir) / f"{job}.json").is_file()
    restarted = AnalysisService(advisor, str(service.cache_dir), start=False)  # no worker: the cache answers
    client2 = create_app(advisor, port=5022, api_token=TOKEN, analysis=restarted).test_client()
    got = client2.get(f"/api/analysis/{job}", headers=AUTH).get_json()
    assert got["status"] == "done" and got["result"] == status["result"]
    posted = client2.post("/api/analysis", json={"game": game}, headers=AUTH).get_json()
    assert posted == {"job": job, "status": "done"}


def test_a_failed_analysis_is_retried(client, service, monkeypatch):
    calls = []
    original = service.analyser.analyse

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return original(*args, **kwargs)

    monkeypatch.setattr(service.analyser, "analyse", flaky)
    game = small_game()
    job = client.post("/api/analysis", json={"game": game}, headers=AUTH).get_json()["job"]
    _, status = wait(client, f"/api/analysis/{job}")
    assert status["status"] == "error" and "boom" in status["error"]
    again = client.post("/api/analysis", json={"game": game}, headers=AUTH).get_json()
    assert again["job"] == job and again["status"] in ("queued", "running")
    _, status = wait(client, f"/api/analysis/{job}")
    assert status["status"] == "done" and len(calls) == 2


def test_jobs_run_one_at_a_time_in_order(client, service, monkeypatch):
    order, running = [], []

    original = service.analyser.analyse

    def tracked(site_game, depth, **kwargs):
        running.append(1)
        assert len(running) == 1, "one analysis at a time"
        order.append(site_game.game_id)
        try:
            return original(site_game, depth, **kwargs)
        finally:
            running.pop()

    monkeypatch.setattr(service.analyser, "analyse", tracked)
    game = small_game()
    jobs = []
    for i in range(3):
        posted = client.post("/api/analysis", json={"game": {**game, "id": f"g{i}"}}, headers=AUTH)
        jobs.append(posted.get_json()["job"])
    for job in jobs:
        _, status = wait(client, f"/api/analysis/{job}")
        assert status["status"] == "done"
    assert order == ["g0", "g1", "g2"]


@pytest.mark.parametrize(
    "body,status",
    [
        ({"game": {"id": 1}}, 400),
        ({"game": None}, 400),
        ({"game": "x"}, 400),
        ({"depth": "standard"}, 400),
    ],
)
def test_bad_requests(client, body, status):
    assert client.post("/api/analysis", json=body, headers=AUTH).status_code == status
    assert client.post("/api/analysis/eval", json=body, headers=AUTH).status_code == status


def test_bad_depth_unsupported_titles_and_unknown_jobs(client):
    game = small_game()
    assert client.post("/api/analysis", json={"game": game, "depth": "max"}, headers=AUTH).status_code == 400
    unsupported = client.post("/api/analysis", json={"game": {**game, "title": "1889"}}, headers=AUTH)
    assert unsupported.status_code == 422 and unsupported.get_json()["unsupported"]
    assert client.post("/api/analysis", data="nope", headers=AUTH).status_code == 400
    assert client.get("/api/analysis/0123456789abcdef0123456789abcdef", headers=AUTH).status_code == 404
    assert client.get("/api/analysis/../../etc/passwd", headers=AUTH).status_code in (401, 404)
    assert client.get("/api/analysis/not-a-job", headers=AUTH).status_code == 404


# ------------------------------------------------------------------ think and eval
def test_think_job(client, monkeypatch):
    game = small_game()
    for readouts in (199, 3201, "x"):
        bad = client.post(
            "/api/analysis/think", json={"game": game, "action_id": 0, "readouts": readouts}, headers=AUTH
        )
        assert bad.status_code == 400
    monkeypatch.setattr(A, "THINK_READOUTS", (8, 3200))
    posted = client.post("/api/analysis/think", json={"game": game, "action_id": 5, "readouts": 8}, headers=AUTH)
    assert posted.status_code == 202
    job = posted.get_json()["job"]
    same = client.post("/api/analysis/think", json={"game": game, "action_id": 5, "readouts": 8}, headers=AUTH)
    assert same.get_json()["job"] == job
    response, status = wait(client, f"/api/analysis/think/{job}")
    assert response.status_code == 200 and status["status"] == "done", status
    result = status["result"]
    assert result["readouts"] >= 8 and len(result["win"]) == 3 and sum(result["win"]) == pytest.approx(1, abs=1e-3)
    assert result["system"] == "auction" and result["action_id"] == 5
    for move in result["moves"]:
        assert set(move) >= {"description", "visits", "share", "q", "action"}
    assert client.get("/api/analysis/think/0123456789abcdef0123456789abcdef", headers=AUTH).status_code == 404


def test_eval_shape(client):
    game = small_game()
    response = client.post("/api/analysis/eval", json={"game": game}, headers=AUTH)
    assert response.status_code == 200
    body = response.get_json()
    assert body["players"] == [{"seat": i + 1, "id": i + 1, "name": f"Player {i + 1}"} for i in range(3)]
    assert len(body["win"]) == 3
    assert body["positions"][0]["before_action_id"] == 0
    for p in body["positions"]:
        assert set(p) >= {"before_action_id", "win"} and sum(p["win"]) == pytest.approx(1.0, abs=1e-3)
    ids = [p["before_action_id"] for p in body["positions"]]
    assert ids == sorted(ids)


# ------------------------------------------------------------------ review round 1
def _stub_analyse(calls):
    def analyse(site_game, depth, **kwargs):
        calls.append(site_game.game_id)
        return {"game_id": site_game.game_id, "summary": [], "stats": {}}

    return analyse


def test_a_result_the_cache_could_not_write_stays_in_memory(client, service, monkeypatch):
    """A result leaves memory only once it is on disk: with the cache unwritable, every result stays."""
    import os

    from rl18xx.agent.advisor import analysis_jobs

    monkeypatch.setattr(analysis_jobs, "RESULTS_IN_MEMORY", 1)
    calls = []
    monkeypatch.setattr(service.analyser, "analyse", _stub_analyse(calls))
    game = small_game()
    os.chmod(service.cache_dir, 0o500)
    try:
        jobs = []
        for i in range(3):
            jobs.append(client.post("/api/analysis", json={"game": {**game, "id": f"g{i}"}}, headers=AUTH).get_json())
            _, status = wait(client, f"/api/analysis/{jobs[-1]['job']}")
            assert status["status"] == "done"
    finally:
        os.chmod(service.cache_dir, 0o700)
    assert not list(Path(service.cache_dir).glob("*.json"))
    for i, posted in enumerate(jobs):
        got = client.get(f"/api/analysis/{posted['job']}", headers=AUTH).get_json()
        assert got["status"] == "done" and got["result"]["game_id"] == f"g{i}", got
    assert calls == ["g0", "g1", "g2"]


def test_stored_results_leave_memory_and_a_lost_one_runs_again(client, service, monkeypatch):
    from rl18xx.agent.advisor import analysis_jobs

    monkeypatch.setattr(analysis_jobs, "RESULTS_IN_MEMORY", 1)
    calls = []
    monkeypatch.setattr(service.analyser, "analyse", _stub_analyse(calls))
    game = small_game()
    ids = []
    for i in range(3):
        ids.append(client.post("/api/analysis", json={"game": {**game, "id": f"g{i}"}}, headers=AUTH).get_json()["job"])
        assert wait(client, f"/api/analysis/{ids[-1]}")[1]["status"] == "done"
    assert service._jobs[ids[0]].result is None and service._jobs[ids[1]].result is None  # on disk
    # Read back from disk.
    got = client.get(f"/api/analysis/{ids[0]}", headers=AUTH).get_json()
    assert got["status"] == "done" and got["result"]["game_id"] == "g0"
    # g1's file disappears: asking for its status reports it lost, asking again runs it again.
    assert service._jobs[ids[1]].result is None
    (Path(service.cache_dir) / f"{ids[1]}.json").unlink()
    lost = client.get(f"/api/analysis/{ids[1]}", headers=AUTH).get_json()
    assert lost["status"] == "error" and "ask for it again" in lost["error"]
    again = client.post("/api/analysis", json={"game": {**game, "id": "g1"}}, headers=AUTH).get_json()
    assert again["job"] == ids[1] and again["status"] in ("queued", "running", "done")
    got = wait(client, f"/api/analysis/{ids[1]}")[1]
    assert got["status"] == "done" and got["result"]["game_id"] == "g1"
    # g2 (now out of memory) loses its file: a POST runs it again straight away.
    client.get(f"/api/analysis/{ids[0]}", headers=AUTH)
    assert service._jobs[ids[2]].result is None
    (Path(service.cache_dir) / f"{ids[2]}.json").unlink()
    again = client.post("/api/analysis", json={"game": {**game, "id": "g2"}}, headers=AUTH).get_json()
    assert again["job"] == ids[2] and again["status"] in ("queued", "running")
    assert wait(client, f"/api/analysis/{ids[2]}")[1]["status"] == "done"
    assert calls == ["g0", "g1", "g2", "g1", "g2"]


def _bad_game(edit):
    game = small_game()
    game["actions"] = [dict(a) for a in game["actions"]]
    edit(game)
    return game


@pytest.mark.parametrize(
    "edit",
    [
        lambda g: g["actions"][3].update(type=None),
        lambda g: g["actions"][3].update(type=5),
        lambda g: g["actions"][3].pop("type"),
        lambda g: g["actions"][3].update(id=None),
        lambda g: g["actions"][3].update(id="4"),
        lambda g: g["actions"][3].update(id=4.0),
        lambda g: g["actions"][3].update(id=True),
        lambda g: g["actions"].append({"type": "undo", "id": 10_000, "action_id": "3"}),
        lambda g: g["actions"][3].update(auto_actions="pass"),
        lambda g: g["actions"][3].update(auto_actions=[{"type": None}]),
        lambda g: g["players"][0].update(id=[1]),
        lambda g: g["actions"].insert(2, "pass"),
    ],
)
def test_malformed_actions_are_bad_requests(client, edit):
    game = _bad_game(edit)
    for path, body in (
        ("/api/analysis", {"game": game}),
        ("/api/analysis/eval", {"game": game}),
        ("/api/analysis/think", {"game": game, "action_id": 0, "readouts": 200}),
    ):
        response = client.post(path, json=body, headers=AUTH)
        assert response.status_code == 400, (path, response.get_json())
        assert response.get_json()["error"].startswith("Expected")


def test_a_message_needs_no_id(client):
    game = small_game()
    game["actions"] = game["actions"] + [{"type": "message", "entity": 1, "entity_type": "player", "message": "gg"}]
    assert client.post("/api/analysis/eval", json={"game": game}, headers=AUTH).status_code == 200


@pytest.mark.parametrize(
    "action_id,readouts",
    [(3.5, 200), (True, 200), ("3", 200), (None, 200), (3, 200.0), (3, True), (3, "400"), (3, None), (-1, 200)],
)
def test_think_needs_integer_action_id_and_readouts(client, action_id, readouts):
    body = {"game": small_game(), "action_id": action_id, "readouts": readouts}
    response = client.post("/api/analysis/think", json=body, headers=AUTH)
    assert response.status_code == 400, response.get_json()


def test_an_unknown_think_is_lost_and_asked_again(client):
    response = client.get("/api/analysis/think/0123456789abcdef0123456789abcdef", headers=AUTH)
    assert response.status_code == 404
    assert response.get_json()["lost"] is True and "ask again" in response.get_json()["error"]


def test_the_analysis_replay_waits_for_interactive_searches(advisor, service, monkeypatch):
    """Not only model calls and searches: the replay (and encoding, child positions) between them stop
    while a "think longer" waits or runs."""
    import threading

    replayed = []
    original = A.Walker.visits

    def counting(self, *args, **kwargs):
        for visit in original(self, *args, **kwargs):
            replayed.append(visit.k)
            yield visit

    monkeypatch.setattr(A.Walker, "visits", counting)
    sg = A.SiteGame(small_game())
    advisor.interactive_pending(1)
    out = {}
    try:
        thread = threading.Thread(target=lambda: out.update(result=service.analyser.analyse(sg)), daemon=True)
        thread.start()
        time.sleep(1.0)
        assert len(replayed) == 1 and thread.is_alive(), "the replay stops at its first step"
    finally:
        advisor.interactive_pending(-1)
    thread.join(180)
    assert not thread.is_alive() and out["result"]["positions"]
    assert len(replayed) > 1
