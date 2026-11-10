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
