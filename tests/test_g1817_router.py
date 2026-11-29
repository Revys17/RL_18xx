"""1817's router at recorded runs it once fell short of (docs/RUST_PORT_1817_1871_1846.md §11.16, §11.38).

Each case (tests/fixtures/1817_games/router/, scripts/g1817_vendor_router_cases.py) is a recorded game's action stream
as Ruby loads it, anonymised and cut after its last checked run. At each checked run_routes the router must find the
total Ruby validated and priced for the engine's run (scripts/g1817_router_check.py --ruby), at least the recorded
run's: the router before §11.38 found $10-40 less at each of these (dense late-game maps where the best pair of runs
needs a track variant of a route that its lists dropped). The router's run must also price as it says.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from tests.title_replay_harness import supported_titles

pytestmark = pytest.mark.skipif("1817" not in supported_titles(), reason="engine lacks 1817")

CASES = sorted((Path(__file__).parent / "fixtures" / "1817_games" / "router").glob("*.json.gz"))


@pytest.mark.parametrize("path", CASES, ids=[p.name.split(".")[0] for p in CASES])
def test_router_finds_the_best_run(path: Path):
    import engine_rs

    case = json.loads(gzip.open(path).read())
    ids = {p["id"]: p["name"] for p in case["players"]}
    s = case["settings"]
    g = engine_rs.BaseGame.new_titled("1817", ids, s["optional_rules"] or None, s["seed"])
    checks = {c["index"]: c for c in case["router_checks"]}
    assert checks
    seen = 0
    for i, a in enumerate(case["actions"]):
        if i in checks:
            c = checks[i]
            assert a["type"] == "run_routes" and str(a["entity"]) == c["corporation"]
            best, routes, _exact = g.g1817_router_best(c["corporation"])
            assert best == c["router"] >= c["recorded"], (i, best, c)
            rs = json.loads(routes)
            assert sum(r["revenue"] for r in rs) == best
            stripped = [{k: v for k, v in r.items() if k != "revenue"} for r in rs]
            assert sum(g.g1817_price_routes(c["corporation"], json.dumps(stripped))) == best
            seen += 1
        g.process_action(dict(a))
    assert seen == len(checks)
