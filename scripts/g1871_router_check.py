"""1871 router check (docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)"; scripts/g1846_router_check.py's,
with the 1871 hooks ``g1871_router_best`` / ``g1871_price_routes``): at every recorded human ``run_routes`` the
engine's PRICING of the human run (each recorded route, its revenue stripped, priced from its ``connections`` with
Ruby's ``Route#revenue`` checks and 1871's distances: H trains by hex edges, + trains by cities and offboards) must
equal the revenue Ruby recorded, and the engine's own optimum (``g1871_router_best``) must be at least it. Reports
the pricing agreement and equal / above / BELOW counts with examples.

``--ruby`` sends every "above" case (the engine beat the human) to the reference Ruby (tobymao master in the
``18xx_rack:dev`` image, no network; scripts/ruby_shims.rb gives MRI Opal's ``hex_edge_cost`` arity): Ruby validates
and prices the engine's run (revenue omitted); a Ruby error or a different total is a router bug. Every "below"
case sends the HUMAN's run (revenue omitted) instead: when Ruby prices it at or under the engine's optimum the
record's revenue is stale, otherwise it is a real router shortfall.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1871_router_check.py \\
        --glob 'human_games/scrape_2026_10/The_Old_Prince_1871/*.json' --jobs 4 --json /tmp/r.json \\
        [--ruby --ruby-repo <tobymao clone>]
"""

from __future__ import annotations

import argparse
import glob as globmod
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine_rs  # noqa: E402

from tests.title_replay_harness import game_seed, ruby_filtered_actions  # noqa: E402

TITLE = "The Old Prince 1871"


def check_game(path: str) -> dict:
    game = json.load(open(path))
    gid = Path(path).stem
    out = {
        "id": gid,
        "counts": Counter(),
        "price": Counter(),
        "price_bad": [],
        "below": [],
        "above": [],
        "time": 0.0,
        "calls": 0,
        "inexact": 0,
        "slow": [],
        "error": None,
        "checks": [],
    }
    if game.get("title") != TITLE:
        out["error"] = "skipped"
        return out
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    try:
        g = engine_rs.BaseGame.new_titled(
            TITLE, {v: f"Player {v}" for v in seat.values()}, rules or None, game_seed(game)
        )
    except ValueError as exc:
        out["error"] = f"construction: {exc}"
        return out
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a.get("id")
        for au in a.get("auto_actions") or []:
            au["_fid"] = a.get("id")
    for a in ruby_filtered_actions(raw):
        fid = a.pop("_fid", None)
        if a.get("entity_type") == "player":
            a["entity"] = a["user"] = seat.get(a["entity"], a["entity"])
        for key in ("purchase_for", "borrow_from"):
            if a.get(f"{key}_type") == "player" and a.get(key) in seat:
                a[key] = seat[a[key]]
        if a["type"] == "run_routes" and not g.finished:
            corp = str(a["entity"])
            routes = a.get("routes") or []
            recorded = sum(int(r.get("revenue") or 0) for r in routes)
            has_revenue = all(r.get("revenue") is not None for r in routes)
            # the engine's price of the human run
            if routes and has_revenue:
                stripped = [{k: v for k, v in r.items() if k not in ("revenue", "revenue_str")} for r in routes]
                try:
                    priced = g.g1871_price_routes(corp, json.dumps(stripped))
                    if priced == [int(r["revenue"]) for r in routes]:
                        out["price"]["agree"] += 1
                    else:
                        out["price"]["differ"] += 1
                        if len(out["price_bad"]) < 5:
                            out["price_bad"].append((fid, [r["revenue"] for r in routes], priced))
                except BaseException as exc:  # noqa: BLE001
                    out["price"]["error"] += 1
                    if len(out["price_bad"]) < 5:
                        out["price_bad"].append((fid, str(exc)[:120]))
            t0 = time.perf_counter()
            best, rjson, exact = g.g1871_router_best(corp)
            dt = time.perf_counter() - t0
            out["time"] += dt
            out["calls"] += 1
            out["inexact"] += 0 if exact else 1
            if dt > 0.25:
                out["slow"].append((fid, round(dt, 3)))
            if best == recorded:
                out["counts"]["equal"] += 1
            elif best > recorded:
                out["counts"]["above"] += 1
                if len(out["above"]) < 3:
                    out["above"].append((fid, recorded, best))
                rs = json.loads(rjson)
                for r in rs:
                    r.pop("revenue", None)
                out["checks"].append({"fid": fid, "corp": corp, "routes": rs, "engine": best, "kind": "above"})
            else:
                out["counts"]["below"] += 1
                out["below"].append((fid, recorded, best))
                rs = [{k: v for k, v in r.items() if k not in ("revenue", "revenue_str")} for r in routes]
                out["checks"].append({"fid": fid, "corp": corp, "routes": rs, "engine": best, "kind": "below"})
        try:
            g.process_action(a)
        except BaseException as exc:  # noqa: BLE001
            out["error"] = f"replay rejected file id {fid}: {exc}"[:200]
            return out
    return out


def ruby_validate(path: str, checks: list[dict], work: Path, ruby_repo: Path) -> list[dict]:
    """Run scripts/g1871_router_ruby.rb for one game's checks (docker, the 1871 rig)."""
    from scripts.ruby_diff import CPUSET

    work.mkdir(parents=True, exist_ok=True)
    stem = Path(path).stem
    cin = work / f"{stem}.checks.json"
    cout = work / f"{stem}.out.json"
    cin.write_text(json.dumps(checks))
    subprocess.run(
        [
            "docker", "run", "--rm", "--network", "none", "--cpuset-cpus", CPUSET, "-e", "ENGINE_LOG_LEVEL=3",
            "-v", f"{ruby_repo.resolve()}:/18xx:ro",
            "-v", f"{Path(path).resolve().parent}:/games:ro",
            "-v", f"{Path(__file__).resolve().parent}:/probe:ro",
            "-v", f"{work.resolve()}:/out",
            "18xx_rack:dev", "ruby", "/probe/g1871_router_ruby.rb",
            f"/games/{Path(path).name}", f"/out/{cin.name}", f"/out/{cout.name}",
        ],
        check=False,
        capture_output=True,
    )
    if not cout.exists():
        return [{"fid": c["fid"], "error": "ruby produced no output"} for c in checks]
    return json.loads(cout.read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--glob", default="human_games/scrape_2026_10/The_Old_Prince_1871/*.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--ruby", action="store_true", help="Ruby-validate every 'above' and 'below' case")
    ap.add_argument("--ruby-repo", default=None, required=False)
    ap.add_argument("--work", default="logs/ruby/router_1871")
    args = ap.parse_args()
    paths = sorted(globmod.glob(args.glob))[: args.limit]
    if args.jobs > 1:
        with mp.get_context("fork").Pool(args.jobs) as pool:
            results = pool.map(check_game, paths, chunksize=1)
    else:
        results = [check_game(p) for p in paths]
    totals: Counter = Counter()
    price: Counter = Counter()
    price_bad, below, above, slow = [], [], [], []
    t, n, inexact = 0.0, 0, 0
    errors: Counter = Counter()
    for r in results:
        totals.update(r["counts"])
        price.update(r["price"])
        price_bad += [(r["id"], *x) for x in r["price_bad"]]
        below += [(r["id"], *x) for x in r["below"]]
        above += [(r["id"], *x) for x in r["above"]]
        t += r["time"]
        n += r["calls"]
        inexact += r["inexact"]
        slow += [(r["id"], *x) for x in r["slow"]]
        if r["error"]:
            errors[r["error"].split(":")[0]] += 1
    print(f"{len(paths)} games, {n} run_routes; errors {dict(errors)}")
    print(
        f"router: equal {totals['equal']}  above {totals['above']}  BELOW {totals['below']}  (inexact calls {inexact})"
    )
    print(f"pricing of the human runs: {dict(price)}; examples {price_bad[:8]}")
    print(f"router time: {t:.1f}s total, {1000 * t / max(n, 1):.1f} ms/call")
    slow.sort(key=lambda x: -x[2])
    print(f"calls over 0.25 s: {len(slow)}; slowest (game, file id, s): {slow[:8]}")
    print("below examples (game, file id, recorded, engine):", below[:12])
    print("above examples:", above[:8])
    ruby: Counter = Counter()
    ruby_below: Counter = Counter()
    ruby_bad = []
    if args.ruby:
        from concurrent.futures import ThreadPoolExecutor

        todo = [(p, r["checks"]) for p, r in zip(paths, results) if r["checks"]]
        repo = Path(args.ruby_repo)
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            outs = list(ex.map(lambda x: (x[0], x[1], ruby_validate(x[0], x[1], Path(args.work), repo)), todo))
        for path, checks, res in outs:
            by_fid = {c["fid"]: c for c in checks}
            for r in res:
                c = by_fid.get(r["fid"])
                if c and c["kind"] == "below":
                    if "error" in r:
                        ruby_below["human_run_rejected"] += 1
                    elif r["total"] <= c["engine"]:
                        ruby_below["record_stale"] += 1
                    else:
                        ruby_below["router_short"] += 1
                        ruby_bad.append((Path(path).stem, r["fid"], f"below: ruby {r['total']} engine {c['engine']}"))
                elif "error" in r:
                    ruby["ruby_error"] += 1
                    ruby_bad.append((Path(path).stem, r["fid"], r["error"]))
                elif c and r["total"] == c["engine"]:
                    ruby["ruby_agrees"] += 1
                else:
                    ruby["ruby_differs"] += 1
                    ruby_bad.append((Path(path).stem, r["fid"], f"ruby {r['total']} engine {c and c['engine']}"))
        print(f"Ruby on 'above' runs: {dict(ruby)}")
        print(f"Ruby on 'below' runs (the human run priced by Ruby): {dict(ruby_below)}")
        for b in ruby_bad[:15]:
            print("  ", b)
    if args.json_out:
        json.dump(
            {
                "totals": dict(totals), "price": dict(price), "price_bad": price_bad, "below": below,
                "above": above, "errors": dict(errors), "ms_per_call": 1000 * t / max(n, 1), "inexact": inexact,
                "slow": slow, "ruby": dict(ruby), "ruby_below": dict(ruby_below), "ruby_bad": ruby_bad,
            },
            open(args.json_out, "w"),
            indent=1,
        )
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
