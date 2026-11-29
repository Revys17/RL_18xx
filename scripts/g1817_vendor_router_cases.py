"""Vendor 1817 router regression cases (tests/test_g1817_router.py) from recorded games: each game's action stream as
Ruby loads it (tests/title_replay_harness.py's ruby_filtered_actions: undo applied, messages and programs dropped,
auto actions in place), cut after its last listed run, anonymised (players "Player 1".., no user ids, no times),
with the runs to check: at each listed file action id (a run_routes), the corporation, the recorded total and the
router's total, which Ruby validated and priced (scripts/g1817_router_check.py --ruby).

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1817_vendor_router_cases.py \\
        --games-dir human_games/scrape_2026_10/1817 --case 252906:2031,2037,2126 --case 236010:1519,1838 \\
        --out tests/fixtures/1817_games/router
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine_rs  # noqa: E402

from tests.title_replay_harness import game_seed, ruby_filtered_actions  # noqa: E402

# the action fields left out (who acted and when; chat; the server's own bookkeeping)
DROP = {"user", "created_at", "original_id", "message", "auto_actions", "_fid"}


def vendor(game: dict, fids: list[int]) -> dict:
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    seed = game_seed(game)
    g = engine_rs.BaseGame.new_titled("1817", {v: f"Player {v}" for v in seat.values()}, rules or None, seed)
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a.get("id")
        for au in a.get("auto_actions") or []:
            au["_fid"] = a.get("id")
    out, checks = [], []
    for a in ruby_filtered_actions(raw):
        fid = a["_fid"]
        if fid > max(fids):
            break
        a = {k: v for k, v in a.items() if k not in DROP}
        if a.get("entity_type") == "player":
            a["entity"] = seat[a["entity"]]
        if a["type"] == "run_routes" and fid in fids:
            best, _rj, _exact = g.g1817_router_best(str(a["entity"]))
            recorded = sum(int(r.get("revenue") or 0) for r in a.get("routes") or [])
            checks.append({"index": len(out), "corporation": str(a["entity"]), "recorded": recorded, "router": best})
        a["id"] = len(out) + 1
        g.process_action(dict(a))
        out.append(a)
    return {
        "title": "1817",
        "players": [{"id": s, "name": f"Player {s}"} for s in sorted(seat.values())],
        "settings": {"seed": seed, "optional_rules": rules},
        "actions": out,
        "router_checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--case", action="append", required=True, help="<game id>:<file id>,<file id>,...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, case in enumerate(args.case, 1):
        gid, fids = case.split(":")
        rec = vendor(json.load(open(Path(args.games_dir) / f"{gid}.json")), [int(f) for f in fids.split(",")])
        path = out / f"router_case{k}_{len(rec['players'])}p.json.gz"
        path.write_bytes(gzip.compress(json.dumps(rec).encode()))
        print(path, len(rec["actions"]), "actions", rec["router_checks"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
