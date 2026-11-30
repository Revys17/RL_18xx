"""1871 stock-round check: every stock round of recorded games, action by action, against the REAL Ruby engine
(tobymao/18xx master, 1871's reference; scripts/g1871_ruby_sr.rb dumps it).

The operating round is a later stage of the port, so each stock round starts from Ruby's state: the engine loads the
state Ruby has as it starts the round (`g1871_load_for_stock_round`: after the round counter, before the round is
built), builds and sets up the round itself (who is skipped, who acts first), then plays the round's recorded
actions (the replay harness's `ruby_filtered_actions`, with its auto actions; players renumbered as the harness does,
`borrow_from` too). After the setup and after each action the whole state is compared with Ruby's (the fields of
scripts/g1871_setup_check.py: the players, the Union Bank, the bank, the companies, every corporation with its
certificates in Ruby's ids, holders and each holder's order, `share_holders`, presidents, prices and their places in
the cells' stacks, the PEIR's shares, the tranches, the par prices, the cities' tokens and reservations, the
blockers, the stock round's own state: pass order, passes, priority, last to act, the Union Bank's purchase, the
turn's actions, the sales); at the round's end (the engine parks at the operating round's start,
`g1871_park_at_operating_round`) Ruby's state as it starts the operating round.

    docker run --rm --network none -e ENGINE_LOG_LEVEL=3 -v <tobymao clone>:/18xx:ro \\
        -v $PWD/scripts:/probe:ro -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \\
        ruby /probe/g1871_ruby_sr.rb /out/sr.jsonl /games/*.json
    uv run python scripts/g1871_sr_check.py --ruby <out dir>/sr.jsonl --games-dir <games dir> [--json out.json]

A round the engine stops in (it refuses an action: a split, a later stage) counts as stopped, with the reason; the
states up to there are compared.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from g1871_setup_check import _actions_with_fids, diff_states  # noqa: E402

from tests.title_replay_harness import game_seed  # noqa: E402


def check_round(game: dict, rnd: dict, acts: list[dict]) -> dict:
    """One stock round: {"status": equal | diverges | stopped, "where", "diffs", "reason", "actions"}."""
    import engine_rs

    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    players = {i + 1: f"Player {i + 1}" for i in range(len(game["players"]))}
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rust = engine_rs.BaseGame.new_titled(game["title"], players, rules or None, game_seed(game))
    rust.g1871_park_at_operating_round(True)
    try:
        rust.g1871_load_for_stock_round(json.dumps(rnd["pre"]))
    except BaseException as exc:  # noqa: BLE001
        return {"status": "stopped", "where": "load", "reason": f"load: {str(exc)[:200]}", "actions": 0}
    start = rnd["start_fid"]
    first = rnd.get("start") if rnd.get("start") is not None else rnd.get("end")
    # the start action's own auto actions (a programmed buy or pass the server recorded on the operating round's
    # last action) belong to the stock round: Ruby's "start" state is after them
    autos = [a for a in acts if a["_fid"] == start and a.get("_auto")]
    if not autos:
        d = diff_states(json.loads(rust.g1871_snapshot()), first, rules)
        if d:
            return {"status": "diverges", "where": f"start @{start}", "diffs": d[:8], "actions": 0}
    targets = {s["fid"]: s for s in rnd.get("states") or []}
    if autos:
        targets[start] = first
    end_fid = rnd.get("end_fid")
    if end_fid is not None and (end_fid != start or autos):
        targets[end_fid] = rnd["end"]
    if not targets:
        return {"status": "equal", "actions": 0}
    last = max(targets)
    todo = autos + [a for a in acts if start < a["_fid"] <= last]
    n = 0
    for i, action in enumerate(todo):
        action = dict(action)
        fid = action.pop("_fid")
        action.pop("_auto", None)
        if action.get("entity_type") == "player":
            action["entity"] = action["user"] = seat[action["entity"]]
        for k in ("borrow_from", "purchase_for"):
            if action.get(f"{k}_type") == "player" and action.get(k) in seat:
                action[k] = seat[action[k]]
        try:
            rust.process_action(action)
        except BaseException as exc:  # noqa: BLE001
            return {"status": "stopped", "where": f"@{fid}", "reason": f"{action.get('type')}: {str(exc)[:200]}",
                    "actions": n, "leniencies": list(rust.g1871_leniencies())}
        if i + 1 < len(todo) and todo[i + 1]["_fid"] == fid:
            continue
        n += 1
        if fid in targets:
            d = diff_states(json.loads(rust.g1871_snapshot()), targets[fid], rules)
            if d:
                where = "end" if fid == end_fid else f"@{fid}"
                return {"status": "diverges", "where": where, "diffs": d[:8], "actions": n,
                        "action": {k: v for k, v in action.items() if k not in ("created_at", "user")}}
    return {"status": "equal", "actions": n, "ended": end_fid is not None, "leniencies": list(rust.g1871_leniencies())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ruby", required=True, nargs="+", help="g1871_ruby_sr.rb's JSONL file(s)")
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--rounds", default="", help="only these stock round numbers (e.g. 2,3)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", help="write the per-round results here")
    args = ap.parse_args()
    only = {int(x) for x in args.rounds.split(",") if x}
    summary = Counter()
    reasons = Counter()
    lenient = Counter()
    out = {}
    for p in args.ruby:
        for line in open(p):
            row = json.loads(line)
            game = json.load(open(Path(args.games_dir) / row["file"]))
            summary["games"] += 1
            if row.get("crash"):
                summary["ruby_crash"] += 1
                continue
            if row.get("exception"):
                summary["ruby_rejects"] += 1
            acts = _actions_with_fids(game)
            res = []
            for rnd in row.get("rounds") or []:
                if only and rnd["n"] not in only:
                    continue
                r = check_round(game, rnd, acts)
                r["n"] = rnd["n"]
                r["start_fid"] = rnd["start_fid"]
                res.append(r)
                summary["rounds"] += 1
                summary[f"rounds_{r['status']}"] += 1
                summary["actions_equal"] += r.get("actions", 0) if r["status"] != "diverges" else r.get("actions", 1) - 1
                if r["status"] == "equal" and rnd.get("end") is not None:
                    summary["round_ends_equal"] += 1
                if r["status"] == "stopped":
                    reasons[re.sub(r"\d+", "N", r["reason"])[:90]] += 1
                for l in r.get("leniencies") or []:
                    lenient[re.sub(r"@\d+: ", "", re.sub(r"\[.*\]", "[..]", l))[:90]] += 1
                if r["status"] == "diverges" or (args.verbose and r["status"] == "stopped"):
                    print(f"{row['file']} SR{rnd['n']} {r['status']} {r.get('where')} {r.get('reason', '')}")
                    for d in r.get("diffs") or []:
                        print("    ", d)
                    if r.get("action"):
                        print("     action:", json.dumps(r["action"])[:200])
            out[row["file"]] = res
    print(dict(summary))
    print("stopped:", dict(reasons.most_common()))
    print("leniencies:", dict(lenient.most_common()))
    if args.json:
        json.dump({"summary": summary, "stopped": reasons, "leniencies": lenient, "rounds": out}, open(args.json, "w"),
                  indent=0)
    return 0 if summary["rounds_diverges"] == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
