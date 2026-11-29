"""1817 generator completeness over recorded games (docs/RUST_PORT_1817_1871_1846.md §4.3 step 9).

Every recorded decision in the rounds the port has reached (`g1817_round_ported`: the private auction and the stock
rounds today) is replayed through the harness (tests/title_replay_harness.py, Ruby's filtered stream); before it is
applied, the engine's generated moves (`g1817_legal_moves_json`) must contain it exactly once:

  * bid: the same player and lot (company or corporation), the price inside one move's range, on its grid;
  * place_token: the same corporation and city; assign: the same company; choose: the same size;
  * buy_shares / sell_shares: the same entity, corporation, owner of the certificates and percent (the record may name
    other certificates of the same size than the move);
  * take_loan / short / pass: the same entity (and corporation).

Programmed passes the server recorded (auto actions) count as decisions too. A replay stops at the first action
of a round not ported yet.

    uv run python scripts/g1817_completeness.py --games-dir human_games/scrape_2026_10/1817 [--limit N]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.title_replay_harness import ReplayError, replay_game  # noqa: E402


class Stop(Exception):
    pass


def _owner_of(g, share_id: str) -> str | None:
    corp, _, idx = share_id.rpartition("_")
    snap = json.loads(g.g1817_snapshot())
    for sid, _pct, owner, _pres in snap["corps"].get(corp, {}).get("shares", []):
        if sid == share_id:
            return owner
    return None


def matches(g, move: dict, action: dict) -> bool:
    w, r = move["wire"], move["range"]
    t = action["type"]
    if w["type"] != t or str(w["entity"]) != str(action["entity"]):
        return False
    if t == "bid":
        if w.get("company") != action.get("company") or w.get("corporation") != action.get("corporation"):
            return False
        p = action["price"]
        if r:
            lo, hi, step = r
            return lo <= p <= hi and (p - lo) % step == 0
        return w["price"] == p
    if t == "place_token":
        return w.get("city") == action.get("city")
    if t == "assign":
        return w.get("target") == action.get("target")
    if t == "choose":
        return str(w.get("choice")) == str(action.get("choice"))
    if t in ("buy_shares", "sell_shares"):
        if w.get("percent") != action.get("percent") or not w["shares"] or not action.get("shares"):
            return False
        wc, ac = w["shares"][0].rpartition("_")[0], action["shares"][0].rpartition("_")[0]
        return wc == ac and _owner_of(g, w["shares"][0]) == _owner_of(g, action["shares"][0])
    if t == "short":
        return w.get("corporation") == action.get("corporation")
    return True  # pass, take_loan (the loan id is ignored), payoff_loan


def check_game(game: dict, stats: collections.Counter, misses: list) -> None:
    def on_action(g, i, action):
        if not g.g1817_round_ported() or g.finished:
            raise Stop()
        moves = json.loads(g.g1817_legal_moves_json("rules"))
        n = sum(1 for m in moves if matches(g, m, action))
        stats["decisions"] += 1
        stats[f"type:{action['type']}"] += 1
        if n == 1:
            stats["matched"] += 1
        else:
            stats["unmatched" if n == 0 else "ambiguous"] += 1
            if len(misses) < 40:
                misses.append((game.get("id"), i, action, n, [m["wire"] for m in moves][:12]))

    try:
        replay_game(game, on_action=on_action)
    except Stop:
        stats["reached_unported"] += 1
    except ReplayError as exc:
        stats["replay_errors"] += 1
        if len(misses) < 40:
            misses.append((game.get("id"), exc.step, exc.action, -1, str(exc)[:200]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--json", help="write the counts and misses here")
    args = ap.parse_args()
    paths = sorted(Path(args.games_dir).glob("*.json"))[: args.limit]
    stats: collections.Counter = collections.Counter()
    misses: list = []
    for p in paths:
        check_game(json.load(open(p)), stats, misses)
        stats["games"] += 1
    for m in misses[:20]:
        print("MISS", json.dumps(m, default=str)[:400])
    print(dict(stats))
    if args.json:
        json.dump({"stats": stats, "misses": misses}, open(args.json, "w"), indent=1, default=str)
    return 0 if stats["unmatched"] == 0 and stats["ambiguous"] == 0 and stats["replay_errors"] == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
