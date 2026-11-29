"""1817 generator completeness over recorded games (docs/RUST_PORT_1817_1871_1846.md §4.3 step 9).

Every recorded decision of every round (`g1817_round_ported`) is replayed through the harness
(tests/title_replay_harness.py, Ruby's filtered stream); before it is applied, the engine's generated moves
(`g1817_legal_moves_json`) must contain it exactly once:

  * bid: the same player and lot (company or corporation), the price inside one move's range, on its grid;
  * place_token: the same corporation and city; assign: the same company / hex / corporation; choose: the same size;
  * buy_shares / sell_shares: the same entity, corporation, owner of the certificates and percent (the record may name
    other certificates of the same size than the move);
  * lay_tile: the same entity, hex, tile (by name: the record may name another copy of an unlimited tile) and
    rotation; buy_train: the same train, the price in the move's range; discard_train: the same train; dividend:
    the same kind; merge: the same corporation; remove_token: the same city and slot;
  * take_loan / payoff_loan / short / convert / bankrupt / pass: the same entity (and corporation).

A recorded action whose entity is not the one acting (the generator offers the acting player's moves, and while
DiscardTrain blocks also those of the acting president's other corporations; Ruby's Acquire and PostConversion
steps check no turn, so the server took auction passes and bids, and post-conversion passes, out of turn; its
DiscardTrain takes another president's discard or operating corporation's loan) is counted `out_of_turn`, and
must then be in the out-of-turn moves (`g1817_out_of_turn_moves_json`, the other entities') exactly once:
`out_of_turn_matched`, else `out_of_turn_unmatched` or `out_of_turn_ambiguous` (failures). One class is replay-only,
`out_of_turn_replay_only`: Ruby's Acquire takes a pass from anyone, which during an offer declines it for the
corporation's owner and while a buyer decides its loans passes them for it; that decision is the acting entity's, so
the out-of-turn moves don't offer it. `run_routes` is not
matched here (the generator offers the router's run; scripts/g1817_router_check.py checks it against every
recorded run). Programmed passes the server recorded (auto actions) count as decisions too.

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


SKIP = {"run_routes"}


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
    if t == "lay_tile":
        return (
            w.get("hex") == action.get("hex")
            and str(w.get("tile", "")).rpartition("-")[0] == str(action.get("tile", "")).rpartition("-")[0]
            and int(w.get("rotation", 0)) == int(action.get("rotation", 0))
        )
    if t == "buy_train":
        if w.get("train") != action.get("train"):
            return False
        p = action["price"]
        if r:
            lo, hi, step = r
            return lo <= p <= hi and (p - lo) % step == 0
        return w["price"] == p
    if t == "discard_train":
        return w.get("train") == action.get("train")
    if t == "dividend":
        return w.get("kind") == action.get("kind")
    if t == "merge":
        return w.get("corporation") == action.get("corporation")
    if t == "remove_token":
        return w.get("city") == action.get("city") and int(w.get("slot", 0)) == int(action.get("slot", 0))
    return True  # pass, take_loan (the loan id is ignored), payoff_loan, convert, bankrupt


def check_game(game: dict, stats: collections.Counter, misses: list) -> None:
    def on_action(g, i, action):
        if not g.g1817_round_ported() or g.finished:
            raise Stop()
        if action["type"] in SKIP:
            stats[f"skipped:{action['type']}"] += 1
            return
        moves = json.loads(g.g1817_legal_moves_json("rules"))
        n = sum(1 for m in moves if matches(g, m, action))
        stats["decisions"] += 1
        stats[f"type:{action['type']}"] += 1
        if n == 1:
            stats["matched"] += 1
        elif n == 0 and str(action["entity"]) not in {str(m["wire"]["entity"]) for m in moves}:
            # Ruby's step took it from another player than the one acting
            # (Acquire and PostConversion check no turn: an auction pass or
            # bid out of turn, a post-conversion pass; DiscardTrain takes any
            # crowded corporation's discard and the operating corporation's
            # loan): it must be one of the out-of-turn moves
            snap = json.loads(g.g1817_snapshot())
            stats["out_of_turn"] += 1
            stats[f"out_of_turn:{snap['round']}:{snap['step']}:{action['type']}"] += 1
            others = json.loads(g.g1817_out_of_turn_moves_json("rules"))
            k = sum(1 for m in others if matches(g, m, action))
            kinds = {m["wire"]["type"] for m in moves}
            if k == 1:
                stats["out_of_turn_matched"] += 1
            elif k == 0 and action["type"] == "pass" and snap["step"] == "Acquire" and "bid" not in kinds:
                # Ruby's Acquire takes a pass from anyone: during an offer it
                # declines the offer for the corporation's owner, while a
                # buyer decides its loans it passes them for the buyer. That
                # is the acting entity's decision, which the out-of-turn moves
                # leave to it: a Ruby leniency, replay-only
                stats["out_of_turn_replay_only"] += 1
                stats[f"out_of_turn_replay_only:{sorted(kinds)}"] += 1
            else:
                stats["out_of_turn_unmatched" if k == 0 else "out_of_turn_ambiguous"] += 1
                if len(misses) < 40:
                    misses.append((game.get("id"), i, action, k, [m["wire"] for m in others][:12]))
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


def check_path(p: str):
    stats: collections.Counter = collections.Counter()
    misses: list = []
    check_game(json.load(open(p)), stats, misses)
    stats["games"] += 1
    return stats, misses


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json", help="write the counts and misses here")
    args = ap.parse_args()
    paths = [str(p) for p in sorted(Path(args.games_dir).glob("*.json"))[: args.limit]]
    stats: collections.Counter = collections.Counter()
    misses: list = []
    if args.jobs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.jobs) as pool:
            parts = pool.map(check_path, paths, chunksize=1)
    else:
        parts = [check_path(p) for p in paths]
    for st, mi in parts:
        stats.update(st)
        misses.extend(mi[: max(0, 40 - len(misses))])
    for m in misses[:20]:
        print("MISS", json.dumps(m, default=str)[:400])
    print(dict(stats))
    if args.json:
        json.dump({"stats": stats, "misses": misses}, open(args.json, "w"), indent=1, default=str)
    bad = ("unmatched", "ambiguous", "replay_errors", "out_of_turn_unmatched", "out_of_turn_ambiguous")
    return 0 if all(stats[k] == 0 for k in bad) else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
