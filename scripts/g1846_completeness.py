"""1846 generator completeness over recorded games (docs/RUST_PORT_1817_1871_1846.md §4.3 step 9, "Port log (1846)").

Every recorded decision is replayed through the harness (tests/title_replay_harness.py, Ruby's filtered stream);
before it is applied, the engine's generated moves (`g1846_legal_moves_json`, policy "rules") must contain it exactly
once:

  * bid (the draft): the same player and company (the price is ignored by Ruby; the record carries the company's
    value or its price, the move the value);
  * par: the same corporation and par cell;
  * buy_shares / sell_shares: the same entity, corporation, owner of the certificates and percent (the record may name
    other certificates of the same size than the move); a corporation's issue or redemption also its `share_price`;
  * lay_tile: the same entity, hex, tile (by name: any instance of a tile is the same lay) and rotation;
  * place_token: the same entity and city;
  * dividend: the same kind; discard_train: the same train; assign: the same target;
  * buy_train: the same train and variant (a record without one names the train's own), the price the move's (or in
    its open range); buy_company: the same company, the price in the move's range;
  * pass, bankrupt: the same entity.

`run_routes` is the router check's (scripts/g1846_router_check.py): its decisions are counted, not matched. Programmed
passes and buys the server recorded (auto actions) count as decisions too.

    uv run python scripts/g1846_completeness.py --games-dir human_games/scrape_2026_10/1846 [--limit N] [--jobs 4]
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


def _owner_of(snap: dict, share_id: str) -> str | None:
    corp = share_id.rpartition("_")[0]
    for sid, _pct, owner, _pres in snap["corps"].get(corp, {}).get("shares", []):
        if sid == share_id:
            return owner
    return None


def _pct_of(snap: dict, share_id: str) -> int:
    corp = share_id.rpartition("_")[0]
    return next((pct for sid, pct, _o, _p in snap["corps"].get(corp, {}).get("shares", []) if sid == share_id), 0)


def matches(snap: dict, move: dict, action: dict) -> bool:
    w = move["wire"]
    t = action["type"]
    if w["type"] != t or str(w["entity"]) != str(action["entity"]):
        return False
    if t == "bid":
        return w.get("company") == action.get("company")
    if t == "par":
        return w.get("corporation") == action.get("corporation") and str(w.get("share_price")) == str(
            action.get("share_price")
        )
    if t in ("buy_shares", "sell_shares"):
        if not w["shares"] or not action.get("shares"):
            return False
        # (Ruby: no percent = the certificates' sum; the hotseat fixtures' older records leave it out)
        pct = action.get("percent")
        if pct is None:
            pct = sum(_pct_of(snap, sid) for sid in action["shares"])
        if w.get("percent") != pct:
            return False
        if w.get("entity_type") in ("corporation", "minor") and w.get("share_price") != action.get("share_price"):
            return False
        wc, ac = w["shares"][0].rpartition("_")[0], action["shares"][0].rpartition("_")[0]
        return wc == ac and _owner_of(snap, w["shares"][0]) == _owner_of(snap, action["shares"][0])
    if t == "lay_tile":
        return (w.get("hex") == action.get("hex") and w.get("rotation") == action.get("rotation")
                and str(w.get("tile")).rpartition("-")[0] == str(action.get("tile")).rpartition("-")[0])
    if t == "place_token":
        return w.get("city") == action.get("city")
    if t == "dividend":
        return w.get("kind") == action.get("kind")
    if t == "discard_train":
        return w.get("train") == action.get("train")
    if t == "assign":
        return w.get("target") == action.get("target")
    if t == "buy_train":
        if w.get("train") != action.get("train"):
            return False
        v = action.get("variant") or w["train"].rpartition("-")[0]
        if w.get("variant") != v:
            return False
        if move["range"]:
            lo, hi, _ = move["range"]
            return lo <= action.get("price", -1) <= hi
        return w.get("price") == action.get("price")
    if t == "buy_company":
        if w.get("company") != action.get("company"):
            return False
        lo, hi, _ = move["range"] or (w.get("price"), w.get("price"), 1)
        return lo <= action.get("price", -1) <= hi
    return True  # pass, bankrupt


def check_game(game: dict, stats: collections.Counter, misses: list) -> None:
    def on_action(g, i, action):
        if not g.g1846_round_ported() or g.finished:
            raise Stop()
        snap = json.loads(g.g1846_snapshot())
        stats["decisions"] += 1
        stats[f"type:{snap['round']}:{action['type']}"] += 1
        if action["type"] == "run_routes":
            stats["runs"] += 1
            return
        moves = json.loads(g.g1846_legal_moves_json("rules"))
        n = sum(1 for m in moves if matches(snap, m, action))
        if n == 1:
            stats["matched"] += 1
        else:
            stats["unmatched" if n == 0 else "ambiguous"] += 1
            if len(misses) < 40:
                misses.append((game.get("id"), i, action, n, [m["wire"] for m in moves][:12]))

    try:
        replay_game(game, on_action=on_action)
        stats["ended_before_unported"] += 1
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
            parts = pool.map(check_path, paths, chunksize=4)
    else:
        parts = [check_path(p) for p in paths]
    for st, mi in parts:
        stats.update(st)
        misses.extend(mi[: max(0, 40 - len(misses))])
    for m in misses[:20]:
        print("MISS", json.dumps(m, default=str)[:400])
    print(json.dumps(dict(sorted(stats.items()))))
    if args.json:
        json.dump({"stats": stats, "misses": misses}, open(args.json, "w"), indent=1, default=str)
    bad = ("unmatched", "ambiguous", "replay_errors")
    return 0 if all(stats[k] == 0 for k in bad) else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
