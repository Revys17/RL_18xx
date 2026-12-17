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

``--index`` also checks 1846's RL layout (``1846-v1``, docs/rl_descriptors.md "1846"): at every decision the generator
matched exactly once, the action must match exactly one row of ``rl_legal_moves_json("rules")`` (the index API keeps
one train per type of a discard or another corporation's train: a record naming the other train of that type matches
by type; ``run_routes`` matches the RunRoutes index by type), ``rl_decode_index`` must give that row back at the
record's price, and ``rl_apply_index`` must leave the state the recorded action leaves (``g1846_snapshot`` with
interchangeable objects by kind: certificates as (percent, owner, president), trains by name, tiles by name). Counted
apart: "policy" (legal, one index, outside the title's cross-player policy).

    uv run python scripts/g1846_completeness.py --games-dir human_games/scrape_2026_10/1846 [--limit N] [--jobs 4]
    uv run python scripts/g1846_completeness.py --games-dir ... --index [--no-apply-check]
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


# ---------------------------------------------------------------------------
# Index level (--index): 1846's RL layout
# ---------------------------------------------------------------------------


def _trains(g) -> dict:
    """train id -> (name, holder): a corporation's / minor's sym, "depot" or "pool"."""
    out = {}
    for c in g.corporations:
        for t in c.trains:
            out[t.id] = (t.name, c.sym)
    for t in g.depot.trains:
        out[t.id] = (t.name, "depot")
    for t in g.depot.discarded:
        out[t.id] = (t.name, "pool")
    return out


def index_matches(g, snap: dict, row: dict, action: dict) -> bool:
    """``matches``, but trains by type: the index API keeps one train of each type of a discard or another
    corporation's train (``rl::g1846::rl_moves``; the record may name the other), and a record without a variant buys
    the train as the variant it is (Ruby's ``Train#variant=`` ignores nil: a 4/6 bought without one stays a 4/6)."""
    t = action["type"]
    if t not in ("buy_train", "discard_train"):
        return matches(snap, row, action)
    w = row["wire"]
    if w["type"] != t or str(w["entity"]) != str(action["entity"]):
        return False
    tr = _trains(g)
    mine, theirs = tr.get(w.get("train")), tr.get(action.get("train"))
    if mine is None or theirs is None:
        return False
    if w.get("train") != action.get("train"):
        # another train: only one of a type a corporation holds (the depot's and the pool's are one per type)
        if mine != theirs or mine[1] in ("depot", "pool"):
            return False
    if t == "discard_train":
        return True
    if w.get("variant") != (action.get("variant") or theirs[0]):
        return False
    lo, hi, _ = row["range"] or (w.get("price"), w.get("price"), 1)
    return lo <= action.get("price", -1) <= hi


def _tile_name(name: str) -> str:
    base, _, n = name.rpartition("-")
    return base if base and n.isdigit() else name


def _norm(g) -> str:
    """``g1846_snapshot`` with interchangeable objects by kind (see the module docs)."""
    s = json.loads(g.g1846_snapshot())
    tr = _trains(g)
    name = lambda tid: tr.get(tid, (tid, None))[0]  # noqa: E731
    for c in list((s.get("corps") or {}).values()) + list((s.get("minors") or {}).values()):
        if isinstance(c.get("shares"), list):
            c["shares"] = sorted([pct, owner, pres] for _sid, pct, owner, pres in c["shares"])
        if isinstance(c.get("tr"), list):
            c["tr"] = sorted(name(t) for t in c["tr"])
    s.pop("shares_order", None)
    s["depot"] = [name(t) for t in s.get("depot") or []]
    s["depot_head"] = sorted(
        ("d:" + name(t[2:])) if isinstance(t, str) and t.startswith("d:") else name(t)
        for t in s.get("depot_head") or []
    )
    s["unbuyable_trains"] = sorted(name(t) for t in s.get("unbuyable_trains") or [])
    if isinstance(s.get("tiles"), dict):
        s["tiles"] = {
            h: (lambda v: f"{_tile_name(v.rpartition('@')[0])}@{v.rpartition('@')[2]}")(v) if isinstance(v, str) else v
            for h, v in s["tiles"].items()
        }
    return json.dumps(s, sort_keys=True)


def _index_miss(misses: list, *entry) -> None:
    """Keep up to 40 index-level misses (``entry[3]`` names the kind), apart from the generator's 40."""
    if sum(1 for m in misses if isinstance(m[3], str) and m[3].startswith("index")) < 40:
        misses.append(entry)


def check_index(g, snap: dict, action: dict, stats: collections.Counter, misses: list, gid, i, apply_check: bool):
    """One decision against the indexed legal moves (exactly one index, decode, apply)."""
    rows = json.loads(g.rl_legal_moves_json("rules"))
    titled = set(g.rl_legal_indices())
    if action["type"] == "run_routes":
        hits = [r for r in rows if r["wire"]["type"] == "run_routes"]
    else:
        hits = [r for r in rows if index_matches(g, snap, r, action)]
    if len(hits) != 1:
        kind = "index_missing" if not hits else "index_ambiguous"
        stats[kind] += 1
        _index_miss(misses, gid, i, action, kind, [(r["block"], r["wire"]) for r in (hits or rows)][:12])
        return
    row = hits[0]
    idx = row["index"]
    stats[f"index_block:{row['block'].split(':')[0]}"] += 1
    if idx not in titled:
        stats["index_policy"] += 1
    if action["type"] == "run_routes":
        stats["index_exact"] += 1
        return
    price = action.get("price") if row["range"] else None
    want = dict(row["wire"], **({"price": price} if price is not None else {}))
    got = json.loads(g.rl_decode_index(idx, price, "rules"))
    if got != want:
        stats["index_decode_mismatch"] += 1
        _index_miss(misses, gid, i, action, "index_decode_mismatch", got, want)
        return
    if apply_check:
        by_human = g.pickle_clone()
        human = {k: v for k, v in action.items() if k != "auto_actions"}
        by_human.process_action(human)
        by_index = g.pickle_clone()
        by_index.rl_apply_index(idx, price, "rules")
        if _norm(by_human) != _norm(by_index):
            stats["index_apply_mismatch"] += 1
            a, b = _norm(by_human), _norm(by_index)
            k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            ctx = (a[max(0, k - 150) : k + 150], b[max(0, k - 150) : k + 150])
            _index_miss(misses, gid, i, action, "index_apply_mismatch", *ctx)
            return
    stats["index_exact"] += 1


def check_game(game: dict, stats: collections.Counter, misses: list, index: bool = False, apply_check: bool = True):
    def on_action(g, i, action):
        if not g.g1846_round_ported() or g.finished:
            raise Stop()
        snap = json.loads(g.g1846_snapshot())
        stats["decisions"] += 1
        stats[f"type:{snap['round']}:{action['type']}"] += 1
        if action["type"] == "run_routes":
            stats["runs"] += 1
            if index:
                check_index(g, snap, action, stats, misses, game.get("id"), i, apply_check)
            return
        moves = json.loads(g.g1846_legal_moves_json("rules"))
        n = sum(1 for m in moves if matches(snap, m, action))
        if n == 1:
            stats["matched"] += 1
            if index:
                check_index(g, snap, action, stats, misses, game.get("id"), i, apply_check)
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


def check_path(p: str, index: bool = False, apply_check: bool = True):
    stats: collections.Counter = collections.Counter()
    misses: list = []
    check_game(json.load(open(p)), stats, misses, index, apply_check)
    stats["games"] += 1
    return stats, misses


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json", help="write the counts and misses here")
    ap.add_argument("--index", action="store_true", help="also check 1846's RL layout (see the module docs)")
    ap.add_argument("--no-apply-check", action="store_true", help="--index: skip the apply-by-index state check")
    args = ap.parse_args()
    from functools import partial

    check = partial(check_path, index=args.index, apply_check=not args.no_apply_check)
    paths = [str(p) for p in sorted(Path(args.games_dir).glob("*.json"))[: args.limit]]
    stats: collections.Counter = collections.Counter()
    misses: list = []
    if args.jobs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.jobs) as pool:
            parts = pool.map(check, paths, chunksize=4)
    else:
        parts = [check(p) for p in paths]
    for st, mi in parts:
        stats.update(st)
        misses.extend(mi)
    is_index = lambda m: isinstance(m[3], str) and m[3].startswith("index")  # noqa: E731
    misses = [m for m in misses if not is_index(m)][:40] + [m for m in misses if is_index(m)][:40]
    for m in [m for m in misses if not is_index(m)][:10] + [m for m in misses if is_index(m)][:20]:
        print("MISS", json.dumps(m, default=str)[:600])
    print(json.dumps(dict(sorted(stats.items()))))
    if args.json:
        json.dump({"stats": stats, "misses": misses}, open(args.json, "w"), indent=1, default=str)
    bad = (
        "unmatched",
        "ambiguous",
        "replay_errors",
        "index_missing",
        "index_ambiguous",
        "index_decode_mismatch",
        "index_apply_mismatch",
    )
    return 0 if all(stats[k] == 0 for k in bad) else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
