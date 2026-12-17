"""1871's RL layout (``1871-v1``, docs/rl_descriptors.md "1871") against the recorded games.

Every recorded decision is replayed through the harness (tests/title_replay_harness.py, Ruby's filtered stream);
before it is applied, the action must match exactly one row of ``rl_legal_moves_json("rules")`` (the index API's
moves under Ruby's cross-player set):

  * offer: the same player and company; bid: the same company, the price on the row's range and grid;
  * par: the same corporation and market cell, and the same ``purchase_for`` (the Union Bank's or not);
  * buy_shares / sell_shares: the same entity (a player, the Union Bank -1, a corporation's issue, a company's
    exchange: ``entity_type``), ``purchase_for``, percent, and the first certificate's corporation and holder (the
    record may name another certificate of the same holder);
  * split: the corporation; choose: the choice (a train by its key below, the money on the row's range);
  * lay_tile: hex, tile by name, rotation; place_token: the city; dividend: the kind;
  * buy_train / discard_train / a split's train: the train's key (``rl_g1871_train_key``: holder, type, an unrun
    4+ apart): the index API keeps one train per key (``rl::g1871::rl_moves``), the record may name another; a
    buy's price on the row's range (a depot train's at its price);
  * buy_company: the company, the price on the range; purchase_train, pass, bankrupt: the entity;
  * run_routes: the mover's RunRoutes row (the router's optimum; the router check covers the runs themselves).

At the matched row, ``rl_decode_index`` must give the row back at the record's price, and ``rl_apply_index`` must
leave the state the recorded action leaves (``g1871_snapshot`` with interchangeable objects by kind: certificates as
(percent, holder, president, buyable), trains by name, tiles by name). Counted apart: "policy" (legal, one index,
outside the title's cross-player policy). ``--census`` prints where the priced rows' recorded prices fall in their
ranges (the price kinds' cells). The matching (``index_matches``) lives in the 1871 importer,
``rl18xx.agent.alphazero.generic_import_1871``, which labels the generic supervised data with it.

    uv run python scripts/g1871_completeness.py --games-dir human_games/scrape_2026_10/The_Old_Prince_1871 \\
        [--limit N] [--jobs 4] [--no-apply-check] [--json out.json] [--census]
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

from rl18xx.agent.alphazero import generic_import_1871 as gi71  # noqa: E402
from tests.title_replay_harness import ReplayError, replay_game  # noqa: E402

# The matching lives in the 1871 importer (``rl18xx.agent.alphazero.generic_import_1871``), which labels the generic
# supervised data with it (module docs there).
TYPE_ONLY = gi71.TYPE_ONLY
PRICE_KEY = gi71.PRICE_KEY
index_matches = gi71.index_matches
_tile_name = gi71.tile_name


class Stop(Exception):
    pass


def _norm(g) -> str:
    """``g1871_snapshot`` with interchangeable objects by kind (see the module docs)."""
    s = json.loads(g.g1871_snapshot())
    name = lambda tid: str(tid).rpartition("-")[0] + ("*" if str(tid).endswith("*") else "")  # noqa: E731
    for c in (s.get("corps") or {}).values():
        c["shares"] = sorted([pct, owner, pres, buyable] for _sid, pct, owner, pres, buyable in c.get("shares") or [])
        c["owner_order"] = {o: len(ids) for o, ids in (c.get("owner_order") or {}).items()}
        c["tr"] = sorted(name(t) for t in c.get("tr") or [])
    s["train_ids"] = {k: sorted(name(t) for t in v) for k, v in (s.get("train_ids") or {}).items()}
    s["depot"] = [name(t) for t in s.get("depot") or []]
    s["ub"]["shares"] = sorted(x.rpartition("_")[0] for x in s["ub"]["shares"])
    s["tiles"] = {
        h: f"{_tile_name(v.rpartition('@')[0])}@{v.rpartition('@')[2]}" if isinstance(v, str) else v
        for h, v in (s.get("tiles") or {}).items()
    }
    return json.dumps(s, sort_keys=True)


def _index_miss(misses: list, *entry) -> None:
    if len(misses) < 60:
        misses.append(entry)


def check_index(g, snap, action, stats, misses, gid, i, apply_check: bool, census: list):
    """One decision against the indexed legal moves (exactly one index, decode, apply)."""
    rows = json.loads(g.rl_legal_moves_json("rules"))
    titled = set(g.rl_legal_indices())
    if action["type"] == "run_routes":
        hits = [r for r in rows if r["wire"]["type"] == "run_routes" and str(r["wire"]["entity"]) == str(action["entity"])]
    else:
        hits = [r for r in rows if index_matches(g, snap, r, action)]
    if len(hits) != 1:
        kind = "index_missing" if not hits else "index_ambiguous"
        stats[kind] += 1
        stats[f"{kind}:{action['type']}"] += 1
        _index_miss(misses, gid, i, action, kind, [(r["block"], r["wire"], r["range"]) for r in (hits or rows)][:14])
        return
    row = hits[0]
    idx = row["index"]
    stats[f"index_block:{row['block']}"] += 1
    if idx not in titled:
        stats["index_policy"] += 1
    if action["type"] == "run_routes":
        stats["index_exact"] += 1
        return
    key = PRICE_KEY.get(action["type"])
    price = int(action[key]) if row["range"] and key else None
    if price is not None:
        census.append((row["block"], row["range"][0], row["range"][1], price))
    want = dict(row["wire"], **({key: price} if price is not None else {}))
    got = json.loads(g.rl_decode_index(idx, price, "rules"))
    if got != want:
        stats["index_decode_mismatch"] += 1
        _index_miss(misses, gid, i, action, "index_decode_mismatch", got, want)
        return
    if apply_check:
        by_human = g.pickle_clone()
        by_human.process_action({k: v for k, v in action.items() if k != "auto_actions"})
        by_index = g.pickle_clone()
        by_index.rl_apply_index(idx, price, "rules")
        a, b = _norm(by_human), _norm(by_index)
        if a != b:
            stats["index_apply_mismatch"] += 1
            k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            _index_miss(misses, gid, i, action, "index_apply_mismatch", a[max(0, k - 150) : k + 150], b[max(0, k - 150) : k + 150])
            return
    stats["index_exact"] += 1


def check_game(game: dict, stats, misses, apply_check: bool, census: list):
    def on_action(g, i, action):
        if g.finished:
            raise Stop()
        snap = json.loads(g.g1871_snapshot())
        stats["decisions"] += 1
        stats[f"type:{snap['round']}:{action['type']}"] += 1
        check_index(g, snap, action, stats, misses, game.get("id"), i, apply_check, census)

    try:
        replay_game(game, on_action=on_action)
        stats["games_whole"] += 1
    except Stop:
        stats["games_whole"] += 1
    except ReplayError as exc:
        stats["replay_errors"] += 1
        if len(misses) < 60:
            misses.append((game.get("id"), exc.step, exc.action, "replay_error", str(exc)[:200]))


def check_path(p: str, apply_check: bool = True):
    stats: collections.Counter = collections.Counter()
    misses: list = []
    census: list = []
    check_game(json.load(open(p)), stats, misses, apply_check, census)
    stats["games"] += 1
    return stats, misses, census


def print_census(census: list) -> None:
    """Where the recorded prices fall in their rows' ranges, per block."""
    by: dict = collections.defaultdict(list)
    for block, lo, hi, p in census:
        by[block].append((lo, hi, p))
    for block, xs in sorted(by.items()):
        n = len(xs)
        at_lo = sum(p == lo for lo, hi, p in xs)
        at_hi = sum(p == hi for lo, hi, p in xs)
        ladder = sum(lo <= p < lo + 20 for lo, hi, p in xs)
        mult5 = sum(p % 5 == 0 for lo, hi, p in xs)
        offs = collections.Counter(min(p - lo, 99) for lo, hi, p in xs)
        print(
            f"CENSUS {block}: n={n} at_lo={at_lo / n:.3f} at_hi={at_hi / n:.3f} within_lo+19={ladder / n:.3f} "
            f"multiple_of_5={mult5 / n:.3f} span_median={sorted(hi - lo for lo, hi, p in xs)[n // 2]} "
            f"top_offsets={offs.most_common(12)}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--json", help="write the counts, misses and the census here")
    ap.add_argument("--no-apply-check", action="store_true", help="skip the apply-by-index state check")
    ap.add_argument("--census", action="store_true", help="print the priced rows' price census")
    args = ap.parse_args()
    from functools import partial

    check = partial(check_path, apply_check=not args.no_apply_check)
    paths = [str(p) for p in sorted(Path(args.games_dir).glob("*.json"))[: args.limit]]
    stats: collections.Counter = collections.Counter()
    misses: list = []
    census: list = []
    if args.jobs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.jobs) as pool:
            parts = pool.map(check, paths, chunksize=2)
    else:
        parts = [check(p) for p in paths]
    for st, mi, ce in parts:
        stats.update(st)
        misses.extend(mi)
        census.extend(ce)
    for m in misses[:25]:
        print("MISS", json.dumps(m, default=str)[:900])
    print(json.dumps(dict(sorted(stats.items()))))
    if args.census:
        print_census(census)
    if args.json:
        json.dump({"stats": stats, "misses": misses[:200], "census": census}, open(args.json, "w"), default=str)
    bad = ("replay_errors", "index_missing", "index_ambiguous", "index_decode_mismatch", "index_apply_mismatch")
    return 0 if all(stats[k] == 0 for k in bad) else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
