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
    uv run python scripts/g1846_completeness.py --games-dir ... --index --ruby-timing   # as the importer replays them

``--ruby-timing`` replays every game with ``issue_until_dividends`` (the engine's optional rule for Ruby's issue /
redeem timing, which the records followed; without it the generator, which follows the printed rule 6.2 by default,
misses every issue or redemption after the corporation's lay, station or run).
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

from rl18xx.agent.alphazero import generic_import_1846 as gi46  # noqa: E402
from tests.title_replay_harness import ReplayError, replay_game  # noqa: E402


class Stop(Exception):
    pass


# The matching lives in the 1846 importer (``rl18xx.agent.alphazero.generic_import_1846``), which labels the generic
# supervised data with it (module docs there).
matches = gi46.matches
index_matches = gi46.index_matches
_trains = gi46.trains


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


def check_game(
    game: dict,
    stats: collections.Counter,
    misses: list,
    index: bool = False,
    apply_check: bool = True,
    ruby_timing: bool = False,
):
    if ruby_timing:  # the engine's optional rule for Ruby's issue timing, as the importer replays the games
        settings = dict(game.get("settings") or {})
        rules = list(settings.get("optional_rules") or [])
        settings["optional_rules"] = rules + [r for r in gi46.import_rules() if r not in rules]
        game = dict(game, settings=settings)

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


def check_path(p: str, index: bool = False, apply_check: bool = True, ruby_timing: bool = False):
    stats: collections.Counter = collections.Counter()
    misses: list = []
    check_game(json.load(open(p)), stats, misses, index, apply_check, ruby_timing)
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
    ap.add_argument(
        "--ruby-timing", action="store_true",
        help="replay every game with the engine's optional rule issue_until_dividends (Ruby's issue timing, which the "
        "records followed; the importer's replay: titles.TitleSpec.import_rules)",
    )
    args = ap.parse_args()
    from functools import partial

    check = partial(check_path, index=args.index, apply_check=not args.no_apply_check, ruby_timing=args.ruby_timing)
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
