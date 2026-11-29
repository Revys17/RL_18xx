"""1817 setup check: engine-rs's state of a recorded game at its start and at
the end of the initial auction, field by field against the REAL Ruby engine's
(the site's fork; scripts/g1817_ruby_setup.rb dumps it).

    # Ruby's side, once per set of games (the site's image, no network, read-only mounts):
    docker run --rm --network none -e ENGINE_LOG_LEVEL=3 -v ~/workspace/18xx-next:/18xx:ro \\
        -v $PWD/scripts:/probe:ro -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \\
        sh -c 'ruby /probe/g1817_ruby_setup.rb /out/setup.jsonl /games/*.json'
    # engine-rs's side, compared:
    uv run python scripts/g1817_setup_check.py --ruby <out dir>/setup.jsonl --games-dir <games dir>

The engine is built the way the replay harness builds it (tests/title_replay_harness.py:
seats 1..N in recorded order, Ruby's seed by `game_seed`, the recorded optional rules)
and the auction is replayed through the harness's own `replay_game`, up to the action
after which Ruby's round was no longer the auction. Compared: round, step, acting
entity, turn, phase, players (order, cash, passed), the bank, the cert limit, the
companies (Ruby's order, value, owner, closed), the pittsburgh private, the auction's
lots, pyramid, seed money and biddable lots, every corporation (price, cash, floated,
ipoed, size, ownership cap, tokens, loans, trains, certificates with Ruby's ids,
percents and owners), Ruby's `@_shares` order, the market (prices, cell types,
occupants), the par prices, the loans and interest, the depot, and the map as built (per hex:
its tile's colour, cities with slots and revenue, towns, offboards, paths, label, terrain upgrades,
neighbours and impassable edges; at action 0 only).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.title_replay_harness import replay_game, ruby_filtered_actions  # noqa: E402

# True since the stock round's stage (G1817::Step::BuySellParShares ported): the auction's end is compared even
# where the auction's last action carries the stock round's programmed passes (226024, 259306).
STOCK_ROUND_PORTED = True

FIELDS = (
    "map", "round", "round_num", "step", "ent", "turn", "phase", "operating_rounds", "players", "bank", "cert_limit",
    "companies", "pittsburgh_private", "auction", "corps", "shares_order", "market", "par_prices", "loans", "depot",
    "finished",
)


def diff_states(rs: dict, rb: dict) -> list[str]:
    """The fields where the two snapshots differ (corporations and auction keys one by one)."""
    out = []
    for f in FIELDS:
        a, b = rs.get(f), rb.get(f)
        if f in ("corps", "auction") and isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if a.get(k) != b.get(k):
                    out.append(f"{f}.{k}: rs={json.dumps(a.get(k))[:200]} rb={json.dumps(b.get(k))[:200]}")
        elif a != b:
            out.append(f"{f}: rs={json.dumps(a)[:200]} rb={json.dumps(b)[:200]}")
    return out


def _auction_actions(game: dict, last_fid: int) -> tuple[int, bool]:
    """How many of the harness's filtered actions come up to and including file action `last_fid`, and whether
    that action carries auto actions (the server's programmed passes of the round after the auction, which
    Ruby's state at `last_fid` includes)."""
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a.get("id")
        for au in a.get("auto_actions") or []:
            au["_fid"] = a.get("id")
    acts = ruby_filtered_actions(raw, mark_auto=True)
    n = sum(1 for a in acts if a["_fid"] <= last_fid)
    autos = any(a.get("_auto") and a["_fid"] == last_fid for a in acts)
    return n, autos


def compare_game(game: dict, ruby_row: dict) -> list[str]:
    """Differences between engine-rs and Ruby for one game: at action 0, and after the auction."""
    import engine_rs

    from tests.title_replay_harness import game_seed

    problems = []
    if ruby_row.get("crash") or ruby_row.get("exception"):
        return [f"ruby: {ruby_row.get('crash') or ruby_row.get('exception')}"]
    players = {i + 1: f"Player {i + 1}" for i in range(len(game["players"]))}
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    rust = engine_rs.BaseGame.new_titled(game["title"], players, rules or None, game_seed(game))
    problems += [f"initial {d}" for d in diff_states(json.loads(rust.g1817_snapshot()), ruby_row["initial"])]
    if ruby_row.get("after_auction") is None:
        return problems
    n, autos = _auction_actions(game, ruby_row["auction_last_fid"])
    if autos and not STOCK_ROUND_PORTED:
        # Ruby's state after the auction's last action includes that action's auto actions: programmed passes
        # in the stock round, which the stock round's stage replays.
        return problems + ["deferred: the auction's last action carries stock-round auto actions"]
    held = {}

    def grab(r, _i, _a):
        held["rust"] = r

    try:
        replay_game(game, max_actions=n, on_action=grab)
    except Exception as exc:  # noqa: BLE001 -- the report says which action
        return problems + [f"auction replay: {exc}"]
    rust = held.get("rust", rust)
    problems += [f"after auction {d}" for d in diff_states(json.loads(rust.g1817_snapshot()), ruby_row["after_auction"])]
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ruby", required=True, help="g1817_ruby_setup.rb's JSONL")
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", help="write {file: [differences]} here")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.ruby)]
    summary = {"games": 0, "equal": 0, "differ": 0, "ruby_raises": 0}
    by_players: dict[int, list[int]] = {}
    out = {}
    for row in rows:
        game = json.load(open(Path(args.games_dir) / row["file"]))
        summary["games"] += 1
        if row.get("crash") or row.get("exception"):
            summary["ruby_raises"] += 1
            out[row["file"]] = [f"ruby: {row.get('crash') or row.get('exception')}"]
            continue
        probs = compare_game(game, row)
        n = len(game["players"])
        by_players.setdefault(n, [0, 0])
        deferred = [p for p in probs if p.startswith("deferred:")]
        if deferred:
            summary["after_auction_deferred"] = summary.get("after_auction_deferred", 0) + 1
            out.setdefault(row["file"], []).extend(deferred)
            probs = [p for p in probs if not p.startswith("deferred:")]
        if probs:
            summary["differ"] += 1
            by_players[n][1] += 1
            out[row["file"]] = probs
            print(f"{row['file']} ({n}p): {len(probs)} differences")
            for p in probs[: (20 if args.verbose else 3)]:
                print("   ", p)
        else:
            summary["equal"] += 1
            by_players[n][0] += 1
    print(summary)
    print("by players (equal, differ):", dict(sorted(by_players.items())))
    if args.json:
        json.dump({"summary": summary, "by_players": by_players, "differences": out}, open(args.json, "w"), indent=1)
    return 0 if summary["differ"] == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
