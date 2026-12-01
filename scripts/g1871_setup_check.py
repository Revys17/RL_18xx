"""1871 setup, auction and first stock round check: engine-rs's state of a recorded game at its start, after every
action of the initial auction, once the auction has ended, after every action of the first stock round, and at the
first stock round's end (the operating round's start, before its setup: the engine stops there with
`g1871_park_at_operating_round`), field by field against the REAL Ruby engine's (tobymao/18xx master, 1871's
reference; scripts/g1871_ruby_setup.rb dumps it).

    # Ruby's side, once per set of games (the site's image over the tobymao clone, no network, read-only mounts):
    docker run --rm --network none -e ENGINE_LOG_LEVEL=3 -v <tobymao clone>:/18xx:ro \\
        -v $PWD/scripts:/probe:ro -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \\
        sh -c 'ruby /probe/g1871_ruby_setup.rb /out/setup.jsonl /games/*.json'
    # engine-rs's side, compared:
    uv run python scripts/g1871_setup_check.py --ruby <out dir>/setup.jsonl --games-dir <games dir>

The engine is built the way the replay harness builds it (tests/title_replay_harness.py: seats 1..N in recorded
order, Ruby's seed by `game_seed`, the recorded optional rules) and fed the harness's `ruby_filtered_actions`, one
file action at a time. Compared (`FIELDS`): round, step, acting entity, turn, the round counter, phase, the players
(order, cash, passed), the stock round's pass order, the Union Bank (cash, shares), the bank, the cert limit, the
companies (Ruby's order, value, revenue, owner, closed), each player's companies, the piles, the auction (the unsold
companies in order, the company up, the auctioneer, the two bidders, the receiver, the bids), Ruby's corporation
order with the Mainline, the Shortline and the random corporation, the PEIR's share maps and shares, every
corporation (price and cell with its place in the stack, par, cash, floated, ipoed, closed, president, name, float
percent, capitalization, tokens, trains, companies, certificates with Ruby's ids, percents, owners, president flag and
buyable flag, `share_holders`), the tranches, the par prices, every city's tokens and reservations, the blockers, the
depot, Ruby's RNG state (`@rand`: every draw counted), the map as built (at action 0 only); and the stock round's
state: the priority deal, the last to act, the Union Bank's purchase this round, the turn's actions
(`current_actions`), what each holder sold this round (`players_sold`), each corporation's `operated?`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.title_replay_harness import game_seed, ruby_filtered_actions  # noqa: E402

FIELDS = (
    "map", "round", "round_num", "step", "ent", "turn", "round_counter", "phase", "players", "order", "pass_order",
    "ub", "bank", "cert_limit", "companies", "player_companies", "piles", "auction", "corporations", "mainline",
    "shortline", "random_corporation", "peir_corporation_shares", "peir_company_shares", "peir_shares", "corps",
    "tranches", "current_tranch_index", "par_prices", "city_tokens", "reservations", "blockers", "depot", "rand",
    "finished", "priority", "last_to_act", "bank_bought", "current_actions", "players_sold",
)

def diff_states(rs: dict, rb: dict, rules: list[str]) -> list[str]:
    """The fields where the two snapshots differ (corporations and the auction key by key)."""
    out = []
    for f in FIELDS:
        if f not in rb or (f == "map" and rb.get("map") is None):
            continue
        a, b = rs.get(f), rb.get(f)
        if f in ("corps", "auction") and isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                ak, bk = a.get(k), b.get(k)
                if f == "corps" and isinstance(ak, dict) and isinstance(bk, dict):
                    # (the fields Ruby's setup rows have)
                    ak = {x: ak.get(x) for x in bk}
                if ak != bk:
                    out.append(f"{f}.{k}: rs={json.dumps(a.get(k))[:220]} rb={json.dumps(b.get(k))[:220]}")
        elif a != b:
            out.append(f"{f}: rs={json.dumps(a)[:220]} rb={json.dumps(b)[:220]}")
    return out


def _actions_with_fids(game: dict) -> list[dict]:
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a.get("id")
        for au in a.get("auto_actions") or []:
            au["_fid"] = a.get("id")
    return ruby_filtered_actions(raw, mark_auto=True)


def compare_game(game: dict, ruby_row: dict) -> list[str]:
    """Differences between engine-rs and Ruby for one game: at action 0, after each auction action, once the
    auction has ended, after each action of the first stock round, and at its end."""
    import engine_rs

    if ruby_row.get("crash"):
        return [f"ruby: {ruby_row['crash']}"]
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    players = {i + 1: f"Player {i + 1}" for i in range(len(game["players"]))}
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rust = engine_rs.BaseGame.new_titled(game["title"], players, rules or None, game_seed(game))
    rust.g1871_park_at_operating_round(True)
    problems = [f"initial {d}" for d in diff_states(json.loads(rust.g1871_snapshot(True)), ruby_row["initial"], rules)]
    targets = {r["fid"]: r for r in ruby_row.get("auction") or []}
    auction_last = ruby_row.get("auction_last_fid")
    if auction_last is not None:
        targets[auction_last] = ruby_row["after_auction"]
    targets.update({r["fid"]: r for r in ruby_row.get("stock") or []})
    last = ruby_row.get("stock_last_fid")
    if last is not None:
        targets[last] = ruby_row["sr_end"]
    elif ruby_row.get("stock"):
        last = ruby_row["stock"][-1]["fid"]
    else:
        last = auction_last
    if not targets:
        return problems
    acts = _actions_with_fids(game)
    for i, action in enumerate(acts):
        fid = action.pop("_fid")
        action.pop("_auto", None)
        if last is not None and fid > last:
            break
        if action.get("entity_type") == "player":
            action["entity"] = action["user"] = seat[action["entity"]]
        # (a player named by `borrow_from` / `purchase_for`, renumbered as the entity is; -1 is the Union Bank)
        for k in ("borrow_from", "purchase_for"):
            if action.get(f"{k}_type") == "player" and action.get(k) in seat:
                action[k] = seat[action[k]]
        try:
            rust.process_action(action)
        except BaseException as exc:  # noqa: BLE001 -- incl. pyo3 panics; the report says which action
            return problems + [f"@{fid} rust rejects {action.get('type')}: {str(exc)[:160]}"]
        if i + 1 < len(acts) and acts[i + 1].get("_fid") == fid:
            continue
        if fid in targets:
            where = (
                "sr end" if fid == ruby_row.get("stock_last_fid") else "after auction" if fid == auction_last else f"@{fid}"
            )
            problems += [f"{where} {d}" for d in diff_states(json.loads(rust.g1871_snapshot()), targets[fid], rules)]
            if problems:
                # the first diverging action is enough
                return problems
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ruby", required=True, nargs="+", help="g1871_ruby_setup.rb's JSONL file(s)")
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", help="write {file: [differences]} here")
    args = ap.parse_args()
    rows = [json.loads(line) for p in args.ruby for line in open(p)]
    summary = {"games": 0, "equal": 0, "differ": 0, "ruby_raises": 0, "auction_ended": 0, "auction_actions": 0,
               "sr1_ended": 0, "sr1_actions": 0}
    by_players: dict[int, list[int]] = {}
    by_rules: dict[str, list[int]] = {}
    out = {}
    for row in rows:
        game = json.load(open(Path(args.games_dir) / row["file"]))
        summary["games"] += 1
        if row.get("crash"):
            summary["ruby_raises"] += 1
            out[row["file"]] = [f"ruby: {row['crash']}"]
            continue
        if row.get("exception"):
            # Ruby rejects an auction action: the states up to it are still compared
            summary["ruby_raises"] += 1
        summary["auction_actions"] += len(row.get("auction") or []) + (1 if row.get("auction_last_fid") else 0)
        if row.get("after_auction") is not None:
            summary["auction_ended"] += 1
        summary["sr1_actions"] += len(row.get("stock") or []) + (1 if row.get("stock_last_fid") else 0)
        if row.get("sr_end") is not None:
            summary["sr1_ended"] += 1
        probs = compare_game(game, row)
        n = len(game["players"])
        rk = "+".join(sorted((game.get("settings") or {}).get("optional_rules") or [])) or "base"
        by_players.setdefault(n, [0, 0])
        by_rules.setdefault(rk, [0, 0])
        if probs:
            summary["differ"] += 1
            by_players[n][1] += 1
            by_rules[rk][1] += 1
            out[row["file"]] = probs
            print(f"{row['file']} ({n}p {rk}): {len(probs)} differences")
            for p in probs[: (20 if args.verbose else 3)]:
                print("   ", p)
        else:
            summary["equal"] += 1
            by_players[n][0] += 1
            by_rules[rk][0] += 1
    print(summary)
    print("by players (equal, differ):", dict(sorted(by_players.items())))
    print("by rules (equal, differ):", dict(sorted(by_rules.items())))
    if args.json:
        json.dump({"summary": summary, "by_players": by_players, "by_rules": by_rules, "differences": out},
                  open(args.json, "w"), indent=1)
    return 0 if summary["differ"] == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
