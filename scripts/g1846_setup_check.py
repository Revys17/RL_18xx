"""1846 setup and draft check: engine-rs's state of a recorded game at its start, after every action of the draft,
and once the draft has ended, field by field against the REAL Ruby engine's (the site's fork;
scripts/g1846_ruby_setup.rb dumps it).

    # Ruby's side, once per set of games (the site's image, no network, read-only mounts):
    docker run --rm --network none -e ENGINE_LOG_LEVEL=3 -v ~/workspace/18xx-next:/18xx:ro \\
        -v $PWD/scripts:/probe:ro -v <games dir>:/games:ro -v <out dir>:/out 18xx_rack:dev \\
        sh -c 'ruby /probe/g1846_ruby_setup.rb /out/setup.jsonl /games/*.json'
    # engine-rs's side, compared:
    uv run python scripts/g1846_setup_check.py --ruby <out dir>/setup.jsonl --games-dir <games dir>

The engine is built the way the replay harness builds it (tests/title_replay_harness.py: seats 1..N in recorded
order, Ruby's seed by `game_seed`, the recorded optional rules) and fed the harness's `ruby_filtered_actions`, one
file action at a time. Compared (`FIELDS`): round, step, acting entity, turn, phase, the players (order, cash, passed),
the bank, the cert limit, the companies (Ruby's order, value, price, owner, closed), each player's companies, the
draft (the deck in order, every player's picks, the draw size), the removals (and their draws as Ruby logged them),
the corporations in play (price, cash, floated, owner, tokens, trains, certificates with Ruby's ids, percents and
owners, abilities), the removed corporations' blocking tokens, the minors (owner, cash, floated, trains, tokens),
`@_shares`' order, the market, the par prices, the depot, the unbuyable trains, every city's tokens and
reservations, the icons, Ruby's RNG state (`@rand`: every draw counted), and the map as built (at action 0 only).

The icons: MRI keeps every icon at setup (a String looked up in ABILITY_ICONS' Symbol keys, a Symbol compared with a
String) while Opal removes the removed companies' icons; the engine follows Opal (`g1846_remove_icons`), so Ruby's
icons are compared after `opal_icons` applies Opal's removals to them. No rule reads these icons.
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
    "map", "round", "round_num", "step", "ent", "turn", "phase", "operating_rounds", "round_counter", "players",
    "order", "bank", "bank_broken", "cert_limit", "companies", "player_companies", "draft", "removals",
    "removal_log", "corporations", "corps", "removed_corps", "minors", "shares_order", "market", "par_prices",
    "depot", "unbuyable_trains", "city_tokens", "reservations", "tile_reservations", "icons", "rand", "finished",
)

# G1846's ABILITY_ICONS and the hexes of each company's icon ability (the orange group's tile_lay, the blue
# group's assign_hexes): what Opal's `remove_icons` takes off the map when the company is removed at setup.
ABILITY_ICONS = {"SC": "port", "MPC": "meat", "LSL": "lsl", "BT": "boom", "LM": "lm", "IC": "ic"}
ICON_HEXES = {
    "LSL": ["D14", "E17"], "LM": ["H12", "G13"],
    "SC": ["B8", "C5", "D14", "I1", "G19"], "MPC": ["I1", "D6"], "BT": ["H12"],
}


def opal_icons(mri_icons: dict, removals: list[str], first_ed: bool) -> dict:
    """Ruby's (MRI's) icons with Opal's setup removals applied: first_ed's Boomtown and Little Miami icons, and each
    removed company's ability icons."""
    out = {h: list(v) for h, v in mri_icons.items()}
    drops = []
    if first_ed:
        drops += [(["H12"], "boom"), (["H12", "G13"], "lm")]
    for r in removals:
        if r in ICON_HEXES:
            drops.append((ICON_HEXES[r], ABILITY_ICONS[r]))
    for hexes, name in drops:
        for h in hexes:
            if h in out:
                out[h] = [i for i in out[h] if i != name]
    return {h: v for h, v in out.items() if v}


def diff_states(rs: dict, rb: dict, rules: list[str]) -> list[str]:
    """The fields where the two snapshots differ (corporations, minors and the draft key by key)."""
    out = []
    rb = dict(rb)
    if "icons" in rb:
        rb["icons"] = opal_icons(rb["icons"], rb.get("removals", []), "first_ed" in rules)
    for f in FIELDS:
        if f not in rb or (f == "map" and rb.get("map") is None):
            continue
        a, b = rs.get(f), rb.get(f)
        if f in ("corps", "minors", "draft", "removed_corps") and isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                ak, bk = a.get(k), b.get(k)
                if f == "corps" and isinstance(ak, dict) and isinstance(bk, dict):
                    # (the fields Ruby's setup rows have; the snapshot's later fields — the stock round's
                    # `holders` and `cell` — are scripts/ruby_diff.py's)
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


def compare_game(game: dict, ruby_row: dict, stop_after_draft: bool = True) -> list[str]:
    """Differences between engine-rs and Ruby for one game: at action 0, after each draft action, and once the draft
    has ended."""
    import engine_rs

    if ruby_row.get("crash"):
        return [f"ruby: {ruby_row['crash']}"]
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    players = {i + 1: f"Player {i + 1}" for i in range(len(game["players"]))}
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rust = engine_rs.BaseGame.new_titled(game["title"], players, rules or None, game_seed(game))
    problems = [f"initial {d}" for d in diff_states(json.loads(rust.g1846_snapshot()), ruby_row["initial"], rules)]
    targets = {r["fid"]: r for r in ruby_row.get("draft") or []}
    last = ruby_row.get("draft_last_fid")
    if last is not None:
        targets[last] = ruby_row["after_draft"]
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
        try:
            rust.process_action(action)
        except BaseException as exc:  # noqa: BLE001 -- incl. pyo3 panics; the report says which action
            return problems + [f"@{fid} rust rejects {action.get('type')}: {str(exc)[:160]}"]
        if i + 1 < len(acts) and acts[i + 1].get("_fid") == fid:
            continue
        if fid in targets:
            where = "after draft" if fid == last else f"@{fid}"
            problems += [f"{where} {d}" for d in diff_states(json.loads(rust.g1846_snapshot()), targets[fid], rules)]
            if problems and where != "after draft":
                # the first diverging action is enough
                return problems
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ruby", required=True, nargs="+", help="g1846_ruby_setup.rb's JSONL file(s)")
    ap.add_argument("--games-dir", required=True)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--json", help="write {file: [differences]} here")
    args = ap.parse_args()
    rows = [json.loads(line) for p in args.ruby for line in open(p)]
    summary = {"games": 0, "equal": 0, "differ": 0, "ruby_raises": 0, "draft_ended": 0, "draft_actions": 0}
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
            # Ruby rejects a draft action: the states up to it are still compared
            summary["ruby_raises"] += 1
        summary["draft_actions"] += len(row.get("draft") or []) + (1 if row.get("draft_last_fid") else 0)
        if row.get("after_draft") is not None:
            summary["draft_ended"] += 1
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
