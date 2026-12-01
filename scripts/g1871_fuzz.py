"""Random-walk fuzzing of the 1871 legal-move generator through the WIRE path, recording each game as an
18xx.games-style JSON for a Ruby replay (scripts/g1846_fuzz.py's pattern; docs/RUST_PORT_1817_1871_1846.md "13. Port
log (1871)").

Every decision: the engine enumerates its legal moves as 18xx.games action dicts (``g1871_legal_moves_json``), the
driver picks one (non-pass moves favoured, or with ``--pick long`` trains and payouts favoured and no voluntary
bankruptcy; a ranged move's price inside its range) and sends the dict back through
``process_action``. A walk fails on an exception, a rejected generated move, a Ruby leniency taken by a generated move,
or a state of a ported round with no moves; it stops where the generator stops (the operating round, a later stage:
the engine parks at its start, ``g1871_park_at_operating_round``, so the stock round's last move is recorded) or after
``--moves`` moves; with ``--full`` the walks play whole games (every round, the operating round's moves and the
split's; a run's wire leaves its revenues out, so Ruby prices it: scripts/ruby_shims.rb's 1871 entry). Each walk is
written to ``--out``/<name>.json (players 1..N, seed and optional rules in settings) so

    uv run python scripts/ruby_diff.py --title 1871 --ruby-repo <tobymao clone> --corpus-dir <out> <out>

replays it in Ruby (tobymao/18xx master): a Ruby rejection or a state divergence there is a generator soundness bug
(a move our engine accepts that Ruby refuses) or an engine divergence. (ruby_diff's engine does not park, so it
refuses the stock round's last move: "no divergence before rust rejects" at that move is a full agreement.)

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1871_fuzz.py --players 3 4 --seeds 1-50 --out logs/fuzz/1871

Rule sets: ``base`` (the code's readings) and ``bid5`` (``pdf_bid_multiple_of_5``: its bids are a subset of the
code's, so Ruby, which has no 1871 options, replays them as they are), the default; and ``emr``
(``pdf_emr_treasury_first``, the printed rules' forced-buy order: the company's whole treasury, the site's
"Emergency Issue", then the president's sales, contribution or bankruptcy -- a subset of what Ruby takes, so Ruby
replays those walks as they are too). The printed rules' tie-breaks change what Ruby does, so their walks are the
in-crate fuzz's only.

Picks: ``random`` (non-pass moves favoured), ``shares`` (the stock round's Union Bank purchases and exchanges),
``long`` (whole games that last), ``split`` (``long``, and a split whenever one may be made, and during a split the
companies' exchanges: Ruby's acceptance of the exchanges the generator offers beside the split's choices) and
``treasury`` (``long``, and a company's own emergency sale whenever it is offered).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine_rs  # noqa: E402

TITLE = "The Old Prince 1871"
RULE_SETS = {"base": [], "bid5": ["pdf_bid_multiple_of_5"], "emr": ["pdf_emr_treasury_first"]}
DEFAULT_RULE_SETS = ["base", "bid5"]
LONG_WEIGHTS = {"buy_train": 3.0, "sell_shares": 0.05, "bankrupt": 0.0, "par": 0.3, "split": 0.5, "pass": 0.4}


def pick(moves: list[dict], rng: random.Random, style: str) -> dict:
    by: dict[str, list[dict]] = {}
    for m in moves:
        key = m["wire"]["type"] + ("/ub" if m["wire"].get("purchase_for") == -1 else "")
        by.setdefault(key, []).append(m)
    if style == "split":
        # the split's exchanges: a split whenever one may be made, a company's exchange during one
        splitting = by.get("choose")
        exchanges = [m for m in by.get("buy_shares", []) if m["wire"].get("entity_type") == "company"]
        if by.get("split") and rng.random() < 0.6:
            return finish(rng.choice(by["split"]), rng)
        if splitting and exchanges and rng.random() < 0.5:
            return finish(rng.choice(exchanges), rng)
        style = "long"
    if style == "treasury":
        # a company's own emergency sale (its treasury) whenever it is offered
        own = [m for m in by.get("sell_shares", []) if m["wire"].get("entity_type") == "corporation"]
        if own and rng.random() < 0.7:
            return finish(rng.choice(own), rng)
        style = "long"
    if style == "long":
        # whole games that last: trains and payouts favoured, sales rare, never a voluntary bankruptcy (a forced
        # one, the only move left, still happens) -- about one walk in four reaches the D's end
        def weight(m: dict) -> float:
            w = m["wire"]
            if w["type"] == "dividend":
                return 3.0 if w.get("kind") == "payout" else 0.2
            return LONG_WEIGHTS.get(w["type"], 1.0)

        weights = [weight(m) for m in moves]
        m = rng.choices(moves, weights=weights)[0] if sum(weights) > 0 else rng.choice(moves)
    elif style == "shares":
        # the stock round: the Union Bank's purchases and exchanges often, buys most of the time
        r = rng.random()
        for kind, odds in (("buy_shares/ub", 0.3), ("buy_shares", 0.8)):
            if by.get(kind) and r < odds:
                m = rng.choice(by[kind])
                break
        else:
            m = rng.choice(moves)
    else:
        non_pass = [m for m in moves if m["wire"]["type"] != "pass"]
        m = rng.choice(non_pass) if non_pass and rng.random() < 0.8 else rng.choice(moves)
    return finish(m, rng)


def finish(m: dict, rng: random.Random) -> dict:
    """The move's wire, a ranged move at a price in its range."""
    wire = dict(m["wire"])
    if m["range"]:
        lo, hi, step = m["range"]
        k = (hi - lo) // max(step, 1)
        r = rng.random()
        v = lo if r < 0.5 else lo + k * step if r < 0.55 else lo + rng.randint(0, min(k, 12)) * step
        # (the split's money is the choice itself)
        wire["choice" if wire["type"] == "choose" else "price"] = v
    return wire


def walk(
    players: int, seed: int, rules: list[str], max_moves: int, policy: str | None, style: str, full: bool = False
) -> dict:
    ids = {i + 1: f"Player {i + 1}" for i in range(players)}
    g = engine_rs.BaseGame.new_titled(TITLE, ids, rules or None, seed)
    if not full:
        g.g1871_park_at_operating_round(True)
    rng = random.Random(seed * 1_000_003 + players)
    actions: list[dict] = []
    error = None
    stop = "cut"
    for n in range(max_moves):
        if g.finished:
            stop = "finished"
            break
        if not g.g1871_round_ported():
            stop = "not ported: " + json.loads(g.g1871_snapshot())["round"]
            break
        try:
            moves = json.loads(g.g1871_legal_moves_json(policy))
        except BaseException as exc:  # noqa: BLE001 -- incl. pyo3 panics
            error = f"move {n}: generator raised {exc!r}"
            break
        if not moves:
            error = f"move {n}: no legal moves ({g.g1871_snapshot()[:300]})"
            break
        wire = pick(moves, rng, style)
        wire["id"] = len(actions) + 1
        try:
            g.process_action(dict(wire))
        except BaseException as exc:  # noqa: BLE001
            error = f"move {n}: generated move rejected: {json.dumps(wire)[:300]}: {exc}"
            break
        if g.g1871_leniencies():
            error = f"move {n}: a generated move took a Ruby leniency: {g.g1871_leniencies()}"
            break
        actions.append(wire)
    return {
        "game": {
            "id": f"fuzz{style}{players}p{seed}",
            "title": TITLE,
            "status": "finished" if g.finished else "active",
            "settings": {"seed": seed, "optional_rules": rules},
            "players": [{"id": pid, "name": name} for pid, name in ids.items()],
            "result": {str(pid): v for pid, v in g.result().items()},
            "actions": actions,
        },
        "error": error,
        "stop": stop,
        "moves": len(actions),
        "types": sorted({a["type"] + ("/ub" if a.get("purchase_for") == -1 else "")
                         + ("/co" if a.get("entity_type") == "company" else "") for a in actions}),
    }


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--players", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--moves", type=int, default=3000)
    ap.add_argument("--rules", nargs="+", choices=sorted(RULE_SETS), default=DEFAULT_RULE_SETS)
    ap.add_argument("--out", default=None, help="directory for the recorded games")
    ap.add_argument("--pick", choices=["random", "shares", "long", "split", "treasury"], default="random")
    ap.add_argument("--full", action="store_true",
                    help="whole games (every round, to the game's end or --moves), not parked at the operating round")
    ap.add_argument("--policy", choices=["title", "rules", "restricted", "both"], default="both",
                    help="cross-player policy: the title's, the rules' (all Ruby allows), none, or both by seed parity")
    args = ap.parse_args()
    out = Path(args.out) if args.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    failures = 0
    for players in args.players:
        for seed in parse_seeds(args.seeds):
            for rname in args.rules:
                if args.policy == "both":
                    policy = "rules" if seed % 2 else None
                else:
                    policy = None if args.policy == "title" else args.policy
                rep = walk(players, seed, RULE_SETS[rname], args.moves, policy, args.pick, args.full)
                style = ("" if args.pick == "random" else f"_{args.pick}") + ("_full" if args.full else "")
                name = f"fuzz{style}_{players}p_s{seed}_{rname}{'_rules' if policy == 'rules' else ''}"
                if out:
                    (out / f"{name}.json").write_text(json.dumps(rep["game"]))
                status = "ERROR " + rep["error"] if rep["error"] else rep["stop"]
                print(f"{name}: {rep['moves']} moves {rep['types']}, {status}", flush=True)
                failures += bool(rep["error"])
    print(f"{failures} failing walks")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
