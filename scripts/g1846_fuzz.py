"""Random-walk fuzzing of the 1846 legal-move generator through the WIRE path, recording each game as an
18xx.games-style JSON for a Ruby replay (scripts/g1817_fuzz.py's pattern; docs/RUST_PORT_1817_1871_1846.md "Port log
(1846)").

Every decision: the engine enumerates its legal moves as 18xx.games action dicts (``g1846_legal_moves_json``), the
driver picks one (non-pass moves favoured; a ranged move's price inside its range) and sends the dict back through
``process_action``. A walk fails on an exception, a rejected generated move, or a state of a ported round with no
moves; it stops where the generator stops (``g1846_round_ported``: the operating round's stage is not ported yet), at
a move Ruby cannot follow (``g1846_ruby_dead_end``: the engine went on by the printed rules, so Ruby's replay differs
at that last move) or after ``--moves`` moves. ``--pick shares`` trades often in the stock round (par, buys, sales by presidents and
others, so prices move, presidencies change, corporations reach the close cell and sell out). Each walk is written to
``--out``/<name>.json (players 1..N, seed and optional rules in settings) so

    uv run python scripts/ruby_diff.py --title 1846 --ruby-repo ~/workspace/18xx-next --corpus-dir <out> <out>

replays it in the site's Ruby: a Ruby rejection or a state divergence there is a generator soundness bug (a move our
engine accepts that Ruby refuses) or an engine divergence.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1846_fuzz.py --players 3 4 5 --seeds 1-6 --out logs/fuzz/1846
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine_rs  # noqa: E402

RULE_SETS = {"base": [], "first_ed": ["first_ed"], "second_ed_co": ["second_ed_co"]}


def pick(moves: list[dict], rng: random.Random, style: str) -> dict:
    by: dict[str, list[dict]] = {}
    for m in moves:
        by.setdefault(m["wire"]["type"], []).append(m)
    if style == "shares":
        # the stock round: sales often (presidents' sales move prices; a corporation pushed left far enough closes),
        # pars and buys most of the time, a pass now and then
        r = rng.random()
        for kind, odds in (("sell_shares", 0.35), ("par", 0.5), ("buy_shares", 0.85)):
            if by.get(kind) and r < odds:
                m = rng.choice(by[kind])
                break
        else:
            m = rng.choice(moves)
    else:
        non_pass = [m for m in moves if m["wire"]["type"] != "pass"]
        m = rng.choice(non_pass) if non_pass and rng.random() < 0.8 else rng.choice(moves)
    wire = dict(m["wire"])
    if m["range"]:
        lo, hi, step = m["range"]
        k = (hi - lo) // max(step, 1)
        r = rng.random()
        wire["price"] = lo if r < 0.25 else lo + k * step if r < 0.5 else lo + rng.randint(0, k) * step
    return wire


def walk(players: int, seed: int, rules: list[str], max_moves: int, policy: str | None, style: str) -> dict:
    ids = {i + 1: f"Player {i + 1}" for i in range(players)}
    g = engine_rs.BaseGame.new_titled("1846", ids, rules or None, seed)
    rng = random.Random(seed * 1_000_003 + players)
    actions: list[dict] = []
    error = None
    stop = "cut"
    for n in range(max_moves):
        if g.finished:
            stop = "finished"
            break
        if not g.g1846_round_ported():
            stop = "not ported: " + json.loads(g.g1846_snapshot())["round"]
            break
        try:
            moves = json.loads(g.g1846_legal_moves_json(policy))
        except BaseException as exc:  # noqa: BLE001 -- incl. pyo3 panics
            error = f"move {n}: generator raised {exc!r}"
            break
        if not moves:
            if g.g1846_ruby_dead_end():
                stop = "ruby dead end"
            else:
                error = f"move {n}: no legal moves ({g.g1846_snapshot()[:300]})"
            break
        wire = pick(moves, rng, style)
        wire["id"] = len(actions) + 1
        try:
            g.process_action(dict(wire))
        except BaseException as exc:  # noqa: BLE001
            error = f"move {n}: generated move rejected: {json.dumps(wire)[:300]}: {exc}"
            break
        actions.append(wire)
        if g.g1846_ruby_dead_end():
            # Ruby cannot follow the game past this move (the engine went on by the printed rules): the walk stops,
            # and Ruby's replay differs at this last move only
            stop = "ruby dead end"
            break
    snap = json.loads(g.g1846_snapshot())
    return {
        "game": {
            "id": f"fuzz{style}{players}p{seed}",
            "title": "1846",
            "status": "finished" if g.finished else "active",
            "settings": {"seed": seed, "optional_rules": rules},
            "players": [{"id": pid, "name": name} for pid, name in ids.items()],
            "result": {str(pid): v for pid, v in g.result().items()},
            "actions": actions,
        },
        "error": error,
        "stop": stop,
        "moves": len(actions),
        "closed": sorted(set(json.loads(engine_rs.BaseGame.new_titled("1846", ids, rules or None, seed).g1846_snapshot())
                             ["corporations"]) - set(snap["corporations"])),
        "types": sorted({a["type"] for a in actions}),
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
    ap.add_argument("--players", type=int, nargs="+", default=[3, 4, 5])
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--moves", type=int, default=3000)
    ap.add_argument("--rules", nargs="+", choices=sorted(RULE_SETS), default=sorted(RULE_SETS))
    ap.add_argument("--out", default=None, help="directory for the recorded games")
    ap.add_argument("--pick", choices=["random", "shares"], default="random")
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
                rep = walk(players, seed, RULE_SETS[rname], args.moves, policy, args.pick)
                style = "" if args.pick == "random" else f"_{args.pick}"
                name = f"fuzz{style}_{players}p_s{seed}_{rname}{'_rules' if policy == 'rules' else ''}"
                if out:
                    (out / f"{name}.json").write_text(json.dumps(rep["game"]))
                status = "ERROR " + rep["error"] if rep["error"] else rep["stop"]
                closed = f", closed {rep['closed']}" if rep["closed"] else ""
                print(f"{name}: {rep['moves']} moves {rep['types']}{closed}, {status}", flush=True)
                failures += bool(rep["error"])
    print(f"{failures} failing walks")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
