"""Random-walk fuzzing of the 1817 legal-move generator through the WIRE path, recording each game as an
18xx.games-style JSON for a Ruby replay (scripts/g1822_fuzz.py's pattern).

Every decision: the engine enumerates its legal moves as 18xx.games action dicts (``g1817_legal_moves_json``),
the driver picks one (non-pass moves favoured, a random price inside a ranged move's range: its low end, its high
end or a grid point) and sends the dict back through ``process_action``. A walk fails on an exception, a rejected
generated move, or a state with no moves; it stops at the game's end, at a Ruby dead end (``g1817_ruby_dead_end``)
or after ``--moves`` moves (every round is ported: ``g1817_round_ported`` is kept as a guard). Each walk is written
to ``--out``/<name>.json (players 1..N, seed and optional rules in settings) so

    uv run python scripts/ruby_diff.py --title 1817 --ruby-repo ~/workspace/18xx-next --corpus-dir <out> <out>

replays it in the site's Ruby: a Ruby rejection or a state divergence there is a generator soundness bug (a move
our engine accepts that Ruby refuses) or an engine divergence.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1817_fuzz.py --players 3 4 5 6 --seeds 1-6 --out logs/fuzz/1817
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import engine_rs  # noqa: E402

# the optional-rule sets the walks play (all four rules; volatility is a third of the corpus)
RULE_SETS = {
    "base": [],
    "volatility": ["volatility"],
    "shorts": ["short_squeeze", "five_shorts"],
    "all": ["short_squeeze", "five_shorts", "modern_trains", "volatility"],
}


def pick(moves: list[dict], rng: random.Random) -> dict:
    # a bankruptcy only when nothing else is left; loans (whose interest liquidates a company that can't pay)
    # a fifth as often as other moves: random play otherwise ends a game within its first sets
    if any(m["wire"]["type"] != "bankrupt" for m in moves):
        moves = [m for m in moves if m["wire"]["type"] != "bankrupt"]
    non_pass = [m for m in moves if m["wire"]["type"] != "pass"]
    if non_pass and rng.random() < 0.8:
        light = [m for m in non_pass if m["wire"]["type"] not in ("take_loan",)]
        m = rng.choice(light) if light and rng.random() < 0.8 else rng.choice(non_pass)
    else:
        m = rng.choice(moves)
    wire = dict(m["wire"])
    if m["range"]:
        lo, hi, step = m["range"]
        k = (hi - lo) // max(step, 1)
        r = rng.random()
        wire["price"] = lo if r < 0.25 else lo + k * step if r < 0.5 else lo + rng.randint(0, k) * step
    return wire


def walk(players: int, seed: int, rules: list[str], max_moves: int, policy: str | None = None) -> dict:
    ids = {i + 1: f"Player {i + 1}" for i in range(players)}
    g = engine_rs.BaseGame.new_titled("1817", ids, rules or None, seed)
    rng = random.Random(seed * 1_000_003 + players)
    actions: list[dict] = []
    error = None
    stop = "cut"
    for n in range(max_moves):
        if g.finished:
            stop = "finished"
            break
        if not g.g1817_round_ported():
            stop = "not ported: " + json.loads(g.g1817_snapshot())["round"]
            break
        try:
            moves = json.loads(g.g1817_legal_moves_json(policy))
        except BaseException as exc:  # noqa: BLE001 -- incl. pyo3 panics
            error = f"move {n}: generator raised {exc!r}"
            break
        if not moves:
            if g.g1817_ruby_dead_end():
                stop = "ruby dead end"
            else:
                error = f"move {n}: no legal moves ({g.g1817_snapshot()[:300]})"
            break
        wire = pick(moves, rng)
        wire["id"] = len(actions) + 1
        try:
            g.process_action(dict(wire))
        except BaseException as exc:  # noqa: BLE001
            error = f"move {n}: generated move rejected: {json.dumps(wire)[:300]}: {exc}"
            break
        actions.append(wire)
    return {
        "game": {
            "id": f"fuzz{players}p{seed}",
            "title": "1817",
            "status": "finished" if g.finished else "active",
            "settings": {"seed": seed, "optional_rules": rules},
            "players": [{"id": pid, "name": name} for pid, name in ids.items()],
            "result": {str(pid): v for pid, v in g.result().items()},
            "actions": actions,
        },
        "error": error,
        "stop": stop,
        "moves": len(actions),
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
    ap.add_argument("--players", type=int, nargs="+", default=[3, 4, 5, 6])
    ap.add_argument("--seeds", default="1-4")
    ap.add_argument("--moves", type=int, default=5000)
    ap.add_argument("--rules", nargs="+", choices=sorted(RULE_SETS), default=sorted(RULE_SETS))
    ap.add_argument("--out", default=None, help="directory for the recorded games")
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
                rep = walk(players, seed, RULE_SETS[rname], args.moves, policy)
                name = f"fuzz_{players}p_s{seed}_{rname}{'_rules' if policy == 'rules' else ''}"
                if out:
                    (out / f"{name}.json").write_text(json.dumps(rep["game"]))
                status = "ERROR " + rep["error"] if rep["error"] else rep["stop"]
                print(f"{name}: {rep['moves']} moves, {status}")
                failures += bool(rep["error"])
    print(f"{failures} failing walks")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
