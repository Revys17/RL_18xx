"""Random-walk fuzzing of the 1817 legal-move generator through the WIRE path, recording each game as an
18xx.games-style JSON for a Ruby replay (scripts/g1822_fuzz.py's pattern).

Every decision: the engine enumerates its legal moves as 18xx.games action dicts (``g1817_legal_moves_json``),
the driver picks one (non-pass moves favoured, a random price inside a ranged move's range: its low end, its high
end or a grid point) and sends the dict back through ``process_action``. A walk fails on an exception, a rejected
generated move, or a state with no moves; it stops at the game's end, at a Ruby dead end (``g1817_ruby_dead_end``)
or after ``--moves`` moves (every round is ported: ``g1817_round_ported`` is kept as a guard). ``--pick steady`` keeps
companies alive (trains bought when a corporation has none, loans only when two or three cover one, few shorts and
sales, a reserve kept): its walks reach the 8 phase and end there; ``--pick ma`` is steady with the merger and
acquisition rounds' decisions (convert, merge, offer, bid, the post-conversion buys) taken often. ``--interject P``
plays, with probability P where there are any, a move by another entity than the acting one: the acting president's
other corporations' moves while DiscardTrain blocks (in the generator's list) and the moves Ruby takes out of turn
from any other entity (``g1817_out_of_turn_moves_json``: another president's discard or the operating corporation's
loan while DiscardTrain blocks, Acquire's and PostConversion's passes, bids and buys). Each walk is written
to ``--out``/<name>.json (players 1..N, seed and optional rules in settings) so

    uv run python scripts/ruby_diff.py --title 1817 --ruby-repo ~/workspace/18xx-next --corpus-dir <out> <out>

replays it in the site's Ruby: a Ruby rejection or a state divergence there is a generator soundness bug (a move
our engine accepts that Ruby refuses) or an engine divergence.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1817_fuzz.py --players 3 4 5 6 --seeds 1-6 --out logs/fuzz/1817
"""

from __future__ import annotations

import argparse
import collections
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


def _price(m: dict, rng: random.Random, low: float = 0.6) -> dict:
    wire = dict(m["wire"])
    if m["range"]:
        lo, hi, step = m["range"]
        k = (hi - lo) // max(step, 1)
        r = rng.random()
        if r < low:
            wire["price"] = lo
        else:
            wire["price"] = lo + rng.randint(0, min(k, 4) if r < 0.9 else k) * step
    return wire


# the "steady" pick's odds per (round, move type); "ma" raises the merger and acquisition rounds' decisions
STEADY = {
    "short": 0.03, "sell_shares": 0.04, "bid_sr": 0.35, "buy_shares": 0.45, "take_loan_sr": 0.04, "bid_auction": 0.45,
    "lay_tile": 0.7, "place_token": 0.6, "assign_or": 0.3, "payoff_loan": 0.35, "buy_extra_train": 0.3,
    "convert": 0.25, "merge": 0.12, "pc_buy": 0.5, "pc_sell": 0.04, "pcl_loan": 0.5,
    "offer": 0.12, "bid_ar": 0.3, "ar_take_loan": 0.15, "ar_payoff": 0.6,
}
TRAIN_PRICE = {"2": 100, "2+": 100, "3": 250, "4": 400, "5": 600, "6": 750, "7": 900, "8": 1100}
MA = dict(STEADY, convert=0.45, merge=0.4, pc_buy=0.6, pc_sell=0.15, offer=0.45, bid_ar=0.55, ar_take_loan=0.3,
          ar_payoff=0.4)
# "trains": steady, extra trains bought often, so that the phase changes leave corporations crowded (DiscardTrain)
TRAINS = dict(STEADY, buy_extra_train=0.9)


def pick_steady(moves: list[dict], rng: random.Random, snap: dict, odds: dict) -> dict:
    """A pick that keeps companies alive so that walks reach the late game: trains bought when a corporation has
    none, loans only when it can't pay for one, few shorts and sales, routes run and mostly paid out; the merger
    and acquisition rounds' decisions at the odds given (every move stays possible)."""
    real = [m for m in moves if m["wire"]["type"] != "bankrupt"] or moves
    by: dict[str, list[dict]] = {}
    for m in real:
        by.setdefault(m["wire"]["type"], []).append(m)
    rnd, step = snap["round"], snap["step"]
    passes = by.get("pass", [])

    def chance(key: str, kind: str, low: float = 0.6) -> dict | None:
        if by.get(kind) and rng.random() < odds[key]:
            return _price(rng.choice(by[kind]), rng, low)
        return None

    def default() -> dict:
        return dict(passes[0]["wire"]) if passes else _price(rng.choice(real), rng)

    cash = {p["id"]: p["cash"] for p in snap["players"]}
    me = int(snap["ent"].split(":")[1]) if str(snap["ent"]).startswith("player:") else None
    if rnd == "Auction":
        # the private auction: cheap bids, so that the players keep money to start corporations with
        if me is not None and passes:
            by["bid"] = [m for m in by.get("bid", []) if m["range"] and m["range"][0] <= cash[me] // 3]
        return chance("bid_auction", "bid", 0.9) or default() if passes else _price(rng.choice(real), rng, 0.9)
    if rnd == "Stock":
        for kind in ("choose", "place_token", "assign"):
            if by.get(kind):
                if kind == "assign" and rng.random() < 0.4:
                    continue
                return _price(rng.choice(by[kind]), rng)
        if me is not None:
            # a player keeps a reserve: a share only with money to spare (a corporation's own purchase is its
            # treasury's; a par bid's range already counts the privates a player can put in)
            def spare(m: dict) -> bool:
                if m["wire"]["entity_type"] != "player":
                    return True
                corp = m["wire"]["shares"][0].rsplit("_", 1)[0]
                return cash[me] >= 2 * (snap["corps"].get(corp, {}).get("p") or 0) + 40

            by["buy_shares"] = [m for m in by.get("buy_shares", []) if spare(m)]
        sr_odds = (("bid_sr", "bid"), ("buy_shares", "buy_shares"), ("short", "short"), ("sell_shares", "sell_shares"),
                   ("take_loan_sr", "take_loan"), ("payoff_loan", "payoff_loan"))
        for key, kind in sr_odds:
            w = chance(key, kind, 0.8)
            if w:
                return w
        return default()
    if rnd == "Operating" or step in ("CashCrisis", "Bankrupt", "DiscardTrain"):
        ent = snap["ent"]
        corp = snap["corps"].get(ent) if isinstance(ent, str) else None
        if by.get("run_routes"):
            return dict(by["run_routes"][0]["wire"])
        head = (snap.get("depot_head") or ["8"])[0].split("-")[0]
        if by.get("dividend"):
            r = rng.random()
            kinds = {m["wire"]["kind"]: m for m in by["dividend"]}
            if corp is not None and (corp["loans"] or corp["cash"] < TRAIN_PRICE.get(head, 1100)):
                want = "withhold" if r < 0.6 else "half" if r < 0.8 else "payout"
            else:
                want = "payout" if r < 0.7 else "half" if r < 0.85 else "withhold"
            return dict((kinds.get(want) or rng.choice(by["dividend"]))["wire"])
        if by.get("discard_train"):
            return dict(rng.choice(by["discard_train"])["wire"])
        if step == "CashCrisis" and by.get("sell_shares"):
            return _price(rng.choice(by["sell_shares"]), rng)
        if step == "BuyTrain" and corp is not None:
            depot = [m for m in by.get("buy_train", []) if not m["range"]]
            others = [m for m in by.get("buy_train", []) if m["range"]]
            if not corp["tr"]:
                if depot:
                    return dict(min(depot, key=lambda m: m["wire"]["price"])["wire"])
                # loans for a train only when two cover it: a company deep in debt liquidates into its
                # president's debt (the walk's usual bankruptcy)
                if (by.get("take_loan") and corp["loans"] < 3
                        and TRAIN_PRICE.get(head, 1100) <= corp["cash"] + 100 * (3 - corp["loans"])):
                    return dict(by["take_loan"][0]["wire"])
                if others:
                    return _price(rng.choice(others), rng, 0.9)
            elif depot and (rng.random() < odds["buy_extra_train"]
                            or corp["cash"] > 1.5 * min(m["wire"]["price"] for m in depot)):
                return dict(min(depot, key=lambda m: m["wire"]["price"])["wire"])
            elif others and rng.random() < 0.03:
                return _price(rng.choice(others), rng, 0.9)
        for key, kind in (("lay_tile", "lay_tile"), ("place_token", "place_token"), ("assign_or", "assign")):
            if kind == "lay_tile" and corp is not None and corp["cash"] < 60 and rng.random() < 0.6:
                continue
            w = chance(key, kind)
            if w:
                return w
        if by.get("payoff_loan") and corp is not None and corp["cash"] > 200 and rng.random() < 0.5 + odds[
            "payoff_loan"
        ]:
            return dict(by["payoff_loan"][0]["wire"])
        if passes:
            return default()
        other = [m for m in real if m["wire"]["type"] not in ("take_loan",)]
        return _price(rng.choice(other or real), rng)
    if rnd == "Merger":
        if step == "Conversion":
            return chance("convert", "convert") or chance("merge", "merge") or default()
        if step == "PostConversion":
            conv = snap["corps"].get(next((m["wire"]["shares"][0].rsplit("_", 1)[0] for m in by.get("buy_shares", [])),
                                          ""), {})
            if me is not None and cash[me] < 2 * (conv.get("p") or 0) + 40:
                by.pop("buy_shares", None)
            return chance("pc_buy", "buy_shares") or chance("pc_sell", "sell_shares") or default()
        if step == "PostConversionLoans":
            corp = snap["corps"].get(snap["ent"], {})
            if corp.get("cash", 0) >= 100 or corp.get("loans", 0) >= 2:
                by.pop("take_loan", None)
            return chance("pcl_loan", "take_loan") or default()
        return _price(rng.choice(real), rng)
    if rnd == "Acquisition":
        if step == "Acquire":
            if by.get("merge"):
                return dict(rng.choice(by["merge"])["wire"])
            return (chance("offer", "assign") or chance("bid_ar", "bid", 0.5) or chance("ar_take_loan", "take_loan")
                    or chance("ar_payoff", "payoff_loan") or default())
        return _price(rng.choice(real), rng)
    return _price(rng.choice(real), rng)


def interjection(g, moves: list[dict], policy: str | None, rng: random.Random) -> dict | None:
    """A move by another entity than the acting one (``--interject``): one Ruby takes out of turn, or while
    DiscardTrain blocks one of the acting president's other corporations; None when there is none."""
    snap = json.loads(g.g1817_snapshot())
    others = json.loads(g.g1817_out_of_turn_moves_json(policy))
    if snap["step"] == "DiscardTrain":
        acting = str(snap["ent"])
        others += [m for m in moves if str(m["wire"]["entity"]) != acting]
    if not others:
        return None
    return pick(others, rng)


def walk(players: int, seed: int, rules: list[str], max_moves: int, policy: str | None = None,
         style: str = "random", interject: float = 0.0) -> dict:
    ids = {i + 1: f"Player {i + 1}" for i in range(players)}
    g = engine_rs.BaseGame.new_titled("1817", ids, rules or None, seed)
    rng = random.Random(seed * 1_000_003 + players)
    actions: list[dict] = []
    odds = MA if style == "ma" else TRAINS if style == "trains" else STEADY
    if {"short_squeeze", "five_shorts"} & set(rules):
        odds = dict(odds, short=0.12)  # shorts often where their rules play
    error = None
    stop = "cut"
    interjected = 0
    kinds: collections.Counter = collections.Counter()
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
        wire = None
        if interject > 0 and rng.random() < interject:
            wire = interjection(g, moves, policy, rng)
            if wire is not None:
                interjected += 1
                kinds[f"{json.loads(g.g1817_snapshot())['step']}:{wire['type']}"] += 1
        if wire is None and style == "random":
            wire = pick(moves, rng)
        elif wire is None:
            wire = pick_steady(moves, rng, json.loads(g.g1817_snapshot()), odds)
        wire["id"] = len(actions) + 1
        try:
            g.process_action(dict(wire))
        except BaseException as exc:  # noqa: BLE001
            error = f"move {n}: generated move rejected: {json.dumps(wire)[:300]}: {exc}"
            break
        actions.append(wire)
    return {
        "game": {
            "id": f"fuzz{players}p{seed}" if style == "random" else f"fuzz{style}{players}p{seed}",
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
        "interjected": interjected,
        "interjected_kinds": dict(kinds),
        "end": json.loads(g.g1817_snapshot()).get("game_end_reason"),
        "phase": json.loads(g.g1817_snapshot()).get("phase"),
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
    ap.add_argument("--pick", choices=["random", "steady", "ma", "trains"], default="random",
                    help="random (the stage-3 walks), steady (companies kept alive: walks reach the late game and "
                         "the final phase's end) or ma (steady, the merger and acquisition rounds' decisions often)")
    ap.add_argument("--policy", choices=["title", "rules", "restricted", "both"], default="both",
                    help="cross-player policy: the title's, the rules' (all Ruby allows), none, or both by seed parity")
    ap.add_argument("--interject", type=float, default=0.0,
                    help="probability of playing another entity's move (out of turn, or the acting president's other "
                         "corporations' while DiscardTrain blocks) where there is one; 0 (default) keeps the walks as "
                         "they were")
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
                rep = walk(players, seed, RULE_SETS[rname], args.moves, policy, args.pick, args.interject)
                style = "" if args.pick == "random" else f"_{args.pick}"
                if args.interject:
                    style += "_oot"
                name = f"fuzz{style}_{players}p_s{seed}_{rname}{'_rules' if policy == 'rules' else ''}"
                if out:
                    (out / f"{name}.json").write_text(json.dumps(rep["game"]))
                status = rep["stop"] + f" ({rep['end']}, phase {rep['phase']})"
                if rep["error"]:
                    status = "ERROR " + rep["error"]
                oot = f", {rep['interjected']} interjected {rep['interjected_kinds']}" if args.interject else ""
                print(f"{name}: {rep['moves']} moves{oot}, {status}", flush=True)
                failures += bool(rep["error"])
    print(f"{failures} failing walks")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
