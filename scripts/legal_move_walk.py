"""Fixed-seed legal-move walks through the wheel's RL index API, digested, for a before / after comparison.

CLAUDE.md: "A Rust rules change that could alter training must be shown not to: compare the legal moves on
fixed-seed walks before and after (policy indices + price ranges per position)." This is that comparison as a
script. Each walk drives a title exactly as the policy-gradient workers do, through the ``engine_rs`` module that
is first on ``sys.path``, and hashes every position:

* **1830** (factored layout): ``factored_legal_indices()``, each index's ``rl_price_range(idx)`` ``(lo, hi, step)``,
  the index and price chosen, ``apply_action_index(idx, price)``; self-play's rule variants (``no_buyback_rule``,
  ``auction_unlock``) and the two optional rules in a third of the walks; 2-6 players.
* **1867, 1822, 1822PNW, 1822MX, 1822CA** (generator layouts): ``rl_legal_moves_json(policy)`` under the title's
  cross-player policy AND ``policy="rules"`` at every position (each move's index and ``[lo, hi, step]``), the index
  and price chosen from the walk's policy, ``rl_apply_index(idx, price, policy)``; four optional-rule combinations
  for 1822 (the variants on base rules), seeded, player ids 1001.. as the pipeline's ``TitleSpec`` gives them;
  3-6 players (PNW and MX 3-5).
* **1817** (a rules title: no RL layout, so the "index" is the move's position in the generator's list):
  ``g1817_legal_moves_json(policy)`` under both policies (each move's position, its 18xx.games dict and range), the
  move chosen and sent back through ``process_action``; the four optional rules in four combinations; 3-6 players.
  A wheel without 1817 (RL_18xx master before the port) reports it ``absent``.
* **1846** (walked as 1817, its generator's own list): ``g1846_legal_moves_json(policy)`` under both policies; no
  optional rule, ``first_ed`` and ``second_ed_co``, each at 3-5 players under both policies. A wheel without 1846
  reports it ``absent``.
* **1846rl** (1846 through its RL layout ``1846-v1``, since 1846 moved into the RL registry): the same 18 cases walked
  as the generator layouts are (``rl_legal_moves_json`` under both policies, ``rl_apply_index``). A wheel without
  1846's layout reports it ``absent``.
* **1871rl** (1871 through its RL layout ``1871-v1``, since 1871 moved into the RL registry): the same 16 cases
  walked as the generator layouts are (``rl_legal_moves_json`` under both policies, ``rl_apply_index``). A wheel
  without 1871's layout reports it ``absent``.
* **1871** ("The Old Prince 1871", walked as 1817, its generator's own list): ``g1871_legal_moves_json(policy)`` under both
  policies, whole games (the auction, the stock rounds with the split, the operating rounds, to the game's end or
  the move cap); the code's rules and every printed-rules option (all twelve), 3-4 players. A wheel without 1871
  reports it ``absent``; one whose 1871 generator stops at the operating round (stage 2) stops there
  (``g1871_round_ported`` false), so its digest differs from a whole-game wheel's.

Every walk is one sha256 over its canonical per-position lines plus the end (finished, the action log, the
result); a title's digest is the sha256 of its walks' digests in order, and ``all`` the sha256 of the six RL titles'
digests (1817, 1846, 1846rl, 1871 and 1871rl are digested apart, as ``1817``, ``1846``, ``1846rl``, ``1871`` and
``1871rl``, so a wheel with and one without them compare on ``all``). Nothing depends on hash-map order: the lists are the engine's (ascending indices; the 1817 and 1846
generators' own order), JSON is written with sorted keys, the result is sorted, and the picks come from
``random.Random`` seeded by a string.

    # the wheel installed in the venv
    uv run python scripts/legal_move_walk.py --json /tmp/after.json
    # another build of engine_rs (e.g. RL_18xx master's: a package dir holding engine_rs/__init__.py and the .so)
    PYTHONPATH=<dir> uv run python -P scripts/legal_move_walk.py --json /tmp/before.json
    uv run python scripts/legal_move_walk.py --compare /tmp/before.json /tmp/after.json

``--dump DIR`` writes every walk's lines (gzipped JSONL) so that two runs can be diffed position by position.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import engine_rs

RL_TITLES = ("1830", "1867", "1822", "1822PNW", "1822MX", "1822CA")
# titles walked through their generator's own list (a move's index is its position in it): the rules title 1817
# (engine-rs title::rules_titles(): no RL layout), and 1846 and 1871 (their generators, before their RL layouts)
RULES_TITLES = ("1817", "1846", "1871")
# walked through the RL index API but digested apart from ``all`` (layouts no training run uses yet)
NEW_LAYOUT_TITLES = ("1846rl", "1871rl")
# a walk title's engine title, where they differ
ENGINE_TITLE = {"1871": "The Old Prince 1871", "1846rl": "1846", "1871rl": "The Old Prince 1871"}

# 1822's combinations (src/neutrality.rs RULES_1822: the PG run's rules mix draws from these rules)
RULES_1822 = (
    (),
    ("plus_expansion",),
    ("plus_expansion", "plus_expansion_no_removals", "plus_expansion_single_stack", "tax_haven_multiple"),
    ("tax_haven_multiple",),
)
# 1817's four optional rules in four combinations
RULES_1817 = (
    (),
    ("volatility",),
    ("short_squeeze", "five_shorts"),
    ("short_squeeze", "five_shorts", "modern_trains", "volatility"),
)
# 1846's optional rules (they exclude each other)
RULES_1846 = ((), ("first_ed",), ("second_ed_co",))
# 1871's: the code's readings, and every printed-rules option
RULES_1871 = ((), ("pdf_km_revenue", "pdf_bid_multiple_of_5", "pdf_forced_buy_ties_from_auctioneer",
                   "pdf_first_sr_ties_from_last_auctioneer", "pdf_unlimited_pool", "pdf_no_presidents_certificate_sale",
                   "pdf_presidency_ties_in_turn_order", "pdf_vr_owner_only", "pdf_ub_emr_order",
                   "pdf_emr_treasury_first", "pdf_starting_cash", "pdf_private_values"))
RULES_1830 = ("multiple_brown_from_ipo", "optional_6_train")

MAX_MOVES = {"1830": 2500, "1867": 3000, "1822": 1800, "1822PNW": 1800, "1822MX": 1800, "1822CA": 1800, "1817": 1500,
             "1846": 2000, "1846rl": 2000, "1871": 3000, "1871rl": 3000}


def cases(title: str) -> list[dict]:
    """The walks of a title: players, seed, rules, the walk's policy and pick."""
    out = []
    if title == "1830":
        for k in range(20):
            variant = ("plain", "rl", "rl_optional")[k % 3]
            out.append(dict(players=2 + k % 5, seed=1830 + k, variant=variant, policy=None,
                            pick="busy" if k % 2 == 0 else "uniform"))
        return out
    if title == "1867":
        for k in range(16):
            out.append(dict(players=3 + k % 4, seed=1867 + k, rules=(), policy="rules" if k % 3 == 2 else None,
                            pick="busy" if k % 2 == 0 else "uniform"))
        return out
    if title == "1822":
        for k in range(16):
            out.append(dict(players=3 + k % 4, seed=1822 + k, rules=RULES_1822[k // 4],
                            policy="rules" if (k + k // 4) % 2 else None, pick="busy" if k % 2 == 0 else "uniform"))
        return out
    if title in ("1822PNW", "1822MX", "1822CA"):
        top = 6 if title == "1822CA" else 5
        span = top - 2
        for k in range(8):
            out.append(dict(players=3 + k % span, seed=4822 + k, rules=(), policy="rules" if k % 2 else None,
                            pick="busy" if (k // 2) % 2 == 0 else "uniform"))
        return out
    if title == "1817":
        for k in range(16):
            out.append(dict(players=3 + k % 4, seed=3817 + k, rules=RULES_1817[k // 4],
                            policy="rules" if (k + k // 4) % 2 else None, pick="busy" if k % 2 == 0 else "uniform"))
        return out
    if title in ("1846", "1846rl"):
        # each rule set at 3, 4 and 5 players under the title's policy, then under "rules"
        for k in range(18):
            out.append(dict(players=3 + k % 3, seed=3846 + k, rules=RULES_1846[k // 6],
                            policy="rules" if k % 6 >= 3 else None, pick="busy" if k % 2 == 0 else "uniform"))
        return out
    if title in ("1871", "1871rl"):
        # each rule set at 3 and 4 players, busy and uniform picks, under the title's policy, then under "rules"
        for k in range(16):
            out.append(dict(players=3 + k % 2, seed=3871 + k, rules=RULES_1871[k // 8],
                            policy="rules" if k % 8 >= 4 else None, pick="busy" if (k // 2) % 2 == 0 else "uniform"))
        return out
    raise ValueError(title)


def canon(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def player_names(title: str, n: int) -> dict:
    first = 1001 if title.startswith("1822") else 1
    return {first + i: f"Player {i + 1}" for i in range(n)}


def new_game(title: str, case: dict):
    names = player_names(title, case["players"])
    if title == "1830":
        rules = list(RULES_1830) if case["variant"] == "rl_optional" else []
        g = engine_rs.BaseGame(names, optional_rules=rules)
        if case["variant"] != "plain":
            g.set_auction_unlock(True)
            g.set_no_buyback_rule(True)
        return g
    return engine_rs.BaseGame.new_titled(ENGINE_TITLE.get(title, title), names, list(case["rules"]) or None,
                                         case["seed"])


def pick_index(rng: random.Random, n: int, passes: list[bool], pick: str) -> int:
    if pick == "busy":
        busy = [i for i in range(n) if not passes[i]]
        if busy and rng.random() < 0.8:
            return busy[rng.randrange(len(busy))]
    return rng.randrange(n)


def grid_price(rng: random.Random, price_range: list | None):
    """A price on the range's grid, uniformly (as the PG sampler draws one); None for a move without a range."""
    if not price_range:
        return None
    lo, hi, step = price_range
    k = max(hi - lo, 0) // max(step, 1)
    return lo + rng.randint(0, k) * max(step, 1)


def walk(title: str, case: dict, dump=None) -> dict:
    g = new_game(title, case)
    rng = random.Random(f"{title}:{case['players']}:{case['seed']}:{case['pick']}")
    h = hashlib.sha256()
    stats = dict(positions=0, listed=0, ranged=0, rules_only=0)
    stop = "cut"
    max_moves = MAX_MOVES[title]

    def line(obj):
        s = canon(obj)
        h.update(s.encode())
        h.update(b"\n")
        if dump is not None:
            dump.write(s + "\n")

    for n in range(max_moves):
        if g.finished:
            stop = "finished"
            break
        if title == "1871" and not g.g1871_round_ported():
            stop = "not ported"
            break
        if title == "1830":
            idxs = list(g.factored_legal_indices())
            rows = []
            for i in idxs:
                r = g.rl_price_range(i)
                rows.append([i] + (list(r) if r is not None else []))
            if not rows:
                stop = "no move"
                break
            # a factored index is a pass only if its action is; the index API has no flag, so read the decoded type
            passes = [g.decode_index_to_map(i, None).get("type") == "pass" for i in idxs]
            k = pick_index(rng, len(rows), passes, case["pick"])
            r = rows[k][1:]
            price = None
            if r:
                lo, hi = r[0], r[1]
                price = lo if hi <= lo else rng.randint(lo, hi)
            line({"n": n, "moves": rows, "chosen": [idxs[k], price]})
            g.apply_action_index(idxs[k], price)
        elif title in RULES_TITLES:
            legal_moves_json = getattr(g, f"g{title}_legal_moves_json")
            title_moves = json.loads(legal_moves_json(None))
            rules_moves = json.loads(legal_moves_json("rules"))
            if not title_moves and not rules_moves:
                stop = "no move"
                break
            moves = rules_moves if case["policy"] == "rules" else title_moves
            if not moves:
                stop = "no move (policy)"
                break
            real = [i for i, m in enumerate(moves) if m["wire"]["type"] != "bankrupt"] or list(range(len(moves)))
            passes = [moves[i]["wire"]["type"] == "pass" for i in real]
            k = real[pick_index(rng, len(real), passes, case["pick"])]
            wire = dict(moves[k]["wire"])
            price = grid_price(rng, moves[k]["range"])
            if price is not None:
                wire["price"] = price
            stats["rules_only"] += len(rules_moves) - len(title_moves)
            line({"n": n, "title": [[i, m["wire"], m["range"]] for i, m in enumerate(title_moves)],
                  "rules": [[i, m["wire"], m["range"]] for i, m in enumerate(rules_moves)], "chosen": [k, price]})
            wire["id"] = n + 1
            g.process_action(wire)
            rows = title_moves
        else:
            title_moves = json.loads(g.rl_legal_moves_json(None))
            rules_moves = json.loads(g.rl_legal_moves_json("rules"))
            moves = rules_moves if case["policy"] == "rules" else title_moves
            if not moves:
                stop = "no move"
                break
            passes = [m["wire"].get("type") == "pass" for m in moves]
            k = pick_index(rng, len(moves), passes, case["pick"])
            price = grid_price(rng, moves[k]["range"])
            stats["rules_only"] += len(rules_moves) - len(title_moves)
            line({"n": n, "title": [[m["index"], m["range"]] for m in title_moves],
                  "rules": [[m["index"], m["range"]] for m in rules_moves], "chosen": [moves[k]["index"], price]})
            g.rl_apply_index(moves[k]["index"], price, case["policy"])
            rows = title_moves
        stats["positions"] += 1
        stats["listed"] += len(rows)
        stats["ranged"] += sum(1 for r in rows if (len(r) > 1 if isinstance(r, list) else r.get("range")))
    else:
        stop = "finished" if g.finished else "cut"
    log = [canon(a) for a in g.raw_actions]
    result = sorted((int(k), int(v)) for k, v in g.result().items())
    line({"end": stop, "finished": bool(g.finished), "log": log, "result": result})
    return dict(case, rules=list(case.get("rules", ())), digest=h.hexdigest(), moves=stats["positions"], stop=stop,
                phase=g.phase.name, **stats)


def run(titles: list[str], dump_dir: Path | None, limit: int | None = None) -> dict:
    out = {"engine_rs": getattr(engine_rs, "__file__", "?"), "titles": {}}
    supported = set(engine_rs.supported_titles_py())

    def has_layout(t: str) -> bool:
        try:
            return engine_rs.rl_title_status(t)["layout_kind"] == "generator"
        except ValueError:  # not in the RL registry
            return False

    for title in titles:
        engine_title = ENGINE_TITLE.get(title, title)
        if engine_title not in supported or (title in NEW_LAYOUT_TITLES and not has_layout(engine_title)):
            out["titles"][title] = {"absent": True}
            print(f"{title}: absent from this engine_rs", flush=True)
            continue
        t0 = time.time()
        walks = []
        for i, case in enumerate(cases(title)[:limit]):
            dump = None
            if dump_dir is not None:
                dump_dir.mkdir(parents=True, exist_ok=True)
                dump = gzip.open(dump_dir / f"{title}_{i:02d}.jsonl.gz", "wt")
            try:
                w = walk(title, case, dump)
            finally:
                if dump is not None:
                    dump.close()
            walks.append(w)
            print(f"  {title} {w['players']}p seed {w['seed']} {w.get('variant') or '+'.join(w['rules']) or 'base'}"
                  f" policy {w['policy'] or 'title'} {w['pick']}: {w['moves']} moves, {w['stop']} (phase {w['phase']}),"
                  f" {w['digest'][:16]}", flush=True)
        td = hashlib.sha256("".join(w["digest"] for w in walks).encode()).hexdigest()
        out["titles"][title] = {
            "digest": td, "walks": walks, "seconds": round(time.time() - t0, 1),
            "positions": sum(w["positions"] for w in walks), "listed": sum(w["listed"] for w in walks),
            "ranged": sum(w["ranged"] for w in walks), "finished": sum(w["stop"] == "finished" for w in walks),
            "rules_only": sum(w["rules_only"] for w in walks),
        }
        t = out["titles"][title]
        print(f"{title}: {len(walks)} walks, {t['positions']} positions, {t['listed']} moves listed ({t['ranged']}"
              f" ranged, {t['rules_only']} more under rules), {t['finished']} finished, {t['seconds']} s: {td}",
              flush=True)
    rl = [out["titles"][t]["digest"] for t in titles if t in RL_TITLES and "digest" in out["titles"][t]]
    out["all"] = hashlib.sha256("".join(rl).encode()).hexdigest() if rl else None
    out["all_titles"] = [t for t in titles if t in RL_TITLES and "digest" in out["titles"][t]]
    print(f"all ({', '.join(out['all_titles'])}): {out['all']}")
    return out


def compare(a_path: str, b_path: str) -> int:
    a, b = json.loads(Path(a_path).read_text()), json.loads(Path(b_path).read_text())
    bad = 0
    for title in sorted(set(a["titles"]) | set(b["titles"])):
        ta, tb = a["titles"].get(title, {"absent": True}), b["titles"].get(title, {"absent": True})
        if ta.get("absent") or tb.get("absent"):
            state = ["absent" if t.get("absent") else "present" for t in (ta, tb)]
            print(f"{title}: {state[0]} / {state[1]}")
            continue
        if ta["digest"] == tb["digest"]:
            print(f"{title}: equal ({len(ta['walks'])} walks, {ta['positions']} positions) {ta['digest']}")
            continue
        bad += 1
        print(f"{title}: DIFFERENT")
        for wa, wb in zip(ta["walks"], tb["walks"]):
            if wa["digest"] != wb["digest"]:
                print(f"  {wa['players']}p seed {wa['seed']}: {wa['digest'][:16]} vs {wb['digest'][:16]}")
    print(f"all: {'equal' if a['all'] == b['all'] else 'DIFFERENT'} ({a['all']} / {b['all']})")
    return 1 if bad or a["all"] != b["all"] else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--titles", nargs="+", default=list(RL_TITLES) + list(RULES_TITLES) + list(NEW_LAYOUT_TITLES))
    ap.add_argument("--json", help="write the digests and per-walk numbers here")
    ap.add_argument("--dump", help="directory for every walk's per-position lines (gzipped JSONL)")
    ap.add_argument("--walks", type=int, default=None, help="only the first N walks of each title (a smoke run)")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare two --json outputs")
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    out = run(args.titles, Path(args.dump) if args.dump else None, args.walks)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
