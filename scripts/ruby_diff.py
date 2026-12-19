"""Rust-vs-Ruby per-action state diff for recorded games of any title.

Titles without a Python oracle (1867, 1822, ...) are validated against the
REAL Ruby engine (tobymao/18xx) in the ruby:3.2-slim docker image. This
script replays each game in BOTH engines, snapshots the state after every
FILE action id, and reports per game:

  * the FIRST file id where the two states differ (and the action there),
  * where either engine rejects the record (Ruby HEAD rejects some old
    games on its own — rules changed since they were played),
  * whether the final results agree (Ruby's result vs ours, by seat), and
    whether both flag game end at the same action.

Compared fields: round type, corp price/cash/trains, player cash by seat,
bank; for 1822 also the active step and entity, player debt and order,
the depot head and company owners.

Setup (once; read-only use of the clone, never contact 18xx.games):
    git clone --depth 1 https://github.com/tobymao/18xx.git logs/ruby/18xx
    docker image inspect ruby:3.2-slim   # `docker pull ruby:3.2-slim` if missing

Usage:
    CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822 \\
        --corpus-dir human_games/scrape_2026_10/1822 12345 67890
    ... --title 1822 path/to/fixture.json --verbose   # print every differing row
    ... --audit <corpus-audit.json>                   # that audit's failing games
    ... --results-json logs/ruby/1822_results.json    # Ruby-HEAD scores by seat
    ... --loading   # Ruby processes the actions as Game.load does (the server's state before each next action)

Mind the id pitfall: Ruby dumps are keyed by FILE action ids; the Rust side
tags every filtered action with its originating file id (auto_actions
inherit the parent's) — never compare by the renumbered filtered index.
Docker runs pinned (--cpuset-cpus 24-31,56-63, or $RUBY_DOCKER_CPUSET).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# Override with RUBY_DOCKER_CPUSET (e.g. "40-63"; RUBY_CPUSET is accepted
# too) to keep the containers off cores another job owns.
CPUSET = os.environ.get("RUBY_DOCKER_CPUSET") or os.environ.get("RUBY_CPUSET", "24-31,56-63")


def ensure_gems(gems: Path) -> None:
    gems.mkdir(parents=True, exist_ok=True)
    if any(gems.glob("gems/require_all-*")):
        return
    subprocess.run(
        ["docker", "run", "--rm", "--cpuset-cpus", CPUSET, "-v", f"{gems}:/usr/local/bundle",
         "ruby:3.2-slim", "gem", "install", "require_all"],
        check=True, capture_output=True,
    )


# --tokens: also compare each city's tokens slot by slot (1822 family)
TOKENS = False
# --loading: Ruby processes every action with @loading on (ruby_dump.rb RUBY_LOADING): the state the server rebuilds
# before it accepts the next action, where the default (live) processing runs the live-only checks and their graph
# computes (1822's Graph#route_info latch from a lay's rotation check)
LOADING = False

# The Ruby rig per title. The default: the ruby:3.2-slim image over a tobymao clone, with the require_all gem
# dir mounted. 1817's and 1846's reference is the site's fork (--ruby-repo ~/workspace/18xx-next), run in the site's
# own image (which carries its gems) with no network (docs/RUST_PORT_1817_1871_1846.md "Port log", "Port log (1846)").
# 1871's reference is tobymao/18xx master (--ruby-repo <a tobymao clone>), run in the same image the same way
# (docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)"); its title is "The Old Prince 1871" (--title takes either).
DEFAULT_RIG = {"image": "ruby:3.2-slim", "network": None, "gems": True}
RUBY_RIGS = {
    "1817": {"image": "18xx_rack:dev", "network": "none", "gems": False},
    "1846": {"image": "18xx_rack:dev", "network": "none", "gems": False},
    "1871": {"image": "18xx_rack:dev", "network": "none", "gems": False},
    "The Old Prince 1871": {"image": "18xx_rack:dev", "network": "none", "gems": False},
}

# 1871's title string (Ruby's `title`, which records carry).
TITLE_1871 = "The Old Prince 1871"


def ruby_rig(title: str | None) -> dict:
    return RUBY_RIGS.get(title or "", DEFAULT_RIG)


def ruby_dump(game_path: Path, out: Path, ruby_repo: Path, gems: Path, title: str | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).resolve().parent
    extra_env = ["-e", "DUMP_TOKENS=1"] if TOKENS else []
    if LOADING:
        extra_env += ["-e", "RUBY_LOADING=1"]
    rig = ruby_rig(title)
    network = ["--network", rig["network"]] if rig["network"] else []
    gem_mount = ["-v", f"{gems}:/usr/local/bundle"] if rig["gems"] else []
    subprocess.run(
        ["docker", "run", "--rm", *network, "--cpuset-cpus", CPUSET, "-e", "ENGINE_LOG_LEVEL=3", *extra_env,
         *gem_mount,
         "-v", f"{ruby_repo.resolve()}:/18xx:ro",
         "-v", f"{game_path.resolve().parent}:/games:ro",
         "-v", f"{script_dir}:/probe:ro",
         "-v", f"{out.parent.resolve()}:/out",
         rig["image"], "ruby", "/probe/ruby_dump.rb",
         f"/games/{game_path.name}", f"/out/{out.name}"],
        check=False, capture_output=True,
    )


# --rust-rules: optional rules added to the Rust side only, by title (engine-rs's own rules that are Ruby's behaviour)
RUST_RULES: dict[str, list[str]] = {}


def rust_dump(game: dict) -> list[dict]:
    from tests.title_replay_harness import SEAT_ID_BASE, game_seed, ruby_filtered_actions

    import engine_rs

    title = game["title"]
    base = SEAT_ID_BASE.get(title, 0)
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a["id"]
        for au in a.get("auto_actions") or []:
            au["_fid"] = a["id"]
    acts = ruby_filtered_actions(raw)
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    # the engine's own optional rules that are Ruby's behaviour (`--rust-rules`, e.g. 1846's issue_until_dividends:
    # a game recorded under Ruby's rules replays under them; by default the harness's RUBY_REPLAY_RULES, 1822CA's
    # small_mail_one_per_train)
    from tests.title_replay_harness import RUBY_REPLAY_RULES

    rules += [r for r in RUST_RULES.get(title, RUBY_REPLAY_RULES.get(title, ())) if r not in rules]
    try:
        rust = engine_rs.BaseGame.new_titled(
            title, {base + s: f"Player {s}" for s in seat.values()}, rules or None, game_seed(game)
        )
    except ValueError as exc:
        return [{"id": 0, "exception": f"construction: {exc}"[:300]}]
    rows = []
    for i, action in enumerate(acts):
        fid = action.pop("_fid")
        action = dict(action)
        if action.get("entity_type") == "player":
            # (1871's Union Bank, id -1, is no seat and keeps its id)
            action["entity"] = action["user"] = -1 if action["entity"] == -1 else base + seat[action["entity"]]
        # (the players `purchase_for` / `borrow_from` name, renumbered as the entity is: 1871's Union Bank purchases)
        for key in ("purchase_for", "borrow_from"):
            if action.get(f"{key}_type") == "player" and action.get(key) in seat:
                action[key] = base + seat[action[key]]
        try:
            rust.process_action(action)
        except BaseException as exc:  # noqa: BLE001 — incl. pyo3 panics
            rows.append({"id": fid, "exception": str(exc)[:300]})
            break
        if i + 1 < len(acts) and acts[i + 1].get("_fid") == fid:
            continue
        if title.startswith("1822"):
            snap = json.loads(rust.g1822_snapshot())
            row = {
                "id": fid,
                "round": snap["round"],
                "step": snap["step"],
                "ent": _seat_name(snap["ent"], base),
                "phase": snap["phase"],
                "corps": snap["corps"],
                "pcash": {str(int(k) - base): v for k, v in snap["pcash"].items()},
                "debt": {str(int(k) - base): v for k, v in snap["debt"].items()},
                "order": [p - base for p in snap["order"]],
                "depot": snap["depot"],
                "companies": {k: _owner_seat(v, base) for k, v in snap["companies"].items()},
                "finished": snap["finished"],
                "bank": snap["bank"],
            }
            if TOKENS:
                tok = {}
                for h in rust.hexes:
                    cities = [[t.corporation_id if t else None for t in c.tokens] for c in h.tile.cities]
                    if any(x for c in cities for x in c):
                        tok[h.id] = cities
                row["tokens"] = tok
        elif title == "1817":
            snap = json.loads(rust.g1817_snapshot())
            row = {
                "id": fid,
                "round": snap["round"],
                "step": snap["step"],
                "ent": _seat_name((snap["ent"] or "").removeprefix("player:") or None, base),
                "phase": snap["phase"],
                "corps": {sym: {"p": c["p"], "cash": c["cash"], "fl": c["fl"], "tr": c["tr"], "loans": c["loans"],
                                "size": c["total_shares"],
                                "shares": [[i, pct, _owner_seat(o, base)] for i, pct, o, _pres in c["shares"]]}
                          for sym, c in snap["corps"].items()},
                "pcash": {str(p["id"] - base): p["cash"] for p in snap["players"]},
                "companies": {c["sym"]: _owner_seat(c["owner"], base) for c in snap["companies"]
                              if c.get("owner") and not c.get("closed")},
                "interest": snap["loans"]["rate"],
                "loans_left": snap["loans"]["available"],
                "seed_money": snap["auction"]["seed_money"],
                "corp_tokens": snap["corp_tokens"],
                "corp_owner": {k: _owner_seat(v, base) if v else None for k, v in snap["corp_owner"].items()},
                "order": [p - base for p in snap["order"]],
                "passed": [p["id"] - base for p in snap["players"] if p["passed"]],
                "tiles": snap["tiles"],
                "assigned": snap["assigned"],
                "train_ids": snap["train_ids"],
                "depot": snap["depot_head"],
                "finished": snap["finished"],
                "bank": snap["bank"],
            }
        elif title == "1846":
            snap = json.loads(rust.g1846_snapshot())
            in_play = set(snap["corporations"])
            row = {
                "id": fid,
                "round": snap["round"],
                "step": snap["step"],
                "ent": _seat_name((snap["ent"] or "").removeprefix("player:") or None, base),
                "phase": snap["phase"],
                "corps": {c.sym: {"p": snap["corps"][c.sym]["p"], "cash": c.cash, "fl": c.floated,
                                  "tr": [t.name for t in c.trains]}
                          for c in rust.corporations if c.sym in in_play},
                "pcash": {str(p["id"] - base): p["cash"] for p in snap["players"]},
                "deck": snap["draft"]["deck"],
                "choices": [[p - base, cs] for p, cs in snap["draft"]["choices"]],
                "removals": snap["removals"],
                "rand": snap["rand"],
                "companies": {c["sym"]: _owner_seat(c["owner"], base) for c in snap["companies"]
                              if c.get("owner") and not c.get("closed")},
                "prices": {c["sym"]: c["min_bid"] for c in snap["companies"] if not c.get("closed")},
                "minors": {m: {"owner": _owner_seat(v["owner"], base) if v["owner"] else None, "cash": v["cash"],
                               "fl": v["fl"], "closed": v["closed"], "tr": v["tr"]}
                           for m, v in snap["minors"].items()},
                "order": [p - base for p in snap["order"]],
                "passed": [p["id"] - base for p in snap["players"] if p["passed"]],
                "cert_limit": snap["cert_limit"],
                "train_ids": {s: v["tr"] for s, v in snap["corps"].items()},
                "depot": snap["depot_head"],
                # (the operating round's stage: the laid tiles, the assignments)
                "tiles": snap["tiles"],
                "assigned": snap["assigned"],
                "finished": snap["finished"],
                "bank": snap["bank"],
                # (the stock round's stage)
                "shares": {s: [[i, pct, _owner_seat(o, base)] for i, pct, o, _pres in v["shares"]]
                           for s, v in snap["corps"].items()},
                "holders": {s: [[_owner_seat(o, base), pct] for o, pct in v["holders"]] for s, v in snap["corps"].items()},
                "corp_owner": {s: _owner_seat(v["owner"], base) if v["owner"] else None for s, v in snap["corps"].items()},
                "corp_tokens": {s: v["tokens"] for s, v in snap["corps"].items()},
                "ipoed": [s for s in snap["corporations"] if snap["corps"][s]["ipoed"]],
                "cells": {s: v["cell"] for s, v in snap["corps"].items() if v["cell"] is not None},
            }
        elif title == TITLE_1871:
            snap = json.loads(rust.g1871_snapshot())
            a = snap["auction"]
            row = {
                "id": fid,
                "round": snap["round"],
                "step": snap["step"],
                "ent": _seat_name((snap["ent"] or "").removeprefix("player:") or None, base),
                "phase": snap["phase"],
                "corps": {s: {"p": v["p"], "cash": v["cash"], "fl": v["fl"], "tr": [t.rsplit("-", 1)[0] for t in v["tr"]]}
                          for s, v in snap["corps"].items()},
                "pcash": {str(p["id"] - base): p["cash"] for p in snap["players"]},
                # (Ruby's RNG state, the piles and the auction from the first action on: one draw or one pile out of
                # place changes the whole game)
                "rand": snap["rand"],
                "piles": {str(int(k) - base): v for k, v in snap["piles"].items()},
                "auction": {"companies": a["companies"], "auctioning": a["auctioning"],
                            "players": [x - base if x else None
                                        for x in (a["auctioneer"], a["player1"], a["player2"], a["receiver"])],
                            "bids": [[p - base, b] for p, b in a["bids"]]},
                "companies": {c["sym"]: _owner_seat(c["owner"], base) for c in snap["companies"]
                              if c.get("owner") and not c.get("closed")},
                "values": {c["sym"]: c["value"] for c in snap["companies"] if not c.get("closed")},
                "order": [p - base for p in snap["order"]],
                "passed": [p["id"] - base for p in snap["players"] if p["passed"]],
                "pass_order": [p - base for p in snap["pass_order"]],
                "ub": snap["ub"],
                "shares": {s: [[i, pct, _owner_seat(o, base)] for i, pct, o, _pres, _buy in v["shares"]]
                           for s, v in snap["corps"].items()},
                "holders": {s: [[_owner_seat(o, base), pct] for o, pct in v["holders"]] for s, v in snap["corps"].items()},
                "corp_owner": {s: _owner_seat(v["owner"], base) if v["owner"] else None for s, v in snap["corps"].items()},
                "ipoed": [s for s in snap["corporations"] if snap["corps"][s]["ipoed"]],
                "cells": {s: v["cell"] + [v["stack"]] for s, v in snap["corps"].items() if v["cell"] is not None},
                "peir_shares": snap["peir_shares"],
                "tranches": snap["tranches"],
                "par_prices": snap["par_prices"],
                "depot": snap["depot"][:3],
                "finished": snap["finished"],
                "bank": snap["bank"],
                # (the operating round's stage)
                "tiles": snap["tiles"],
                "tokens": snap["city_tokens"],
                "train_ids": snap["train_ids"],
                "corp_tokens": {s: v["tokens"] for s, v in snap["corps"].items()},
                "corp_companies": {s: v["companies"] for s, v in snap["corps"].items() if v["companies"]},
                "closed": [s for s in snap["corporations"] if snap["corps"][s]["closed"]],
                "operated": [s for s in snap["corporations"] if snap["corps"][s]["operated"]],
                "depot_n": len(snap["depot"]),
                "bankrupt": [p - base for p in snap["bankrupt"]],
                "split": snap["split"],
            }
        else:
            rt, _, step, _ = rust.debug_state()
            row = {
                "id": fid, "round": rt, "step": step, "phase": rust.phase.name,
                "corps": {c.sym: {"p": c.share_price.price if c.share_price else None, "cash": c.cash,
                                  "fl": c.floated, "tr": [t.name for t in c.trains]}
                          for c in rust.corporations},
                "pcash": {str(p.id - base): p.cash for p in rust.players},
                "finished": bool(rust.finished), "bank": rust.bank.cash,
            }
        rows.append(row)
    rows.append({"final": True, "finished": bool(rust.finished),
                 "result": {str(k - base): v for k, v in rust.result().items()}})
    return rows


def _seat_name(ent, base):
    if ent is None:
        return None
    try:
        n = int(ent)
    except ValueError:
        return ent
    return f"Player {n - base}" if n > base else ent


def _owner_seat(owner: str, base: int) -> str:
    if owner.startswith("player:"):
        return f"player:{int(owner.split(':')[1]) - base}"
    return owner


def split(rows):
    states, final, exc = {}, None, None
    for d in rows:
        if d.get("final"):
            final = d
        elif "exception" in d:
            exc = d
        else:
            states[d["id"]] = d
    return states, final, exc


def diffs(a: dict, b: dict, title: str) -> list[str]:
    out = []
    if a["round"] != b["round"]:
        out.append(f"round rs={a['round']} rb={b['round']}")
    for sym, ca in a["corps"].items():
        cb = b["corps"].get(sym)
        if cb is None:
            continue
        if ca["p"] != cb["p"] and (ca["fl"] or cb["fl"]):
            out.append(f"{sym} price rs={ca['p']} rb={cb['p']}")
        if ca["cash"] != cb["cash"]:
            out.append(f"{sym} cash rs={ca['cash']} rb={cb['cash']}")
        if title.startswith("1822") and sorted(ca["tr"]) != sorted(cb["tr"]):
            out.append(f"{sym} trains rs={ca['tr']} rb={cb['tr']}")
    if title.startswith("1822") or title in ("1817", "1846", TITLE_1871):
        for sym, cb in b["corps"].items():
            if sym not in a["corps"] and (cb["fl"] or cb["cash"]):
                out.append(f"{sym} missing in rust")
    for s, v in a["pcash"].items():
        vb = b["pcash"].get(s)
        if vb is not None and vb != v:
            out.append(f"seat{s} cash rs={v} rb={vb}")
    if a["bank"] != b["bank"]:
        out.append(f"bank rs={a['bank']} rb={b['bank']}")
    if title == "1817":
        for sym, ca in a["corps"].items():
            cb = b["corps"].get(sym)
            if cb is None:
                continue
            for k in ("tr", "loans", "size", "shares"):
                if ca.get(k) != cb.get(k):
                    out.append(f"{sym} {k} rs={ca.get(k)} rb={cb.get(k)}")
        for k in ("interest", "loans_left", "seed_money", "companies"):
            if a.get(k) != b.get(k):
                out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
        # (the stock and operating rounds' fields; a dump made before they existed has none)
        for k in ("corp_tokens", "corp_owner", "order", "passed", "tiles", "assigned", "train_ids", "depot", "phase"):
            if k in b and a.get(k) != b.get(k):
                if isinstance(b[k], dict):
                    d = {c: (a.get(k, {}).get(c), v) for c, v in b[k].items() if a.get(k, {}).get(c) != v}
                    out.append(f"{k} {d}")
                else:
                    out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
        if not (a.get("finished") or b.get("finished")):
            for k in ("step", "ent"):
                if a.get(k) != b.get(k):
                    out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
    if title == "1846":
        for sym, ca in a["corps"].items():
            cb = b["corps"].get(sym)
            if cb is not None and sorted(ca["tr"]) != sorted(cb["tr"]):
                out.append(f"{sym} trains rs={ca['tr']} rb={cb['tr']}")
        # (the draft's deck and picks, the removals and Ruby's RNG state from the first action on: one draw out of
        # place changes the whole game, docs §8.8 R13)
        for k in ("deck", "choices", "removals", "rand", "companies", "prices", "minors", "order", "passed",
                  "cert_limit", "train_ids", "depot", "phase", "shares", "holders", "corp_owner", "corp_tokens", "ipoed",
                  "cells", "tiles", "assigned"):
            if k in b and a.get(k) != b.get(k):
                if isinstance(b[k], dict):
                    d = {c: (a.get(k, {}).get(c), v) for c, v in b[k].items() if a.get(k, {}).get(c) != v}
                    d.update({c: (v, None) for c, v in a.get(k, {}).items() if c not in b[k]})
                    out.append(f"{k} {d}")
                else:
                    out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
        if not (a.get("finished") or b.get("finished")):
            for k in ("step", "ent"):
                if a.get(k) != b.get(k):
                    out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
    if title == TITLE_1871:
        for sym, ca in a["corps"].items():
            cb = b["corps"].get(sym)
            if cb is not None and sorted(ca["tr"]) != sorted(cb["tr"]):
                out.append(f"{sym} trains rs={ca['tr']} rb={cb['tr']}")
        for k in ("rand", "piles", "auction", "companies", "values", "order", "passed", "pass_order", "ub", "shares",
                  "holders", "corp_owner", "ipoed", "cells", "peir_shares", "tranches", "par_prices", "depot", "phase",
                  # (the operating round's stage; a dump made before it has none of these)
                  "tiles", "tokens", "train_ids", "corp_tokens", "corp_companies", "closed", "operated", "depot_n",
                  "bankrupt", "split"):
            if k in b and a.get(k) != b.get(k):
                if isinstance(b[k], dict):
                    d = {c: (a.get(k, {}).get(c), v) for c, v in b[k].items() if a.get(k, {}).get(c) != v}
                    d.update({c: (v, None) for c, v in a.get(k, {}).items() if c not in b[k]})
                    out.append(f"{k} {d}")
                else:
                    out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
        if not (a.get("finished") or b.get("finished")):
            for k in ("step", "ent"):
                if a.get(k) != b.get(k):
                    out.append(f"{k} rs={a.get(k)} rb={b.get(k)}")
    if title.startswith("1822") and not (a.get("finished") or b.get("finished")):
        if a.get("step") != b.get("step"):
            out.append(f"step rs={a.get('step')} rb={b.get('step')}")
        if a.get("ent") != b.get("ent"):
            out.append(f"ent rs={a.get('ent')} rb={b.get('ent')}")
        for s, v in b.get("debt", {}).items():
            if a.get("debt", {}).get(s, 0) != v:
                out.append(f"seat{s} debt rs={a.get('debt', {}).get(s, 0)} rb={v}")
        if a.get("order") != b.get("order"):
            out.append(f"order rs={a.get('order')} rb={b.get('order')}")
        if a.get("depot") != b.get("depot"):
            out.append(f"depot rs={a.get('depot')} rb={b.get('depot')}")
        if "tokens" in a and "tokens" in b and a["tokens"] != b["tokens"]:
            ta, tb = a["tokens"], b["tokens"]
            d = {h: (ta.get(h), tb.get(h)) for h in set(ta) | set(tb) if ta.get(h) != tb.get(h)}
            out.append(f"tokens {d}")
        if a.get("companies") != b.get("companies"):
            ka, kb = a.get("companies", {}), b.get("companies", {})
            d = {k: (ka.get(k), kb.get(k)) for k in set(ka) | set(kb) if ka.get(k) != kb.get(k)}
            out.append(f"companies {d}")
    return out


def first_finished(states: dict):
    return next((i for i in sorted(states) if states[i].get("finished")), None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games", nargs="*", help="game ids (looked up in --corpus-dir), JSON paths or directories")
    ap.add_argument("--title", default="1867")
    ap.add_argument("--corpus-dir", default=None, help="default human_games/<title>")
    ap.add_argument("--audit", help="corpus-audit --json output: diff its failing games")
    ap.add_argument("--all-replayable", type=int, metavar="N",
                    help="every finished game among the first N corpus files (1867: rule-free only)")
    ap.add_argument("--ruby-repo", default="logs/ruby/18xx")
    ap.add_argument("--gems", default="logs/ruby/gems", help="persistent gem dir (require_all)")
    ap.add_argument("--work", default="logs/ruby/dumps", help="where Ruby dumps are cached")
    ap.add_argument("--refresh", action="store_true", help="re-run cached Ruby dumps")
    ap.add_argument("--rust-rules", default=None, help="optional rules added to the Rust side only (comma-separated): "
                    "engine-rs's own rules that are Ruby's behaviour, e.g. 1846's issue_until_dividends, so a recorded "
                    "game replays as Ruby played it (docs/RUST_PORT_1817_1871_1846.md §12.53); default the replay "
                    "harness's RUBY_REPLAY_RULES (1822CA: small_mail_one_per_train), '' for none")
    ap.add_argument("--jobs", type=int, default=6, help="parallel Ruby containers")
    ap.add_argument("--verbose", action="store_true", help="print the first 8 differing rows")
    ap.add_argument("--tokens", action="store_true", help="also compare city tokens slot by slot (1822 family; "
                    "use a fresh --work dir or --refresh: cached dumps lack them)")
    ap.add_argument("--loading", action="store_true", help="Ruby processes every action as Game.load does "
                    "(@loading on: the state the server rebuilds before the next action; live-only checks skipped). "
                    "Its dumps are cached apart")
    ap.add_argument("--results-json", help="merge Ruby-HEAD outcomes into this JSON: final scores by seat for "
                    "full replays, the rejecting file action for records Ruby HEAD rejects")
    args = ap.parse_args()
    global TOKENS, LOADING
    TOKENS = args.tokens
    LOADING = args.loading
    if args.rust_rules is not None:
        RUST_RULES[args.title] = [r for r in args.rust_rules.split(",") if r]

    corpus = Path(args.corpus_dir or f"human_games/{args.title}")
    paths: list[Path] = []
    for g in args.games:
        p = Path(g)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.json")))
            continue
        paths.append(p if p.suffix == ".json" else corpus / f"{g}.json")
    if args.audit:
        audit = json.load(open(args.audit))
        paths += [corpus / f"{f['id']}.json" for f in audit["failures"]]
    if args.all_replayable:
        for p in sorted(corpus.glob("*.json"))[: args.all_replayable]:
            d = json.load(open(p))
            if d.get("status") not in ("finished", "archived"):
                continue
            if args.title == "1867" and d.get("settings", {}).get("optional_rules"):
                continue
            paths.append(p)
    if not paths:
        ap.error("no games")

    ruby_repo, gems, work = Path(args.ruby_repo), Path(args.gems).resolve(), Path(args.work)
    if not (ruby_repo / "lib" / "engine.rb").exists():
        ap.error(f"no tobymao/18xx clone at {ruby_repo} (see the module docstring)")
    if ruby_rig(args.title)["gems"]:
        ensure_gems(gems)

    def rb(p: Path) -> Path:
        out = work / f"{args.title}_{p.stem}{'.loading' if LOADING else ''}.rb.jsonl"
        if args.refresh or not out.exists() or out.stat().st_size == 0:
            ruby_dump(p, out, ruby_repo, gems, args.title)
        return out

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        rb_files = list(ex.map(rb, paths))

    results = {}
    summary = {"no_divergence": 0, "diverges": 0, "ruby_rejects": 0, "rust_rejects": 0, "result_differs": 0,
               "ruby_rejects_rust_accepts": 0}
    for p, rbf in zip(paths, rb_files):
        game = json.load(open(p))
        title = game.get("title", args.title)
        rs_states, rs_final, rs_exc = split(rust_dump(game))
        rb_rows = [json.loads(line) for line in open(rbf)] if rbf.exists() else []
        rb_states, rb_final, rb_exc = split(rb_rows)
        first = None
        shown = 0
        for fid in sorted(set(rs_states) & set(rb_states)):
            d = diffs(rs_states[fid], rb_states[fid], title)
            if d:
                if first is None:
                    first = (fid, d)
                if args.verbose and shown < 8:
                    act = next((a for a in game["actions"] if a["id"] == fid), {})
                    print(f"  @{fid} {json.dumps({k: v for k, v in act.items() if k not in ('created_at', 'user')})[:160]}")
                    print(f"      {'; '.join(d[:6])}")
                    shown += 1
                if not args.verbose:
                    break
        tags = []
        if rs_exc:
            tags.append(f"rust rejects @{rs_exc['id']}: {rs_exc['exception'][:90]}")
            summary["rust_rejects"] += 1
        if rb_exc:
            tags.append(f"ruby rejects @{rb_exc['id']}: {rb_exc['exception'][:70]}")
            summary["ruby_rejects"] += 1
            # Ruby HEAD itself rejects the record (an old-rules game): the
            # corpus audit buckets a Rust rejection at the same file action
            # with no earlier state divergence as `ruby_rejects_same`.
            results[p.stem] = {"ruby_rejects_at": rb_exc["id"], "diverges_at": first[0] if first else None}
        if rb_final and not rb_exc:
            rb_res = {str(k): v for k, v in rb_final["result"].items()}
            if rs_final and not rs_exc and rb_res != rs_final["result"]:
                tags.append(f"RESULT ours={rs_final['result']} ruby={rb_res}")
                summary["result_differs"] += 1
            if rs_final and not rs_exc:
                a, b = first_finished(rs_states), first_finished(rb_states)
                if a != b:
                    tags.append(f"finish rs@{a} rb@{b} ({rb_final.get('game_end_reason') or '-'})")
                results[p.stem] = {"scores_by_seat": rb_res, "finished": rb_final["finished"],
                                   "end_reason": rb_final.get("game_end_reason") or ""}
        if first:
            summary["diverges"] += 1
            fid, d = first
            act = next((a for a in game["actions"] if a["id"] == fid), {})
            act = {k: v for k, v in act.items() if k not in ("created_at", "user", "entity_type", "auto_actions")}
            print(f"{p.stem} DIVERGES @{fid} {json.dumps(act)[:140]} | {'; '.join(d[:4])} | {' | '.join(tags)}")
        elif rb_exc and not (rs_exc and rs_exc["id"] <= rb_exc["id"]):
            # Ruby refuses an action Rust accepts: not a no-divergence result
            # (the states agreed up to Ruby's refusal)
            summary["ruby_rejects_rust_accepts"] += 1
            print(f"{p.stem} RUBY REJECTS, RUST ACCEPTS @{rb_exc['id']} | {' | '.join(tags)}")
        else:
            summary["no_divergence"] += 1
            # (a Rust refusal ends the compared rows: the states agreed up to it)
            label = f"no divergence before rust rejects @{rs_exc['id']}" if rs_exc else "no divergence"
            print(f"{p.stem} {label} | {' | '.join(tags)}")
    print(summary)
    if args.results_json:
        head = subprocess.run(["git", "-C", str(ruby_repo), "rev-parse", "HEAD"], capture_output=True, text=True)
        merged: dict = {}
        if Path(args.results_json).exists():
            prev = json.load(open(args.results_json))
            if prev.get("ruby_head") == head.stdout.strip():
                merged = prev.get("games", {})
        merged.update(results)
        json.dump({"ruby_head": head.stdout.strip(), "games": merged}, open(args.results_json, "w"),
                  indent=0, sort_keys=True)
        print(f"wrote {args.results_json} ({len(results)} games this run, {len(merged)} total)")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
