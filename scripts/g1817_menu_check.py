"""1817: the generator's moves against the menus the reference Ruby's UI builds, each position on a FRESH Ruby load
(scripts/g1817_ruby_menus.rb; docs/RUST_PORT_1817_1871_1846.md §11.38). The check the site layer's menus need.

Ruby's UI menus read its graph caches, and a menu built after other questions have warmed them can lack a move a
plain replay accepts (§11.29 row 5: 109 generated moves missing from a dump that built the menus at every position
of one load, every one accepted by Ruby). So the Ruby side loads the game again for each position and asks only
there. At each chosen position of a record (a scraped game, a fixture or a generator walk):

  * the engine's generated moves (``g1817_legal_moves_json``, both policies) and out-of-turn moves
    (``g1817_out_of_turn_moves_json``) against Ruby's menus at that state:
      - MISSING: a generated lay (entity, hex, tile, rotation), token (entity, city) or train (id, a price outside
        Ruby's spend range) that Ruby's menu lacks: a failure (the site would offer what Ruby's UI doesn't show);
      - EXTRA_TYPE: a generated move type for an entity that Ruby's ``actions_for`` lacks: a failure;
      - lead:<kind>: a Ruby menu entry the generator doesn't offer, counted (§11.29 row 5: the engine refuses them,
        for the cash, a mine or a ranch, or a train the corporation can't pay);
  * Ruby's acting entity and step against the engine's (STATE_DIFFERS: a failure).

Positions (file action ids: the state after that action): ``--positions N,M,...``, or ``--sample K`` per game among
the positions with a lay, token or train menu (seeded, so a rerun takes the same ones), or ``--all``.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1817_menu_check.py --sample 20 --jobs 8 \\
        --json /tmp/menus.json human_games/scrape_2026_10/1817/226449.json ...
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import engine_rs  # noqa: E402

from tests.title_replay_harness import game_seed, ruby_filtered_actions  # noqa: E402

META = {"end_game", "log", "message", "undo", "redo"}


def _real(ts) -> set:
    return {t for t in ts if t not in META and not t.startswith("program_")}


def _ent(w: dict) -> str:
    et = w.get("entity_type")
    if et == "player":
        return f"player:{w['entity']}"
    if et == "company":
        return f"company:{w['entity']}"
    return str(w["entity"])


def engine_positions(game: dict, wanted, menus_only: bool = False) -> dict:
    """The engine's view after each file action id in ``wanted`` (None: every one): acting entity, step, the
    generated moves under both policies and the out-of-turn moves (``menus_only``: only whether the acting entity's
    action types hold a lay, a token or a train, the positions to sample from)."""
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    rules = list((game.get("settings") or {}).get("optional_rules") or [])
    g = engine_rs.BaseGame.new_titled("1817", {v: f"Player {v}" for v in seat.values()}, rules or None, game_seed(game))
    raw = json.loads(json.dumps(game["actions"]))
    for a in raw:
        a["_fid"] = a.get("id")
        for au in a.get("auto_actions") or []:
            au["_fid"] = a.get("id")
    out: dict = {}

    def look(fid):
        if g.finished or (wanted is not None and fid not in wanted):
            return
        if menus_only:
            if {"lay_tile", "place_token", "buy_train"} & set(g.g1817_legal_types()):
                out[fid] = True
            return
        snap = json.loads(g.g1817_snapshot())
        out[fid] = {
            "ent": snap["ent"],
            "step": snap["step"],
            "rules": json.loads(g.g1817_legal_moves_json("rules")),
            "restricted": json.loads(g.g1817_legal_moves_json("restricted")),
            "oot": json.loads(g.g1817_out_of_turn_moves_json("rules")),
        }

    last = 0
    for a in ruby_filtered_actions(raw):
        fid = a.pop("_fid", None)
        if fid != last:
            look(last)
            last = fid
        if a.get("entity_type") == "player":
            a["entity"] = a["user"] = seat.get(a["entity"], a["entity"])
        try:
            g.process_action(a)
        except BaseException:  # noqa: BLE001 -- a record the engine refuses (231621, Ruby refuses it too): stop there
            out["refused_at"] = fid
            return out
    look(last)
    return out


def ruby_menus(path: Path, positions: list[int], ruby_repo: Path) -> dict:
    from scripts.ruby_diff import CPUSET

    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "positions.json").write_text(json.dumps(positions))
        subprocess.run(
            [
                "docker", "run", "--rm", "--network", "none", "--cpuset-cpus", CPUSET, "-e", "ENGINE_LOG_LEVEL=3",
                "-v", f"{ruby_repo.resolve()}:/18xx:ro", "-v", f"{path.resolve().parent}:/games:ro",
                "-v", f"{Path(__file__).resolve().parent}:/probe:ro", "-v", f"{td}:/out",
                "18xx_rack:dev", "ruby", "/probe/g1817_ruby_menus.rb", f"/games/{path.name}", "/out/positions.json",
                "/out/menus.jsonl",
            ],
            check=False,
            capture_output=True,
        )
        f = Path(td) / "menus.jsonl"
        if not f.exists():
            return {}
        return {r["id"]: r for r in map(json.loads, f.read_text().splitlines())}


def compare(eng: dict, rb: dict, st: collections.Counter, ex: list, gid: str, fid: int) -> None:
    def bad(kind: str, detail) -> None:
        st[kind] += 1
        if len(ex) < 40:
            ex.append((gid, fid, kind, detail))

    if rb.get("finished"):
        return
    if "exception" in rb:
        bad("RUBY_EXCEPTION", rb["exception"])
        return
    st["positions"] += 1
    # (the engine names a company bare, Ruby's dump as "company:<id>")
    if (rb.get("ent") or "").removeprefix("company:") != (eng["ent"] or "") or rb.get("step") != eng["step"]:
        bad("STATE_DIFFERS", (eng["ent"], rb.get("ent"), eng["step"], rb.get("step")))
    moves = eng["rules"] + [m for m in eng["restricted"] if m not in eng["rules"]]
    # types per entity
    ruby_types = {rb.get("ent"): _real(rb.get("types", []))}
    ruby_types.update({f"company:{k}": _real(v) for k, v in rb.get("co", {}).items()})
    ruby_types.update({k: _real(v) for k, v in rb.get("corp", {}).items()})
    ruby_types.update({k: _real(v) for k, v in rb.get("pl", {}).items()})
    for m in moves + eng["oot"]:
        e, t = _ent(m["wire"]), m["wire"]["type"]
        st["moves"] += 1
        if t not in ruby_types.get(e, set()):
            bad("EXTRA_TYPE", (e, t, sorted(ruby_types.get(e, set()))))
    # lays
    if "lays" in rb:
        st["lay_positions"] += 1
        U = set(rb["lays"])
        G = {
            f"{_ent(m['wire'])}|{m['wire']['hex']}|{str(m['wire']['tile']).rpartition('-')[0]}|{m['wire']['rotation']}"
            for m in moves
            if m["wire"]["type"] == "lay_tile"
        }
        st["lays_generated"] += len(G)
        for x in sorted(G - U):
            bad("MISSING:lay", x)
        st["lead:lay"] += len(U - G)
    if "tokens" in rb:
        st["token_positions"] += 1
        U = set(rb["tokens"])
        G = {f"{_ent(m['wire'])}|{m['wire']['city']}" for m in moves if m["wire"]["type"] == "place_token"}
        st["tokens_generated"] += len(G)
        for x in sorted(G - U):
            bad("MISSING:token", x)
        st["lead:token"] += len(U - G)
    if "trains" in rb:
        st["train_positions"] += 1
        U = {}
        for x in rb["trains"]:
            p = x.split("|")
            if len(p) == 4:
                U[p[0]] = (int(p[2]), int(p[3]))
        gen = set()
        for m in moves:
            w = m["wire"]
            if w["type"] != "buy_train":
                continue
            gen.add(w["train"])
            st["trains_generated"] += 1
            lo, hi = (m["range"][0], m["range"][1]) if m["range"] else (w["price"], w["price"])
            if w["train"] not in U:
                bad("MISSING:train", (w["train"], lo, hi))
            elif not (U[w["train"]][0] <= lo and hi <= U[w["train"]][1]):
                bad("MISSING:train_price", (w["train"], lo, hi, U[w["train"]]))
        st["lead:train"] += len(set(U) - gen)


def check_game(args) -> tuple:
    path, positions, sample, seed, ruby_repo = args
    path = Path(path)
    game = json.load(open(path))
    gid = path.stem
    st: collections.Counter = collections.Counter()
    ex: list = []
    try:
        if positions:
            want = positions
        else:
            menus = sorted(f for f in engine_positions(game, None, menus_only=True) if f != "refused_at")
            want = menus if sample is None else sorted(random.Random(f"{seed}:{gid}").sample(menus, min(sample, len(menus))))
        eng = engine_positions(game, set(want))
    except BaseException as exc:  # noqa: BLE001
        return collections.Counter({"ENGINE_ERROR": 1}), [(gid, None, "ENGINE_ERROR", repr(exc)[:200])]
    if "refused_at" in eng:
        st["replay_refused"] += 1
    want = [p for p in want if p in eng and p != "refused_at"]
    if not want:
        return st, ex
    rb = ruby_menus(path, want, Path(ruby_repo))
    for fid in want:
        if fid not in rb:
            st["RUBY_NO_ROW"] += 1
            continue
        compare(eng[fid], rb[fid], st, ex, gid, fid)
    st["games"] += 1
    return st, ex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games", nargs="+", help="game JSON files or directories of them")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--positions", help="file action ids, comma separated (one game)")
    g.add_argument("--sample", type=int, help="positions per game, among those with a lay, token or train menu")
    g.add_argument("--all", action="store_true", help="every position with a lay, token or train menu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--ruby-repo", default=os.path.expanduser("~/workspace/18xx-next"))
    ap.add_argument("--json", help="write the counts and failures here")
    args = ap.parse_args()
    paths = []
    for x in args.games:
        p = Path(x)
        paths.extend(sorted(p.glob("*.json")) if p.is_dir() else [p])
    positions = [int(v) for v in args.positions.split(",")] if args.positions else None
    sample = None if args.all else (args.sample if args.sample is not None else 20)
    todo = [(str(p), positions, sample, args.seed, args.ruby_repo) for p in paths]
    st: collections.Counter = collections.Counter()
    ex: list = []
    if args.jobs > 1:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(args.jobs) as pool:
            parts = pool.map(check_game, todo, chunksize=1)
    else:
        parts = [check_game(t) for t in todo]
    for s, e in parts:
        st.update(s)
        ex.extend(e[: max(0, 40 - len(ex))])
    for e in ex[:20]:
        print("FAIL", json.dumps(e, default=str)[:300])
    print(dict(st))
    if args.json:
        json.dump({"stats": st, "failures": ex}, open(args.json, "w"), indent=1, default=str)
    # the failures' keys are upper case (MISSING:*, EXTRA_TYPE, STATE_DIFFERS, RUBY_*, ENGINE_ERROR)
    return 1 if any(v for k, v in st.items() if k[:1].isupper()) else 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    sys.exit(main())
