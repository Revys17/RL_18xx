"""Check the analysis's site action ids against the site's own engine.

The analysis (``rl18xx/agent/advisor/analysis.py``) labels every position with the site action id it
comes after (``before_action_id``): the site's ``?action=N`` must show that position. This replays each
game as the analysis does (``analysis.Walker``) and, at every position the site can show (not the ones
inside a programmed action) and at the end, compares our engine's state with the state the site's Ruby
engine has just before the position's own move: at ``?action=<the latest kept action before it>``
(``SiteGame.before_action_id``). The analysis labels a position from the move before it on
(``analysis.label_cursors``): the kept actions in between are ones our engine doesn't play (a pass the
importer skips, ``program_*``, ``end_game``), so the cursor at the move just played shows the next
position. Ruby's state at those cursors can still differ in what the skipped action does there (the
round ending, a home token), which our engine did with the move before. The comparison uses Ruby's
``Game.load`` + ``process_to_action``, what the site's
history view runs; ``scripts/analysis_positions_ruby.rb``): round, phase, bank, every player's cash,
every corporation's price / cash / trains / share holders, private owners, the map (tiles, rotations,
tokens), and the round number of the analysis's ``round`` label. Players are compared by seat.

Known, reported separately (not failures): the acting entity where Ruby waits for a pass our 1830 skips
(a purchase from another player's corporation or a private from another player; ``autoplay`` "implicit
passes"), and "finished" at the end of a game ended on the site with "end game", which the engines don't
play (the analysis takes such a game's final result from the site).

``--write-digests FILE`` also writes, per game, a digest of Ruby's state at every checked id
(:func:`state_digest`): ``tests/fixtures/advisor/analysis_ruby_digests.json``, which
``tests/agent/advisor/test_analysis.py`` checks the mapping against without docker.

Usage (CPU only; the Ruby side runs in docker, pinned to the side-work cores, no network):

    PYTHONPATH=. python scripts/check_analysis_positions.py --games game1.json game2.json ... \\
        [--site-repo ~/workspace/18xx-next] [--image 18xx_rack:dev] [--out report.json]

The site repo is mounted read-only. Game files are inputs only.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CPUSET = "24-31,56-63"


def our_positions(game: dict) -> tuple:
    """``(site game, [(before_action_id, auto_index, snapshot, round label)], final snapshot or None)``."""
    from rl18xx.agent.advisor.analysis import SiteGame, Walker, round_label
    from scripts.ruby_replay_check import rust_snap

    sg = SiteGame(game)
    walker = Walker(sg)
    rows = []

    def capture(state):
        return rust_snap(state._game, 0), round_label(state)

    for visit in walker.visits(capture=capture):
        if not visit.applied:
            continue
        snap, label = visit.state
        rows.append((sg.before_action_id(visit.k), sg.auto_index(visit.k), snap, label, visit.k))
    final = None
    if walker.stopped is None:
        final = (sg.last_action_id, rust_snap(walker.game._game, 0), round_label(walker.game))
    return sg, rows, final, walker.stopped


def ruby_states(game_path: Path, ids: list, site_repo: Path, image: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="analysis_ids_") as tmp:
        tmp = Path(tmp)
        (tmp / "game.json").write_text(game_path.read_text())
        (tmp / "ids.json").write_text(json.dumps(sorted(set(int(i) for i in ids))))
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--cpuset-cpus",
            CPUSET,
            "-e",
            "ENGINE_LOG_LEVEL=3",
            "-v",
            f"{site_repo.resolve()}:/18xx:ro",
            "-v",
            f"{(REPO / 'scripts').resolve()}:/probe:ro",
            "-v",
            f"{tmp}:/work",
            "-w",
            "/18xx",
            image,
            "ruby",
            "/probe/analysis_positions_ruby.rb",
            "/work/game.json",
            "/work/ids.json",
            "/work/out.jsonl",
        ]
        run = subprocess.run(cmd, capture_output=True, text=True)
        out = tmp / "out.jsonl"
        if not out.is_file():
            raise RuntimeError(f"ruby failed ({run.returncode}): {run.stderr[-2000:]}")
        states = {}
        for line in out.read_text().splitlines():
            row = json.loads(line)
            states[int(row["id"])] = row
        return states


DIGEST_KEYS = ("round", "phase", "bank", "pcash", "corps", "privates", "map")


def state_digest(snap: dict) -> str:
    """A digest of the compared parts of a state (ours: ``ruby_replay_check.rust_snap``, Ruby's:
    ``analysis_positions_ruby.rb``), equal when the states are."""
    import hashlib

    corps = {
        sym: {key: (sorted(c[key]) if key == "tr" else c[key]) for key in ("p", "cash", "fl", "tr", "sh")}
        for sym, c in (snap.get("corps") or {}).items()
    }
    data = {key: snap.get(key) for key in DIGEST_KEYS}
    data["corps"] = corps
    data["pcash"] = {str(k): v for k, v in (snap.get("pcash") or {}).items()}
    data["map"] = [list(h) for h in snap.get("map") or []]
    return hashlib.sha1(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def compare(ours: dict, ruby: dict) -> list:
    from scripts.ruby_replay_check import diff_states

    out = [d for d in diff_states(ours, ruby) if not d.startswith("ent ")]
    if ours.get("map") != ruby.get("map"):
        a = {h[0]: h for h in ours.get("map") or []}
        b = {h[0]: h for h in ruby.get("map") or []}
        for hx in sorted(set(a) | set(b)):
            if a.get(hx) != b.get(hx):
                out.append(f"map {hx} rs={a.get(hx)} rb={b.get(hx)}")
    return out


def label_matches(label: str, ruby: dict) -> bool:
    kind = ruby.get("round")
    if kind == "Stock":
        return label == f"Stock Round {ruby.get('turn')}"
    if kind == "Operating":
        return label == f"Operating Round {ruby.get('turn')}.{ruby.get('round_num')}"
    return label == str(kind)


def check_game(path: Path, site_repo: Path, image: str) -> dict:
    game = json.loads(path.read_text())
    sg, rows, final, stopped = our_positions(game)
    shown = [r for r in rows if r[1] is None]
    ids = [r[0] for r in shown if r[0] > 0] + ([final[0]] if final and final[0] > 0 else [])
    ruby = ruby_states(path, ids, site_repo, image) if ids else {}
    report = {
        "game": path.name,
        "site_actions": len(game["actions"]),
        "filtered": len(sg.filtered),
        "programmed": sum(1 for s in sg.sources if s[1] is not None),
        "positions": len(rows),
        "checked": 0,
        "mismatches": [],
        "label_mismatches": [],
        "acting_differs": 0,
        "engine_stopped": None if stopped is None else str(stopped),
    }
    checks = [(r[0], r[2], r[3], r[4]) for r in shown] + ([final[:2] + (final[2], None)] if final else [])
    ended_on_site = bool(game["actions"]) and any(
        a.get("type") == "end_game" and a.get("id") == sg.last_action_id for a in game["actions"]
    )
    report["digests"] = {}
    for before, ours, label, k in checks:
        if before == 0:
            continue  # the start: nothing processed on either side
        rb = ruby.get(before)
        if rb is None or "exception" in rb:
            report["mismatches"].append({"before_action_id": before, "k": k, "diff": ["ruby has no state"]})
            continue
        report["checked"] += 1
        diff = compare(ours, rb)
        if k is None and ended_on_site:
            diff = [d for d in diff if not d.startswith("finished ")]
            report["ended_on_site"] = True
        else:
            report["digests"][str(before)] = state_digest(rb)
            if not diff and state_digest(ours) != state_digest(rb):
                diff = ["digests differ"]
        if diff:
            report["mismatches"].append({"before_action_id": before, "k": k, "diff": diff[:6]})
        if not label_matches(label, rb):
            report["label_mismatches"].append(
                {
                    "before_action_id": before,
                    "ours": label,
                    "ruby": [rb.get("round"), rb.get("turn"), rb.get("round_num")],
                }
            )
        if not ours.get("finished") and ours.get("ent") != rb.get("ent"):
            report["acting_differs"] += 1
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", nargs="+", required=True)
    ap.add_argument("--site-repo", default=str(Path.home() / "workspace" / "18xx-next"))
    ap.add_argument("--image", default="18xx_rack:dev")
    ap.add_argument("--out")
    ap.add_argument("--write-digests", help="Write Ruby's state digests per game to this JSON file")
    args = ap.parse_args()
    reports = []
    failed = 0
    for name in args.games:
        report = check_game(Path(name), Path(args.site_repo), args.image)
        reports.append(report)
        bad = len(report["mismatches"]) + len(report["label_mismatches"])
        failed += bool(bad)
        print(
            f"{report['game']}: {report['site_actions']} site actions -> {report['filtered']} entries "
            f"({report['programmed']} programmed), {report['positions']} positions, {report['checked']} checked "
            f"against Ruby: {len(report['mismatches'])} state mismatches, {len(report['label_mismatches'])} "
            f"round-label mismatches, acting entity differs at {report['acting_differs']}"
            + (f"; engine stopped: {report['engine_stopped']}" if report["engine_stopped"] else ""),
            flush=True,
        )
        for m in report["mismatches"][:5]:
            print("   ", m)
        for m in report["label_mismatches"][:3]:
            print("   ", m)
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=1))
    if args.write_digests:
        Path(args.write_digests).write_text(
            json.dumps({r["game"]: r["digests"] for r in reports}, indent=0, sort_keys=True) + "\n"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
