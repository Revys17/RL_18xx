"""Which of Ruby's 1817 code the validation games run: Ruby's own line and branch coverage over sets of games.

The Ruby replays (scripts/ruby_diff.py --title 1817) show the engine matching Ruby wherever the games go; this
shows where they go. Each set of games (the scrape, the fixtures, generator walks) is loaded whole by the site's
fork under Ruby's Coverage (scripts/g1817_ruby_coverage.rb in `docker run --rm --network none` of the 18xx_rack:dev
image, the fork mounted read only, the games read only), in shards run side by side; the counts are summed per set.
The report lists, per file of lib/engine/game/g_1817/ (and any --file given), the lines and branch arms no set ran,
and those only the generator walks ran — Ruby code the replays cannot have checked against the engine.

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1817_ruby_coverage.py --ruby-repo ~/workspace/18xx-next \\
        --set scrape=human_games/scrape_2026_10/1817 --set fixtures=tests/fixtures/1817 \\
        --set fuzz=logs/fuzz/1817 --json logs/ruby/1817_coverage.json --report
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CPUSET = os.environ.get("RUBY_DOCKER_CPUSET") or os.environ.get("RUBY_CPUSET", "24-31,56-63")
IMAGE = "18xx_rack:dev"


def run_shard(ruby_repo: Path, games: list[Path], out: Path) -> None:
    gdir = games[0].parent
    script = Path(__file__).resolve().parent / "g1817_ruby_coverage.rb"
    subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "--cpuset-cpus", CPUSET, "-e", "ENGINE_LOG_LEVEL=3",
         "-v", f"{ruby_repo.resolve()}:/18xx:ro", "-v", f"{gdir.resolve()}:/games:ro",
         "-v", f"{script.parent}:/probe:ro", "-v", f"{out.parent.resolve()}:/out",
         IMAGE, "nice", "-n", "19", "ruby", "/probe/g1817_ruby_coverage.rb", f"/out/{out.name}",
         *[f"/games/{g.name}" for g in games]],
        check=True, capture_output=True,
    )


def coverage(sets: dict[str, Path], ruby_repo: Path, jobs: int) -> dict:
    """{file: {"lines": {line: {set: count}}, "branches": {key: {set: count}}}} plus the games and errors."""
    work = Path(tempfile.mkdtemp(prefix="g1817cov_"))
    tasks = []
    for name, d in sets.items():
        games = sorted(p for p in d.glob("*.json"))
        per = max(1, -(-len(games) // jobs))
        for k in range(0, len(games), per):
            tasks.append((name, games[k:k + per], work / f"{name}_{k}.json"))
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda t: run_shard(ruby_repo, t[1], t[2]), tasks))
    agg: dict = {"games": {}, "errors": [], "files": {}}
    for name, _games, out in tasks:
        d = json.loads(out.read_text())
        agg["games"][name] = agg["games"].get(name, 0) + d["games"]
        agg["errors"] += [[name, *e] for e in d["errors"]]
        for rel, cov in d["files"].items():
            f = agg["files"].setdefault(rel, {"lines": {}, "branches": {}})
            for i, c in enumerate(cov["lines"]):
                if c is not None:
                    row = f["lines"].setdefault(str(i + 1), {})
                    row[name] = row.get(name, 0) + c
            for k, c in cov["branches"].items():
                row = f["branches"].setdefault(k, {})
                row[name] = row.get(name, 0) + c
        out.unlink()
    work.rmdir()
    return agg


def report(agg: dict, ruby_repo: Path, files: list[str], fuzz_sets: set[str]) -> None:
    print("games:", agg["games"], "load errors:", len(agg["errors"]))
    for rel in sorted(agg["files"]):
        if not (rel.startswith("game/g_1817/") or rel in files):
            continue
        src = (ruby_repo / "lib" / "engine" / rel).read_text().split("\n")
        f = agg["files"][rel]
        never, fuzz_only = [], []
        for ln, row in sorted(f["lines"].items(), key=lambda kv: int(kv[0])):
            text = src[int(ln) - 1].strip()
            if text.startswith(("'", '"')) or not text:
                continue  # a string literal (a UI text): Ruby counts it only when its method runs
            human = sum(c for s, c in row.items() if s not in fuzz_sets)
            if not sum(row.values()):
                never.append(f"  {ln:>5} | {text[:100]}")
            elif not human:
                fuzz_only.append(f"  {ln:>5} | {text[:100]} ({row})")
        for key, row in sorted(f["branches"].items(), key=lambda kv: int(kv[0].split(":")[0])):
            line, btype, atype, aline = key.split(":")
            text = src[int(aline) - 1].strip()
            human = sum(c for s, c in row.items() if s not in fuzz_sets)
            if not sum(row.values()):
                never.append(f"  {line:>5} {btype}/{atype}@{aline} | {text[:90]}")
            elif not human:
                fuzz_only.append(f"  {line:>5} {btype}/{atype}@{aline} | {text[:90]} ({row})")
        if never or fuzz_only:
            print(f"== {rel}")
            if never:
                print(" never run:")
                print("\n".join(never))
            if fuzz_only:
                print(" run only by the generator walks:")
                print("\n".join(fuzz_only))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=DIR", help="a set of games (*.json in DIR)")
    ap.add_argument("--ruby-repo", default=str(Path.home() / "workspace" / "18xx-next"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--json", help="write the summed coverage here")
    ap.add_argument("--load", help="report from a coverage JSON written before (no Ruby run)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--file", action="append", default=[], help="also report this lib/engine file (e.g. game/base.rb)")
    ap.add_argument("--fuzz-set", action="append", default=[], help="sets that are generator walks (default: "
                    "every set whose name starts with 'fuzz')")
    args = ap.parse_args()
    ruby_repo = Path(args.ruby_repo).expanduser()
    if args.load:
        agg = json.loads(Path(args.load).read_text())
    else:
        sets = {}
        for spec in args.set:
            name, d = spec.split("=", 1)
            sets[name] = Path(d)
        if not sets:
            ap.error("give at least one --set (or --load)")
        agg = coverage(sets, ruby_repo, args.jobs)
        if args.json:
            Path(args.json).write_text(json.dumps(agg))
    if args.report:
        fuzz = set(args.fuzz_set) or {s for s in agg["games"] if s.startswith("fuzz")}
        report(agg, ruby_repo, args.file, fuzz)
    return 0


if __name__ == "__main__":
    sys.exit(main())
