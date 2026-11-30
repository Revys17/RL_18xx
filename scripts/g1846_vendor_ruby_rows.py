"""Vendor Ruby's per-action 1846 states of the fixtures' first stock round (docs/RUST_PORT_1817_1871_1846.md "Port log
(1846)"; scripts/g1817_vendor_ruby_rows.py's pattern).

Reads scripts/ruby_dump.rb's dumps of the vendored fixtures (tests/fixtures/1846, dumped by
`scripts/ruby_diff.py --title 1846 --ruby-repo ~/workspace/18xx-next --work <dir> tests/fixtures/1846/*.json` in the
site's image) and writes, per fixture, Ruby's row at every file action of the first stock round up to and including the
first one whose state is in the first operating round (a fixture ended by hand in the stock round: its rows to the
end), to tests/fixtures/1846_stock/ruby_sr1.jsonl.gz. tests/test_g1846_stock.py replays the fixtures and compares the
engine's rows with these (scripts/ruby_diff.py's `diffs`), so the check runs without docker.

    uv run python scripts/g1846_vendor_ruby_rows.py --dumps <dir>

`--full` vendors every row of every fixture (the whole games, every round) to tests/fixtures/1846_games/
ruby_rows.jsonl.gz instead (tests/test_g1846_games.py); with `--regression`, generator walks of every round go to
tests/fixtures/1846_games/regression/ and its regression_rows.jsonl.gz.

`--regression NAME=GAME.json ...` vendors generator walks (scripts/g1846_fuzz.py) that once diverged from Ruby, each
with Ruby's rows from `--dumps` (1846_<GAME stem>.rb.jsonl), into tests/fixtures/1846_stock/regression/NAME.json and
regression_rows.jsonl.gz (tests/test_g1846_stock.py replays them).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tests" / "fixtures" / "1846_stock" / "ruby_sr1.jsonl.gz"
REG_DIR = REPO / "tests" / "fixtures" / "1846_stock" / "regression"
REG_ROWS = REPO / "tests" / "fixtures" / "1846_stock" / "regression_rows.jsonl.gz"
FULL_OUT = REPO / "tests" / "fixtures" / "1846_games" / "ruby_rows.jsonl.gz"
FULL_REG_DIR = REPO / "tests" / "fixtures" / "1846_games" / "regression"
FULL_REG_ROWS = REPO / "tests" / "fixtures" / "1846_games" / "regression_rows.jsonl.gz"


def sr1_rows(rows: list[dict]) -> list[dict]:
    out, seen_stock = [], False
    for r in rows:
        if "round" not in r:
            continue
        if r["round"] == "Stock":
            seen_stock = True
        if seen_stock:
            out.append(r)
            if r["round"] != "Stock":
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dumps", required=True, help="the ruby_diff --work dir holding 1846_<fixture>.rb.jsonl")
    ap.add_argument("--regression", nargs="+", metavar="NAME=GAME.json", help="vendor these walks (regression/)")
    ap.add_argument("--full", action="store_true", help="whole games: every row (tests/fixtures/1846_games)")
    args = ap.parse_args()
    global OUT, REG_DIR, REG_ROWS
    if args.full:
        OUT, REG_DIR, REG_ROWS = FULL_OUT, FULL_REG_DIR, FULL_REG_ROWS
    if args.regression:
        REG_DIR.mkdir(parents=True, exist_ok=True)
        lines = []
        for spec in args.regression:
            name, path = spec.split("=", 1)
            game = json.loads(Path(path).read_text())
            rows = [json.loads(line) for line in open(Path(args.dumps) / f"1846_{Path(path).stem}.rb.jsonl")]
            (REG_DIR / f"{name}.json").write_text(json.dumps(game, sort_keys=True))
            lines.append(json.dumps({"file": f"{name}.json", "rows": rows}, sort_keys=True))
            print(f"{name}: {len(game['actions'])} actions, {len(rows)} rows")
        with gzip.open(REG_ROWS, "wt") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {REG_ROWS} ({REG_ROWS.stat().st_size} bytes)")
        return 0
    lines = []
    for fx in sorted((REPO / "tests" / "fixtures" / "1846").glob("*.json")):
        rows = [json.loads(line) for line in open(Path(args.dumps) / f"1846_{fx.stem}.rb.jsonl")]
        kept = rows if args.full else sr1_rows(rows)
        lines.append(json.dumps({"file": fx.name, "rows": kept}, sort_keys=True))
        last = [r for r in kept if "round" in r][-1]
        print(f"{fx.name}: {len(kept)} rows (..{last['id']}, ends in {last['round']})")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
