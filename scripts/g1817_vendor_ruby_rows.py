"""Vendor Ruby's per-action 1817 states of the fixtures (the first stock round; with --full, the whole games).

Reads scripts/ruby_dump.rb's dumps of the vendored fixtures (tests/fixtures/1817, dumped by
`scripts/ruby_diff.py --title 1817 --ruby-repo ~/workspace/18xx-next --work <dir> tests/fixtures/1817/*.json`
in the site's image) and writes, per fixture, Ruby's row at every file action of the first stock round up to and
including the first one whose state is in the first operating round, to tests/fixtures/1817_stock/
ruby_sr1.jsonl.gz. tests/test_g1817_stock.py replays the fixtures and compares the engine's rows with these
(scripts/ruby_diff.py's `diffs`), so the check runs without docker.

    uv run python scripts/g1817_vendor_ruby_rows.py --dumps <dir>

`--regression NAME=GAME.json ...` vendors generator walks (scripts/g1817_fuzz.py) that once diverged from Ruby, each
with Ruby's rows from `--dumps` (1817_<GAME stem>.rb.jsonl), into tests/fixtures/1817_games/regression/NAME.json and
regression_rows.jsonl.gz (tests/test_g1817_games.py replays them like the fixtures, Ruby's refusals included).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "tests" / "fixtures" / "1817_stock" / "ruby_sr1.jsonl.gz"
# --full: every row of every fixture, the final line too (tests/test_g1817_games.py)
OUT_FULL = REPO / "tests" / "fixtures" / "1817_games" / "ruby_rows.jsonl.gz"
# --regression: the walks and their rows
REG_DIR = REPO / "tests" / "fixtures" / "1817_games" / "regression"
REG_ROWS = REPO / "tests" / "fixtures" / "1817_games" / "regression_rows.jsonl.gz"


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
    ap.add_argument("--dumps", required=True, help="the ruby_diff --work dir holding 1817_<fixture>.rb.jsonl")
    ap.add_argument("--full", action="store_true", help="vendor every row of the whole games (1817_games/)")
    ap.add_argument(
        "--regression", nargs="+", metavar="NAME=GAME.json", help="vendor these walks (1817_games/regression/)"
    )
    args = ap.parse_args()
    if args.regression:
        REG_DIR.mkdir(parents=True, exist_ok=True)
        lines = []
        for spec in args.regression:
            name, path = spec.split("=", 1)
            game = json.loads(Path(path).read_text())
            rows = [json.loads(line) for line in open(Path(args.dumps) / f"1817_{Path(path).stem}.rb.jsonl")]
            (REG_DIR / f"{name}.json").write_text(json.dumps(game, sort_keys=True))
            lines.append(json.dumps({"file": f"{name}.json", "rows": rows}, sort_keys=True))
            print(f"{name}: {len(game['actions'])} actions, {len(rows)} rows")
        with gzip.open(REG_ROWS, "wt") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {REG_ROWS} ({REG_ROWS.stat().st_size} bytes)")
        return 0
    if args.full:
        lines = []
        for fx in sorted((REPO / "tests" / "fixtures" / "1817").glob("*.json")):
            rows = [json.loads(line) for line in open(Path(args.dumps) / f"1817_{fx.stem}.rb.jsonl")]
            lines.append(json.dumps({"file": fx.name, "rows": rows}, sort_keys=True))
            print(f"{fx.name}: {len(rows)} rows")
        OUT_FULL.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(OUT_FULL, "wt") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {OUT_FULL} ({OUT_FULL.stat().st_size} bytes)")
        return 0
    lines = []
    for fx in sorted((REPO / "tests" / "fixtures" / "1817").glob("*.json")):
        dump = Path(args.dumps) / f"1817_{fx.stem}.rb.jsonl"
        rows = [json.loads(line) for line in open(dump)]
        kept = sr1_rows(rows)
        lines.append(json.dumps({"file": fx.name, "rows": kept}, sort_keys=True))
        print(f"{fx.name}: {len(kept)} rows ({kept[0]['id']}..{kept[-1]['id']}, ends in {kept[-1]['round']})")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
