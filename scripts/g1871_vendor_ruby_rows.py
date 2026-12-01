"""Vendor Ruby's per-action rows of the 1871 fixtures' whole games for tests/test_g1871_games.py
(docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)").

Runs scripts/ruby_dump.rb on every tests/fixtures/1871/*.json in the reference Ruby (tobymao/18xx master: a clone
mounted read-only into the site's ``18xx_rack:dev`` image, no network; scripts/ruby_diff.py's 1871 rig) and writes
tests/fixtures/1871_games/ruby_rows.jsonl.gz (one line per fixture: its file name and Ruby's rows).

    CUDA_VISIBLE_DEVICES="" uv run python scripts/g1871_vendor_ruby_rows.py --ruby-repo <tobymao clone>
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.ruby_diff import ruby_dump  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "1871"
OUT = ROOT / "tests" / "fixtures" / "1871_games" / "ruby_rows.jsonl.gz"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ruby-repo", required=True)
    args = ap.parse_args()
    lines = []
    with tempfile.TemporaryDirectory() as tmp:
        for p in sorted(FIXTURES.glob("*.json")):
            out = Path(tmp) / f"{p.stem}.rb.jsonl"
            ruby_dump(p, out, Path(args.ruby_repo), Path(tmp), "1871")
            rows = [json.loads(line) for line in open(out)]
            lines.append(json.dumps({"file": p.name, "rows": rows}))
            print(f"{p.name}: {len(rows)} rows")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), 9))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
