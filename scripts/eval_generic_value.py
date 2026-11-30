"""A title-generic checkpoint's win head on human games, by game stage: the generic counterpart of
``scripts/eval_value_head.py``.

A policy-gradient critic (``model_checkpoints_generic_pg/<run>/critic/<n>.pth``) trains on its run's own games
only, so every human game of a converted dataset (``main.py convert-generic``) is held out for it. This replays a
sample of each game's decisions (every ``--every``-th, offset per game), runs the checkpoint value-only and reports,
per stage (the decision's share of the game's decisions, in fifths), overall, by optional-rules set and by player
count:

- ``acc``: the argmax seat is one of the game's winners (chance = 1/N);
- ``p_win``: the probability the head gives the actual winners;
- ``ce``: the win CE against the outcome, next to the equal-odds baseline ``ln N``.

Usage (CPU; nothing is written but ``--out``):
    uv run python scripts/eval_generic_value.py --data human_games/generic_1822_v2 \\
        --checkpoint <run>/critic/480.pth [--checkpoint ...] [--max-games 200] [--every 8] [--out report.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from rl18xx.agent.alphazero import generic_data as gd  # noqa: E402
from rl18xx.agent.alphazero import model_generic as mg  # noqa: E402

STAGES = 5
BATCH = 64


class Sums:
    def __init__(self):
        self.rows = defaultdict(lambda: np.zeros(5))  # n, winner hits, p(winner), ce, baseline

    def add(self, key, hit, p_win, ce, base):
        r = self.rows[key]
        r += (1.0, hit, p_win, ce, base)

    def table(self) -> dict:
        return {
            str(k): {
                "n": int(r[0]),
                "acc": round(r[1] / r[0], 4),
                "p_win": round(r[2] / r[0], 4),
                "ce": round(r[3] / r[0], 4),
                "baseline": round(r[4] / r[0], 4),
            }
            for k, r in sorted(self.rows.items(), key=lambda kv: str(kv[0]))
            if r[0]
        }


def sample(record: dict, every: int) -> list:
    count = gd.record_decisions(record)
    offset = int(hashlib.sha1(str(record["id"]).encode()).hexdigest(), 16) % max(1, every)
    return list(range(offset, count, max(1, every)))


def evaluate(models: dict, dataset, ids: list, every: int) -> dict:
    sums = {name: Sums() for name in models}
    games = 0
    skipped: list = []
    t0 = time.time()
    for gid in ids:
        record = dataset.record(gid)
        decisions = sample(record, every)
        if not decisions:
            continue
        count = gd.record_decisions(record)
        rules = gd.record_rules_name(record)
        try:
            items = list(gd.iter_items(record, decisions))
        except Exception as e:  # a record the current engine no longer replays as converted: skipped, counted
            skipped.append(f"{gid}: {type(e).__name__}: {str(e)[:120]}")
            continue
        for start in range(0, len(items), BATCH):
            chunk = items[start : start + BATCH]
            batch = gd.collate(chunk)
            for name, (model, device) in models.items():
                b = gd.batch_to_device(batch, device)
                with torch.no_grad():
                    out = model(b["inputs"], value_only=True)
                log_v = torch.log_softmax(out["win_logits"].float(), dim=1)
                present = out["present"].float()
                win = b["win"].float()
                ce = -(win * log_v * present).sum(1).cpu().numpy()
                p_win = (log_v.exp() * (win > 0).float()).sum(1).cpu().numpy()
                hit = (win.gather(1, log_v.argmax(1, keepdim=True)).squeeze(1) > 0).float().cpu().numpy()
                for j, it in enumerate(chunk):
                    n = int(it["num_players"])
                    stage = min(STAGES - 1, int(STAGES * it["decision"] / max(1, count)))
                    row = (float(hit[j]), float(p_win[j]), float(ce[j]), math.log(n))
                    for key in ("all", f"stage {stage + 1}/{STAGES}", f"rules {rules}", f"{n}p"):
                        sums[name].add(key, *row)
        games += 1
        if games % 25 == 0:
            print(f"  {games}/{len(ids)} games, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    if skipped:
        print(f"  skipped {len(skipped)} games: {skipped[:3]}", file=sys.stderr)
    return {"skipped": len(skipped), **{name: s.table() for name, s in sums.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="a convert-generic dataset directory")
    ap.add_argument("--checkpoint", action="append", required=True, help="a generic checkpoint (repeatable)")
    ap.add_argument("--split", default=None, help="train / validation (default: every game)")
    ap.add_argument("--max-games", type=int, default=None, help="the first N games (by id hash)")
    ap.add_argument("--every", type=int, default=8, help="every N-th decision of each game")
    ap.add_argument("--rules", default=None, help="only games of this optional-rules set (record_rules_name)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="write the report as JSON here")
    args = ap.parse_args(argv)

    torch.set_grad_enabled(False)
    dataset = gd.GenericDataset(args.data)
    ids = dataset.game_ids(args.split) if args.split else [e["id"] for e in dataset.index]
    ids = sorted(ids, key=lambda g: hashlib.sha1(str(g).encode()).hexdigest())
    if args.rules:
        ids = [g for g in ids if gd.record_rules_name(dataset.record(g)) == args.rules]
    if args.max_games:
        ids = ids[: args.max_games]
    models = {}
    for path in args.checkpoint:
        model, meta = mg.load_checkpoint(path, args.device)
        models[path] = (model.eval(), args.device)
        print(f"{path}: titles {meta.get('titles')}", file=sys.stderr)
    report = {
        "data": args.data,
        "games": len(ids),
        "every": args.every,
        "results": evaluate(models, dataset, ids, args.every),
    }
    for name, table in report["results"].items():
        if name == "skipped":
            print(f"skipped games: {table}")
            continue
        print(f"\n{name}")
        print(f"  {'':18s} {'n':>6s} {'acc':>6s} {'p_win':>6s} {'ce':>6s} {'ln N':>6s}")
        for key, r in table.items():
            print(f"  {key:18s} {r['n']:6d} {r['acc']:6.3f} {r['p_win']:6.3f} {r['ce']:6.3f} {r['baseline']:6.3f}")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
