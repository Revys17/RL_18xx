"""Write the 1846 bots' test games (tests/fixtures/1846_bots): 1846 games stored as the site (rl18xx-next) stores
them -- every move made through the site's own engine, ``site_engine move`` (its id, user, time and auto actions,
the receivership's automatic run among them), base rules (the printed issue timing) -- with no human data.

``play``: the bots on every seat, as the bot hub plays them (:class:`titled.TitledGame` following the site's game,
:class:`titled.TitledPolicy` choosing at the site engine's ``view``), from the empty game to its end; every move
must be accepted and both engines must agree on who acts at every position.

``receivership``: a walk of the engine's own generator steered toward a corporation in receivership that must
discard a train (corporations stock up on 4-trains, a president dumps a stocked one into the pool, a 5-train
crowds it), re-posted through the site's engine up to that discard, where the site offers the move to every player
not bankrupt.

    CUDA_VISIBLE_DEVICES= python scripts/make_1846_bot_fixtures.py play --players 4 --seed 22 \\
        --checkpoint ~/longrun/work/bots/gpg1846_20261217/learner/1000.pth --out tests/fixtures/1846_bots/site_4p.json
    python scripts/make_1846_bot_fixtures.py receivership --out tests/fixtures/1846_bots/receivership_discard_5p.json

``play --title 1871`` writes the 1871 bots' test games (tests/fixtures/1871_bots) the same way.

The site's engine is rl18xx-next's ``site_engine`` binary (``--site-engine``; its engine-rs pin should be this
checkout's commit).
"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SITE_ENGINE = Path.home() / "workspace" / "18xx-next" / "engine-rs" / "dist" / "bin" / "site_engine"
FIRST_USER_ID = 201
START_TIME = 1_760_000_000


class Site:
    """The site's engine: ``view`` (the bot API's view) and ``move`` (a post, stored as the server stores it)."""

    def __init__(self, binary):
        self.binary = str(binary)

    def _run(self, command: str, payload: dict) -> dict:
        out = subprocess.run([self.binary, command], input=json.dumps(payload), capture_output=True, text=True)
        if not out.stdout:
            raise RuntimeError(f"site_engine {command}: exit {out.returncode}: {out.stderr[-500:]}")
        return json.loads(out.stdout)

    def view(self, game: dict) -> dict:
        view = self._run("view", {"game": game})["view"]
        view["last_id"] = game["actions"][-1]["id"] if game["actions"] else 0
        return view

    def post(self, game: dict, action: dict, user, now: int) -> dict:
        """Store ``action`` posted by ``user`` (appended to ``game``) or raise with the site's refusal."""
        answer = self._run("move", {"game": game, "action": action, "user": user, "now": now})
        if answer.get("verdict") != "accepted":
            raise RuntimeError(f"the site refused {action}: {answer.get('error')}")
        stored = dict(answer["action"], user=user)
        game["actions"].append(stored)
        return stored


def new_site_game(game_id: int, players: int, seed: int, names: str, title: str = "1846") -> dict:
    users = [FIRST_USER_ID + i for i in range(players)]
    return {
        "id": game_id,
        "title": title,
        "status": "active",
        "settings": {"seed": seed, "optional_rules": [], "player_order": users},
        "players": [{"id": user, "name": f"{names} {i + 1}"} for i, user in enumerate(users)],
        "actions": [],
    }


def play(args) -> dict:
    from rl18xx.agent.advisor.autoplay import SiteView
    from rl18xx.agent.advisor.titled import TitledGame, TitledPolicy

    site = Site(args.site_engine)
    policy = TitledPolicy(args.title, args.checkpoint, seed=args.seed, temperature=args.temperature)
    game = new_site_game(91000 + args.seed, args.players, args.seed, "Bot", policy.title)
    live = TitledGame(game)
    now = START_TIME
    while len(game["actions"]) < args.max_moves:
        view = site.view(game)
        if view.get("finished"):
            break
        live.update(game)
        if live.step() != view.get("step"):
            raise RuntimeError(f"action {view['last_id']}: our step {live.step()}, the site's {view.get('step')}")
        if live.title != "1846" and [live.user_id(live.acting_seat())] != view["acting"]:
            raise RuntimeError(f"action {view['last_id']}: our seat {live.acting_seat()}, the site's {view['acting']}")
        result = policy.move(live, SiteView.parse(view), range(1, args.players + 1))
        now += 7
        site.post(game, result["action"], result["user"], now)
    game["status"] = "finished" if site.view(game).get("finished") else "active"
    return game


def _kind(train) -> str:
    return str(train).split("-")[0]


def _weights(moves: list, snapshot: dict) -> list:
    """The steered walk's weights: 4-trains concentrated in the stocked corporations, a stocked corporation's
    president selling out (the president's certificate into the pool: receivership), then a 5-train (limit 3)."""
    corps = snapshot.get("corps") or {}

    def stock(sym):
        return sum(1 for t in corps.get(sym, {}).get("tr") or [] if _kind(t) in ("4", "5", "6"))

    crowd = any(
        c.get("owner") == "market" and not c.get("closed") and sum(_kind(t) == "4" for t in c.get("tr") or []) >= 4
        for c in corps.values()
    )
    out = []
    for move in moves:
        wire, weight = move["wire"], 1.0
        kind = wire.get("type")
        if kind == "buy_train":
            train = _kind(wire.get("train"))
            if train == "2":
                weight = 4.0
            elif train == "4":
                seller = next((s for s, c in corps.items() if wire.get("train") in (c.get("tr") or [])), None)
                ok = seller is None or stock(wire.get("entity")) >= stock(seller)
                weight = 30.0 * (1 + stock(wire.get("entity"))) if ok else 0.1
            elif train == "5":
                weight = 1000.0 if crowd else 0.001
            else:
                weight = 0.01
        elif kind in ("sell_shares", "buy_shares") and wire.get("entity_type") == "player":
            sym = (wire.get("shares") or ["?_"])[0].rsplit("_", 1)[0]
            president = corps.get(sym, {}).get("owner") == f"player:{wire['entity']}"
            if kind == "sell_shares" and president and stock(sym) >= 4:
                weight = 500.0 if any(s.endswith("_0") for s in wire.get("shares") or []) else 50.0
            elif kind == "buy_shares" and not president and stock(sym) >= 2:
                weight = 0.05
        elif kind == "dividend":
            weight = 3.0 if wire.get("kind") == "withhold" else 1.0
        elif kind in ("issue_shares", "sell_shares"):
            weight = 5.0  # a corporation's issue
        out.append(weight)
    return out


def receivership_walk(players: int, seed: int, rng: random.Random):
    """The walk's actions up to a receivership corporation's discard, or None."""
    import engine_rs

    game = engine_rs.BaseGame.new_titled("1846", {i: f"Player {i}" for i in range(1, players + 1)}, None, seed)
    for _ in range(4000):
        if game.finished:
            return None
        moves = json.loads(game.g1846_legal_moves_json())
        snapshot = json.loads(game.g1846_snapshot())
        if snapshot.get("step") == "DiscardTrain" and game.g1846_acting_player() is None:
            return [dict(a) for a in game.raw_actions]
        move = rng.choices(moves, weights=_weights(moves, snapshot))[0]
        wire = dict(move["wire"])
        if move["range"]:
            lo, hi, step = move["range"]
            wire["price"] = lo + rng.randrange((hi - lo) // max(step, 1) + 1) * max(step, 1)
            if wire["type"] == "buy_train":
                wire["price"] = lo  # (trains between corporations at $1: the stock moves cheaply)
        game.process_action(wire)
    return None


def receivership(args) -> dict:
    site = Site(args.site_engine)
    for walk in range(args.walks):
        players = 3 + walk % 3
        actions = receivership_walk(players, 2000 + walk, random.Random(walk))
        if actions is not None:
            break
    else:
        raise SystemExit(f"no receivership discard in {args.walks} walks")
    print(f"walk {walk}: {players} players, a receivership discard after {len(actions)} actions")
    game = new_site_game(95000 + walk, players, 2000 + walk, "Player")
    users = [p["id"] for p in game["players"]]
    now = START_TIME
    for action in actions:
        action = {k: v for k, v in action.items() if k not in ("id", "user", "created_at")}
        if action.get("entity_type") == "player":
            action["entity"] = users[int(action["entity"]) - 1]
        view = site.view(game)
        entity = view.get("entity") or {}
        if action["type"] == "run_routes" and (
            str(entity.get("id")) != str(action["entity"]) or view["step"] != "Route"
        ):
            continue  # the site made it already: the receivership's automatic run
        user = action["entity"] if action.get("entity_type") == "player" else entity.get("player")
        now += 5
        site.post(game, action, user if user is not None else view["acting"][0], now)
    view = site.view(game)
    assert view["step"] == "DiscardTrain" and view["entity"]["player"] is None and len(view["acting"]) > 1, view
    return game


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site-engine", default=str(SITE_ENGINE))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play", help="the bots on every seat, through the site's engine")
    p.add_argument("--title", default="1846", help="a title the site's engine plays (1846, 1871)")
    p.add_argument("--players", type=int, default=4)
    p.add_argument("--seed", type=int, default=22, help="the game's seed (and the policy's sampling seed)")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--temperature", type=float, default=None, help="default: the run's learner_temperature")
    p.add_argument("--max-moves", type=int, default=3000)
    p.add_argument("--out", required=True)
    r = sub.add_parser("receivership", help="a steered walk to a receivership discard, through the site's engine")
    r.add_argument("--walks", type=int, default=300)
    r.add_argument("--out", required=True)
    args = parser.parse_args()
    game = play(args) if args.command == "play" else receivership(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(game, separators=(",", ":")) + "\n")
    print(f"{args.out}: {len(game['actions'])} actions, {game['status']}")


if __name__ == "__main__":
    main()
