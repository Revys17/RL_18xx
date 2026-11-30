"""Whole-game analysis of finished 1867 and 1822 site games: ``analysis.py``'s result for 1830, on the title-generic
models (``/api/analysis*``, ``analysis_jobs`` dispatches by title; ``docs/advisor_analysis.md`` "1867 and 1822").

**Following the game** (:class:`TitledSiteGame`) is the bots' (``titled.TitledGame``): the site's actions as Ruby's
``Game.load`` processes them (``ruby_filtered_actions``: undo / redo, each kept action followed by its recorded auto
actions; messages, ``program_*``, ``end_game`` and ``log`` dropped), replayed into an ``engine_rs`` game of the title
seeded as Ruby seeds it, the site's players as seats 1..N in the site's order, the optional rules canonical. Every
entry is a position (the game before it); each keeps its source -- the site action id and, for a recorded auto action,
its index in ``auto_actions`` -- so positions carry the site's ids exactly as the 1830 analysis's do
(``before_action_id`` / ``action_id`` / ``auto_index``, ``analysis.label_cursors``).

**What is computed** (:class:`TitledAnalyser`), as for 1830 with the title's networks (:class:`TitledSystem`):

- ``win``: the critic's win head (``--title-search``'s value checkpoint), normalised; the result at the end.
- At a decision (more than one legal move, or one with an open price; the title's cross-player policy's moves, which
  the bots play): the policy's probabilities at its search temperature (the bots' ``ptemp``, else the run's
  ``learner_temperature``), the played move's probability and rank (the recorded action matched to a legal move as
  the title's human-game importer matches it; a move outside the policy's moves -- a purchase or merger across
  players -- is shown, not judged) and the top 3, each priced by the price head's likeliest cell.
- The screen: the top 3 and the played move applied to a copy, the forced moves after them played, valued by the
  critic one move deep; where the best candidate beats the played move by ``SCREEN_LOSS`` (``deep``: every decision
  the policy isn't sure of), a ``VERIFY_READOUTS``-readout search (``generic_search``: the Rust tree over the
  title's generator moves, the bots' settings, the critic's **win** head so losses are in win-share points like the
  graph and 1830's) compares the played move with its most visited move; only that search's loss is a verdict
  (4 / 8 / 15 pp).

**Policy only**: a title without a critic (``--title-policy`` alone) gets ``policy_only: true``: no win estimates
(``win`` null), no screen, no verdicts; ``best`` holds the policy's top 3 with their probabilities, ``played`` its
probability and rank (the site's Contract C "Policy-only results": those keys left out); eval and "think longer" are
refused (``analysis_jobs.PolicyOnly``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

from rl18xx.agent.advisor.analysis import (
    BATCH,
    DEPTHS,
    EASY_PROBABILITY,
    FORCED_CHAIN_LIMIT,
    SCREEN_LOSS,
    THINK_MOVES,
    TOP_CANDIDATES,
    VALUE_CHUNK,
    VERDICTS,
    VERIFY_READOUTS,
    BadGame,
    Cancelled,
    EngineStopped,
    SiteGame,
    _ordered,
    _pp,
    _r,
    _summary,
    check_game_shape,
    label_cursors,
    ruby_kept_ids,
    verdict_class,
)
from rl18xx.agent.advisor.describe_titled import TitledContext, currency, describe_titled
from rl18xx.agent.advisor.live_game import UnsupportedGame

LOGGER = logging.getLogger(__name__)

# Bump when the titled analysis changes what it computes: cached results are keyed by it.
TITLED_ANALYSIS_VERSION = 1
#: Verifying searches run together (lockstep: one request per network per round for all of them, up to 8 leaves
#: each): CPU forwards of many positions cost far less per position than of 8, and a round holds the search lock
#: for at most one such request.
LOCKSTEP_TREES = 8
#: Fields the site adds to an action (never compared, never sent back).
SITE_FIELDS = ("id", "created_at", "user")
_SOURCE = "__site"


def _normalised(values) -> list:
    values = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    total = values.sum()
    return (values / total if total > 0 else np.full(len(values), 1.0 / max(1, len(values)))).tolist()


def _shares(worth) -> list:
    best = max(worth)
    return _normalised([1.0 if w >= best - 1e-6 else 0.0 for w in worth])


# ----------------------------------------------------------------- the site game
def ruby_filtered_with_sources(actions: list) -> tuple:
    """``(ruby_filtered_actions(actions), sources)``: Ruby's processed stream and, per entry, ``(site action id,
    index in its auto_actions or None)`` (the filter itself is the harness's, each action tagged before)."""
    from tests.title_replay_harness import ruby_filtered_actions

    tagged = copy.deepcopy(actions)
    for action in tagged:
        if isinstance(action, dict):
            action[_SOURCE] = (action.get("id"), None)
            for j, auto in enumerate(action.get("auto_actions") or []):
                if isinstance(auto, dict):
                    auto[_SOURCE] = (action.get("id"), j)
    filtered = ruby_filtered_actions(tagged)
    sources = []
    for entry in filtered:
        site = entry.pop(_SOURCE, None)
        sources.append((int(site[0]), site[1]) if site and site[0] is not None else (None, None))
    return filtered, sources


class TitledSiteGame:
    """A site game of a title the analysis serves with generic models (``titled.TITLES``), prepared for the engine:
    players by seat, Ruby's filtered entries (players as engine ids) and each entry's site source."""

    # The site-id bookkeeping is the 1830 analysis's (it reads ``sources`` and ``kept_ids`` only).
    _kept_before = SiteGame._kept_before
    before_action_id = SiteGame.before_action_id
    action_id = SiteGame.action_id
    auto_index = SiteGame.auto_index
    last_action_id = SiteGame.last_action_id
    entries_through = SiteGame.entries_through

    def __init__(self, game: dict, trained_counts=None):
        from rl18xx.agent.advisor.titled import seat_base, titled_problem
        from rl18xx.agent.alphazero.titles import title_spec
        from tests.title_replay_harness import game_seed

        check_game_shape(game)
        problem = titled_problem(game)
        if problem:
            raise UnsupportedGame(problem)
        if game.get("status") == "archived":
            raise UnsupportedGame("The game is archived: the site no longer has its moves.")
        self.game = game
        self.title = str(game["title"])
        self.game_id = game["id"]
        self.status = game.get("status")
        self.players = [
            {"seat": i + 1, "id": p.get("id"), "name": str(p.get("name") or f"Player {i + 1}")}
            for i, p in enumerate(game["players"])
        ]
        self.num_players = len(self.players)
        self.mapping = {p["id"]: p["seat"] for p in self.players}
        self.names = {p["seat"]: p["name"] for p in self.players}
        self.base = seat_base(self.title)
        self.seed = int(game_seed(game))
        rules = [str(r) for r in (game.get("settings") or {}).get("optional_rules") or []]
        self.optional_rules = tuple(title_spec(self.title).canonical_rules(rules)) if rules else ()
        self.trained_counts = tuple(int(c) for c in trained_counts) if trained_counts else ()
        try:
            filtered, self.sources = ruby_filtered_with_sources(game["actions"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise BadGame(f"The game's actions can't be read: {type(e).__name__}: {e}") from None
        for action in filtered:
            if action.get("entity_type") == "player":
                seat = self.mapping.get(action.get("entity"))
                if seat is None:
                    raise BadGame(f"Action {action.get('id')}: {action.get('entity')} is not one of the game's players")
                action["entity"] = action["user"] = self.base + seat
        self.filtered = filtered
        self.kept_ids = ruby_kept_ids(game["actions"])
        head = json.dumps([self.title, str(self.game_id), self.optional_rules, self.num_players, self.seed])
        self.digests = [hashlib.sha1(head.encode()).digest()]
        for action in filtered:
            key = json.dumps(action, sort_keys=True, separators=(",", ":"), default=str)
            self.digests.append(hashlib.sha1(self.digests[-1] + key.encode()).digest())

    @property
    def untested(self) -> bool:
        return bool(self.trained_counts) and self.num_players not in self.trained_counts

    def position_key(self, k: int) -> tuple:
        """A cache key of the position before entry ``k``: the entries before it (no importer lookahead here)."""
        return (self.digests[min(int(k), len(self.filtered))], int(k))

    def new_engine(self):
        from rl18xx.agent.alphazero.generic_data import new_engine_game

        players = {self.base + i: f"Player {i}" for i in range(1, self.num_players + 1)}
        return new_engine_game(self.title, players, self.optional_rules, self.seed)

    def seat_of(self, engine_id) -> Optional[int]:
        try:
            seat = int(engine_id) - self.base
        except (TypeError, ValueError):
            return None
        return seat if 1 <= seat <= self.num_players else None

    def site_action(self, engine_action: dict, k: int = 0) -> dict:
        """An engine action in the site's format: a player entity as the site's user id, no site-set fields."""
        out = {key: v for key, v in engine_action.items() if key not in SITE_FIELDS}
        if out.get("entity_type") == "player":
            seat = self.seat_of(out.get("entity"))
            if seat is not None:
                out["entity"] = self.players[seat - 1]["id"]
        return out

    def final_shares(self, raw) -> Optional[list]:
        """Each seat's share of the win at the end: the site's result when it has one, else the engine's."""
        result = self.game.get("result")
        worth = None
        if self.status == "finished" and isinstance(result, dict) and result:
            try:
                by_key = {str(k): float(v) for k, v in result.items()}
            except (TypeError, ValueError):
                by_key = {}
            for key in ("id", "name"):
                worth = [by_key.get(str(p[key])) for p in self.players]
                if all(w is not None for w in worth):
                    break
            else:
                worth = None
        if worth is None and raw is not None and raw.finished:
            r = raw.result()
            worth = [float(r.get(self.base + seat, 0.0)) for seat in range(1, self.num_players + 1)]
        return None if worth is None else _shares(worth)


@dataclass
class TitledVisit:
    k: int
    state: object  # the engine game before entry k (a clone), or what ``capture`` made of it
    action: dict


class TitledWalker:
    """Replays a :class:`TitledSiteGame`, visiting each entry's position before it is processed."""

    def __init__(self, site_game: TitledSiteGame):
        self.site_game = site_game
        self.game = site_game.new_engine()
        self.stopped: Optional[EngineStopped] = None
        self.k = len(site_game.filtered)

    def visits(self, stop: Optional[int] = None, capture: Optional[Callable] = None) -> Iterator[TitledVisit]:
        capture = capture or (lambda raw: raw.pickle_clone())
        filtered = self.site_game.filtered
        stop = len(filtered) if stop is None else min(int(stop), len(filtered))
        raw = self.game
        for k in range(stop):
            action = filtered[k]
            state = capture(raw)
            try:
                raw.process_action(dict(action))
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:  # noqa: BLE001 -- pyo3's PanicException is a BaseException
                self.stopped = EngineStopped(k, action, e)
                return
            yield TitledVisit(k, state, action)

    def position_before(self, stop: int):
        """The game before entry ``stop`` (the end when ``stop`` is past the last); sets ``stopped`` on an engine
        error. ``k`` is ``stop``."""
        for _ in self.visits(stop=stop, capture=lambda raw: None):
            pass
        self.k = min(int(stop), len(self.site_game.filtered))
        return self.game


def round_label(raw) -> str:
    """The round as the site names it: "Stock Round 3", "Operating Round 2.1", else the round's own name."""
    try:
        kind = str(raw.round.round_type)
        if kind == "Stock":
            return f"Stock Round {raw.turn}"
        if kind == "Operating":
            return f"Operating Round {raw.turn}.{raw.round.round_num}"
        return kind if kind == "Auction" or kind.endswith("Round") else f"{kind} Round"
    except Exception:  # noqa: BLE001 -- a finished game
        return "Game over"


# ----------------------------------------------------------------- networks
class _LockedClient:
    """A ``LocalGenericClient`` whose forwards take ``lock`` (the advisor's inference lock)."""

    def __new__(cls, server, lock):
        from rl18xx.agent.alphazero.generic_inference import LocalGenericClient

        class Locked(LocalGenericClient):
            def receive_outputs(self, pending):
                with lock:
                    return super().receive_outputs(pending)

        return Locked(server)


class _ValueOnlyClient:
    """The critic as a ``lockstep.GenericEvaluator`` value client: a value-only forward (the evaluator reads only its
    ``win`` / ``score``; the full forward also scored every legal row), in-process under ``lock``."""

    def __init__(self, model, lock, device="cpu"):
        self.model = model
        self.lock = lock
        self.device = device

    def send_inputs(self, arrays: dict, price_eps: float = 0.0, want_price_logp: bool = False, compress: bool = True):
        return arrays

    def receive_outputs(self, pending):
        import torch

        from rl18xx.agent.alphazero.generic_inference import GenericReply

        with self.lock, torch.no_grad():
            out = self.model(_to_device(pending, self.device), value_only=True)
            win = torch.softmax(out["win_logits"].float(), dim=-1).cpu().numpy()
            score = out["score"].float().cpu().numpy()
        empty = np.zeros(0, dtype=np.float32)
        return GenericReply(0, empty, np.zeros(0, dtype=np.int64), empty, win, score)


class TitledSystem:
    """One title's networks for the analysis: the policy (priors, prices) at ``temperature``, the critic (None:
    policy only) and the search's settings (``generic_search.BOT_SEARCH`` and the spec's options)."""

    def __init__(
        self,
        title: str,
        policy_path,
        temperature: Optional[float] = None,
        search=None,
        device="cpu",
        verify_readouts: int = VERIFY_READOUTS,
    ):
        from rl18xx.agent.advisor.advisor import checkpoint_label, training_temperature
        from rl18xx.agent.alphazero import model_generic as mg
        from rl18xx.agent.alphazero.generic_inference import LocalGenericServer
        from rl18xx.agent.alphazero.generic_play import title_play

        self.title = str(title)
        self.policy_path = str(policy_path)
        self.device = device
        self.verify_readouts = int(verify_readouts)
        self.policy, meta = mg.load_checkpoint(self.policy_path, device)
        if self.title not in (meta.get("titles") or []):
            raise mg.CheckpointMismatch(f"{self.policy_path}: not trained on {self.title}")
        self.policy.eval()
        self.search = search
        overrides = dict(search.overrides) if search is not None else {}
        self.temperature = float(
            overrides.get("prior_temperature")
            or (temperature if temperature is not None else training_temperature(self.policy_path))
        )
        self.critic = None
        self.critic_path = None
        if search is not None and search.value:
            self.critic_path = str(search.value)
            self.critic, cmeta = mg.load_checkpoint(self.critic_path, device)
            if self.title not in (cmeta.get("titles") or []):
                raise mg.CheckpointMismatch(f"{self.critic_path}: not trained on {self.title}")
            self.critic.eval()
        self.play = title_play(self.title)
        self.policy_server = LocalGenericServer(self.policy, seed=0)
        self.trained_counts = _trained_counts(self.policy_path)
        policy_label = f"generic:{checkpoint_label(self.policy_path)}@{self.temperature:g}"
        value_label = f"generic:{checkpoint_label(self.critic_path)}#win" if self.critic_path else None
        self.labels = {
            "policy": policy_label,
            "value": value_label,
            "search_value": value_label,
            "auction_policy": policy_label,
            "auction_value": value_label,
        }
        self.search_label = None
        if self.critic is not None:
            opts = {k: v for k, v in overrides.items() if k not in ("num_readouts", "min_readouts")}
            self.search_label = json.dumps(opts, sort_keys=True, default=str)

    @property
    def policy_only(self) -> bool:
        return self.critic is None

    def search_config(self, num_players: int, readouts: int):
        """The tree's settings: the spec's (the bots'), the critic's win head, ``readouts`` readouts, priors at
        :attr:`temperature`."""
        from rl18xx.agent.alphazero.generic_search import SearchSpec

        overrides = {k: v for k, v in self.search.overrides.items() if k not in ("num_readouts", "min_readouts")}
        spec = SearchSpec(policy=self.policy_path, value=self.critic_path, value_head="win", overrides=overrides)
        return spec.config(
            num_players, num_readouts=int(readouts), min_readouts=int(readouts), prior_temperature=self.temperature
        )

    def evaluator(self, lock):
        from rl18xx.agent.alphazero.lockstep import GenericEvaluator

        return GenericEvaluator(
            _LockedClient(self.policy_server, lock),
            _ValueOnlyClient(self.critic, lock, self.device),
            "win",
            compress=False,
        )


def _trained_counts(policy_path) -> tuple:
    """The player counts a policy-gradient run played (its ``config.json``'s ``player_mix``), else ()."""
    config = Path(policy_path).parent.parent / "config.json"
    try:
        mix = json.loads(config.read_text()).get("player_mix") or {}
        return tuple(sorted(int(k) for k, v in mix.items() if float(v) > 0))
    except (OSError, ValueError, AttributeError):
        return ()


def _to_device(arrays: dict, device):
    from rl18xx.agent.alphazero import model_generic as mg

    return mg.to_device(arrays, device)


def seat_values(raw_games: list, arrays: dict, values: np.ndarray, base: int, n: int) -> np.ndarray:
    """``(B, n)`` per-seat values (seat order, the site's) of encoder-frame outputs (``win`` shares)."""
    out = np.zeros((len(raw_games), n), dtype=np.float64)
    for b, raw in enumerate(raw_games):
        rotation = int(arrays["meta"][b, 5])
        current = [int(p.id) for p in raw.players]
        for k in range(n):
            pid = current[(k + rotation) % n]
            out[b, pid - base - 1] = float(values[b, k])
    return out


def mover_seats(raw_games: list, arrays: dict, base: int) -> list:
    """The encoder's mover (seat 0 of the generic encoding: the player the search backs up) per position."""
    out = []
    for b, raw in enumerate(raw_games):
        players = list(raw.players)
        rotation = int(arrays["meta"][b, 5])
        out.append(int(players[rotation % len(players)].id) - base if players else None)
    return out


# ----------------------------------------------------------------- analyser
@dataclass
class _Candidate:
    k: int  # row in the position's legal list
    index: int
    price: Optional[int]
    probability: float
    played: bool = False
    top: bool = False
    engine_action: Optional[dict] = None
    error: Optional[str] = None
    value: Optional[float] = None
    child: object = None
    terminal: Optional[list] = None


@dataclass
class _Row:
    visit: TitledVisit
    state: object
    legal: object  # model_generic.LegalActions
    decision: bool
    seat: Optional[int]  # the player behind the played action's entity
    entity: Optional[str]
    entity_type: str
    active_seat: Optional[int] = None  # the encoder's mover
    row: Optional[int] = None  # the played move's row in ``legal``
    match: str = ""
    played_price: Optional[int] = None
    probs: Optional[np.ndarray] = None
    price_logp: dict = field(default_factory=dict)  # legal row -> (NUM_CELLS,) log-probabilities
    candidates: list = field(default_factory=list)
    win: Optional[list] = None
    screen_loss: Optional[float] = None
    search: Optional[dict] = None


class TitledAnalyser:
    """The analyses of one title (:class:`TitledSystem`) with an ``Advisor``'s locks (module docstring)."""

    def __init__(self, advisor, system: TitledSystem, value_cache_size: int = 50_000):
        from collections import OrderedDict

        self.advisor = advisor
        self.system = system
        self.title = system.title
        self._values: "OrderedDict" = OrderedDict()
        self._values_lock = threading.Lock()
        self._value_cache_size = value_cache_size
        self._cancelled = None
        from rl18xx.agent.advisor.titled import seat_base

        self._base = seat_base(self.title)  # engine player id of seat 0 (a constant of the title)

    @property
    def labels(self) -> dict:
        return dict(self.system.labels)

    def identity(self) -> list:
        """What a cached result depends on besides the game: version, title, models, search settings."""
        return [TITLED_ANALYSIS_VERSION, self.title, sorted(self.labels.items()), self.system.search_label]

    def site_game(self, game: dict) -> TitledSiteGame:
        return TitledSiteGame(game, trained_counts=self.system.trained_counts)

    # ------------------------------------------------------------ inference
    def _infer(self, fn, background: bool):
        if background:
            with self.advisor.background_turn():
                with self.advisor._lock:
                    return fn()
        with self.advisor._lock:
            return fn()

    def _critic_values(self, games: list, n: int, base: int) -> tuple:
        """``(per-seat win shares (B, n) normalised, mover seats)`` of engine games, by the critic."""
        import torch

        from rl18xx.agent.alphazero import model_generic as mg

        arrays = mg.build_inputs(games, dedupe_maps=True)
        with torch.no_grad():
            out = self.system.critic(_to_device(arrays, self.system.device), value_only=True)
            win = torch.softmax(out["win_logits"].float(), dim=1).cpu().numpy()
        values = seat_values(games, arrays, win, base, n)
        shares = np.stack([np.asarray(_normalised(v)) for v in values]) if len(values) else values
        return shares, mover_seats(games, arrays, base)

    def _display_wins(self, sg: TitledSiteGame, items: list, background: bool) -> list:
        """The critic's normalised shares of ``items`` (``(entry k, engine game)``), cached by position; None per
        item without a critic."""
        if self.system.policy_only:
            return [None] * len(items)
        label = self.labels["value"]
        out: list = [None] * len(items)
        todo = []
        with self._values_lock:
            for j, (k, _) in enumerate(items):
                hit = self._values.get((label, sg.position_key(k)))
                if hit is not None:
                    out[j] = hit
                else:
                    todo.append(j)
        for start in range(0, len(todo), VALUE_CHUNK):
            chunk = todo[start : start + VALUE_CHUNK]
            games = [items[j][1] for j in chunk]
            shares, _ = self._infer(lambda: self._critic_values(games, sg.num_players, sg.base), background)
            with self._values_lock:
                for j, v in zip(chunk, shares):
                    rounded = [round(float(x), 5) for x in v]
                    out[j] = rounded
                    key = (label, sg.position_key(items[j][0]))
                    self._values[key] = rounded
                    self._values.move_to_end(key)
                while len(self._values) > self._value_cache_size:
                    self._values.popitem(last=False)
        return out

    def _policy(self, rows: list) -> None:
        """The policy at every row (decisions): probabilities over the legal rows at the system's temperature,
        each priced row's cell log-probabilities, and the encoder's mover."""
        import torch

        from rl18xx.agent.alphazero import model_generic as mg
        from rl18xx.agent.alphazero.generic_pg import tempered_logp

        if not rows:
            return
        games = [r.state for r in rows]
        arrays = mg.build_inputs(games, [r.legal for r in rows], dedupe_maps=True)
        with torch.no_grad():
            out = self.system.policy(_to_device(arrays, self.system.device))
            logp = out["logp"].float().cpu().numpy()
            price_logp = out["price_logp"].float().cpu().numpy() if out.get("price_logp") is not None else None
        offsets = arrays["legal_offsets"]
        movers = mover_seats(games, arrays, self._base)
        for b, row in enumerate(rows):
            lp = np.asarray(logp[offsets[b] : offsets[b + 1]], dtype=np.float64)
            row.probs = np.exp(tempered_logp(lp, self.system.temperature))
            row.probs = row.probs / row.probs.sum() if row.probs.sum() > 0 else np.full(len(lp), 1.0 / len(lp))
            row.active_seat = movers[b]
        if price_logp is not None:
            positions = arrays["legal_pos"][arrays["price_rows"]]
            for j, flat in enumerate(arrays["price_rows"]):
                b = int(positions[j])
                rows[b].price_logp[int(flat - offsets[b])] = price_logp[j]

    # ------------------------------------------------------------ eval
    def evaluate(self, sg: TitledSiteGame) -> dict:
        walker = TitledWalker(sg)
        items = []
        for visit in walker.visits():
            if visit.state.finished:
                continue
            items.append((visit.k, visit.state))
        wins = self._display_wins(sg, items, background=False)
        positions = []
        for (k, _), win in zip(items, wins):
            entry = {"before_action_id": sg.before_action_id(k), "action_id": sg.action_id(k), "win": win}
            if sg.auto_index(k) is not None:
                entry["auto_index"] = sg.auto_index(k)
            positions.append(entry)
        if walker.stopped is None:
            end = sg.final_shares(walker.game)
            if end is None and not self.system.policy_only:
                end = self._display_wins(sg, [(len(sg.filtered), walker.game)], background=False)[0]
            positions.append({"before_action_id": sg.last_action_id, "action_id": None, "win": end})
        label_cursors(positions)
        return {
            "players": sg.players,
            "win": positions[-1]["win"] if positions else None,
            "positions": positions,
            "model": self.labels["value"],
            "title": self.title,
            "policy_only": self.system.policy_only,
            "untested_player_count": sg.untested,
            "engine_error": _stopped_dict(sg, walker.stopped),
        }

    # ------------------------------------------------------------ analysis
    def analyse(self, sg: TitledSiteGame, depth: str = "standard", progress=None, cancelled=None) -> dict:
        from rl18xx.agent.alphazero import generic_data as gd

        if depth not in DEPTHS:
            raise ValueError(f"depth must be one of {', '.join(DEPTHS)}")
        self._cancelled = cancelled
        started = time.time()
        stats = {"positions": 0, "decisions": 0, "screened": 0, "searched": 0, "child_searches": 0, "seconds": {}}
        clock = stats["seconds"]
        total = max(1, len(sg.filtered))
        positions: list = []
        walker = TitledWalker(sg)
        importer = gd.importer_for(self.title)
        batch: list = []

        def tick(name, t0):
            clock[name] = round(clock.get(name, 0.0) + time.time() - t0, 3)

        def flush():
            positions.extend(self._analyse_batch(sg, batch, depth, stats, tick, importer))
            batch.clear()
            if progress is not None and positions:
                progress(min(0.99, (positions[-1]["_k"] + 1) / total))

        t0 = time.time()
        for visit in walker.visits():
            self.advisor.wait_for_interactive()
            if visit.state.finished:
                continue
            batch.append(visit)
            if len(batch) >= BATCH:
                tick("replay", t0)
                flush()
                t0 = time.time()
        tick("replay", t0)
        if batch:
            flush()
        stopped = walker.stopped
        final = walker.game
        if stopped is None:
            end = sg.final_shares(final)
            if end is None and not self.system.policy_only:
                end = self._display_wins(sg, [(len(sg.filtered), final)], True)[0]
            positions.append(
                {
                    "_k": len(sg.filtered),
                    "before_action_id": sg.last_action_id,
                    "action_id": None,
                    "mover": None,
                    "round": round_label(final),
                    "forced": True,
                    "final": True,
                    "win": end,
                    "played": None,
                    "best": [],
                    "verdict": None,
                }
            )
        label_cursors(positions)
        for i, position in enumerate(positions):
            position.pop("_k", None)
            position["index"] = i
        stats["positions"] = len(positions)
        clock["total"] = round(time.time() - started, 2)
        warnings = []
        if sg.untested:
            counts = ", ".join(str(c) for c in sg.trained_counts)
            warnings.append(
                f"Untested: the {self.title} model was trained on {counts} players; this game has " f"{sg.num_players}."
            )
        if self.system.policy_only:
            warnings.append(
                f"Policy only: there is no {self.title} value network good enough for win estimates or "
                "verdicts, so the analysis shows the policy's moves and probabilities only."
            )
        if stopped is not None:
            warnings.append(
                f"The engine could not follow the game past site action {sg.action_id(stopped.index)} "
                f"({stopped.action_type}): the analysis stops there."
            )
        values = not self.system.policy_only
        result = {
            "version": TITLED_ANALYSIS_VERSION,
            "title": self.title,
            "policy_only": not values,
            "capabilities": {"values": values, "verdicts": values, "think": values},
            "game_id": sg.game_id,
            "depth": depth,
            "models": self.labels,
            "readouts": self.system.verify_readouts,
            "thresholds": {name: round(100 * t, 1) for t, name in VERDICTS},
            "players": sg.players,
            "finished": sg.status == "finished" or bool(final.finished),
            "untested_player_count": sg.untested,
            "engine_error": _stopped_dict(sg, stopped),
            "warnings": warnings,
            "positions": [_ordered(p) for p in positions],
            "summary": _summary(sg, positions),
            "stats": stats,
        }
        if not values:
            _policy_only_shape(result)
        return result

    def _check(self) -> None:
        if self._cancelled is not None and self._cancelled():
            raise Cancelled("cancelled")

    def _row(self, sg: TitledSiteGame, visit: TitledVisit, importer) -> _Row:
        raw = visit.state
        legal = importer.legal_actions(raw)
        decision = bool(self.system.play.is_decision(legal))
        seat, entity, kind = _entity_of(sg, raw, visit.action)
        row = _Row(visit, raw, legal, decision, seat, entity, kind)
        if len(legal):
            try:
                index, row.match = importer.match(raw, dict(visit.action), legal.indices)
            except Exception as e:  # noqa: BLE001 -- an action the matcher can't read: shown, not judged
                index, row.match = None, f"error: {type(e).__name__}"
            if index is not None:
                rows = [int(i) for i in legal.indices]
                if int(index) in rows:
                    row.row = rows.index(int(index))
                    if self.system.play.open_price(legal, row.row):
                        price = importer.price(dict(visit.action))
                        row.played_price = None if price is None else int(price)
                    else:
                        row.played_price = self.system.play.fixed_price(raw, legal, row.row)
        return row

    def _analyse_batch(self, sg, visits: list, depth: str, stats: dict, tick, importer) -> list:
        self._check()
        t0 = time.time()
        rows = []
        for visit in visits:
            self.advisor.wait_for_interactive()
            rows.append(self._row(sg, visit, importer))
        tick("index", t0)

        t0 = time.time()
        wins = self._display_wins(sg, [(r.visit.k, r.state) for r in rows], background=True)
        for row, win in zip(rows, wins):
            row.win = win
        tick("value", t0)

        t0 = time.time()
        decisions = [r for r in rows if r.decision]
        stats["decisions"] += len(decisions)
        for start in range(0, len(decisions), VALUE_CHUNK):
            chunk = decisions[start : start + VALUE_CHUNK]
            self._infer(lambda: self._policy(chunk), True)
        for row in rows:
            # An entity no player owns yet (1867's minor placing its home token right after its auction): the
            # player the engine has to move.
            if row.seat is None:
                row.seat = row.active_seat if row.active_seat is not None else _acting_seat(sg, row.state)
                if row.seat is not None and row.entity is None:
                    row.entity = sg.names.get(row.seat)
        tick("policy", t0)

        if not self.system.policy_only:
            t0 = time.time()
            for row in decisions:
                self.advisor.wait_for_interactive()
                self._candidates(row)
            tick("children", t0)
            t0 = time.time()
            pending = [(row, c) for row in decisions for c in row.candidates if c.child is not None]
            for start in range(0, len(pending), VALUE_CHUNK):
                chunk = pending[start : start + VALUE_CHUNK]
                shares, _ = self._infer(
                    lambda: self._critic_values([c.child for _, c in chunk], sg.num_players, sg.base), True
                )
                for (row, c), v in zip(chunk, shares):
                    c.value = float(v[row.seat - 1]) if row.seat else None
                    c.child = None
            for row in decisions:
                for c in row.candidates:
                    if c.terminal is not None and row.seat:
                        c.value = float(c.terminal[row.seat - 1])
            tick("child_values", t0)
        else:
            for row in decisions:
                self._candidates(row, children=False)

        verify = []
        for row in rows:
            judged = (
                not self.system.policy_only
                and row.decision
                and row.row is not None
                and row.seat is not None
                and row.seat == row.active_seat
            )
            if not judged:
                continue
            played = next((c for c in row.candidates if c.played), None)
            valued = [c.value for c in row.candidates if c.value is not None]
            if played is not None and played.value is not None and valued:
                row.screen_loss = max(0.0, max(valued) - played.value)
                stats["screened"] += 1
            easy = bool(
                row.probs is not None
                and row.row == int(np.argmax(row.probs))
                and float(np.max(row.probs)) >= EASY_PROBABILITY
                and not self.system.play.open_price(row.legal, row.row)
            )
            if (row.screen_loss is not None and row.screen_loss >= SCREEN_LOSS) or (depth == "deep" and not easy):
                verify.append(row)
        for start in range(0, len(verify), LOCKSTEP_TREES):
            group = verify[start : start + LOCKSTEP_TREES]
            self._check()
            t1 = time.time()
            try:
                self._verify_many(sg, group, stats)
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001 -- failed searches leave their positions unjudged
                LOGGER.warning(
                    "analysis %s (%s): the searches at entries %s failed: %s: %s",
                    sg.game_id,
                    self.title,
                    [r.visit.k for r in group],
                    type(e).__name__,
                    e,
                )
                for row in group:
                    row.search = None
            tick("search", t1)
            stats["searched"] += len(group)
        return [self._position(sg, row) for row in rows]

    # ------------------------------------------------------------ candidates
    def _top_price(self, row: _Row, k: int) -> Optional[int]:
        """The price head's choice for legal row ``k``: the middle price of its likeliest cell (the move's own
        price when it has none to choose)."""
        legal, play = row.legal, self.system.play
        if not play.open_price(legal, k):
            return play.fixed_price(row.state, legal, k)
        cells = legal.price_cells(k)
        nonempty = np.asarray(cells.nonempty, dtype=bool)
        logp = row.price_logp.get(k)
        if logp is None or not nonempty.any():
            return int(legal.price_range[k, 0])
        probs = np.where(nonempty, np.exp(np.asarray(logp, dtype=np.float64)), 0.0)
        cell = int(np.argmax(probs))
        count = int(cells.counts[cell])
        return int(cells.member(cell, count // 2))

    def _candidates(self, row: _Row, children: bool = True) -> None:
        order = [int(i) for i in np.argsort(-row.probs, kind="stable")[:TOP_CANDIDATES]]
        candidates = [
            _Candidate(k, int(row.legal.indices[k]), self._top_price(row, k), float(row.probs[k]), top=True)
            for k in order
        ]
        if row.row is not None:
            same = next((c for c in candidates if c.k == row.row and c.price == row.played_price), None)
            if same is not None:
                same.played = True
            else:
                candidates.append(
                    _Candidate(
                        row.row,
                        int(row.legal.indices[row.row]),
                        row.played_price,
                        float(row.probs[row.row]),
                        played=True,
                    )
                )
        for c in candidates:
            child = row.state.pickle_clone()
            before = len(child.raw_actions)
            try:
                self.system.play.apply(child, row.legal, c.k, c.price)
            except Exception as e:  # noqa: BLE001 -- e.g. a price the engine refuses
                c.error = f"{type(e).__name__}: {e}"
                continue
            logged = list(child.raw_actions)
            c.engine_action = dict(logged[before]) if len(logged) > before else None
            if not children:
                continue
            self._play_forced(child)
            if child.finished:
                r = child.result()
                c.terminal = _shares([float(r.get(self._base + s, 0.0)) for s in range(1, len(r) + 1)])
            else:
                c.child = child
        row.candidates = candidates

    def _play_forced(self, raw, limit: int = FORCED_CHAIN_LIMIT) -> None:
        """Play the forced moves after a move (one legal move, no open price), as the search collapses them."""
        play = self.system.play
        for _ in range(limit):
            if raw.finished:
                return
            legal = play.legal(raw)
            if len(legal) != 1 or play.is_decision(legal):
                return
            play.apply(raw, legal, 0, play.fixed_price(raw, legal, 0))

    # ------------------------------------------------------------ search
    def _search(self, raw, readouts: int, job=None):
        """A ``readouts`` search of ``raw``'s position: ``GenericSearchPlayer`` (None at a forced move). ``job``:
        its ``visits`` follow the root's visits."""
        from rl18xx.agent.alphazero.generic_search import GenericSearchPlayer
        from rl18xx.agent.alphazero.lockstep import LockstepSearcher

        player = GenericSearchPlayer(self.system.search_config(len(raw.players), readouts))
        player.reset(raw.pickle_clone())
        search = player.start_search(readouts=int(readouts), key="main")
        if search is None:
            return None
        searcher = LockstepSearcher({"main": self.system.evaluator(self.advisor._lock)})
        while not search.done:
            searcher.round([search])
            if job is not None:
                job.visits = float(player.tree.n_at_root())
        return player

    def _search_price(self, player, row_legal, raw, index: int) -> Optional[int]:
        rows = [int(i) for i in row_legal.indices]
        if index not in rows:
            return None
        k = rows.index(index)
        if not self.system.play.open_price(row_legal, k):
            return self.system.play.fixed_price(raw, row_legal, k)
        by_price = player.tree.price_grandchildren_at_root().get(index) or {}
        if by_price:
            return int(max(by_price, key=lambda p: (by_price[p], p)))
        return int(row_legal.price_range[k, 0])

    def _run_lockstep(self, searches: list) -> None:
        """Run ``searches`` (``TreeSearch`` es of one game) to completion in lockstep: each round sends every tree's
        leaves in one request per network. A round at a time under the search lock (``Advisor.background_turn``), so
        an interactive search waits at most one round."""
        from rl18xx.agent.alphazero.lockstep import LockstepSearcher

        searcher = LockstepSearcher({"main": self.system.evaluator(self.advisor._lock)})
        pending = [s for s in searches if s is not None and not s.done]
        while pending:
            self._check()
            with self.advisor.background_turn():
                searcher.round(pending)
            pending = [s for s in pending if not s.done]

    def _start(self, raw, readouts: int) -> tuple:
        """``(GenericSearchPlayer, TreeSearch or None)`` of a ``readouts`` search from ``raw``."""
        from rl18xx.agent.alphazero.generic_search import GenericSearchPlayer

        player = GenericSearchPlayer(self.system.search_config(len(raw.players), readouts))
        player.reset(raw.pickle_clone())
        return player, player.start_search(readouts=int(readouts), key="main")

    def _verify_many(self, sg, rows: list, stats: dict) -> None:
        """The verifying searches of ``rows`` (``row.search``: the played move against the search's most visited
        move, as the 1830 analysis's ``_verify``), run in lockstep; then, in lockstep too, the searches of the played
        moves' children where the root search hardly visited the played move or chose another price."""
        import math

        readouts = self.system.verify_readouts
        started = [self._start(row.state, readouts) for row in rows]
        self._run_lockstep([search for _, search in started])
        pending = []  # (row, root stats) waiting for a child search
        for row, (player, search) in zip(rows, started):
            row.search = None
            if search is None:
                continue
            tree = player.tree
            st = tree.root_target_stats()
            legal = [int(i) for i in st["legal"]]
            n = np.asarray(st["child_n"], dtype=np.float64)
            q = np.asarray(st["child_q"], dtype=np.float64)
            var = np.asarray(st["child_q_var"], dtype=np.float64)
            if not legal or n.sum() <= 0:
                continue
            b = int(np.argmax(n))
            root = {
                "readouts": int(tree.n_at_root()),
                "best_index": legal[b],
                "best_price": self._search_price(player, row.legal, row.state, legal[b]),
                "best_q": float(q[b]),
                "played_q": None,
                "played_n": 0.0,
                "se": None,
                "child_readouts": 0,
            }
            played_index = int(row.legal.indices[row.row])
            open_price = self.system.play.open_price(row.legal, row.row)
            if played_index in legal:
                j = legal.index(played_index)
                root["played_n"] = float(n[j])
                if played_index == root["best_index"] and (not open_price or row.played_price == root["best_price"]):
                    root["played_q"], root["se"] = root["best_q"], 0.0
                elif not open_price and n[j] >= max(8.0, 0.1 * readouts) and not math.isnan(q[j]):
                    root["played_q"] = float(q[j])
                    root["se"] = float(math.sqrt(var[j] / max(1.0, n[j]) + var[b] / max(1.0, n[b])))
            if root["played_q"] is None:
                root["child_readouts"] = max(1, readouts // 2)
                pending.append((row, root))
            else:
                row.search = self._search_dict(sg, row, root)
        # The played moves' children.
        children = []
        for row, root in pending:
            child = row.state.pickle_clone()
            self.system.play.apply(child, row.legal, row.row, row.played_price)
            self._play_forced(child)
            stats["child_searches"] += 1
            if child.finished:
                r = child.result()
                shares = _shares([float(r.get(self._base + s, 0.0)) for s in range(1, len(r) + 1)])
                root["played_q"] = float(shares[row.seat - 1])
                children.append((row, root, None, None, child))
            else:
                player, search = self._start(child, root["child_readouts"])
                children.append((row, root, player, search, child))
        self._run_lockstep([search for _, _, _, search, _ in children])
        for row, root, player, search, child in children:
            if root["played_q"] is None:
                if search is None:  # a forced position after all: the critic's value
                    shares, _ = self._infer(lambda: self._critic_values([child], len(child.players), self._base), True)
                    root["played_q"] = float(shares[0][row.seat - 1])
                else:
                    visits = float(player.tree.n_at_root())
                    if visits <= 0:
                        continue
                    q = [float(x) for x in player.tree.root_q_vector()]
                    root["played_q"] = q[row.seat - 1] * (1.0 + visits) / visits
            row.search = self._search_dict(sg, row, root)

    def _search_dict(self, sg, row: _Row, root: dict) -> dict:
        best_index, best_price = root["best_index"], root["best_price"]
        ctx = TitledContext.from_game(row.state, self.title, sg.base, sg.names, row.legal.wires)
        rows = [int(i) for i in row.legal.indices]
        best_k = rows.index(best_index) if best_index in rows else None
        best_action = self._action_at(row.state, row.legal, best_k, best_price) if best_k is not None else None
        return {
            "readouts": root["readouts"],
            "played_q": _r(root["played_q"]),
            "best_q": _r(root["best_q"]),
            "loss": max(0.0, root["best_q"] - root["played_q"]),
            "loss_se": _r(root["se"]),
            "played_visits": int(root["played_n"]),
            "child_readouts": root["child_readouts"],
            "best": {
                "description": describe_titled(best_action, ctx, best_price) if best_action else f"move {best_index}",
                "action": sg.site_action(best_action) if best_action else None,
                "index": best_index,
                "price": best_price,
            },
        }

    def _action_at(self, raw, legal, k: int, price) -> Optional[dict]:
        probe = raw.pickle_clone()
        before = len(probe.raw_actions)
        try:
            self.system.play.apply(probe, legal, k, price)
        except Exception:  # noqa: BLE001
            return None
        logged = list(probe.raw_actions)
        return dict(logged[before]) if len(logged) > before else None

    # ------------------------------------------------------------ output
    def _position(self, sg, row: _Row) -> dict:
        raw = row.state
        k = row.visit.k
        action = row.visit.action
        ctx = TitledContext.from_game(raw, self.title, sg.base, sg.names, row.legal.wires)
        position = {
            "_k": k,
            "before_action_id": sg.before_action_id(k),
            "action_id": sg.action_id(k),
            "mover": {
                "seat": row.seat,
                "player_id": sg.players[row.seat - 1]["id"] if row.seat else None,
                "name": sg.names.get(row.seat) if row.seat else None,
                "entity": row.entity,
                "entity_type": row.entity_type,
            },
            "round": round_label(raw),
            "forced": not row.decision,
            "win": row.win,
            "type": action.get("type"),
            "num_legal": len(row.legal),
        }
        if sg.auto_index(k) is not None:
            position["auto_index"] = sg.auto_index(k)
            position["programmed"] = True
        played = {"description": None, "probability": None, "rank": None, "value": None}
        open_played = row.row is not None and self.system.play.open_price(row.legal, row.row)
        if row.row is not None:
            played["description"] = describe_titled(action, ctx, row.played_price if open_played else None)
            if row.decision and row.probs is not None:
                p = float(row.probs[row.row])
                played["probability"] = _r(p)
                played["rank"] = 1 + int(np.sum(row.probs > p + 1e-12))
                c = next((c for c in row.candidates if c.played), None)
                played["value"] = _r(c.value) if c is not None else None
                if open_played and row.played_price is not None:
                    played["price"] = int(row.played_price)
                    mine = next((c for c in row.candidates if c.top and c.k == row.row), None)
                    if mine is not None and mine.price is not None and int(mine.price) != int(row.played_price):
                        played["model_price"] = int(mine.price)
            else:
                played["probability"] = 1.0
                played["rank"] = 1
        else:
            text = describe_titled(action, ctx)
            why = (
                "a move across players, which the model doesn't play"
                if row.match == "policy"
                else ("not in the model's move list")
            )
            played["description"] = f"{text} ({why})"
        routes = _routes(row, self.system.play) if action.get("type") == "run_routes" else None
        if routes is not None:
            position["routes"] = routes
            money = currency(self.title)
            played["description"] = f"Run trains for {money}{routes['revenue']}"
            if routes["best_revenue"] > routes["revenue"]:
                played["description"] += f" (the engine's routes earn {money}{routes['best_revenue']})"
        position["played"] = played
        best = []
        for c in row.candidates:
            if not c.top and not c.played:
                continue
            open_price = self.system.play.open_price(row.legal, c.k)
            wire = c.engine_action or dict(row.legal.wires[c.k])
            entry = {
                "description": describe_titled(wire, ctx, c.price),
                "probability": _r(c.probability),
                "value": _r(c.value),
                "action": sg.site_action(c.engine_action) if c.engine_action else None,
                "index": c.index,
            }
            if c.price is not None and open_price:
                entry["price"] = int(c.price)
            if c.played:
                entry["played"] = True
            if not c.top:
                entry["top"] = False
            best.append(entry)
        position["best"] = best
        if row.screen_loss is not None:
            position["screen_loss"] = _pp(row.screen_loss)
        verdict = None
        if row.search is not None:
            search = dict(row.search)
            loss = search.pop("loss")
            search["loss"] = _pp(loss)
            position["search"] = search
            name = verdict_class(loss)
            if name is not None:
                verdict = {
                    "class": name,
                    "loss": _pp(loss),
                    "search": {
                        "readouts": search["readouts"],
                        "played_q": search["played_q"],
                        "best_q": search["best_q"],
                        "best": {"description": search["best"]["description"], "action": search["best"]["action"]},
                    },
                }
        position["verdict"] = verdict
        return position

    # ------------------------------------------------------------ think longer
    def think(self, sg: TitledSiteGame, action_id: int, readouts: int, job) -> dict:
        """A ``readouts`` search at the position the analysis shows at site action ``action_id`` (0: the start)
        (``analysis_jobs`` refuses a policy-only title's think)."""
        from rl18xx.agent.alphazero import generic_data as gd

        started = time.time()
        stop = sg.entries_through(int(action_id))
        walker = TitledWalker(sg)
        raw = walker.position_before(stop)
        if walker.stopped is not None:
            raise ValueError(
                f"The engine could not follow the game at site action {sg.action_id(walker.stopped.index)}"
            )
        # (a game ended on the site with "end game", which the engine doesn't play, is over there too)
        if raw.finished or (walker.k >= len(sg.filtered) and sg.status == "finished"):
            raise ValueError("The game is over at this position: there is no move to search")
        importer = gd.importer_for(self.title)
        legal = importer.legal_actions(raw)
        if len(legal) == 0:
            raise ValueError("Nobody has a move at this position")
        ctx = TitledContext.from_game(raw, self.title, sg.base, sg.names, legal.wires)
        rows = [int(i) for i in legal.indices]
        probe = _Row(TitledVisit(stop, raw, {}), raw, legal, True, None, None, "")
        self._infer(lambda: self._policy([probe]), False)
        seat = probe.active_seat
        moves = []
        out = {
            "readouts": 0,
            "win": None,
            "moves": moves,
            "system": "main",
            "action_id": int(action_id),
            "mover": None,
            "round": round_label(raw),
            "models": self.labels,
            "title": self.title,
        }
        if seat is not None and 1 <= seat <= sg.num_players:
            out["mover"] = {"seat": seat, "player_id": sg.players[seat - 1]["id"], "name": sg.names.get(seat)}
        player = self._search(raw, readouts, job=job)
        if player is None:  # one move, no price to choose
            action = self._action_at(raw, legal, 0, self.system.play.fixed_price(raw, legal, 0)) or dict(legal.wires[0])
            moves.append(
                {
                    "description": describe_titled(action, ctx),
                    "visits": 0,
                    "share": 1.0,
                    "q": None,
                    "action": sg.site_action(action),
                    "index": rows[0],
                }
            )
            shares, _ = self._infer(lambda: self._critic_values([raw], sg.num_players, sg.base), False)
            out["win"] = [round(float(x), 5) for x in shares[0]]
            out["seconds"] = round(time.time() - started, 2)
            return out
        tree = player.tree
        st = tree.root_target_stats()
        legal_t = [int(i) for i in st["legal"]]
        n = np.asarray(st["child_n"], dtype=np.float64)
        q = np.asarray(st["child_q"], dtype=np.float64)
        total = float(n.sum()) or 1.0
        for j in np.argsort(-n, kind="stable")[:THINK_MOVES]:
            j = int(j)
            if n[j] <= 0:
                break
            index = legal_t[j]
            if index not in rows:
                continue
            k = rows.index(index)
            price = self._search_price(player, legal, raw, index)
            action = self._action_at(raw, legal, k, price) or dict(legal.wires[k])
            entry = {
                "description": describe_titled(action, ctx, price),
                "visits": int(n[j]),
                "share": _r(n[j] / total),
                "q": _r(q[j]),
                "action": sg.site_action(action),
                "index": index,
            }
            if price is not None and self.system.play.open_price(legal, k):
                entry["price"] = int(price)
            moves.append(entry)
        q_root = [float(x) for x in tree.root_q_vector()][: sg.num_players]
        out["readouts"] = int(tree.n_at_root())
        out["win"] = [round(x, 5) for x in _normalised(q_root)]
        out["seconds"] = round(time.time() - started, 2)
        return out


# ----------------------------------------------------------------- helpers
def _entity_of(sg: TitledSiteGame, raw, action: dict) -> tuple:
    """``(seat of the player behind the action's entity, entity label, entity type)``."""
    kind = str(action.get("entity_type") or "")
    entity = action.get("entity")
    if kind == "player":
        seat = sg.seat_of(entity)
        return seat, (sg.names.get(seat) if seat else str(entity)), "player"
    owner = ""
    try:
        if kind == "corporation":
            owner = str(raw.corporation_by_id(str(entity)).owner_id_str or "")
        elif kind == "company":
            owner = str(raw.company_by_id(str(entity)).owner or "")
            if owner.startswith(("corp:", "corporation:")):
                owner = str(raw.corporation_by_id(owner.partition(":")[2]).owner_id_str or "")
    except Exception:  # noqa: BLE001 -- no such entity
        owner = ""
    who, _, ident = owner.partition(":")
    seat = sg.seat_of(ident) if who == "player" else None
    return seat, str(entity), kind


def _acting_seat(sg: TitledSiteGame, raw) -> Optional[int]:
    """The seat of the player the engine has to move (``titled.TitledGame.acting`` / ``acting_seat``)."""
    try:
        if sg.title != "1867":
            player = raw.g1822_acting_player()
            return None if player is None else sg.seat_of(player)
        offers = raw.g1867_step_offers()
        if not offers:
            return None
        entity = str(offers[0][1])
        if entity.isdigit():
            return sg.seat_of(entity)
        if entity.startswith("company:"):
            owner = str(raw.company_by_id(entity[len("company:") :]).owner or "")
        else:
            owner = str(raw.corporation_by_id(entity).owner_id_str or "")
        kind, _, ident = owner.partition(":")
        return sg.seat_of(ident) if kind == "player" else None
    except Exception:  # noqa: BLE001
        return None


def _routes(row: _Row, play) -> Optional[dict]:
    """The revenue of the routes run (the recorded action's) and of the engine's own routes (its one run move)."""
    recorded = row.visit.action.get("routes") or []
    if not recorded or any(not isinstance(r, dict) or r.get("revenue") is None for r in recorded):
        return None
    revenue = sum(int(r["revenue"]) for r in recorded)
    best = revenue
    wires = getattr(row.legal, "wires", None) or []
    for wire in wires:
        if wire.get("type") == "run_routes" and wire.get("routes"):
            best = sum(int(r.get("revenue") or 0) for r in wire["routes"])
            break
    return {"revenue": revenue, "best_revenue": best}


def _policy_only_shape(result: dict) -> None:
    """A policy-only result as the site's Contract C "Policy-only results" reads it: no ``win``, ``value`` or
    ``verdict`` keys, no ``summary`` or ``readouts``."""
    for key in ("summary", "readouts", "thresholds"):
        result.pop(key, None)
    for position in result["positions"]:
        if not position.get("final"):
            position.pop("win", None)
        position.pop("verdict", None)
        if isinstance(position.get("played"), dict):
            position["played"].pop("value", None)
        for entry in position.get("best") or []:
            entry.pop("value", None)


def _stopped_dict(sg, stopped: Optional[EngineStopped]) -> Optional[dict]:
    if stopped is None:
        return None
    return {"action_id": sg.action_id(stopped.index), "type": stopped.action_type, "message": str(stopped)[:300]}


__all__ = [
    "TITLED_ANALYSIS_VERSION",
    "TitledAnalyser",
    "TitledSiteGame",
    "TitledSystem",
    "ruby_filtered_with_sources",
]
