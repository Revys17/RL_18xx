"""Whole-game analysis of a site game: the model's view of every position, and verdicts on the moves played.

The local 18xx site (18xx.revys, "rl18xx-next") shows lichess-style analysis of finished games: an eval
graph, the moves the model would have played, and inaccuracies / mistakes / blunders. The site owns the
access rules, the job queue and storage; this module computes (``analysis_jobs`` runs it in the advisor
process, ``app`` serves it as ``/api/analysis*``). Design: the analysis research report
(``docs/advisor_analysis.md``).

**Positions and the site's action ids.** The importer (``pretraining.filter_actions``) drops undone
actions, messages and ``program_*`` actions, flattens each action's ``auto_actions`` into entries of
their own and renumbers everything 1..n. :class:`SiteGame` keeps each filtered entry's source: the
site action id and, for a flattened programmed action, its index in that action's ``auto_actions``.
The site shows ``?action=N`` as the game after every kept action with id <= N (Ruby's
``process_to_action``), so a position is identified by the site id it comes *after*:

- the position before entry ``k`` (a site action ``S``) is the game after the latest kept site action
  before ``S`` (``before_action_id``; 0 at the start), and ``action_id`` = ``S``;
- the position before a programmed action ``j`` of ``S`` is in the middle of ``S``: ``before_action_id``
  = ``action_id`` = ``S`` and ``auto_index`` = ``j``. The site has no URL for it: at ``?action=S`` it
  shows the position after all of ``S``'s programmed actions;
- the last position (``action_id`` None) is the game after the last kept action.

So the position the site shows at cursor N is the **last** position with ``before_action_id <= N``,
and the moves that led to it are the positions with ``action_id == N``.

**What is computed per position** (``Analyser.analyse``):

- ``win``: every seat's chance to win from the display value net (``--value``, value_v2), normalised;
  the final position uses the result (winners share 1).
- At a decision (more than one legal move, or an open price; never at a forced move): the play
  system's policy (``--play-policy``, ``--play-auction-policy`` in the private auction: the policy the
  search uses for priors, at its training temperature) gives the played move's probability and rank
  and the top 3 moves. Each of the top 3 and the played move is valued one move deep (the *screen*):
  applied to a copy of the position, the forced moves after it played, valued by the play system's
  value net (``--play-value``; ``--play-auction-value`` in the auction). A move with an open price is
  valued at the price head's choice, the played move at its played price.
- The screen's loss (the best candidate's value for the mover minus the played move's) only selects
  positions to verify: where it is at least ``SCREEN_LOSS`` (4 pp; ``deep``: every decision the policy
  isn't sure of), a ``VERIFY_READOUTS``-readout search with the play system of the position's phase
  compares the played move with the search's most visited move (the played move's own child is
  searched with half the readouts when the root search hardly visited it, or when its price differs).
  Only that search's loss becomes a verdict: inaccuracy / mistake / blunder at 4 / 8 / 15 pp.

The analysis streams the game in batches (``BATCH`` positions): it never holds more than a batch of
positions. It yields to interactive searches: every model call and search waits for them under the
search lock (``Advisor.background_turn``), and its CPU work outside the lock (each replayed entry,
each position's encoding, each decision's child positions) waits for them too
(``Advisor.wait_for_interactive``), so a running "think longer" has the cores to itself. Batched evaluations send each distinct hex map once
(``AlphaZeroTransformerModel.run_packed`` with ``map_index``): positions of one batch mostly share
their map (a stock round never changes it), and a candidate move that isn't a tile lay or token keeps
its position's map.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import numpy as np
import torch

from rl18xx.agent.advisor.advisor import (
    SearchJob,
    _normalised,
    describe_index,
    is_decision,
    price_options,
    search_system,
)
from rl18xx.agent.advisor.autoplay import SWAPPED_PREPRINTED_CITIES, swap_city_refs, swap_city_refs_in_log
from rl18xx.agent.advisor.describe import DescribeContext
from rl18xx.agent.advisor.live_game import TRAINED_PLAYER_COUNT, UnsupportedGame, support_problem

LOGGER = logging.getLogger(__name__)

# Bump when the analysis changes what it computes: cached results are keyed by it.
# 2: value cache keys name the position (the last few shared one); positions labelled with the cursor that shows
#    them (``label_cursors``); think searches the position the analysis shows; played prices and routes.
ANALYSIS_VERSION = 2
DEPTHS = ("standard", "deep")
VERIFY_READOUTS = 200
# A played move whose screen loss reaches this is verified by a search (standard depth).
SCREEN_LOSS = 0.04
# Verdicts by the searched loss, in win-share points (4 / 8 / 15 pp).
VERDICTS = ((0.15, "blunder"), (0.08, "mistake"), (0.04, "inaccuracy"))
TOP_CANDIDATES = 3
# "Easy": the played move is the policy's top move and it has at least this probability. The deep
# analysis searches every decision but these.
EASY_PROBABILITY = 0.95
# Positions per batch (also bounds how long one step holds the search lock: ~0.1-0.3 s).
BATCH = 32
VALUE_CHUNK = 64
FORCED_CHAIN_LIMIT = 64
# Accuracy per decision: 100 * exp(-ACCURACY_K * loss in pp); a 15 pp blunder scores 40.
ACCURACY_K = math.log(100 / 40) / 15
THINK_READOUTS = (200, 3200)
THINK_MOVES = 10


class BadGame(ValueError):
    """A request body that isn't a site game (400)."""


class Cancelled(Exception):
    """The analysis was cancelled (the advisor is shutting down)."""


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_game_shape(game) -> None:
    """Raise :class:`BadGame` unless ``game`` looks like the site's ``GET /api/game/<id>`` JSON: players
    with an int or string id, actions with a string ``type`` and an int ``id`` (a message may have none),
    an undo's ``action_id`` an int, ``auto_actions`` a list of such actions."""
    if (
        not isinstance(game, dict)
        or game.get("id") is None
        or not isinstance(game.get("players"), list)
        or not isinstance(game.get("actions"), list)
        or not all(isinstance(p, dict) for p in game["players"])
    ):
        raise BadGame("Expected a game as the site's GET /api/game/<id> returns it")
    for p in game["players"]:
        if p.get("id") is not None and not (_is_int(p["id"]) or isinstance(p["id"], str)):
            raise BadGame("Expected each player's id to be an integer or a string")
    for i, action in enumerate(game["actions"]):
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise BadGame(f"Expected the action at index {i} to be an object with a string type")
        if not _is_int(action.get("id")) and not (action.get("id") is None and action["type"] == "message"):
            raise BadGame(f"Expected the action at index {i} ({action['type'][:40]}) to have an integer id")
        if action["type"] == "undo" and action.get("action_id") is not None and not _is_int(action["action_id"]):
            raise BadGame(f"Expected the undo at action {action['id']} to have an integer action_id")
        autos = action.get("auto_actions")
        if autos is not None and (
            not isinstance(autos, list)
            or not all(isinstance(a, dict) and isinstance(a.get("type"), str) for a in autos)
        ):
            raise BadGame(f"Expected action {action.get('id')}'s auto_actions to be a list of actions")


class EngineStopped(Exception):
    """The engine rejected filtered entry ``index`` (the replay stops there)."""

    def __init__(self, index: int, action: dict, error: Exception):
        super().__init__(f"{type(error).__name__}: {error}")
        self.index = index
        self.action_type = (action or {}).get("type")
        self.error = error


# ----------------------------------------------------------------- site actions
def ruby_kept_ids(actions: list) -> list:
    """The ids of the site's actions Ruby keeps (``Game::Base.filtered_actions``: undone actions dropped,
    redo restoring them), messages excluded, in order: the ids ``?action=N`` processes."""
    kept: list = [None] * len(actions)
    active_undos: list = []
    for index, action in enumerate(actions):
        kind = action.get("type")
        if kind == "undo":
            target = action.get("action_id")
            if target is not None:
                # Ruby: the index after the target action (ids increase along the list).
                target = int(target)
                undo_to = next((i for i in range(index) if int(actions[i].get("id") or 0) > target), index)
            else:
                undo_to = next(
                    (i for i in range(index - 1, -1, -1) if kept[i] is not None and kept[i].get("type") != "message"),
                    0,
                )
            undone = []
            for i in range(undo_to, index):
                if kept[i] is not None and kept[i].get("type") != "message":
                    undone.append((kept[i], i))
                    kept[i] = None
            active_undos.append(undone)
        elif kind == "redo":
            if active_undos:
                for action_, i in active_undos.pop():
                    kept[i] = action_
        elif kind == "message":
            kept[index] = action
        else:
            active_undos.clear()
            kept[index] = action
    return [a["id"] for a in kept if a is not None and a.get("type") != "message"]


def filter_with_sources(actions: list) -> tuple:
    """``(pretraining.filter_actions(actions), sources)``: the importer's filtered list and, per entry,
    ``(site action id, index in its auto_actions or None)``. The filter itself is the importer's (each
    action tagged before and untagged after), so the list is exactly the one it replays."""
    from rl18xx.agent.alphazero.pretraining import filter_actions

    tagged = copy.deepcopy(actions)
    for action in tagged:
        action["__site"] = (action.get("id"), None)
        for j, auto in enumerate(action.get("auto_actions") or []):
            if isinstance(auto, dict):
                auto["__site"] = (action.get("id"), j)
    filtered = filter_actions(tagged)
    sources = []
    for entry in filtered:
        site = entry.pop("__site", None)
        sources.append((int(site[0]), site[1]) if site and site[0] is not None else (None, None))
    return filtered, sources


def _action_key(action: dict) -> str:
    return json.dumps(action, sort_keys=True, separators=(",", ":"), default=str)


def game_digest(game: dict, *extra) -> str:
    """A digest of what an analysis of ``game`` depends on: its id, players, optional rules and actions
    (plus ``extra``)."""
    players = [[p.get("id"), p.get("name")] for p in game.get("players") or [] if isinstance(p, dict)]
    rules = sorted(str(r) for r in ((game.get("settings") or {}).get("optional_rules") or []))
    h = hashlib.sha256()
    h.update(_action_key([str(game.get("id")), players, rules, list(extra)]).encode())
    for action in game.get("actions") or []:
        h.update(b"\n")
        h.update(_action_key(action).encode())
    return h.hexdigest()


class SiteGame:
    """A site game (``GET /api/game/<id>``'s JSON) prepared for the engines: players by seat, the
    importer's filtered actions (cities in our engines' numbering) and each entry's site action id."""

    def __init__(self, game: dict):
        from rl18xx.agent.alphazero.pretraining import engine_optional_rules

        check_game_shape(game)
        problem = support_problem(game)
        if problem:
            raise UnsupportedGame(problem)
        if game.get("status") == "archived":
            raise UnsupportedGame("The game is archived: the site no longer has its moves.")
        self.game = game
        self.game_id = game["id"]
        self.status = game.get("status")
        self.players = [
            {"seat": i + 1, "id": p.get("id"), "name": str(p.get("name") or f"Player {i + 1}")}
            for i, p in enumerate(game["players"])
        ]
        self.num_players = len(self.players)
        self.mapping = {p["id"]: p["seat"] for p in self.players}
        self.names = {p["seat"]: p["name"] for p in self.players}
        self.optional_rules = list(engine_optional_rules(game))
        try:
            filtered, self.sources = filter_with_sources(game["actions"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise BadGame(f"The game's actions can't be read: {type(e).__name__}: {e}") from None
        self.filtered = swap_city_refs_in_log(filtered)
        self.kept_ids = ruby_kept_ids(game["actions"])
        # Entry index of the first tile lay on each hex whose cities the engines number differently.
        self._first_lay = {}
        for k, action in enumerate(filtered):
            hx = action.get("hex") if action.get("type") == "lay_tile" else None
            if hx in SWAPPED_PREPRINTED_CITIES and hx not in self._first_lay:
                self._first_lay[hx] = k
        # Rolling digests of the filtered prefixes (positions' cache keys): digests[k] is before entry k.
        self.digests = [
            hashlib.sha1(_action_key([str(self.game_id), self.optional_rules, self.num_players]).encode()).digest()
        ]
        for action in self.filtered:
            self.digests.append(hashlib.sha1(self.digests[-1] + _action_key(action).encode()).digest())

    @property
    def untested(self) -> bool:
        return self.num_players != TRAINED_PLAYER_COUNT

    def position_key(self, k: int) -> tuple:
        """A cache key of the position before entry ``k`` (``k == len(filtered)``: the end): the importer
        decides how to play an entry looking two entries ahead (``LOOKAHEAD``), so the key covers entries
        ``0..k+2``. At the tip of a game in progress it changes as the next actions arrive. It also names
        ``k``: near the end of the list the window is cut short, and the last positions would otherwise
        share the digest of the whole list (and one cached value)."""
        from rl18xx.agent.advisor.live_game import LOOKAHEAD

        return (self.digests[min(len(self.filtered), k + 1 + LOOKAHEAD)], k)

    # ------------------------------------------------------------ site ids
    def _kept_before(self, site_id: int) -> int:
        """The latest kept site action id before ``site_id`` (0: none)."""
        import bisect

        i = bisect.bisect_left(self.kept_ids, site_id)
        return int(self.kept_ids[i - 1]) if i > 0 else 0

    def before_action_id(self, k: int) -> int:
        """The site action id the position before filtered entry ``k`` comes after."""
        site_id, auto = self.sources[k]
        if site_id is None:
            return self.before_action_id(k - 1) if k > 0 else 0
        if auto is not None:
            return int(site_id)
        return self._kept_before(int(site_id))

    def action_id(self, k: int) -> Optional[int]:
        return self.sources[k][0]

    def auto_index(self, k: int) -> Optional[int]:
        return self.sources[k][1]

    @property
    def last_action_id(self) -> int:
        """The site id the final position comes after: the last kept action (0: none)."""
        return int(self.kept_ids[-1]) if self.kept_ids else 0

    def entries_through(self, action_id: int) -> int:
        """How many filtered entries the site's position after action ``action_id`` holds."""
        count = 0
        for site_id, _ in self.sources:
            if site_id is not None and site_id > action_id:
                break
            count += 1
        return count

    # ------------------------------------------------------------ engines
    def new_engine(self):
        from engine_rs import BaseGame as RustGame

        from rl18xx.rust_adapter import RustGameAdapter

        players = {i: f"Player {i}" for i in range(1, self.num_players + 1)}
        return RustGameAdapter(RustGame(players, optional_rules=list(self.optional_rules)))

    def site_action(self, engine_action: dict, k: int) -> dict:
        """An engine action played at the position before entry ``k`` in the site's format: players by
        site id, cities in Ruby's numbering, no id (the site numbers it)."""
        out = {key: v for key, v in engine_action.items() if key not in ("id", "created_at", "user")}
        if out.get("entity_type") == "player":
            try:
                out["entity"] = self.players[int(out["entity"]) - 1]["id"]
            except (TypeError, ValueError, IndexError):
                pass
        pending = [hx for hx in SWAPPED_PREPRINTED_CITIES if self._first_lay.get(hx, len(self.filtered)) >= k]
        return swap_city_refs(out, pending)

    def final_shares(self, game) -> Optional[list]:
        """Each seat's share of the win at the end: the site's result when it has one (a game ended on
        the site, e.g. with "end game", which the engines don't play), else the engine's when its game
        is over; None for a game in progress."""
        result = self.game.get("result")
        worth = None
        if self.status == "finished" and isinstance(result, dict) and result:
            try:
                by_key = {str(k): float(v) for k, v in result.items()}
            except (TypeError, ValueError):
                by_key = {}
            # The site keys its result by user id; older 18xx.games exports by player name.
            for key in ("id", "name"):
                worth = [by_key.get(str(p[key])) for p in self.players]
                if all(w is not None for w in worth):
                    break
            else:
                worth = None
        if worth is None and game is not None and game.finished:
            r = game.result()
            worth = [float(r[pid]) for pid in sorted(r)]
        if worth is None:
            return None
        best = max(worth)
        return _normalised([1.0 if w >= best - 1e-6 else 0.0 for w in worth])


# ----------------------------------------------------------------- replay
@dataclass
class Visit:
    """One applied filtered entry: the position before it and the action as the engine got it."""

    k: int
    state: object  # what ``capture`` made of the position (a clone by default), or None
    action: dict  # engine player ids, after any importer substitution
    applied: bool


class Walker:
    """Replays a :class:`SiteGame` with the human-game importer (as ``LiveGame`` follows a game, its
    lookahead seeing the whole list), visiting each entry's position before it is applied."""

    def __init__(self, site_game: SiteGame):
        self.site_game = site_game
        self.game = site_game.new_engine()
        self.stopped: Optional[EngineStopped] = None
        self._filtered = None

    def position_before(self, stop: int):
        """The position the analysis shows for entries from ``stop`` on: the game right before the first
        entry from ``stop`` on that our engine plays (after what the importer does ahead of it, such as a
        pass it inserts for a step the record skips). Entries it doesn't play (a pass the importer skips,
        one that changes nothing) are replayed past, as the analysis has no position for them. With no
        such entry, the game at the end. ``k`` is that entry (``len(filtered)`` at the end). Sets
        ``stopped`` on an engine error."""
        self.k = len(self.site_game.filtered)
        clone = lambda state: state.pickle_clone()  # noqa: E731
        for visit in self.visits(capture=clone, capture_from=stop):
            if visit.k >= stop and visit.applied:
                self.k = visit.k
                return visit.state
        return self.game

    def visits(
        self, stop: Optional[int] = None, capture: Optional[Callable] = None, capture_from: int = 0
    ) -> Iterator[Visit]:
        """Each entry's :class:`Visit` up to ``stop`` (exclusive), after the entry is applied. ``capture``
        (default: a clone) is called with the position before it, from entry ``capture_from`` on (before
        that the visit's state is None). Sets ``stopped`` (and returns) where the engine rejects an
        entry."""
        from rl18xx.agent.alphazero.pretraining import HumanActionRejected, replay_human_action

        capture = capture or (lambda state: state.pickle_clone())
        sg = self.site_game
        filtered = self._filtered = copy.deepcopy(sg.filtered)  # the importer edits entries in place
        stop = len(filtered) if stop is None else min(int(stop), len(filtered))
        game = self.game
        for i in range(stop):
            captured: dict = {}

            def before_apply(state, action, i=i):
                captured["moves"] = state._game.move_number
                captured["state"] = capture(state) if i >= capture_from else None
                captured["action"] = copy.deepcopy(action)

            try:
                replay_human_action(
                    game, filtered, i, sg.mapping, use_rust=True, drop_rules=False, before_apply=before_apply
                )
            except HumanActionRejected as rejected:
                self.stopped = EngineStopped(i, rejected.action, rejected.error)
                return
            except Exception as e:  # the importer's own lookups (an unknown entity, ...)
                self.stopped = EngineStopped(i, filtered[i], e)
                return
            if "moves" in captured:
                applied = game._game.move_number > captured["moves"]
                yield Visit(i, captured["state"], captured["action"], applied)


def round_label(state) -> str:
    """The round as the site names it: "Auction", "Stock Round 3", "Operating Round 2.1"."""
    rs = state._game
    kind = rs.round.round_type
    if kind == "Stock":
        return f"Stock Round {rs.turn}"
    if kind == "Operating":
        return f"Operating Round {rs.turn}.{rs.round.round_num}"
    return str(kind)


def _entity_of(state, action: dict) -> tuple:
    """``(seat of the player behind the action's entity, entity name, entity type)``."""
    kind = action.get("entity_type")
    entity = action.get("entity")
    if kind == "player":
        try:
            return int(entity), None, "player"
        except (TypeError, ValueError):
            return None, None, "player"
    try:
        player = state.get(kind, entity).player()
        seat = getattr(player, "id", None)
    except Exception:
        seat = None
    return (int(seat) if seat is not None else None), str(entity), str(kind or "")


def acting_seat(state) -> Optional[int]:
    try:
        return int(state.active_players()[0].id)
    except Exception:
        return None


# ----------------------------------------------------------------- batched inference
@dataclass
class Encoded:
    game_state: np.ndarray  # (D,)
    node_features: np.ndarray  # (hexes, features)
    round_type: int
    rotation: int
    num_players: int
    map_key: bytes = b""


def encode(state) -> Encoded:
    """``_rust_encode``'s inputs, natively (``BaseGame.encode_canonical_py``)."""
    gs, nf, round_type, rotation, num_players = state._game.encode_canonical_py()
    nf = np.ascontiguousarray(nf, dtype=np.float32)
    return Encoded(
        np.asarray(gs, dtype=np.float32).reshape(-1),
        nf,
        int(round_type),
        int(rotation),
        int(num_players),
        hashlib.blake2b(nf.tobytes(), digest_size=16).digest(),
    )


def _packed_parts(encs: list) -> tuple:
    """``(parts for packed_inputs, order)``: one part per player count, each distinct map once;
    ``order[j]`` is the input row of output row ``j``."""
    groups: dict = {}
    for i, e in enumerate(encs):
        groups.setdefault(e.num_players, []).append(i)
    parts, order = [], []
    for num_players, rows in groups.items():
        maps: dict = {}
        node_features, map_index = [], []
        for i in rows:
            e = encs[i]
            if e.map_key not in maps:
                maps[e.map_key] = len(node_features)
                node_features.append(e.node_features)
            map_index.append(maps[e.map_key])
        game_states = np.stack([encs[i].game_state for i in rows]).astype(np.float32, copy=False)
        extras = np.asarray([[encs[i].round_type, 0, encs[i].rotation, num_players] for i in rows], dtype=np.int64)
        parts.append((game_states, np.stack(node_features), extras, np.asarray(map_index, dtype=np.int64)))
        order.extend(rows)
    return parts, order


def _tuples(encs: list) -> list:
    return [
        (
            torch.from_numpy(e.game_state).unsqueeze(0),
            torch.from_numpy(e.node_features),
            None,
            None,
            e.round_type,
            0,
            e.rotation,
            e.num_players,
        )
        for e in encs
    ]


def run_values(model, encs: list) -> np.ndarray:
    """``(n, 6)`` per-seat win probabilities in absolute seat order (padding seats last)."""
    from rl18xx.agent.alphazero.mcts import unrotate_value

    if not encs:
        return np.zeros((0, 6), dtype=np.float32)
    with torch.no_grad():
        if hasattr(model, "run_packed") and hasattr(model, "packed_inputs"):
            parts, order = _packed_parts(encs)
            raw = model.run_packed(model.packed_inputs(parts), head="win").float().cpu().numpy()
            values = np.empty_like(raw)
            values[np.asarray(order)] = raw
        else:
            values = model.run_values_encoded(_tuples(encs)).float().cpu().numpy()
    return np.stack([unrotate_value(v, e.rotation, e.num_players) for v, e in zip(values, encs)])


def run_policy(model, encs: list, legal: list) -> tuple:
    """``(probabilities (n, policy size), price logits (n, slots, cells) or None)``; probabilities
    are exact on each row's ``legal`` moves only."""
    if not encs:
        return np.zeros((0, 0), dtype=np.float32), None
    with torch.no_grad():
        if hasattr(model, "run_packed") and hasattr(model, "packed_inputs"):
            parts, order = _packed_parts(encs)
            legal_rows = [np.asarray(legal[i], dtype=np.int64) for i in order]
            probs, _, _ = model.run_packed(model.packed_inputs(parts), legal_rows)
            components = getattr(model, "last_price_components", None)
            probs = probs.float().cpu().numpy()
            inverse = np.empty(len(order), dtype=np.int64)
            inverse[np.asarray(order)] = np.arange(len(order))
            probs = probs[inverse]
            prices = None
            if components is not None and components.get("price_logits") is not None:
                prices = components["price_logits"].float().cpu().numpy()[inverse]
        else:
            probs, _, _ = model.run_many_encoded(_tuples(encs))
            components = getattr(model, "last_price_components", None)
            probs = probs.float().cpu().numpy()
            prices = None
            if components is not None and components.get("price_logits") is not None:
                prices = components["price_logits"].float().cpu().numpy()
    return probs, prices


def legal_priors(row: np.ndarray, legal: list, temperature: float) -> np.ndarray:
    """A policy row's probabilities over the legal moves at ``temperature`` (the search's priors)."""
    p = np.clip(np.asarray(row, dtype=np.float64)[legal], 0.0, None)
    if temperature != 1.0:
        p = p ** (1.0 / temperature)
    total = p.sum()
    return p / total if total > 0 else np.full(len(legal), 1.0 / max(1, len(legal)))


def verdict_class(loss: float) -> Optional[str]:
    for threshold, name in VERDICTS:
        if loss >= threshold - 1e-9:
            return name
    return None


def _pp(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(100.0 * float(x), 2)


def _r(x, digits: int = 4):
    if x is None:
        return None
    x = float(x)
    return None if math.isnan(x) else round(x, digits)


def _rank(probs, j: int) -> int:
    """Move ``j``'s place in the policy's order as ``best`` lists the top moves (``np.argsort(-probs,
    kind="stable")``: by probability, a tie by legal-move order), so a played move tied with moves above it
    (often all at 0) ranks below them, as it is listed."""
    probs = np.asarray(probs)
    p = probs[j]
    return 1 + int(np.sum(probs > p)) + int(np.sum(probs[:j] == p))


# ----------------------------------------------------------------- analyser
@dataclass
class _Candidate:
    index: int
    price: Optional[int]
    probability: float
    played: bool = False
    top: bool = False  # one of the model's top moves
    child: object = None
    engine_action: Optional[dict] = None
    error: Optional[str] = None
    value: Optional[float] = None  # the mover's share one move deep
    encoded: Optional[Encoded] = None
    terminal: Optional[list] = None  # the child's final shares when its game is over


@dataclass
class _Row:
    """One applied position of a batch while it is analysed."""

    visit: Visit
    state: object
    legal: list
    decision: bool
    seat: Optional[int]  # the mover
    entity: Optional[str]
    entity_type: str
    active_seat: Optional[int]
    system: str
    encoded: Optional[Encoded] = None
    index: Optional[int] = None  # the played move's policy index
    played_price: Optional[int] = None
    probs: Optional[np.ndarray] = None  # over ``legal``
    price_row: Optional[np.ndarray] = None
    candidates: list = field(default_factory=list)
    win: Optional[list] = None
    screen_loss: Optional[float] = None
    search: Optional[dict] = None


class Analyser:
    """The analyses of :mod:`analysis_jobs`, with an :class:`~rl18xx.agent.advisor.advisor.Advisor`'s
    models and search."""

    def __init__(self, advisor, value_cache_size: int = 50_000):
        from collections import OrderedDict
        import threading

        self.advisor = advisor
        self.models = advisor.models
        self._values: "OrderedDict" = OrderedDict()  # (value label, position digest) -> shares
        self._values_lock = threading.Lock()
        self._value_cache_size = value_cache_size

    # ------------------------------------------------------------ models
    @property
    def labels(self) -> dict:
        labels = self.models.labels
        return {
            "policy": labels.get("play_policy") or labels.get("policy"),
            "value": labels.get("value"),
            "search_value": labels.get("play_value") or labels.get("search_value"),
            "auction_policy": labels.get("play_auction_policy") or labels.get("auction_policy"),
            "auction_value": labels.get("play_auction_value") or labels.get("play_value"),
        }

    def _policy_model(self, system: str) -> tuple:
        m = self.models
        if system == "auction":
            return (m.play_auction_policy or m.auction_policy), m.play_auction_policy_temperature
        return (m.play_policy or m.policy), m.play_policy_temperature

    def _value_model(self, system: str):
        return self.models.search_network(play=system)[1]

    def _infer(self, fn, background: bool):
        """Run ``fn`` under the advisor's inference lock (models keep per-call state), as one
        background step when ``background``."""
        if background:
            with self.advisor.background_turn():
                with self.advisor._lock:
                    return fn()
        with self.advisor._lock:
            return fn()

    # ------------------------------------------------------------ values
    def _display_wins(self, site_game: SiteGame, items: list, background: bool) -> list:
        """value_v2's normalised shares of ``items`` (``(entry index k, encoded or state)``), cached by
        position."""
        label = self.models.labels.get("value")
        out: list = [None] * len(items)
        todo = []
        with self._values_lock:
            for j, (k, _) in enumerate(items):
                key = (label, site_game.position_key(k))
                hit = self._values.get(key)
                if hit is not None:
                    self._values.move_to_end(key)
                    out[j] = hit
                else:
                    todo.append(j)
        for start in range(0, len(todo), VALUE_CHUNK):
            chunk = todo[start : start + VALUE_CHUNK]
            encs = [items[j][1] if isinstance(items[j][1], Encoded) else encode(items[j][1]) for j in chunk]
            values = self._infer(lambda: run_values(self.models.value, encs), background)
            with self._values_lock:
                for j, e, v in zip(chunk, encs, values):
                    shares = [round(x, 5) for x in _normalised(v[: e.num_players])]
                    out[j] = shares
                    key = (label, site_game.position_key(items[j][0]))
                    self._values[key] = shares
                    self._values.move_to_end(key)
                while len(self._values) > self._value_cache_size:
                    self._values.popitem(last=False)
        return out

    # ------------------------------------------------------------ eval
    def evaluate(self, site_game: SiteGame) -> dict:
        """The display value net at every position (the cheap eval graph): ``players``, ``win`` (the
        last position's) and ``positions`` (``before_action_id``, ``action_id``, ``win``)."""
        walker = Walker(site_game)
        items, meta = [], []
        # Encoded as the position is visited (no copy of it is kept).
        for visit in walker.visits(capture=lambda state: None if state.finished else encode(state)):
            if not visit.applied or visit.state is None:
                continue
            items.append((visit.k, visit.state))
            meta.append(visit.k)
        stopped = walker.stopped
        final = walker.game
        wins = self._display_wins(site_game, items, background=False)
        positions = []
        for k, win in zip(meta, wins):
            entry = {
                "before_action_id": site_game.before_action_id(k),
                "action_id": site_game.action_id(k),
                "win": win,
            }
            if site_game.auto_index(k) is not None:
                entry["auto_index"] = site_game.auto_index(k)
            positions.append(entry)
        if stopped is None:
            end = site_game.final_shares(final)
            if end is None:
                end = self._display_wins(site_game, [(len(site_game.filtered), encode(final))], background=False)[0]
            positions.append({"before_action_id": site_game.last_action_id, "action_id": None, "win": end})
        label_cursors(positions)
        return {
            "players": site_game.players,
            "win": positions[-1]["win"] if positions else None,
            "positions": positions,
            "model": self.models.labels.get("value"),
            "untested_player_count": site_game.untested,
            "engine_error": _stopped_dict(site_game, stopped),
        }

    # ------------------------------------------------------------ analysis
    def analyse(
        self,
        site_game: SiteGame,
        depth: str = "standard",
        progress: Optional[Callable] = None,
        cancelled: Optional[Callable] = None,
    ) -> dict:
        """The whole-game analysis (Contract C's RESULT): see the module docstring. ``progress(f)`` gets
        the share done after each batch; ``cancelled()``, checked between steps, stops it
        (:class:`Cancelled`)."""
        if depth not in DEPTHS:
            raise ValueError(f"depth must be one of {', '.join(DEPTHS)}")
        self._cancelled = cancelled
        started = time.time()
        stats = {"positions": 0, "decisions": 0, "screened": 0, "searched": 0, "child_searches": 0, "seconds": {}}
        clock = stats["seconds"]
        total = max(1, len(site_game.filtered))
        positions: list = []
        walker = Walker(site_game)
        batch: list = []

        def tick(name, t0):
            clock[name] = round(clock.get(name, 0.0) + time.time() - t0, 3)

        def flush():
            positions.extend(self._analyse_batch(site_game, batch, depth, stats, tick))
            batch.clear()
            if progress is not None:
                done = positions[-1]["_k"] + 1 if positions else 0
                progress(min(0.99, done / total))

        t0 = time.time()
        for visit in walker.visits():
            # Each replay step yields to interactive searches (as every step below does).
            self.advisor.wait_for_interactive()
            if not visit.applied or visit.state.finished:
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
        final_state = walker.game
        if stopped is None:
            end = site_game.final_shares(final_state)
            if end is None:
                end = self._display_wins(site_game, [(len(site_game.filtered), encode(final_state))], True)[0]
            positions.append(
                {
                    "_k": len(site_game.filtered),
                    "before_action_id": site_game.last_action_id,
                    "action_id": None,
                    "mover": None,
                    "round": round_label(final_state),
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
        stats["seconds"]["total"] = round(time.time() - started, 2)
        warnings = []
        if site_game.untested:
            warnings.append(
                f"Untested: the model was trained on 4-player games; this one has {site_game.num_players} players."
            )
        if stopped is not None:
            warnings.append(
                f"The engine could not follow the game past site action {site_game.action_id(stopped.index)} "
                f"({stopped.action_type}): the analysis stops there."
            )
        return {
            "version": ANALYSIS_VERSION,
            "game_id": site_game.game_id,
            "depth": depth,
            "models": self.labels,
            "readouts": VERIFY_READOUTS,
            "thresholds": {name: round(100 * t, 1) for t, name in VERDICTS},
            "players": site_game.players,
            "finished": site_game.status == "finished" or bool(final_state.finished),
            "untested_player_count": site_game.untested,
            "engine_error": _stopped_dict(site_game, stopped),
            "warnings": warnings,
            "positions": [_ordered(p) for p in positions],
            "summary": _summary(site_game, positions),
            "stats": stats,
        }

    def _check(self) -> None:
        cancelled = getattr(self, "_cancelled", None)
        if cancelled is not None and cancelled():
            raise Cancelled("cancelled")

    def _analyse_batch(self, sg: SiteGame, visits: list, depth: str, stats: dict, tick) -> list:
        from rl18xx.agent.alphazero.action_mapper import ActionMapper
        from rl18xx.agent.alphazero.pretraining import AmbiguousActionMatch, _action_dict_to_factored_index

        self._check()
        t0 = time.time()
        mapper = ActionMapper()
        rows = []
        for visit in visits:
            self.advisor.wait_for_interactive()
            state = visit.state
            rs = state._game
            legal = [int(x) for x in rs.factored_legal_indices()]
            seat, entity, entity_type = _entity_of(state, visit.action)
            row = _Row(
                visit=visit,
                state=state,
                legal=legal,
                decision=is_decision(rs, legal),
                seat=seat,
                entity=entity,
                entity_type=entity_type,
                active_seat=acting_seat(state),
                system=search_system(state),
                encoded=encode(state),
            )
            if row.seat is None:
                row.seat = row.active_seat
            if row.entity is None and row.seat is not None:
                row.entity = sg.names.get(row.seat)
            if legal:
                try:
                    index = _action_dict_to_factored_index(visit.action, state, state.get_factored_choices(), mapper)
                except AmbiguousActionMatch:
                    index = None
                except Exception:  # an action the mapper can't read
                    index = None
                if index is not None and int(index) in legal:
                    row.index = int(index)
                    price_range = rs.price_range_for_index(row.index)
                    if price_range is not None:
                        lo, hi = int(price_range[0]), int(price_range[1])
                        played = visit.action.get("price")
                        row.played_price = lo if lo == hi or played is None else int(played)
            rows.append(row)
        tick("index", t0)

        t0 = time.time()
        wins = self._display_wins(sg, [(r.visit.k, r.encoded) for r in rows], background=True)
        for row, win in zip(rows, wins):
            row.win = win
        tick("value", t0)

        # The play system's policy at every decision, by system.
        t0 = time.time()
        decisions = [r for r in rows if r.decision]
        stats["decisions"] += len(decisions)
        for system in ("main", "auction"):
            group = [r for r in decisions if r.system == system]
            if not group:
                continue
            model, temperature = self._policy_model(system)
            probs, prices = self._infer(
                lambda: run_policy(model, [r.encoded for r in group], [r.legal for r in group]), True
            )
            for j, row in enumerate(group):
                row.probs = legal_priors(probs[j], row.legal, temperature)
                row.price_row = prices[j] if prices is not None else None
        tick("policy", t0)

        # Candidates: the top moves and the played move, one move deep.
        t0 = time.time()
        for row in decisions:
            self.advisor.wait_for_interactive()
            self._candidates(row)
        tick("children", t0)
        t0 = time.time()
        for system in ("main", "auction"):
            pending = [
                (row, c) for row in decisions if row.system == system for c in row.candidates if c.encoded is not None
            ]
            if not pending:
                continue
            model = self._value_model(system)
            for start in range(0, len(pending), VALUE_CHUNK):
                chunk = pending[start : start + VALUE_CHUNK]
                values = self._infer(lambda: run_values(model, [c.encoded for _, c in chunk]), True)
                for (row, c), v in zip(chunk, values):
                    shares = _normalised(v[: c.encoded.num_players])
                    c.value = float(shares[row.seat - 1]) if row.seat else None
                    c.encoded = None
        for row in decisions:
            for c in row.candidates:
                if c.terminal is not None and row.seat:
                    c.value = float(c.terminal[row.seat - 1])
                c.child = None
        tick("child_values", t0)

        # Screen, then verify.
        out = []
        for row in rows:
            judged = row.decision and row.index is not None and row.seat is not None and row.seat == row.active_seat
            if judged:
                played = next((c for c in row.candidates if c.played), None)
                valued = [c.value for c in row.candidates if c.value is not None]
                if played is not None and played.value is not None and valued:
                    row.screen_loss = max(0.0, max(valued) - played.value)
                    stats["screened"] += 1
                # Price choices are never easy: the policy picks the move, the price head its price.
                easy = bool(
                    row.probs is not None
                    and row.index == row.legal[int(np.argmax(row.probs))]
                    and float(np.max(row.probs)) >= EASY_PROBABILITY
                    and not _open_price(row.state._game, row.index)
                )
                verify = (row.screen_loss is not None and row.screen_loss >= SCREEN_LOSS) or (
                    depth == "deep" and not easy
                )
                if verify:
                    self._check()
                    t1 = time.time()
                    try:
                        row.search = self._verify(sg, row, stats)
                    except Exception as e:  # a search that fails leaves the position unjudged
                        LOGGER.warning(
                            "analysis %s: the search at entry %d failed: %s", sg.game_id, row.visit.k, type(e).__name__
                        )
                        row.search = None
                    tick("search", t1)
                    stats["searched"] += 1
            out.append(self._position(sg, row))
        return out

    def _candidates(self, row: _Row) -> None:
        state, rs = row.state, row.state._game
        order = [int(i) for i in np.argsort(-row.probs, kind="stable")[:TOP_CANDIDATES]]
        candidates = []
        for j in order:
            index = row.legal[j]
            price = None
            price_range = rs.price_range_for_index(index)
            if price_range is not None:
                option = price_options(rs, index, row.price_row)
                price = int(option["price"]) if option else int(price_range[0])
            candidates.append(_Candidate(index, price, float(row.probs[j]), top=True))
        if row.index is not None:
            same = next((c for c in candidates if c.index == row.index and c.price == row.played_price), None)
            if same is not None:
                same.played = True
            else:
                p = float(row.probs[row.legal.index(row.index)])
                candidates.append(_Candidate(row.index, row.played_price, p, played=True))
        before = len(state.raw_actions)
        for c in candidates:
            child = state.pickle_clone()
            try:
                child._game.apply_action_index(int(c.index), None if c.price is None else int(c.price))
            except Exception as e:  # e.g. a price the engine refuses
                c.error = f"{type(e).__name__}: {e}"
                continue
            logged = child.raw_actions
            c.engine_action = dict(logged[before]) if len(logged) > before else None
            _play_forced(child)
            if child.finished:
                result = child._game.result()
                worth = [float(result[pid]) for pid in sorted(result)]
                best = max(worth)
                c.terminal = _normalised([1.0 if w >= best - 1e-6 else 0.0 for w in worth])
            else:
                c.encoded = encode(child)
        row.candidates = candidates

    def _verify(self, sg: SiteGame, row: _Row, stats: dict) -> Optional[dict]:
        """The verifying search at ``row``'s position: the played move against the search's choice."""
        advisor = self.advisor
        state = row.state
        seat = row.seat
        readouts = VERIFY_READOUTS
        job = SearchJob("analysis", sg.game_id, None, readouts, kind="analysis")
        with advisor.background_turn():
            player = advisor._grow_tree(job, state.pickle_clone(), play=row.system)
        tree = player._rust_player
        st = tree.root_target_stats()
        legal = [int(i) for i in st["legal"]]
        n = np.asarray(st["child_n"], dtype=np.float64)
        q = np.asarray(st["child_q"], dtype=np.float64)
        var = np.asarray(st["child_q_var"], dtype=np.float64)
        if not legal or n.sum() <= 0:
            return None
        b = int(np.argmax(n))
        best_index = legal[b]
        best_price = self._search_price(tree, state, best_index)
        best_q = float(q[b])
        rs = state._game
        open_price = _open_price(rs, row.index)
        played_q, played_n, se, child_readouts = None, 0.0, None, 0
        if row.index in legal:
            j = legal.index(row.index)
            played_n = float(n[j])
            if row.index == best_index and (not open_price or row.played_price == best_price):
                played_q, se = best_q, 0.0
            elif not open_price and played_n >= max(8.0, 0.1 * readouts) and not math.isnan(q[j]):
                played_q = float(q[j])
                se = float(math.sqrt(var[j] / max(1.0, n[j]) + var[b] / max(1.0, n[b])))
        if played_q is None:
            child_readouts = max(1, readouts // 2)
            played_q = self._child_value(sg, state, row, child_readouts)
            stats["child_searches"] += 1
            if played_q is None:  # its search couldn't value it: leave the move unjudged
                return None
        loss = max(0.0, best_q - played_q)
        ctx = DescribeContext.from_game(state, sg.names)
        best_desc = _describe(state, best_index, best_price, ctx, _fixed_price(rs, best_index))
        return {
            "readouts": int(tree.n_at_root()),
            "played_q": _r(played_q),
            "best_q": _r(best_q),
            "loss": loss,
            "loss_se": _r(se),
            "played_visits": int(played_n),
            "child_readouts": child_readouts,
            "best": {
                "description": best_desc,
                "action": self._site_action_of(sg, state, row.visit.k, best_index, best_price),
                "index": best_index,
                "price": best_price,
            },
        }

    @staticmethod
    def _search_price(tree, state, index: int) -> Optional[int]:
        price_range = state._game.price_range_for_index(index)
        if price_range is None:
            return None
        lo, hi = int(price_range[0]), int(price_range[1])
        if lo == hi:
            return lo
        by_price = tree.price_grandchildren_at_root().get(index) or {}
        if by_price:
            return int(max(by_price, key=lambda p: (by_price[p], p)))
        return lo

    def _child_value(self, sg: SiteGame, state, row: _Row, readouts: int) -> Optional[float]:
        """The mover's share after the played move (its played price), by a search of its child."""
        child = state.pickle_clone()
        child._game.apply_action_index(int(row.index), None if row.played_price is None else int(row.played_price))
        _play_forced(child)
        seat = row.seat
        if child.finished:
            result = child._game.result()
            worth = [float(result[pid]) for pid in sorted(result)]
            best = max(worth)
            return float(_normalised([1.0 if w >= best - 1e-6 else 0.0 for w in worth])[seat - 1])
        job = SearchJob("analysis-child", sg.game_id, None, readouts, kind="analysis")
        with self.advisor.background_turn():
            player = self.advisor._grow_tree(job, child, play=row.system)
        tree = player._rust_player
        visits = float(tree.n_at_root())
        if visits <= 0:
            return None
        q = [float(x) for x in tree.root_q_vector()]
        return q[seat - 1] * (1.0 + visits) / visits

    def _site_action_of(self, sg: SiteGame, state, k: int, index: int, price) -> Optional[dict]:
        probe = state.pickle_clone()
        before = len(probe.raw_actions)
        try:
            probe._game.apply_action_index(int(index), None if price is None else int(price))
        except Exception:
            return None
        logged = probe.raw_actions
        return sg.site_action(dict(logged[before]), k) if len(logged) > before else None

    def _position(self, sg: SiteGame, row: _Row) -> dict:
        state, rs = row.state, row.state._game
        k = row.visit.k
        action = row.visit.action
        ctx = DescribeContext.from_game(state, sg.names)
        player_id = sg.players[row.seat - 1]["id"] if row.seat else None
        position = {
            "_k": k,
            "before_action_id": sg.before_action_id(k),
            "action_id": sg.action_id(k),
            "mover": {
                "seat": row.seat,
                "player_id": player_id,
                "name": sg.names.get(row.seat) if row.seat else None,
                "entity": row.entity,
                "entity_type": row.entity_type,
            },
            "round": round_label(state),
            "forced": not row.decision,
            "win": row.win,
            "type": action.get("type"),
            "num_legal": len(row.legal),
        }
        if sg.auto_index(k) is not None:
            position["auto_index"] = sg.auto_index(k)
            position["programmed"] = True
        # The played move.
        played = {"description": None, "probability": None, "rank": None, "value": None}
        if row.index is not None:
            price = row.played_price
            fixed = _fixed_price(rs, row.index)
            played["description"] = _describe(state, row.index, price, ctx, fixed)
            if row.decision and row.probs is not None:
                j = row.legal.index(row.index)
                played["probability"] = _r(float(row.probs[j]))
                played["rank"] = _rank(row.probs, j)
                c = next((c for c in row.candidates if c.played), None)
                played["value"] = _r(c.value) if c is not None else None
                if price is not None and not fixed:
                    played["price"] = int(price)
                    # The move is one of the model's top moves, at another price than the one played: the
                    # move is its choice, the price isn't ("its first choice" would be wrong).
                    mine = next((c for c in row.candidates if c.top and c.index == row.index), None)
                    if mine is not None and mine.price is not None and int(mine.price) != int(price):
                        played["model_price"] = int(mine.price)
            else:
                played["probability"] = 1.0
                played["rank"] = 1
        else:
            played["description"] = f"{action.get('type')} (not in the model's move list)"
        routes = self._routes(row) if action.get("type") == "run_routes" else None
        if routes is not None:
            # The routes run, not the engine's: its action space has one "run" move, its router's best.
            position["routes"] = routes
            played["description"] = f"Run trains for ${routes['revenue']}"
            if routes["best_revenue"] > routes["revenue"]:
                played["description"] += f" (the engine's routes earn ${routes['best_revenue']})"
        position["played"] = played
        # The model's top moves.
        # The model's top moves, then the move played when it isn't one of them (another price of one, or a
        # move further down its list): its prior and value too.
        best = []
        for c in row.candidates:
            if not c.top and not c.played:
                continue
            fixed = _fixed_price(rs, c.index)
            entry = {
                "description": _describe(state, c.index, c.price, ctx, fixed),
                "probability": _r(c.probability),
                "value": _r(c.value),
                "action": sg.site_action(c.engine_action, k) if c.engine_action else None,
                "index": c.index,
            }
            if c.price is not None and not fixed:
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

    @staticmethod
    def _routes(row: _Row) -> Optional[dict]:
        """The revenue of the routes run at ``row`` (the recorded action's) and of the engine's own routes
        there; None when the record has no revenues."""
        recorded = row.visit.action.get("routes") or []
        if not recorded or any(not isinstance(r, dict) or r.get("revenue") is None for r in recorded):
            return None
        revenue = sum(int(r["revenue"]) for r in recorded)
        best = revenue
        if row.legal:
            probe = row.state.pickle_clone()
            before = len(probe.raw_actions)
            try:
                probe._game.apply_action_index(int(row.legal[0]), None)
                logged = probe.raw_actions
                if len(logged) > before:
                    best = sum(int(r.get("revenue") or 0) for r in dict(logged[before]).get("routes") or [])
            except Exception:  # the engine's router failed here: nothing to compare
                pass
        return {"revenue": revenue, "best_revenue": best}

    # ------------------------------------------------------------ think longer
    def think(self, site_game: SiteGame, action_id: int, readouts: int, job) -> dict:
        """A ``readouts`` search at the position after site action ``action_id`` (0: the start) with
        the play system of its phase; ``job.visits`` follows its progress."""
        started = time.time()
        stop = site_game.entries_through(int(action_id))
        walker = Walker(site_game)
        state = walker.position_before(stop)
        stop = walker.k
        if walker.stopped is not None:
            raise ValueError(
                f"The engine could not follow the game at site action {site_game.action_id(walker.stopped.index)}"
            )
        if state.finished:
            raise ValueError("The game is over at this position: there is no move to search")
        system = search_system(state)
        seat = acting_seat(state)
        player = self.advisor._grow_tree(job, state, play=system)
        tree = player._rust_player
        st = tree.root_target_stats()
        legal = [int(i) for i in st["legal"]]
        n = np.asarray(st["child_n"], dtype=np.float64)
        q = np.asarray(st["child_q"], dtype=np.float64)
        total = float(n.sum()) or 1.0
        ctx = DescribeContext.from_game(state, site_game.names)
        moves = []
        k = stop
        for j in np.argsort(-n, kind="stable")[:THINK_MOVES]:
            j = int(j)
            if n[j] <= 0:
                break
            index = legal[j]
            price = self._search_price(tree, state, index)
            fixed = _fixed_price(state._game, index)
            entry = {
                "description": _describe(state, index, price, ctx, fixed),
                "visits": int(n[j]),
                "share": _r(n[j] / total),
                "q": _r(q[j]),
                "action": self._site_action_of(site_game, state, k, index, price),
                "index": index,
            }
            if price is not None and not fixed:
                entry["price"] = int(price)
            moves.append(entry)
        q_root = [float(x) for x in tree.root_q_vector()][: site_game.num_players]
        mover = None
        if seat is not None:
            mover = {"seat": seat, "player_id": site_game.players[seat - 1]["id"], "name": site_game.names.get(seat)}
        return {
            "readouts": int(tree.n_at_root()),
            "win": [round(x, 5) for x in _normalised(q_root)],
            "moves": moves,
            "system": system,
            "action_id": int(action_id),
            "mover": mover,
            "round": round_label(state),
            "models": self.labels,
            "seconds": round(time.time() - started, 2),
        }


# ----------------------------------------------------------------- helpers
def label_cursors(positions: list) -> None:
    """Labels each position (outside a programmed action) with the first site action whose cursor shows it:
    the action the position before it was played by (0 for the first).

    The site's cursor rule shows, at ``?action=N``, the last position with ``before_action_id <= N``. Every
    kept site action after the previous position's move and before this position's own is one our engine
    doesn't play: a pass the importer skips (after a dividend, a train or a private bought), ``program_*``,
    ``end_game``, a closing bankrupt. Labelled with the latest of those (the old rule), the cursor at the
    move just played showed the position before it, one move behind the board. Labelled from the previous
    position's move, every such cursor shows this position.

    Positions inside a programmed action (after its own move, or after an earlier one of its programmed
    moves) keep ``before_action_id == action_id`` and ``programmed``: no cursor shows them. The first
    programmed move of a ``program_*`` action, which has no move of its own in our engine, is the position
    the cursor before that action shows: it is labelled like any other, and isn't ``programmed``. The final
    position follows the last move."""
    previous = 0
    for position in positions:
        action_id = position.get("action_id")
        inside = position.get("auto_index") is not None and action_id is not None and int(action_id) == previous
        if inside:
            position["before_action_id"] = int(action_id)
        else:
            position["before_action_id"] = previous
            position.pop("programmed", None)
        if action_id is not None:
            previous = int(action_id)


def _play_forced(game, limit: int = FORCED_CHAIN_LIMIT) -> None:
    """Play the forced moves after a candidate move (one legal move, no open price), as the search
    collapses them when it builds a child."""
    for _ in range(limit):
        if game.finished:
            return
        rs = game._game
        legal = [int(x) for x in rs.factored_legal_indices()]
        if len(legal) != 1 or is_decision(rs, legal):
            return
        price_range = rs.price_range_for_index(legal[0])
        rs.apply_action_index(legal[0], None if price_range is None else int(price_range[0]))


def _fixed_price(rs, index: int) -> bool:
    """Whether move ``index`` has a price and only one (a set price, not a choice)."""
    price_range = rs.price_range_for_index(int(index))
    return price_range is not None and int(price_range[0]) == int(price_range[1])


def _open_price(rs, index: int) -> bool:
    price_range = rs.price_range_for_index(int(index))
    return price_range is not None and int(price_range[0]) != int(price_range[1])


def _describe(state, index: int, price, ctx, fixed: bool) -> str:
    try:
        return describe_index(state, index, price, ctx, fixed)["description"]
    except Exception:  # a price the decoder rejects: name the move without it
        try:
            return describe_index(state, index, None, ctx)["description"]
        except Exception as e:
            return f"move {index} ({type(e).__name__})"


def _stopped_dict(site_game: SiteGame, stopped: Optional[EngineStopped]) -> Optional[dict]:
    if stopped is None:
        return None
    return {
        "action_id": site_game.action_id(stopped.index),
        "type": stopped.action_type,
        "message": str(stopped)[:300],
    }


_POSITION_KEYS = (
    "index",
    "before_action_id",
    "action_id",
    "auto_index",
    "programmed",
    "mover",
    "round",
    "forced",
    "final",
    "win",
    "type",
    "num_legal",
    "played",
    "best",
    "screen_loss",
    "search",
    "verdict",
)


def _ordered(position: dict) -> dict:
    out = {key: position[key] for key in _POSITION_KEYS if key in position}
    out.update({k: v for k, v in position.items() if k not in out})
    return out


def _summary(site_game: SiteGame, positions: list) -> list:
    """Per seat: decisions judged, verdict counts, average loss (pp; the search's loss where searched,
    else the screen's), agreement with the policy's top move, and accuracy."""
    rows = []
    for player in site_game.players:
        seat = player["seat"]
        mine = [
            p
            for p in positions
            if not p.get("forced")
            and p.get("mover")
            and p["mover"].get("seat") == seat
            and p.get("played")
            and p["played"].get("rank") is not None
        ]
        counts = {"inaccuracy": 0, "mistake": 0, "blunder": 0}
        losses, agree = [], 0
        for p in mine:
            if p.get("verdict"):
                counts[p["verdict"]["class"]] += 1
            if p.get("search") is not None:
                losses.append(float(p["search"]["loss"] or 0.0))
            elif p.get("screen_loss") is not None:
                losses.append(float(p["screen_loss"]))
            else:
                losses.append(0.0)
            # The model's move at the model's price (a price decision is move + price).
            if p["played"].get("rank") == 1 and p["played"].get("model_price") is None:
                agree += 1
        n = len(mine)
        rows.append(
            {
                "seat": seat,
                "player_id": player["id"],
                "name": player["name"],
                "decisions": n,
                "inaccuracies": counts["inaccuracy"],
                "mistakes": counts["mistake"],
                "blunders": counts["blunder"],
                "avg_loss": round(float(np.mean(losses)), 2) if losses else 0.0,
                "agreement": round(agree / n, 3) if n else None,
                "accuracy": (
                    round(float(np.mean([100.0 * math.exp(-ACCURACY_K * x) for x in losses])), 1) if losses else None
                ),
            }
        )
    return rows
