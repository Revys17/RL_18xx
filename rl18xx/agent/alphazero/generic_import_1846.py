"""1846's human-game importer for the title-generic supervised data (``docs/rl_model.md`` "1846: data, starts,
caps and the CPU dry run"; the layout ``1846-v1``: ``docs/rl_descriptors.md`` §10).

**Matching** (shared with ``scripts/g1846_completeness.py``, which imports it from here): a recorded human action
matches a generated move on its type, its entity and the parameters that change the outcome (the draft's company; a
par's corporation and cell; a share bundle's corporation, holder and percent -- a corporation's issue or redemption
also its price --; a lay's hex, tile by name and rotation; a station's city; a dividend's kind; an assignment's
target; a train's type, holder and variant; a company), a ranged price (another corporation's train, a company) by
range membership. The index API keeps one train of each type of a discard or of another corporation's trains
(``rl::g1846::rl_moves``), so a record naming the other train of that type matches by type, and a record buying a
train without a variant buys it as the variant it is (Ruby's ``Train#variant=`` ignores nil). ``run_routes`` matches
the mover's one RunRoutes index by type and entity (the route is the router check's business; the record replays the
human's own routes). The layout is injective per state, so exactly one matching move is exactly one layout index.

**Importer** (:class:`Importer1846`, ``generic_data``'s registry): raw 18xx.games exports
(``human_games/scrape_2026_10/1846``) replayed as the corpus audits replay them (``tests/title_replay_harness``):
Ruby's filtered actions, recorded auto-actions processed right after their parent, seats renumbered 1..N ("Player
k"), the engine seed of ``settings.seed`` / the game id. **Ruby's issue timing**: the games were played on
18xx.games, where a corporation may issue or redeem shares at any point of its turn before Dividend; the engine's
default is the printed rule 6.2 (step A only), so every game is replayed and recorded under the engine's optional rule
``issue_until_dividends`` (``titles.TitleSpec.import_rules``) -- its late issues and redemptions are on offer where
they were played, and the token encoder flags the rule (``rule_issue_until_dividends``, ``issue_window_open``).
Self-play plays the printed default. Scope: finished or archived games at 3-5 players under the base rules
(``first_ed`` / ``second_ed_co`` games are dropped and counted as ``optional_rules``: the pipeline trains base 1846);
other drops ``title``, ``status_<s>``, ``players_<n>``, ``no_actions``; finished games only
(``supervised_finished_only``: a record that ends before the game does -- a manually ended game -- is dropped as
``unfinished_record_ends``, one the replay rejects part-way as ``unfinished_replay_rejected``).

Every human decision (auto-actions and actions after the game's end are not decisions) is matched against the
**rules'** moves, as step 1's index completeness (``scripts/g1846_completeness.py --index``); the position's legal
list is the **title's cross-player policy**'s (``RESTRICTED``: what self-play and the evals are offered), so a human
move the policy excludes (a train from another player's corporation, a private or a minor another player owns) is
skipped as ``policy``. The policy only removes ``buy_train`` and ``buy_company`` moves (and falls back to the rules'
set when it would leave nothing), so other types are matched on the policy's own list -- one generator run per
decision -- and the rules' list is asked for only for those two (``test_policy_list_matching_equals_rules_matching``).
Misses: ``replay_only:out_of_turn`` (the rules offer the human's entity nothing at that position), else
``unmatched``; several hits ``ambiguous`` (never guessed).

**Who decides**: the encoder's seat 0 is ``BaseGame.rl_mover()`` -- a receivership corporation's moves (its forced
run; a crowded one's DiscardTrain) are decided by the first non-bankrupt player in the current order
(``docs/rl_encoder.md`` "Version 4"); the record's per-decision ``meta`` and the value targets follow it.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from rl18xx.agent.alphazero.generic_data import TitleImporter, new_engine_game

TITLE = "1846"
#: Action types matched to the mover's RunRoutes index by type and entity alone.
TYPE_ONLY = {"run_routes"}
#: Action types the cross-player policy (``GameTitle::generator_cross_player``: RESTRICTED) can exclude.
POLICY_TYPES = {"buy_train", "buy_company"}
#: Game statuses in scope: finished games and the site's archive of them.
STATUSES = ("finished", "archived")


# ---------------------------------------------------------------------------------------------------
# Matching (scripts/g1846_completeness.py imports these)
# ---------------------------------------------------------------------------------------------------


def _owner_of(snap: dict, share_id: str) -> Optional[str]:
    corp = share_id.rpartition("_")[0]
    for sid, _pct, owner, _pres in snap["corps"].get(corp, {}).get("shares", []):
        if sid == share_id:
            return owner
    return None


def _pct_of(snap: dict, share_id: str) -> int:
    corp = share_id.rpartition("_")[0]
    return next((pct for sid, pct, _o, _p in snap["corps"].get(corp, {}).get("shares", []) if sid == share_id), 0)


def matches(snap: dict, move: dict, action: dict) -> bool:
    """Whether the recorded ``action`` is the generated ``move`` (``g1846_legal_moves_json`` / ``rl_legal_moves_json``
    entry) at the position ``snap`` (``g1846_snapshot``, parsed; read for share holders only). Trains by id: see
    :func:`index_matches` for the index level."""
    w = move["wire"]
    t = action["type"]
    if w["type"] != t or str(w["entity"]) != str(action["entity"]):
        return False
    if t == "bid":
        return w.get("company") == action.get("company")
    if t == "par":
        return w.get("corporation") == action.get("corporation") and str(w.get("share_price")) == str(
            action.get("share_price")
        )
    if t in ("buy_shares", "sell_shares"):
        if not w["shares"] or not action.get("shares"):
            return False
        # (Ruby: no percent = the certificates' sum; the hotseat fixtures' older records leave it out)
        pct = action.get("percent")
        if pct is None:
            pct = sum(_pct_of(snap, sid) for sid in action["shares"])
        if w.get("percent") != pct:
            return False
        if w.get("entity_type") in ("corporation", "minor") and w.get("share_price") != action.get("share_price"):
            return False
        wc, ac = w["shares"][0].rpartition("_")[0], action["shares"][0].rpartition("_")[0]
        return wc == ac and _owner_of(snap, w["shares"][0]) == _owner_of(snap, action["shares"][0])
    if t == "lay_tile":
        return (
            w.get("hex") == action.get("hex")
            and w.get("rotation") == action.get("rotation")
            and str(w.get("tile")).rpartition("-")[0] == str(action.get("tile")).rpartition("-")[0]
        )
    if t == "place_token":
        return w.get("city") == action.get("city")
    if t == "dividend":
        return w.get("kind") == action.get("kind")
    if t == "discard_train":
        return w.get("train") == action.get("train")
    if t == "assign":
        return w.get("target") == action.get("target")
    if t == "buy_train":
        if w.get("train") != action.get("train"):
            return False
        v = action.get("variant") or w["train"].rpartition("-")[0]
        if w.get("variant") != v:
            return False
        if move["range"]:
            lo, hi, _ = move["range"]
            return lo <= action.get("price", -1) <= hi
        return w.get("price") == action.get("price")
    if t == "buy_company":
        if w.get("company") != action.get("company"):
            return False
        lo, hi, _ = move["range"] or (w.get("price"), w.get("price"), 1)
        return lo <= action.get("price", -1) <= hi
    return True  # pass, bankrupt


def trains(g) -> dict:
    """train id -> (name, holder): a corporation's / minor's sym, "depot" or "pool"."""
    out = {}
    for c in g.corporations:
        for t in c.trains:
            out[t.id] = (t.name, c.sym)
    for t in g.depot.trains:
        out[t.id] = (t.name, "depot")
    for t in g.depot.discarded:
        out[t.id] = (t.name, "pool")
    return out


def index_matches(g, snap: dict, row: dict, action: dict) -> bool:
    """:func:`matches`, but trains by type: the index API keeps one train of each type of a discard or another
    corporation's train (``rl::g1846::rl_moves``; the record may name the other), and a record without a variant buys
    the train as the variant it is (Ruby's ``Train#variant=`` ignores nil: a 4/6 bought without one stays a 4/6)."""
    t = action["type"]
    if t not in ("buy_train", "discard_train"):
        return matches(snap, row, action)
    w = row["wire"]
    if w["type"] != t or str(w["entity"]) != str(action["entity"]):
        return False
    tr = trains(g)
    mine, theirs = tr.get(w.get("train")), tr.get(action.get("train"))
    if mine is None or theirs is None:
        return False
    if w.get("train") != action.get("train"):
        # another train: only one of a type a corporation holds (the depot's and the pool's are one per type)
        if mine != theirs or mine[1] in ("depot", "pool"):
            return False
    if t == "discard_train":
        return True
    if w.get("variant") != (action.get("variant") or theirs[0]):
        return False
    lo, hi, _ = row["range"] or (w.get("price"), w.get("price"), 1)
    return lo <= action.get("price", -1) <= hi


def _needs_snapshot(action: dict) -> bool:
    return action["type"] in ("buy_shares", "sell_shares")


def snapshot_for(g, action: dict) -> dict:
    """The parsed ``g1846_snapshot`` when matching ``action`` reads it (share bundles), else ``{}``: the snapshot is
    the costly part of a decision's match."""
    return json.loads(g.g1846_snapshot()) if _needs_snapshot(action) else {}


def matching_indexed(g, human: dict, rows: list, snap: Optional[dict] = None) -> list:
    """The indexed moves (``rl_legal_moves_json`` rows) the human action matches: :func:`index_matches`, with
    ``run_routes`` matched to the mover's RunRoutes row by type and entity (step 1's index completeness)."""
    if human["type"] in TYPE_ONLY:
        ent = str(human.get("entity"))
        return [r for r in rows if r["wire"]["type"] == human["type"] and str(r["wire"].get("entity")) == ent]
    if snap is None:
        snap = snapshot_for(g, human)
    return [r for r in rows if index_matches(g, snap, r, human)]


def action_price(action: dict) -> Optional[int]:
    """The price a human action chose on a priced block (another corporation's train, a company); None for other
    types (the draft's price is the state's: its block has no price)."""
    if action["type"] in ("buy_train", "buy_company"):
        price = action.get("price")
        return None if price is None else int(price)
    return None


def replay_only_reason(g, human: dict, rules_rows: list) -> Optional[str]:
    """A missed human action in a replay-only class, else None: ``out_of_turn`` when the rules offer the human's
    entity nothing at the position (Ruby accepts an action of an entity other than the step's)."""
    ent = str(human.get("entity"))
    if not any(str(r["wire"].get("entity")) == ent for r in rules_rows):
        return "out_of_turn"
    return None


# ---------------------------------------------------------------------------------------------------
# Scope and replay of a raw export
# ---------------------------------------------------------------------------------------------------


def import_rules() -> Tuple[str, ...]:
    """The engine rules every human game is replayed under on top of its own (``TitleSpec.import_rules``)."""
    from rl18xx.agent.alphazero.titles import title_spec

    return tuple(title_spec(TITLE).import_rules)


def scope_reason(game: dict, allow_optional_rules: bool = False) -> Optional[str]:
    """Why a raw export is outside the importer's scope (None: in scope). Reasons are the drop keys of the
    conversion's stats: ``title``, ``status_<status>``, ``players_<n>``, ``optional_rules`` (``first_ed`` /
    ``second_ed_co``; ``allow_optional_rules`` admits them), ``no_actions``."""
    from rl18xx.agent.alphazero.titles import title_spec

    if str(game.get("title")) != TITLE:
        return "title"
    status = game.get("status")
    if status not in STATUSES:
        return f"status_{status}"
    spec = title_spec(TITLE)
    n = len(game.get("players") or [])
    if not spec.min_players <= n <= spec.max_players:
        return f"players_{n}"
    rules = (game.get("settings") or {}).get("optional_rules") or ()
    if rules and not allow_optional_rules and not spec.rules_in_scope(rules):
        return "optional_rules"
    if not game.get("actions"):
        return "no_actions"
    return None


def seat_players(n: int) -> Dict[int, str]:
    return {i + 1: f"Player {i + 1}" for i in range(n)}


def replay_export(game: dict, optional_rules=()) -> Tuple[list, List[bool], Optional[str], object]:
    """Replay a raw 18xx.games export as ``tests/title_replay_harness.replay_game`` does, flattened, under
    ``optional_rules``: ``(engine action log, per logged action whether it was a recorded auto-action, the rejected
    action's description or None, the engine game)``. A rejected action stops the replay; the log holds every action
    before it (the engine logs each processed action once, as processed)."""
    from tests.title_replay_harness import game_seed, ruby_filtered_actions

    n = len(game["players"])
    seat = {p["id"]: i + 1 for i, p in enumerate(game["players"])}
    raw = new_engine_game(TITLE, seat_players(n), tuple(optional_rules), game_seed(game))
    actions = json.loads(json.dumps(game["actions"]))
    for a in actions:
        a["_fid"] = a.get("id")
        for au in a.get("auto_actions") or []:
            au["_fid"] = a.get("id")
    auto_flags: List[bool] = []
    stopped = None
    for a in ruby_filtered_actions(actions, mark_auto=True):
        fid = a.pop("_fid", None)
        auto = bool(a.pop("_auto", False))
        if a.get("entity_type") == "player":
            a["entity"] = a["user"] = seat.get(a["entity"], a["entity"])
        before = len(raw.raw_actions)
        try:
            raw.process_action(a)
        except BaseException as exc:  # noqa: BLE001 (pyo3 PanicException included)
            stopped = f"{a.get('type')} at file id {fid}: {str(exc)[:160]}"
            break
        logged = len(raw.raw_actions) - before
        if logged != 1:
            raise RuntimeError(f"file id {fid}: the engine logged {logged} actions for one")
        auto_flags.append(auto)
    return [dict(a) for a in raw.raw_actions], auto_flags, stopped, raw


# ---------------------------------------------------------------------------------------------------
# The importer
# ---------------------------------------------------------------------------------------------------


class Importer1846(TitleImporter):
    """1846 human games (raw 18xx.games exports) -> generic records (module docstring)."""

    title = TITLE

    def __init__(self, legal_policy: Optional[str] = None, allow_optional_rules: bool = False):
        #: The policy of the positions' legal lists (None: the title's cross-player policy).
        self.legal_policy = legal_policy
        #: Keep ``first_ed`` / ``second_ed_co`` games, each replayed under its own rules (a measurement; the pipeline
        #: trains base 1846: ``convert-generic --allow-optional-rules``).
        self.allow_optional_rules = bool(allow_optional_rules)
        self._auto: List[bool] = []
        self._stopped: Optional[str] = None
        self._finished = False
        #: The current position's moves under ``legal_policy`` (``legal_actions`` -> ``match``).
        self._moves: Optional[list] = None

    def players(self, game: dict) -> Dict[int, str]:
        return seat_players(len(game.get("players") or []))

    def optional_rules(self, game: dict) -> List[str]:
        """The rules a game is replayed and recorded under: its export's (canonical) plus the title's import rules
        (``issue_until_dividends``: Ruby's issue timing, which the humans played under)."""
        from rl18xx.agent.alphazero.titles import title_spec

        spec = title_spec(TITLE)
        rules = (game.get("settings") or {}).get("optional_rules") or []
        own = list(spec.canonical_rules(rules, strict=False)) if rules else []
        return own + [r for r in spec.import_rules if r not in own]

    def seed(self, game: dict) -> Optional[int]:
        from tests.title_replay_harness import game_seed

        return int(game_seed(game))

    def load(self, game: dict) -> Tuple[Optional[list], Optional[str]]:
        self._auto, self._stopped, self._finished, self._moves = [], None, False, None
        reason = scope_reason(game, self.allow_optional_rules)
        if reason is not None:
            return None, reason
        try:
            actions, auto, stopped, raw = replay_export(game, self.optional_rules(game))
        except ValueError as exc:  # the engine refuses an optional rule
            return None, f"unsupported_rules: {str(exc)[:120]}"
        if not actions:
            return None, "replay_rejected_at_start" if stopped else "no_actions"
        self._auto, self._stopped, self._finished = auto, stopped, bool(raw.finished)
        return actions, None

    def unfinished_reason(self, game: dict) -> Optional[str]:
        """The loaded log stops at a rejected action, or ends before the game's end; None when it reaches the end
        (``finished_only`` conversions)."""
        if self._stopped:
            return f"unfinished_replay_rejected: {self._stopped}"
        return None if self._finished else "unfinished_record_ends"

    def is_decision(self, state, pos: int, action: dict) -> Tuple[bool, str]:
        """Recorded auto-actions (programmed passes and buys) and actions after the game's end are not decisions."""
        if pos < len(self._auto) and self._auto[pos]:
            return False, "auto"
        if self.raw(state).finished:
            return False, "after_end"
        return True, ""

    def legal_actions(self, state):
        from rl18xx.agent.alphazero import model_generic as mg

        g = self.raw(state)
        self._moves = json.loads(g.rl_legal_moves_json(self.legal_policy))
        return mg.legal_actions(g, policy=self.legal_policy, moves=self._moves)

    def match(self, state, action: dict, legal_indices: np.ndarray) -> Tuple[Optional[int], str]:
        g = self.raw(state)
        moves = self._moves if self._moves is not None else json.loads(g.rl_legal_moves_json(self.legal_policy))
        if self.legal_policy != "rules" and action["type"] in POLICY_TYPES:
            moves = json.loads(g.rl_legal_moves_json("rules"))
        snap = snapshot_for(g, action)
        hits = matching_indexed(g, action, moves, snap)
        if not hits:
            if self.legal_policy != "rules" and action["type"] not in POLICY_TYPES:
                moves = json.loads(g.rl_legal_moves_json("rules"))  # (a miss is rare: the rules' entities)
            reason = replay_only_reason(g, action, moves)
            return None, f"replay_only:{reason}" if reason else "unmatched"
        if len(hits) > 1:
            return None, "ambiguous"
        index = int(hits[0]["index"])
        if index not in set(int(i) for i in legal_indices):
            return None, "policy"
        return index, "ok"

    def apply(self, state, action: dict) -> None:
        self._moves = None
        state.process_action(action)

    def price(self, action: dict) -> Optional[int]:
        return action_price(action)

    def record_extra(self, game: dict) -> dict:
        from rl18xx.agent.alphazero.titles import rules_name

        own = (game.get("settings") or {}).get("optional_rules") or []
        return {
            "stopped": self._stopped,
            # the game's own rules combination ("base"); the replay's engine rules are ``optional_rules``
            "rules": rules_name(TITLE, own),
            "import_rules": list(import_rules()),
            "settings_optional_rules": list(own),
        }


def register() -> None:
    from rl18xx.agent.alphazero.generic_data import register_importer

    register_importer(TITLE, Importer1846)


__all__ = [
    "Importer1846",
    "POLICY_TYPES",
    "TYPE_ONLY",
    "action_price",
    "import_rules",
    "index_matches",
    "matches",
    "matching_indexed",
    "register",
    "replay_export",
    "replay_only_reason",
    "scope_reason",
    "seat_players",
    "snapshot_for",
    "trains",
]
