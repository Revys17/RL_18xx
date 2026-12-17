"""1871's human-game importer for the title-generic supervised data (``docs/rl_model.md`` "1871: data, starts, caps
and the CPU dry run"; the layout ``1871-v1``: ``docs/rl_descriptors.md`` §11; the encoder version 5:
``docs/rl_encoder.md``).

1871 is "The Old Prince 1871" to the engine and in every record (``titles.TITLE_ALIASES``: its short name ``1871``
names its files); :data:`TITLE` is the engine name.

**Matching** (shared with ``scripts/g1871_completeness.py``, which imports it from here): a recorded human action
matches an indexed move (``rl_legal_moves_json``) on its type, its entity (a player, the Union Bank's -1, a
corporation's issue, a company's exchange: ``entity_type``), the Union Bank's ``purchase_for``, and the parameters that
change the outcome: the auction's offered company, a bid's company and its price on the row's range and grid; a par's
corporation and market cell; a share bundle's percent and its first certificate's corporation and holder (the record may
name another certificate of the same holder; Ruby's ``mainline_`` / ``shortline_`` share aliases resolved through the
snapshot); a split's corporation; the split's choices (a train by its key, the money on the row's range); a lay's hex,
tile by name and rotation; a station's city; a dividend's kind; a train by ``rl_g1871_train_key`` (holder, type, an
unrun 4+ apart: the index API keeps one train per key, ``rl::g1871::rl_moves``, the record may name another) and its
price; a company and its price on the range. ``run_routes`` matches the mover's one RunRoutes index by type and entity
(the route is the router check's business; the record replays the human's own routes). The layout is injective per
state, so exactly one matching move is exactly one layout index.

**Importer** (:class:`Importer1871`, ``generic_data``'s registry): raw 18xx.games exports
(``human_games/scrape_2026_10/The_Old_Prince_1871``) replayed as the corpus audits replay them
(``tests/title_replay_harness``): Ruby's filtered actions, recorded auto-actions processed right after their parent,
seats renumbered 1..N ("Player k") -- the players a Union Bank purchase names (``purchase_for`` / ``borrow_from``) too,
the Union Bank's own -1 kept --, the engine seed of ``settings.seed`` / the game id. **Rules: the code's** (the user,
2026-12-01: the engine's ``pdf_*`` options at their defaults, as the games were played): no optional rule, no import
rule. Scope: finished or archived games at 3-4 players under the base rules; other drops ``title``, ``status_<s>``,
``players_<n>``, ``optional_rules``, ``no_actions``; finished games only (``supervised_finished_only``: a record that
ends before the game does -- a manually ended game -- is dropped as ``unfinished_record_ends``, one the replay rejects
part-way -- the 6 records both engines refuse, upstream rules changes after the games -- as
``unfinished_replay_rejected``).

Every human decision (auto-actions and actions after the game's end are not decisions) is matched against the
**rules'** moves, as step 1's index completeness (``scripts/g1871_completeness.py``); the position's legal list is the
**title's cross-player policy**'s (``RESTRICTED``: what self-play and the evals are offered), so a human move the policy
excludes (a train from a corporation another player acts for, a private another player owns) is skipped as
``policy``. The policy only removes ``buy_train`` and ``buy_company`` moves (the Union Bank's purchases are its owner's
alone under both policies in the stock round, and the policy falls back to the rules' set when it would leave nothing),
so other types are matched on the policy's own list -- one generator run per decision -- and the rules' list is asked
for only for those two (``test_policy_list_matching_equals_rules_matching``). Misses: ``replay_only:out_of_turn`` (the
rules offer the human's entity nothing at that position), else ``unmatched``; several hits ``ambiguous`` (never
guessed).

**Who decides**: the encoder's seat 0 is ``BaseGame.rl_mover()`` -- the Union Bank's moves (a purchase or par for it,
its emergency sale) and the moves of a corporation it presides are its owner's (Ruby's ``acting_for_entity``;
``docs/rl_encoder.md`` "Version 5"); the record's per-decision ``meta`` and the value targets follow it.

**Known**: 4 emergency issues in the scrape (step 1's apply mismatches) sell other treasury certificates than the
index's move -- the generator's code-default issue bundles are cumulative over the whole treasury, the Shortline's
reserved certificates included, where Ruby's ``emergency_issuable_bundles`` takes buyable ones. They match their index
(same corporation, holder and percent) and are kept: the label is the right move; the record replays the human's own
certificates.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import numpy as np

from rl18xx.agent.alphazero.generic_data import TitleImporter, new_engine_game

#: The engine's name of 1871 (``titles.TITLE_ALIASES``: the short name ``1871``).
TITLE = "The Old Prince 1871"
#: Action types matched on type, entity and the Union Bank's ``purchase_for`` alone (``run_routes``: the mover's one
#: RunRoutes index).
TYPE_ONLY = ("pass", "bankrupt", "run_routes", "purchase_train")
#: The field of an action type's price (a priced row's), as ``rl_decode_index`` names it.
PRICE_KEY = {"bid": "price", "buy_train": "price", "buy_company": "price", "choose": "choice"}
#: Action types the cross-player policy (``GameTitle::generator_cross_player``: RESTRICTED) can exclude.
POLICY_TYPES = {"buy_train", "buy_company"}
#: Game statuses in scope: finished games and the site's archive of them.
STATUSES = ("finished", "archived")


# ---------------------------------------------------------------------------------------------------
# Matching (scripts/g1871_completeness.py imports these)
# ---------------------------------------------------------------------------------------------------


def tile_name(name) -> str:
    """A tile id without its instance number (``"8-3"`` -> ``"8"``)."""
    base, _, n = str(name).rpartition("-")
    return base if base and n.isdigit() else str(name)


def share_id(snap: dict, sid: str) -> str:
    """A record's share id with Ruby's ``mainline_`` / ``shortline_`` aliases resolved."""
    for alias in ("mainline", "shortline"):
        if sid.startswith(alias + "_"):
            return snap[alias] + sid[len(alias) :]
    return sid


def cert(snap: dict, sid: str):
    """(corporation, holder, president) of a certificate id, None if unknown."""
    sid = share_id(snap, sid)
    corp = sid.rpartition("_")[0]
    for s in (snap["corps"].get(corp) or {}).get("shares") or []:
        if s[0] == sid:
            return corp, s[2], s[3]
    return None


def in_range(row: dict, price) -> bool:
    """Whether ``price`` lies on the row's range and step grid."""
    try:
        p = int(price)
    except (TypeError, ValueError):
        return False
    lo, hi, step = row["range"]
    return lo <= p <= hi and (p - lo) % max(step, 1) == 0


def train_key(g, tid):
    """``rl_g1871_train_key`` of a train id (holder, type, an unrun 4+ apart), None for no train."""
    return g.rl_g1871_train_key(str(tid)) if tid is not None else None


def index_matches(g, snap: dict, row: dict, a: dict) -> bool:
    """Whether the recorded action ``a`` is the indexed move ``row`` (a ``rl_legal_moves_json`` entry) at the position
    ``snap`` (``g1871_snapshot``, parsed; read for share bundles and the split's corporation only -- see
    :func:`snapshot_for`)."""
    w = row["wire"]
    t = a["type"]
    if w["type"] != t or str(w["entity"]) != str(a["entity"]):
        return False
    if a.get("entity_type") and w.get("entity_type") and a["entity_type"] != w["entity_type"]:
        # (the Union Bank's own sale: the record's entity -1 is a "player", as the wire's)
        return False
    if a.get("purchase_for") != w.get("purchase_for"):
        return False
    if t in TYPE_ONLY:
        return True
    if t == "offer":
        return w.get("company") == a.get("company")
    if t == "bid":
        return w.get("company") == a.get("company") and in_range(row, a.get("price"))
    if t == "par":
        if w.get("corporation") != a.get("corporation"):
            return False
        ws, rs = str(w.get("share_price")), str(a.get("share_price"))
        return ws == rs or ws.partition(",")[0] == rs.partition(",")[0] and "," not in rs
    if t in ("buy_shares", "sell_shares"):
        if not w.get("shares") or not a.get("shares"):
            return False
        if w.get("percent") != a.get("percent"):
            return False
        mine = cert(snap, w["shares"][0])
        return mine is not None and mine[:2] == (cert(snap, a["shares"][0]) or (None, None))[:2]
    if t == "split":
        corp = a.get("corporation")
        corp = snap.get(corp, corp) if corp in ("mainline", "shortline") else corp
        return w.get("corporation") == corp
    if t == "choose":
        if row["range"]:
            return in_range(row, a.get("choice"))
        wc, ac = str(w.get("choice")), str(a.get("choice"))
        if wc == ac:
            return True
        # a split's train: by its key
        wk, ak = train_key(g, wc), train_key(g, ac)
        return wk is not None and wk == ak
    if t == "lay_tile":
        return (
            w.get("hex") == a.get("hex")
            and w.get("rotation") == a.get("rotation")
            and tile_name(w.get("tile")) == tile_name(a.get("tile"))
        )
    if t == "place_token":
        return w.get("city") == a.get("city")
    if t == "dividend":
        return w.get("kind") == a.get("kind")
    if t in ("buy_train", "discard_train"):
        wk, ak = train_key(g, w.get("train")), train_key(g, a.get("train"))
        if wk is None or wk != ak:
            return False
        if t == "discard_train":
            return True
        if row["range"]:
            return in_range(row, a.get("price"))
        return w.get("price") == a.get("price")
    if t == "buy_company":
        return w.get("company") == a.get("company") and in_range(row, a.get("price"))
    return False


def _needs_snapshot(action: dict) -> bool:
    return action["type"] in ("buy_shares", "sell_shares", "split")


def snapshot_for(g, action: dict) -> dict:
    """The parsed ``g1871_snapshot`` when matching ``action`` reads it (share bundles, the split's corporation), else
    ``{}``: the snapshot is the costly part of a decision's match."""
    return json.loads(g.g1871_snapshot()) if _needs_snapshot(action) else {}


def matching_indexed(g, human: dict, rows: list, snap: Optional[dict] = None) -> list:
    """The indexed moves (``rl_legal_moves_json`` rows) the human action matches: :func:`index_matches`, with
    ``run_routes`` matched to the mover's RunRoutes row by type and entity (step 1's index completeness)."""
    if human["type"] == "run_routes":
        ent = str(human.get("entity"))
        return [r for r in rows if r["wire"]["type"] == "run_routes" and str(r["wire"].get("entity")) == ent]
    if snap is None:
        snap = snapshot_for(g, human)
    return [r for r in rows if index_matches(g, snap, r, human)]


def action_price(action: dict) -> Optional[int]:
    """The price a human action chose on a priced block (a bid, another corporation's train, the Hunslet, the split's
    money); None for other types. Asked only at a priced row (``generic_data.convert_game``)."""
    key = PRICE_KEY.get(action["type"])
    if key is None or action.get(key) is None:
        return None
    try:
        return int(action[key])
    except (TypeError, ValueError):  # a split's train or branch choice: no price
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


def scope_reason(game: dict, allow_optional_rules: bool = False) -> Optional[str]:
    """Why a raw export is outside the importer's scope (None: in scope). Reasons are the drop keys of the
    conversion's stats: ``title``, ``status_<status>``, ``players_<n>``, ``optional_rules`` (the printed-rules
    ``pdf_*`` options; ``allow_optional_rules`` admits them), ``no_actions``."""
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
    action's description or None, the engine game)``. Seats are renumbered 1..N in the action's ``entity`` / ``user``
    and in a Union Bank purchase's ``purchase_for`` / ``borrow_from`` (the Union Bank's -1 stays). A rejected action
    stops the replay; the log holds every action before it (the engine logs each processed action once, as
    processed)."""
    from tests.title_replay_harness import _map_player_refs, game_seed, ruby_filtered_actions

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
        _map_player_refs(a, seat)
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


class Importer1871(TitleImporter):
    """1871 human games (raw 18xx.games exports) -> generic records (module docstring)."""

    title = TITLE

    def __init__(self, legal_policy: Optional[str] = None, allow_optional_rules: bool = False):
        #: The policy of the positions' legal lists (None: the title's cross-player policy).
        self.legal_policy = legal_policy
        #: Keep games with printed-rules options (``pdf_*``), each replayed under its own rules (a measurement; the
        #: pipeline trains the code's rules: ``convert-generic --allow-optional-rules``).
        self.allow_optional_rules = bool(allow_optional_rules)
        self._auto: List[bool] = []
        self._stopped: Optional[str] = None
        self._finished = False
        #: The current position's moves under ``legal_policy`` (``legal_actions`` -> ``match``).
        self._moves: Optional[list] = None

    def players(self, game: dict) -> Dict[int, str]:
        return seat_players(len(game.get("players") or []))

    def optional_rules(self, game: dict) -> List[str]:
        """The rules a game is replayed and recorded under: its export's (none in scope)."""
        rules = (game.get("settings") or {}).get("optional_rules") or []
        return [str(r) for r in dict.fromkeys(rules)]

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
            # the game's own rules combination ("base")
            "rules": rules_name(TITLE, own),
            "settings_optional_rules": list(own),
        }


def register() -> None:
    from rl18xx.agent.alphazero.generic_data import register_importer

    register_importer(TITLE, Importer1871)


__all__ = [
    "Importer1871",
    "POLICY_TYPES",
    "PRICE_KEY",
    "TITLE",
    "TYPE_ONLY",
    "action_price",
    "cert",
    "in_range",
    "index_matches",
    "matching_indexed",
    "register",
    "replay_export",
    "replay_only_reason",
    "scope_reason",
    "seat_players",
    "share_id",
    "snapshot_for",
    "tile_name",
    "train_key",
]
