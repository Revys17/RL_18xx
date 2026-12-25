"""Bot seats of titles other than 1830 (1867, 1822, 1822CA, 1822PNW, 1846 and 1871): follow the game in the Rust
engine, play a title-generic policy's own move or (``--title-search``) the move a search of that policy with a
title-generic critic chooses. Only the local site's connector plays them (``main.py advisor --bots --title-policy 1867=<checkpoint>[@T]
[--title-search 1867=<critic>[#head][@readouts][/c_puct][:options]]``, the same for ``1822=``); the advice, the
extension and 18xx.games stay 1830-only.

**1822** (:data:`TITLES`: 2-6 players): its four optional rules (1822+, No Removals, Single Stack, the multi-share
tax haven; ``titles.TitleSpec.optional_rules``, which its policy-gradient run plays) are followed as the site's
``settings.optional_rules`` gives them (canonical: a modifier without 1822+ is dropped, as Ruby ignores it), seats
are engine players 1001+ (the 1822 family's minors are "1".."30"), and who acts is ``g1822_acting_player`` (Ruby's
``active_players``) plus, on a corporation's turn, the corporation. Its generator already refuses the moves Ruby
raises on; where every way on is one of those (Ruby's dead ends, ``g1822_ruby_dead_end``) the bots stop and say so,
and a chosen train purchase from another player's corporation (the generator's fallback to Ruby's full move set
where the restricted one is empty) stops them too. **1822CA** (3-6 players, base rules: its own policy-gradient run's
counts; the engine plays 2-7, ERS / WRS are other titles the bots don't play) is followed and played the same way; a
site game carrying the engine's ``small_mail_one_per_train`` (``titles.TitleSpec.import_rules``: Ruby's small mail
contracts, which the site sets on games begun before the user's ruling of 2026-12-19; the default pays them as the
card is written) is followed and played under it: the engine pays the subsidy, the bot chooses nothing about it.
**1822PNW** (3-5 players, its run's counts and Ruby's range; base rules: ``starting_packet`` and ``remove_two_ls`` /
``remove_three_ls`` are refused) likewise, its mergers, regionals and coal companies among the generator's moves.

**1846** (3-5 players, base rules: its policy-gradient run, gpg1846, trained on the base game with the printed issue
timing, rules 6.2 -- the site's ``first_ed``, ``second_ed_co`` and ``issue_until_dividends`` are refused with the
reason, :data:`REFUSED_RULES`) seats players at 1..N (its ``TitleSpec``, the replay harness) and is played
policy-only (:data:`POLICY_ONLY_TITLES`: no ``--title-search``, no analysis). The blind draft is the generator's: the
policy's encoder hides the other players' picks, the bot posts its pick as the generator's wire (a ``bid`` naming the
company and price) and the bots' log says only that it chose. The engine reorders the players every Stock Round as
Ruby does (seats are engine ids, so nothing here depends on the order). Who acts is ``rl_mover``: Ruby's acting
player, a minor's owner on its turn (the site's view names the minor, MS / BIG4, an "other" entity); a corporation
in receivership has no president, and the site -- as Ruby -- offers its decision (a crowded one's discard) to every
player not bankrupt, the first to post deciding: the bots decide it for the RL rule's player (the first not bankrupt
in the current order, the policy's mover), post it as that seat, and leave it alone (:class:`NotTheBots`: no stop)
when that seat is a human's (:data:`SHARED_MOVE_TITLES`); its run is the site's automatic move. A train or private
bought from another player (the generator's fallback to Ruby's set where the restricted one is empty in an operating
round; the site's menus never offer one) stops the bots. Ruby's dead ends don't: the site plays 1846 on the Rust
engine by the printed rules, as the generator does (held-back moves only where nothing else is left); an empty move
list stops them with the reason.

**1871** ("The Old Prince 1871", :data:`G1871`; ``1871`` on the command line, ``titles.TITLE_ALIASES``; 3-4 players, the
code's rules: its printed-rules switches, ``pdf_*``, are refused) is played policy-only. Who acts is ``rl_mover``. The
**Union Bank** (Ruby's player -1, :data:`UNION_BANK`) is no seat: a corporation it presides is run by the Union Bank
company's owner, whom the site's view names in ``acting`` while its ``entity.player`` is -1, and that seat posts the
move; purchases for it carry ``purchase_for`` / ``borrow_from`` (player ids: the site's in the site's actions, seats in
the engine's), and its own emergency sales the entity -1. Track on the **Vernon River Bridge**'s hex (N18) needs the
permission of the company's owner, which 18xx.games takes on the player's word: the bots can't ask, so they never lay
there while another player owns the open company (:meth:`TitledPolicy._playable`). Trains and privates of other players
stop them as in 1846.

**Following** (:class:`TitledGame`): the site's action list is filtered as Ruby's ``Game.load`` processes it --
undo / redo, then each kept action followed by its recorded auto actions
(``tests.title_replay_harness.ruby_filtered_actions``, the 1867 importer's replay, ``generic_import_1867``) -- and
replayed into an ``engine_rs`` game of the title (seeded as Ruby seeds it: ``settings.seed``, else the game id's
digits), the site's players as seats 1..N in the site's order. Updates are incremental: an action list that extends
the last one replays only its new actions; anything else (an undo) replays the game from the start. An action the
engine refuses stops the replay there (``error``; the position is the one before it).

**Moves** (:class:`TitledPolicy`): the legal moves are the title's cross-player policy's
(``model_generic.legal_actions``: what the policy-gradient runs trained and were evaluated on), so where Ruby offers
a purchase or a merger across players the bot never takes it -- it passes or declines among its own moves. A
decision is the policy's move sampled from softmax(log p / T) (T: the run's ``learner_temperature`` unless given) and,
for an open price, a price from its price head's sampled cell -- exactly as the generic policy-gradient learner plays
(``generic_pg``, ``scripts/eval_generic.py``); a position with one move and no price to choose just plays it. Two
of Ruby HEAD's dead ends are avoided as the 1867 wire fuzzer avoids them (``scripts/g1867_fuzz.py``; they are moves
Ruby accepts but then cannot go on from): a MajorTrainless choice that leaves Ruby's operator stale
(``g1867_ruby_dead_end_choice``) is never sampled while another move exists, and an auction bid keeps $5 back once
every other player is below $5. The move goes to the site as the engine logged it, a player entity as the site's
user id. Where the site's engine (Ruby) and ours disagree about who acts, the bot stops and says so: Ruby is the
source of truth for rules, a disagreement is a rules difference to fix, not to paper over.

**Searched moves** (``--title-search``, :class:`TitledPolicy` ``search``; ``docs/rl_model.md`` "Searching 1867"): every
decision is searched by the Rust tree over the same legal moves (``generic_search``: the policy's priors at the run's
``learner_temperature`` unless the spec's ``ptemp`` says otherwise, its price cells, the critic's ``#score`` head by
default) with the 1830 bots' settings unless the spec overrides them (``generic_search.BOT_SEARCH``: mean Q, c_puct
0.05, 8 leaves per batch, each distinct leaf once; ``BOT_READOUTS`` readouts), in-process on the bots' CPU. The move
is the most visited one whose Ruby continuation is safe (the dead-end choice above is never played while another
move exists); an open price is the most visited price grandchild's, and an auction bid still keeps $5 back as above.
A position with one move and no price is played as is; one move with an open price is priced by the root's own
evaluation (no further search).
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np

from rl18xx.agent.advisor.autoplay import AutoplayError
from rl18xx.agent.advisor.live_game import UnsupportedGame

LOGGER = logging.getLogger(__name__)

#: The titles whose seats the bots can play this way, and their player counts (1867: as the generic runs, 3-6;
#: 1822: 2-6 -- the user wants 2-player tables "even if its bad": the network pads to 6 seats but never trained
#: at 2; 7 players need a 7-seat model, docs/rl_model.md; 1822CA: 3-6, the counts its own run trained on; 1846:
#: 3-5, its run's counts and the site's range; 1822PNW 3-5 and 1871 3-4: their runs' counts and Ruby's ranges).
G1871 = "The Old Prince 1871"
TITLES = {
    "1867": (3, 6),
    "1822": (2, 6),
    "1822CA": (3, 6),
    "1822PNW": (3, 5),
    "1846": (3, 5),
    G1871: (3, 4),
}
#: Titles the bots play policy-only, with no search and no analysis (1846: the search tree's generator moves don't
#: know its move type, and searching its blind draft needs determinization; docs/rl_model.md "1846" open points; 1871:
#: the tree doesn't know its move type either).
POLICY_ONLY_TITLES = frozenset({"1846", G1871})
#: Titles whose site offers a move with no player behind it to several players, the first to post deciding (1846: a
#: corporation in receivership); the bots decide it for the RL rule's player only (:meth:`TitledPolicy.move`).
SHARED_MOVE_TITLES = frozenset({"1846"})
#: 1871's Union Bank as Ruby's player id (``Player.new(-1, 'Union Bank')``): no seat; the player who owns its company
#: acts for it (the site's view: ``entity.player`` -1, that player in ``acting``).
UNION_BANK = -1
#: Optional rules (the site's) a title's bots refuse, each with the refusal's words: what the policy trained on.
REFUSED_RULES = {
    "1846": {
        "first_ed": 'The 1846 bots don\'t play "1st Edition Private Companies" (first_ed): they trained on the base '
        "game's privates.",
        "second_ed_co": 'The 1846 bots don\'t play "Guarantee 2E and C&O" (second_ed_co): they trained on the base '
        "game's setup, whose removals may take Boomtown, Little Miami and the C&O.",
        "issue_until_dividends": 'The 1846 bots don\'t play "Issue or redeem until dividends (18xx.games)" '
        "(issue_until_dividends): they trained on the printed timing (rules 6.2: a corporation issues or redeems "
        "only as the first step of its turn).",
    },
}
#: Action fields the site adds or numbers itself.
SITE_FIELDS = ("id", "created_at", "user")
#: Searched games whose tree the bots keep after their move (LRU): the next search of that game starts from the
#: chosen move's subtree when the game is still at its root (the same bot moving again).
KEPT_TREES = 3  # ~50-75 MB each at 400 readouts


#: Import rules (``TitleSpec.import_rules``) a site game may name that the bots still play: rules that change no legal
#: move, so the policy's decisions are as trained -- 1822CA's ``small_mail_one_per_train`` (Ruby's mail payout on a game
#: begun before the 2026-12-19 ruling; the engine computes the subsidy). Not 1846's ``issue_until_dividends``: Ruby's
#: issue timing changes the legal moves, and the 1846 bots trained on the printed timing (:data:`REFUSED_RULES`).
BOT_IMPORT_RULES = {"1822CA": ("small_mail_one_per_train",)}


def title_rules(title: str) -> tuple:
    """The optional rules the bots play ``title`` with (``titles.TitleSpec.optional_rules``: 1822's four 1822+ /
    tax-haven rules, which its policy-gradient run plays; 1867 none), and the import rules a site game may name that
    change no legal move (:data:`BOT_IMPORT_RULES`: 1822CA's ``small_mail_one_per_train`` on a game begun before the
    ruling)."""
    from rl18xx.agent.alphazero.titles import title_spec

    spec = title_spec(title)
    kept = tuple(r for r in BOT_IMPORT_RULES.get(str(title), ()) if r in spec.import_rules)
    return tuple(spec.optional_rules) + kept


def seat_base(title: str) -> int:
    """Engine player id of seat 1, minus 1 (the 1822 family seats players at 1001+, its minors being "1".."30")."""
    from tests.title_replay_harness import SEAT_ID_BASE

    return int(SEAT_ID_BASE.get(str(title), 0))


def titled_problem(game: dict) -> Optional[str]:
    """Why a site game of a :data:`TITLES` title can't be followed, or None."""
    title = str(game.get("title") or "")
    if title not in TITLES:
        return f"{title or 'This title'} isn't one the bots play here (they play {', '.join(sorted(TITLES))} and 1830)."
    rules = [str(r) for r in (game.get("settings") or {}).get("optional_rules") or []]
    unknown = [r for r in rules if r not in title_rules(title)]
    refused = [REFUSED_RULES.get(title, {})[r] for r in unknown if r in REFUSED_RULES.get(title, {})]
    if refused:
        return " ".join(refused)
    if unknown:
        from rl18xx.agent.alphazero.titles import title_spec

        spec = title_spec(title)
        known = spec.optional_rules
        kept = tuple(r for r in BOT_IMPORT_RULES.get(title, ()) if r in spec.import_rules)
        played = f"their optional rules are {', '.join(known)}" if known else "they play base rules"
        if kept:
            played += f" (and {', '.join(kept)} for a game begun before the engine's ruling)"
        return f"{title} with optional rules ({', '.join(unknown)}) isn't supported: {played}."
    count = len(game.get("players") or [])
    low, high = TITLES[title]
    if not low <= count <= high:
        return f"The {title} bots play {low}-{high} players; this game has {count}."
    return None


def _key(action: dict) -> str:
    return json.dumps(action, sort_keys=True, separators=(",", ":"), default=str)


class NotTheBots(AutoplayError):
    """A move the site offers several players (1846's receivership) that is a seat's the bots don't play: not an
    error -- the bots leave it to that player (``waiting_on``: their name) and look again."""

    def __init__(self, message: str, waiting_on: str = ""):
        super().__init__(message)
        self.waiting_on = waiting_on


class _Stopped(Exception):
    def __init__(self, index: int, action: dict, error: BaseException):
        super().__init__(str(error))
        self.index, self.action, self.error = index, action, error


class TitledGame:
    """One site game of a :data:`TITLES` title replayed in the Rust engine (module docstring).

    ``raw`` is the current position (an ``engine_rs.BaseGame``), ``error`` where the replay stopped, ``names`` the
    player names by seat (1..N, the site's order) and ``player_mapping`` site user id -> seat."""

    def __init__(self, game: dict):
        problem = titled_problem(game)
        if problem:
            raise UnsupportedGame(problem)
        self.title = str(game["title"])
        self.game_id = game.get("id")
        self.version = 0
        self.base = seat_base(self.title)  # engine player id = base + seat
        self._set_rules(game)
        self._set_players(game)
        self._reset()
        self.update(game)

    def _set_players(self, game: dict) -> None:
        from tests.title_replay_harness import game_seed

        self.players = [
            {"id": p.get("id"), "name": str(p.get("name") or f"Player {i + 1}")} for i, p in enumerate(game["players"])
        ]
        self.num_players = len(self.players)
        self.player_mapping = {p["id"]: i + 1 for i, p in enumerate(self.players)}
        self.names = {i + 1: p["name"] for i, p in enumerate(self.players)}
        self.seed = int(game_seed(game))

    def _set_rules(self, game: dict) -> None:
        """The game's optional rules as the engine plays them: canonical (``TitleSpec.canonical_rules``: 1822's
        No Removals / Single Stack without 1822+ do nothing in Ruby either, and the policy trained without them),
        then the import rules the game names (``TitleSpec.engine_rules``: 1822CA's ``small_mail_one_per_train``)."""
        from rl18xx.agent.alphazero.titles import title_spec

        rules = [str(r) for r in (game.get("settings") or {}).get("optional_rules") or []]
        self.optional_rules = tuple(title_spec(self.title).engine_rules(rules)) if rules else ()

    def user_id(self, seat: int):
        """The site user id of seat ``seat`` (1-based)."""
        return self.players[int(seat) - 1]["id"]

    def site_player(self, site) -> Optional[object]:
        """The site user id of the player the site waits for (``site``: an ``autoplay.SiteView``): its entity's player,
        or, where that is 1871's Union Bank, the one player it names to act for it."""
        if self.title == G1871 and site.player == UNION_BANK:
            return site.acting[0] if len(site.acting) == 1 else None
        return site.player

    def seat_of(self, engine_id) -> int:
        """The seat (1-based) of an engine player id."""
        return int(engine_id) - self.base

    def _reset(self) -> None:
        self._keys: list = []
        self.raw = None
        self.error: Optional[dict] = None
        self.position_key: Optional[str] = None

    def _new_game(self):
        from rl18xx.agent.alphazero.generic_data import new_engine_game

        # Seats are "Player N" as in every engine game the model saw (ids from 1, the 1822 family's from 1001).
        players = {self.base + i: f"Player {i}" for i in range(1, self.num_players + 1)}
        return new_engine_game(self.title, players, self.optional_rules, self.seed)

    def _filtered(self, game: dict) -> list:
        """The site's actions as Ruby processes them, players as seats (1871's Union Bank, -1, stays)."""
        from tests.title_replay_harness import _map_player_refs, ruby_filtered_actions

        engine_ids = {user: self.base + seat for user, seat in self.player_mapping.items()}
        out = []
        for action in ruby_filtered_actions(copy.deepcopy(game.get("actions") or [])):
            if action.get("entity_type") == "player":
                entity = action.get("entity")
                if not (self.title == G1871 and entity == UNION_BANK):
                    if entity not in engine_ids:
                        raise UnsupportedGame(f"action {action.get('id')}: {entity} is not a player")
                    action["entity"] = action["user"] = engine_ids[entity]
            _map_player_refs(action, engine_ids)
            out.append(action)
        return out

    def update(self, game: dict) -> bool:
        """Catch up with the site's copy of the game; returns whether the position changed."""
        problem = titled_problem(game)
        if problem:
            raise UnsupportedGame(problem)
        if [p.get("id") for p in game["players"]] != [p["id"] for p in self.players]:
            self._set_players(game)
            self._reset()
        filtered = self._filtered(game)
        keys = [_key(a) for a in filtered]
        if self.raw is not None and keys == self._keys:
            return False
        extends = self.raw is not None and self.error is None and keys[: len(self._keys)] == self._keys
        start = len(self._keys) if extends else 0
        raw = self.raw if extends else self._new_game()
        self.error = None
        try:
            self._replay(raw, filtered, start, len(filtered))
        except _Stopped as stopped:
            self.error = {
                "action": stopped.index + 1,
                "type": stopped.action.get("type"),
                "message": f"{type(stopped.error).__name__}: {stopped.error}"[:500],
            }
            LOGGER.warning(
                "%s game %s: the engine stopped at action %d of %d (%s): %s",
                self.title,
                self.game_id,
                stopped.index + 1,
                len(filtered),
                stopped.action.get("type"),
                self.error["message"],
            )
            # The refused action may have been half-applied: replay up to it afresh.
            raw = self._new_game()
            self._replay(raw, filtered, 0, stopped.index)
        self.raw = raw
        self._keys = keys
        self.version += 1
        self.position_key = hashlib.sha1("\n".join(keys[: len(raw.raw_actions)]).encode()).hexdigest()
        return True

    @staticmethod
    def _replay(raw, filtered: list, start: int, stop: int) -> None:
        for i in range(start, stop):
            try:
                raw.process_action(dict(filtered[i]))
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:  # noqa: BLE001 -- pyo3's PanicException is a BaseException
                raise _Stopped(i, filtered[i], e) from None

    @property
    def finished(self) -> bool:
        return bool(self.raw is not None and self.raw.finished)

    def acting(self) -> Optional[tuple]:
        """``(type, id)`` of the entity the engine has to move: ``("player", seat)``, ``("corporation", sym)`` or
        ``("company", sym)``; None for nobody (a finished game)."""
        if self.raw is None or self.raw.finished:
            return None
        if self.title != "1867":
            # The 1822 family, 1846 and 1871: the round's active entity ("player:1001", "corp:LNWR", "company:P1";
            # 1846's step machine mirrors its step's current entity there, a minor as "corp:MS"); a private's ability used
            # on its corporation's turn still names the corporation, as Ruby's current entity does.
            entity = str(self.raw.round.active_entity_id_str or "")
            kind, _, ident = entity.partition(":")
            if not ident:
                return None
            if kind == "player":
                if self.title == G1871 and int(ident) == UNION_BANK:
                    return "player", self.acting_seat()
                return "player", self.seat_of(ident)
            return ("company" if kind == "company" else "corporation"), ident
        offers = self.raw.g1867_step_offers()
        if not offers:
            return None
        entity = str(offers[0][1])
        if entity.startswith("company:"):
            return "company", entity[len("company:") :]
        if entity.isdigit():
            return "player", int(entity)
        return "corporation", entity

    def acting_seat(self) -> Optional[int]:
        """All but 1867: the seat of the player who decides the current move; None for nobody. The 1822
        family: ``g1822_acting_player`` (Ruby's ``active_players``: a corporation's president, a private's owner,
        ...). 1846: the policy's mover, ``rl_mover`` -- Ruby's active player and, for a corporation in receivership
        (no president), the first player not bankrupt in the current order (the RL rule; Ruby and the site offer such
        a decision to every player not bankrupt: :meth:`receivership`). 1871: ``rl_mover`` too -- for a corporation the
        Union Bank presides, the owner of the Union Bank's company."""
        if self.raw is None or self.raw.finished:
            return None
        player = self.raw.rl_mover() if self.title in ("1846", G1871) else self.raw.g1822_acting_player()
        return None if player is None else self.seat_of(player)

    def receivership(self) -> bool:
        """1846: whether no player is behind the move -- a corporation's in receivership (a crowded one's discard;
        its run is the site's automatic move) or a company's it owns --, which Ruby and the site offer every player
        not bankrupt."""
        if self.title != "1846" or self.raw is None or self.raw.finished:
            return False
        acting = self.acting()
        return bool(acting and acting[0] != "player" and self.raw.g1846_acting_player() is None)

    def _snapshot(self) -> dict:
        """1846's or 1871's state as JSON (``g1846_snapshot`` / ``g1871_snapshot``, ~0.5 ms): its step, corporations,
        minors and companies."""
        return json.loads(self.raw.g1871_snapshot() if self.title == G1871 else self.raw.g1846_snapshot())

    def _player_seat(self, owner) -> Optional[int]:
        kind, _, ident = str(owner or "").partition(":")
        return self.seat_of(ident) if kind == "player" and ident.isdigit() else None

    def _g1871_seat(self, owner, snapshot: dict) -> Optional[int]:
        """1871: the seat behind an owner (``player:2``): the player, or for the Union Bank its company's owner."""
        if str(owner) == f"player:{UNION_BANK}":
            owner = next((c.get("owner") for c in snapshot.get("companies") or [] if c.get("sym") == "UB"), None)
        return self._player_seat(owner)

    def owner_seat(self, corporation: str) -> Optional[int]:
        """The seat of ``corporation``'s president (None: none, or no such corporation; 1846: a minor's owner; 1871:
        the Union Bank's owner for a corporation it presides)."""
        if self.title == G1871:
            snapshot = self._snapshot()
            entry = (snapshot.get("corps") or {}).get(str(corporation))
            return self._g1871_seat(entry.get("owner"), snapshot) if entry else None
        if self.title == "1846":
            snapshot = self._snapshot()
            entry = (snapshot.get("corps") or {}).get(str(corporation)) or (snapshot.get("minors") or {}).get(
                str(corporation)
            )
            return self._player_seat(entry.get("owner")) if entry else None
        try:
            owner = str(self.raw.corporation_by_id(str(corporation)).owner_id_str or "")
        except Exception:  # noqa: BLE001 -- not a corporation
            return None
        return self._player_seat(owner)

    def g1846_seller(self, wire: dict) -> Optional[tuple]:
        """1846: ``(holder, seat)`` of the other side of a purchase -- the corporation or minor holding a
        ``buy_train``'s train, the owner of a ``buy_company``'s private or minor -- with the seat of the player behind
        it (None: the bank's, the depot's or the market's)."""
        snapshot = self._snapshot()
        if wire.get("type") == "buy_train" and wire.get("train"):
            train = str(wire["train"])
            for kind in ("corps", "minors"):
                for sym, entry in (snapshot.get(kind) or {}).items():
                    if train in (entry.get("tr") or []):
                        return sym, self._player_seat(entry.get("owner"))
            return None
        if wire.get("type") == "buy_company" and wire.get("company"):
            company = next((c for c in snapshot.get("companies") or [] if c.get("sym") == wire["company"]), None)
            owner = str((company or {}).get("owner") or "")
            kind, _, ident = owner.partition(":")
            if kind == "player":
                return self.names.get(self.seat_of(ident), ident), self._player_seat(owner)
            if kind == "corp":
                return ident, self.owner_seat(ident)
        return None

    def g1871_seller(self, wire: dict) -> Optional[tuple]:
        """1871: ``(holder, seat)`` of the other side of a purchase, as :meth:`g1846_seller`: the corporation holding a
        ``buy_train``'s train, the owner of a ``buy_company``'s private (the Hunslet among them)."""
        snapshot = self._snapshot()
        if wire.get("type") == "buy_train" and wire.get("train"):
            for sym, entry in (snapshot.get("corps") or {}).items():
                if str(wire["train"]) in (entry.get("tr") or []):
                    return sym, self._g1871_seat(entry.get("owner"), snapshot)
            return None
        if wire.get("type") == "buy_company" and wire.get("company"):
            company = next((c for c in snapshot.get("companies") or [] if c.get("sym") == wire["company"]), None)
            seat = self._g1871_seat((company or {}).get("owner"), snapshot)
            return None if seat is None else (self.names.get(seat, str(seat)), seat)
        return None

    def step(self) -> Optional[str]:
        """The engine's step kind for the acting entity (``HomeToken``, ``PostMergerShares``, ...; 1846: Ruby's step
        class, ``DraftDistribution``, ``TrackAndToken``, ..., as the site's view names it; 1871 likewise)."""
        if self.raw is None or self.raw.finished:
            return None
        if self.title in ("1846", G1871):
            return str(self._snapshot().get("step") or "") or None
        if self.title != "1867":
            return str(self.raw.active_step_type() or "") or None
        offers = self.raw.g1867_step_offers()
        return str(offers[0][0]) if offers else None

    def describe_entity(self, kind: str, entity) -> str:
        if kind == "player":
            return self.names.get(int(entity), str(entity))
        return str(entity)


def to_site_action(action: dict, live: TitledGame) -> dict:
    """An engine action as the site stores it: a player entity (and 1871's ``purchase_for`` / ``borrow_from``) as the
    site's user id -- the Union Bank stays -1 --, without the fields the site sets itself (it numbers the action and
    adds its auto actions)."""
    out = {k: v for k, v in action.items() if k not in SITE_FIELDS}
    for key in ("entity", "purchase_for", "borrow_from"):
        if out.get(f"{key}_type") == "player" and out.get(key) != UNION_BANK:
            out[key] = live.user_id(live.seat_of(out[key]))
    return out


def describe_action(action: dict) -> str:
    """A short description of an engine action dict for the bots' event log."""
    kind = str(action.get("type", "?"))
    parts = []
    for key in ("company", "corporation", "shares", "hex", "tile", "rotation", "city", "train", "exchange", "kind",
                "choice", "share_price"):  # fmt: skip
        value = action.get(key)
        if value in (None, "", []):
            continue
        if isinstance(value, list):
            value = ", ".join(map(str, value))
        parts.append(f"{key} {value}")
    if action.get("price") is not None:
        parts.append(f"${action['price']}")
    if kind == "run_routes":
        parts.append(f"${sum(int(r.get('revenue') or 0) for r in action.get('routes') or [])}")
    if UNION_BANK in (action.get("purchase_for"), action.get("entity")):
        parts.append("for the Union Bank")
    text = kind.replace("_", " ")
    return f"{text}: {', '.join(parts)}" if parts else text


class TitledPolicy:
    """A title-generic checkpoint playing one title's bot seats policy-only (module docstring)."""

    def __init__(self, title: str, path, device="cpu", temperature: Optional[float] = None, seed=None, search=None):
        from rl18xx.agent.advisor.advisor import checkpoint_label, training_temperature
        from rl18xx.agent.alphazero import model_generic as mg
        from rl18xx.agent.alphazero.generic_inference import LocalGenericServer
        from rl18xx.agent.alphazero.generic_play import title_play
        from rl18xx.agent.alphazero.titles import canonical_title

        self.title = canonical_title(title)
        if self.title not in TITLES:
            raise ValueError(f"title {title!r}: the bots play {', '.join(sorted(TITLES))} this way")
        if search is not None and self.title in POLICY_ONLY_TITLES:
            raise ValueError(
                f"--title-search {self.title}: its bots play policy-only (the search tree doesn't know {self.title}'s "
                "moves yet, and its blind draft would need determinization)"
            )
        self.path = str(path)
        if not Path(self.path).is_file():
            raise FileNotFoundError(f"No generic checkpoint at {Path(self.path).resolve()}.")
        model, meta = mg.load_checkpoint(self.path, device)
        if self.title not in (meta.get("titles") or []):
            raise mg.CheckpointMismatch(f"{self.path}: not trained on {self.title} (titles {meta.get('titles')})")
        self.temperature = float(training_temperature(self.path) if temperature is None else temperature)
        if not self.temperature > 0:
            raise ValueError(f"{self.title}: the play temperature must be > 0")
        self.label = f"generic:{checkpoint_label(self.path)}@{self.temperature:g}"
        self.server = LocalGenericServer(model.eval(), seed=seed)
        self.play = title_play(self.title)
        self.rng = np.random.default_rng(seed)
        self._lock = threading.Lock()
        self._trees: "OrderedDict" = OrderedDict()  # game key -> GenericSearchPlayer (--title-search)
        self.kept_trees = 0  # searches that started from a kept tree
        # --title-search: a generic_search.SearchSpec (its ``policy`` this checkpoint), searched in-process.
        self.search = search
        self.evaluator = None
        if search is not None:
            from rl18xx.agent.alphazero.generic_search import local_evaluator

            critic = None
            if search.value:
                value_model, value_meta = mg.load_checkpoint(search.value, device)
                if self.title not in (value_meta.get("titles") or []):
                    raise mg.CheckpointMismatch(
                        f"{search.value}: not trained on {self.title} (titles {value_meta.get('titles')})"
                    )
                critic = LocalGenericServer(value_model.eval(), seed=seed)
            self.evaluator = local_evaluator(self.server, critic, search.value_head)
            value = f"generic:{checkpoint_label(search.value)}" if search.value else "own heads"
            ptemp = search.overrides.get("prior_temperature", self.temperature)
            self.label += f" + search {value}#{search.value_head}@{search.readouts} (prior T {ptemp:g})"

    # ------------------------------------------------------------------ choice
    def _ruby_safe(self, raw, legal) -> np.ndarray:
        """Per legal row, whether Ruby HEAD can go on after it (module docstring): 1867, False for a MajorTrainless
        choice into Ruby's stale-operator dead end (unless every move is one). The 1822 family: every row (its
        generator already refuses the moves Ruby raises on; a position whose every way on does is Ruby's dead end,
        where the bots stop)."""
        if self.title != "1867":
            return np.ones(len(legal), dtype=bool)
        safe = np.array(
            [
                not (w.get("type") == "choose" and raw.g1867_ruby_dead_end_choice(str(w.get("entity"))))
                for w in legal.wires
            ]
        )
        return safe if safe.any() else np.ones(len(legal), dtype=bool)

    def _playable(self, raw, legal) -> np.ndarray:
        """Per legal row, whether the bots may play it: :meth:`_ruby_safe`, and in 1871 no track on the hex of an open
        company (the Vernon River Bridge, N18) another player owns: its owner's permission is needed, which the site
        takes on the laying player's word and a bot can't ask for (a track step can always pass)."""
        safe = self._ruby_safe(raw, legal)
        if self.title != G1871 or not any(w.get("type") == "lay_tile" for w in legal.wires):
            return safe
        snapshot = json.loads(raw.g1871_snapshot())
        owners = {c["sym"]: c.get("owner") for c in snapshot["companies"] if not c.get("closed")}
        mover = f"player:{raw.rl_mover()}"
        blocked = {
            hex_id
            for hex_id, companies in (snapshot.get("blockers") or {}).items()
            if any(str(owners.get(c) or "").startswith("player:") and owners[c] != mover for c in companies)
        }
        free = np.array([not (w.get("type") == "lay_tile" and w.get("hex") in blocked) for w in legal.wires])
        return safe & free if (safe & free).any() else safe

    def _keep_back(self, raw, legal, k: int, price):
        """``(k, price)`` with an auction bid keeping $5 back once every other player is below $5 (Ruby HEAD's
        SingleItemAuction crashes when a lot comes up that nobody can bid on): the bid lowered on its grid, or a
        pass when it can't be. 1867 only (the 1822 family's bid boxes have no such crash)."""
        wire = legal.wires[k]
        if self.title != "1867" or wire.get("type") != "bid" or "company" not in wire or price is None:
            return k, price
        cash = {int(p.id): int(p.cash) for p in raw.players}
        me = int(wire["entity"])
        others = [c for pid, c in cash.items() if pid != me]
        if not others or max(others) >= 5 or int(price) <= cash[me] - 5:
            return k, price
        lo, _, step = (int(x) for x in legal.price_range[k])
        if lo <= cash[me] - 5:
            return k, lo + (cash[me] - 5 - lo) // max(step, 1) * max(step, 1)
        passes = [j for j, w in enumerate(legal.wires) if w.get("type") == "pass"]
        return (passes[0], None) if passes else (k, price)

    def choose(self, raw, legal, key=None) -> dict:
        """The move at ``raw`` among ``legal`` (``model_generic.LegalActions`` of the title's cross-player policy):
        ``{k, price, probability, kind}`` (``kind``: policy / priced / forced)."""
        from rl18xx.agent.alphazero import model_generic as mg
        from rl18xx.agent.alphazero.generic_pg import tempered_logp
        from rl18xx.agent.alphazero.generic_tokens import encode_batch

        if not self.play.is_decision(legal):
            return {"k": 0, "price": self.play.fixed_price(raw, legal, 0), "probability": 1.0, "kind": "forced"}
        if self.search is not None:
            return self._searched(raw, legal, key)
        arrays = mg.add_legal_inputs(encode_batch([raw]), [legal])
        with self._lock:
            reply = self.server.run(arrays, price_eps=0.0)
        logp = np.asarray(reply.logp[: len(legal)], dtype=np.float64)
        p = np.exp(tempered_logp(logp, self.temperature)) * self._playable(raw, legal)
        k = int(self.rng.choice(len(p), p=p / p.sum()))
        if self.play.open_price(legal, k):
            row = {int(r): j for j, r in enumerate(arrays["price_rows"])}[k]
            price = int(legal.price_cells(k).sample_price(int(reply.price_cell[row]), self.rng))
        else:
            price = self.play.fixed_price(raw, legal, k)
        chosen, price = self._keep_back(raw, legal, k, price)
        if chosen != k:
            k, price = chosen, self.play.fixed_price(raw, legal, chosen)
        return {
            "k": k,
            "price": price,
            "probability": float(np.exp(logp[k])),
            "kind": "policy" if len(legal) > 1 else "priced",
        }

    def search_config(self, num_players: int):
        """The tree's settings for a ``num_players`` game: the spec's, priors at this policy's temperature unless
        the spec gives ``ptemp``, finished games backed up as the critic's run scored them."""
        extra = {} if "prior_temperature" in self.search.overrides else {"prior_temperature": self.temperature}
        return self.search.config(num_players, **extra)

    def _searched(self, raw, legal, key=None) -> dict:
        """:meth:`choose` with ``--title-search``: the most visited Ruby-safe move of a search from ``raw``. ``key``
        (a site game's): its tree is kept after the move and searched on from if the game is still at its root
        (:data:`KEPT_TREES`; the action dicts compared without the site's own fields)."""
        from rl18xx.agent.alphazero.generic_play import price_field
        from rl18xx.agent.alphazero.generic_search import GenericSearchPlayer, search_position

        indices = [int(i) for i in legal.indices]
        safe = self._playable(raw, legal)
        with self._lock:
            player = self._trees.pop(key, None) if key is not None else None
            if player is None:
                player = GenericSearchPlayer(self.search_config(len(raw.players)))
            kept = player.kept
            search_position(player, raw, self.evaluator, ignore=SITE_FIELDS)
            self.kept_trees += player.kept - kept
            if [int(i) for i in player.legal()] != indices:
                raise RuntimeError("the search tree's legal moves are not the policy's")
            index = player.pick_move(allowed={i for i, ok in zip(indices, safe) if ok})
            visits = player.visits()
            readouts = float(player.tree.n_at_root())
            actions = player.play(index)
            if key is not None:
                self._trees[key] = player
                while len(self._trees) > KEPT_TREES:
                    self._trees.popitem(last=False)
        k = indices.index(index)
        if self.play.open_price(legal, k):
            price = int(actions[0][price_field(actions[0])])
        else:
            price = self.play.fixed_price(raw, legal, k)
        chosen, price = self._keep_back(raw, legal, k, price)
        if chosen != k:
            k, price = chosen, self.play.fixed_price(raw, legal, chosen)
        total = sum(visits.values())
        return {
            "k": k,
            "price": price,
            "probability": float(visits.get(indices[k], 0.0) / total) if total > 0 else 1.0,
            "kind": "search" if len(legal) > 1 else "priced",
            "visits": int(readouts),
        }

    @staticmethod
    def _check_own_trade(live: TitledGame, wire: dict, seat: int, ranged: bool = True) -> None:
        """Raise :class:`AutoplayError` when the chosen move buys a train from another player's corporation: the
        bots never trade across players (the generators' restriction), but the 1822 family's generator falls back
        to Ruby's full set where the restricted one has no move (seen in generated 1822CA positions).

        ``ranged``: whether the move has an open price. The 1822 family's generator gives one to every purchase
        from another corporation and to nothing else, so a fixed-price buy is from the depot whatever train it
        names: a minor's first-turn L (FirstTurnHousekeeping) is always posted as "L-0", as Ruby's UI does, and
        Ruby buys the depot's next train with it -- "L-0" itself may by then be another player's minor's.

        1846 (``ranged`` unused: every private's purchase and every train between corporations has an open price):
        its generator falls back to Ruby's set in an operating round where the restricted one has no move -- a train
        from another player's corporation or minor, another player's private or minor (``g1846_legal_moves_with``);
        the site offers no such fallback (its menu shows a dead end there), so the bots stop. 1871: the same (its
        generator's fallback, ``g1871_legal_moves_with``)."""
        if live.title in ("1846", G1871):
            seller = live.g1871_seller(wire) if live.title == G1871 else live.g1846_seller(wire)
            if seller is not None and seller[1] is not None and seller[1] != seat:
                what = f"{seller[0]}'s train {wire['train']}" if wire.get("type") == "buy_train" else wire["company"]
                raise AutoplayError(
                    f"The move chosen buys {what} from {live.names.get(seller[1], seller[1])}: the bots don't trade "
                    "with other players (nor do the site's menus offer it), so they stop here."
                )
            return
        if live.title == "1867" or not ranged or wire.get("type") != "buy_train" or not wire.get("train"):
            return
        _, owner = live.raw.g1822_train_info(str(wire["train"]))
        if owner in ("", "depot"):
            return
        president = live.owner_seat(owner)
        if president is not None and president != seat:
            raise AutoplayError(
                f"The move chosen buys {owner}'s train {wire['train']} from {live.names.get(president, president)}'s "
                "corporation: the bots don't trade with other players, so they stop here."
            )

    # -------------------------------------------------------------------- move
    def move(self, live: TitledGame, site, seats) -> dict:
        """The model's move for one of ``seats`` (1-based, the site's order) where the site's engine waits for a
        bot (``site``: an ``autoplay.SiteView``): ``action`` (the site's format), ``user`` (the site user id of the
        seat that posts it), ``actor``, ``description`` and what chose it. Raises
        :class:`~rl18xx.agent.advisor.autoplay.AutoplayError` when the bots have no move to make there, and
        :class:`NotTheBots` where the site offers a move to several players and ours is a seat the bots don't play
        (1846's receivership)."""
        seats = {int(s) for s in seats}
        if site.finished:
            raise AutoplayError("The game is over.")
        # 1846's receivership: a corporation without a president, whose move -- a crowded one's discard -- the site
        # (as Ruby) offers every player not bankrupt; the first to post decides. The bots decide it for the RL rule's
        # player (the first not bankrupt in the current order: the policy's mover), and only for a seat of theirs.
        offered = None
        if site.player is None and live.title in SHARED_MOVE_TITLES and site.acting:
            offered = {live.player_mapping.get(user) for user in site.acting} - {None}
            seat = live.acting_seat() if live.error is None and not live.finished else None
        else:
            seat = live.player_mapping.get(live.site_player(site))
        if seat is None and not (offered is not None and (live.error or live.finished)):
            raise AutoplayError(f"The site waits for {site.entity_id}, which no player controls.")
        if offered is None and seat not in seats:
            raise AutoplayError(f"It is {live.names.get(seat, seat)}'s turn, a seat the bots don't play.")
        if live.error:
            raise AutoplayError(
                f"The engine could not follow action {live.error['action']} ({live.error['type']}: "
                f"{live.error['message']})."
            )
        if live.finished:
            raise AutoplayError("The engine has the game over while the site doesn't.")
        site_kind = site.entity_type
        if live.title == "1846" and site_kind == "other":
            site_kind = "corporation"  # Ruby's view names a minor (MS, BIG4: an Engine::Minor) "other"
        site_entity = ("player", seat) if site_kind == "player" else (site_kind, str(site.entity_id))
        engine = live.acting()
        if offered is not None:
            # The same corporation moves, in receivership on both sides, and the site offers our deciding seat.
            agree = engine == site_entity and live.receivership() and seat in offered
            if agree and seat not in seats:
                raise NotTheBots(
                    f"{site.entity_id} is in receivership: its move ({site.step or '?'}) is "
                    f"{live.names.get(seat, seat)}'s (the first player in order not bankrupt), a seat the bots don't "
                    "play (the site offers it to every player).",
                    waiting_on=f"{live.names.get(seat, seat)} ({site.entity_id} in receivership)",
                )
        elif live.title == "1867":
            # Ruby's view can name a player with no actions of their own while the step's move is another
            # entity's: 1867's HomeToken step waits for the Stock Round's player (``active_entities``) while the won
            # minor places its home token (``pending_entity``), and that player posts it. The same step on both
            # sides is agreement.
            agree = engine == site_entity or (
                engine is not None and site_entity[0] == "player" and not site.actions and live.step() == site.step
            )
        else:
            # The 1822 family, 1846 and 1871: the same player decides (``g1822_acting_player``, Ruby's
            # ``active_players``; 1846's and 1871's ``rl_mover``) and, on a corporation's turn, the same corporation
            # moves. A private acting on its owner's behalf may be named either way round, so only corporations are
            # compared.
            agree = live.acting_seat() == seat and (
                engine is None or "corporation" not in (engine[0], site_entity[0]) or engine == site_entity
            )
        if not agree:
            moving = live.describe_entity(*engine) if engine else "nobody"
            raise AutoplayError(
                f"The site's engine waits for {live.describe_entity(*site_entity)} ({site.step or '?'}) but ours has "
                f"{moving} to move: the engines disagree here."
            )
        raw = live.raw
        legal = self.play.legal(raw)
        if len(legal) == 0:
            if live.title == "1846":
                left = raw.g1846_ruby_dead_end()  # (where the game left Ruby's rules earlier, if it did)
                raise AutoplayError(
                    f"Our engine has no legal move for {live.describe_entity(*engine)} ({site.step or '?'})"
                    + (f"; the game went on by the printed rules where Ruby stops ({left})." if left else ".")
                )
            if live.title not in ("1867", G1871) and raw.g1822_ruby_dead_end():
                raise AutoplayError(
                    f"{live.describe_entity(*engine)} ({site.step or '?'}) has no way on that Ruby can process "
                    "either (one of its 1822 dead ends): the game can't continue from here."
                )
            raise AutoplayError(
                f"Our engine has no legal move for {live.describe_entity(*engine)} ({site.step or '?'})."
            )
        choice = self.choose(raw, legal, key=(live.game_id, live.seed))
        ranges = getattr(legal, "price_range", None)
        ranged = ranges is None or int(ranges[choice["k"]][0]) >= 0
        self._check_own_trade(live, legal.wires[choice["k"]], seat, ranged=ranged)
        after = raw.pickle_clone()
        before = len(raw.raw_actions)
        self.play.apply(after, legal, choice["k"], choice["price"])
        logged = list(after.raw_actions)
        if len(logged) <= before:
            raise RuntimeError(f"the engine logged no action for move {int(legal.indices[choice['k']])}")
        action = dict(logged[before])
        if engine[0] == "player":
            actor = live.names[seat]
        elif offered is not None:
            actor = f"{engine[1]} (in receivership: {live.names[seat]} decides)"
        else:
            actor = f"{engine[1]} ({live.names[seat]})"
        if live.title == "1846" and action.get("type") == "bid":
            # 1846's draft is blind: the event log shows the pick as the site's log does until the draft ends
            description = "draft: chooses a company"
        else:
            description = describe_action(action)
        return {
            "kind": choice["kind"],
            "title": live.title,
            "action": to_site_action(action, live),
            "index": int(legal.indices[choice["k"]]),
            "num_legal": len(legal),
            # the policy's probability of the move (temperature 1); a searched move: its share of the root's visits
            "share": choice["probability"],
            "temperature": self.temperature,
            **({"visits": choice["visits"]} if "visits" in choice else {}),
            "seat": seat,
            "user": live.user_id(seat),  # who posts it (1846's receivership: the deciding seat, not the view's)
            "player": live.names[seat],
            "actor": actor,
            "description": description,
        }


__all__ = [
    "NotTheBots",
    "POLICY_ONLY_TITLES",
    "G1871",
    "SHARED_MOVE_TITLES",
    "TITLES",
    "TitledGame",
    "TitledPolicy",
    "UNION_BANK",
    "describe_action",
    "titled_problem",
    "to_site_action",
]
