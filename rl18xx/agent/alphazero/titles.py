"""Per-title settings of the RL pipeline, and one factory for new games (design step S1).

A :class:`TitleSpec` says what the pipeline needs to know about a title: the player counts it
trains and evaluates at, the optional rules it imports and plays with, where its data lives, and
its eval defaults. :func:`new_game` builds an empty game of any registered title:

* **1830** delegates to :func:`start_positions.new_game` -- the Rust engine wrapped in a
  ``RustGameAdapter``, players "Player 1".."Player N" (ids 1..N), the rule against train shuffling
  on -- so 1830 games are built exactly as before;
* **1867, the 1822 family** (1822, 1822PNW, 1822MX, 1822CA), **1846 and 1871** get the raw ``engine_rs.BaseGame``
  (``BaseGame.new_titled``): new titles bypass the adapter, whose proxies are 1830's (design §5.3).
  Their legal moves come from the title's own generator (``g1867_legal_moves_json`` /
  ``g1822_legal_moves_json`` / ``g1846_legal_moves_json`` / ``g1871_legal_moves_json``), and have indices in the
  title's RL layout (``1867-v1``; ``1822-v1``, ``1822PNW-v1``, ``1822MX-v1``, ``1822CA-v1``; ``1846-v1``;
  ``1871-v1``; layout kind "generator":
  ``rl_legal_moves_json``, ``rl_legal_indices``, ``rl_decode_index``, ``rl_apply_index``, ``rl_price_range``;
  ``docs/rl_descriptors.md``). The 1830 index path (``factored_legal_indices``,
  ``apply_action_index``, the Rust MCTS) refuses them (:meth:`TitleSpec.layout_ready`,
  :func:`layout_metadata`).

Player counts follow the user's decisions (``docs/rl_bridge_design.md``, 2026-10-16 / 2026-11-13):
3-6 for every new title, 2-6 for 1830 (its 2-player game is trained since 2026-11-07); 1846 3-5 and 1871 3-4 (Ruby's
ranges).

**Title names**: a title is named by its engine name everywhere -- specs, records, start-file lines, checkpoints, the
encoder's vocabulary. 1871's engine name is "The Old Prince 1871" (Ruby's ``title``, which the 18xx.games exports
carry); its short name ``1871`` names its files and recipe (``title_1871.sh``, ``generic_1871_finished_v2``,
``{start,midgame}_positions_1871_{n}p.jsonl``) and is accepted wherever a title is looked up or given on a command
line. :data:`TITLE_ALIASES` is that one mapping (:func:`canonical_title`, :func:`short_title`).

**Optional rules** (``docs/rl_model.md`` "1822+: the optional rules"): :attr:`TitleSpec.optional_rules` are the
rules the pipeline imports human games with -- 1830's two engine rules, 1822's four (1822+, its No Removals /
Single Stack modifiers, the multi-share tax haven; the user, 2026-11-14: "Yes 1822+ please") -- and the other
titles none. 1822 also *plays* them: :attr:`TitleSpec.rules_mix` is its default **rules mix**, the combinations
each self-play / eval game draws from (:func:`draw_rules`; ``policy-gradient-generic --rules-mix``,
``eval_generic.py --rules`` / ``--rules-mix``), weighted by the finished human games of each combination; every
other title plays base rules. A combination is named by :meth:`TitleSpec.rules_name` (``"base"``, ``"plus"``,
``"plus+nr+ss+th"``, ...) over its canonical rules (:meth:`TitleSpec.canonical_rules`: a modifier without the
rule it needs changes nothing and is dropped); records, start lines and saved games carry the rules, and the
token encoder flags them (encoder v3, ``docs/rl_encoder.md``).

**Import rules** (:attr:`TitleSpec.import_rules`): engine rules every imported human game is replayed under on top of
its own, never played by self-play. 1846's ``issue_until_dividends``: the human games were played on 18xx.games under
Ruby's issue / redeem timing (until Dividend), while the engine's default -- what self-play plays -- is the printed
rule 6.2 (step A only); the rule puts the humans' late issues on offer where they were played, and the token encoder
flags it (encoder v4). 1846 trains base rules only: its ``first_ed`` / ``second_ed_co`` games are left out. 1822CA's
``small_mail_one_per_train`` (the user's ruling, 2026-12-19): the engine's default pays the small mail contracts
(P24 / P25) as the card is written -- each one the phase's rate once the company has run any train --, while Ruby,
under which the human games were played, gives each contract a train of its own; the rule replays the human games'
treasuries as played (the encoder does not flag it: it changes no legal move, only a subsidy the engine computes). A
game that names an import rule in its own ``optional_rules`` (a site game played before such a ruling) is in scope and
followed under it (:meth:`TitleSpec.engine_rules`, the bots). 1871 plays the code's rules (the engine's ``pdf_*``
options at their defaults, the user 2026-12-01): no optional rules, no import rule.

The generic pipeline (package C, ``docs/rl_bridge_work_packages.md``) reads it: player ranges and start-file
templates in ``generic_pg`` / ``generic_play`` / ``scripts/eval_generic.py`` /
``scripts/build_generic_start_positions.py``, new games in ``generic_play.new_title_game``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Sequence, Tuple

# 1830's optional rules that both engines implement (= ``pretraining.ENGINE_OPTIONAL_RULES``, which
# filters a recorded game's rules to these; a test keeps the two equal).
_1830_OPTIONAL_RULES = ("multiple_brown_from_ipo", "optional_6_train")

# 1822's optional rules (Ruby ``g_1822/meta.rb`` OPTIONAL_RULES; ``engine-rs/src/title/g1822.rs``): 1822+ (six
# more minors, three more privates, the privates in three category bid boxes, three privates removed at setup),
# its No Removals / Single Stack modifiers (inert without 1822+, as in Ruby) and the multi-share Tax Haven.
_1822_OPTIONAL_RULES = (
    "plus_expansion",
    "plus_expansion_no_removals",
    "plus_expansion_single_stack",
    "tax_haven_multiple",
)
#: A modifier rule -> the rule it needs (without it the modifier does nothing: Ruby checks both).
_1822_RULE_REQUIRES = (
    ("plus_expansion_no_removals", "plus_expansion"),
    ("plus_expansion_single_stack", "plus_expansion"),
)
#: Short names of optional rules in rules-combination names (``rules_name``); a rule without one keeps its own.
RULE_SHORT_NAMES = {
    "plus_expansion": "plus",
    "plus_expansion_no_removals": "nr",
    "plus_expansion_single_stack": "ss",
    "tax_haven_multiple": "th",
}
#: The name of the base rules (no optional rule) in rules-combination names.
BASE_RULES = "base"
# 1822's default rules mix for self-play and evals: each combination in proportion to the finished human games of
# the 2026-10 scrape under it -- games at the pipeline's player counts (3-6) whose record replays to the game's end
# in our engine, i.e. the 518 scrape games of the 1822+ dataset (``docs/rl_model.md`` "1822+: the optional
# rules"); a modifier without 1822+ does nothing, so such games count under the combination without it (12 of the
# 95 "base" games carry No Removals / Single Stack alone, 15 of the 26 "th" ones). All ten canonical combinations
# (base, th, and 1822+ with any of nr / ss / th) have finished games.
_1822_RULES_MIX = (
    ("plus+nr+ss+th", 123),
    ("base", 95),
    ("plus", 73),
    ("plus+th", 60),
    ("plus+nr", 56),
    ("plus+nr+th", 37),
    ("plus+nr+ss", 29),
    ("th", 26),
    ("plus+ss+th", 10),
    ("plus+ss", 9),
)

#: Short names of titles whose engine name is not a short word (``short name -> engine name``): the one place the
#: pipeline maps them. File names and recipes use the short name; specs, records, start lines and checkpoints the
#: engine name (:func:`canonical_title`, :func:`short_title`).
TITLE_ALIASES = {"1871": "The Old Prince 1871"}
_SHORT_NAMES = {engine: short for short, engine in TITLE_ALIASES.items()}


def canonical_title(title) -> str:
    """A title's engine name: a short name (:data:`TITLE_ALIASES`: ``1871``) resolved, any other name as given."""
    return TITLE_ALIASES.get(str(title), str(title))


def short_title(title) -> str:
    """A title's file-name stem: its short name (``1871``) when it has one, else its name (``1846``)."""
    title = canonical_title(title)
    return _SHORT_NAMES.get(title, title)


# New titles train at 3-6 players (the user's decision), within each title's own Ruby range: the
# engine accepts 1867 at 2-6 and 1822 / 1822CA at 2-7 (the pipeline trains 3-6), but 1822PNW
# (Ruby 3-5) and 1822MX (Ruby 2-5) have no 6-player game, so theirs is 3-5.
NEW_TITLE_PLAYERS = (3, 6)
MAX_SEATS = 6


@dataclass(frozen=True)
class TitleSpec:
    """What the RL pipeline needs to know about one title."""

    title: str
    #: The title family (shared rules lineage): "1830", "1867", "1822", "1846", "1871". Family pooling (design §4.2)
    #: groups titles by it.
    family: str
    min_players: int
    max_players: int
    #: Optional rules the pipeline imports human games with and may play with (a subset of what the
    #: engine implements; ``BaseGame`` raises ValueError for any other). 1830: its two engine rules
    #: (imported; self-play plays base rules); 1822: the four 1822+ / tax-haven rules (imported and played,
    #: :attr:`rules_mix`); 1867 and the other 1822-family titles: base rules only.
    optional_rules: Tuple[str, ...] = ()
    #: ``(modifier, needed)`` pairs: a modifier rule that does nothing without another (1822's No Removals /
    #: Single Stack without 1822+). :meth:`canonical_rules` drops such a modifier.
    rule_requires: Tuple[Tuple[str, str], ...] = ()
    #: Engine rules every imported human game is replayed (and its record recorded) under on top of its own, which
    #: self-play never plays: 1846's ``issue_until_dividends`` (Ruby's issue timing, the humans'; self-play plays the
    #: printed rule 6.2) and 1822CA's ``small_mail_one_per_train`` (Ruby's small mail contracts; self-play plays the
    #: card as written). Start files need none: they are played under the default rules (1846: a recorded late issue
    #: replays under them too; 1822CA: a cut must replay under them -- the start builder checks every cut so --, and
    #: of the files of 2026-12-19 one mid-game cut does not: ``g1822_remaining_work.md`` "Small mail contracts as
    #: written").
    import_rules: Tuple[str, ...] = ()
    #: The default rules mix of self-play and evals: ``((combination name, weight), ...)``
    #: (:meth:`rules_name`; each game draws its combination by weight). Empty: base rules only.
    rules_mix: Tuple[Tuple[str, float], ...] = ()
    #: Seat ids of a new game start here ("Player 1" gets this id). The 1822 family's minors have
    #: numeric syms ("1".."30"), so its seats start above them.
    first_player_id: int = 1
    #: Raw human-game JSON directories (18xx.games exports), relative to the repo root.
    human_games_dirs: Tuple[str, ...] = ()
    #: Supervised-data LMDB (None until one is converted).
    lmdb: Optional[str] = None
    #: ``convert-generic``'s default for ``finished_only``: keep only human games whose record replays to the
    #: game's end in our engine (1867 and the 1822 family: the user's decision of 2026-11-13, "just for
    #: correctness"; 1830 keeps its unfinished games, as SL checkpoint 10's data did).
    supervised_finished_only: bool = False
    #: Start files per player count (``{n}``): post-opening human positions (1830 / 1867: the first Stock
    #: Round after the auction; the 1822 family, which opens with its bid-box Stock Round, 1846, which opens
    #: with its draft and then its first Stock Round, and 1871, which opens with its pile auction and then its first
    #: Stock Round: the end of that Stock Round, ``generic_play.opening_end_cut``), mid-game cuts (Stock Rounds 2-6).
    start_positions_template: Optional[str] = None
    midgame_positions_template: Optional[str] = None
    #: Eval defaults: the player count head-to-heads run at, and side A's seat counts at that table
    #: (4 players: 2v2 and 1v3 -- table composition changes results).
    eval_players: int = 4
    eval_a_seats: Tuple[int, ...] = (2, 1)
    #: Every player count the title trains and evaluates at.
    player_counts: Tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if not 2 <= self.min_players <= self.max_players <= MAX_SEATS:
            raise ValueError(f"{self.title}: player range {self.min_players}-{self.max_players} outside 2-{MAX_SEATS}")
        if not self.min_players <= self.eval_players <= self.max_players:
            raise ValueError(f"{self.title}: eval_players {self.eval_players} outside the player range")
        object.__setattr__(self, "player_counts", tuple(range(self.min_players, self.max_players + 1)))

    def check_players(self, num_players: int) -> int:
        n = int(num_players)
        if not self.min_players <= n <= self.max_players:
            raise ValueError(
                f"{self.title}: {n} players is outside the pipeline's range {self.min_players}-{self.max_players}"
            )
        return n

    def start_positions(self, num_players: int) -> Optional[str]:
        """The post-auction start file of a ``num_players`` game (None: no template)."""
        n = self.check_players(num_players)
        return self.start_positions_template.format(n=n) if self.start_positions_template else None

    def midgame_positions(self, num_players: int) -> Optional[str]:
        """The mid-game start file of a ``num_players`` game (None: no template)."""
        n = self.check_players(num_players)
        return self.midgame_positions_template.format(n=n) if self.midgame_positions_template else None

    def player_names(self, num_players: int) -> dict:
        """``{seat id: "Player k"}`` in seating order (self-play's naming)."""
        n = self.check_players(num_players)
        return {self.first_player_id + i: f"Player {i + 1}" for i in range(n)}

    def status(self) -> dict:
        """The engine's RL readiness for the title: ``layout_ready``, ``layout_kind``, ``encoder_ready``."""
        import engine_rs

        return dict(engine_rs.rl_title_status(self.title))

    def layout_ready(self) -> bool:
        """Whether the title has an RL action layout (index space + descriptors)."""
        return bool(self.status()["layout_ready"])

    # -- optional rules and rules combinations -------------------------------------------------------

    def canonical_rules(self, rules: Optional[Sequence[str]], strict: bool = True) -> Tuple[str, ...]:
        """``rules`` as the pipeline records and plays them: in :attr:`optional_rules` order, without
        duplicates or modifiers whose needed rule is absent (:attr:`rule_requires`: they change nothing).
        ``strict``: ValueError for a rule outside :attr:`optional_rules`; else such rules are kept, after the
        known ones, in their own order (the importers' measurement path, ``--allow-optional-rules``)."""
        given = [str(r) for r in (rules or ())]
        unknown = [r for r in dict.fromkeys(given) if r not in self.optional_rules]
        if unknown and strict:
            raise ValueError(
                f"{self.title}: optional rules {unknown} are not used by the pipeline ({self.optional_rules})"
            )
        present = set(given)
        needs = dict(self.rule_requires)
        known = tuple(r for r in self.optional_rules if r in present and needs.get(r, r) in present)
        return known + tuple(unknown)

    def rules_in_scope(self, rules: Optional[Sequence[str]]) -> bool:
        """Whether a recorded game's optional rules are all ones the pipeline imports and plays (its
        :attr:`optional_rules`, or an :attr:`import_rules` rule the game names itself: a site game played before a
        ruling, flagged with the engine's rule for its old reading)."""
        return all(str(r) in self.optional_rules or str(r) in self.import_rules for r in (rules or ()))

    def engine_rules(self, rules: Optional[Sequence[str]]) -> Tuple[str, ...]:
        """A followed game's optional rules as the engine plays them: its :attr:`optional_rules` canonical
        (:meth:`canonical_rules`, strict), then the :attr:`import_rules` it names itself (1822CA's
        ``small_mail_one_per_train`` on a site game played before the ruling). ValueError for any other rule."""
        given = [str(r) for r in (rules or ())]
        own = [r for r in given if r not in self.import_rules]
        return (self.canonical_rules(own) if own else ()) + tuple(r for r in self.import_rules if r in given)

    def played_rules(self, rules: Optional[Sequence[str]]) -> Tuple[str, ...]:
        """A recorded game's rules without the :attr:`import_rules` (what its rules combination is named by:
        :meth:`rules_name`)."""
        return tuple(str(r) for r in (rules or ()) if str(r) not in self.import_rules)

    def rules_name(self, rules: Optional[Sequence[str]]) -> str:
        """The combination name of ``rules`` (canonical, :meth:`canonical_rules` non-strict): ``"base"``, or the
        rules' short names (:data:`RULE_SHORT_NAMES`) joined by ``+`` -- 1822's ``"plus+nr+ss+th"``."""
        canon = self.canonical_rules(rules, strict=False)
        return "+".join(RULE_SHORT_NAMES.get(r, r) for r in canon) if canon else BASE_RULES

    def rules_from_name(self, name: str) -> Tuple[str, ...]:
        """The canonical rules of a combination name (:meth:`rules_name`'s inverse; full rule names are accepted
        too); ValueError for a rule the pipeline does not use."""
        name = str(name).strip()
        if name in ("", BASE_RULES):
            return ()
        by_short = {RULE_SHORT_NAMES.get(r, r): r for r in self.optional_rules}
        rules = [by_short.get(part, part) for part in name.split("+")]
        canon = self.canonical_rules(rules)
        if self.rules_name(canon) != self.rules_name(rules) or len(canon) != len(set(rules)):
            raise ValueError(f"{self.title}: rules combination {name!r} has a modifier without the rule it needs")
        return canon

    def default_rules_mix(self) -> dict:
        """``{combination name: weight}`` of :attr:`rules_mix` (``{"base": 1.0}`` when the title has none)."""
        return {str(k): float(v) for k, v in self.rules_mix} if self.rules_mix else {BASE_RULES: 1.0}

    def parse_rules_mix(self, spec) -> dict:
        """A rules mix from the command line or a config: None / ``"default"`` -> :meth:`default_rules_mix`;
        a dict ``{name: weight}``; or a string ``"name:weight,name:weight"`` / ``"name"`` (one combination).
        Names are checked (:meth:`rules_from_name`) and normalized; weights must be positive."""
        if spec is None or (isinstance(spec, str) and spec.strip() in ("", "default")):
            return self.default_rules_mix()
        if isinstance(spec, str):
            items = {}
            for part in spec.split(","):
                name, _, weight = part.strip().partition(":")
                items[name.strip()] = float(weight) if weight else 1.0
        else:
            items = {str(k): float(v) for k, v in dict(spec).items()}
        out: dict = {}
        for name, weight in items.items():
            if weight <= 0:
                raise ValueError(f"{self.title}: rules mix weight of {name!r} must be positive ({weight})")
            key = self.rules_name(self.rules_from_name(name))
            out[key] = out.get(key, 0.0) + weight
        return out


def _scrape(title: str) -> str:
    return f"human_games/scrape_2026_10/{title}"


TITLE_SPECS = {
    spec.title: spec
    for spec in (
        TitleSpec(
            title="1830",
            family="1830",
            min_players=2,
            max_players=6,
            optional_rules=_1830_OPTIONAL_RULES,
            human_games_dirs=("human_games/1830",),
            lmdb="human_games/lmdb_v6k",
            start_positions_template="human_games/start_positions_1830_{n}p_v2.jsonl",
            midgame_positions_template="human_games/midgame_positions_1830_{n}p_v2.jsonl",
        ),
        TitleSpec(
            title="1867",
            family="1867",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=NEW_TITLE_PLAYERS[1],
            human_games_dirs=("human_games/1867", _scrape("1867")),
            start_positions_template="human_games/start_positions_1867_{n}p.jsonl",
            midgame_positions_template="human_games/midgame_positions_1867_{n}p.jsonl",
            supervised_finished_only=True,
        ),
        TitleSpec(
            title="1822",
            family="1822",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=NEW_TITLE_PLAYERS[1],
            # 1822+ and the tax-haven variant (the user, 2026-11-14: "Yes 1822+ please"): imported, and played by
            # self-play / evals through the rules mix.
            optional_rules=_1822_OPTIONAL_RULES,
            rule_requires=_1822_RULE_REQUIRES,
            rules_mix=_1822_RULES_MIX,
            first_player_id=1001,
            human_games_dirs=("human_games/1822", _scrape("1822")),
            # v2: every rules combination, each line with its ``optional_rules`` (v1, base rules only: no suffix)
            start_positions_template="human_games/start_positions_1822_{n}p_v2.jsonl",
            midgame_positions_template="human_games/midgame_positions_1822_{n}p_v2.jsonl",
            supervised_finished_only=True,
        ),
        TitleSpec(
            title="1822PNW",
            family="1822",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=5,  # Ruby's range ends at 5
            first_player_id=1001,
            human_games_dirs=(_scrape("1822PNW"),),
            start_positions_template="human_games/start_positions_1822PNW_{n}p.jsonl",
            midgame_positions_template="human_games/midgame_positions_1822PNW_{n}p.jsonl",
            supervised_finished_only=True,
        ),
        TitleSpec(
            title="1822MX",
            family="1822",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=5,  # Ruby's range ends at 5
            first_player_id=1001,
            human_games_dirs=(_scrape("1822MX"),),
            start_positions_template="human_games/start_positions_1822MX_{n}p.jsonl",
            midgame_positions_template="human_games/midgame_positions_1822MX_{n}p.jsonl",
            supervised_finished_only=True,
        ),
        TitleSpec(
            title="1822CA",
            family="1822",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=NEW_TITLE_PLAYERS[1],
            # base rules; the human games replay with Ruby's small mail contracts (the engine's optional rule),
            # self-play plays the card as written (the user's ruling, 2026-12-19)
            import_rules=("small_mail_one_per_train",),
            first_player_id=1001,
            human_games_dirs=(_scrape("1822CA"),),
            start_positions_template="human_games/start_positions_1822CA_{n}p.jsonl",
            midgame_positions_template="human_games/midgame_positions_1822CA_{n}p.jsonl",
            supervised_finished_only=True,
        ),
        TitleSpec(
            title="1846",
            family="1846",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=5,  # Ruby's range is 3-5 (its 2-player variant is another title)
            # base rules only (first_ed / second_ed_co are not trained); the human games replay with Ruby's issue
            # timing (the engine's optional rule), self-play plays the printed default (rules 6.2)
            import_rules=("issue_until_dividends",),
            human_games_dirs=(_scrape("1846"),),
            start_positions_template="human_games/start_positions_1846_{n}p.jsonl",
            midgame_positions_template="human_games/midgame_positions_1846_{n}p.jsonl",
            supervised_finished_only=True,
        ),
        TitleSpec(
            title="The Old Prince 1871",  # its short name "1871" (TITLE_ALIASES) names its files
            family="1871",
            min_players=NEW_TITLE_PLAYERS[0],
            max_players=4,  # Ruby's range is 3-4
            # the code's rules (the pdf_* options at their defaults: the user, 2026-12-01); no import rule
            human_games_dirs=(_scrape("The_Old_Prince_1871"),),
            start_positions_template="human_games/start_positions_1871_{n}p.jsonl",
            midgame_positions_template="human_games/midgame_positions_1871_{n}p.jsonl",
            supervised_finished_only=True,
        ),
    )
}


@lru_cache(maxsize=None)
def _layout_metadata(title: str) -> Optional[Tuple[Tuple[str, str], ...]]:
    import engine_rs

    status = engine_rs.rl_title_status(title)
    if not status["layout_ready"]:
        return None
    from rl18xx.agent.alphazero.action_descriptors import action_descriptors

    d = action_descriptors(title)
    return (
        ("title", title),
        ("layout_kind", str(status["layout_kind"])),
        ("layout_version", d.version),
        ("layout_fingerprint", d.fingerprint),
    )


def layout_metadata(title: str) -> Optional[dict]:
    """The RL action layout a title's games, data and checkpoints are indexed with:
    ``{"title", "layout_kind", "layout_version", "layout_fingerprint"}`` (None for a title without a
    layout). Design step S1: written into records so a reader can tell which index space they use, not
    yet enforced by any reader."""
    title = title_spec(title).title  # ValueError for an unknown title; a short name resolved
    meta = _layout_metadata(title)
    return dict(meta) if meta is not None else None


def titles() -> Tuple[str, ...]:
    """Every title the pipeline knows, 1830 first."""
    return tuple(TITLE_SPECS)


def rules_name(title: str, rules: Optional[Sequence[str]]) -> str:
    """:meth:`TitleSpec.rules_name` of ``title`` (``"base"``, ``"plus+nr+ss+th"``, ...)."""
    return title_spec(title).rules_name(rules)


def draw_rules(mix: dict, rng, title: str) -> Tuple[str, ...]:
    """One game's optional rules drawn from a rules mix ``{combination name: weight}`` (``rng``: a
    ``random.Random``), canonical; a one-combination mix draws nothing from ``rng``."""
    spec = title_spec(title)
    names = sorted(mix)
    if len(names) == 1:
        return spec.rules_from_name(names[0])
    weights = [float(mix[k]) for k in names]
    return spec.rules_from_name(rng.choices(names, weights=weights, k=1)[0])


def title_spec(title: str) -> TitleSpec:
    """The spec of ``title`` (its engine name or short name, :func:`canonical_title`); ValueError for a title the
    pipeline does not know."""
    try:
        return TITLE_SPECS[canonical_title(title)]
    except KeyError:
        raise ValueError(f"unknown title {title!r}; known: {', '.join(TITLE_SPECS)}") from None


def new_game(
    title: str,
    num_players: int,
    *,
    optional_rules: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
    auction_unlock: bool = False,
    no_buyback_rule: Optional[bool] = None,
):
    """An empty game of ``title`` with ``num_players`` players named "Player 1".."Player N".

    1830: :func:`start_positions.new_game` (a ``RustGameAdapter``; the rule against train shuffling
    on unless ``no_buyback_rule`` is False; ``auction_unlock`` as given), with ``optional_rules`` (a
    subset of :attr:`TitleSpec.optional_rules`) when any are asked for. Other titles: the raw
    ``engine_rs.BaseGame`` from ``BaseGame.new_titled`` (``seed`` reaches the engine's RNG; the
    1830-only ``auction_unlock`` / ``no_buyback_rule`` raise ValueError if set), its ``optional_rules``
    canonical (:meth:`TitleSpec.canonical_rules`: 1822's inert modifiers dropped).
    """
    spec = title_spec(title)
    n = spec.check_players(num_players)
    rules = tuple(optional_rules or ())
    unknown = [r for r in rules if r not in spec.optional_rules]
    if unknown:
        raise ValueError(f"{spec.title}: optional rules {unknown} are not used by the pipeline ({spec.optional_rules})")
    if spec.title != "1830":
        rules = spec.canonical_rules(rules)

    if spec.title == "1830":
        from rl18xx.agent.alphazero.start_positions import new_game as new_1830_game

        buyback = True if no_buyback_rule is None else bool(no_buyback_rule)
        if not rules:
            return new_1830_game(n, auction_unlock=auction_unlock, no_buyback_rule=buyback)
        # Same construction as start_positions.new_game, with the rules.
        from engine_rs import BaseGame as RustGame

        from rl18xx.rust_adapter import RustGameAdapter

        game = RustGame(spec.player_names(n), list(rules))
        game.set_auction_unlock(auction_unlock)
        game.set_no_buyback_rule(buyback)
        return RustGameAdapter(game)

    if auction_unlock or no_buyback_rule:
        raise ValueError(f"{spec.title}: auction_unlock / no_buyback_rule are 1830 rule variants")
    import engine_rs

    return engine_rs.BaseGame.new_titled(spec.title, spec.player_names(n), list(rules) or None, seed)
