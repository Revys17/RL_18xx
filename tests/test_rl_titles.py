"""``titles.py``: per-title specs and the one game factory (1830 unchanged, new titles raw Rust)."""

import json

import pytest

import engine_rs
from rl18xx.agent.alphazero import start_positions
from rl18xx.agent.alphazero.titles import (
    TITLE_ALIASES,
    TITLE_SPECS,
    TitleSpec,
    canonical_title,
    layout_metadata,
    new_game,
    short_title,
    title_spec,
    titles,
)
from rl18xx.rust_adapter import RustGameAdapter

NEW_TITLES = ("1867", "1822", "1822PNW", "1822MX", "1822CA", "1846", "The Old Prince 1871")
T1871 = "The Old Prince 1871"

# Rules titles: the engine plays and replays them, but they are not in the RL registry and the pipeline has no
# spec for them until bots are wanted (engine-rs `title::rules_titles`; docs/RUST_PORT_1817_1871_1846.md §0.1).
# 1846 left them on 2026-12-17 (layout 1846-v1, encoder v4, its TitleSpec), and 1871 the same day (layout 1871-v1,
# encoder v5, its TitleSpec).
RULES_ONLY_TITLES = {"1817"}


def test_every_engine_title_has_a_spec():
    assert set(titles()) == set(engine_rs.supported_titles_py()) - RULES_ONLY_TITLES
    assert titles()[0] == "1830"
    with pytest.raises(ValueError, match="unknown title"):
        title_spec("1899")


def test_title_names_and_the_short_name():
    """A title is its engine name; 1871's short name (files, recipes, command lines) maps to it in one place."""
    assert TITLE_ALIASES == {"1871": T1871}
    assert canonical_title("1871") == T1871 and canonical_title(T1871) == T1871 and canonical_title("1846") == "1846"
    assert short_title(T1871) == short_title("1871") == "1871" and short_title("1822CA") == "1822CA"
    assert title_spec("1871") is title_spec(T1871) and title_spec("1871").title == T1871
    assert set(TITLE_ALIASES.values()) <= set(titles()) and not set(TITLE_ALIASES) & set(titles())
    assert layout_metadata("1871") == layout_metadata(T1871)
    assert new_game("1871", 3, seed=1).title == T1871


def test_player_ranges_follow_the_user_decisions():
    """3-6 players for new titles (1830: 2-6), within each title's own range: 1822PNW, 1822MX and 1846
    have no 6-player game in Ruby, 1871 neither a 5-player one."""
    assert title_spec("1830").player_counts == (2, 3, 4, 5, 6)
    for title in NEW_TITLES:
        spec = title_spec(title)
        want = (3, 4, 5) if title in ("1822PNW", "1822MX", "1846") else (3, 4) if title == T1871 else (3, 4, 5, 6)
        assert spec.player_counts == want, title
        assert spec.eval_players == 4 and spec.eval_a_seats == (2, 1)
        with pytest.raises(ValueError, match="outside the pipeline's range"):
            new_game(title, 2)
        with pytest.raises(ValueError, match="outside the pipeline's range"):
            new_game(title, spec.max_players + 1)
        # The engine accepts every count the pipeline uses.
        for n in spec.player_counts:
            assert len(new_game(title, n).players) == n
    with pytest.raises(ValueError):
        TitleSpec(title="X", family="X", min_players=1, max_players=4)
    with pytest.raises(ValueError):
        TitleSpec(title="X", family="X", min_players=3, max_players=6, eval_players=2)


def test_1830_optional_rules_are_the_importers():
    from rl18xx.agent.alphazero.pretraining import ENGINE_OPTIONAL_RULES

    assert set(title_spec("1830").optional_rules) == set(ENGINE_OPTIONAL_RULES)
    for title in NEW_TITLES:
        if title == "1822":  # 1822+ and the tax haven (the user, 2026-11-14): imported and played (a rules mix)
            assert title_spec(title).optional_rules == (
                "plus_expansion", "plus_expansion_no_removals", "plus_expansion_single_stack", "tax_haven_multiple"
            )  # (engine-rs/src/title/g1822.rs OPTIONAL_RULES)
            assert title_spec(title).rules_mix
            continue
        assert title_spec(title).optional_rules == (), "the other new titles train on the base rules"
        assert title_spec(title).default_rules_mix() == {"base": 1.0}
        # 1846's human games replay under Ruby's issue timing, 1822CA's under Ruby's small mail contracts (engine
        # rules self-play never plays)
        want = {"1846": ("issue_until_dividends",), "1822CA": ("small_mail_one_per_train",)}.get(title, ())
        assert title_spec(title).import_rules == want, title
    with pytest.raises(ValueError, match="not used by the pipeline"):
        new_game("1846", 4, optional_rules=["issue_until_dividends"])  # imported, never played
    with pytest.raises(ValueError, match="not used by the pipeline"):
        new_game("1846", 4, optional_rules=["first_ed"])
    with pytest.raises(ValueError, match="not used by the pipeline"):
        new_game("1822CA", 4, optional_rules=["small_mail_one_per_train"])  # imported, never played


def test_import_rules_in_scope_and_followed():
    """A game naming an import rule itself (a site game begun before a ruling) is in scope and followed under it
    (``engine_rules``: canonical optional rules, then the import rules it names); its rules combination is its own."""
    ca = title_spec("1822CA")
    assert ca.rules_in_scope(["small_mail_one_per_train"]) and not ca.rules_in_scope(["plus_expansion"])
    assert ca.engine_rules(["small_mail_one_per_train"]) == ("small_mail_one_per_train",)
    assert ca.engine_rules([]) == () and ca.played_rules(["small_mail_one_per_train"]) == ()
    with pytest.raises(ValueError, match="not used by the pipeline"):
        ca.engine_rules(["small_mail_one_per_train", "plus_expansion"])
    plus = title_spec("1822")
    assert plus.engine_rules(["plus_expansion_single_stack", "plus_expansion"]) == (
        "plus_expansion", "plus_expansion_single_stack"
    )
    assert plus.engine_rules(["plus_expansion_single_stack"]) == ()  # a modifier without 1822+ (canonical)
    assert title_spec("1846").engine_rules(["issue_until_dividends"]) == ("issue_until_dividends",)


def test_1822_optional_rules_reach_the_engine():
    rules = ["plus_expansion", "plus_expansion_no_removals", "plus_expansion_single_stack", "tax_haven_multiple"]
    assert list(new_game("1822", 4, optional_rules=rules, seed=3).optional_rules) == rules
    # a modifier without 1822+ does nothing: dropped (canonical rules)
    assert list(new_game("1822", 4, optional_rules=["plus_expansion_single_stack"], seed=3).optional_rules) == []
    with pytest.raises(ValueError, match="not used by the pipeline"):
        new_game("1822PNW", 4, optional_rules=["remove_three_ls"])


def test_data_paths():
    spec = title_spec("1830")
    for n in spec.player_counts:
        assert spec.start_positions(n) == start_positions.default_start_positions(n)
        assert spec.midgame_positions(n) == start_positions.default_midgame_positions(n)
    assert title_spec("1867").start_positions(5) == "human_games/start_positions_1867_5p.jsonl"
    assert "human_games/scrape_2026_10/1867" in title_spec("1867").human_games_dirs
    with pytest.raises(ValueError):
        title_spec("1867").start_positions(2)


def _state(game):
    """A comparable snapshot of a fresh game: seating, cash, round, legal moves, the rule switch."""
    return (
        [(p.id, p.name, p.cash) for p in game.players],
        game.round.round_type,
        game.factored_legal_indices(),
        game.no_buyback_rule,
    )


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_1830_games_are_built_as_before(n):
    game = new_game("1830", n)
    old = start_positions.new_game(n)
    assert isinstance(game, RustGameAdapter)
    assert _state(game._game) == _state(old._game)
    assert game._game.no_buyback_rule and not game._game.auction_unlock
    # The 1830 knobs pass through.
    assert new_game("1830", n, no_buyback_rule=False)._game.no_buyback_rule is False
    assert new_game("1830", n, auction_unlock=True)._game.auction_unlock is True


def test_1830_optional_rules_reach_the_engine():
    game = new_game("1830", 4, optional_rules=["optional_6_train"])
    assert game._game.optional_rules == ["optional_6_train"]
    assert game._game.no_buyback_rule
    with pytest.raises(ValueError, match="not used by the pipeline"):
        new_game("1830", 4, optional_rules=["no_such_rule"])


@pytest.mark.parametrize("title", NEW_TITLES)
@pytest.mark.parametrize("n", [3, 5])
def test_new_titles_build_raw_rust_games(title, n):
    n = min(n, title_spec(title).max_players)  # (1871: 3-4)
    game = new_game(title, n, seed=7)
    assert isinstance(game, engine_rs.BaseGame)
    assert game.title == title
    spec = title_spec(title)
    assert [(p.id, p.name) for p in game.players] == list(spec.player_names(n).items())
    with pytest.raises(ValueError, match="1830 rule variants"):
        new_game(title, n, auction_unlock=True)
    with pytest.raises(ValueError, match="1830 rule variants"):
        new_game(title, n, no_buyback_rule=True)
    # 1867 and the 1822 family have generator layouts.
    assert spec.layout_ready()
    assert spec.status() == {
        "title": title,
        "layout_ready": True,
        "layout_kind": "generator",
        "encoder_ready": False,
    }


@pytest.mark.parametrize("title", NEW_TITLES)
def test_new_title_games_step_through_their_generators(title):
    """A new title's game from the factory is driven by its own generator (wire dicts)."""
    game = new_game(title, 4, seed=3)
    moves_json = {
        "1867": game.g1867_legal_moves_json,
        "1846": game.g1846_legal_moves_json,
        T1871: game.g1871_legal_moves_json,
    }.get(title, getattr(game, "g1822_legal_moves_json"))
    for _ in range(25):
        if game.finished:
            break
        moves = json.loads(moves_json())
        assert moves, f"{title}: no legal moves"
        game.process_action(moves[0]["wire"])
    assert len(game.raw_actions) >= 25 or game.finished


def test_1830_status():
    spec = title_spec("1830")
    assert spec.layout_ready()
    assert spec.status() == {"title": "1830", "layout_ready": True, "layout_kind": "factored", "encoder_ready": True}
    assert set(TITLE_SPECS) == set(titles())


def test_layout_metadata():
    """The layout a title's records are indexed with (design S1: written, not enforced)."""
    assert layout_metadata("1830") == {
        "title": "1830",
        "layout_kind": "factored",
        "layout_version": "1830-v1",
        "layout_fingerprint": "e721aa6520116e2a",
    }
    meta = layout_metadata("1867")
    assert meta["layout_kind"] == "generator" and meta["layout_version"] == "1867-v1"
    assert meta["layout_fingerprint"] == engine_rs.rl_layout_info("1867")["fingerprint"]
    for title in ("1822", "1822PNW", "1822MX", "1822CA", "1846", T1871):
        meta = layout_metadata(title)
        assert meta["layout_kind"] == "generator" and meta["layout_version"] == f"{short_title(title)}-v1"
        assert meta["layout_fingerprint"] == engine_rs.rl_layout_info(title)["fingerprint"]
    with pytest.raises(ValueError):
        layout_metadata("1899")


def test_game_records_carry_the_title_and_layout():
    from rl18xx.agent.alphazero.game_records import make_game_record

    # 1830 records are unchanged: no layout key, the 1830 title.
    r30 = make_game_record([{"type": "pass", "entity": 1}], 4, meta={"name": "x"})
    assert r30["title"] == "1830" and "layout" not in r30["rl18xx"]
    assert [p["id"] for p in r30["players"]] == [1, 2, 3, 4] and r30["settings"]["seed"] == 0
    r67 = make_game_record([], 5, title="1867", seed=9)
    assert r67["title"] == "1867" and r67["settings"]["seed"] == 9
    assert r67["rl18xx"]["layout"] == layout_metadata("1867")
    assert [p["name"] for p in r67["players"]] == [f"Player {i}" for i in range(1, 6)]
    r22 = make_game_record([], 3, title="1822")
    assert r22["rl18xx"]["layout"] == layout_metadata("1822") and r22["players"][0]["id"] == 1001
    r46 = make_game_record([], 5, title="1846", seed=4)
    assert r46["rl18xx"]["layout"] == layout_metadata("1846") and [p["id"] for p in r46["players"]] == [1, 2, 3, 4, 5]
    r71 = make_game_record([], 4, title=T1871, seed=4)
    assert r71["title"] == T1871 and r71["rl18xx"]["layout"] == layout_metadata(T1871)
    assert [p["id"] for p in r71["players"]] == [1, 2, 3, 4]
