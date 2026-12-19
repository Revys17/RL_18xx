"""1822CA's small mail contracts (P24 / P25): the card as written by default, Ruby's reading as the engine's optional
rule ``small_mail_one_per_train`` (the user's ruling, 2026-12-19; ``docs/g1822_remaining_work.md`` "Small mail
contracts as written").

The card: "Pay phase-based rate of $10 (yellow)/$20 (green)/$30 (brown)/$40 (grey) to the treasury of the company. The
company must operate a train to claim the mail income." As written, once the company has run any train (an L / LP
too) every small contract it owns pays the rate; Ruby's CA ``mail_contract_bonus`` gives each contract a train of its
own (at most one small contract per route, and with fewer routes than contracts each route takes only the bigger of
a large bonus and the rate). Games played on Ruby replay as played with the rule: the replay harness adds it
(``RUBY_REPLAY_RULES``), so do the importer (``TitleSpec.import_rules``) and the bots for a site game that names it.

The game here is an anonymized 18xx.games export (scrape 264484, 3 players, finished; vendored with
scripts/vendor_ruby_fixture.py): in OR phase 7 GTP holds both small contracts and runs one 7-train, so Ruby pays $40
and the card $80. The CA fixtures (tests/fixtures/1822CA) never reach such a run: they replay the same either way.
"""

import gzip
import json
from pathlib import Path

import pytest

import engine_rs
from tests.title_replay_harness import RUBY_REPLAY_RULES, replay_game, ruby_replay_rules, supported_titles

RULE = "small_mail_one_per_train"
GAME = Path(__file__).parent / "fixtures" / "1822CA_games" / "small_mail_264484.json.gz"
FIXTURES = sorted((Path(__file__).parent / "fixtures" / "1822CA").glob("*.json"))

pytestmark = pytest.mark.skipif("1822CA" not in supported_titles(), reason="engine lacks 1822CA")


@pytest.fixture(scope="module")
def game() -> dict:
    return json.loads(gzip.decompress(GAME.read_bytes()))


def _states(game: dict, ruby_rules: bool) -> list:
    """Per filtered action: (index, type, entity, {corporation: cash}) of the position before it."""
    states = []

    def hook(rust, i, action):
        states.append((i, action.get("type"), action.get("entity"), {c.id: c.cash for c in rust.corporations}))

    replay_game(game, ruby_rules=ruby_rules, on_action=hook)
    return states


def test_the_rule_is_ca_only_and_the_harness_and_pipeline_agree():
    from rl18xx.agent.alphazero.titles import title_spec

    assert RUBY_REPLAY_RULES == {"1822CA": (RULE,)}
    assert title_spec("1822CA").import_rules == RUBY_REPLAY_RULES["1822CA"]
    assert title_spec("1822CA").optional_rules == ()  # self-play plays the card as written
    assert engine_rs.BaseGame.new_titled("1822CA", {1001: "a", 1002: "b", 1003: "c"}, [RULE], 1).optional_rules == [
        RULE
    ]
    for title in ("1822", "1822PNW", "1822MX"):
        with pytest.raises(ValueError):
            engine_rs.BaseGame.new_titled(title, {1001: "a", 1002: "b", 1003: "c"}, [RULE], 1)
    assert ruby_replay_rules({"title": "1822CA", "settings": {}}) == [RULE]
    assert ruby_replay_rules({"title": "1822CA", "settings": {"optional_rules": [RULE]}}) == [RULE]
    assert ruby_replay_rules({"title": "1822", "settings": {"optional_rules": ["plus_expansion"]}}) == [
        "plus_expansion"
    ]


def test_ruby_played_game_replays_as_played_with_the_rule(game):
    report = replay_game(game)  # the harness adds the rule
    assert report.finished and report.actions_applied == report.actions_total
    recorded = {p["name"]: int(game["result"][str(p["id"])]) for p in game["players"]}
    assert report.result == recorded


def test_without_the_rule_every_small_contract_pays(game):
    ruby, printed = _states(game, True), _states(game, False)
    assert len(ruby) == len(printed)  # both replay the whole game
    first = next(k for k in range(len(ruby)) if ruby[k][3] != printed[k][3])
    index, kind, entity, _ = ruby[first - 1]
    # the run's dividend: GTP holds P24 and P25 and ran one 7-train in phase 7 (grey, $40 each)
    assert (kind, entity) == ("dividend", "GTP")
    before, after = ruby[first][3], printed[first][3]
    diff = {c: (before[c], after[c]) for c in before if before[c] != after[c]}
    assert diff == {"GTP": (370, 410)}  # Ruby: one contract per train ($40); as written both ($80)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_the_ruby_fixtures_replay_the_same_either_way(path):
    fixture = json.loads(path.read_text())
    ruby, printed = replay_game(fixture), replay_game(fixture, ruby_rules=False)
    assert (ruby.actions_applied, ruby.finished, ruby.result) == (
        printed.actions_applied,
        printed.finished,
        printed.result,
    )
