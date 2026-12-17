"""1822 family: a Route step skips where Ruby's does when it LOADS a game.

The server rebuilds the state for every next action by loading the stored actions (``@game.loading``), and a load
skips the live-only checks -- a lay's ``legal_tile_rotation?`` and ``check_track_restrictions!``, token and merger
connectivity -- with the graphs they compute. A graph computed there latched ``Graph#route_info`` (a purchase-grade
route survives ``Graph#clear``), so the engine kept a Route step the next load skipped.

The fixture is 1822CA dev-site bot game 1359 (all-bot seats, anonymized "Player N"): minor 6 (home AG13, whose
preprinted city and town made a purchase-grade route) had exchanged its L for a 2 the OR before; its first lay,
#6 rot 4 on AG13, leaves it no route. Ruby (loading) skips Route, Dividend's skip! withholds (price 80 -> 70) and
Buy Trains blocks; the engine had kept Route (its only move an empty run_routes, which Ruby refuses: "Blocking step
Buy Trains cannot process action run_routes"). The fixture is the game without that run_routes; it replays end to
end in Ruby HEAD loading mode and in the engine with the recorded scores (tests/test_g1822ca_fixture_replay.py).
"""

import json
from pathlib import Path

import pytest

from tests.title_replay_harness import replay_game, supported_titles

FIXTURE = Path(__file__).parent / "fixtures" / "1822CA" / "bots_1359_no_route_after_lay.json"
LAY = 792  # the filtered index of minor 6's lay on AG13 (file id 793)

pytestmark = pytest.mark.skipif("1822CA" not in supported_titles(), reason="engine lacks 1822CA")


class _Stop(Exception):
    pass


def _game_at(index: int):
    """The engine game before filtered action ``index``."""
    held = {}

    def on_action(rust, i, _action):
        if i == index:
            held["game"] = rust
            raise _Stop

    with pytest.raises(_Stop):
        replay_game(json.loads(FIXTURE.read_text()), on_action=on_action)
    return held["game"]


def test_lay_leaving_no_route_skips_route_and_dividend():
    g = _game_at(LAY)
    before = json.loads(g.g1822_snapshot())
    assert before["step"] == "Track" and before["ent"] == "6"
    assert before["corps"]["6"]["tr"] == ["2"] and before["corps"]["6"]["p"] == 80
    # the map before the lay has a purchase-grade route (AG13's city and town): the latch the lay's rotation check
    # used to set
    assert g.g1822_graph_debug("6")[0]
    assert not g.g1822_route_latched("6")

    g.process_action({"type": "lay_tile", "entity": "6", "entity_type": "corporation", "hex": "AG13", "tile": "6-4",
                      "rotation": 4})
    after = json.loads(g.g1822_snapshot())
    assert not g.g1822_graph_debug("6")[0]
    assert not g.g1822_route_latched("6")
    # Route skipped, Dividend's skip! withheld (no revenue: the price moves left), Buy Trains blocks
    assert after["step"] == "BuyTrain" and after["ent"] == "6"
    assert after["corps"]["6"]["p"] == 70
    assert after["corps"]["6"]["cash"] == before["corps"]["6"]["cash"]
    assert sorted(g.g1822_legal_types()) == ["buy_train", "pass"]
    with pytest.raises(Exception, match="Blocking step BuyTrain cannot process action run_routes"):
        g.process_action({"type": "run_routes", "entity": "6", "entity_type": "corporation", "routes": [],
                          "extra_revenue": 0, "subsidy": 0})
    # (a refused action leaves the game as it was)
    assert json.loads(g.g1822_snapshot()) == after
