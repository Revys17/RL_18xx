"""1846's RL layout (``1846-v1``, kind "generator") through the Python surface: the layout, the state's legal
indices over 1846's legal-move generator, decode / apply by index (against ``process_action`` of the decoded dict),
price ranges, the logged action dicts, and the 1830 index path refusing the title. The exhaustive checks are the
in-crate fuzz (``rl::g1846::tests``) and ``scripts/g1846_completeness.py --index`` on the corpus.

Games are built with ``BaseGame.new_titled`` here; the pipeline's ``TitleSpec`` (3-5 players, base rules, the import
rule ``issue_until_dividends``), importer, starts and PG games are ``tests/agent/alphazero/test_generic_1846.py``.
"""

import json
import random

import pytest

import engine_rs
from rl18xx.agent.alphazero.action_descriptors import action_descriptors

pytestmark = pytest.mark.skipif("1846" not in engine_rs.supported_titles_py(), reason="engine lacks 1846")

# Pinned in engine-rs/src/rl/tests.rs too: (version, fingerprint, total).
LAYOUT = ("1846-v1", "a8c43a968b2bfa9e", 23106)

# The families each 18xx.games action type may index to.
FAMILIES = {
    "pass": {"Pass"},
    "bid": {"Draft"},
    "par": {"Par"},
    "buy_shares": {"BuyShares", "RedeemShares"},
    "sell_shares": {"SellShares", "IssueShares"},
    "buy_company": {"BuyCompany"},
    "assign": {"Assign"},
    "place_token": {"PlaceToken"},
    "lay_tile": {"LayTile"},
    "buy_train": {"BuyTrain.depot", "BuyTrain.pool", "BuyTrain.corp"},
    "discard_train": {"DiscardTrain"},
    "dividend": {"Dividend"},
    "run_routes": {"RunRoutes"},
    "bankrupt": {"Bankrupt"},
}
PRICED = {
    "BuyCompany": "company_purchase",
    "BuyTrain.corp": "train_transfer",
    "BuyTrain.corp.variant": "train_transfer",
}


def _game(players: int, seed: int, rules=None):
    return engine_rs.BaseGame.new_titled("1846", {i + 1: f"Player {i + 1}" for i in range(players)}, rules, seed)


def _snap(g) -> str:
    return g.g1846_snapshot()


def test_layout():
    d = action_descriptors("1846")
    assert (d.version, d.fingerprint, d.total) == LAYOUT
    assert (d.kind, d.price_units) == ("generator", "step")
    assert engine_rs.rl_title_status("1846") == {
        "title": "1846",
        "layout_ready": True,
        "layout_kind": "generator",
        "encoder_ready": False,
    }
    names = [b["name"] for b in d.blocks]
    assert names[:2] == ["Pass", "Draft"] and "LayTile" in names
    assert {b["name"]: b["price_kind"] for b in d.blocks if b["price_kind"]} == PRICED
    end = 0
    for b in d.blocks:
        assert b["offset"] == end
        end += b["size"]
    assert end == d.total
    assert list(d.vocab["train"]) == ["2", "4", "3/5", "5", "4/6", "6", "7/8"]
    draft = next(b for b in d.blocks if b["name"] == "Draft")
    assert d.describe(draft["offset"])["family"] == "Draft"
    pres = next(b for b in d.blocks if b["name"] == "BuyShares.president")
    assert d.describe(pres["offset"])["flags"] == ["president_cert"]
    var = next(b for b in d.blocks if b["name"] == "BuyTrain.corp.variant")
    row = d.describe(var["offset"])
    assert (row["family"], row["choice"], row["price_kind"]) == (
        "BuyTrain.corp",
        "train_variant:other",
        "train_transfer",
    )
    # The token encoder covers 1846 (version 4): its train-type tokens are the layout's train vocabulary.
    info = engine_rs.rl_spec_info("1846")
    trains = [n.split(":", 1)[1] for n in info["entity_names"] if n.startswith("train:")]
    assert trains == list(d.vocab["train"])


def test_the_pipeline_builds_1846_on_the_generator_path():
    """``titles.new_game`` gives the raw engine game (seats 1..N) on the generator path; the title's policy is
    RESTRICTED (a subset of the rules' set), and the human games' import rule is an engine option self-play never
    plays."""
    from rl18xx.agent.alphazero.titles import new_game, title_spec

    game = new_game("1846", 5, seed=2)
    assert isinstance(game, engine_rs.BaseGame) and [p.id for p in game.players] == [1, 2, 3, 4, 5]
    assert game.round.round_type == "Draft" and game.rl_mover() in (1, 2, 3, 4, 5)
    assert set(game.rl_legal_indices()) <= set(game.rl_legal_indices("rules"))
    assert "issue_until_dividends" in title_spec("1846").import_rules
    assert "issue_until_dividends" in engine_rs.BaseGame.new_titled(
        "1846", {1: "a", 2: "b", 3: "c"}, ["issue_until_dividends"], 1
    ).optional_rules


def test_the_1830_path_refuses_1846():
    game = _game(4, 1)
    for call in (
        lambda: game.factored_legal_indices(),
        lambda: game.apply_action_index(0, None),
        lambda: game.price_range_for_index(0),
    ):
        with pytest.raises(RuntimeError, match="generator"):
            call()


@pytest.mark.parametrize(
    "players,rules,policy",
    [(4, None, None), (3, ["first_ed"], "rules"), (5, ["second_ed_co", "issue_until_dividends"], None)],
)
def test_walk_by_index(players, rules, policy):
    """Indices are distinct and ascending, each descriptor's family fits its move, decode gives the move back at any
    price on its range, applying by index leaves the state ``process_action`` of the decoded dict leaves, and the
    game advances by index with the move's dict logged; the log replays in a fresh engine."""
    d = action_descriptors("1846")
    block_family = {b["name"]: b["family"] for b in d.blocks}
    rng = random.Random(players)
    game = _game(players, 46 + players, rules)
    seen = set()
    for _ in range(3000):
        if game.finished:
            break
        moves = json.loads(game.rl_legal_moves_json(policy))
        assert moves, "a state of the game with no move"
        idx = [m["index"] for m in moves]
        assert idx == sorted(set(idx)) and idx == game.rl_legal_indices(policy)
        # (the title's policy only removes moves)
        assert set(game.rl_legal_indices()) <= set(game.rl_legal_indices("rules"))
        for m in moves:
            fam = d.families[d.table[m["index"], d.col("family")]]
            assert fam == block_family[m["block"]], m
            assert fam in FAMILIES[m["wire"]["type"]], m
            assert (m["range"] is not None) == (m["block"] in PRICED), m
            seen.add(m["block"].split(":")[0])
        busy = [m for m in moves if m["wire"]["type"] not in ("pass", "bankrupt")]
        m = rng.choice(busy) if busy and rng.random() < 0.8 else rng.choice(moves)
        price = None
        if m["range"]:
            lo_p, hi_p, step = m["range"]
            assert tuple(m["range"]) == game.rl_price_range(m["index"], policy)
            price = lo_p + step * rng.randint(0, (hi_p - lo_p) // step)
            with pytest.raises(RuntimeError, match="outside the move's range"):
                game.rl_decode_index(m["index"], hi_p + step, policy)
        else:
            assert game.rl_price_range(m["index"], policy) is None
        wire = json.loads(game.rl_decode_index(m["index"], price, policy))
        expected = dict(m["wire"], **({"price": price} if price is not None else {}))
        assert wire == expected
        by_dict = game.pickle_clone()
        by_dict.process_action(dict(wire))
        game.rl_apply_index(m["index"], price, policy)
        assert game.raw_actions[-1] == expected
        assert _snap(game) == _snap(by_dict), m
    assert game.finished
    assert {"Pass", "Draft", "Par", "BuyShares", "LayTile", "RunRoutes", "BuyTrain.depot"} <= seen, seen
    with pytest.raises(RuntimeError, match="out of bounds"):
        game.rl_decode_index(d.total)

    # The logged dicts replay in a fresh engine.
    replay = _game(players, 46 + players, rules)
    for a in game.raw_actions:
        replay.process_action(dict(a))
    assert _snap(replay) == _snap(game)
