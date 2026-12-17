"""1871's RL layout (``1871-v1``, kind "generator") through the Python surface: the layout, the state's legal
indices over 1871's legal-move generator, decode / apply by index (against ``process_action`` of the decoded dict,
the Union Bank's ``purchase_for`` / ``borrow_from`` and a company's ``entity_type`` included), price ranges, the
logged action dicts, the train key, and the 1830 index path refusing the title. The exhaustive checks are the
in-crate fuzz (``rl::g1871::tests``) and ``scripts/g1871_completeness.py`` on the corpus; the token encoder's 1871
tests are ``tests/agent/alphazero/test_generic_tokens.py`` and ``test_model_generic.py``.

Games are built with ``BaseGame.new_titled`` here (the code's rules: the printed-rules options off, as RL trains
and imports 1871); the pipeline's ``TitleSpec`` (3-4 players, the code's rules, the short name ``1871``), importer,
starts and PG games are ``tests/agent/alphazero/test_generic_1871.py``.
"""

import json
import random

import pytest

import engine_rs
from rl18xx.agent.alphazero.action_descriptors import action_descriptors

TITLE = "The Old Prince 1871"

pytestmark = pytest.mark.skipif(TITLE not in engine_rs.supported_titles_py(), reason="engine lacks 1871")

# Pinned in engine-rs/src/rl/tests.rs too: (version, fingerprint, total).
LAYOUT = ("1871-v1", "a0e7a4595aa6340e", 39370)

# The families each 18xx.games action type may index to.
FAMILIES = {
    "pass": {"Pass"},
    "offer": {"Offer"},
    "bid": {"Bid.company"},
    "par": {"Par"},
    "buy_shares": {"BuyShares", "ExchangeShares"},
    "sell_shares": {"SellShares", "IssueShares"},
    "split": {"Split"},
    "choose": {"Choose"},
    "buy_company": {"BuyCompany"},
    "place_token": {"PlaceToken"},
    "lay_tile": {"LayTile"},
    "buy_train": {"BuyTrain.depot", "BuyTrain.corp"},
    "purchase_train": {"BuyTrain.depot"},
    "discard_train": {"DiscardTrain"},
    "dividend": {"Dividend"},
    "run_routes": {"RunRoutes"},
    "bankrupt": {"Bankrupt"},
}
PRICED = {
    "Bid": "bid",
    "Choose.money": "amount",
    "BuyCompany": "company_purchase",
    "BuyTrain.corp": "train_transfer",
    "BuyTrain.corp.unran": "train_transfer",
}
# The key a priced move's price travels under in its dict.
PRICE_KEY = {"bid": "price", "buy_train": "price", "buy_company": "price", "choose": "choice"}


def _game(players: int, seed: int, rules=None):
    return engine_rs.BaseGame.new_titled(TITLE, {i + 1: f"Player {i + 1}" for i in range(players)}, rules, seed)


def _snap(g) -> str:
    return g.g1871_snapshot()


def test_layout():
    d = action_descriptors(TITLE)
    assert (d.version, d.fingerprint, d.total) == LAYOUT
    assert (d.kind, d.price_units) == ("generator", "step")
    assert engine_rs.rl_title_status(TITLE) == {
        "title": TITLE,
        "layout_ready": True,
        "layout_kind": "generator",
        "encoder_ready": False,
    }
    names = [b["name"] for b in d.blocks]
    assert names[:3] == ["Pass", "Offer", "Bid"] and names[-1] == "LayTile"
    assert {b["name"]: b["price_kind"] for b in d.blocks if b["price_kind"]} == PRICED
    end = 0
    for b in d.blocks:
        assert b["offset"] == end
        end += b["size"]
    assert end == d.total
    assert list(d.vocab["train"]) == ["2H", "3H", "4H", "5H", "6H", "2+", "3+", "4+", "7", "D"]
    assert list(d.vocab["company"])[-7:] == ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
    offer = next(b for b in d.blocks if b["name"] == "Offer")
    assert d.describe(offer["offset"])["family"] == "Offer"
    ub = next(b for b in d.blocks if b["name"] == "BuyShares.ub")
    assert d.describe(ub["offset"])["via"] == "UB"
    unran = next(b for b in d.blocks if b["name"] == "DiscardTrain.unran")
    assert d.describe(unran["offset"])["flags"] == ["unran_train"]
    money = next(b for b in d.blocks if b["name"] == "Choose.money")
    row = d.describe(money["offset"])
    assert (row["family"], row["choice"], row["price_kind"]) == ("Choose", "split:money", "amount")
    split = next(b for b in d.blocks if b["name"] == "Split")
    assert d.describe(split["offset"])["family"] == "Split"
    # The token encoder covers 1871 (version 5): its entity tokens are the layout's vocabularies.
    info = engine_rs.rl_spec_info(TITLE)
    trains = [n.split(":", 1)[1] for n in info["entity_names"] if n.startswith("train:")]
    companies = [n.split(":", 1)[1] for n in info["entity_names"] if n.startswith("company:")]
    assert trains == list(d.vocab["train"]) and companies == list(d.vocab["company"])


def test_the_pipeline_builds_1871_on_the_generator_path():
    """``titles.new_game`` gives the raw engine game (seats 1..N, the Union Bank no seat) on the generator path, by the
    engine name or the short name; the title's policy is RESTRICTED (a subset of the rules' set); the pipeline plays
    the code's rules (no optional rule, no import rule)."""
    from rl18xx.agent.alphazero.titles import new_game, title_spec

    game = new_game("1871", 4, seed=2)
    assert isinstance(game, engine_rs.BaseGame) and game.title == TITLE
    assert [p.id for p in game.players] == [1, 2, 3, 4]
    assert game.round.round_type == "Auction" and game.rl_mover() in (1, 2, 3, 4)
    assert set(game.rl_legal_indices()) <= set(game.rl_legal_indices("rules"))
    spec = title_spec(TITLE)
    assert spec.player_counts == (3, 4) and spec.optional_rules == () and spec.import_rules == ()
    with pytest.raises(ValueError, match="not used by the pipeline"):
        new_game(TITLE, 3, optional_rules=["pdf_km_revenue"])


def test_the_1830_path_refuses_1871():
    game = _game(4, 1)
    for call in (
        lambda: game.factored_legal_indices(),
        lambda: game.apply_action_index(0, None),
        lambda: game.price_range_for_index(0),
    ):
        with pytest.raises(RuntimeError, match="generator"):
            call()


@pytest.mark.parametrize("players,policy,seed", [(3, None, 1), (4, "rules", 2), (3, "rules", 3), (4, None, 4)])
def test_walk_by_index(players, policy, seed):
    """Indices are distinct and ascending, each descriptor's family fits its move, decode gives the move back at any
    price on its range, applying by index leaves the state ``process_action`` of the decoded dict leaves, and the
    game advances by index with the move's dict logged; the log replays in a fresh engine."""
    d = action_descriptors(TITLE)
    block_family = {b["name"]: b["family"] for b in d.blocks}
    rng = random.Random(1871 + seed)
    game = _game(players, 71 + seed)
    seen = set()
    for _ in range(4000):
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
            if m["block"].endswith(".ub"):
                assert m["wire"]["entity"] == -1 or m["wire"].get("purchase_for") == -1, m
            if m["wire"]["type"] in ("buy_train", "discard_train"):
                key = game.rl_g1871_train_key(m["wire"]["train"])
                assert key is not None and key[1] == m["wire"]["train"].rpartition("-")[0]
                # (the depot's trains never ran: one block)
                assert key[0] == "depot" or key[2] == m["block"].endswith(".unran"), (m, key)
            seen.add(m["block"])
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
        expected = dict(m["wire"], **({PRICE_KEY[m["wire"]["type"]]: price} if price is not None else {}))
        assert wire == expected
        by_dict = game.pickle_clone()
        by_dict.process_action(dict(wire))
        game.rl_apply_index(m["index"], price, policy)
        assert game.raw_actions[-1] == expected
        assert _snap(game) == _snap(by_dict), m
    assert game.finished
    assert {"Pass", "Offer", "Bid", "Par", "BuyShares", "LayTile", "RunRoutes", "BuyTrain.depot"} <= seen, seen
    with pytest.raises(RuntimeError, match="out of bounds"):
        game.rl_decode_index(d.total)
    assert game.rl_g1871_train_key("no-such-train") is None

    # The logged dicts replay in a fresh engine.
    replay = _game(players, 71 + seed)
    for a in game.raw_actions:
        replay.process_action(dict(a))
    assert _snap(replay) == _snap(game)
