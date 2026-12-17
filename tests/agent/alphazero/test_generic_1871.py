"""1871 ("The Old Prince 1871", short name ``1871``) on the title-generic pipeline: the title's names, the human-game
importer (``generic_import_1871``), records, dataset and loader, the pile-auction opening (the auction and the first
Stock Round: human starts are where that Stock Round ends, mid-game cuts at later Stock Rounds), the Union Bank's owner
as the mover in the value targets, and 1871 games played by the PG worker.

Importer, on the vendored fixtures (``tests/fixtures/1871``, ``1871_games``; the code's rules): every kept label is the
one index the human action matches among the rules' moves (step 1's index completeness,
``scripts/g1871_completeness.py``, counts equal game by game), the legal list is the title policy's, matching on the
policy's list equals matching on the rules' list, decode gives the human move back, price targets lie in their ranges
(the auction's bids, the split's money, the Hunslet, another corporation's train), auto-actions are not decisions,
outcomes are in seating order (seats 1..N), the Union Bank's moves are its owner's, out-of-scope games (player counts,
the printed-rules options, status, title) and unfinished ones are dropped and counted.
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

engine_rs = pytest.importorskip("engine_rs")

from rl18xx.agent.alphazero import generic_data as gd  # noqa: E402
from rl18xx.agent.alphazero import generic_import_1871 as gi71  # noqa: E402
from rl18xx.agent.alphazero import generic_play as gp  # noqa: E402
from rl18xx.agent.alphazero import model_generic as mg  # noqa: E402

TITLE = "The Old Prince 1871"
pytestmark = pytest.mark.skipif(TITLE not in engine_rs.supported_titles_py(), reason="engine lacks 1871")

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
# Finished games of the code's rules (their ids, which seed the games, are kept): the Ruby fixtures (3p: the final
# phase, a split, the Hunslet, an issue, the Union Bank's purchases; 4p: a bankruptcy, a split), and a 4-player scrape
# game with a split and exchanges during it.
GAMES = {
    "final": "1871/1871_game_end_final_phase.json",  # 3 players
    "bankrupt": "1871/1871_game_end_bankrupt.json",  # 4 players
    "split": "1871_games/split_exchange_256132.json.gz",  # 4 players
}
SMALL = dict(
    d_model=32, num_heads=4, hex_layers=1, entity_layers=1, fusion_layers=1, d_trunk=64, trunk_blocks=1,
    d_head=32, d_edge=8, d_cond=16, d_id=8,
)  # fmt: skip


def load_fixture(name: str) -> dict:
    path = FIXTURES / name
    return json.loads(gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text())


class _Checking(gi71.Importer1871):
    """Also matches every decision on the rules' list and counts disagreements with the importer."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.same = self.differ = 0

    def match(self, state, action, legal_indices):
        out = super().match(state, action, legal_indices)
        g = self.raw(state)
        hits = gi71.matching_indexed(g, action, json.loads(g.rl_legal_moves_json("rules")))
        ref = int(hits[0]["index"]) if len(hits) == 1 else None
        got = out[0] if out[1] == "ok" else (ref if out[1] == "policy" else None)
        if got == ref:
            self.same += 1
        else:
            self.differ += 1
        return out


@pytest.fixture(scope="module")
def records():
    """Each test game converted by a checking importer."""
    out = {}
    for key, name in GAMES.items():
        importer = _Checking()
        record, stats = gd.convert_game(load_fixture(name), importer)
        assert record is not None, stats
        out[key] = (record, stats, importer)
    return out


# ---------------------------------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------------------------------


def test_registered():
    from rl18xx.agent.alphazero.titles import TITLE_ALIASES, short_title, title_spec

    spec = title_spec("1871")
    assert spec is title_spec(TITLE) and spec.title == TITLE and TITLE_ALIASES["1871"] == TITLE
    assert short_title(TITLE) == "1871" and spec.family == "1871"
    assert spec.player_counts == (3, 4) and spec.first_player_id == 1 and spec.eval_players == 4
    assert spec.optional_rules == () and spec.import_rules == () and spec.default_rules_mix() == {"base": 1.0}
    assert spec.supervised_finished_only
    assert spec.start_positions(4) == "human_games/start_positions_1871_4p.jsonl"
    assert spec.midgame_positions(3) == "human_games/midgame_positions_1871_3p.jsonl"
    assert spec.human_games_dirs == ("human_games/scrape_2026_10/The_Old_Prince_1871",)
    for name in ("1871", TITLE):
        importer = gd.importer_for(name)
        assert isinstance(importer, gi71.Importer1871) and importer.title == TITLE
        play = gp.title_play(name)
        assert isinstance(play, gp.GeneratorTitlePlay) and play.method == "g1871_legal_moves_json"
        assert play.title == TITLE and play.generator_layout
        assert gp.opening_rounds(name) == {"Auction", "Stock"} and gp.opening_ends_after_sr1(name)
    assert gd.importer_for("1871", allow_optional_rules=True).allow_optional_rules
    assert not gp.opens_with_stock_round(TITLE)  # (the 1822 family's all-pass opening ending is not 1871's)
    assert gp.opening_rounds("1846") == {"Draft", "Stock"} and gp.opening_rounds("1867") is None


def test_opening_done_recognises_the_pile_auction():
    """A fresh 1871 game is in its auction (round type ``Auction``); the opening is done only past the first Stock
    Round (OR1). The pile auction is the only Auction round of the game."""
    raw = gp.raw_game(gp.new_title_game("1871", 4, seed=5))
    assert raw.round.round_type == "Auction" and not gp.opening_done(TITLE, raw)
    play = gp.title_play(TITLE)
    rng = random.Random(0)
    seen = []
    while not gp.opening_done(TITLE, raw):
        seen.append(raw.round.round_type)
        move = rng.choice(play.generator_moves(raw))
        raw.process_action(dict(move["wire"]))
    assert raw.round.round_type == "Operating" and seen[0] == "Auction" and seen[-1] == "Stock"
    assert set(seen) == {"Auction", "Stock"} and seen.index("Stock") > 0
    assert "Auction" not in seen[seen.index("Stock") :]


def test_choose_money_is_applied_as_its_choice():
    """The split's money (``Choose.money``, price kind ``amount``) travels as the ``choose`` action's ``choice``:
    ``TitlePlay.apply`` at a price leaves the state ``rl_apply_index`` leaves at that price."""
    assert gp.price_field({"type": "choose"}) == "choice" and gp.price_field({"type": "bid"}) == "price"
    assert gp.price_field({"type": "payoff_player_debt_partial"}) == "amount"
    game = load_fixture(GAMES["final"])
    importer = gi71.Importer1871()
    actions, _ = importer.load(game)
    raw = gd.new_engine_game(TITLE, importer.players(game), [], importer.seed(game))
    play = gp.title_play(TITLE)
    applied = 0
    for action in actions:
        legal = play.legal(raw)
        fams = mg.vocab()["families"]
        for k in range(len(legal)):
            if fams[int(legal.rows[k, mg.C_FAMILY])] == "Choose" and play.open_price(legal, k):
                lo, hi, _ = (int(x) for x in legal.price_range[k])
                for price in (lo, hi, (lo + hi) // 2):
                    a, b = raw.pickle_clone(), raw.pickle_clone()
                    play.apply(a, legal, k, price)
                    b.rl_apply_index(int(legal.indices[k]), price)
                    assert a.g1871_snapshot() == b.g1871_snapshot()
                    assert a.raw_actions[-1]["choice"] == price
                    applied += 1
        raw.process_action(action)
    assert applied >= 3


# ---------------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------------


def test_policy_list_matching_equals_rules_matching(records):
    """The importer matches non-policy action types on the title policy's list (one generator run per decision):
    the same label as matching every decision on the rules' list."""
    for key, (record, stats, importer) in records.items():
        assert importer.differ == 0 and importer.same == gd.record_decisions(record) + sum(
            sum(v.values()) for k, v in stats.items() if k in ("policy", "unmatched") or k.startswith("replay_only:")
        ), key


@pytest.mark.parametrize("key", list(GAMES))
def test_counts_equal_index_completeness(key, records):
    """Kept labels and skips are step 1's index-level completeness, decision for decision (the completeness script also
    matches the recorded auto-actions, which the importer applies as non-decisions)."""
    import collections

    import scripts.g1871_completeness as gc

    record, stats, _ = records[key]
    audit: collections.Counter = collections.Counter()
    misses: list = []
    gc.check_game(load_fixture(GAMES[key]), audit, misses, False, [])
    autos = stats.get("not_decision", {}).get("auto", 0)
    policy = sum(stats.get("policy", {}).values())
    assert audit["index_missing"] == audit["index_ambiguous"] == audit["replay_errors"] == 0, misses
    assert audit["index_decode_mismatch"] == 0
    assert audit["index_exact"] == gd.record_decisions(record) + policy + autos == stats["positions"] + policy + autos
    assert audit["index_policy"] == policy
    assert sum(stats.get("ambiguous", {}).values()) == sum(stats.get("unmatched", {}).values()) == 0
    assert not any(k.startswith("replay_only:") for k in stats)
    assert stats["positions"] + policy + autos == stats["actions"]


@pytest.mark.parametrize("key", list(GAMES))
def test_labels_are_the_one_matching_index(key, records):
    """At kept decisions: the stored legal list is the title policy's, the human action matches exactly one of the
    rules' indexed moves, that index is the label, and decoding it gives the human move back."""
    record, _, _ = records[key]
    assert record["optional_rules"] == [] and record["rules"] == "base" and record["title"] == TITLE
    actions = json.loads(record["actions"])
    offsets = record["legal_offsets"]
    for k, game in gd.replay(record, range(0, gd.record_decisions(record), 3)):
        lo, hi = offsets[k], offsets[k + 1]
        la = mg.legal_actions(game)
        assert la.indices.tolist() == record["legal_indices"][lo:hi].tolist()
        assert np.array_equal(la.price_range, record["legal_price_range"][lo:hi])
        human = actions[int(record["action_pos"][k])]
        hits = gi71.matching_indexed(game, human, json.loads(game.rl_legal_moves_json("rules")))
        assert [h["index"] for h in hits] == [int(record["chosen_index"][k])]
        assert la.indices[int(record["target"][k])] == record["chosen_index"][k]
        price = int(record["price"][k]) if record["price"][k] >= 0 else None
        if human["type"] != "run_routes":
            # decode gives the matched row back at the human's price, and that move is the human's
            wire = json.loads(game.rl_decode_index(int(record["chosen_index"][k]), price, "rules"))
            key_ = gi71.PRICE_KEY.get(human["type"])
            assert wire == dict(hits[0]["wire"], **({key_: price} if price is not None else {}))
            row = {"wire": wire, "range": hits[0]["range"]}
            assert gi71.index_matches(game, gi71.snapshot_for(game, human), row, human)


def test_price_targets_in_range(records):
    seen, blocks = 0, set()
    fams = mg.vocab()["families"]
    for record, stats, _ in records.values():
        offsets = record["legal_offsets"]
        for k in range(gd.record_decisions(record)):
            row = offsets[k] + record["target"][k]
            lo, hi, step = (int(x) for x in record["legal_price_range"][row])
            price = int(record["price"][k])
            if price >= 0:
                assert lo <= price <= hi and (price - lo) % step == 0
                seen += hi > lo
                blocks.add(fams[int(record["family"][k])])
        assert stats["price_outside_range"] == 0
    assert seen == sum(s["price_targets"] for _, s, _ in records.values()) > 50
    assert {"Bid.company", "Choose", "BuyCompany", "BuyTrain.corp"} <= blocks


def test_auto_actions_are_not_decisions(records):
    from tests.title_replay_harness import ruby_filtered_actions

    total = 0
    for key, (record, stats, _) in records.items():
        game = load_fixture(GAMES[key])
        autos = sum(bool(a.get("_auto")) for a in ruby_filtered_actions(game["actions"], mark_auto=True))
        assert stats.get("not_decision", {}).get("auto", 0) == autos, key
        total += autos
    assert total > 0


def test_outcome_targets_in_seating_order(records):
    from rl18xx.agent.alphazero.policy_gradient import default_placement_points, placement_points

    for key, (record, _, _) in records.items():
        players = {pid: n for pid, n in record["players"]}
        n = len(players)
        assert list(players) == [i + 1 for i in range(n)] and players[1] == "Player 1"
        game = gd.new_engine_game("1871", players, record["optional_rules"], record["seed"])
        for action in json.loads(record["actions"]):
            game.process_action(action)
        assert game.finished and record["finished"]
        result = game.result()
        assert -1 not in result or len(result) == n + 1  # (the Union Bank is no seat)
        worth = [result[pid] for pid in players]
        assert record["worth"].tolist() == pytest.approx(worth)
        assert record["win_share"].sum() == pytest.approx(1.0)
        assert record["placement"].tolist() == pytest.approx(placement_points(worth).tolist())
        assert max(record["placement"]) == default_placement_points(n)[0]


def test_auction_split_and_forced_positions_kept(records):
    record, stats, _ = records["final"]
    lengths = np.diff(record["legal_offsets"])
    assert stats["forced"] == int((lengths == 1).sum()) > 0
    fams = mg.vocab()["families"]
    kinds = {fams[f] for r, _, _ in records.values() for f in r["family"].tolist()}
    assert {"Offer", "Bid.company", "Par", "BuyShares", "SellShares", "Split", "Choose", "LayTile", "RunRoutes",
            "Dividend", "BuyTrain.depot", "BuyTrain.corp", "ExchangeShares", "BuyCompany"} <= kinds  # fmt: skip
    rounds = mg.vocab()["round_kinds"]
    assert {"Auction", "Stock", "Operating"} <= {rounds[int(m[1])] for m in record["meta"]}


def _ub_owner(game):
    """The Union Bank company's owning player id (``g1871_snapshot``), None while it is unsold."""
    snap = json.loads(game.g1871_snapshot())
    owner = next(c["owner"] for c in snap["companies"] if c["sym"] == "UB")
    if owner is None:
        return None
    return int(str(owner).rpartition(":")[2])


def test_union_bank_moves_are_its_owners(records):
    """A Union Bank purchase (``purchase_for`` -1) or sale (entity -1) is a decision of the Union Bank's owner: the
    encoder's seat 0 (``meta[:, 5]``, the mover's index in the current players) is that player, ``rl_mover()``."""
    seen = 0
    for record, _, _ in records.values():
        actions = json.loads(record["actions"])
        ub = [k for k in range(gd.record_decisions(record))
              if actions[int(record["action_pos"][k])].get("purchase_for") == -1
              or str(actions[int(record["action_pos"][k])].get("entity")) == "-1"]  # fmt: skip
        for k, game in gd.replay(record, ub):
            owner = _ub_owner(game)
            current = [p.id for p in game.players]
            assert owner is not None and game.rl_mover() == owner
            assert current[int(record["meta"][k][5])] == owner
            seen += 1
    assert seen >= 5


def test_out_of_scope_games_are_dropped_and_counted():
    base = load_fixture(GAMES["final"])
    importer = gd.importer_for("1871")
    five = [dict(p, id=100 + i) for i, p in enumerate(base["players"] * 2)][:5]
    cases = {
        "players_2": dict(base, players=base["players"][:2]),
        "players_5": dict(base, players=five),
        "optional_rules": dict(base, settings=dict(base.get("settings") or {}, optional_rules=["pdf_km_revenue"])),
        "status_active": dict(base, status="active"),
        "title": dict(base, title="1846"),
        "no_actions": dict(base, actions=[]),
    }
    for reason, game in cases.items():
        record, stats = gd.convert_game(game, importer)
        assert record is None and stats["dropped"] == {reason: 1}, reason


def test_finished_only_drops_unfinished_games(records):
    """A record that ends before the game does (a manually ended game) and one the replay rejects part-way are
    dropped (``supervised_finished_only``), counted by reason; without the option the rejected one is kept up to the
    rejection."""
    importer = gd.importer_for("1871")
    game = load_fixture(GAMES["final"])
    early = dict(game, actions=game["actions"][:300])
    record, stats = gd.convert_game(early, importer, finished_only=True)
    assert record is None and stats["dropped"] == {"unfinished_record_ends": 1}
    bad = {"type": "dividend", "entity": "NOPE", "entity_type": "corporation", "kind": "payout", "id": 10**6}
    rejected = dict(game, actions=game["actions"][:200] + [bad] + game["actions"][200:])
    record, stats = gd.convert_game(rejected, importer, finished_only=True)
    assert record is None and stats["dropped"] == {"unfinished_replay_rejected": 1}
    record, stats = gd.convert_game(rejected, importer, finished_only=False)
    assert record is not None and record["stopped"].startswith("dividend") and not record["finished"]
    full, _, _ = records["final"]
    n = gd.record_decisions(record)
    assert 0 < n < gd.record_decisions(full)
    assert record["chosen_index"].tolist() == full["chosen_index"][:n].tolist()


# ---------------------------------------------------------------------------------------------------
# Dataset, loader, seats
# ---------------------------------------------------------------------------------------------------


def test_dataset_round_trip_and_loader(tmp_path):
    """A conversion by the short name with the title's defaults keeps the finished games only (``dropped.jsonl`` lists
    the other and the out-of-scope one); the dataset is the engine name's; the loader serves every position."""
    games = tmp_path / "games"
    games.mkdir()
    final = load_fixture(GAMES["final"])
    early = dict(final, id=final["id"] + 1, actions=final["actions"][:300])
    rules = dict(final, id=final["id"] + 2, settings=dict(final["settings"], optional_rules=["pdf_km_revenue"]))
    for game in (final, early, rules):
        (games / f"{game['id']}.json").write_text(json.dumps(dict(game, settings=dict(game["settings"]))))
    meta = gd.convert_dataset([str(games)], str(tmp_path / "ds"), title="1871", workers=1, validation_percentage=0.5)
    assert meta["finished_only"] is True
    assert meta["stats"]["dropped"] == {"unfinished_record_ends": 1, "optional_rules": 1}
    ds = gd.GenericDataset(tmp_path / "ds")
    assert ds.game_ids() == [str(final["id"])] and ds.titles == [TITLE]
    assert ds.meta["layouts"][TITLE]["fingerprint"] == mg.action_descriptors(TITLE).fingerprint
    assert ds.meta["layouts"][TITLE]["version"] == "1871-v1"
    entry = ds.index[0]
    assert entry["rules"] == "base" and entry["optional_rules"] == []
    seen = 0
    for split in gd.SPLITS:
        if not ds.game_ids(split):
            continue
        for batch in gd.PositionBatches(tmp_path / "ds", split, 32, shuffle=True, buffer_positions=100, seed=1,
                                        drop_last=False):
            seen += len(batch["target_index"])
            assert set(batch["num_players"].tolist()) == {3}
    assert seen == ds.num_positions() > 300


def test_value_targets_follow_the_players_and_the_mover(records):
    """1871 reorders ``BaseGame.players`` (the stock round's priority) and the encoder's seat 0 is ``rl_mover()`` (the
    Union Bank's moves and a corporation it presides are its owner's): an item's targets name each seat's player by
    id."""
    record, _, _ = records["final"]
    seating = [pid for pid, _ in record["players"]]
    reordered = 0
    for k, game in gd.replay(record, range(0, gd.record_decisions(record), 3)):
        item = gd.position_item(record, k, game)
        current = [p.id for p in game.players]
        rot = int(item["enc"]["meta"][0][5])
        assert current[rot] == game.rl_mover()
        n = len(seating)
        for seat in range(n):
            pid = current[(seat + rot) % n]
            assert item["win"][seat] == record["win_share"][seating.index(pid)]
            assert item["score"][seat] == record["placement"][seating.index(pid)]
        reordered += current != seating
    assert reordered > 10


def test_collate_equals_build_inputs(records):
    record, _, _ = records["split"]
    picks = sorted(random.Random(4).sample(range(gd.record_decisions(record)), 40))
    items, games = [], []
    for k, game in gd.replay(record, picks):
        items.append(gd.position_item(record, k, game))
        games.append(game.pickle_clone())
    batch = gd.collate(items)
    ref = mg.build_inputs(games, [mg.legal_actions(g) for g in games])
    for key, value in ref.items():
        if value is None:
            assert batch["inputs"][key] is None
        else:
            assert np.array_equal(value, batch["inputs"][key]), key


# ---------------------------------------------------------------------------------------------------
# Starts: the opening is the pile auction and the first Stock Round
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["final", "bankrupt"])
def test_start_records_cut_after_the_auction_and_the_first_stock_round(key):
    game = load_fixture(GAMES[key])
    replayed, reason = gp.replay_human_game("1871", game)
    assert reason is None and replayed.optional_rules == ()
    start, midgame, why = gp.start_records("1871", replayed)
    assert start is not None and why is None and start["start"] == "sr1_end"
    assert start["title"] == TITLE and "optional_rules" not in start
    n = replayed.num_players
    raw = gp.apply_actions(gp.new_title_game("1871", n, seed=start["seed"]), start["actions"])
    assert raw.round.round_type == "Operating" and not raw.finished
    cut = len(start["actions"])
    assert cut == gp.opening_end_cut(TITLE, n, replayed.actions, replayed.seed) > 0
    previous = gp.apply_actions(gp.new_title_game("1871", n, seed=start["seed"]), start["actions"][:-1])
    assert previous.round.round_type == "Stock"  # the last action of SR1
    cuts = gp.stock_round_cuts(TITLE, n, replayed.actions, replayed.seed)
    auction_end = gp.apply_actions(gp.new_title_game(TITLE, n, seed=start["seed"]), replayed.actions[: cuts[1] - 1])
    assert cuts[1] > 0 and auction_end.round.round_type == "Auction"  # SR1 begins where the auction ends
    want = [2, 3, 4, 5, 6] if key == "final" else [2, 3, 4, 5]  # (the bankruptcy ends the game before SR6)
    assert midgame is not None and sorted(int(k) for k in midgame["cuts"]) == want
    for k, v in midgame["cuts"].items():
        assert cuts[int(k)] == v
        at = gp.apply_actions(gp.new_title_game(TITLE, n, seed=start["seed"]), midgame["actions"][:v])
        assert at.round.round_type == "Stock" and json.loads(at.g1871_snapshot())["turn"] == int(k)


@pytest.mark.parametrize("n", [3, 4])
def test_random_openings_play_the_auction_and_the_first_stock_round(n):
    actions = gp.random_opening_actions("1871", n, random.Random(n), seed=9)
    # (no par: the humans' first Stock Rounds have none either -- passes and a few shares)
    assert actions and actions[0]["type"] == "offer" and any(a["type"] == "bid" for a in actions)
    raw = gp.apply_actions(gp.new_title_game("1871", n, seed=9), actions)
    assert raw.round.round_type == "Operating" and not raw.finished
    previous = gp.apply_actions(gp.new_title_game("1871", n, seed=9), actions[:-1])
    assert previous.round.round_type == "Stock"


def test_starts_sample_and_replay(tmp_path):
    replayed, _ = gp.replay_human_game(TITLE, load_fixture(GAMES["final"]))
    start, midgame, _ = gp.start_records(TITLE, replayed)
    sfile, mfile = tmp_path / "s.jsonl", tmp_path / "m.jsonl"
    sfile.write_text(json.dumps(start) + "\n")
    mfile.write_text(json.dumps(midgame) + "\n")
    rng = random.Random(0)
    labels, piles = set(), set()
    for _ in range(30):
        s, raw, skipped = gp.replayed_start("1871", 3, str(sfile), 0.3, rng=rng, midgame_path=str(mfile),
                                            midgame_fraction=0.3, auction_fraction=0.3)
        assert skipped == 0
        label = s.label.split(":")[0]
        labels.add(label)
        if label == "auction":  # the fresh game, the piles dealt by a drawn seed
            assert not s.actions and raw.round.round_type == "Auction" and s.seed is not None
            piles.add(json.dumps(json.loads(raw.g1871_snapshot())["piles"], sort_keys=True))
        elif label in ("human", "random"):
            assert raw.round.round_type == "Operating"
        else:
            assert raw.round.round_type == "Stock" and s.label.startswith(f"midgame:{replayed.id}:sr")
    assert {"auction", "human", "random", "midgame"} <= labels and len(piles) > 1


# ---------------------------------------------------------------------------------------------------
# 1871 games through the PG worker
# ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def random_model():
    torch.manual_seed(1)
    m = mg.GenericPolicyValueModel(mg.GenericModelConfig(**SMALL)).eval()
    with torch.no_grad():  # zero-initialized outputs give uniform cells: make the heads non-trivial
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, 0.5)
    return m


@pytest.fixture
def clients(random_model, monkeypatch):
    from rl18xx.agent.alphazero import generic_inference as gi
    from rl18xx.agent.alphazero import generic_pg as gpg

    server = gi.LocalGenericServer(random_model, seed=3)
    local = {name: gi.LocalGenericClient(server) for name in ("learner", "sl", "pool")}
    monkeypatch.setattr(gpg, "_CLIENTS", local)
    return local


@pytest.mark.parametrize("n", [3, 4])
def test_pg_games_and_the_trainers_probabilities(clients, random_model, tmp_path, n):
    """Games from the fresh game (the pile auction played by the policy) and from random openings through the PG
    worker, by the short name; the trainer recomputes every kept move's sampling probability exactly; the reservoir's
    seat is the mover's (``rl_mover``: the Union Bank's owner for its moves) seating seat and the targets name players
    by id."""
    from rl18xx.agent.alphazero import generic_pg as gpg

    empty = tmp_path / "starts.jsonl"
    empty.write_text("")
    settings = {
        "title": gpg.GenericPGConfig(policy_checkpoint="", title="1871").title, "num_players": n,
        "positions_per_seat": 40, "learner_seats": 1, "sl_opponent_fraction": 0.5, "pool_ready": False,
        "pool_label": None, "learner_temperature": 0.5, "opponent_temperature": 1.0, "opponent_price_eps": 0.05,
        "max_decisions": 150, "start_positions": str(empty), "random_start_fraction": 1.0, "auction_fraction": 0.5,
        "reward": "placement", "league": None, "seed": [1, n],
    }  # fmt: skip
    assert settings["title"] == TITLE
    result = gpg.play_generic_pg_games(2, settings)
    assert {g["termination"] for g in result["games"]} <= {"finished", "max_length"}
    rows = [r for g in result["games"] for r in g["rows"]]
    assert rows and all(r.price_grid for r in rows)
    batch = gpg.batch_to_device(gpg.collate_rows(rows), "cpu")
    with torch.no_grad():
        out = random_model(batch["inputs"])
        losses = gpg.generic_pg_losses(out, out, batch, clip=0.2, kl_coef=0.02, entropy_coef=0.0, temperature=0.5)
    assert float(losses["log_ratio_abs_mean"]) < 1e-4
    for g in result["games"]:
        for r in g["rows"]:
            assert r.order[0] == r.seat and sorted(r.order.tolist()) == list(range(n))
            assert r.win[0] == g["win_share"][r.seat] and r.advantage == g["reward"][r.seat]
            assert r.win[:n].tolist() == [g["win_share"][i] for i in r.order]


def test_a_capped_game_scores_nothing_for_anyone_under_all_lose():
    """1871's recipe scores a game cut at its decision cap as a loss for every seat (``--max-length-scoring
    all_lose``): stalling on a lead pays no one. Other terminations, and the default scoring, are unchanged."""
    import numpy as np

    from rl18xx.agent.alphazero.generic_pg import capped_outcome

    win, reward, place = np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.4, 0.0]), np.array([1.0, 0.4, 0.0])
    for termination, scoring, zero in [
        ("max_length", "all_lose", True),
        ("max_length", "net_worth", False),
        ("finished", "all_lose", False),
        ("dead_end", "all_lose", False),
    ]:
        out = capped_outcome(termination, scoring, win, reward, place)
        for got, base in zip(out, (win, reward, place)):
            assert np.array_equal(got, np.zeros_like(base) if zero else base), (termination, scoring)
