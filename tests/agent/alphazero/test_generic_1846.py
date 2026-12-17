"""1846 on the title-generic pipeline: the human-game importer (``generic_import_1846``), records, dataset and loader,
the draft-aware opening (the blind draft and the first Stock Round: human starts are where that Stock Round ends,
mid-game cuts at later Stock Rounds), the receivership mover in the value targets, and 1846 games played by the PG
worker.

Importer, on the vendored fixtures (``tests/fixtures/1846``; base rules unless noted): every kept label is the one
index the human action matches among the rules' moves (step 1's index completeness, ``scripts/g1846_completeness.py
--index --ruby-timing``, counts equal game by game), the legal list is the title policy's, matching on the policy's
list equals matching on the rules' list, decode gives the human move back, the games replay under Ruby's issue timing
(``issue_until_dividends``: the import rule; the encoder flags it), price targets lie in their ranges, auto-actions are
not decisions, outcomes are in seating order (seats 1..N), out-of-scope games (player counts, ``first_ed`` /
``second_ed_co``, status, title) and unfinished ones are dropped and counted.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

engine_rs = pytest.importorskip("engine_rs")

from rl18xx.agent.alphazero import generic_data as gd  # noqa: E402
from rl18xx.agent.alphazero import generic_import_1846 as gi46  # noqa: E402
from rl18xx.agent.alphazero import generic_play as gp  # noqa: E402
from rl18xx.agent.alphazero import model_generic as mg  # noqa: E402

pytestmark = pytest.mark.skipif("1846" not in engine_rs.supported_titles_py(), reason="engine lacks 1846")

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "1846"
# Base-rules fixtures at 3-5 players (their ids, which seed the hotseat games, are kept): two finished games (5p: every
# end by closures; 3p: dnf) and two records that end early (4p with a recorded auto-action; 3p).
GAMES = {
    "all_closed": "1846_game_end_reason_all_closed.json",  # 5 players, finished
    "dnf": "1846_game_end_reason_dnf.json",  # 3 players, finished
    "early": "222264.json",  # 4 players, the record ends early
}
SMALL = dict(
    d_model=32, num_heads=4, hex_layers=1, entity_layers=1, fusion_layers=1, d_trunk=64, trunk_blocks=1,
    d_head=32, d_edge=8, d_cond=16, d_id=8,
)  # fmt: skip


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


class _Checking(gi46.Importer1846):
    """Also matches every decision on the rules' list and counts disagreements with the importer."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.same = self.differ = 0

    def match(self, state, action, legal_indices):
        out = super().match(state, action, legal_indices)
        g = self.raw(state)
        hits = gi46.matching_indexed(g, action, json.loads(g.rl_legal_moves_json("rules")))
        ref = int(hits[0]["index"]) if len(hits) == 1 else None
        got = out[0] if out[1] == "ok" else (ref if out[1] == "policy" else None)
        if got == ref:
            self.same += 1
        else:
            self.differ += 1
        return out


class _DefaultTiming(gi46.Importer1846):
    """The importer without its import rule: the games replayed under the printed issue timing (rules 6.2)."""

    def optional_rules(self, game):
        return []


@pytest.fixture(scope="module")
def records():
    """Each test game converted by a checking importer (all games: one ends before the game does)."""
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
    from rl18xx.agent.alphazero.titles import title_spec

    spec = title_spec("1846")
    assert spec.player_counts == (3, 4, 5) and spec.first_player_id == 1 and spec.family == "1846"
    assert spec.optional_rules == () and spec.default_rules_mix() == {"base": 1.0}
    assert spec.import_rules == ("issue_until_dividends",) and spec.supervised_finished_only
    assert spec.start_positions(4) == "human_games/start_positions_1846_4p.jsonl"
    assert spec.midgame_positions(5) == "human_games/midgame_positions_1846_5p.jsonl"
    assert spec.human_games_dirs == ("human_games/scrape_2026_10/1846",)
    importer = gd.importer_for("1846")
    assert isinstance(importer, gi46.Importer1846) and importer.title == "1846"
    assert gd.importer_for("1846", allow_optional_rules=True).allow_optional_rules
    play = gp.title_play("1846")
    assert isinstance(play, gp.GeneratorTitlePlay) and play.method == "g1846_legal_moves_json"
    assert play.generator_layout
    assert gp.opening_rounds("1846") == {"Draft", "Stock"} and gp.opening_ends_after_sr1("1846")
    assert not gp.opens_with_stock_round("1846")  # (the 1822 family's all-pass opening ending is not 1846's)
    assert gp.opening_rounds("1822CA") == {"Stock"} and gp.opening_rounds("1867") is None


def test_opening_done_recognises_the_draft():
    """A fresh 1846 game is in its draft (round type ``Draft``); the opening is done only past the first Stock Round
    (OR1). 1830 / 1867 are done at the first Stock Round, the 1822 family past it (unchanged)."""
    raw = gp.raw_game(gp.new_title_game("1846", 4, seed=5))
    assert raw.round.round_type == "Draft" and not gp.opening_done("1846", raw)
    play = gp.title_play("1846")
    rng = random.Random(0)
    seen = []
    while not gp.opening_done("1846", raw):
        seen.append(raw.round.round_type)
        move = rng.choice(play.generator_moves(raw))
        raw.process_action(dict(move["wire"]))
    assert raw.round.round_type == "Operating" and seen[0] == "Draft" and seen[-1] == "Stock"
    assert set(seen) == {"Draft", "Stock"} and seen.index("Stock") > 0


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
    """Kept labels and skips are step 1's index-level completeness under Ruby's issue timing, decision for decision
    (the completeness script also matches the recorded auto-actions, which the importer applies as non-decisions)."""
    import collections

    import scripts.g1846_completeness as gc

    record, stats, _ = records[key]
    audit: collections.Counter = collections.Counter()
    misses: list = []
    gc.check_game(load_fixture(GAMES[key]), audit, misses, index=True, apply_check=False, ruby_timing=True)
    autos = stats.get("not_decision", {}).get("auto", 0)
    policy = sum(stats.get("policy", {}).values())
    assert audit["unmatched"] == audit["ambiguous"] == audit["index_missing"] == audit["index_ambiguous"] == 0, misses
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
    assert record["optional_rules"] == ["issue_until_dividends"] and record["rules"] == "base"
    actions = json.loads(record["actions"])
    offsets = record["legal_offsets"]
    for k, game in gd.replay(record, range(0, gd.record_decisions(record), 3)):
        lo, hi = offsets[k], offsets[k + 1]
        la = mg.legal_actions(game)
        assert la.indices.tolist() == record["legal_indices"][lo:hi].tolist()
        assert np.array_equal(la.price_range, record["legal_price_range"][lo:hi])
        human = actions[int(record["action_pos"][k])]
        hits = gi46.matching_indexed(game, human, json.loads(game.rl_legal_moves_json("rules")))
        assert [h["index"] for h in hits] == [int(record["chosen_index"][k])]
        assert la.indices[int(record["target"][k])] == record["chosen_index"][k]
        price = int(record["price"][k]) if record["price"][k] >= 0 else None
        if human["type"] not in gi46.TYPE_ONLY:
            # decode gives the matched row back at the human's price, and that move is the human's
            wire = json.loads(game.rl_decode_index(int(record["chosen_index"][k]), price, "rules"))
            assert wire == dict(hits[0]["wire"], **({"price": price} if price is not None else {}))
            row = {"wire": wire, "range": hits[0]["range"]}
            assert gi46.index_matches(game, gi46.snapshot_for(game, human), row, human)


def test_policy_skips_are_cross_player_purchases(records):
    """A human move outside the title's cross-player policy (RESTRICTED) is skipped, never relabelled: here a
    corporation buying another player's private."""
    skipped = {}
    for _, stats, _ in records.values():
        for t, n in stats.get("policy", {}).items():
            skipped[t] = skipped.get(t, 0) + n
    assert skipped and set(skipped) <= gi46.POLICY_TYPES


def test_ruby_timing_puts_the_late_issues_on_offer(records):
    """The records followed Ruby's issue timing: replayed under the printed rule 6.2 (the engine's default) the issues
    and redemptions after a corporation's lay, station or run match nothing; under the import rule every one matches.
    The encoder flags the rule on every recorded position, and a self-play game (no rule) has it off."""
    from rl18xx.agent.alphazero.generic_tokens import encode_batch, schema

    record, stats, _ = records["all_closed"]
    record_default, stats_default = gd.convert_game(load_fixture(GAMES["all_closed"]), _DefaultTiming())
    late = sum(stats_default.get("unmatched", {}).values())
    assert late > 0 and set(stats_default["unmatched"]) <= {"sell_shares", "buy_shares"}
    assert stats_default["positions"] + late == stats["positions"]
    col = schema()["entity_features"]["global"].index("rule_issue_until_dividends")
    for k, game in gd.replay(record, [0, gd.record_decisions(record) // 2]):
        assert encode_batch([game])["ent_feat"][0, 0, col] == 1
    fresh = gp.raw_game(gp.new_title_game("1846", 5, seed=3))
    assert encode_batch([fresh])["ent_feat"][0, 0, col] == 0 and list(fresh.optional_rules) == []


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
    assert seen == sum(s["price_targets"] for _, s, _ in records.values()) > 10
    assert "BuyCompany" in blocks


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
        game = gd.new_engine_game("1846", players, record["optional_rules"], record["seed"])
        for action in json.loads(record["actions"]):
            game.process_action(action)
        result = game.result()
        worth = [result[pid] for pid in players]
        assert record["worth"].tolist() == pytest.approx(worth)
        assert record["win_share"].sum() == pytest.approx(1.0)
        assert record["placement"].tolist() == pytest.approx(placement_points(worth).tolist())
        assert max(record["placement"]) == default_placement_points(n)[0]


def test_draft_and_forced_positions_kept(records):
    record, stats, _ = records["all_closed"]
    lengths = np.diff(record["legal_offsets"])
    assert stats["forced"] == int((lengths == 1).sum()) > 0
    fams = mg.vocab()["families"]
    kinds = {fams[f] for f in record["family"].tolist()}
    assert {"Draft", "RunRoutes", "IssueShares", "LayTile", "Par", "BuyShares"} <= kinds
    rounds = mg.vocab()["round_kinds"]
    assert "Draft" in {rounds[int(m[1])] for m in record["meta"]}


def test_out_of_scope_games_are_dropped_and_counted():
    base = load_fixture(GAMES["dnf"])
    importer = gd.importer_for("1846")
    six = [dict(p, id=100 + i) for i, p in enumerate(base["players"] * 2)]
    cases = {
        "players_2": dict(base, players=base["players"][:2]),
        "players_6": dict(base, players=six),
        "optional_rules": dict(base, settings=dict(base.get("settings") or {}, optional_rules=["second_ed_co"])),
        "status_active": dict(base, status="active"),
        "title": dict(base, title="1822"),
        "no_actions": dict(base, actions=[]),
    }
    for reason, game in cases.items():
        record, stats = gd.convert_game(game, importer)
        assert record is None and stats["dropped"] == {reason: 1}, reason


def test_optional_rules_only_on_request():
    """Base rules only by default; ``allow_optional_rules`` (a measurement) replays a ``first_ed`` game under its own
    rules plus the import rule."""
    game = load_fixture("12666.json")  # first_ed, 3 players
    record, stats = gd.convert_game(game, gd.importer_for("1846"))
    assert record is None and stats["dropped"] == {"optional_rules": 1}
    record, stats = gd.convert_game(game, gd.importer_for("1846", allow_optional_rules=True))
    assert record is not None and record["optional_rules"] == ["first_ed", "issue_until_dividends"]
    assert record["rules"] == "first_ed" and stats["positions"] > 300 and record["finished"]


def test_finished_only_drops_unfinished_games(records):
    """A record that ends before the game does (a manually ended game) and one the replay rejects part-way are
    dropped (``supervised_finished_only``), counted by reason; without the option the rejected one is kept up to the
    rejection."""
    importer = gd.importer_for("1846")
    record, stats = gd.convert_game(load_fixture(GAMES["early"]), importer, finished_only=True)
    assert record is None and stats["dropped"] == {"unfinished_record_ends": 1}
    game = load_fixture(GAMES["dnf"])
    bad = {"type": "dividend", "entity": "NOPE", "entity_type": "corporation", "kind": "payout", "id": 10**6}
    rejected = dict(game, actions=game["actions"][:60] + [bad] + game["actions"][60:])
    record, stats = gd.convert_game(rejected, importer, finished_only=True)
    assert record is None and stats["dropped"] == {"unfinished_replay_rejected": 1}
    record, stats = gd.convert_game(rejected, importer, finished_only=False)
    assert record is not None and record["stopped"].startswith("dividend") and not record["finished"]
    full, _, _ = records["dnf"]
    n = gd.record_decisions(record)
    assert 0 < n < gd.record_decisions(full)
    assert record["chosen_index"].tolist() == full["chosen_index"][:n].tolist()


# ---------------------------------------------------------------------------------------------------
# Dataset, loader, seats
# ---------------------------------------------------------------------------------------------------


def test_dataset_round_trip_and_loader(tmp_path):
    """A conversion with the title's defaults keeps the finished games only (``dropped.jsonl`` lists the other and
    the out-of-scope one); the loader serves every position."""
    games = tmp_path / "games"
    games.mkdir()
    for name in (GAMES["dnf"], GAMES["early"], "12666.json"):  # finished; ends early; first_ed
        game = load_fixture(name)
        (games / f"{game['id']}.json").write_text(json.dumps(game))  # (the file name is the id: the seed)
    meta = gd.convert_dataset([str(games)], str(tmp_path / "ds"), title="1846", workers=1, validation_percentage=0.5)
    assert meta["finished_only"] is True
    assert meta["stats"]["dropped"] == {"unfinished_record_ends": 1, "optional_rules": 1}
    ds = gd.GenericDataset(tmp_path / "ds")
    gid = load_fixture(GAMES["dnf"])["id"]
    assert ds.game_ids() == [gid]
    assert ds.meta["layouts"]["1846"]["fingerprint"] == mg.action_descriptors("1846").fingerprint
    entry = ds.index[0]
    assert entry["rules"] == "base" and entry["optional_rules"] == ["issue_until_dividends"]
    seen = 0
    for split in gd.SPLITS:
        if not ds.game_ids(split):
            continue
        for batch in gd.PositionBatches(tmp_path / "ds", split, 32, shuffle=True, buffer_positions=100, seed=1,
                                        drop_last=False):
            seen += len(batch["target_index"])
            assert set(batch["num_players"].tolist()) == {3}
    assert seen == ds.num_positions() > 50


def test_value_targets_follow_the_players_and_the_mover(records):
    """1846 reorders ``BaseGame.players`` every Stock Round and the encoder's seat 0 is ``rl_mover()`` (a
    receivership corporation's decisions go to the first non-bankrupt player in the current order): an item's targets
    name each seat's player by id."""
    record, _, _ = records["all_closed"]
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
    record, _, _ = records["all_closed"]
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
# Starts: the opening is the draft and the first Stock Round
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["all_closed", "dnf"])
def test_start_records_cut_after_the_draft_and_the_first_stock_round(key):
    game = load_fixture(GAMES[key])
    replayed, reason = gp.replay_human_game("1846", game)
    assert reason is None and replayed.optional_rules == ()
    start, midgame, why = gp.start_records("1846", replayed)
    assert start is not None and why is None and start["start"] == "sr1_end"
    assert "optional_rules" not in start  # base rules: self-play's (the printed issue timing)
    n = replayed.num_players
    raw = gp.apply_actions(gp.new_title_game("1846", n, seed=start["seed"]), start["actions"])
    assert raw.round.round_type == "Operating" and not raw.finished
    cut = len(start["actions"])
    assert cut == gp.opening_end_cut("1846", n, replayed.actions, replayed.seed) > 0
    previous = gp.apply_actions(gp.new_title_game("1846", n, seed=start["seed"]), start["actions"][:-1])
    assert previous.round.round_type == "Stock"  # the last action of SR1
    cuts = gp.stock_round_cuts("1846", n, replayed.actions, replayed.seed)
    draft_end = gp.apply_actions(gp.new_title_game("1846", n, seed=start["seed"]), replayed.actions[: cuts[1] - 1])
    assert cuts[1] > 0 and draft_end.round.round_type == "Draft"  # SR1 begins where the draft ends
    if key == "all_closed":
        assert midgame is not None and sorted(int(k) for k in midgame["cuts"]) == [2, 3, 4, 5]  # (ends before SR6)
    if midgame is not None:
        assert all(int(k) >= 2 and cuts[int(k)] == v for k, v in midgame["cuts"].items())
        for k, v in midgame["cuts"].items():
            at = gp.apply_actions(gp.new_title_game("1846", n, seed=start["seed"]), midgame["actions"][:v])
            assert at.round.round_type == "Stock" and json.loads(at.g1846_snapshot())["turn"] == int(k)


def test_mid_game_cuts_replay_under_the_default_rules():
    """The start files carry no rules: self-play plays the printed issue timing. A recorded late issue (Ruby's timing)
    in a cut's prefix still replays under the default rules (the engine records it as Ruby took it)."""
    replayed, _ = gp.replay_human_game("1846", load_fixture(GAMES["all_closed"]))
    _, midgame, _ = gp.start_records("1846", replayed)
    last = max(midgame["cuts"].values())
    by_default = gp.raw_game(gp.new_title_game("1846", 5, seed=midgame["seed"]))
    with_rule = gd.new_engine_game("1846", {i + 1: f"Player {i + 1}" for i in range(5)}, ["issue_until_dividends"],
                                   midgame["seed"])
    for a in midgame["actions"][:last]:
        by_default.process_action(dict(a))
        with_rule.process_action(dict(a))
    assert by_default.g1846_snapshot() == with_rule.g1846_snapshot()


@pytest.mark.parametrize("n", [3, 4, 5])
def test_random_openings_play_the_draft_and_the_first_stock_round(n):
    actions = gp.random_opening_actions("1846", n, random.Random(n), seed=9)
    assert actions and actions[0]["type"] == "bid" and any(a["type"] == "par" for a in actions)
    raw = gp.apply_actions(gp.new_title_game("1846", n, seed=9), actions)
    assert raw.round.round_type == "Operating" and not raw.finished
    previous = gp.apply_actions(gp.new_title_game("1846", n, seed=9), actions[:-1])
    assert previous.round.round_type == "Stock"


def test_starts_sample_and_replay(tmp_path):
    replayed, _ = gp.replay_human_game("1846", load_fixture(GAMES["dnf"]))
    start, midgame, _ = gp.start_records("1846", replayed)
    sfile, mfile = tmp_path / "s.jsonl", tmp_path / "m.jsonl"
    sfile.write_text(json.dumps(start) + "\n")
    mfile.write_text(json.dumps(midgame) + "\n" if midgame else "")
    rng = random.Random(0)
    labels, offers = set(), set()
    for _ in range(30):
        s, raw, skipped = gp.replayed_start("1846", 3, str(sfile), 0.3, rng=rng, midgame_path=str(mfile),
                                            midgame_fraction=0.3, auction_fraction=0.3)
        assert skipped == 0
        label = s.label.split(":")[0]
        labels.add(label)
        if label == "auction":  # the fresh game, the draft's deck shuffled by a drawn seed
            assert not s.actions and raw.round.round_type == "Draft" and s.seed is not None
            offers.add(tuple(raw.g1846_draft_offer()))
        elif label in ("human", "random"):
            assert raw.round.round_type == "Operating"
        else:
            assert raw.round.round_type == "Stock" and s.label.startswith(f"midgame:{replayed.id}:sr")
    assert {"auction", "human", "random"} <= labels and len(offers) > 1
    assert ("midgame" in labels) == bool(midgame)


# ---------------------------------------------------------------------------------------------------
# 1846 games through the PG worker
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


def test_pg_games_and_the_trainers_probabilities(clients, random_model, tmp_path):
    """Games from the fresh game (the blind draft played by the policy) and from random openings through the PG
    worker; the trainer recomputes every kept move's sampling probability exactly; the reservoir's seat is the
    mover's (``rl_mover``) seating seat and the targets name players by id."""
    from rl18xx.agent.alphazero import generic_pg as gpg

    empty = tmp_path / "starts.jsonl"
    empty.write_text("")
    settings = {
        "title": "1846", "num_players": 4, "positions_per_seat": 40, "learner_seats": 1,
        "sl_opponent_fraction": 0.5, "pool_ready": False, "pool_label": None, "learner_temperature": 0.5,
        "opponent_temperature": 1.0, "opponent_price_eps": 0.05, "max_decisions": 150, "start_positions": str(empty),
        "random_start_fraction": 1.0, "auction_fraction": 0.5, "reward": "placement", "league": None, "seed": [1, 2],
    }  # fmt: skip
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
            assert r.order[0] == r.seat and sorted(r.order.tolist()) == list(range(4))
            assert r.win[0] == g["win_share"][r.seat] and r.advantage == g["reward"][r.seat]
            assert r.win[:4].tolist() == [g["win_share"][i] for i in r.order]
