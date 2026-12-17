"""Shared fixtures for the advisor tests: the generated test game and small CPU models."""

import copy
import json
from pathlib import Path

import pytest
import torch

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "advisor" / "game_1830_4p.json"


@pytest.fixture(scope="session")
def server_game() -> dict:
    """An 1830 game in progress as 18xx.games serves it (scripts/make_advisor_fixture.py:
    our engine and model, no human data), stopped at a corporation's tile lay."""
    return json.loads(FIXTURE.read_text())


@pytest.fixture
def game(server_game) -> dict:
    return copy.deepcopy(server_game)


def truncated(game: dict, count: int) -> dict:
    """The server's copy of ``game`` when it had its first ``count`` actions."""
    return {**copy.deepcopy(game), "actions": copy.deepcopy(game["actions"][:count])}


@pytest.fixture(scope="session")
def advisor_checkpoints(tmp_path_factory) -> list:
    """Untrained transformer checkpoints: policy, auction policy and value (paths)."""
    from rl18xx.agent.alphazero import policy_gradient as pg
    from rl18xx.agent.alphazero.config import ModelTransformerConfig
    from rl18xx.agent.alphazero.model_transformer import AlphaZeroTransformerModel

    torch.manual_seed(0)
    directory = tmp_path_factory.mktemp("advisor_ckpts")
    paths = []
    for name in ("policy", "auction", "value"):
        model = AlphaZeroTransformerModel(ModelTransformerConfig(device=torch.device("cpu")))
        path = directory / name / "1.pth"
        pg._save(model, path)
        paths.append(path)
    return paths


@pytest.fixture(scope="session")
def advisor_models(advisor_checkpoints):
    """The untrained transformer checkpoints (policy, auction policy and value), loaded on CPU."""
    from rl18xx.agent.advisor.advisor import AdvisorModels

    return AdvisorModels.load(*advisor_checkpoints, device="cpu")


# A tiny title-generic model (``generic_pretrain.SMALL_CONFIG``'s sizes).
GENERIC_SMALL = dict(
    d_model=32, num_heads=4, hex_layers=1, entity_layers=1, fusion_layers=1, d_trunk=64, trunk_blocks=1,
    d_head=32, d_edge=8, d_cond=16, d_id=8,
)  # fmt: skip


def stable_init(model, seed: int) -> None:
    """Every parameter drawn from a generator seeded by its name (weights N(0, 1 / fan_in), zero vectors N(0, 0.1),
    other vectors N(0, 0.02); a constant vector -- a LayerNorm's ones -- kept), not from the global stream: the untrained
    fixture then does not move when an engine vocabulary grows (a title, round or step kind, label appends rows to its
    embeddings, row-major, so their first rows and every other weight stay as they were). Under torch's default init
    every parameter created after a grown embedding changed (encoder v4's 1846 changed what this fixture plays)."""
    import math
    import zlib

    with torch.no_grad():
        for name, p in model.named_parameters():
            g = torch.Generator().manual_seed(seed * 1_000_003 + zlib.crc32(name.encode()))
            if p.dim() >= 2:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[1:].numel()))
            elif not p.abs().sum():
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
            elif p.numel() == 1 or not (p == p.flatten()[0]).all():
                p.copy_(torch.randn(p.shape, generator=g) * 0.02)


@pytest.fixture(scope="session")
def generic_checkpoints(tmp_path_factory) -> dict:
    """Untrained tiny generic checkpoints laid out as a generic policy-gradient run (``<run>/learner/1.pth``,
    ``<run>/critic/1.pth``, ``config.json`` with ``learner_temperature`` 0.5): ``{"learner", "critic"}`` paths.
    Weights from :func:`stable_init` (the zero-initialized output layers random too, so the heads aren't uniform)."""
    from rl18xx.agent.alphazero import model_generic as mg

    run = tmp_path_factory.mktemp("generic_run")
    (run / "config.json").write_text(json.dumps({"learner_temperature": 0.5, "reward": "placement"}))
    paths = {}
    for seed, name in ((1, "learner"), (2, "critic")):
        model = mg.GenericPolicyValueModel(mg.GenericModelConfig(**GENERIC_SMALL)).eval()
        stable_init(model, seed)
        path = run / name / "1.pth"
        mg.save_checkpoint(model, path, titles=["1830"])
        paths[name] = path
    return paths


def assert_rank_matches_best(positions):
    """``played.rank`` is the played move's place in ``best``'s list of top moves: its own entry when it is one,
    else (rank within the top moves) another price of the move at that place."""
    for p in positions:
        played = p.get("played") or {}
        if p.get("final") or p.get("forced") or played.get("rank") is None:
            continue
        top = [b for b in p["best"] if b.get("top", True)]
        mine = next((i for i, b in enumerate(top) if b.get("played")), None)
        if mine is not None:
            assert played["rank"] == mine + 1, p
        elif played["rank"] <= len(top):
            other = next(b for b in p["best"] if b.get("played"))
            assert top[played["rank"] - 1]["index"] == other["index"] and "price" in other, p
