# 18xx reinforcement learning

Agents that play **18xx railroad board games** at human tables: 1830, 1867, the 1822 family (1822, 1822CA, 1822PNW),
1846 and The Old Prince 1871. Each title starts from a model of human games (18xx.games exports) and is then trained by
policy gradient against a league of its own snapshots. The trained models play as bots on the author's private 18xx
site.

The rules are a Rust engine (`engine-rs/`), a port of the Ruby implementation of
[tobymao/18xx](https://github.com/tobymao/18xx), checked against it move by move on fixtures, thousands of recorded
games and generated ones. An older Python port of 1830 is kept as a reference.

State, 2026-12-25: every title above has trained models and bots; 1822MX has a supervised model only, and 1817 plays on
the engine without a model. Results per run: [docs/training_runs_2026_12.md](docs/training_runs_2026_12.md).

## Setup

Python 3.11, [uv](https://docs.astral.sh/uv/) and a Rust toolchain.

```bash
uv sync          # dependencies, and the Rust engine as the `engine_rs` module
uv run pytest tests/
```

Datasets, start positions and checkpoints are not in the repository.

## Commands

Everything runs through `main.py <command>` (`--help` lists each command's flags) or a script.

| Command | What it does |
|---|---|
| `convert-generic`, `pretrain-generic` | human games -> records -> a supervised model of a title |
| `policy-gradient-generic` | policy gradient from it, against a league |
| `compare-generic` | a generic 1830 model against an older 1830 one on human decisions |
| `clean`, `convert`, `pretrain`, `policy-selfplay`, `policy-gradient`, `search-learning`, `value-train`, `train`, `refit-price-head` | 1830's own, older stack |
| `advisor` | the backend that plays bot seats, analyses finished games and serves the browser extension |
| `dashboard` | training dashboard and saved-game viewer, http://localhost:5001 (`/games`) |
| `arena`, `replay` | a match between agents; check and view a saved game |

A title from human games to a trained policy is one script per title
([docs/rl_model.md](docs/rl_model.md), "GPU run queue"):

```bash
bash scripts/launch/2026-11/bridge/title_1846.sh pretrain critic   # supervised model + the critic's start
bash scripts/launch/2026-11/bridge/title_1846.sh pg                # policy gradient; re-running it resumes
bash scripts/launch/2026-11/bridge/title_1846.sh evalloop          # evals of every 100th update
```

`./startup.sh` starts TensorBoard (:6006) and the dashboard (:5001); see [REMOTE_ACCESS.md](REMOTE_ACCESS.md) to reach
them from another machine.

## The model

One architecture for every title (`rl18xx/agent/alphazero/model_generic.py`, about 8.6M parameters): a transformer over
typed tokens (map hexes, players, corporations, companies, trains), a policy head that scores only the *legal* actions
from a description of each, a price head over the legal range of every open price, and win and score heads per seat. No
fixed action list, so a title's layout can have any size (1822CA's has more than 162,000 indices).

1830's bots still use the older 1830-only network (a hex-map and entity transformer over 26,537 fixed indices).

## The engine

```python
import engine_rs

game = engine_rs.BaseGame.new_titled("1867", {1: "Ann", 2: "Bob", 3: "Cat"})   # any title of the engine
```

The training pipeline builds games through `rl18xx/agent/alphazero/titles.py` (`new_game(title, ...)`). The Python 1830
engine is described in [game_usage.md](game_usage.md).

## Layout

```
engine-rs/              the rules engine (Rust): titles, legal moves, routers, search, the site's layer (src/site)
rl18xx/agent/alphazero/ models, encoders, training stages, search, evaluation support
rl18xx/agent/advisor/   the backend behind the bots, the game analysis and the extension
rl18xx/agent/dashboard/ training dashboard and game viewer
rl18xx/game/            the Python 1830 engine (frozen reference)
extension/              the browser extension for 18xx.games
scripts/                evals, data preparation, checks against Ruby; launch/ and longrun/ for real runs
docs/                   designs, records and results: start at docs/README.md
tests/
```

## Tech stack

Python 3.11, uv, Rust (PyO3, maturin), PyTorch, LMDB + LZ4, Flask + Gunicorn, TensorBoard. Apache License 2.0.
