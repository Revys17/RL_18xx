# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

It states the present, the standing rules and the traps. History, results and designs are in `docs/` (index:
`docs/README.md`); keep it that way -- put run-by-run results in `docs/training_runs_<year>_<month>.md`, not here.

## Project Overview

Reinforcement learning agents for **18xx board games**: a supervised model of human games per title, then policy
gradient against a league, playing as bots on the user's own site (18xx.revys.net). The rules are a Rust engine
(`engine-rs/`) validated against the Ruby one of [tobymao/18xx](https://github.com/tobymao/18xx).

State on 2026-12-25 (details: `docs/training_runs_2026_12.md`; what a service really plays: its `/api/health`):

| Title | Engine, players trained | Model | Bots on the site |
|---|---|---|---|
| 1830 | Rust + the frozen Python port, 2-6 | gen6 (the 1830-only network); newer generic runs measured, not swapped in | gen6 u2400 + critic, searched |
| 1867 | Rust, 3-6 | `gpg1867_a4_20261122` | u2000 + critic, searched |
| 1822 (1822+ rules mix) | Rust, 3-6 (bots also 2) | `gpg1822_a4_20261127` | u800, policy-only |
| 1822CA | Rust, 3-6 | `gpg1822CA_a4_20261203` | u1000, policy-only |
| 1822PNW | Rust, 3-5 | `gpg1822PNW_a4_20261217` | u700, policy-only |
| 1846 | Rust, 3-5 | `gpg1846_20261217` | u1400, policy-only |
| 1871 ("The Old Prince 1871") | Rust, 3-4 | `gpg1871_20261217` | u1000, policy-only |
| 1822MX | Rust, 3-5 | supervised + critic start only, no PG run | none |
| 1817 | Rust, *rules title*: outside the RL registry | none | none (people only) |

In progress: the strategy review (lambda-return advantages, `--advantage-lambda`; a recipe test on 1846). No conclusion
yet; `docs/training_runs_2026_12.md` "Strategy review".

## Standing rules (the user's decisions)

- **Engine work is Rust only** (2026-11-25): rules fixes and new rules go into engine-rs alone. No work on the Python
  engine (`rl18xx/game/engine/`: frozen, kept only while code and tests import it) or on the Ruby engine. A
  Python-vs-Rust parity test that a Rust-only rules change breaks is retired, not ported to Python.
- **A Rust rules change that could alter training must be shown not to**: compare the legal moves on fixed-seed walks
  before and after (policy indices + price ranges per position): `scripts/legal_move_walk.py`. The pins in
  `engine-rs/src/neutrality.rs` move only on purpose, with the reason in the commit.
- **Printed rules by default** (2026-11-29): where 18xx.games' Ruby differs from the rulebook, or can't go on, play the
  rules as written. Ambiguous text: the designer's intent is the default, the other reading an optional variant. The
  same card across sister titles reads the same way; a card of one title follows its own text. Human games are replayed
  as they were played (the importers' `TitleSpec.import_rules`). Decided cases: "Rules" below.
- **The user's OK is needed** to merge the site session's engine branches into master (after a review by the session
  that owns the RL side) and to swap a bot's checkpoint. Adding a new title's bots to the site as they become available
  needs none (2026-12-25). The 1830 bots stay on gen6 until the user is happy with the 1830
  model as a whole (2026-11-25). Changes to the analysis service on :5012 need the user's OK.
- **Bot-vs-bot scores are not strength against people.** The user finds the long-trained 1867 bots strong and several
  others weak, and 1867's policy-only bots as good as the searched ones that beat them .817 (2026-12-19). Judge bots by
  games against people. Judge checkpoints by policy-only 2v2 **and** 1v3 evals, against a fixed outside panel as well as
  the run's own snapshots (within-family progress goes on after the panel is flat).
- **Every new title trains at 3-6 players** (fewer where Ruby's range is smaller; 1830 also at 2), on finished human
  games, by the generators' own-trades rules (no purchases or mergers across players), 10% floor per count in the PG
  mix.
- **A run is extended only while its chain** (4p 2v2 vs 200 updates back) **is at or above .55** (the user's rule for
  1822, 2026-12-03; applied to 1846 and 1822PNW since).
- **1830's auctions are judged by consistency, not price** (2026-11-24): no private at face while others go far over it.
- **Nothing here acts on the public 18xx.games**, with one exception made at the user's request: the bot connector, for
  games with friends who know the seat is a bot. It is off, because the site blocks this machine's address. Never route
  around the block, never more than one request a second, never resend a move that got no answer.

### The shared machine

- One GPU and 64 threads, used by training, two bot services, three advisors, the site and other projects. Check
  `systemctl --user list-units 'rl18xx*'` and `nvidia-smi` first; never stop a run or a service you didn't start. Side
  work: `taskset -c 24-31,56-63 nice -19`, `CUDA_VISIBLE_DEVICES=` when it needs no GPU.
- Training usually runs **from the main checkout** (often a detached HEAD): don't switch it, merge into it or `uv sync`
  it while a run uses it. Work in a worktree. A worktree has no `human_games/` or checkpoints (`HG=<main>/human_games`).
- Months-long runs and services run from frozen deployments (`/home/revys/longrun/deploy/<tag>`, read-only): never edit
  one, make a new one.
- Training units, both bot services and the advisors on :5002 / :5022 are transient (`Restart=no`): **a reboot stops
  them for good**. Units have no `~/.local/bin` on PATH: export it before calling `uv`.
- A run paused with a `STOP` file does not resume until the file is deleted.
- A `git push` runs the pre-push gate (`scripts/pre-push.hook`: pytest, cargo with the `python` and `site` features, the
  wasm check), one to two hours here: run it in the background.
- Checkpoints, datasets and logs are not in git (`.gitignore`). Add files by name in the main checkout, never
  `git add -A`: it holds other sessions' untracked work.

## Commands

```bash
# Packages: uv, not pip. The build backend is maturin: `uv sync` compiles engine-rs and installs `engine_rs`
uv sync                          # deps AND the Rust engine (its cache is invalidated by .rs changes)
(cd engine-rs && cargo check --release)   # type-check without reinstalling the wheel

# Tests
uv run pytest tests/                                          # all (slow; -x -q as the gate)
uv run pytest tests/agent/alphazero/model_test.py::test_run_single  # one test
uv run pytest -m benchmark tests/agent/alphazero/bench_mcts_game.py  # benchmarks (skipped by default)
sh scripts/pre-push.hook                                      # the whole gate, cargo tests included
uv run python scripts/legal_move_walk.py --json /tmp/after.json   # neutrality walks; --compare before.json after.json

# A title end to end (docs/rl_model.md "GPU run queue"); <t> = 1867 1822 1822PNW 1822MX 1822CA 1846 1871
uv run python main.py convert-generic --title <t> --data-dir <games> --output human_games/generic_<t>_v1   # records
uv run python scripts/build_generic_start_positions.py --title <t> --source <games> --out-dir human_games
bash scripts/launch/2026-11/bridge/title_<t>.sh pretrain critic     # supervised model + the critic's start
nohup bash scripts/launch/2026-11/bridge/title_<t>.sh pg > logs/gpg<t>.log 2>&1 &    # re-running it resumes
nohup bash scripts/launch/2026-11/bridge/title_<t>.sh evalloop > logs/gpg<t>_evals.log 2>&1 &
    # TAG names the run; CPUS=0-63 for the whole machine; RESUME_MAX_UPDATES to extend; PG_ARGS="--advantage-lambda 0.8"
    # adds options to a new run; DRY=1 DRY_ROOT=<scratch> is the CPU dry run; touch <run>/STOP to stop at a snapshot
uv run python scripts/launch/2026-11/bridge/panel_status.py logs/eval/<run> --panel-updates 100 250   # panel, chain, plateau
# ...and its parts
uv run python main.py pretrain-generic --data <dataset> --out model_checkpoints_generic/<run>   # --model-preset small: CPU smoke
uv run python main.py pretrain-generic --data <ds1> --data <ds2> --mix 1830:0.5,1867:0.5 --select-title 1867 ...   # mixed titles
uv run python main.py policy-gradient-generic --policy <final.pth> --title <t> --population <league.json> ...
uv run python scripts/eval_generic.py --title <t> --num-players 4 --auction-start --match <a.pth>@0.5 <b.pth>@0.5   # --a-seats 1: 1v3
uv run python scripts/eval_generic.py --title 1867 --server --games-per-task 8 --match \
    "generic:<learner>+generic:<critic>#score@400/0.05:mean,dedupe,par=8,ptemp=0.5" "<learner>@0.5"   # searched
bash scripts/launch/2026-11/bridge/gpu_check_1830.sh          # the generic 1830 model vs SL checkpoint 10
bash scripts/launch/2026-11/bridge/robust_arm.sh <A0|A1|A2|A3|A4|A5p> pg   # 1830's generic runs (docs/robustness_test_plan.md)

# 1830's own stack (docs/training_1830_notes.md); its checkpoints are in the lr1 work dir, not the main checkout
uv run python main.py clean --data-dir human_games/1830 --output human_games/1830_clean     # raw exports -> clean games
uv run python main.py convert --data-dir human_games/1830_clean_all --output human_games/lmdb_v6k
uv run python main.py pretrain --fresh --data-dir human_games/lmdb_v6k
uv run python main.py policy-selfplay --output training_examples/value_v2 --games 400000    # value-net data
uv run python main.py policy-gradient --policy <session>/<num> --value <session>/<num>      # --resume <run>, --population <json>
uv run python main.py search-learning --policy <run>/learner/<n>.pth --value <run>/critic/<n>.pth
uv run python main.py value-train --run-dir <dir> --data <save-data dir>    # the long run's offline value
uv run python main.py train                                   # the old AlphaZero loop (loop_config.json)
uv run python scripts/build_start_positions.py                # + build_midgame_positions.py: rebuild after a rules fix
uv run python scripts/eval_policy_only.py --match A B --out logs/eval/<name> --save-games 60   # generic:<ckpt>[@T] allowed
uv run python scripts/eval_head_to_head.py --match A B --games 240 --games-per-task 8          # searched, in lockstep
uv run python scripts/eval_ladder.py run --panel <panel.json>    # a run against a fixed panel; report | decide
uv run python -P scripts/robustness/regression_set.py score --model <policy>+<critic>#score    # M1; M2, M3: docs/robustness_measurement.md
    # search diagnostics and benchmarks: docs/training_1830_notes.md "Commands"

# Serving and looking at games
uv run python main.py advisor                                 # 127.0.0.1:5002, the extension's backend; --bots: bot seats
bash scripts/longrun/deploy.sh create <tag> <dest> --cpus 24-31,56-63   # a frozen deployment (docs/longrun_runbook.md)
uv run python main.py dashboard                               # :5001; /games browses saved games
uv run python main.py replay <game_file>                      # check a saved game (Python engine), print its viewer URL
uv run python main.py arena --agents mcts random random random   # agent vs agent
./startup.sh                                                  # TensorBoard :6006 + dashboard :5001
```

## Architecture

### The engine (`engine-rs/`, module `engine_rs`)

A PyO3 crate, also built without Python for the site. Shared core: `game.rs` (`BaseGame`), `rounds/`, `steps.rs`,
`entities.rs`, `core.rs`, `graph.rs`, `tiles.rs`, `map.rs`, `router.rs`, `actions.rs`.

- **Titles** implement `GameTitle` (`src/title/mod.rs`): data in `src/title/`, own rounds, generators and routers in
  `src/g1867/`, `g1822/` (the family), `g1817/`, `g1846/`, `g1871/`. `all_titles()` is the RL registry, `rules_titles()`
  the titles the engine only plays (1817); the site's wasm build (`site-titles`) sorts 1846 and 1871 there too.
  `BaseGame.new_titled(title, players, ...)` builds any of them; an optional rule the title doesn't declare raises.
- **Validation of a new title**: Ruby fixtures, a human corpus, the router and the legal-move completeness against the
  records, and fuzz games replayed in Ruby. Records: `docs/g1867_remaining_work.md`, `docs/g1822_remaining_work.md`,
  `docs/RUST_PORT_1817_1871_1846.md`.
- **RL layer** (`src/rl/`): a layout per title (`1830-v1` frozen, `1867-v1`, `1822*-v1`, `1846-v1`, `1871-v1`) with a
  descriptor per action index (`docs/rl_descriptors.md`) and the token encoder, version 5 (`docs/rl_encoder.md`).
  `BaseGame.rl_mover()` = who decides (a receivership's or the Union Bank's stand-in included).
- **Search** (`mcts.rs`, `mcts_lockstep.rs`, `gumbel.rs`): 1830's flat layout and, since 2026-11-27, generator titles
  (1867, the 1822 family; not 1846 or 1871).
- **Site layer** (`src/site/`, features `site` / `wasm`): what the site runs, behind a runtime `site_rules` flag
  training never sets. Another session owns it (`docs/SITE_ENGINE_RS*.md`).
- **1830 in Python**: `RustGameAdapter` (`rl18xx/rust_adapter.py`) wraps the Rust game for the 1830 stack. The frozen
  Python port (`rl18xx/game/engine/`, `game/action_helper.py`; `game_usage.md`) is its reference.

### Training

- **The title-generic model** (`rl18xx/agent/alphazero/model_generic.py`, ~8.6M parameters; `docs/rl_model.md`): typed
  tokens in, log-probabilities over the *legal* actions out (scored from their descriptors), a price head over cells of
  each legal range, per-seat win and placement-score heads. One architecture, one checkpoint per title so far.
  - `titles.py` (`TitleSpec`: players, rules, files; "1871" is an alias of the engine's name), `generic_import_<t>.py`
    (human games), `generic_data.py`, `generic_pretrain.py`, `generic_policy.py`.
  - `generic_pg.py` + `generic_inference.py` + `generic_play.py`: PPO over the legal rows and price cells at T 0.5, KL
    to a moving anchor, a separate critic, league with PFSP per player count. The league, scores and resume come from
    `policy_gradient.py`.
  - `generic_search.py`, `lockstep.py`, `game_network.py`: searching it.
- **1830's own stack** (`docs/training_1830_notes.md`): `model_transformer.py` (**v2**, the default; `model.py`, the GNN
  v1, is superseded) over the flat layout of 26,537 indices, `encoder.py`, `action_mapper.py`, `mcts.py` /
  `rust_mcts_player.py`, `pretraining.py`, `policy_gradient.py`, `search_learning.py`, `value_trainer.py`,
  `self_play.py`, `loop.py`. gen4 -> gen6 came from it; its search-learning line ended in early November.
- **Checkpoints and logs**: a PG run directory has `config.json`, `history.jsonl`, `state.json`, `learner/<u>.pth`,
  `critic/<u>.pth`, `games/`. Generic runs: `model_checkpoints_generic{,_pg}/` in the main checkout, `logs/eval/<run>/`.
  Launchers and logs of real runs: `/home/revys/longrun/experiments/`. Saved games: `game_records.py`, the dashboard's
  `/games`.

### Playing (`rl18xx/agent/advisor/`, `extension/`)

`docs/advisor_and_bots.md` is the reference: services, ports, which model plays what, how to switch one, how each
title's bots follow a game. In short: `main.py advisor --bots` plays bot seats on the local site through its bot API
(:5004 production, :5014 dev), `titled.py` drives every title but 1830, `/api/analysis*` (:5012) analyses finished games
(`docs/advisor_analysis.md`), and the browser extension shows the 1830 model's advice on 18xx.games (:5002).

### The rest

- `rl18xx/client/`: a client for a self-hosted 18xx server. **Its default, `http://localhost:9292`, is now the
  production site**: don't use `arena --browser` or `replay --local-server` against it.
- `rl18xx/agent/agent.py` (the agent interface), `arena.py` (matches), `dashboard/`.
- `scripts/longrun/`: the harness for months-long runs (`docs/longrun_runbook.md`); `scripts/robustness/`: the
  instruments for the bots' weaknesses against people (`docs/bot_weaknesses_2026_11.md`); `autoresearch/`: an early
  experiment loop.

## Traps and patterns

Engine and data
- State goes through `BaseGame` (Rust: directly for new titles, `RustGameAdapter` for the 1830 stack); never construct
  engine objects yourself. New titles' moves come from their generator (`rl_legal_moves_json`), 1830's from
  `ActionHelper` / `factored_legal_indices`.
- 1830's action layout is duplicated in `action_mapper.py` and `action_index.rs` and must stay in sync; it is frozen
  (`layout_matches_frozen_1830_constants`), oddities included.
- **Optional rules**: a recorded game's rules are filtered to the ones the pipeline implements
  (`pretraining.ENGINE_OPTIONAL_RULES` for 1830, `TitleSpec.optional_rules`); other games replay under the base rules
  and are dropped if the engine rejects an action.
- **Start files must match the rules**: rebuild `human_games/{start,midgame}_positions_*` after a rules fix. A nonzero
  `skipped_starts` in a run's history means they are stale.
- Keep forced positions when converting human games (`--skip-forced` made pretraining clearly worse). Each human action
  must match exactly one policy index; ambiguous ones are skipped and counted, never guessed.
- Splits are a hash of the game id (`in_validation_split`), stable across conversions.
- **Game limits count decisions** (moves with more than one legal action), not engine actions; in self-play forced moves
  are applied automatically and are no training rows.
- An unfinished game with no legal move ends as it stands (`no_legal_move`, kept under `<run>/games/`): a generator gap
  to look at, not a crash.
- `pickle_clone()` (Python engine) strips the log, caches and tile catalog and rebuilds them on the clone.

Self-play rules of 1830 (off for human imports and the site; `docs/training_1830_notes.md` "Rule variants of self-play")
- **Train shuffling** (the user's rule, 2026-10-31; `set_no_buyback_rule`): one president's corporations may buy each
  other's last train in at most 2 operating rounds in a row. Limits legal-move lists only; `process_action` accepts the
  move, so replays work. On in every generator, eval and the bots' own search.
- `auction_unlock`: an all-pass auction round discounts the next private. Training wheels for games that start at the
  auction in the old loop; gen5 and later runs play the real rule.

Training and evaluation
- **Value heads memorize**: every position of a game shares one outcome. The SL runs choose their checkpoint on the
  policy loss and refit the value after; PG critics start from a separate one-epoch run (`critic`) and train on every
  seat's decisions (`--critic-seats all`: on the learner's own rows a critic overrates the player to move).
- Win CE can't see how a value orders a position's children: judge a value for search by sibling ranking
  (`scripts/diag_sibling_values.py`) or by play.
- A PG learner *is* softmax(logits / 0.5): evaluate, search and serve it at its `learner_temperature`.
- 1871 alone scores a capped game 0 for every seat (`--max-length-scoring all_lose`); the others by net worth.
- Legacy 1830 checkpoints can't be members of a generic league, only eval opponents.
- **Every Rust-search result before 2026-10-16 is void** (operating-round nodes searched for seat 0; fixed 3217c28). A
  `seat_win_rate` far from even in an eval summary is the symptom to look for.
- **Search settings**: use mean Q (`mean`), c_puct 0.05, `dedupe`, `par=8`, `ptemp=`. The defaults (minigo's `W / (1 +
  N)`, unvisited children at 0, no dedupe) make a search follow the prior; `c_puct_by_round` overrides `c_puct_init` in
  every 1830 round. Off for good reasons: `--q-normalize`, `--surprise-weight`.
- Numerics: training is bf16, inference fp32; the first non-finite loss or gradient stops a run without saving.
- Keep torch CPU ops off hot paths in servers and run workers with `OMP_NUM_THREADS=2`: torch's thread pool on the
  loaded machine turned a 0.5 ms `torch.cat` into 190 ms.
- Encoder version 5 loads version 2-4 checkpoints (other titles' inputs are unchanged): "the engine knows 8 titles, this
  model 7" in a log is normal.

## Rules: where ours are not Ruby's

Ruby (18xx.games) is the reference for what the printed rules don't settle: `scripts/ruby_diff.py` replays our games in
it (rig: `docs/g1822_remaining_work.md` "Rigs and gates"). The decided exceptions:

- **Self-play only** (replays stay Ruby-faithful): no purchases of trains or companies from other players (1830
  `train_buy_from_other_players()`; the importer drops such games); 1822-family majors take over only minors and (PNW)
  regionals their president owns; 1867 merges only minors of one player. `GameTitle::generator_cross_player`
  (`RESTRICTED` by default, `policy="rules"` = Ruby's set): keep it switchable, the user may reopen cross-player deals.
- **1846**: issue / redeem only as the first step of a turn (printed 6.2); Ruby's timing is `issue_until_dividends`, the
  human games' import rule.
- **1871**: the code's rules, not the PDF's (the user, 2026-12-01); each difference is a `pdf_*` option.
- **1822CA**: small mail contracts (P24 / P25) pay as written, one per contract once any train has run, L / LP included;
  Ruby's payout is `small_mail_one_per_train` (2026-12-19). The pullman and the grain train attach for one run
  (2026-12-03). `docs/g1822_remaining_work.md` "CA known issues".
- **1822MX**: the NdeM takes a new token for an 11th+ station, where Ruby crashes. **1822 family**: a discarded L bought
  back may still be upgraded (printed Table 7; Ruby bars it).
- **1830**: Ruby's route-info cache quirk is not reproduced, and G19's two cities are numbered the other way round
  (labels only: changing them would move policy slots).

## Tech Stack

Python 3.11 with `uv`; Rust (PyO3 + maturin, `engine-rs/Cargo.toml`); PyTorch 2.11 (+ PyTorch Geometric for v1); LMDB +
LZ4 for the 1830 training data; Flask + Gunicorn for the dashboard; TensorBoard. Line length 120 (`[tool.black]`; black
itself is not a dependency: `uvx black --line-length 120 <file>`).
