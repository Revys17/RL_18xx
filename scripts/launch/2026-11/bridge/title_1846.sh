#!/bin/bash
# 1846 (base rules) on the GPU: supervised pretraining of the default-size generic model on the finished human games,
# then policy gradient from it with gen6's recipe adapted, and the eval rounds. Steps and environment: title_recipe.sh;
# the plan, the dry run and the estimates: docs/rl_model.md "1846: data, starts, caps and the CPU dry run".
# NOT LAUNCHED.
#
#   bash scripts/launch/2026-11/bridge/title_1846.sh pretrain         # ~2.7 GPU h; <sl>/family_report.txt
#   bash scripts/launch/2026-11/bridge/title_1846.sh critic           # the critic's start (1 epoch, value refit)
#   nohup bash scripts/launch/2026-11/bridge/title_1846.sh pg > logs/gpg1846.log 2>&1 &   # resumes when re-run
#   bash scripts/launch/2026-11/bridge/title_1846.sh evals | evalloop
#   DRY=1 DRY_ROOT=<scratch> HG=<main checkout>/human_games bash .../title_1846.sh pretrain critic pg  # the CPU dry run
#
# Run from a checkout with human_games/ (the main checkout), or set HG to its absolute path.
#
# Data: human_games/generic_1846_finished_v1 (3,361 finished games, 1,250,688 / 60,612 train / validation positions;
# 430 / 2,203 / 728 games at 3 / 4 / 5 players; the 2026-10 scrape's base-rules games that reach the game's end,
# replayed with the engine's issue_until_dividends -- Ruby's issue timing, which the humans played under; the encoder
# flags it). Starts: human_games/{start,midgame}_positions_1846_{n}p.jsonl (the end of the opening -- the blind
# draft and the first Stock Round --, mid-game cuts SR2-SR6; every line replays on the current engine, checked
# 2026-12-17; the lines carry no rules: self-play plays the printed issue timing, rules 6.2).
#
# gen6's recipe (scripts/launch/2026-11/gen6_20261110/run.sh) with these departures, each named:
# - Start: the generic 1846 SL checkpoint; the critic from the one-epoch critic run (title_recipe.sh `critic`).
#   League: the SL at T 1.0 and 0.5 (arm A1, as every title since 2026-11-22), then own snapshots (every 50, the
#   latest 4), PFSP per player count -- no other 1846 agents exist.
# - Rules: base 1846 only (no first_ed / second_ed_co in PG or SL data); self-play plays the engine's default issue
#   timing (printed rule 6.2: issue / redeem only as step A), the human data Ruby's (the import rule).
# - Player mix by the finished human games' shares at 3-5 players: 430 / 2,203 / 728 of 3,361 -> 3:12.8,4:65.5,5:21.7
#   (title_recipe.sh MIX_FLOOR 10%: every count is above it, so the PG mix is the human mix).
# - Decision caps 3:800, 4:900, 5:1,100: at least 1.5x the longest T 0.5 self-play game of the CPU dry run's smoke model
#   (437 / 475 / 550 decisions), 1.6x the human maximum (441 / 483 / 546), 1.2x the longest game of its PG smoke (609 /
#   618 / 639: the league's SL@1.0 seats lengthen games) and above the longest all-T 1.0 game (624 / 765 / 1,052).
# - Starts: auction 0.5 = the fresh game (the blind draft played by the policy -- the encoder hides the other players'
#   picks --, the deck shuffled by a drawn seed), mid-game 0.3, random opening 0.2 (the draft and SR1 played by uniform
#   random moves) -> ~50% fresh games, ~15% mid-game, ~7% random, ~28% human SR1-end starts. No all-pass ending exists
#   in 1846 (the 1822 family's redraw never fires) and no Auction round (auction stalls cannot happen).
# - Microbatch 1024, server batches 1024 (as 1867: an 1846 position costs what an 1830 one does -- 76 hexes, 44
#   entities: 16-17 ms and ~11.5 MB of fp32 activations per position in a training step on the CPU, 1830 17 / 12.4,
#   docs/rl_model.md "Model fit across titles"); games per task 64 (as 1867: short games -- self-play medians
#   324-426 decisions -- at ~4.5-5.3 ms of worker CPU per decision; 32 workers x 64 games in flight fill the learner's
#   two server replicas' batches of 1,024; a task is ~2 min of worker CPU).
TITLE=1846
TAG=${TAG:-20261217}  # the recipe's date: model_checkpoints_generic/bridge_1846_sl_20261217, gpg1846_20261217
DATA_NAME=generic_1846_finished_v1
PLAYER_MIX=${PLAYER_MIX:-3:12.8,4:65.5,5:21.7}
CAPS=3:800,4:900,5:1100
MAX_DECISIONS=1100
MICROBATCH=1024
INFER_BATCH=1024
GAMES_PER_TASK=64
TITLE_MAX_UPDATES=1000  # backstop; the panel's plateau rule decides (docs/rl_model.md "GPU run queue")
# Eval rounds every 100 updates; the panel freezes the snapshots u100 and u250 (complete from u300, so the plateau rule
# can first call at u500), as the 1822 family.
EVAL_EVERY=${EVAL_EVERY:-100}
PANEL_UPDATES=${PANEL_UPDATES:-100 250}
source "$(dirname "${BASH_SOURCE[0]}")/title_recipe.sh"
title_main "$@"
