#!/bin/bash
# 1871 ("The Old Prince 1871"; the code's rules) on the GPU: supervised pretraining of the default-size generic model on
# the finished human games, then policy gradient from it with gen6's recipe adapted, and the eval rounds. Steps and
# environment: title_recipe.sh; the plan, the dry run and the estimates: docs/rl_model.md "1871: data, starts, caps and
# the CPU dry run". NOT LAUNCHED.
#
#   bash scripts/launch/2026-11/bridge/title_1871.sh pretrain         # ~1.5 GPU h; <sl>/family_report.txt
#   bash scripts/launch/2026-11/bridge/title_1871.sh critic           # the critic's start (1 epoch, value refit)
#   nohup bash scripts/launch/2026-11/bridge/title_1871.sh pg > logs/gpg1871.log 2>&1 &   # resumes when re-run
#   bash scripts/launch/2026-11/bridge/title_1871.sh evals | evalloop
#   DRY=1 DRY_ROOT=<scratch> HG=<main checkout>/human_games bash .../title_1871.sh pretrain critic pg  # the CPU dry run
#
# Run from a checkout with human_games/ (the main checkout), or set HG to its absolute path.
#
# The title's name: the engine's is "The Old Prince 1871" (records, checkpoints, start lines carry it); its short name
# 1871 names the files and is what TITLE passes to --title (titles.TITLE_ALIASES maps it, the one place).
#
# Rules: the engine's 1871 on upstream tobymao 389f41a (RL_18xx db22126, branch rules/1871-upstream-sync: c6f8bd434
# auto-floating from the market, cc975d0c8 the Union Bank's emergency money; 67f0772 an emergency issue sells only
# buyable treasury shares). The data and start files below were built on these rules (claude/rl-1871-v2, 2026-12-17);
# generic_1871_finished_v1 and the *.rules0721e11.jsonl start files are the 0721e11 rules' (never trained on).
#
# Data: human_games/generic_1871_finished_v2 (782 finished games, 434,679 / 28,848 train / validation positions; 451 /
# 331 games at 3 / 4 players; the 2026-10 scrape's games that reach the game's end, the code's rules; 0 ambiguous, 0
# unmatched, 12 rules-only decisions skipped; the 34 records both engines refuse dropped -- v1's 6 and 28 president's
# sales while the company's issue was due, cc975d0c8). Starts: human_games/{start,midgame}_positions_1871_{n}p.jsonl
# (the end of the opening -- the pile auction and the first Stock Round --: 498 / 351 at 3 / 4 players; mid-game cuts
# SR2-SR6 of 498 / 350 games; every line replays on the current engine, checked 2026-12-17).
#
# gen6's recipe (scripts/launch/2026-11/gen6_20261110/run.sh) with these departures, each named:
# - Start: the generic 1871 SL checkpoint; the critic from the one-epoch critic run (title_recipe.sh `critic`).
#   League: the SL at T 1.0 and 0.5 (arm A1, as every title since 2026-11-22), then own snapshots (every 50, the
#   latest 4), PFSP per player count -- no other 1871 agents exist.
# - Rules: the code's (the engine's pdf_* options at their defaults, the user 2026-12-01), as the human games; no
#   variant, no import rule. Who acts: BaseGame.rl_mover() (the Union Bank's moves and a corporation it presides are
#   its owner's).
# - Players 3-4 only (Ruby's range; gen6: 2-6), mixed by the finished human games' shares: 451 / 331 of 782 ->
#   3:57.7,4:42.3, as v1's 467 / 343 of 810 (title_recipe.sh MIX_FLOOR 10%: both counts are above it, so the PG mix is
#   the human mix).
# - Decision caps 3:1400, 4:1500 (the CPU smoke's games, docs/rl_model.md "1871 ... Decision caps"): >= 1.5x the longest
#   T 0.5 self-play game of the smoke model that ended within the humans' turns (918 / 907 decisions by turn 12; the
#   humans end at turns 5-12), ~2.1x the human maximum (660 / 685), above the longest all-T 1.0 game (788 / 1,017) and
#   the longest finished PG smoke game (945 / 1,318). NOT 1.5x the longest game: 1871's bank is unlimited, so a game
#   ends only at the last phase (one more OR set after the D) or a bankruptcy, and a policy that stops buying trains
#   plays on to Ruby's turn-100 limit (dnf): 12 of 96 3p and 27 of 96 4p T 0.5 smoke games ran past turn 12, up to
#   2,454 / 6,453 decisions; the cap cuts such a stall at ~2x a human game (the PG smoke: 12 of 208 games, 11 of them
#   4p). Watch p<n>_max_length per update: a rising rate is a stalling policy. The caps hold on 389f41a's rules (the
#   same model's T 0.5 smoke, 96 games per count: longest game by turn 12 895 / 834 -> x1.5 1,343 / 1,251; 16 3p games
#   past turn 12, all by turn 17 and <= 1,163 decisions; 22 4p games, 15 of them past 1,500, 1 dnf; humans' max 659 /
#   684).
# - A capped game scores 0 for EVERY seat (`--max-length-scoring all_lose`; gen6 and every other title: net worth as it
#   stands). On net worth a leader could learn that never buying trains locks its lead in; a draw would pay the
#   trailing seats to stall instead. All-lose pays no one, so self-play learns to finish games.
# - Starts: auction 0.5 = the fresh game (the pile auction played by the policy, the piles dealt by a drawn seed),
#   mid-game 0.3, random opening 0.2 (the auction and SR1 played by uniform random generator moves) -> ~50% fresh games,
#   ~15% mid-game, ~7% random, ~28% human SR1-end starts. The auction always ends (a lot nobody bids on is the
#   receiver's; the engine's way out where nobody can ever pay), so no auction stall (--auction-stall-decisions 0, as
#   every title); no all-pass ending (the 1822 family's redraw never fires).
# - Microbatch 1024, server batches 1024 (as 1867 / 1846: an 1871 position -- 110 hexes, 60 entities -- holds ~17 MB of
#   fp32 activations in a training step, 1867 14.7, 1830 12.4, the 1822 family's 512 / 256 for 25-53 MB: ~18 GB a
#   microbatch before bf16 autocast; docs/rl_model.md "1871 ... Model fit"); games per task 64 (as 1846 / 1867: 2.8-4.2
#   ms of worker CPU a decision -- 1871's generator is cheap, its late operating rounds the dearest -- at ~650 decisions
#   a PG game, ~2.5 s a game against 1846's ~1.7; 32 workers x 64 games in flight fill the learner's two server
#   replicas' batches of 1,024; a task is ~2.5 min of worker CPU).
# - Eval rounds: 1871 has no 5- or 6-player game, so a round is the 4p panel (the learner alone vs SL@0.5, SL@1.0, u100,
#   u250; fair 0.25), the learner alone at 3 players vs SL@0.5 (1v2, fair 0.33), half the 4-player table vs SL@0.5
#   (2v2, fair 0.50) and the 4p 2v2 chain vs 200 updates back -- title_recipe.sh's counts are the mix's, 3 and 4.
TITLE=1871
TAG=${TAG:-20261217}  # the recipe's date: model_checkpoints_generic/bridge_1871_sl_20261217, gpg1871_20261217
DATA_NAME=generic_1871_finished_v2
PLAYER_MIX=${PLAYER_MIX:-3:57.7,4:42.3}
CAPS=3:1400,4:1500
PG_EXTRA=(--max-length-scoring all_lose)  # a capped (stalled) game scores 0 for every seat (header)
MAX_DECISIONS=1500
MICROBATCH=1024
INFER_BATCH=1024
GAMES_PER_TASK=64
TITLE_MAX_UPDATES=1000  # backstop; the panel's plateau rule decides (docs/rl_model.md "GPU run queue")
# Eval rounds every 100 updates; the panel freezes the snapshots u100 and u250 (complete from u300, so the plateau rule
# can first call at u500), as 1846 and the 1822 family.
EVAL_EVERY=${EVAL_EVERY:-100}
PANEL_UPDATES=${PANEL_UPDATES:-100 250}
source "$(dirname "${BASH_SOURCE[0]}")/title_recipe.sh"
title_main "$@"
