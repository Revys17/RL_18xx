# Training runs, December 2026: the generic PG runs of every title, and the bots they gave

Continues `docs/training_runs_2026_11.md` (pg2p, gen5, gen6, the generic 1830 check, the new titles' SL). It starts with
the two runs that began in late November (1867, 1822), goes on with 1822CA, 1846, 1871 and 1822PNW, and ends with the
strategy review that is in progress. 1830's generic runs (arms A0-A5p, A4 to plateau) are in
`docs/robustness_measurement.md`. Written 2026-12-25.

All six runs are policy-only policy gradient on the title-generic model (`main.py policy-gradient-generic`,
`docs/rl_model.md` "Policy gradient for the generic model") with one shared recipe,
`scripts/launch/2026-11/bridge/title_recipe.sh` + `title_<t>.sh`: from the title's supervised (SL) checkpoint, the
critic from a one-epoch start, the placement reward, a league of the SL checkpoint (T 1.0 and 0.5, 12.5% each) and the
run's own snapshots, prioritized starts (1830's arm A4), lr 2e-5, one epoch per update, advantages = the game's reward
minus the critic's value, learner temperature 0.5. Checkpoints:
`model_checkpoints_generic_pg/<run>/{learner,critic}/<u>.pth` in the main checkout (`config.json`, `history.jsonl`
beside them); evals: `logs/eval/<run>/` (`results.txt`, `panel_status.txt`); launchers and logs:
`/home/revys/longrun/experiments/`. None of it is in git.

**How a run is judged** (every match policy-only at T 0.5 from the opening, ~400 games, +- ~.025):

- **Panel**: 4 players, the learner alone against three copies (fair .25) of the SL at T 0.5 and T 1.0 and of two frozen
  early snapshots (1867 u200 / u500, the others u100 / u250). The number is the mean of the four; it is complete once
  both snapshots exist. Plateau = the last two rounds both fail to beat the best earlier mean.
- **Chain**: 4 players, 2v2, against the snapshot 200 updates back (fair .50). The user's rule for 1822 (2026-12-03),
  applied to 1846 and 1822PNW since: go on only while the chain is at or above .55.
- **These are bot-vs-bot numbers against the run's own family. They do not measure play against people**: the user finds
  several of the bots weak, and the policy-only 1867 bots as good as or better than the searched ones, which beat them
  .817 bot vs bot (2026-12-19).

## Summary

| Title (run) | Dates | Updates | Games | Best panel mean | Last chain | Bots play (production, 2026-12-25) |
|---|---|---|---|---|---|---|
| 1867 (`gpg1867_a4_20261122`) | 11-24 .. 11-27 | 2,080 | 2.48M | u1400 .736 (u2000 .700) | u2000 .547 | **u2000**, searched |
| 1822 (`gpg1822_a4_20261127`) | 11-27 .. 12-03 | 995 | 1.16M | u700 .773 (u800 .772, u900 .756) | u900 .437 | **u800** |
| 1822CA (`gpg1822CA_a4_20261203`) | 12-03 .. 12-13 | 1,000 | 1.14M | u900 .908 (u1000 .901) | u1000 .560 | **u1000** |
| 1846 (`gpg1846_20261217`) | 12-17 .. 12-18, extended 12-20 | 1,418 | 1.72M | u1400 .717 | u1400 .515 | **u1400** |
| 1871 (`gpg1871_20261217`) | 12-18 .. 12-20 | 1,000 | 1.34M | u1000 .643 | u1000 .520 | **u1000** |
| 1822PNW (`gpg1822PNW_a4_20261217`) | 12-16 .. 12-17, 12-20 .. 12-25 | 1,000 | 1.23M | u700 .687 (u1000 .637) | u1000 .512 | **u700** |

All but 1867's bots are policy-only at the runs' T 0.5. The 1830 bots are still gen6 u2400 + its critic, searched
(`docs/training_runs_2026_11.md`); 1822MX has SL and critic checkpoints but no PG run and no bots.

Every bot checkpoint is a frozen copy under `/home/revys/longrun/work/bots/<run>/` (with the run's `config.json`, which
gives the bots their temperature).

Panel means are comparable only within one run: each has its own SL and snapshots.

| Round | 1867 | 1822 | 1822CA | 1846 | 1871 | 1822PNW |
|---|---|---|---|---|---|---|
| u300 | - | .639 / .739 | .657 / .771 | .591 / .684 | .535 / .672 | .568 / .672 |
| u400 | - | .696 / .634 | .711 / .664 | .606 / .657 | .558 / .622 | .599 / .582 |
| u500 | - | .719 / .644 | .761 / .706 | .636 / .611 | .592 / .624 | .636 / .637 |
| u600 | .624 / .624 | .727 / .632 | .834 / .731 | .604 / .575 | .596 / .644 | .664 / .634 |
| u700 | - | **.773** / .642 | .884 / .716 | .641 / .545 | .604 / .597 | **.687** / .619 |
| u800 | .659 / .642 | .772 / .585 | .901 / .637 | .647 / .590 | .624 / .575 | .664 / .520 |
| u900 | - | .756 / .437 | **.908** / .617 | .664 / .587 | .618 / .537 | .649 / .517 |
| u1000 | .697 / .542 | - | .901 / .560 | .673 / .585 | **.643** / .520 | .637 / .512 |

(panel mean +- .007-.012 / chain +- .021-.025; 1867's rounds were every 200 updates, 1846 went on: below.)

Rates, all 64 CPUs and the one GPU, evals and bots alongside: hours per 100 updates 1867 3.4, 1822 13.9, 1822CA 23.0,
1846 2.7, 1871 4.2, 1822PNW 11.4 -- close to the estimates made before (3.2 / 12.8 / 19.8 / 2 / 4.5 / 10.4;
`docs/rl_model.md` "GPU run queue"). The 1822 family is bound by its rules generator (1.1-1.5k decisions a game), not
the network. The supervised steps were far cheaper than estimated: 1846 32 min + 5 min for the critic, 1871 16 + 3.

## 1867: `gpg1867_a4_20261122` (2026-11-24 09:19 .. 11-27 13:10)

- 3-6 players, mix 3:22,4:56,5:11.9,6:10, base rules. Queued behind 1830's plateau run, stopped at u2080 (STOP) once
  the plateau rule called (u1800 .710 and u2000 .700 against u1400's .736).
- The chain kept climbing past the panel's peak: u1200 .612, u1400 .595, u1600 .565, u1800 .500, u2000 .547, and
  directly u2000 beat u1200 .639 +- .024 and u1400 .637 +- .024 (4p 2v2, `logs/eval/gpg1867_long_20261127/`): the
  within-family progress an outside panel does not show, as in gen5 and gen6.
- Every game of the run finished (no cap, no dead end).
- Its critic trained on the learner's own rows only (the run predates `--critic-seats all`, 2026-11-25; every later run
  uses it).
- Bots: u600 (2026-11-25), u1200 (11-26), then u2000 **searched** (11-28), with first-play urgency 0.2 since that
  afternoon. The evals behind each and what the user's games said: `docs/rl_model.md` "1867 bots on the local site" and
  "Searching 1867".

## 1822: `gpg1822_a4_20261127` (2026-11-27 13:12 .. 12-03 11:41)

- 3-6 players, mix 3:26.5,4:45.5,5:18,6:10, on the 1822+ rules mix. 995 updates.
- The panel peaked at u700-u800; u900 lost its chain match to u700 (.437 +- .025). The user agreed to the chain rule
  while it ran, and it stopped the run (STOP 2026-12-03 11:31, backstop 1,000).
- approx_kl rose from ~.001 to ~.008 at u846-879 and settled by u930; not explained.
- 137 of 1.16M games ended in a dead end, 147 at the length cap.
- Bots: u300 from 2026-11-29, **u800** from 2026-12-02 (u800 beat u300 .750 +- .028, 240 games, ahead under every rules
  combination; switch `~/longrun/experiments/bots_1822u800_20261202/switch.sh`). u700 and u800 are level on the panel.

## 1822CA: `gpg1822CA_a4_20261203` (2026-12-03 .. 12-13 06:36)

- 3-6 players, mix 3:19.9,4:52.1,5:18,6:10, base rules, from the smallest corpus (114 training games).
- **Two crashes at the start, both one left-over train name.** Ruby's CA `Route#setup` drops an attached pullman without
  detaching it, so "5P+10" stayed as a train's name:
  1. 11:42 at b4b2391, died 12:27 in update 3: the name was not in the layout. b157558 types it by its card.
  2. 12:56 at b157558, died 13:40 in update 3: two legal discards on one policy index. 3ad1389 treats a left-over
     pullman name as a left-over grain name.
  - Restarted 13:48. The user then chose the printed rule (the pullman and the grain train attach for one run, so no
    name is left over): 4b9fb37, resumed from u10 at 16:45. The crashed runs are kept as `..._crashed_u2`,
    `..._crashed2_u2`.
- Went to the u1000 backstop: panel u900 .908, u1000 .901; chain u1000 vs u800 .560 +- .025. **The only run that still
  passed the chain rule where it stopped**; no extension has been run.
- After the reboot of 2026-12-16 the service came back, found the run complete and stopped (`history.jsonl` has three
  extra rows of u1000).
- Before another 1822CA run: rebuild the CA start files, or drop game 264405's SR6 cut from
  `human_games/midgame_positions_1822CA_3p.jsonl`: it was reported not to replay (2026-12-19) since the small mail
  contracts pay as written (8c747e1). Not re-checked for this record.
- Bots: **u1000**, dev 2026-12-16 23:33, production's service 12-17 03:04 (switch
  `~/longrun/experiments/bots_1822CA_20261217/switch.sh`), tables on the production site since 12-17. The first dev
  games found the next fix, b59aa69: a Route step must be skipped where Ruby's load skips it (the engine let a
  corporation left without a route by its own lay run an empty route, which Ruby refused). It is a rules fix for the
  whole 1822 family; of the legal-move walks only 1822CA's moved, at such forced moves.

## 1846: `gpg1846_20261217` (2026-12-17 .. 12-18, extended 12-20)

- The user chose 1846 and then 1871 as the next titles (2026-12-16). 3-5 players, mix 3:12.8,4:65.5,5:21.7,
  base rules, the printed issue timing in self-play, the blind draft hidden from the mover.
- SL (`bridge_1846_sl_20261217`): 10 epochs in 32 min, top-1 .687 / top-5 .925 on 60,612 validation positions (chance
  .276), win CE .847 against 1.409 for equal odds: its value heads are informative, unlike the November titles' SL runs.
  Critic start: win CE .895.
- **Died after u151** (2026-12-17 08:52): one game with no legal move (a gap in 1846's generator) failed the whole run.
  Since 44171a9 such a game ends as it stands (termination `no_legal_move`, its log kept under `<run>/games/`).
  Resumed from u150 at 10:55. No game has ended that way since, so the generator's gap is not found.
- u1000 on 2026-12-18 (backstop): panel .673, rising almost every round, chain .585. As the one new title that had not
  plateaued it was extended behind 1871 (`gpg1846_ext2000`, up to u2000):

| Round | Panel | Chain vs 200 back | 3p 1v2 / 4p 2v2 / 5p 1v4 vs SL |
|---|---|---|---|
| u1000 | .673 | .585 | .960 / .882 / .700 |
| u1100 | .690 | .556 | |
| u1200 | .657 | .520 | |
| u1300 | .687 | .550 | |
| u1400 | **.717** | .515 | .960 / .932 / .713 |

- Stopped at u1418 (2026-12-20 17:17) by the chain rule after u1400's round, to give the GPU back to
  1822PNW (u1200's .520 was already below the line, and the run had gone on).
- **u1400 vs u1000**, the bots' settings, ~400 games each: 4p 2v2 **.582 +- .025**, 4p 1v3 **.297 +- .023** (fair .25)
  (`~/longrun/experiments/bots_1846u1400_test_20261220/`).
- Bots: u1000 from 2026-12-19 (production's tables that evening), **u1400** since 2026-12-22 23:24 (the user: "Yes
  update the bots"; switch / rollback to u1000 `~/longrun/experiments/bots_1846u1400_20261223/switch.sh`).

## 1871: `gpg1871_20261217` (2026-12-18 11:18 .. 12-20 06:09)

- 3-4 players, mix 3:57.7,4:42.3, the code's rules (no `pdf_*` option), on upstream 389f41a. The queue's first start
  failed at `uv sync` (systemd user units don't have `~/.local/bin` on PATH; `queue.sh` exports it now).
- SL (`bridge_1871_sl_20261217`): 16 min, top-1 .693 / top-5 .930 (chance .373), win CE .899 against 1.193. Critic start
  .887.
- **A game at its decision cap scores 0 for every seat** (`--max-length-scoring all_lose`, 1871 only; every other title
  scores net worth as it stands): 1871's bank is unlimited, and the smoke model stalled in 12-28% of its self-play
  games. In the run 1.6% of the games were capped over the first 100 updates and 0.4% over the last 100 (8,004 of
  1.34M).
- u1000 on 2026-12-20 (backstop): panel .643, its best; chain .520, so near its plateau.
- Bots: **u1000** since 2026-12-25 (dev 01:53, production 02:37; switch
  `~/longrun/experiments/bots_1871pnw_20261225/switch.sh`).

## 1822PNW: `gpg1822PNW_a4_20261217` (2026-12-16 23:29 .. 12-25 08:53)

- 3-5 players, mix 3:36,4:49,5:15, base rules. Paused at u40 (2026-12-17 03:35) when 1846 took the GPU. Its resume on
  2026-12-20 17:26 refused to start because the pause's `STOP` file was still there; two idle hours later the file was
  removed and it resumed (19:17). **A run paused with `STOP` needs the file deleted before `resume.sh`.**
- Panel best at u700 (.687), then .664 / .649 / .637; chain .520 / .517 / .512. An extension to u2000 was queued on the
  condition of a chain of .55 at u1000 and did not start.
- Against the SL alone it has been about flat since u300 (4p 2v2 .87-.90); the later gains are over its own snapshots.
- 0.5% of the last 100 updates' games were capped at 1,800 decisions (next to none in the first 100).
- Bots: **u700** (the best panel), chosen on 2026-12-25 with the run at u947; u1000's round changed nothing.

## The bots, 2026-12-25

The user, 2026-12-25: "I want bots on the site for every game we've trained for." Both bot services
(`rl18xx-bot-backend` :5004 for production, `rl18xx-bot-backend-next` :5014 for dev) run deployment
`/home/revys/longrun/deploy/advisor-20261225` (53c27fd); `/api/health` names each title's checkpoint. Production has
tables with bots for 1830, 1867, 1822, 1822CA, 1846, 1871 and, since that morning, 1822PNW. How each title's bots follow
and move: `docs/rl_model.md` "Serving generic checkpoints" and the per-title sections; the driver is
`rl18xx/agent/advisor/titled.py`.

| Date | Switch (`~/longrun/experiments/...`) | What changed |
|---|---|---|
| 12-02 | `bots_1822u800_20261202` | 1822 u300 -> u800 |
| 12-16 / 17 | `bots_1822CA_20261217` | + 1822CA u1000 (deployments advisor-20261217, -b with b59aa69) |
| 12-19 | `bots_1846_20261219` | + 1846 u1000; then -b with 1822CA's small mail contracts as written (8c747e1) |
| 12-22 | `bots_1846u1400_20261223` | 1846 u1000 -> u1400 |
| 12-25 | `bots_1871pnw_20261225` | + 1871 u1000, 1822PNW u700 |

Each `switch.sh apply|rollback <unit>` swaps the running command line and waits for `/api/health`.

**The services do not come back after a reboot** (2026-12-23): the bots (:5004, :5014) and the advisors on :5002 and
:5022 are transient systemd user units with `Restart=no`, and so are the training units. Only :5012 is an enabled unit.
The one-time bring-up unit used on 2026-12-16 is spent, and its saved units are older than today's bots.

## Strategy review (2026-12-25, in progress)

The user asked for it (2026-12-25): better results and less cost, in training and in play. Scripts and logs:
`/home/revys/longrun/experiments/strategy_review_20261225/`. **No conclusion on training strength exists yet.**

What no main run had varied since pg3 (2026-10-06): lr 2e-5, one epoch per update, and the advantage = the game's final
reward minus the critic's value of the decision.

- **Lambda-return advantages** (`policy-gradient-generic --advantage-lambda`, 92e583f, off by default = 1.0): judge a
  decision by the critic's change to the seat's next kept decisions instead of by the game's end. No extra network
  calls. Offline, on 1,100-1,750 saved games per run from u541-599, with the critic of u540 (`clean.log`):
  - At 0.8 on the sampled rows the advantages' standard deviation falls ~60% (1846 .281 -> .114, 1867 .283 -> .109,
    1822PNW .292 -> .114).
  - Usable signal = the projection of the policy gradient on the direction the run's weights later took (1846: u600 to
    u1000 and to u1400), against its noise. 1846: t 2.6 with today's advantages, 4.3-4.8 at 0.8 on the same rows, i.e.
    roughly 2-4x the signal per game. **1867 and 1822PNW: inconclusive** (no estimator reaches t 2, today's included).
- **Recipe test on 1846** (`recipe_test_1846_20261225/`, unit `rl18xx-recipe46`): the run's recipe from the same SL and
  critic start for 200 updates with one change, judged against `gpg1846_20261217` at the same and at later updates. Arm
  `rt46_lam08` (`--advantage-lambda 0.8`) runs since 2026-12-25 09:20; `rt46_lam08lr4` (the same + lr 4e-5) is queued.
  No evals yet.
- **Play temperature** of the bots' checkpoints, 4p 2v2 against themselves at T 0.5 (`temps/`):

| Title | T 0.25 | T 0.05 | games |
|---|---|---|---|
| 1846 u1400 | .506 +- .014 | **.545 +- .014** | 1,200 |
| 1867 u2000 (policy-only) | .520 +- .014 | .497 +- .014 | 1,200 |
| 1871 u1000 | .517 +- .014 | .518 +- .014 | 1,200 |
| 1822 u800 | .483 +- .020 | .473 +- .020 | 600 |
| 1822CA u1000 | .485 +- .020 | .463 +- .020 | 600 |

  Only 1846 at T 0.05 gains beyond noise, and that is not confirmed at 1v3; the bots stay at T 0.5. 1822PNW was not
  tested.

## Open threads

- 1822CA is the run with room left by its own rule (chain .560 at u1000).
- 1846's generator gap (one position with no legal move) has not been located.
- The 1822 family's generator posts `"subsidy": 0` in a run's wire (`engine-rs/src/g1822/legal.rs`); the engine and the
  site compute the subsidy themselves, so only the site's checks notice. To fix with the next engine change (pins).
- The searched 1867 bots use a critic trained on the learner's own rows, which gave 1830's critics a bias toward the
  player to move (`docs/robustness_measurement.md` "Why search stops the bots contesting"). Not measured on 1867.
