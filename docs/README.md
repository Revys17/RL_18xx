# Documents: what each one is for

Two kinds. **Living** documents describe the present: change them in place when the thing changes. **Records** are dated
(a log, an audit, a plan, a design): their text stays, and one line at the top says what came after. New results go into
the month's `training_runs_*.md`; `CLAUDE.md` holds only the present state, the standing rules and the traps.

**Where to look first**: the state of every title -> `CLAUDE.md`, then `training_runs_2026_12.md`. What the bots play and
how to switch them -> `advisor_and_bots.md`. Training a title -> `rl_model.md` "GPU run queue". Changing a rule ->
`CLAUDE.md` "Rules", the title's record, `verification_rituals.md`.

## Start here

| Document | What it is for | Kind |
|---|---|---|
| `../CLAUDE.md` | state, standing rules, commands, architecture, traps | living |
| `../README.md` | what the repository is, for someone new | living |
| `training_runs_2026_12.md` | the policy-gradient runs of 1867, 1822, 1822CA, 1846, 1871, 1822PNW, the bots' checkpoints and why, the strategy review | living until the month closes |
| `advisor_and_bots.md` | the services: ports, deployments, which model plays what, switching, how the bots follow a game | living |
| `advisor_analysis.md` | the site's analysis of finished games (`/api/analysis*`) | living |
| `verification_rituals.md` | the push gate, the neutrality walks, the checks against Ruby | living |

## Training: the title-generic model

| Document | What it is for | Kind |
|---|---|---|
| `rl_model.md` | the model, supervised data, policy gradient, per-title data and recipes, search, serving; status table at the top | living, with dated sections |
| `rl_descriptors.md` | the action layouts and their descriptors | living |
| `rl_encoder.md` | the token encoder, version by version | living |
| `robustness_measurement.md` | the instruments M1-M3 for 1830's weaknesses against people; results to 2026-11-26 | living instruments, recorded results |
| `robustness_test_plan.md` | the plan of the robustness arms A0-A5 | record, 2026-11-14 |
| `bot_weaknesses_2026_11.md` | the user's games against the 1830 bots: five weaknesses | record, 2026-11-14 |
| `gpu_runbook_2026_11.md` | the queue of GPU steps from the 1830 check to the 1822 family | record, closed |
| `rl_bridge_design.md` | the design of the title-generic layer, with the user's decisions | record, 2026-10-16 |
| `rl_bridge_work_packages.md` | the briefs it was built from | record, 2026-11-13 |

## Titles and the engine

| Document | What it is for | Kind |
|---|---|---|
| `g1822_remaining_work.md` | the 1822 family's rules, generator, router: numbers, known issues, printed-rule decisions, rigs | living |
| `g1867_remaining_work.md` | the same for 1867, and the per-commit gates | living |
| `RUST_PORT_1817_1871_1846.md` | the ports of 1817, 1846, 1871: plan and port logs (final records §11.47, §12.52, §13.48; 1871's re-sync §13.49) | record |
| `multi_title_roadmap.md` | status per title; how the engine became multi-title | living status, recorded plan |
| `g1867_port_notes.md`, `g1867_corpus_action_shapes.md` | the analysis before the 1867 port | record, 2026-06 |
| `ruby_reference/` | the Ruby files the 1867 port was read from | record |
| `../engine-rs/PHASE*.md`, `ROUTER_REWRITE_PLAN.md` | the plans of the first Rust engine | record, 2026-04 |
| `../engine-rs/site/fixtures/*/README.md` | where the site layer's test games come from | living |

## The site on engine-rs (another session's)

| Document | What it is for | Kind |
|---|---|---|
| `SITE_ENGINE_RS.md` | step 1: the site layer's API and contracts, 1830 | record; its contracts still hold |
| `SITE_ENGINE_RS_1867.md` | step 2: 1867 | record |
| `SITE_ENGINE_RS_STEP3.md` | step 3a: engine-rs decides the moves | record |
| `SITE_ENGINE_RS_1822.md` | step 4: 1822, 1822CA; §9 1822PNW and the family's log | record, still extended |
| `SITE_ENGINE_RS_1817.md`, `SITE_ENGINE_RS_1846.md`, `SITE_ENGINE_RS_1871.md` | the site layers of these titles | record |

## 1830's own stack

| Document | What it is for | Kind |
|---|---|---|
| `training_1830_notes.md` | module notes, options, rule variants, the search, commands; where its checkpoints are | living |
| `training_runs_2026_10.md` | pg1 to gen4, the exploiters, the value nets | record |
| `training_runs_2026_11.md` | pg2p, gen5, gen6; the generic 1830 check; the new titles' supervised runs | record |
| `longrun_runbook.md` | the harness for months-long runs, deployments, host stability | living |
| `long_run_recipe.md` | the design of the long run lr1 | record, 2026-10-23 |
| `search_learning_design.md` | learning from search: every design and result of the line | record, 2026-10-16 .. 11-01 |
| `azf_diagnosis_2026_11_01.md` | why its last long run got worse | record |
| `value_gate.md` | does the value improve with more games, do dense targets help | record, 2026-10-22 |
| `audit_2026_11_08.md` | an audit of the whole training pipeline | record |
| `network_architecture_v2.md` | the design of the 1830 network | record, spring 2026 |
| `arbitrary_price_actions.md` | the study behind the exact price heads | record, 2026-10-01 |
| `mcts_nn_review.md`, `mcts_nn_roadmap.md`, `mcts_improvements_plan.md`, `PERF_OPTIMIZATION_PLAN.md`, `plans/perf_and_training_improvements.md`, `step1_review.md` | reviews and plans of the first AlphaZero loop | record, spring 2026 |
| `parity_status_2026-06.md`, `pretraining_rust_migration.md`, `rust_engine_bugs.md`, `rust_engine_review_2026-06-09.md` | the move from the Python to the Rust engine | record |
| `rust_engine_corpus_audit.md`, `rust_engine_full_corpus_audit.md`, `cleaning_engine_parity.md`, `full_replay_audit.md` | generated parity reports (`.csv` beside some) | record, spring 2026 |

## Elsewhere in the repository

| Document | What it is for | Kind |
|---|---|---|
| `../extension/README.md` | building, installing and using the browser extension | living |
| `../extension/bot/README.md` | the headless-browser bot for 18xx.games | record: superseded, off |
| `../game_usage.md` | using the frozen Python engine of 1830 | living, frozen subject |
| `../REMOTE_ACCESS.md` | reaching the dashboard and TensorBoard from another machine | living |
| `../roadmap.md` | the author's own list of spring 2026, with where it stands | record |
| `../scripts/launch/2026-10/README.md`, `../scripts/launch/2026-11/*/DESIGN.md` | what each launch script ran, and gen5 / gen6 / pg2p's designs | record |
| `../scripts/robustness/auction_probe/README.md` | the probes behind "Why search stops the bots contesting" | record, 2026-11-25 |
| `../autoresearch/*.md` | an automatic experiment loop on the first model, and the first Rust plan | record, spring 2026 |
| `../rl18xx/agent/llama/README.md` | a placeholder, never started | record |
