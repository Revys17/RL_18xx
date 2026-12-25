# The 1830 training stack: module notes

*Living reference, 2026-12-25: the details of the 1830-only ("legacy") stack that used to sit in `CLAUDE.md`, moved here
unchanged except for status words. The flat 1830 network (`model_transformer.py`), its MCTS, search learning, the long
run and their options. For the title-generic stack that trains every other title see `docs/rl_model.md`.*

**Where this line stands.** The strongest 1830 systems came from policy gradient without search: gen4 -> gen5 -> gen6
(`docs/training_runs_2026_10.md`, `_11.md`). gen6 u2400 + its critic, searched at play time, is what the 1830 bots and
the advisor run. The search-learning line -- az1-az8, azl, the long run lr1 (ended by the user on 2026-10-31), azf
(worse than its start: `docs/azf_diagnosis_2026_11_01.md`), then the policy-iteration loops at 4 and 2 players and az0,
a 2-player run from a fresh network (2026-11-02 .. 11-09, recorded only in
`/home/revys/longrun/experiments/{azs,loop,loop2p,az0}*`) -- did not replace it, and nothing of it runs today. lr1's
promoted values (`model_checkpoints_value/lr1/promoted/` in the lr1 work dir) are its lasting product. 1830's newer
generic runs (arms A0-A5p, A4 u1528) are in `docs/robustness_measurement.md`.

**Where the checkpoints are.** `model_checkpoints_pg/...`, `model_checkpoints_search/...` and
`model_checkpoints_value/...` in the text below are not in the main checkout: `/home/revys/longrun/work/lr1/` holds the
league members, gen4-gen6 and lr1's values; the worktree `.claude/worktrees/gpu-experiments-training-93d287/` holds
every October run and the value nets (value_v2 = `.../20261004_134558_804974562/26.pth`, which the running bots load
from there: do not remove that worktree).


## Modules (`rl18xx/agent/alphazero/`)

- **Models**: two architectures, **v2 is the default**.
  - `model_transformer.py` (**v2**): hex-map attention + entity attention + cross-modal fusion + FiLM phase
    conditioning; factored policy head over the ~26,537-action space (26,535 base actions + 2 D-train depot slots,
    `action_index.rs` `POLICY_SIZE` 26537) plus per-player value, with auxiliary losses.
  - `model.py` (**v1**): GNN using GATv2Conv (PyTorch Geometric). Superseded by v2.
- **Encoder** (`encoder.py`): Converts game state into tensors (node features, edge index, game state vector).
- **Action Mapper** (`action_mapper.py`): Bidirectional mapping between action indices and game `Action` objects. Must
  agree with the Rust `action_index.rs` layout.
- **MCTS** (`mcts.py`): Python MCTS with configurable c_puct, Dirichlet noise, parallel readouts. An optional Rust tree
  (`rust_mcts_player.py` → `engine_rs.RustMCTSPlayer`) is used when `config.use_rust_mcts` is set.
- **Self-Play** (`self_play.py`): Generates training games (defaults to the Rust engine via `RustGameAdapter`). Writes
  examples to `training_examples/` (selfplay + holdout split).
- **Training** (`train.py`) / **Dataset** (`dataset.py`): Network training from LMDB-stored examples.
- **Config** (`config.py`): `ModelConfig`, `TrainingConfig`, `SelfPlayConfig` dataclasses.
- **Checkpointer** (`checkpointer.py`): Model save/load with versioned directories under `model_checkpoints/`.
- **Inference server** (`inference_server.py`), **metrics** (`metrics.py`): `Numerics/*` logs per-block activation peaks
  and weight norms.

## Supervised pretraining, the AlphaGo-style stages, the old loop

- **Pretraining** (`pretraining.py`): Supervised pre-training from human game data (JSON exports from 18xx.games;
  cleaning uses the Rust engine). Two-stage by default: a joint run with a small value-loss weight, early-stopped on
  validation loss, then the value heads are re-fit on the frozen best checkpoint (`_refit_value_heads`) because on
  ~2,900 games the value head memorizes after under an epoch while the policy keeps improving. Logs value winner
  accuracy vs. the equal-odds baseline each epoch. `main.py convert` keeps forced positions (exactly one legal action
  index) by default — dropping them (`--skip-forced`, as self-play does) made pretraining clearly worse (lmdb_v5/lmdb_v6
  skip them; lmdb_v6k keeps them). Each human action must match exactly one policy index (`_matching_choices`: token
  cities resolved through the board, train purchases by the seller, CS/DH abilities as the private); ambiguous or
  unmatched actions are skipped and counted, never guessed. lmdb_v5 and earlier took the first match, so ~2% of their
  labels (most `place_token`, some `buy_train`) were wrong. The train/validation split is a hash of the game id
  (`in_validation_split`), stable across conversions from lmdb_v6 on.
- **AlphaGo-style stages**: the supervised policy, then -- with no search -- (a) `main.py policy-selfplay`
  (`policy_selfplay.py`) plays fast policy-only games (~60k games/hour on 48 workers) and keeps a few positions per game
  as value-network data (value nets live in `model_checkpoints_value/`, trained with `main.py pretrain --model-dir
  model_checkpoints_value --policy-loss-weight 0 ...`); (b) `main.py policy-gradient` (`policy_gradient.py`) refines the
  policy by PPO-clipped policy gradient against the supervised policy and a pool of its own snapshots, with a KL penalty
  to the supervised policy and a separate critic (a value net, trained on as it goes; since 2026-11-25 on a sample of
  every seat's decisions, `--critic-seats all`: a critic trained on the learner's own rows -- every run before,
  gen4-gen6 and A4 included -- overrates the player to move by ~.05 placement points, ~.2 in the auction, which biases
  any search it values; docs/robustness_measurement.md "Why search stops the bots contesting"); checkpoints in
  `model_checkpoints_pg/<run>/`, progress = `score_vs_sl` in `history.jsonl` / TensorBoard `PG/*`.
  `composite_model.PolicyValueComposite` searches or serves with one network's policy and another's value
  (`eval_head_to_head.py` player `<policy>+<value>`); `run_values_encoded` / `forward(value_only=True)` skip the policy
  head (~2/3 of a forward). A much better value net (2026-10-06: v2, 400k policy games) did not make 64-readout search
  stronger, which is why the policy-gradient stage came next (that search result is void: see "MCTS selection Q" below).
- **Loop** (`loop.py`): Orchestrates self-play → train → gate iterations. Configured via `loop_config.json`
  (hot-reloaded), status in `loop_status.json`. `selfplay_overrides` (a dict of `SelfPlayHyperparams` fields, e.g.
  search settings) applies to every self-play game; `eval_every` runs a background head-to-head of the current best
  against the run's starting checkpoint (`scripts/eval_head_to_head.py`; `Eval/Score_vs_Start`,
  `logs/loop/eval_history.jsonl`; 0.5 = no stronger). Gating is usually off (`--no-gate`), so this eval is how a run's
  strength is tracked.
- **Value-head memorization**: every position of a game shares one outcome, so the value head memorizes games quickly
  (train-window CE far below new-game CE). Self-play training uses `TrainingConfig.value_stop_grad` (value heads on
  detached trunk features) with `value_lr_multiplier` 0.3; the loop logs `Value/CE_New_Games` vs
  `Value/CE_Trained_Window` each iteration. `scripts/value_overfit_replay.py` replays a finished run's training under
  other settings to compare them offline. A resigned game's value target names the player the search was confident in
  (`self_play.resigned_result`), not the net-worth leader at the resign point.

## League and goal exploiters (policy gradient)

- **League and goal exploiters** (policy-gradient, 2026-10): `--population <json>` (members under
  `model_checkpoints_pg/populations/`, `min_share` pins a member's minimum share) samples opponents by PFSP ((1-p)^2 on
  the learner's mean score against them), deals the learner 1-3 seats per game (`--learner-seat-weights`), and adds the
  learner's own snapshot every `--league-snapshot-every` 50 updates (at most 4 kept); a resume picks up new population
  members. With `--player-mix` (mixed player counts, gen6) PFSP is per count (`CountLeague`, 2026-11-12): each count has
  its own `--opponent-slots` servers and its own rates, credited only by its games (pooled, a 2-player specialist the
  learner beat at 3-6 players was drawn for ~3% of 2-player games while it won 98% of them); `min_share` pins apply at
  every count unless the member's `min_share_players` (e.g. `[4]`) limits them (gen6 from u1720: its 4-player exploiters
  held ~half the draws at every count while it beat them 70-89%). `--reward` sets a goal: `win`, `placement`
  (1/0.5/0.2/0 by finishing place; `placement:1,0.3,0.1,0`), `bankrupt` (+0.5 when another player's bankruptcy ends the
  game), `president:<CORP>`, `rusher`, `rust` (+0.1 per opponent train its purchase rusts); with a shaped reward the
  critic's score head learns it and is the baseline (`<policy>+<critic>#score`). Goal exploiters start from ckpt 10 with
  2 seats against a fixed main checkpoint and join the population. `--auction-fraction` starts that share of games at
  the private auction. The main line was **gen4 = `model_checkpoints_pg/rab_place_20261014/learner/1800.pth`**
  (placement reward, which won a reward A/B against win and a blend; history in `docs/training_runs_2026_10.md`, launch
  scripts in `scripts/launch/2026-10/`), then gen5 (4 players from gen4, `gen5_20261107/learner/2800`) and **gen6 (2-6
  players from gen5, `gen6_20261110/learner/2400`, the bots' model since 2026-11-13)**: `docs/training_runs_2026_11.md`,
  launch scripts and results in `scripts/launch/2026-11/{gen5,pg2p,gen6}_*`. Judge checkpoints by policy-only 2v2
  **and** 1v3 evals (`eval_policy_only.py --a-seats 1`): table composition changes 4-player results (an exploiter at
  parity 2v2 can be at 0.16 alone).

## Self-play starts and player counts

- **Self-play starts at the first Stock Round** (`start_positions.py`, `SelfPlayHyperparams.start_positions_path`): 80%
  from the real post-auction position of a 4-player human game (`human_games/start_positions_1830_4p.jsonl`, built by
  `scripts/build_start_positions.py`), 20% (`random_start_fraction`) from a random auction ending reached through legal
  actions (each private to a random player at a multiple of $5 in [face, 2x face]; the SV, which can't be bid on, goes
  at face or -- in a quarter of them -- $5-$20 below after all-pass rounds, free at $0; random B&O par). Training
  examples cover only the self-play decisions. The waterfall auction itself is to be trained separately. Policy-gradient
  runs can also start a share of games mid-game (`--midgame-fraction`): a human game cut at the start of Stock Round 2-6
  (`human_games/midgame_positions_1830_4p.jsonl`, built by `scripts/build_midgame_positions.py`), because self-play from
  SR1 settled into slow games that rarely reach trainless companies, lethal dumps or bankruptcies (2026-10-07: agents'
  dumps hit a trainless company 10% of the time vs humans' 38%). Rebuild both files after a rules fix: the `_v2` files
  (2026-10-17, the policy-gradient and search-learning defaults) replay under the current engine, while 13 of the old
  mid-game file's 1,933 games no longer do. Both generators skip a start that fails to replay and draw another
  (`start_positions.replayed_start`), counting it as `skipped_starts` in the history; a nonzero count means the file is
  stale.
- **Player count** (`--num-players`, default 4; 2026-11-07): `rollout_targets.py games`, `search-learning`,
  `policy-gradient`, `value-train`, `eval_head_to_head.py` and `eval_policy_only.py` play 2-6 player games (the
  network's value head has 6 seats; padded seats are masked). Two players: placement points 1/0
  (`policy_gradient.default_placement_points`), the policy-gradient learner and a search-learning league member each
  hold 1 of 2 seats, evals are 1v1 in both seatings (equal = 0.5); everything else follows each game's own seat count
  (targets, slicing of the value outputs, `rollout_targets free`'s state width). Start files default by count
  (`human_games/{start,midgame}_positions_1830_<N>p_v2.jsonl`: 2p 184 starts / 178 mid-game games from
  `1830_clean_20261017`, built with `--num-players 2`) and a generator refuses a file without games of its count
  (`start_positions.check_start_files`; the fallback was silent random starts). Not ported: `eval_ladder.py` (2v2 / 1v3
  modes), `value_refit.py`, `value_gate.py`, `policy-selfplay`, the old AlphaZero loop
  (`tests/agent/alphazero/test_two_player.py`).
- **Game limits count decisions**: `max_game_length`, `resign_min_move`, `softpick_move_cutoff` and
  `auction_stall_moves` count moves where the player had more than one legal action (`MCTSPlayer` /
  `RustMCTSPlayer.decisions`). Forced actions are applied automatically (collapsed into the preceding search edge) and
  are never training examples. The search trees only bound engine actions as a safety net (`max_engine_actions`, both
  engines).

## Rule variants of self-play

- **Rule variant `auction_unlock`** (both engines, off by default; `set_auction_unlock` in Rust,
  `BaseGame.auction_unlock` in Python): an all-pass waterfall-auction round discounts the next private by $5 like the SV
  when nobody has bid on it. Real 1830 only discounts the SV, so an auction where everyone keeps passing never ends —
  self-play kept hitting that; humans pass with a non-SV private next in ~5% of games. Gate games and self-play games
  that start at the auction turn it on (`SelfPlayHyperparams.auction_unlock`); start-position games, human import and
  arena don't. It is training wheels: the loop logs how often it fires (`SelfPlay/Auction_Unlock_Game_Rate`) so it can
  be turned off once self-play stops locking the auction.
- **Rule against train shuffling** (both engines, the user's rule, 2026-10-31; off by default: `set_no_buyback_rule` /
  `no_buyback_rule` in Rust, `BaseGame.no_buyback_rule` in Python; `start_positions.new_game` turns it on, so every
  generator and eval does, and so do arena and the old loop): one president's corporations may buy each other's last
  train in at most 2 ORs in a row (`SHUFFLE_MAX_ORS`); in the next OR a corporation that needs a train buys it from the
  depot or goes bankrupt. Purchases within an OR (moving money around) and of spare trains are never limited
  (`BaseGame.shuffle_runs`: president -> (OR serial of the last such OR, ORs in a row); `or_serial` counts operating
  rounds; `train_buyback_blocked`). Why: every bot passed trains between its corporations at $1 to keep lost positions
  alive (lr1's ladder games: 2-4 buybacks per player-game vs humans' 0.12; such purchases 3+ ORs in a row in 77% of bot
  games vs 6.9% of 3,612 human games; bot games ended in a bankruptcy 7-11% of the time vs humans' 28%). Rules that look
  at one corporation or one train leak (an exhaustive search of an abstract model of one president's corporations: a
  corporation holding two trains lends one, or the turn order alternates): an endless shuffle needs a last-train
  purchase in EVERY OR, so a cap on ORs in a row closes it for any number of corporations and trains. Earlier versions
  (e342a31 buyback-only, 5ce13f9 no purchase from any corporation on the next turn) are gone. Legal-move lists only
  (Rust factored enumeration, `ActionHelper`, `FactoredActionHelper`); `process_action` accepts the move, so human
  import and the advisor (engines built directly: rule off -- the importer's action substitution would otherwise swap a
  human purchase for another train; only the bots' own move search turns it on, `autoplay.bot_position`) and saved games
  replay. `search_data` records `no_buyback_rule` per game and replays with it (older games: off); tests:
  `tests/test_train_shuffle_rule.py` (two lr1 fixtures).

## The Rust search

- **MCTS selection Q**: both engines default to minigo's `W / (1 + N)` with unvisited children at 0. Values here are 0-1
  win shares (0 = certain loss), so that reads unexplored moves as losses and, with c_puct ~2-3 against sibling value
  gaps of ~0.02, the search mostly follows the prior. `SelfPlayHyperparams.mcts_mean_q` (both engines; Python's tree
  since 2026-10-21) switches to mean Q with first-play urgency at the parent's value (`fpu_reduction`); an open-price
  move's price grandchildren follow the same rule, first-play at the move's own value (before 2026-10-21 they always
  read minigo's Q, so mean-Q price search stuck to the price head's mode: docs/search_learning_design.md "Price
  grandchildren"). Note `c_puct_by_round` overrides `c_puct_init` in every 1830 round. **Every Rust-MCTS result before
  2026-10-16 is void**: the tree took a node's player to move from the active *player*, empty on a corporation's turn,
  so every operating-round node searched for seat 0 whoever was moving (fixed 3217c28: `BaseGame::acting_player_id_pub`
  is the active corporation's president, as in `RustGameAdapter.active_players`). It showed as a seat-0 edge growing
  with search (seat 0 won up to 0.50 of search-eval games; policy-only evals 0.25 per seat) -- check `seat_win_rate` in
  eval summaries. It voids the AlphaZero-loop self-play targets, the "value-driven search plays worse" and "a better
  value net doesn't help search" results, and the advisor's search before that date; the policy-gradient line never
  searched. Two more search issues (options, off by default until games pick settings): a virtual loss lowers W but not
  N, so a batch re-selects unexpanded children and every copy was backed up as a visit (`@64` with `parallel_readouts`
  32 evaluated ~17 distinct positions; at > 20 legal moves the top-k mask sends the whole first batch to the top-prior
  move) -- `dedupe_leaves` (eval `:dedupe`) backs each distinct leaf up once, as minigo does; and a policy-gradient
  learner *is* softmax(logits / learner_temperature) while the tree used temperature 1 -- `prior_temperature`
  (`ptemp=`). gen4's policy is so sharp that even @800 the search leaves its top move at only ~3-8% of positions
  (`scripts/search_decision_diag.py`); `scripts/search_override_rollouts.py` plays both moves out to check whether those
  departures are better. In head-to-heads, `--softpick` samples the first decisions from visit counts, so a lower
  budget's flatter visits also mean a more random opening. **Gumbel root** (option, off: `SelfPlayConfig.gumbel_k` > 0,
  eval `:gumbel=<k>`, `gscale=` / `cvisit=` / `cscale=`; `engine-rs/src/gumbel.rs`, Danihelka et al. 2022 / mctx): top-k
  root moves by Gumbel noise + log-prior, sequential halving over exactly the budget, plays argmax(g + logits +
  sigma(q)) (no softpick, no Dirichlet noise) and records softmax(logits + sigma(completed q)) in `searches_pi`;
  sigma(q) = (c_visit 50 + max N) * c_scale 1 * q on the mover's 0-1 share, unvisited moves completed by the root's
  v_mix. Below the root PUCT is unchanged; a price-bearing root move is one candidate whose q aggregates its price
  grandchildren, and plays its most-visited price. Logits are the tree's priors, i.e. after `prior_temperature`.
- **Lockstep search** (`lockstep.py`, `engine-rs/src/mcts_lockstep.rs`): one worker searches many Rust trees at once.
  `RustMCTSPlayer.start_search()` gives a `TreeSearch` (or None at a single legal move without an open price); each
  `LockstepSearcher.round()` has every tree select its next batch exactly as `tree_search` does, encodes all leaves
  natively into one stacked request per network (`BaseGame.encode_canonical_py` / `mcts._native_encode`, bit-for-bit
  `_rust_encode`: tests + `scripts/check_native_encode.py` on 146k human positions), and scatters the server's sparse
  legal priors, values and price rows back in Rust; `PolicyRequest`s (a policy player's move) ride in the same requests.
  A lockstep tree ends identical to the same tree under `suggest_move` (test_lockstep_search.py); the one difference is
  that an unexpanded root gets a one-leaf expansion round. `eval_head_to_head.py --games-per-task N` uses it; a future
  self-play generator should too. 2026-10-17, CPU, stub network: ~210 vs ~850 us of worker time per evaluation, and with
  an inference server and 8 workers 15.9k vs 4.1k evaluations/s (the old path's server spent 65% receiving 17-leaf
  requests). Search-tree nodes log only the actions since the root (`root_log`; games handed to Python get the whole
  log): cloning and freeing each node's full JSON action log was most of an expansion late in a game. What is left per
  evaluation is mostly the engine: cloning and freeing each node's `BaseGame` and its legal-move enumeration
  (`scripts/bench_leaf_costs.py`).

## Search learning

- **Search learning** (`search_learning.py`, `main.py search-learning`; docs/search_learning_design.md steps 3-4,
  2026-10-17; run as az1-az8, azl, lr1's generator and azf): expert iteration. Each worker plays `--games-per-worker`
  games in lockstep (`Generator`, games carried across 30-s pool tasks); a decision with several legal moves is searched
  with probability `--p-full` (0.25) at `--n-full` (200) readouts with the validated value-driven settings and becomes a
  row (`SearchRow`: native encoding, legal moves, target, price-cell target, outcome filled in at the game's end); the
  other decisions are policy moves at T in the same lockstep rounds. The policy is softmax(logits / T), T = the starting
  run's `learner_temperature` (0.5 for gen4); loss = CE of log_softmax(logits / T) to the target over the legal moves +
  the price-cell CE + KL to a moving anchor at T (`--kl-target`, `--anchor-every`); the critic (the search's value)
  trains on 32 rows per game, each once, with `policy_gradient.critic_losses` (win CE + score head on placement points).
  Rows go into a replay window (`--window-rows`); each update waits for `--rows-per-update` new rows and takes
  `--steps-per-update` steps (reuse = steps * minibatch / rows per update; no importance ratios -- the targets don't
  depend on the behaviour policy). `--target visits` (default) uses KataGo's policy-target pruning
  (`pruned_child_n_at_root`, `--visit-target raw` for the whole distribution): on gen4 the raw visits put 12-19% of the
  target on moves its policy gives < 1% (first-play exploration), KL(target || policy) 1.6-2.4 nats against 0.2-0.35
  pruned (`scripts/search_target_stats.py`); `--target gumbel` uses the completed-Q target. Q-based targets on the PUCT
  root (2026-10-19, `search_targets.py`, docs "Q-based policy targets"): `--target cq` (softmax(logits + sigma(completed
  q))) / `rpo` (Grill et al. 2020), `--fast-row-weight` (fast searches as weighted rows), `--q-normalize` (min-max Q in
  PUCT; measured worse, keep off). **KataGo surprise weighting (`--surprise-weight`) drove the flattening of az2b-az5**
  (cq with it broadened 0.57 -> 0.68 in 28 updates, without it held 0.52); the policy-only strength still fell without
  it (near-greedy 0.434 -> 0.382). Run dir like policy-gradient's under `model_checkpoints_search/`, history `SL/*`.
  Generation per worker on the CPU with a free network (`scripts/bench_search_selfplay.py`): ~180 decisions/s at n_full
  64, ~77 at 200 (~17.6 / ~52 evaluations per decision), so on the GPU the network is the limit.
- **az2 options** (search learning, 2026-10-18, all off by default; docs/search_learning_design.md "az2's training
  side"): `--target gumbel` is the default now (never worse than PUCT at equal budget, 0.738 at 16 readouts; but a
  Gumbel root spends its whole budget every search, so `--reuse-tree total` saves no evaluations with it). `--shared`:
  one network -- the server loads the learner alone and the search reads its own value heads
  (`composite_model.SharedValueModel` for `#score` / `#blend=<w>`), the value loss joins the policy loss on one forward
  (`--value-loss-weight`, value heads at `--critic-lr` in their own optimizer group, `--value-stop-grad`). Start it from
  a learner whose heads were refit to its critic (`scripts/refit_value_heads.py`, `value_refit.py`: heads-only with the
  trunk frozen, then optionally the whole network with a KL anchor on the policy; gen4: held-out win CE 1.198 stale ->
  0.951 heads -> 0.936 fine-tuned vs the critic's 0.909, policy KL 0.0026). Every search records its root value;
  `--value-nstep n` / `--value-lambda l` mix the outcome with later root values (`--value-bootstrap-weight`);
  `--aux-loss-weight` trains training-only heads (final net-worth / cash shares, floated corporations;
  `ModelTransformerConfig.aux_seat_targets`, never run by `forward`); `--surprise-weight` is KataGo's policy surprise
  weighting; `--critic-positions-per-game 0` trains the value on every row. History: `critic_outcome_ce` (vs the outcome
  whatever the target), `search_value_ce`, `surprise_*`, `aux_*`.
- **Search speed-ups** (2026-10-18; docs/search_learning_design.md "Speed"): (1) the inference server's packed fast path
  (default, bit for bit the old replies): `PackedStates` go to the model as stacked numpy arrays
  (`model_transformer.packed_arrays`/`packed_inputs`/`run_packed`, one input set for policy + critic; legal indices
  pickled flat as `LegalIndices`). Keep torch CPU ops off hot paths in servers: torch's intra-op pool on the loaded
  machine made a 12 MB `torch.cat` take 190 ms (24 threads) vs 0.5 ms (2); run with `OMP_NUM_THREADS=2`. (2)
  `--dedupe-maps` (`LockstepSearcher(dedupe_maps=)`, `mcts_collect_leaves(..., dedupe_maps=True)` -> `map_index`): each
  distinct hex map of a request once; the map encoder (77% of a 600-state forward, its only input the map) runs per map:
  2.3-10x less GPU work, outputs within float rounding. (3) `--server-replicas N` (`start_inference_server(replicas=)`,
  `ReplicatedServerHandle`; worker w -> replica w % N): one replica's forward overlaps another's receive/reply; the
  collector-thread pipeline (`InferenceServer(pipeline=True)`) is slower (GIL). (4) `--reuse-tree total` (KataGo
  maxVisits: a kept subtree's root visits count toward 1 + n; `additional` = suggest_move's / eval's count): trees
  advance along every move (`advance_root_to(move, price)`, `root_log_matches`), dropped on a network version change or
  where the tree priced an open-price forced move itself; ~87% of root visits inherited, evaluations per decision 90 ->
  21. All four together: 68 -> 492 decisions/s with 10 workers (`scripts/bench_search_generation.py`); defaults stay off
  for (2)-(4). (5) **Staged replies** (2026-10-19, default, bit for bit: `InferenceServer(staged_replies=True)`, bench
  flag `legacyreply` = the old path; docs "Reply path"): a reply's legal-prior gather, values and price rows went to the
  host in five separate GPU round trips, and on the GPU other processes time-slice each one waited for the server's next
  slice (az8's servers: `replies 34.5%`); now the gather indices go up with the inputs and the gather + one concat + one
  non-blocking copy into pinned memory are queued behind the forward (`_stage_replies`), one wait per batch. On az8's
  requests (`bench_inference_server.py capture --run-config` / `replies` / `serve`): 52-67 -> 30-34 ms per batch,
  server-only 2 replicas 13.8-15.0k -> 20.7-25.4k states/s, replies -> 0.4%; generation (`bench_search_generation.py
  --run-config <run>/config.json`, 10 workers) 145 -> 193 decisions/s. With the profile on, "forward" now includes the
  reply's device work. The replies' price rows are 99% of their bytes, but dropping them entirely gained only +5%
  (`serve` variant `noprice`); pinning the forward's own uploads was neutral.
- **Search data: saved search-learning games** (`search_data.py`, `main.py search-learning --save-data <dir>`,
  2026-10-22, off by default; docs/search_learning_design.md "Saved games"): every finished generator game -- the action
  log (`raw_actions`), start, outcome and aux targets, and per search (full and fast) its decision, log position, flags,
  network version and root value, per row the legal indices, target, price target, critic flag and weight -- in xz
  shards (`--save-data-shard-games` 256, journaled until written: a crash loses at most one game). No encodings:
  `search_data.rebuild_rows(game, value_lambda=..., value_nstep=..., reward=...)` replays the log and re-encodes, giving
  the generator's `SearchRow`s bit for bit (`test_search_data.py`); `replay(game, positions)` reaches any search's
  position for reanalysis. `python -m rl18xx.agent.alphazero.search_data stats|export <dir>`;
  `scripts/bench_search_data.py size|ab`.
- **Trusting search targets / reanalyzed values** (2026-10-19, docs/search_learning_design.md "Confidence-filtered
  targets"; options, off by default): `--target-distrust-steps track` (a departure from the policy's top move in a track
  lay shrinks to the policy: there an independent search calls departures a coin flip; elsewhere ~80% are improvements),
  `--target-confidence <z>` (`search_targets.departure_confidence`, from the Rust root's per-move value variance
  `root_target_stats()["child_q_var"]`; filters the search's sampling noise, not the value's error -- not recommended
  for cq targets). `scripts/reanalyze_siblings.py`: self-reanalysis targets on children did not move sibling ranking;
  track ranking can't move with `--value-stop-grad` (track siblings differ in the map, which the value reads only
  through the frozen policy trunk).
- **Shared policy + value network** (2026-10-18; docs/search_learning_design.md "Why the shared network searched
  badly"): a policy network's own value heads, fit to a critic (`scripts/refit_value_heads.py`), matched its win CE
  (0.926 vs 0.881) but ranked a position's children like the policy prior (Spearman 0.48 vs the critic; searched at
  0.308): win CE can't see sibling order, and no head on the policy network's features fixes it -- its encoders were
  never shaped by value. Judge a shared value by **sibling ranking** (`scripts/diag_sibling_values.py build/score`:
  every child built as the search builds it, scored against a critic). `ModelTransformerConfig.value_entity_encoder`
  gives the value heads their own entity encoder (4% of the parameters; map encoder, fusion, trunk and the policy path
  shared and unchanged; `scripts/build_value_encoder_network.py` copies it from a critic,
  `scripts/distill_value_on_children.py --train-only value` fits it): ranking 0.92, win CE = the critic's, and it
  searched at 0.667 vs gen4 + critic @200 (`model_checkpoints_pg/shared_diag_venc1_20261018/learner/280.pth`).
- **Auction learning** (`search-learning --auction-only`, 2026-10-30; docs/search_learning_design.md "Auction
  learning"): episodes are the waterfall auction alone (real rules), every decision searched, scored by a pinned value
  (`--terminal-value`, lr1's v3) on the first Stock Round position -- the trainer evaluates it as games arrive
  (`auction_outcomes`) and it becomes every row's win target; `--auction-prefix-decisions` opens each episode with
  sampled moves. `scripts/eval_auction.py`: auction-only head-to-heads scored the same way (biased toward v3-guided
  players: confirm with full games). Why (2026-10-30): no run played auctions well (lr1 never plays them; gen4 + critic
  bid the D&H to $150 where humans pay $80 -- v3 says that costs its owner ~9 points of win chance).
- **AlphaGo-style split** (`shared_split.py`, 2026-10-19; docs/search_learning_design.md "AlphaGo-style split"): one
  shared value-encoder network, its policy path trained by `policy-gradient --shared` (the network's own value heads as
  the baseline, no critic) and its value side (value entity encoder + heads) by `search-learning --shared
  --value-stop-grad --freeze-policy` on search games; `--value-follow <run>` / `--policy-follow <run>` make each run
  load the other's latest part before every update, so PG checkpoints are whole systems. Measured: a value side read
  through a trunk 150 updates newer ranks siblings as well as when trained (trunk drift is harmless; PPO moves gen4's
  trunk 7% per 100 updates), while its own outcome training erodes it. The first experiment (ag1, commands in the
  doc) ran on 2026-10-19 to update 166 and was not continued: at u100, searched @200, .417 +- .032 against az6 u200 and
  .640 +- .031 against gen4 + its critic, where its start had .650 (240 games each, `logs/eval/` of worktree `run-ag`).

## The long run

- **The long run** (docs/long_run_recipe.md, 2026-10-23; run as lr1 until the user ended it on 2026-10-31): a frozen
  prior (ckpt 10) searched with a **separate value trained offline** over every saved game. `main.py value-train
  --run-dir <dir> --data <save-data dir>` (`value_trainer.py`): cycles (40k games / 12 h) re-encode 16 positions per
  game from the shards, warm-start from the current promoted value, and promote through a paired gate (the value gate's
  test games as the fixed set; since 2026-10-26 `--anchor-data` mixes the value gate's training games into half of every
  batch and `--gate-data` requires the gain on eval ladder games, not the generator's own held-out games, whose CE
  didn't track play: docs/long_run_recipe.md "Changed during the G0 pilot"; since 2026-10-30 `--ema-decay 0.9998` makes
  the candidate a moving average of the weights, because the raw weights' jitter hid the gains from the gate, and more
  passes per cycle overfit) -> `promoted/<v>.pth` + `promoted.json`. `search-learning --value-follow <value run>`
  searches with its current promoted value (reloaded on promotion, no critic here); with `--freeze-policy` nothing
  trains (generation + `--save-data` only). `--population <json>` gives league seats (`--league-share`, one member per
  game, PFSP, members on their own inference servers at `--league-readouts`; the main system's snapshots every
  `--league-snapshot-hours`; history `league` scores per member, `league.json`). Ops in `scripts/longrun/`
  (`KIND=generator|value|ladder`, `status_report.py`, `retention.py`, `style_stats.py`, `integrity_check.py`,
  `maintenance.py`) and `scripts/launch/2026-11/` (panel, population, retention config, `install_lr1.sh`);
  docs/longrun_runbook.md "The long run (2026-11)".

## Price learning by branching

- **Hindsight price branching** (`price_hindsight.py`, `scripts/price_hindsight.py`, 2026-10-19; doc "Hindsight price
  learning"): money-constraint events (unaffordable wanted moves via `BaseGame.counterfactual_transfer_cash` probes on
  clones -- never used by the rules --, emergency sales, president contributions, bankruptcies, lost bids), back-traced
  to the price decisions that moved the entity's money, re-played at nearby prices with paired (common-random-number)
  policy continuations. On 1,160 decisions / 2.5k events no nearby price beat the played one beyond noise and the
  price-head fine-tune gained nothing on held-out games: not wired into any loop.

## Saved games and the viewer

- **Saved games / game viewer** (`game_records.py`, `rl18xx/agent/dashboard/game_viewer.py`): a *collection* is a
  directory with `games/<name>.json` (one game's action log) and a `games.jsonl` index. `eval_head_to_head.py` saves
  every game (bare action lists; seats from `settings.json`); `eval_policy_only.py --save-games N` (first N games per
  match) and `policy-gradient --save-game-every N` (~1 in N, into `model_checkpoints_pg/<run>/games/`) write
  `make_game_record` files: an 18xx.games-style export with the seats' labels, update, opponent, start and result under
  `"rl18xx"`. All off by default. The dashboard's `/games` page lists collections under `logs/eval`,
  `model_checkpoints_pg` and `logs/games` and steps through a game (map, players, corporations, market, log; arrow keys)
  by replaying it in the Python engine (~0.2 s per full game, cached per worker). `main.py replay <file>` copies files
  from elsewhere (e.g. a self-play log's `Game actions:` line) into `logs/games/replays/`.

## Commands

The search-learning tools and the diagnostics around them (every script and flag checked against the code 2026-12-25).
Paths such as `model_checkpoints_pg/<run>` are the lr1 work dir's or the October worktree's (top of this document).

```bash
uv run python main.py pretrain --fresh --data-dir human_games/lmdb_v6k      # fresh model on the pre-converted LMDB
uv run python main.py policy-gradient --resume model_checkpoints_pg/rab_place_20261014 --max-updates 2000 \
    --population model_checkpoints_pg/populations/league_v7.json            # continue a run against a league
uv run python main.py policy-gradient ... --save-game-every 1000            # + keep ~1 in 1000 training games to view
uv run python main.py search-learning --policy <run>/learner/<n>.pth --value <run>/critic/<n>.pth   # policy toward search targets
uv run python main.py search-learning --policy <shared network>.pth --shared ...   # one network (its value heads refit first:)
uv run python scripts/refit_value_heads.py --policy <learner> --critic <critic> --games <eval dirs> --heldout <dir> \
    --out <run>/learner/<n>.pth --finetune-epochs 4                         # fit a learner's own value heads to its critic
    # + --reuse-tree total --dedupe-maps --server-replicas 2: ~7x the decisions/s ("Search speed-ups")
    # + --save-data <dir>: keep every game and its search targets; `uv run python -m
    #   rl18xx.agent.alphazero.search_data stats <dir>`; search_data.rebuild_rows rebuilds the rows from them
uv run python scripts/bench_search_generation.py --configs base dedupe+total+rep2   # generation alone, configs back to back
uv run python scripts/bench_search_harness.py --model stub --mode server --concurrency 1 16   # harness evaluations/s (CPU)
uv run python scripts/bench_generic_server.py worker forward server --model small   # generic inference throughput
uv run python scripts/bench_inference_server.py serve --requests <captured.npz>     # server throughput on recorded requests
uv run python scripts/bench_inference_server.py replies --requests <captured.npz> --model <ckpt>   # reply path, bit for bit
    # capture with a run's own settings: capture --run-config <run>/config.json --model <ckpt>
uv run python scripts/search_target_quality.py search --model <ckpt> --out logs/target_quality/<run> \
    --collection logs/eval/<c> --config 0.05@48 0.05@200 0.05@800   # then score / pressure / steps: targets vs deeper search
uv run python scripts/search_target_quality.py confidence --data <run dir> --config 0.05@48 0.05@200 \
    --reference-data <run dir>                    # which search-target departures to trust (+ `pairwise`)
uv run python scripts/search_decision_diag.py --player <policy.pth>+<value.pth> --variant b64=@64 \
    --variant fix800=@800:dedupe,par=8,ptemp=0.5 --out logs/search_diag/run1.jsonl   # how often search leaves the policy
uv run python scripts/search_override_rollouts.py --diag logs/search_diag/run1.jsonl --policy <policy.pth> \
    --variant fix800 --out logs/search_diag/run1_rollouts.jsonl     # ...and whether those moves are better
uv run python scripts/reanalyze_siblings.py build|check|train ...   # value targets from searching each child (offline)
uv run python scripts/check_shared_split.py --pg <PG run dir> --value <value run dir>   # the AlphaGo split's runs
uv run python scripts/price_hindsight.py detect --collection logs/eval/<c> --policy <gen4.pth> --out logs/price_hindsight/<d>
    # then jobs / branch / report / finetune --data logs/price_hindsight/<d>
uv run python scripts/eval_ladder.py run --panel scripts/launch/2026-10/eval_ladder_azl.json   # newest ckpt vs a fixed panel
uv run python scripts/eval_ladder.py report|decide --panel <panel.json>    # Elo by update; latest vs N back
uv run python scripts/eval_value_head.py                            # value-head quality by game stage
uv run python scripts/count_bankruptcies.py logs/eval/<out>         # bankruptcies in an eval's saved games
uv run python -P scripts/robustness/caleb_openers.py run --name <n> --bots <spec> [--policy-only]   # + report
uv run python scripts/sharing_probe.py plan|run|report|status --out <dir> ...   # 1867 alone vs +1830 (docs/rl_model.md)
uv run python main.py compare-generic --generic <run>/final.pth --legacy <SL ckpt 10.pth> --data <dataset>   # per-family top-1
bash scripts/launch/2026-11/bridge/pg_generic_1830.sh               # gen6's recipe on the generic model; run only as robust_arm.sh's arms
```
