# 1822 — status checkpoint & remaining work

*Resume-point doc for the 1822 (The Railways of Great Britain) port to the
Rust engine. Architecture rationale: `docs/multi_title_roadmap.md`
(Phase 2); RL-bridge contract: `docs/rl_bridge_design.md`. Seam commits
carry dense descriptions, including how each was confirmed against Ruby
(`git log --oneline --grep=1822`). Every title targets 3-6 players; the
engine also replays 2 and 7 (the 1822 rules for them cost nothing extra)
but no effort goes into 2p/7p-only rules.*

*2026-12-25: the family's RL side is done (layouts, encoder, importers; 1822, 1822CA and 1822PNW trained, with bots on
the site; 1822MX supervised only): `docs/rl_model.md`, `docs/training_runs_2026_12.md`. Rules changes since the tables
below: "Known issues / divergences", "CA known issues" and `git log --grep=1822`.*

## Where things stand

| leg | status |
|---|---|
| Title data (map 211 hexes, 62 tiles, 61 companies, 40 corps, trains + variants, phases, 2-D market) | done, verbatim from `lib/engine/game/g_1822/` (HEAD 46a592e) |
| Registration behind `GameTitle` (`title/g1822.rs`), players 2-7 construct | done |
| Optional rules: `plus_expansion`, `plus_expansion_no_removals`, `plus_expansion_single_stack`, `tax_haven_multiple` | done (all four declared; anything else is rejected at construction) |
| Seeded company shuffle (Ruby's LCG `rand`, `sort_by!`) | done — stack order matches Ruby exactly |
| Stock round, choices round, all 16 OR steps (replay) | done |
| Fixture replay (`tests/test_g1822_fixture_replay.py`) | all 4 tobymao fixtures replay end to end with exact scores; zero per-action divergence from Ruby HEAD |
| Corpus audit, 2026-10 scrape (743 games, 2-7p, all rule mixes) | **743/743 outcome match**, with the strict tile-lay rules on |
| Corpus audit, older `human_games/1822` (2,991 finished, 2020-22) | 313 outcome match, 139 `recorded_drift` (our scores == Ruby HEAD's full replay), 2,538 `ruby_rejects_same` (Ruby HEAD rejects the record at the same file action, no earlier state divergence — old-rules records), 1 rejected (33845: its `settings.seed` was back-filled after play; Ruby HEAD accepts bids outside the bid boxes and diverges at action 10). Ruby outcomes: `tests/g1822_ruby_head_results.json` |
| Ruby per-action diff (`scripts/ruby_diff.py --title 1822`) | working (generic over titles) |
| Tile-lay legality (`g1822/tile_rules.rs`) | done, ONE implementation for replay and generator: upgrades_to?, legal rotations (consent rights as `preprocess_action` leaves them, stubs, D35 S, P2, P5), potential tiles, max-exits, check_track_restrictions! |
| Legal-move generator (`g1822/legal.rs`) | done: every step × action type generates (table below); cross-player purchase policy behind a title switch (see "Cross-player purchases") |
| Auto-router (`g1822/router.rs`) + router check | done (numbers below) |
| Fuzz: in-crate random walks (`cargo test g1822::fuzz`), Python wire walks + Ruby HEAD replay | clean (numbers below) |
| Corpus completeness (`scripts/g1822_completeness.py`) | see numbers below |
| **1822PNW** (3-5p): title, replay, router, generator | done — see "1822PNW" below (17/17 Ruby fixtures, 589/597 corpus + 8 Ruby-rejects-same, zero per-action divergence, router 0 shortfalls, fuzz + Ruby replay clean) |
| **1822MX** (2-5p): title, replay, router, generator | done — see "1822MX" below (6/6 Ruby fixtures, 363/363 corpus, zero per-action divergence incl. city token slots, router 0 shortfalls, completeness 99.995%, fuzz + Ruby replay clean) |
| **1822CA** (2-7p, 3-6 for training): title, replay, router, generator | done — see "1822CA" below (7/7 Ruby fixtures, 185/187 corpus since 2026-12-17's Route-skip fix (178 + 9 before; see "Known issues"), zero per-action divergence incl. city token slots, router 1 shortfall, completeness 99.985%, fuzz + Ruby replay clean) |

### Validation numbers (2026-10-16)

* **Router check** (`scripts/g1822_router_check.py --ruby`, every recorded
  `run_routes` of the 743-game scrape, 72,554 runs; router v2,
  2026-10-17): the engine's optimum equals the human's in 66,149 (91.2%)
  and beats it in 6,402 (8.8%; Ruby HEAD validates and prices every one
  of those engine runs at the engine's total). 3 are below, none a router
  shortfall: 2 records are stale (Ruby HEAD prices the human run under the
  engine's optimum) and 1 human run Ruby HEAD rejects. 1.3 ms per call on
  average, the slowest call 0.59 s (2,600 s of router time before → 96 s).
  Against the legacy router at every one of those 72,554 positions v2 is
  never lower and higher in 46. Before v2 (legacy walk): 66,167 equal /
  6,376 above / 11 below incl. 7 real shortfalls (dense late-game maps
  where its 3M-step budget ran out), 25-33 ms per call, calls up to 400 s
  on a loaded machine (the combination search, not the walk).
* **Fuzz**: in-crate 16 walks (3-6p × base/plus × both purchase
  policies, up to 3,000 moves) — no panic, no rejected generated move,
  no stuck state. The Python wire driver's 48 walks (3-6p × base/plus ×
  seeds 1-3 under the title's policy and 4-6 under the rules', 52,192
  moves, all games finished) replay in Ruby HEAD with zero state
  divergence and zero rejections. Earlier runs' Ruby rejections and
  divergences were each a generator/engine bug, fixed: London pending
  token in an unconnected city, CHPR `available` with only a
  destination token, an E-tour through a terminal path, a chain through
  a junction twice, a tied destination bonus on the wrong route.
* **Completeness** (743-game scrape, all 605,384 human decisions except
  `run_routes`, against the rules' move set): 605,301 match exactly one
  generated move (99.986%), none matches two; the 83 misses are the
  replay-only cases below (77 out-of-order discards, 2 re-acquisitions of
  an owned company, 2 stale minor-acquisition choices, 1 raise of one's
  own highest bid, 1 out-of-turn tax-haven buy). 20 decisions (0.003%:
  7 private acquisitions, 6 train buys, 7 minor acquisitions) are legal
  but excluded by the cross-player policy.

## Architecture (read first)

* `engine-rs/src/title/g1822.rs` — data + `GameTitle` impl. 1822's step
  lists are EMPTY: the title sets `is_g1822_family()`, and
  `BaseGame::g1822` (`Some` exactly for these titles) routes every action
  to `crate::g1822` before the shared 1830/1867 dispatch.
* `engine-rs/src/g1822/` — a Ruby-faithful step machine
  (`Round::Base#process_action`, `skip_steps`, per-step `passed` flags,
  `after_process`, the `process_single_action` round loop):
  `mod.rs` (state, setup, dispatch, game end, player value), `stock.rs`,
  `operating.rs`, `track.rs` (tile lays, company tile abilities),
  `tile_rules.rs` (lay legality: one implementation, used by replay's
  strict checks and by the generator), `tokens.rs` (reservations,
  home/destination/pending/special tokens), `trains.rs` (depot, buying,
  rusting, phases, events), `acquisition.rs` (AcquireCompany, company
  choices, MinorAcquisition), `shares.rs` (SharePool transfers incl.
  presidency), `graph.rs` (a direct port of Ruby `Graph#compute` /
  `Node#walk` / `Path#walk`), `legal.rs` (generator), `router.rs`
  (auto-router), `fuzz.rs` (in-crate random walks), `py.rs`.
* Replay follows Ruby's `@game.loading` semantics: checks Ruby skips while
  loading a saved game (token and merge connectivity, blocking abilities)
  are not applied to records; the generator applies them. Tile-lay
  legality (rotation, track restrictions) IS applied to records (Ruby
  validates lays when a game is processed action by action, as the diff
  rig does; the whole scrape passes).
* Ruby quirks the engine reproduces on purpose (each confirmed by a Ruby
  probe; see the seam commits): the crowded-corps memo, the
  `route_info` latch, consent blockers stripped while iterating (every
  second blocker survives), messages carrying auto actions, payoff as a
  current action, `tile_cost_with_discount`, the cheapest-train rule,
  discarded trains losing variants, minor-14 London group, local runs of
  a single city, the destination bonus from `tokens.first`'s city.
* Shared-file hooks (all no-ops unless `g1822.is_some()`):
  `process_action_internal`, `step_action_types_impl`,
  `calculate_results`, the constructor (`build_seeded`, `new_titled(...,
  seed=)`), the PyO3 `process_action` (`combo_entities`, `share_price`).
  `factored.rs` is untouched: 1822 never reaches it. Impassable borders
  come from `BaseGame.walls` (`title::title_walls`, shared by every
  title); `g1822_neighbors` reads them (the family's earlier own reading of
  the HexDef `impassable` flags was identical for 1822 and 1822PNW — test
  `g1822::graph::walls_tests`). Preprinted blue hexes build WHITE for the
  family (its code reads blue from the hex DSL; 1867's build red).
* Seats: 1822 minors are "1".."30", so the replay harness seats players at
  1001+ (`SEAT_ID_BASE`); the constructor rejects colliding ids.

## RL-readiness contract (bridge design §7)

`legal::g1822_generator_status(step, type)` is the table; pytest checks
that every entry is `generated` (`tests/test_g1822_legal_moves.py`).
Python: `BaseGame.g1822_legal_moves_json(policy=None)` returns
`{"wire": <18xx.games action dict>, "range": [lo, hi, step] | null}` per
move; a ranged move's dict holds `lo` (bids, a train bought from another
corporation, partial debt payoff). `run_routes` is generated by the
auto-router (one move: the optimum). Ruby UI rules the generator follows
beyond the server's: bidding tokens per player count, max-exit tiles on
city hexes, purchasable-only acquisitions, connected-only minor
acquisitions and London pending tokens, forced destination token / pass.

New action families for the RL layer (not in 1830's layout): bid-box
`bid` (company + price range), `choose` (P9 double cash, P8 EGR,
pullman attach, minor-acquisition pay/token choices, dividend choose),
`acquire_company`, `choose_ability` (P16 tax haven in the SR; P5 LCDR,
P17 LUR, P18 CHPR in the OR), `merge` (minor acquisition), `hex_token`
(destination), `payoff_player_debt(_partial)`, company `lay_tile` with
combos.

Replay-only (accepted from records, never generated — documented, not
gaps):

* P16 tax haven `choose_ability` by an owner who is not the current
  player (Ruby's `choices_ability` lets it act out of turn).
* `discard_train` for a crowded corporation other than the first: Ruby's
  view lets any crowded corp discard first; the generator discards in
  crowded-corps order (the same end states).
* UI-stale submissions Ruby's process accepts: a second minor-acquisition
  `choose` with a pay choice in the token state, raising one's own
  highest bid (`can_bid_company?` excludes it), re-acquiring a company
  the corporation already owns (`process_acquire_company` does not check).

## Router (v2, 2026-10-17)

`g1822/router.rs`, `g1822_best_routes` → `g1822_best_routes_v2` (the
legacy walk stays as `g1822_best_routes_legacy` / the pymethod
`g1822_router_best_legacy`, for comparison only):

* **Per-kind walks.** Each distinct train kind walks the chain graph on
  its own cost cap (numeric: every stop but France costs 1; pullman:
  towns and France are free, other stops cost 1; local: city + town; E:
  unbounded) instead of one walk bounded by the widest train.
* **Branch and bound.** A partial route is cut when its value plus an
  upper bound on what the rest can add cannot reach the kind's threshold.
  The bound is a walk relaxation of the chain graph (`ub[h][u]`: the best
  revenue of any WALK of h more costly stops from u — nodes may repeat),
  pullman towns folded into their town components (a component's whole
  revenue, then any exit), capped by the h best costly stops plus every
  free stop. This is what "prices stop sets instead of walking every town
  permutation" became: a route into a town cluster is bounded by the
  cluster, not walked through every order of its towns.
* **Thresholds from the combination.** A scouting pass keeps each kind's
  64 best routes; their best combination is a lower bound LB. A route for
  train t can only be in a combination ≥ LB if its value ≥ LB − Σ(best
  single route of the other trains); the full pass keeps every route above
  that (TOP_K = 4,000, best first). The combination search is exact
  unless a kind overflows TOP_K above its threshold or a walk exhausts its
  4M-step budget (counters: `BaseGame.g1822_router_stats()`).
* **Combination search** on dense track / city ids with a bonus-aware
  bound (Σ revenue + the single biggest destination bonus, not Σ (revenue
  + bonus)): the legacy search spent minutes double-counting the bonus
  (264603 @1315: 404 s → 0.56 s).
* **E-trains**: a 300k-step walk plus the token-to-token tours, which may
  now end Channel city → France (`english_channel_etrain?`; 264603 @1341).
* Revenue-first children, token-city starts first; routes deduplicated by
  (oriented stops, track) and recorded from either end. Numeric and
  pullman routes are priced incrementally on the walk; test builds assert
  every such price equals `g1822_price_route` (the fuzz runs it).
* `G1822_ROUTER_DEBUG=1` prints per-call walk/combination timings.

## Generator speed (2026-11-14): same moves, ~7-15x less CPU

The generator was the RL bridge's self-play bottleneck (2026-11-13: 14-25 ms per human
decision on average, p99 up to 0.6 s, a CA position up to 7 s; 1867's generator: 1.2 ms). It
is now several times faster with **exactly the same move lists**: the code it replaced stays
callable as the **reference generator** (`g1822::legal::reference`, a thread-local flag:
`g1822_legal_moves_reference`, Python `BaseGame.g1822_set_reference_generator(on)`), and the
differential tests compare the two state by state.

### Where the time went (before; `scripts/g1822_generator_profile.py --mode profile`)

A sample of each title's 2026-10 scrape (every 6th / 5th / 4th / 2nd game for 1822 / PNW / MX /
CA: 117k / 107k / 74k / 102k positions), `rl_legal_moves_json()` per human decision, thread CPU
on the shared cores (load ~45 on the box, so ~2x the layout agent's numbers):

| Title | decisions | p50 | p90 | p99 | max | mean (ms) | where |
|---|---|---|---|---|---|---|---|
| 1822 | 93,191 | 4.6 | 71 | 413 | 4,790 | 31.4 | Track 63% (111 ms a decision), stock round 20%, Token 8% |
| 1822PNW | 83,253 | 3.8 | 59 | 1,129 | 3,472 | 54.0 | Track 88% (256 ms) |
| 1822MX | 57,328 | 3.6 | 36 | 189 | 1,838 | 16.1 | Track 55% (42 ms), stock round 27% |
| 1822CA | 81,456 | 7.2 | 69 | 332 | 91,311 | 33.8 | stock round 34%, Track 29%, Token 18% (190 ms; one position 91 s), Route (all positions: 20% of the time, the router up to 24-34 s a call) |

By section: the validation clones (`clone_for_search` copied the JSON action log, most of a
late clone: ~1.2 ms each, 0.8-2M per sample) were 40-80% of the time; the graph walk
(`g1822_graph_fresh`, 0.35-3.6M computes per sample, uncached — every gate, lay, token and every
validation clone computed it again; on CA's dense late maps up to ~0.8 s a walk); the neighbour
map (`g1822_neighbors`, recomputed per call through linear `hex_dsl` scans: 0.67 ms, 1.2M calls
on the 1822 sample); the restriction walk of a lay (clone + apply with a second rollback copy +
graph: ~10 ms, 125k calls on the 1822 sample); PNW applied every lay twice (restriction check,
then validation); the candidate dedup formatted every pair (quadratic); minor acquisition's
dead-end lookahead ran the whole generator on each choice's next state; CA's router.

### What changed (`g1822/`, plus `game.rs`' log-free clone and the titles' DSL lookups)

Every item keeps its old code on the reference path (`reference::on()`), except two pure
changes shared by both: the `hex_dsl` / `tile_dsl` lookups are hash indexes (the same first
row as the linear scans) and the action's rollback copy omits the log (below).

* **Clones without the JSON action log** (`BaseGame::clone_for_search_without_log`,
  `g1822_validation_clone`): the family's processing never reads the log (1822 4p after 944
  actions: a clone took 5.2 ms with it, 0.28 ms without). The restriction walk applies on its
  clone without a rollback copy, and `g1822_process_action`'s own rollback copy (every applied
  move, replay included) leaves the log out — a refused action puts the live log back.
* **Graph memo** (`graph::graph_memo`, installed for a whole `g1822_legal_moves_with` call):
  `g1822_graph_fresh` is a pure function of the corporation, the hexes (tiles, paths, tokens)
  and PNW / MX's opened neighbour links; a result is handed out only for inputs EQUAL to the
  ones it was computed from (hexes compared in full). Two maps are kept: the first one seen
  (the state's) and the latest other one (a lay's clone computes its new map's graph two or
  three times).
* **The graph walk on tables** (`fastgraph.rs`): the same walk as `graph.rs` (`node_walk` /
  `path_walk`: same calls, same order, same visited and counter rules) reading a path copy's
  exits, lanes, nodes and flags, a hex's paths per edge, junction paths, converging exits and
  the paths through each node from per-hex tables cached per (title, hex, tile) instead of
  re-deriving and allocating them at every step; the `ignore:1` / `track:thin` flags and the
  DSL's lane specs are read once per title. CA's 91 s Token position: 0.3 s.
* **Neighbour map** (`g1822_neighbors`, now an `Arc`): a per-title table of the static part
  and a thread-local memo keyed by the dynamic part (whether each impassable-coloured
  neighbour's current tile has track towards the hex; PNW / MX: the opened links).
* **Candidate dedup by a set** of `same_move`'s key.
* **1822PNW lays**: one apply decides both the restrictions and the validity (the reference
  applies every lay twice), and plain lays are decided without applying them
  (`g1822_pnw_lay_prevalidate`: the Track step's portage gate, the slot rules (an upgrade = a
  non-white colour), forest / `upgrades_to?` / supply, Hex#lay's token move, the cost with the
  builder cubes the laid instance carries; None — apply it — for token cities, an old blue /
  gray / red tile, H11 / H13, the PNW tiles, H19's city+town tiles, multi-lane track around the
  hex, a corporation Ruby's graph cache answers stale), then checked like 1822's own lays
  (restriction shortcuts, else apply + walk). Test builds assert every verdict against the
  apply on the walks.
* **Stock round**: pars of a corporation `can_par?` refuses are not generated (`process_par`
  rejects every price); the bid-box bids form one validation class (`g1822_bid_own_checks`:
  a member applies iff its own price checks pass and the class's shared conditions hold — the
  proof is in its doc — so one member is applied on a clone).
* **Minor acquisition's dead-end lookahead** (`g1822_has_legal_move`): a choice's next state
  has a legal move if a pass the generator would offer there applies (`g1822_pass_probe`;
  BuyTrain's pass excluded: its validity reads the route latch); else the whole generator.
* **Router**: a route that cannot reach the walk's threshold even with every extra at its cap
  is not priced (the price would be dropped anyway: the same routes kept, the same steps
  counted), and the combination search scans each kind's routes in list order with their track
  as bitsets (`fits`: some track already at capacity = the bitset meets the `full` set) — the
  same search, the same step counts. CA's worst calls (259628 @1954 / @2019): ~24 s → 5-9 s;
  `G1822_ROUTER_DEBUG=1` now prints each walk's time and the combination's step count.

### Differential tests (zero differences required)

* `BaseGame.g1822_reference_diff(policy)` / Rust `g1822_reference_diff_with`: the fast and the
  reference generator's moves at one state, sorted (action, combo, share price, price range,
  certificate ids), the RL index rows of both lists (index, wire dict, range; every move an
  index, no index twice), and the state (the family's state incl. the route latch and Ruby's
  graph cache, the map, corporations, players) unchanged by either call.
  `g1822_graph_check()`: the fast walk against the reference walk for every tokened
  corporation, and the neighbour map's table + memo against the walk over every hex.
* Corpus: `scripts/g1822_generator_diff.py --title <t>` — every human decision of the title's
  2026-10 scrape, under the title's policy AND the rules' (`--both-once`: the reference runs once,
  under the rules', and the title's list is derived from it as the generator derives it -- the
  moves the policy excludes dropped unless nothing else is left). The final code, 2026-11-14:

  | Title | games (stop at a record the replay rejects) | positions | moves compared | differences |
  |---|---|---|---|---|
  | 1822 | 743 (0) | 677,938 | 30,743,140 | 0 |
  | 1822PNW | 597 (8) | 533,995 | 18,533,640 | 0 |
  | 1822MX | 363 (0) | 303,868 | 9,344,779 | 0 |
  | 1822CA | 187 (9) | 196,831 | 10,711,158 | 0 |

  (MX, CA and 1822 also passed on earlier versions of the change with two reference runs.)
* Fuzz: `cargo test --release --no-default-features generator_matches_reference` (three walks
  per title) and the long `g1822_diff_long -- --ignored` (`G1822_DIFF_TITLES`, `_SEEDS`,
  `_FIRST`, `_PLAYERS`, `_POLICY`, `_MOVES`; a move the rules let Ruby raise on, e.g. a ranged
  payoff Ruby can't take, ends the walk as a dead end). Long walks at 3 to the title's maximum
  players, each state compared under both policies, 0 differences: 1822 16 walks (15,632
  states, 394,126 moves), PNW 18 (14,137 / 262,333), MX 12 (7,576 / 99,561), CA 16 (18,919 /
  453,516).
* `tests/test_g1822_generator_reference.py`: one Ruby fixture per title, every third decision.

### Speed (after; the same positions)

The same samples and script after the change (thread CPU per human decision, ms; the machine
under more load than for "before", ~60, so these are conservative):

| Title | before p50 / p90 / p99 / max / mean | after p50 / p90 / p99 / max / mean | total | all positions, mean |
|---|---|---|---|---|
| 1822 | 4.6 / 71 / 413 / 4,790 / 31.4 | 1.3 / 8.9 / 51 / 372 / 4.4 | 7.1x | 26.0 → 3.8 |
| 1822PNW | 3.8 / 59 / 1,129 / 3,472 / 54.0 | 0.9 / 7.7 / 66 / 194 / 4.5 | 12.0x | 43.6 → 3.8 |
| 1822MX | 3.6 / 36 / 189 / 1,838 / 16.1 | 0.9 / 4.9 / 24 / 142 / 2.4 | 6.7x | 12.9 → 2.0 |
| 1822CA | 7.2 / 69 / 332 / 91,311 / 33.8 | 1.7 / 10 / 40 / 5,532 / 5.3 | 6.4x | 32.2 → 6.5 |

(A third of the sample profiled again before and after at the same time: 1822 10.3x on the
decisions.) What is left, per decision: 1822 Track 14.6 ms (58%: the restriction walks' clone +
apply, company lays), stock round 2.5 ms (23%); PNW Track 18.9 ms (78%: lays still applied —
token cities, impassable old colours, multi-lane hexes — and company lays); MX Track 6.5 ms (57%);
CA stock round 3.3 ms, Track 9.3 ms, Token 15 ms, Route 53 ms on its decisions — and the router
is most of CA's time on all positions (`run_routes`-only positions included): ~30 ms a call on
average, 5-9 s at the densest late positions (results unchanged; a faster router would have to
change which routes the step budgets let it find).

Self-play worker per position (`scripts/bench_generic_server.py worker --title <t> --reference`,
128 random-walk positions, the TitlePlay path: legal list + encode + split + compress + fixed
price + apply; ms, fast vs reference generator, under load):

| Title | legal | apply | total |
|---|---|---|---|
| 1822 | 5.6 vs 22.8 | 1.6 vs 2.5 | 8.6 vs 26.4 |
| 1822PNW | 7.5 vs 42.0 | 1.4 vs 1.3 | 9.9 vs 44.0 |
| 1822MX | 3.7 vs 7.6 | 1.1 vs 1.2 | 5.5 vs 9.4 |
| 1822CA | 4.1 vs 10.5 | 1.7 vs 2.4 | 6.9 vs 14.0 |

(the reference column takes the TitlePlay path's fixed price from the legal list, as the fast
one; the script's own reference total also re-runs the generator for it.)

## Tile instances (2026-11-14): the instance Ruby's UI offers

Ruby's UI offers, for each tile name, the FIRST instance of that name in the supply
(`Tracker#potential_tiles` keeps `@game.tiles.uniq(&:name)`; G1822 / PNW / MX override the
colours, not the order), and a lay sends that instance's id. The supply (`@tiles`) starts as
`<name>-0..` per TILES entry (an unlimited tile: one instance) and `update_tile_lists` changes it
at every lay: an unlimited tile adds an instance one past its highest (`add_extra_tile`), the
laid instance leaves, the old tile (unless preprinted) goes LAST. The generator laid the
lowest-numbered instance off the map instead — a tile upgraded away, or for an unlimited tile
(the 7 / 8 / 9 of 1822, PNW and CA) the instance laid first, came back before the fresh ones.
In 1822PNW that is a different move: an instance upgraded off the map keeps its builder cubes
and brings their £40 discounts back when laid again.

The engine now keeps Ruby's supply order (`G1822State::tile_supply_tail`: the instances
appended since setup, in order — maintained by `g1822_lay_tile` for every lay, replay
included) and the generator offers the first instance of the name (`tile_instance_for`: the
initial instances still unlaid in index order, then the tail). The layouts do not change (an
index names the tile, not the instance).

Checks: `scripts/g1822_tile_instance_check.py --title <t>` (every human lay of the corpus: the
instance the human's UI sent against the generator's; `--ruby` asks Ruby HEAD for its first
instance, `scripts/g1822_tile_instance_ruby.rb`) and the in-crate walk test
`offered_tile_instance_is_rubys` (every offered lay at every state of 3-6p walks of each title
against an independently kept model of Ruby's supply list). 2026-11-14, every human lay of the
2026-10 scrapes (all player counts):

| Title | human lays | new instance == human | old rule == human | decisions with lays where the offered instance changes |
|---|---|---|---|---|
| 1822 | 86,266 | 86,265 | 68,378 | 63,255 of 94,458 (2,670,913 lay moves) |
| 1822PNW | 60,721 | 60,721 | 52,543 | 37,916 of 74,912 (1,097,700) |
| 1822MX | 34,853 | 34,853 | 26,465 | 29,429 of 45,718 (1,039,453) |
| 1822CA | 28,109 | 28,109 | 22,499 | 20,480 of 30,785 (1,089,958) |

The one miss (230019 @985, 1822) is the human's, not the generator's: Ruby HEAD's first instance
there is 8-3 (the generator's), the human sent 8-13 (and laid 8-3 next). Ruby HEAD
(`--ruby`) agrees with the generator at every human lay of 20 affected PNW games (2,293 lays; the
old rule: 349 differ) and of 230019 (133). Six PNW wire fuzz games from the new generator
(`scripts/g1822_fuzz.py`, 3-5p) replay in Ruby HEAD with zero divergence, Ruby's first instance =
the generator's at all 850 lays. The walk test checks 104,818 offered lays (38,335 where the old
rule differs). The PNW index-level completeness rerun (`scripts/g1822_completeness.py --index
--title 1822PNW`): 533,995 decisions, 533,960 with exactly one index (16 of them policy-excluded),
the same 35 replay-only misses, 0 ambiguous, 0 decode and **0 apply mismatches** (were 10).

## Cross-player purchases (confirmed by the user, 2026-10-17)

The project disallows, in self-play, buying trains from corporations run
by OTHER players and buying companies from other players (1830's
engines deviate from Ruby there on purpose). For 1822 replay stays
Ruby-faithful (the corpus has such purchases: 20 of 605k decisions in
the 743-game scrape), and the generator applies a title-level switch:
`GameTitle::generator_cross_player() -> CrossPlayerPolicy {trains,
companies, minors}`, default `RESTRICTED` (all false), which 1822 uses.
`g1822_legal_moves_with(CrossPlayerPolicy::RULES)` / the Python
`policy="rules"` give the Ruby-legal set (completeness and fuzz check
both). "Other player" = the seller is not the buying corporation's
president. Cases, and what the switch does with each:

1. Train from a major another player presides — excluded (`trains`).
2. Train from a minor another player owns (a minor's owner is its
   president) — excluded (`trains`).
3. Private company another player owns, acquired by a major or minor
   (1822 acquisitions are free: the seller receives nothing) — excluded
   (`companies`).
4. Minor another player owns, acquired by a major (MinorAcquisition
   `merge`; the minor's owner is paid in cash and/or the major's shares,
   chosen by the acquirer; the minor's trains, cash and companies move
   with it) — excluded (`minors`). **Confirmed (user, 2026-10-17): a major
   may acquire only its own president's minors.** The real rules allow
   another player's minor when both players agree; agreement between
   players is deliberately not modelled (it would need a proposal /
   accept step by another seat, which self-play bots could learn to
   collude through).
5. Bid-box minors bought from the bank (phase `can_acquire_minor_bidbox`)
   — never excluded (the bank sells).
6. Companies owned by a corporation — 1822 has no corporation-to-
   corporation company sales; not applicable.
7. A buyer or seller without a president — counted as another player
   (excluded); no such case arises in 1822 play.
8. Share purchases (IPO, pool, tax haven) and emergency sales are not
   purchases from a player — unaffected.
9. If the policy would leave no legal move, the generator returns the
   rules' set rather than a dead end (counter `stats::CROSS_FALLBACK`;
   never hit in the fuzz).

## Remaining work (ordered)

1. ~~Router speed/strength~~ done 2026-10-17 (router v2, see "Router"
   below and the numbers above).
2. RL bridge: ~~action layout~~ done 2026-11-13 (milestone A4: `1822-v1`,
   `1822PNW-v1`, `1822MX-v1`, `1822CA-v1`, registry layouts over this
   generator, `docs/rl_descriptors.md` §9; `rl_layout_kind` = Generator,
   `rl_legal_indices` / `rl_decode_index` / `rl_apply_index` /
   `rl_price_range`); the token encoder done the same
   day (`docs/rl_encoder.md`; `rl_encoder_ready` stays false: that flag is the
   1830 encoder's). See `docs/rl_bridge_design.md`.
3. Variants: 1822PNW, 1822MX and 1822CA done (see their sections); the
   1822CA scenarios (ERS / WRS) and 1822Africa / 1822MRS / 1822NRS would go
   the same way — `scripts/g1822_title_data.{rb,py}` generates the data module
   from Ruby, a `Family` row + `Variant` arm, the variant's steps in
   `g1822/<variant>.rs`, its generator in `g1822/<variant>_legal.rs`, and
   the same validation (fixtures, audit, Ruby diff, router check, fuzz,
   completeness — every script takes `--title`).

## The family table (per-title constants, 2026-10-17)

Ruby's G1822 code reads its class constants as `self.class::X`
throughout (the one exception: `london_hex` reads `LONDON_HEX` lexically,
only for minor 14), so a subclass's override applies inside inherited
code. `crate::g1822::family::Family` is that lookup: one static table
per title (`title::g1822::FAMILY`, `title::g1822pnw::FAMILY`, ...),
reached through `BaseGame::fam()` (via `GameTitle::g1822_family()`), with
every field a variant does not override copied from 1822's. A constant a
variant sets to `nil` is `""` (no id is empty, so `Family::is(c, x)` and
lookups fail exactly as Ruby's `== nil` / `hex_by_id(nil)`). Behaviour a
variant overrides (a Ruby METHOD, not a constant) branches on
`BaseGame::variant()`; the predicate methods G1822 defines on constants
(`can_upgrade_one_phase_ahead?`, `can_only_lay_plain_or_towns?`,
`must_be_on_terrain?`, `must_be_on_estuary?`, `must_remove_town?`,
`company_ability_extra_track?`) are methods in `g1822/mod.rs` so a
variant's override has one place to go.

| field(s) | Ruby constant(s) | used by |
|---|---|---|
| `player_range` | meta.rb PLAYER_RANGE | constructor (player count) |
| `bidding_box_{minor,concession,private}_count` | BIDDING_BOX_*_COUNT | bid boxes (mod.rs) |
| `bidding_box_start_{minor,concession,private}` | BIDDING_BOX_START_* | setup_companies |
| `bidding_tokens`, `bidding_tokens_per_action`, `min_bid_increment` | BIDDING_TOKENS(_PER_ACTION), MIN_BID_INCREMENT | stock round, generator |
| `minor_start_par_price`, `minor_bidbox_price`, `token_price`, `upgrade_cost_l_to_2`, `player_loan_interest_rate` | same names | float, minor acquisition, tokens, L→2, loans |
| `starting_companies(_plus)`, `starting_corporations(_plus)`, `plus_expansion_bidbox` | STARTING_*, PLUS_EXPANSION_BIDBOX_1..3 | setup, 1822+ bid boxes |
| `two_home_corporation`, `minor_14_id`, `minor_14_home_hex` | TWO_HOME_CORPORATION, MINOR_14_ID, MINOR_14_HOME_HEX | LNWR destination, minor 14 London |
| `company_{mtonr,lcdr,egr,double_cash,gswr,ber,lsr,10x_revenue,osth,lur,chpr,5x_revenue,hsbc}` (+ `_double_cash_revenue`, `_gswr_discount`, `_hsbc_tiles`) | COMPANY_* | company abilities / choices everywhere |
| `private_{mail_contracts,remove_revenue,phase_revenue,trains}`, `private_acquisition` | PRIVATE_*, PRIVATE_COMPANIES_ACQUISITION | company_bought, mail, acquisition |
| `company_trains`, `concessions`, `abilities`, `corp_token_abilities`, `consent_blockers` | setup_companies' trains; entities.rb abilities (exchange-from-par, tile_lay / teleport / discount, :token, blocks_hexes_consent) | setup, track, tokens, tile_rules |
| `extra_trains`, `extra_train_pullman`, `extra_train_permanents`, `local_trains`, `e_train`, `local_train_can_carry_mail` | EXTRA_TRAINS, EXTRA_TRAIN_PULLMAN, EXTRA_TRAIN_PERMANENTS, LOCAL_TRAINS, E_TRAIN, LOCAL_TRAIN_CAN_CARRY_MAIL | trains, router, mail |
| `trains`, `train_variant(s)`, `destination`, `exchange_tokens` | TRAINS, entities.rb destinations, EXCHANGE_TOKENS | depot, rusting, tokens |
| `london_hex`, `english_channel_hex`, `france_hex`, `cardiff_hex`, `merthyr_tydfil_pontypool_hex` | LONDON_HEX, ENGLISH_CHANNEL_HEX, FRANCE_HEX, CARDIFF_HEX, MERTHYR_TYDFIL_PONTYPOOL_HEX | tokens, tile rules, router |
| `upgradeable_s_hex_name`, `upgradeable_s_yellow_city_tile`, `upgradeable_s_yellow_rotations`, `track_plain`, `track_town`, `minor_green_upgrade` | UPGRADEABLE_S_*, TRACK_PLAIN, TRACK_TOWN, MINOR_GREEN_UPGRADE | tile rules |
| `double_hex` | DOUBLE_HEX | router (`revenue_for`) |
| `hex_dsl`, `hex_dsl_all`, `tile_dsl` | map.rb HEXES / TILES | graph, tile rules, router, borders |
| `game_end_lock_first_trigger` | GAME_END_LOCK_FIRST_TRIGGER | game end |

1822's behaviour is byte-identical through the move (a per-action digest
of state snapshot + both legal-move sets + the router's best run over the
whole 743-game scrape, before vs after: identical — `logs/digest.py`).

## Known issues / divergences

* Lanes are not modelled in 1822's graph (`lanes:2` parses as one path):
  reachability is unaffected on this map; the router counts lane
  capacity per hexside instead. (1822PNW models them: see "1822PNW".)
* Mail-contract subsidies price the route's first/last stop hexes by their
  best node (exact except a city+town hex like D35 when a non-L train stops
  at its town).
* Player debt saturates at i32::MAX (Ruby is unbounded): only degenerate
  fuzz games compound interest that far.
* Ruby dead ends the fuzz meets (Ruby raises on the only way on, e.g. the
  tax-haven presidency-distance crash, a broke major owing minor 14's
  London token): the engine raises "(Ruby raises)" there too and the
  walk stops (`fuzz::ruby_dead_end`).
* The old corpus mostly predates current Ruby rules; Ruby HEAD rejects
  those records itself (bucket `ruby_rejects_same`).
* **Fixed 2026-12-17: a Route step Ruby's load skips.** The server
  rebuilds the state for every next action by LOADING the stored ones
  (`@loading` on, then the new action live), and a load skips the
  live-only checks (`!@game.loading`: a lay's `legal_tile_rotation?` and
  G1822 `check_track_restrictions!`, `Tokener#check_connected`,
  `process_merge`'s `entity_connects?`) with the graphs they compute. The
  engine latched `Graph#route_info` (`route_purchase`) from those computes,
  as the live rig does (`ruby_dump.rb` processes each action live), so a
  corporation a lay left without a route kept a Route step (only move: an
  empty `run_routes`) that a load skips (Dividend's `skip!` withholds).
  1822CA dev games 1359-1361: minor 6 (home AG13, whose preprinted city +
  town made a purchase-grade route) swapped its L for a 2, then laid #6 on
  AG13 (town gone, no route): Ruby refused the bot's empty run_routes
  ("Blocking step Buy Trains cannot process action run_routes"). Now only
  computes a load makes too latch (Route's `can_run_route?`, Token's
  `can_token?`, a token ability's price, PNW's mergers). Measured: the CA
  scrape 178 -> 185/187 (the 7 were refused with "Blocking step Route
  cannot process action pass" -- this, not old rules); the dev games and
  all fixtures replay with zero divergence in Ruby's load (`ruby_diff.py
  --loading`); 1822 / PNW / MX unchanged (corpus, fixtures, walks; base
  1822's one city + town hex, D35, keeps minor 24 a route to Fishguard
  after the 57 in all 145 scrape positions where it would matter);
  `legal_move_walk.py`: 2 of the 8 1822CA walks change from their first
  such position (`all` ca92d55d... -> ed6cdfb6...). Regression:
  `tests/test_g1822_route_skip.py` (fixture
  `1822CA/bots_1359_no_route_after_lay.json`: game 1359 without the
  refused run_routes). Open, the same class: CA's stale graph after a
  'remove' acquisition (`ruby_graph_store` in `process_merge`, also a
  live-only compute): Ruby's server accepts 263806's lay @1533 (load to
  1532, the lay live) that the engine and the live rig refuse; a faithful
  emulation needs Ruby's loading-mode graph cache (a Token step's
  `can_token?` computes it too).

## 1822PNW (2026-10-18)

Pacific Northwest, 3-5 players: a `GameTitle` of the 1822 family
(`title/g1822pnw.rs`, data `title/g1822pnw_data.rs` generated verbatim
from `lib/engine/game/g_1822_pnw/` by `scripts/g1822_title_data.{rb,py}`),
the family table's `Variant::Pnw` row, and its own behaviour in
`g1822/pnw.rs` (replay) and `g1822/pnw_legal.rs` (generator). Ruby's
`G1822PNW` subclasses, and what the engine does for each:

* Steps: PNW `AcquireCompany` (P20 backroom negotiations → choose the
  associated minor to replace), `Assign` (P15 paper mill, P17 ski haus;
  parallel company actions, never blocking), `SpecialTrack` (P10 cubes,
  P12/P13 port tiles, P16 portage, P18 boom town, P19 coal mine + coal
  token, extra-track cubes), `Track` (builder cubes, token cities,
  forests, H19's city+town tiles), `Dividend` (3× jumps), `MinorAcquisition`
  (regionals after two payouts, the coal token moves), `IssueShares` (no
  minors), `BuySellParShares` (associated-minor conversion: par → choose
  the exchange), the Merger round (`Merge`: merge / par / shares / token,
  `TokenMerger`), the regional railways (A, B, C: bid for in the SR, never
  operate), starting packets, the tokencity tile sequences (Portland O8,
  Seattle H11), mail subsidy on laid port tiles, `MUST_SELL_IN_BLOCKS`.
* Map: lanes are modelled in the graph walk for PNW (Ruby
  `Path.make_lanes`: a `lanes:2` path is two paths, crossings
  lane-matched, the walk's edge counters keyed by lane — Portland's
  `lanes:2` and P9's `b_lane` reach hexes a merged path cannot); `track:thin`
  ferry paths are never walked; builder cubes are icons on the TILE (a tile
  upgraded away keeps its cubes in the supply and brings them back, with
  their £40 discounts, when it is laid again — 243949).
* Ruby quirks reproduced (each probe-confirmed): Ruby's Graph cache is
  never cleared after a home token, a regional's float token or a
  closure, so a graph the Merger round computed (`Merge#mergeable`)
  answers stale through the stock round into the next OR until the first
  tile lay / token (`G1822State::ruby_graphs`, PNW only — 238430, 239750);
  the route latch also fills from those computes; the coal token is not a
  graph origin (`city_tokened_by?` takes :normal and :destination only)
  and a route's token stop may not hold it (`check_other`); a minor's
  `tokens.first` is its home token, never the coal token; any
  corporation may `choose` in the Route step, and run_routes detaches the
  pullman from whoever holds it (265923); a pullman choice is `to_i`'d
  ("withhold" → train 0, 253182); a portage lay uses up the turn's lay for
  every other company (`SpecialTrack#get_tile_lay`); a blue hex only
  upgrades to blue.

### Validation numbers (2026-10-18)

* **Ruby fixtures**: all 17 of `public/fixtures/1822PNW` (vendored
  anonymized by `scripts/vendor_ruby_fixture.py`) replay end to end with
  the recorded scores (`tests/test_g1822pnw_fixture_replay.py`) and zero
  per-action divergence from Ruby HEAD.
* **Corpus audit** (597-game 2026-10 scrape, 3-5p): 589 outcome match, 8
  rejected — all 8 `ruby_rejects_same` (Ruby HEAD rejects the record at
  the same action: 4 tokens into a full I12, 3 old-rules rotations, a ski
  haus on the coal mine). Ruby per-action diff of all 597: zero state
  divergence.
* **Router check** (59,301 recorded runs): engine = human in 55,336
  (93.3%), above in 3,944 (6.7%; Ruby HEAD validates and prices every
  one of those runs at the engine's total), below in 21 — none a router
  shortfall: Ruby HEAD rejects 17 of those human runs (old servers let two
  trains share track) and prices 4 under the engine's optimum (stale
  records). 1.6 ms per call, the slowest 0.44 s. The router knows PNW's
  revenue extras (forest +10 per timber hex crossed, the ski haus +30, the
  portage −10 per PNW1/PNW2 tile unless P16, the biggest mill and lumber
  baron bonuses per run — each a per-run maximum like the destination
  bonus, with E-train rules) and counts lane capacity per path END (P9's
  `b_lane` lets two routes, or one route twice, through its hexside).
* **Fuzz**: in-crate `g1822::fuzz::pnw_random_walks_3_to_5_players` (12
  walks, both purchase policies, 9,488 moves, all finished). Python wire
  walks: 30 under the title's policy (seeds 1-10) and 30 under the
  rules' (seeds 11-20), 3-5p, 43,406 moves, all finished; Ruby HEAD replays all 60
  with zero divergence and zero rejections. Bugs the walks found, fixed:
  Assign's wire fields, conversions at a par no exchange works at (or that
  leaves the player short of their open bids / the major short of the
  difference — Ruby raises), parring a major whose associated minor
  another player owns (Ruby crashes in `after_par`), regionals the major
  cannot pay for, laying on a port tile, the portage lay rule.
* **Completeness** (`scripts/g1822_completeness.py --title 1822PNW`, all
  474,694 human decisions of the 597 games except `run_routes`, against
  the rules' move set): 474,659 match exactly one generated move
  (99.993%), none matches two; 16 (0.003%: 10 private acquisitions, 4
  merges, 2 train buys) are legal but excluded by the cross-player
  policy. The 35 misses are replay-only: 8 decisions Ruby HEAD itself
  rejects (the `ruby_rejects_same` records), 14 out-of-order discards, 3
  re-acquisitions of an owned company, 3 raises of one's own highest
  bid, 5 UI-stale chooses (3 share counts sent at the merge token prompt
  — Ruby takes them as `exchange` —, a "withhold" taken as pullman train
  0, another corporation's pullman choice in the Route step), 1 cube on
  a hex that holds none (the UI never offers it; process does not check),
  1 partial payoff above the player's cash. Generator calls leave the
  state untouched (the latch and the Ruby graph cache are restored):
  replay with the generator interleaved rejects exactly the 8 records
  Ruby rejects.

### Cross-player cases (PNW)

The title uses the family default (`RESTRICTED`). PNW adds:

1. Regionals (A/B/C) are owned by the player who won their bid and are
   acquired by majors through MinorAcquisition — counted as "another
   player's minor" (excluded unless the major's president owns it). The
   ambiguity: regionals never operate, so they are closer to a private
   than a minor; the policy treats them like minors (the user's rule for
   minors).
2. Merger-round merges need both minors to have the same owner (a rule,
   not the policy).
3. Conversion (SR) and P20 are the owner's own minor / the bank's — not
   purchases.
4. P20's replaced associated minor is a bank minor — unaffected.

### PNW known issues

* ~~**Tile instance**~~ fixed 2026-11-14 (see "Tile instances" below):
  the generator laid the lowest-numbered free instance of a tile, Ruby's
  UI the first of the name in its supply; in PNW an instance upgraded off
  the map keeps its builder cubes and brings their discount back when laid
  again (232649 @1168: the human laid 9-13, the generator offered 9-2,
  $10 cheaper). The generator now offers Ruby's instance.
* PNW lays: since 2026-11-14 plain lays are pre-validated
  (`g1822_pnw_lay_prevalidate`, "Generator speed" above); token cities,
  impassable old colours, H11 / H13, the PNW tiles and multi-lane hexes are
  still applied to a clone (once).
* The Ruby graph-cache emulation is entered only where Rust mirrors a full
  Ruby compute (the Merger round's connection checks); a graph Ruby
  caches elsewhere and later reads stale would still be fresh here (none
  in the corpus or the fuzz).
* 1822 itself keeps one path per `lanes:2` path and per-hexside lane
  caps (a_lane / b_lane widths are read for PNW only); its corpus never
  needs more.

## 1822MX (2026-10-18)

The Railways of Mexico, 2-5 players (3-5 for training): a `GameTitle` of
the 1822 family (`title/g1822mx.rs`, data `title/g1822mx_data.rs`
generated from `lib/engine/game/g_1822_mx/`), the family table's
`Variant::Mx` row, its rules in `g1822/mx.rs` (replay) and
`g1822/mx_legal.rs` (generator). Ruby's `G1822MX` overrides, and what the
engine does for each:

* **The NdeM** (Ferrocarriles Nacionales de Mexico, `NDEM`): a major with
  no president (owned by the pool), floated at setup at par 100 with its
  shares in the pool, outside the cert limit, never sold out, its sales
  moving nothing (`setup_ndem`, MX SharePool / BSPS / `sell_shares_and_
  change_price`). It takes over the home of the earliest of M14/M15/M17 in
  the shuffled stack and of every first-bid-box minor nobody bids on while
  it is open (`replace_minor_with_ndem`: the company is deleted, the
  reservation goes, a token unless it already has one in that city, a new
  pool share), receives the unbid minors' L trains (`send_train_to_ndem`:
  an L flips to a 2 in phase 2, its oldest trains rust over the limit),
  operates last, its shareholders lay its track in turn (MX Track:
  `@ndem_tile_layers`), never tokens, pays out automatically (its own
  price rule: right once per full share price earned). The first 7-train
  privatizes it (`close_ndem`): it moves to operate next, runs once more,
  `CashOutNdem` sells every player's NdeM shares to the pool and
  `AuctionNdemTokens` auctions its tokens — the chooser (priority order)
  picks one (`remove_token`) or passes, players bid in 10s up to their
  richest exchange-token major's cash (`bid` with no company), the winner
  names the buying major (`merge`); then `close!` (its tokens stay on the
  map). `BaseGame.g1822_acting_player()` names the deciding player for
  the NdeM's moves (tile layer / chooser / bidder / winner, else its first
  shareholder in priority).
* C1 (FCM's concession, a £200 minimum: `discount -100`, now emitted by
  the data generator) brings minor 18, floated on purchase (par 50, $100,
  its company stays the player's without being a certificate:
  `G1822State::owner_only`); M18 sits last in the minor stack.
* Companies: P7 double cash (G1822's double-cash code — MX overrides every
  reader of `COMPANY_DOUBLE_CASH` with the same code for P7), P8 advanced
  tile lay, P9 extra tile lay (or a cube), P10/P11 three builder cubes
  (when: track), P12/P13 remove town, P14/P15 mail, P16 stock drop (−$10 a
  round, `close_p16` through SpecialChoose — it never blocks — or when
  unpaid, moving its owner left), P17/P18 port tiles (blue spikes; blue
  upgrades to blue only; turned to the spike's first path), train
  privates P1-P6 incl. P3's 3/2P (half revenue after its bonuses, rounded
  to 10).
* Map: builder cubes are block icons on the hex's current tile (mountain
  2, hill 1, river 1; 80/40/20 off) and every lay strips them from the
  new tile; Mexico City (N23) holds several homes (`multiple_tokens_
  allowed_on_home_hex?`) and is one route group; M22 must connect to
  Mexico City while nobody holds C2 or presides MC; preprinted green
  hexes (N25) are green; `track:thin` ferries are never walked; the
  neighbour map is Ruby's setup-time `connect_hexes`.
* Ruby quirks reproduced: minor 14's $20 home token is placed free
  (City#place_token spends nothing); a `["local", hex]` run is rebuilt on
  the hex's FIRST tokened city (two local runs in two cities of one hex
  are illegal); `remove_extra_tokens!` returns the token latest in the
  corporation's token list (map tokens now carry their corporation
  token's identity, `Token::serial`, MX only) and Hex#lay does not sort
  cheaters (Ruby's `transform_values` sort is a no-op); the tokens up for
  auction are those at the NdeM's turn start, following their city through
  upgrades; Ruby crashes on `close!` when the NdeM holds cash (a train
  bought from it) — the engine raises "(Ruby raises)" there too. Ruby also
  crashes (nil.place) when the NdeM must take an 11th home with all ten
  tokens out; since 2026-11-14 the engine follows the printed rules there
  instead and gives the NdeM another token (an intentional deviation: "The
  NdeM's eleventh home" below).
* Preprinted tile ids are "<coord>-<index in its HEXES group>" (Ruby
  init_hexes); the wire city ids use them (`Family::hex_index`, generated;
  1822 / PNW keep index 0 as validated).

### Validation numbers (2026-10-18)

* **Ruby fixtures**: all 6 of `public/fixtures/1822MX` (vendored
  anonymized) replay with the recorded scores
  (`tests/test_g1822mx_fixture_replay.py`) and zero per-action divergence
  from Ruby HEAD, city token slots included (`ruby_diff.py --tokens`).
* **Corpus** (363-game 2026-10 scrape, 2-5p, 51 with higher_cert_limit):
  363/363 outcome match; Ruby per-action diff of all 363: zero state
  divergence, city token slots included.
* **Router check** (34,769 recorded runs): engine = human in 32,292
  (92.9%), above in 2,462 (7.1%; Ruby HEAD validates and prices every one
  at the engine's total), below in 15 — none a shortfall: Ruby HEAD
  rejects all 15 human runs (13 run two local trains in two cities of one
  hex, see above). 0.8 ms per call.
* **Completeness** (all 269,099 human decisions except `run_routes`,
  against the rules' move set): 269,085 match exactly one generated move
  (99.9948%), none matches two; 14 (0.005%: 2 private acquisitions, 6 train
  buys, 6 minor acquisitions) are legal but excluded by the cross-player
  policy. The 14 misses are replay-only: 12 out-of-order discards and 2
  re-acquisitions of an owned company. NdeM auction decisions (778
  remove_token, its bids, merges) all match.
* **Fuzz**: in-crate `g1822::fuzz::mx_random_walks_3_to_5_players` (12
  walks, both policies, higher_cert_limit on even seeds); wire walks: 30
  under the title's policy (seeds 1-5) and 30 under the rules' (seeds
  6-10), 3-5p × base / higher_cert_limit, 42,579 moves — 26 finished, the
  rest at the Ruby dead ends above (the NdeM's 11th home -- no longer a
  dead end since 2026-11-14 --, its cash at close!, a ranged payoff that
  ends the round into the 11th home); 25
  reach the NdeM auction. Ruby HEAD replays all 60 with zero divergence
  (token slots included) and zero rejections. Bugs the walks found, fixed:
  wire city ids of preprinted hexes, a port tile upgraded to a city tile,
  the 3/2P priced in full, two local runs in one hex, remove_extra_tokens'
  choice of token.

### Cross-player cases (MX)

The title uses the family default (`RESTRICTED`). MX adds:

1. The NdeM has no president: a train bought from it is "from another
   player" (excluded). Under the rules' set such a purchase gives the NdeM
   cash, and Ruby's `close!` then raises at its privatization.
2. The NdeM token auction sells the state's tokens to a major the winner
   presides — not a purchase from a player.
3. Minor 18 comes with C1 (bank) — unaffected.

### MX known issues

* The NdeM holding cash at close is a Ruby dead end the engine mirrors
  (see above). The NdeM running out of tokens was one too until
  2026-11-14 (real games come close: 2 of 363 used all ten tokens; common
  in self-play); it now follows the printed rules -- an intentional
  deviation from Ruby, see "The NdeM's eleventh home" below.
* `G1822::Step::Choose#auto_actions` (an inconsequential double-cash choice
  is passed automatically) is not mirrored by the generator, which offers
  `choose` / `pass` (both legal).

### The NdeM's eleventh home (2026-11-14: findings, the options, the user's decision: (a))

In the 1822MX CPU smoke, "the NdeM has no token left for the minor's home (Ruby raises)" ended 18 of
39 eval games at T 0.5 (3 players 10 of 12, 4 players 3 of 12, 5 players 5 of 15; 0 of 8 at T 1.0) and
9 of 48 policy-gradient games. It never occurs in human games.

**The sequence.** At the end of every Stock Round while the NdeM is open (until the first 7 / E-train
privatizes it), the minor in the first minor bid box that nobody bid on is removed
(`remove_minor_and_first_train`): the next depot train goes to the NdeM (`send_train_to_ndem`) and
`replace_minor_with_ndem` deletes the minor's company, drops its home reservation, places an NdeM
token in that city (unless the NdeM already has one there) and adds a 10% NdeM share to the pool.
The NdeM starts with one such home (setup: the earliest of M14 / M15 / M17 in the stack) and Ruby
gives it ten tokens (`tokens: [0] * 10`, `g_1822_mx/entities.rb`). At the eleventh replacement
`ndem.find_token_by_type` is nil and `city.place_token(ndem, nil, check_tokenable: false)` raises
NoMethodError; the engine raises "(Ruby raises)" at the same place. The Stock Round's last pass,
the only move left, ends the game there (`g1822_ruby_dead_end`, termination `dead_end`).

Every dead end among the 41 smoke games that replay past SR1 (34 eval, 7 PG -- PG games saved before
the seat fix do not replay; scratch: `<g1822data>/../g1822followup/analyze_mx.py`, the eval and PG
collections of `rl_model.md`'s smoke): 19, all this one; at Stock Round 10-13, in phase 3-6 (12 in
phase 5), with the NdeM's ten tokens on the map and the first box's minor unbid. Ruby HEAD replays one
(`1822MX_t05_3p` game m0_5, 773 actions) with zero divergence and raises
``undefined method `place' for nil:NilClass`` at its final pass, where the engine raises.

**Why humans never hit it.** Not a move they avoid: humans also leave the first box's minor unbid in
most Stock Rounds (1,341 of 1,687 Stock Rounds from SR2 to phase 7, 79%; the bots 321 of 357, 90%),
so their NdeM grows the same way. But human games reach phase 7 after a median 8 Stock Rounds (7-8
in 82% of 264 replayed scrape games), the bots' after a median 10 (9-12): the bots buy trains later,
and every Stock Round before the 7 costs the NdeM another token. Human NdeMs peak at 7 tokens
(modal), at 10 in 2 of 264 games, never 11; the bots' reach 10 in 29 of 41 games.

**The printed rules** (1822MX, All-Aboard Games; the BGG file Ruby links, read via
rulespal.com/1822mx/rulebook): 4.4.2 "the NdeM may claim stations in minor company home locations and
replace the minor company's certificate with an NdeM certificate"; 5.12.5 the Bid Box 1 minor
unsold at the end of the Stock Round is removed from play; 5.12.6 "While the NdeM is open, any minor
company that is removed by the game is turned into an NdeM station" -- "flip the token to the NdeM
side and place it in the minor's home city" (the NdeM "may have multiple unconnected stations on a
hex/tile"); 6.22.5 stations not sold at privatization "remain on the board as blocking tokens". The
NdeM's stations are the removed minors' own home tokens turned over (each has an NdeM side, 2.1.7);
the rules state no limit and the components have no separate NdeM tokens. **So the published game
has no cap -- Ruby's ten tokens are an implementation limit, and Ruby is wrong there (it crashes the
site's game).**

**Options.**
* (a) *Rules-faithful fix*: when the NdeM has no unused token, give it one more (in Ruby terms
  `ndem.tokens << Token.new(ndem, price: 0)`) and place it. It departs from Ruby HEAD only where Ruby
  has no continuation (no site game or record goes past the crash), so replay, the corpora and the
  human datasets are unaffected; MX games run to their real end (7-trains, the privatization auction
  -- which then auctions every station -- and the bank). A few lines in
  `g1822_mx_replace_minor_with_ndem`; the 10 -> 11 step is checkable against the rules, the states
  after it against nothing (Ruby crashes); worth a check that the encoder's NdeM token features
  accept more than ten; an upstream issue to tobymao/18xx is optional.
* (b) *A self-play-only deviation in the legal-move lists* (as 1830's train-shuffle rule): there is
  no natural one. The trigger is a Stock Round ending with the first box's minor unbid; keeping
  self-play out of it means forcing a bid on that minor (taking away the last pass), which some
  players cannot afford and which distorts what the agents learn about the bid boxes. Closing the
  minor without a station once the ten are out (as after privatization) is a process change, not a
  legal-move filter, and matches neither Ruby nor the rules.
* (c) *Score the game as it stands* (today): the game ends 0-3 Stock Rounds before phase 7, its
  economic end never comes, the outcome is mid-game net worth, and it is an end condition the game
  does not have -- a player ahead can end the game by letting the first minor go, something no real
  game rewards.
* (d) *Drop such games' rows*: wastes a fifth (PG) to a half (T 0.5 evals) of MX self-play at the
  current strength, keeps a biased sample (the games where the 7 came in time) and still needs a rule
  for evals.

**Recommendation: (a).** It is the printed rule, it changes nothing Ruby can replay, and it removes
the commonest MX termination. (The other MX dead end, the NdeM holding cash at `close!`, needs a
train bought from the NdeM -- a cross-player purchase the title's policy excludes -- and did not
occur in the smoke.)

**Decided (a) by the user (2026-11-14: "just give ndem more tokens"); implemented.** An intentional
deviation from Ruby HEAD, made to follow the printed rules (5.12.6), in the engine's processing
(replay and self-play alike -- Ruby has no state there to be faithful to): when
`replace_minor_with_ndem` needs a station and the NdeM has no unused token, the NdeM gets a new token
of its normal type (price 0, appended to its tokens: Ruby's `ndem.tokens << Token.new(ndem)` would
do the same) and places it (`g1822_mx_replace_minor_with_ndem`); it is the only place the NdeM gains
a station. Nothing else changes: the RL layout (`1822MX-v1`, fingerprint `3e7e94f94384898b`:
PlaceToken / RemoveToken / Bid.token are indexed by city slot, not by token), the encoder (token
counts are plain ratios, hex token counts per slot), the router (the NdeM's graph is its map tokens)
and the privatization auction (every station on the map is a lot) take any number of stations.
Checks:
* **Up to the tenth station nothing changed.** The MX scrape at index level gives A4's numbers
  (287,921 of 287,936, 0 ambiguous, 0 decode / apply mismatches); the 6 Ruby fixtures replay
  (`tests/test_g1822mx_fixture_replay.py`). 18 wire walks (`scripts/g1822_fuzz.py --title 1822MX
  --players 3 4 5 --seeds 1-6 --rules base`), all finished: Ruby HEAD replays the 13 that never need
  an eleventh station with zero divergence (token slots included, the same final scores), and the
  other 5 (11-12 stations) with zero divergence up to the action placing the eleventh, where Ruby
  raises ``undefined method `place' for nil:NilClass``.
* **Past it.** The smoke game above (eval `1822MX_t05_3p` m0_5), continued from its last pass by
  random generator moves: an eleventh and a twelfth station, the privatization auction of the
  stations in phase 7, the bank breaks at action 1,501; at every one of its 727 continued positions
  every generated move applies under both policies (`g1822_refused_generated_moves`) and the RL index
  API lists distinct indices. Regression: `tests/test_g1822mx_legal_moves.py::
  test_ndem_takes_an_eleventh_station` (the game: `tests/fixtures/g1822_generator/
  1822MX_ndem_twelve_stations.json`; also encodes the 11- and 12-station positions).
* **The smoke's games.** Of the 41 that replay (34 eval, 7 PG), the 22 that had finished replay to
  the same end; the 19 that had dead-ended were continued from their last recorded action by the SL
  policy at T 0.5 in every seat: all 19 reach the game's end (18 by the bank, 1 by the stock market;
  72-383 more decisions), with 11-14 NdeM stations at the peak, no refused move.

## 1822CA (2026-10-18)

The Railways of Canada, 2-7 players as Ruby (3-6 for training; the 2p and
7p games replay, nothing 2p/7p-specific was validated beyond that): a
`GameTitle` of the 1822 family (`title/g1822ca.rs`, data
`title/g1822ca_data.rs` generated from `lib/engine/game/g_1822_ca/`, a flat
map with "AA".."AP" and lowercase "a6"/"a8" coordinates — `parse_coord`
now reads Ruby's LETTERS / NEGATIVE_LETTERS), the family table's
`Variant::Ca` row, its rules in `g1822/ca.rs` (constants, tiles, sawmill,
acquisition lay, DD), `g1822/ca_tokens.rs` (QMOO, destinations, P10),
`g1822/ca_route.rs` (pullman / grain attachments, small mail) and
`g1822/ca_legal.rs` (generator). The CA scenarios (1822CA ERS / WRS: 41 /
25 scraped games) are separate titles and not done. Ruby's `G1822CA`
overrides, and what the engine does for each:

* **Map and tiles.** The five big cities (Toronto AC21, Ottawa AE15,
  Montreal AF12, Quebec AH8, Winnipeg N16 — several cities each, one route
  group each) with CA's rotation table (`legal_tile_rotation?`) and
  BIG_CITY_ILLEGAL_TILE_UPGRADES; mixed-slot cities keep their slots
  (Tracker `city_sizes_maintained`); the white AG13 (a city and a town)
  takes 5 / 6 / 57 (its town goes); the mountain passes E11 / F16 take
  7 / 8 / 9 despite their labels; TRACK_RESTRICTION :permissive (only "New
  track must override old one"); max exits for unlabeled cities only;
  MAJOR_TILE_LAYS with cannot_reuse_same_hex on both lays; lanes: the A /
  B tiles, AC23 and Y29 have `lanes:2` paths (Ruby `Path.make_lanes` as for
  PNW, plus `lane_match_different_sizes?`: a 2-lane path meets 1-lane track
  on one lane only).
* **Detroit-Duluth.** A blocker corporation `DD` fills Q19 and Y27 (their
  cities also have `visit_cost:99`) until the first 3-train
  (`open_detroit_duluth`: tokens destroyed, the DD tiles laid without the
  supply).
* **QMOO's home** (`update_home`): its reservation follows Quebec's cities
  (a city when exactly one has room, else the hex → a pending token), a
  yellow lay over its placed home token takes it back up; the extra
  PendingToken step after Track places it. ICR's destination (any Quebec
  city it connects to: `place_token`) and the exit-specific destinations
  (GNWR / NTR at Winnipeg, GT at Montreal: `destination_exits`) pick the
  city; `@destinated` keeps DestinationToken quiet afterwards. Destination
  tokens are cheaters; a lay on a destination hex picks them up first and
  puts them back after (`preprocess_action` / `action_processed`: map
  tokens now carry Ruby's `Token#cheater`, read by CA only).
* **Companies.** P14-P18 free big-city upgrades (extra track, `count_per_or`
  1 — reset at each OR — and gone once the city is gray), P19 / P20 pass
  tiles and P29 / P30 remove-town (consume the whole lay; never on the
  sawmill hex), P12 advanced tile lay (+ P29 / P30 combos), P21 three free
  tiles in any order (closes on the Track pass once used), CA Tracker: no
  consume-tile-lay private after a lay; P10 Winnipeg token (an exchange
  token into an extra slot, `City#extra_tokens`, any time in its owner's
  turn — its ability also opens the Token step); P13 sawmill
  (AssignSawmill: assign, then open +$20 for all / closed +$10 for the
  owner; best single run, ×2 for an E-train or a destination run through
  it); P22 / P23 mail, P24 / P25 small mail (phase subsidy: as the card is
  written since 2026-12-19, every small contract once the company has run
  any train; Ruby's `mail_contract_bonus`, one train per contract, is the
  optional rule `small_mail_one_per_train` -- "Small mail contracts as
  written" under CA known issues); P26 / P27 grain trains;
  P11 tax haven holding several shares (TAX_HAVEN_MULTIPLE).
* **Routes.** The Route step's choices: attach the pullman (CA: "<name>+<2d>",
  d cities / offboards, towns up to 2d plus the cities' unused share, every
  stop pays) and then the grain train ("<name>G": up to 12 grain-elevator
  stops besides the train's own; no single-city local run), "None" skipping
  either; `grain_and_port_bonus` (majors; $10 per elevator + $10 per port
  side, or $20 per port side for the grain-attached train; never the
  pullman one nor E); a second grain train is discarded first; grain trains
  never run.
* **MinorAcquisition → AcquisitionTrack**: the acquiring major's bonus lay
  (slot 0's lay/upgrade whatever it laid before). Ruby keeps the major's
  graph from `entity_connects?` when the token choice is 'remove' (no
  clear): the bonus lay sees it stale — emulated (the PNW graph memo, CA
  `process_merge` only); Ruby HEAD rejects one corpus game there (263806),
  as Rust does.
* Stock: the one-row market's sell movement (president: left per 10%,
  others one; 2 players: left per share for the president only), sold out
  → right, issuing → left per share; the bank break adds one OR to the set
  (`game_end_set_final_turn!`).

### Validation numbers (2026-10-18)

* **Ruby fixtures**: all 7 of `public/fixtures/1822CA` (vendored
  anonymized; one 7-player) replay with the recorded scores
  (`tests/test_g1822ca_fixture_replay.py`) and zero per-action divergence
  from Ruby HEAD, city token slots included.
* **Corpus** (187-game 2026-10 scrape, 2-7p): 178 outcome match, 9
  rejected at a file action Ruby HEAD also rejects (8 minors passing a
  Route step they must run — old rules — and 263806's stale-graph lay
  above); Ruby per-action diff of all 187: zero state divergence (token
  slots included) up to those points. **2026-12-17:** 185 outcome match;
  7 of those "minors passing a Route step" were the live rig's
  `route_info` latch, not old rules (family "Known issues": a Route step
  Ruby's load skips). Left: 228127 @910 (Ruby's server refuses it too)
  and 263806 @1533 (Ruby's server accepts it: the stale graph is the
  live rig's too, open).
* **Router check** (20,945 recorded runs): engine = human in 18,629
  (88.9%), above in 2,313 (11.0%; Ruby HEAD validates and prices every one
  at the engine's total), below in 3: Ruby HEAD rejects 2 of those human
  runs (a plain 7 and a plain 5 run with 18 / 15 stops after an undone
  pullman choice), 1 real shortfall (257158 @1556: a grain-attached 7, a
  pullman 5 and an LP — 1,020 vs 1,030; the compatible pullman route is
  not among the 16,000 best kept). 30 ms per call on average, up to ~20 s
  in the densest late positions (see known issues). CA router settings:
  scouting depth 512, TOP_K 16,000, repeated full passes while the
  combination improves (the better of the passes kept), E-trains searched
  last in the combination (they share no track with the rest), a
  150M-step combination budget, E walks 3M steps and branch-and-bound E
  tours (the other titles are unchanged).
* **Completeness** (all 175,886 human decisions except `run_routes`,
  rules' move set): 175,860 match exactly one generated move (99.985%),
  none matches two; 13 (0.007%: 6 private acquisitions, 4 train buys, 3
  minor acquisitions) are excluded by the cross-player policy. The 26
  misses are replay-only or rejected: 16 out-of-order discards, 1
  re-acquisition of an owned company, 9 at the Ruby HEAD rejections above.
* **Fuzz**: in-crate `g1822::fuzz::ca_random_walks_3_to_6_players` (16
  walks, both policies: 16,746 moves, all finished); wire walks: 20 under
  the title's policy (seeds 1-5) and 20 under the rules' (seeds 6-10),
  3-6p, 47,323 moves — 39 finished, 1 at a Ruby dead end (an emergency
  sale whose presidency change is ranked against the tax haven: Ruby
  raises). They cover P10 (32 tokens), the sawmill (35), P12-P21 / P29-P30
  lays, 284 "None" route choices and the attachments, 58 destination
  tokens (ICR's city choice in 3 games), minor acquisitions with every
  token choice. Ruby HEAD replays all 40 with zero divergence (token slots
  included) and zero rejections; one (4p s10) Ruby could not finish: from
  file action 1509 its DestinationToken pass check (`nodes_connected?`, a
  path walk) ran over 15 minutes on that dense random map — compared up
  to there. The first Ruby replay found the one generator bug: a
  destination `place_token` wire without `token_type` (Ruby's PlaceToken
  then takes a normal token).
  `scripts/ruby_shims.rb`: CA's `check_distance(route, visits, train =
  nil)` ends in a bare `super` into G1822's two-argument method, which MRI
  rejects (ArgumentError) on every route Ruby validates; the site runs Opal,
  which ignores the extra argument — the rig mirrors Opal (human records
  carry their revenue, so Ruby never validates them).

### Cross-player cases (CA)

The title uses the family default (`RESTRICTED`); CA adds no acquisition
of its own (P10, P13 and the big-city privates are the owner's abilities;
the acquisition bonus lay follows a minor acquisition the policy already
filtered).

### CA known issues

* **Small mail contracts as written (the user's ruling, 2026-12-19).** The card (P24 / P25): "Pay
  phase-based rate of $10 (yellow)/$20 (green)/$30 (brown)/$40 (grey) to the treasury of the company. The
  company must operate a train to claim the mail income." The user: "as written, small mail contracts
  should just pay out if you operate any train, including permanent Ls, and they shouldn't have a
  one-per-train limit." Ruby's CA `mail_contract_bonus` gives each contract a train of its own: at most
  one small contract per route, and when the routes are fewer than the contracts each route takes only
  the bigger of the next large bonus and the small rate (2 small contracts, 1 train, green: $20; 1 large
  + 1 small, 1 train: only the bigger). **The engine's default since 2026-12-19:** once the company has
  run at least one route this OR (any train, L / LP included: the routes the Route step recorded), every
  small contract it owns pays the phase's rate (`small_mail_subsidy`: $20 in phases 3-4, $30 in 5-6, $40
  in 7; the card's $10 yellow never pays -- only majors acquire P24 / P25, from phase 3); total = the
  large bonuses, unchanged (one per contract and per route, best first, no L / LP: the errata) + small
  contracts x rate; no route, nothing (`g1822::ca_route::ca_mail_total`, cargo tests
  `ca_route::tests::small_mail_*`). **Ruby's reading is the engine's optional rule
  `small_mail_one_per_train`** ("Small mail contracts: one per train (18xx.games)";
  `title::g1822ca::OPTIONAL_RULES`, the title's only rule; Ruby has none), so games played under Ruby
  replay as played. It is on wherever a recorded game is replayed: the replay harness adds it
  (`tests/title_replay_harness.RUBY_REPLAY_RULES`, `replay_game(..., ruby_rules=True)` by default), the
  importer replays and records every 1822CA human game under it (`titles.TitleSpec.import_rules`; the
  record's `rules` stays `base`, its `optional_rules` and `import_rules` name the rule; the token encoder
  does not flag it: no legal move changes, only a subsidy the engine computes), and the bots
  (`rl18xx/agent/advisor/titled.py`) and the 1822 analysis (`titled_analysis.py`) follow a site game
  that names it in `settings.optional_rules` under it (`TitleSpec.engine_rules`). Self-play, the evals
  and the start files play the default; the site passes the rule on games begun before the ruling.
  Impact on recorded games (the 187-game CA scrape): with the rule every game replays as before (the
  2 known rejections unchanged); without it 50 games differ, 34 of them stop part-way (a richer major's
  MinorAcquisition step, a sale, a token, a merge) -- the reason recorded games need the rule. The 8
  Ruby fixtures replay the same either way (no run with fewer trains than contracts);
  `tests/test_g1822ca_small_mail.py` vendors scrape game 264484 (GTP, both small contracts, one 7-train in
  phase 7: Ruby $40, the card $80). Start files: the 138 SR1-end starts replay unchanged; of the 680
  mid-game cuts, 6 replay at other treasuries and 1 no longer replays (264405's SR6 cut in
  `midgame_positions_1822CA_3p.jsonl`: its log stops at action 510, a merge refused at a richer GNWR's
  BuyTrain) -- drop that cut (or rebuild the files: `build_generic_start_positions.py` replays the human
  games under the rule and checks every cut under the default, so a rebuild leaves that game out) before
  a CA run, or it counts as a skipped start. Fixed-seed walks (`scripts/legal_move_walk.py`): only 1822CA's
  digest moves (43b72b21... -> 7b59e0e4...; 6 of its 8 walks differ, from position 224-556 on; `all`
  ed6cdfb6... -> 328965aa...); every other title's digest and the 1830 / 1867 / 1822 neutrality pins are
  unchanged. The site's `ca_walks_are_pinned` (`src/site/g1822/tests.rs`) re-pinned its 4p and 5p walks;
  under `small_mail_one_per_train` all four are the old pins (Ruby's computation exactly). CA self-play /
  eval games saved before this change were played under Ruby's reading without naming it: they replay as
  played only with the rule added.
* **Fixed 2026-11-14: a grain name left on a train** (a policy game, the SL smoke checkpoint at T 0.5,
  died on `Choose.grain ["route:grain", "LP-G", "0"] is not in the layout`: GT was offered the grain
  train for a train still named "LP-G"). **The cause is Ruby's; the engine mirrored it until 2026-12-03 and
  follows the printed rules since** (the next entry: the attached L / LP stays a local train, so the Route
  step is not skipped; anything attached at the end of a turn comes off).
  `attach_grain_train` renames the train ("LP" -> "LP-G", "L" -> "LG", `no_local` on), and G1822's
  `can_run_route?` asks for a LOCAL_TRAINS name (L / LP) or a route on the graph. So when the grain
  train goes onto a corporation's last L / LP and the corporation has no route on the graph
  (`route_available` false: e.g. its track reaches no second stop yet), its Route step has no action
  left right after the `choose` and is skipped: no `run_routes`, so no `detach_grain_train`, and the
  next operator's `Route#setup` drops `@grain_train` with the name left on -- for the rest of the game.
  Ruby HEAD does exactly this: a walk (the generator, acquisitions and attachments favoured; 3
  players, seed 4) in which ICR (3, 3, P, LP, G; no graph route) attaches the grain train to its LP,
  and 8 random continuations of it (660-825 actions each; in the four counted, ICR runs routes with
  the "LP-G" 13-18 times and attaches the pullman -- "LP-G+2" -- and the grain train again -- "LP-GG"
  -- to it), replay in Ruby with zero divergence, city tokens included. Never in human games (the CA scrape: 0 of 148 replayed games); in targeted
  random walks about 1 in 100-200. What the engine did not mirror, all fixed:
  * the RL descriptors named the train by its current name, which no layout axis holds:
    `rl::g1822::train_type` names its type (the grain suffixes off) for Choose.grain / Choose.pullman
    / BuyTrain.* / DiscardTrain. **The layouts and their fingerprints do not change.**
  * the router took any CA name ending in "G" for a grain-attached train: now only the Route step's
    attached train is one; a left-over "LG" / "LP-G" runs as in Ruby (`stop_type` reads
    `@train_with_grain`): an L / LP that is not `local?` -- one city and one town, never a single
    city, outside the local-city check, the ordinary grain / port bonus (`Kind::Local { no_local }`).
  * G1822 memoizes `crowded_corps` and resets the memo only when trains move (Game#buy_train,
    #remove_train of a corporation's train, #transfer(:trains), #rust_trains! -- every
    Phase#buying_train!). The rename resets nothing, so until trains next move the memo still counts
    the train as an LP (an extra train); the engine counted the new name at once and made ICR discard
    (the walk's first divergence from Ruby). `CaState::crowd_memo_names` (the grain-attached trains
    newer than the memo), cleared by `g1822_trains_moved`; it also replaces the round-only grain
    branch of `g1822_crowded_corp`.
  * a left-over "LG" rusts as an L (`g1822_rust_trains` read the name; Ruby reads `rusts_on`).
  * discarding a left-over train: it is no extra train, so it goes to the pool, where
    `remove_variants!` leaves its card no variant (none is named "LP-G"), and Ruby's next
    Depot#min_price compares nil and raises (5 of 6 earlier continuations; the sixth raised when a
    minor bought it from the pool with variant "LP-G"). The process raises "(Ruby raises)" and the
    generator leaves the discard out (a crowded corporation holds more than its limit, so another
    train is always there to discard) -- the one move the generator drops that Ruby's UI shows,
    because Ruby cannot continue after it.
  Residual (not seen): a left-over "LG" is buyable from another corporation like any L (Ruby's
  flag); a seller holding an L and an "LG" would offer two moves with one BuyTrain.corp index (it
  needs a corporation whose last local train is an L, a grain train and no route, in phase 2).
  Regression: `tests/test_g1822ca_legal_moves.py::test_grain_name_left_on_a_train` (the walk, cut
  after 1,135 actions: `tests/fixtures/g1822_generator/1822CA_grain_name_left_ICR.json`), the cargo
  test `ca_route::tests::grain_suffixes_come_off`. A self-play-only alternative -- not offering a
  grain attachment that takes away the corporation's run -- would keep agents out of the state; not
  done (the move is legal on the site and merely bad).
* **Fixed 2026-12-03: a pullman name left on a train** (1822CA's PG `gpg1822CA_a4_20261203` died twice
  in update 3: `Choose.pullman ["route:pullman", "5P+10", "0"] is not in the layout`, then, after the
  first fix, `index 3524 names two legal moves: DiscardTrain NTR 5-0 and 5-1`). The same skipped Route
  step strands the pullman: a corporation with the pullman, the grain train, one L / LP and another
  train, and no route on the graph, attaches the pullman (CA `attach_pullman`: "5P" -> "5P+10") and then
  the grain train to its last local train; its Route step has no action left and is skipped, so neither
  `detach_pullman` nor `detach_grain_train` runs, and Ruby's next `Route#setup` drops `@pullman_train`
  as it drops `@grain_train` -- the "+10" name and the pullman's distance stay on the train for the rest
  of the game (and the pullman card can be attached again: two pullman'd trains). Random walks: 17
  stranded grain attachments in 3,000 CA games (19,218 attachments), none with the pullman as well;
  the policy found one in ~2,000-3,500 games. Handled as the grain's left-over (b157558, 3ad1389): the
  RL type is the card's ("5P+10" -> 5P, `BaseGame::g1822_ca_base_type`), discarding it is refused and
  not generated (Ruby raises at the pool's next price), it rusts as its type, and other corporations'
  trains are offered once per seller and type (closes the residual above, for "LG" too).
  The engine did not mirror Ruby either: `g1822_ca_route_setup` dropped the grain attachment but kept
  `pullman_train`, so a later operator's `run_routes` in the same OR restored the stranded train's name.
  **The printed rules since 2026-12-03 (the user's call, "Printed rules"):** an attachment lasts one run.
  `g1822_can_run_route` counts the Route step's grain-attached L / LP as a local train (Ruby asks for the
  name), so the step is not skipped: the corporation runs (with no route on the graph, an empty run) and
  `run_routes` takes the pullman and the grain train off; `g1822_ca_detach_stranded`, at the end of every
  operator's turn, takes off anything still attached (a net). No name is left over in a game this engine
  plays; the left-over handling stays for recorded positions. A divergence from Ruby only where Ruby
  strands (never in the 148 human CA games): `tests/test_g1822ca_legal_moves.py::test_grain_attachment_keeps_the_run`
  (the ICR walk now stops replaying at action 594, Ruby's next step). Fixed-seed legal-move walks equal
  before / after for every RL title.
* **Fixed 2026-11-14: other corporations' P / G trains were offered for purchase.** Ruby creates
  every company train with `buyable: false` (each title's EXTRA_TRAINS: 2P, P+ / CA's pullman P, LP,
  MX's 3/2P, CA's grain train G) and its BuyTrain view never shows them from another corporation. The
  engine's buyability was a name list that missed CA's P and G, so the generator offered them (46 of
  48 random CA walks reached such an offer, usually a G for $1 from a same-president corporation).
  Ruby's *process* accepts such a buy only when the action carries a `variant`
  (`Train#variant=` copies the variant hash over the train, `buyable: true` included; the UI sends no
  variant for another corporation's train, and without one Ruby raises "Not a buyable train: G-1" --
  both checked in the rig). Buyability is now the card's (`g1822_train_buyable`: the id's type not in
  EXTRA_TRAINS), which a rename cannot change; the process refuses such a buy as it did for 2P / LP /
  P+. 1822 / PNW / MX offer the same moves as before (in-crate fuzz and generator-reference tests);
  the CA layout keeps its BuyTrain.corp rows for P and G (now unused). Self-play / eval games saved
  before the fix that bought one no longer replay.
* **Fixed 2026-11-14: lays on a destination hex** (a policy-gradient smoke game died on "216-1
  is not legally rotated for 512"). The generator skips its apply filter for a corporation's
  own lays, but `preprocess_action` picks a destination hex's destination tokens up BEFORE the
  lay and the rotation check then reads the graph without them (Ruby HEAD in a strict replay
  too; the Rust process mirrors it), so a corporation connected to its destination only
  through its destination token was offered upgrades there that both engines refuse. Policy
  self-play under the smoke's conditions (the SL smoke checkpoint at T 0.5 in every seat, 3-6
  players, auction / mid-game / human starts), every generated lay applied at every position:
  before the fix 2 of 64 games (85,416 positions) had such lays -- GT's M5 / M6 on Montreal
  (AF12) and GTP's 512 on Prince Rupert (A7, 216-1) at all six rotations, the smoke's error;
  Ruby HEAD replays both games with no divergence and rejects both moves. Such lays now go
  through the apply filter (`g1822_ca_lay_picks_up_tokens`, the condition
  `g1822_ca_preprocess_lay` acts on): the generator offers the lays Ruby's UI shows (its graph
  still has the token) that the process accepts. After the fix: 199 policy games (266,138
  positions), 0 refused lays. The CA scrape's 196,831 human decisions (both policies) offered
  374 such lays at 58 decisions in 25 games (GTP on A7 246, PGE on D10 60, ICR on AH8 26, NTR /
  GNWR on N16 28, GWR on Z28 10, GT on AF12 4); now none, and every other destination-hex lay
  is unchanged (175,822 -> 175,448 lay moves).
  Regression: `tests/test_g1822ca_legal_moves.py` on the two games
  (`tests/fixtures/g1822_generator/`); checks: the ignored cargo tests
  `every_generated_lay_applies` and `rl_path_keeps_state`, `BaseGame.g1822_refused_generated_moves`.
* Router: one shortfall (above) and slow late positions — a CA pullman's
  bound lets every town count (towns are only bounded by 3d stops), so
  pullman / grain walks on the densest maps run long (up to ~20 s for one
  call). Not bridge-ready anyway.
* Kept for Ruby parity: Ruby's `remove_extra_tokens!` / Hex#lay quirks as
  MX (token identity on), and the stale graph after a 'remove' acquisition.
* The scenarios 1822CA ERS / WRS are not implemented.
* A destination `place_token` always places the destination token (Ruby
  takes `action.token`, by `token_type` — a record without it would put a
  normal token there; the site and the generator always name it).
* `lane_match_different_sizes?` is on for CA only; 1822PNW (validated as
  it is) still treats a 2-lane / 1-lane crossing as unconnected — kept for
  byte-identity, worth a probe if PNW ever shows a lane divergence.

## Rigs and gates

```bash
# Ruby probe rig (once): clone + gem dir
git clone --depth 1 https://github.com/tobymao/18xx.git logs/ruby/18xx
docker run --rm --cpuset-cpus 24-31,56-63 -v $PWD/logs/ruby/gems:/usr/local/bundle ruby:3.2-slim gem install require_all
# per-action Rust-vs-Ruby diff (first divergence; --verbose shows rows). Ruby processes each action
# live by default; --loading processes them as Game.load does (the state the server rebuilds before
# it accepts the next action: the step flow to match). The live run checks lay / token / merger
# legality the load skips, but its live-only graph computes can latch route_info (2026-12-17).
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822 tests/fixtures/1822/<fixture>.json
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822 --corpus-dir human_games/scrape_2026_10/1822 <id>...
# Ruby HEAD outcomes (scores / rejecting action) merged into the results file
... scripts/ruby_diff.py --title 1822 --corpus-dir human_games/1822 --audit /tmp/a.json --results-json tests/g1822_ruby_head_results.json
# corpus audit (8 workers)
CUDA_VISIBLE_DEVICES="" taskset -c 24-31,56-63 uv run python tests/corpus_audit.py --title 1822 --glob 'human_games/scrape_2026_10/1822/*.json' --jobs 8 --json /tmp/a.json
# generator: wire fuzz (records games) + Ruby replay of them
CUDA_VISIBLE_DEVICES="" uv run python scripts/g1822_fuzz.py --players 3 4 5 6 --seeds 1-3 --moves 2000 --out /tmp/fz [--policy rules]
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822 --refresh --jobs 8 /tmp/fz/*.json
# completeness and router check (memory: cap each worker, e.g. ulimit -v 12000000)
CUDA_VISIBLE_DEVICES="" uv run python scripts/g1822_completeness.py --jobs 8 --json /tmp/c.json
CUDA_VISIBLE_DEVICES="" uv run python scripts/g1822_router_check.py --jobs 6 --ruby --json /tmp/r.json
# --tokens: also compare every city's tokens slot by slot (fresh --work dir)
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822MX --tokens --work /tmp/rd tests/fixtures/1822MX
# 1822PNW / 1822MX: the same scripts with --title (ruby_diff takes directories too)
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822PNW tests/fixtures/1822PNW
CUDA_VISIBLE_DEVICES="" uv run python scripts/g1822_fuzz.py --title 1822PNW --players 3 4 5 --seeds 1-10 --out /tmp/fzp
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822PNW --refresh --work /tmp/rd /tmp/fzp
# 1822CA: likewise (3-6 players; the rig loads scripts/ruby_shims.rb — MRI vs Opal on check_distance)
CUDA_VISIBLE_DEVICES="" uv run python scripts/g1822_fuzz.py --title 1822CA --players 3 4 5 6 --seeds 1-5 --out /tmp/fzc [--policy rules]
CUDA_VISIBLE_DEVICES="" uv run python scripts/ruby_diff.py --title 1822CA --tokens --refresh --work /tmp/rdc /tmp/fzc
# generator speed (2026-11-14): per-section profile, the corpus differential test (fast vs the
# reference generator, both policies; --both-once runs the reference once per position), the
# fuzz differential walks, the tile instance against the human records / Ruby HEAD
CUDA_VISIBLE_DEVICES="" taskset -c 24-31,56-63 nice -19 uv run python -P scripts/g1822_generator_profile.py --title 1822PNW --every 5 --jobs 8 --out /tmp/p.jsonl.gz
uv run python -P scripts/g1822_generator_profile.py --summary /tmp/p.jsonl.gz --decisions
CUDA_VISIBLE_DEVICES="" taskset -c 24-31,56-63 nice -19 uv run python -P scripts/g1822_generator_diff.py --title 1822PNW --jobs 8 --both-once
(cd engine-rs && cargo test --release --no-default-features generator_matches_reference)
(cd engine-rs && G1822_DIFF_TITLES=1822PNW G1822_DIFF_SEEDS=3 cargo test --release --no-default-features g1822_diff_long -- --ignored --nocapture)
CUDA_VISIBLE_DEVICES="" uv run python -P scripts/g1822_tile_instance_check.py --title 1822PNW --jobs 8 [--ruby]
# per-commit gates: see docs/g1867_remaining_work.md (cargo test, pytest,
# parity_runner --random 0:100, tests/g1867_corpus_audit.py --limit 300).
```
