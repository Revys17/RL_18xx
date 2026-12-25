# The site on engine-rs: 1871 (package A, the engine site layer)

*Today (2026-12-25; dates Pacific): merged into master (4b1f81f, 2026-12-01; §14's rules sync 5655310, 2026-12-17), on
production since 2026-12-01, with bots since 2026-12-25 (3-4 players, no `pdf_*` rule; `docs/advisor_and_bots.md`).
The status below is of the day it was written.*

Status: **package A built, 2026-12-01; the verification's findings fixed (§13); the rules synced to upstream 389f41a, 2026-12-17 (§14)** (branch `site/engine-rs-1871`, RL_18xx worktree `.claude/worktrees/site-engine-1871`,
from `site/site-polish-1` 05fd367 -- production's engine pin at the time -- with `port/g1871` 83549d3 merged; nothing pushed, nothing
merged into master). "The Old Prince 1871" joins 1830, 1867, 1822, 1822CA, 1817 and 1846 on the site's Rust engine:
**3-4 players, people only** (no bot seat; `BOT_TITLES` unchanged), the twelve printed-rules switches as optional
rules. The engine follows the newest upstream rules (tobymao 0721e11), not the site's Ruby fork. This is the record of
what was built: the commits, every edit outside `src/site` function by function, the API for packages B (server) and C
(client), the Union Bank's representation, the Vernon River Bridge's consent, the verification, the RESTRICTED-vs-menu
comparison, the router's timings, Ruby's check, and the gaps.

Read with: `docs/RUST_PORT_1817_1871_1846.md` (§2 1871's rules surface, §5.2-§5.4 the site layer's needs, §13 the port
log; §13.48 the final record with the PDF-against-code table), `docs/SITE_ENGINE_RS_1846.md` and `_1817.md` (the
templates; their verification findings were kept in mind: one branch, the acting lists, the lobby's range and rules
from engine-rs, Ruby's words, the title pack's notes). Scratch: `$A=/tmp/claude-1000/-home-revys-workspace/252285c2-5545-52b0-bcda-165a3e4e9ceb/scratchpad/site1871/a`
(`$A/../bin` the scripts, `$A/../merge` and `$A/../final` the gates). Every build, test and sweep ran under
`taskset -c 24-31,56-63 nice -n 19`, no GPU (`CUDA_VISIBLE_DEVICES=`).

---

## 0. In one page

| Question | Answer |
|---|---|
| What the site plays | `The Old Prince 1871` (Ruby `G1871`, the site's `games.title`), **3-4 players** (Ruby's PLAYER_RANGE). Optional rules: the engine's twelve printed-rules switches (`pdf_<x>` / `code_<x>`; upstream's meta has none of its own). The lobby offers each as the reading that is **not** the default (today every default is the code's, so the lobby offers the twelve `pdf_<x>`, named and described: `rule_options`, §4.1); flipping a default is its one line in `src/g1871/rules.rs` `PDF_RULES`, and the lobby's list and default words follow it with no other edit. `unsupported:` for 2 or 5+ players, an unknown rule, a switch named both ways. Ruby's seed (`settings.seed`, else the id's digits): the company shuffle (Mainline, Shortline, the Union Bank's share) and the piles. |
| Own companies only | Menus = the generator's own-only moves (Ruby's set, `RULES`, less the cross-player ones: a train from a corporation another player acts for, the Hunslet from another player; exactly the generator's RESTRICTED filter), **no fallback** to Ruby's set (`deadEnd`, `othersLeftOut`, as 1822 / 1817 / 1846). The Union Bank's purchases are its owner's only (both sets). `act` / `check` take Ruby's set, so an Opal page posting a cross-player move is accepted, as Ruby accepts it. |
| The Union Bank | Ruby's `Player.new(-1, 'Union Bank')`: never a player of the snapshot, the order, `activePlayers` or the result; `g1871.unionBank`, a pseudo-seat of its owner (cash, value, shares, the companies it presides, its once-a-round purchase); a corporation it presides has `president: -1` and `actingPlayer` its owner. At that corporation's turn Ruby's `active_players` names the owner (Base's `acting_for_player`, which G1871 maps from the UB to its owner; corrected by package B, §12: package A had it empty), and so do the site, the key and the bot view's `acting`; the bot view's `entity.player` is Ruby's -1. §5. |
| The Vernon River Bridge (N18) | As upstream's site: a lay on N18 while VR is open and another player owns it carries a `consent` fact; the page asks the laying player to confirm they have the owner's permission and posts the log first ("• confirmed receiving consent from X", upstream's words and shape), then the lay. With `pdf_vr_owner_only` only VR's owner's companies may lay there (the engine offers nothing else). §6. |
| Ruby's dead ends | The engine's printed rules (port §13.48's three): never a crash; the site's words are the engine's. |
| Runs | The router's only (H trains by hex edges, + trains with free towns), stored in a form Ruby rebuilds, with Ruby's `revenue_str` (Game::Base's: the stops' hexes joined by "-"). |
| Programs | BuySellParSplitShares' Programmer: `program_share_pass`, `program_buy_shares` (G1871: always from the market), Ruby's reasons word for word; a split in the players' history ("Unknown action split disabling for safety"). |
| Verification | 2 / 2 fixtures to their results; **menus = RESTRICTED at 1,023 / 1,023 fixture positions and at all 519,014 positions of the scrape's 911 whole games** (0 fallback, 111,405 cross-player positions named exactly, 3,051 Union Bank turns, 2,908 consent positions; the other 6 records stop at the 6 actions upstream Ruby refuses too, port §13.48); recorded moves through the authority with Ruby's auto actions; generated games through the site layer (0 refused, all replay to their keys); title pack = StaticInfo 20 / 20. §8. |
| Router | Native: mean 1.1 ms over the 20 largest scrape games' 1,648 runs, worst 236 ms; wasm p99 31 ms, max 425 ms. §8.5. |
| Edits outside `src/site` | E1 the merge's `rules_titles` doc comment (one body, unchanged); E2 site tooling (`bin/site_replay.rs`); test data. **No rules change in `src/g1871`**, no engine edit. §2. |
| Neutrality | 1830, 1867, 1822 pins, the three 1817, three 1846 and four 1871 pins, G1's check: unchanged; the gate passed at the merge and at the head (§9). |
| Ruby's check (for B) | **Recommendation: sync rl18xx-next's `g_1871` to upstream 0721e11** -- 3 files (`game.rb`, `round/stock.rb`, `step/buy_sell_par_split_shares.rb`; 40 diff lines: aa398538 and 8fedbd60), no shared file, no other title; rebuild `g_1871.js`. MRI needs the arity shim for H-train runs. §7. |

---

## 1. Commits

| Commit | What |
|---|---|
| 4f3dbdb | merge `port/g1871` (83549d3) into `site/engine-rs-1871`; the one conflict, `title/mod.rs` `rules_titles`' doc comment: one body `[G1817, G1846, G1871]` (**E1**) |
| 8b1e0fa | test data: the site's 1871 fixtures (`engine-rs/site/fixtures/g1871/`, rl18xx-next `public/fixtures/1871`, unchanged) |
| 8558e52 | the 1871 site layer, first cut (`src/site/g1871/*`), the shared entry points' dispatch, `json.rs`' three action types |
| ad1924e | **E2** site tooling (`bin/site_replay.rs`): `--restricted-check --title 1871`, `--generate-1871`, `--router-times` for 1871 |
| 78b0eb7 | test data: three generated games (`engine-rs/site/fixtures/g1871_gen/`: consent, Union Bank turns, a Union Bank emergency sale, all twelve switches; no user data) |
| cf7dfd7 | tests: generated games, the acting lists, the Vernon River Bridge's consent and `pdf_vr_owner_only` |
| 3a8967b | StaticInfo's `bankStart` (Ruby's bank at the start) and the trains' `num` / `unlimited`: the title pack against StaticInfo 20 / 20 |
| e70ccb8 | the split's par preview per holder (parent before / after, branch after, words) |
| 98d756d | the version test's titles include The Old Prince 1871 (the code head) |
| (this) | this record |

## 2. Every edit outside `src/site`, function by function (for the training session)

| # | Commit | File | Function(s) | Edit |
|---|---|---|---|---|
| E1 | 4f3dbdb (the merge) | `engine-rs/src/title/mod.rs` | `rules_titles` (doc comment only) | the merge's one conflict was the doc comment above `rules_titles`; the body is both sides' `[&g1817::G1817, &g1846::G1846, &g1871::G1871]` (port/g1871's own body), the comment now naming the three site docs. `all_titles`, `is_registered`, `resolve` unchanged |
| E2 | ad1924e | `engine-rs/src/bin/site_replay.rs` (the `site` feature's own binary, site tooling) | `main` | flags `--restricted-check --title 1871`, `--generate-1871 N [--steady] [--rules-policy] [--players n]`; `--router-times` takes 1871 games; the usage comment |
| (data) | 8b1e0fa, 78b0eb7 | `engine-rs/site/fixtures/g1871/*.json` + README, `engine-rs/site/fixtures/g1871_gen/*.json` + README | | test data read only by `src/site/g1871/tests.rs` (no user data: the fixtures' players are "Player n", the generated games are engine-rs's own) |

No `site_rules` branch, no record hook in `src/g1871`, **no rules fix** (none was found: every fixture and every whole
scrape game replays through the site layer as the port left it; the generated games found no refusal). Nothing touches
policy layouts, `mcts*.rs`, the encoder, `action_index.rs`, `src/rl`, `src/neutrality.rs`, `src/g1817/**`,
`src/g1846/**`, `src/g1871/**`, `map.rs`, Python or Ruby. `git diff 83549d3 HEAD -- engine-rs/src ':!engine-rs/src/site'
':!engine-rs/src/bin'` is site-polish-1's own side of the merge (1846's E2 / E4 in `g1846/legal.rs`, already reviewed in
`SITE_ENGINE_RS_1846.md` §2) and E1's comment: exactly `git diff 84866b8 05fd367` there plus the comment. Inside `src/site` but
shared with the other titles: the dispatch arms (`mod.rs` `TITLES`, `game.rs`, `view.rs`, `menu.rs`, `shadow.rs`,
`authority.rs`, `details.rs`, `programs.rs`, `cli.rs`), `json.rs`' three new action types (`offer`, `split`,
`purchase_train`: unknown types before), `authority.rs`' 1871 arms (`entity_player`: a company's acting player and the
Union Bank's -1 acted by its owner; `ruby_shape`: the `user` kept where Ruby's `entity.player` is the Union Bank),
`programs.rs`' 1871 arms (`stock_turn`, the split in the players' history, `owner`, `percent_of`, `sale_timing`,
`shenanigan`'s bigger certificate, the new `should_stop_1871`), `cli.rs` `version` (`ruleOptions`, `playerRanges`: new
keys); 1830, 1867, 1822, 1822CA, 1817 and 1846 keep their paths (every earlier site test passes unchanged).

## 3. What the site layer does (`src/site/g1871/*`)

| Module | |
|---|---|
| `mod.rs` | title, 3-4 players, the rules (`rules`, `RULE_WORDS`, `rule_options`, `table_problem`); the active step and entity, Ruby's step and round names ("Auction Round" ISR, "Stock Round", "Operating Round"); `acting_for` (Ruby's `acting_for_entity`: the Union Bank's owner for the UB and a company it presides), `active_players` (Ruby's: the UB rejected), `menu_players`, `site_acting` (§5), `ruby_player_is_ub`; `pending_of` (the action's `purchase_for` / `borrow_from` / entity type / par cell id / percent for the engine, as the PyO3 entry reads them); members, the end reason, the runs' prices, the bot view |
| `apply.rs` | one engine action and the records around it: operating history (each operator's dividend; `Dividend#skip!`'s withhold of nothing, also for operators whose whole turn passed inside a move), players' values at each finished round ("ISR", "SR", "OR"), the programs a new round drops, the turn in progress, the companies' and holders' order, the Programmer's history, last runs and lays, the log |
| `act.rs` | the authority's check on Ruby's set, compared on what decides a move (the Union Bank's `purchase_for` / `borrow_from`, a par's cell, the split's choice; a ranged move by its range: bids, other corporations' trains, the Hunslet's sale, the split's money); `cross_player` (the own-only rule); `checked_run` (the router's run), `router_action`, `router_run` |
| `autos.rs` | the Programmer (`stock_programs`; G1871's from-the-market buy) |
| `menu.rs` | RawMenu (§4.3); `tile_options` (with the consent), `dear_tile_options`, `auto_route`, `legal_actions` |
| `view.rs` | the Snapshot + `g1871`; StaticInfo; round info, Ruby's step and pass descriptions (the split's "Splitting X - Choosing Par"); details (last run, tiles, liquidity, the Auto tab) |
| `key.rs` | the shadow key: v2 + 1871's fields (§4.5) |
| `log.rs` | Ruby's templates for the main beats (§10 gap 2) |
| `generate.rs`, `check.rs` | generated games (own-only menus or Ruby's set, steady picks, the consent posted first); the RESTRICTED-vs-menu check |
| `tests.rs` | 9 tests: fixtures to their results; the site's player range and rules; menus = RESTRICTED at every fixture position; every recorded move through the authority (Ruby's auto actions); the Union Bank never a player; the key, views and CLI; generated games replay and their menus = RESTRICTED; the acting lists; the Vernon River Bridge |

## 4. API additions (for B and C)

### 4.1 Version and the lobby

`titles` += `"The Old Prince 1871"`; api 3 and key 2 unchanged; WasmGame's methods unchanged. New keys in `version()`
(`site_engine version`, `WasmGame.version()`):
- **`ruleOptions`** `{"The Old Prince 1871": [{sym, short_name, desc, default, defaultName, reading, switch}]}`: the
  lobby's optional rules, one per switch: `sym` the rule a table may name (`pdf_<x>` while the code's reading is the
  default, else `code_<x>`), `short_name` the offered reading's own name ("Printed rules: King's Mail pays $60"; a
  flipped default offers "18xx.games: King's Mail pays $80"), `desc` its one line (the printed rules' section, or "as
  18xx.games plays it"), `default` / `defaultName` the default reading's words and name, `reading` "pdf" / "code".
  `RULE_WORDS` names and words both readings of every switch (§13: before, a flip offered `code_<x>` under the printed
  reading's name).
  Ruby's meta has no 1871 rules, so B's lobby reads these from engine-rs (rl18xx-next `lib/titles.rb`'s site rule list
  for 1871 = these `sym`s).
- **`playerRanges`** `{"The Old Prince 1871": [3, 4]}`.
`SiteGame::load` refuses `unsupported:` 2 or 5+ players ("5 players"), an unknown rule ("optional rule X"), a switch named
both ways ("pdf_x and code_x both named").

| Switch (`pdf_<x>`) | Short name |
|---|---|
| `km_revenue` | King's Mail pays $60 |
| `bid_multiple_of_5` | Bids in multiples of $5 |
| `forced_buy_ties_from_auctioneer` | Forced buy: ties from the auctioneer |
| `first_sr_ties_from_last_auctioneer` | First stock round: ties from the last auctioneer |
| `unlimited_pool` | No limit to the bank pool |
| `no_presidents_certificate_sale` | President's certificate never sold |
| `presidency_ties_in_turn_order` | Presidency ties in turn order |
| `vr_owner_only` | Vernon River Bridge: owner only |
| `ub_emr_order` | Union Bank pays first in a forced train buy |
| `emr_treasury_first` | Forced train buy: the treasury first |
| `starting_cash` | 4 players start with $460 |
| `private_values` | Printed private values |

### 4.2 Snapshot

- `players[]`: the real players only (Ruby's `@players` less the UB), with `pile` (the auction's unsold companies:
  public in Ruby too, logged at the setup) and `ownsUnionBank`; `president` the corporations they preside themselves.
- `corps[]`: Ruby's `@corporations` (the Mainline, the Shortline, the five other town companies, the PEIR, the six
  branches), each with `name` (`full_name`: " ML" / " SL"), `type` major / branch / peir, `president` (a player's id,
  **-1 the Union Bank**, null), `actingPlayer` (who acts for it), `ipoPct` (the treasury's buyable percent: G1871's
  `ipo_name` "Treasury"), `reservedPct` (the Shortline's three exchange shares), `poolPct`, `unionBankPct`,
  `capitalization` (full / incremental after a split / none for branches), `floatPercent` (the Mainline's 50),
  `everOperated`, `home`, `trains[].ran`.
- `companies[]`: Ruby's `@companies` (the P companies appended), with `value` (the UB company's is the UB's worth after
  a round's end, as Ruby's `player_value` sets it) and `revenue`. `hexes[h].blk`: the open blockers (VR on N18).
  `bids` the item up's bids in the auction.
- **`g1871`**: `unionBank {id -1, name, owner, ownerName, cash, value, certs, certCount, president [syms], numCerts,
  boughtThisRound, company}`, `peir {owner, actingPlayer, sharePercent, shares [{id, percent, owner}], cash, closed,
  kingsMail, companies [{sym, corp, owner, closed, value}], boughtTrainThisOR, words}`, `tranches {rows, current,
  available, words}`, `branches [{sym, name, started}]`, `split {state, corp, branch, player, description} | null`,
  `reserved {corp, shares, words}`, `hunslet {sym, owner, closed, value, revenue}`, `piles {player: [syms]}`, `auction
  {auctioning, auctioneer, bidders, receiver, highBid, minBid, companiesLeft} | null`, `parPrices [{price, row, column,
  type, id}]` (the par cells left), `mainline`, `shortline`, `randomCorporation`, `certLimit`, `operatingRounds`,
  `sellLimit` 30, `sellLeft {sym: percent}` (the turn's), `options {switch: on}`, `gameEndTrigger`.

### 4.3 RawMenu

Every move also in `moves: [{type, action, range | null}]`; `step` Ruby's class; `deadEnd` when the player has no
own-only move; `othersLeftOut [{kind train / company, sym, from?, owner, ownerName}]`; `pass {action, consequence?}`;
`actor.for` when the Union Bank presides the acting corporation. 1871's facts, decision by decision (port §5.2):

| Decision | Fact |
|---|---|
| Offer an item from your pile | **`offer {pile [{sym, name, value, revenue, minBid, action}], bidders [2 players with cash], receiver, receiverIsYou, words}`** |
| Bid / pass (two bidders, the first pass after a bid wins; the forced buy) | **`auction {company, auctioneer, bidders, receiver, highBid, minBid, maxBid, step (1, or 5 under pdf_bid_multiple_of_5), multipleOf5, bid {action, range}, passWins, forcedBuy {who, name, price, receiver, byReceiver, now, words} (on a copy: this pass and the other bidder's; the richest player when the receiver can't pay), words}`**; `pass.consequence {kind wins / forced / next, ...}` |
| Buy (market, treasury), sell (30% a turn, blocks), pass | `buy [{corp, kind market / Treasury, percent, price, floats, floatWords, presidentsCert, becomesPresident, forUnionBank, unionBankPays, youLend, words, action}]`, `sell [{corp, percent, price, sale {priceFrom, priceTo, left, cellFrom, cellTo, pres {kind none / keep / pass}}, sellLeftAfter, unionBank, action}]`, `turn {bought, sold, mustSell, certs, certLimit, didBuy, sellLimit 30, sellLeft {sym: percent}, sellWords}` |
| Par into a tranche slot (column-1 prices, from the market) | `par [{corp, name, cash, floatPercent, presPercent, home, fromMarket, peirCompany, words, prices [{price, cost, cell, forUnionBank, unionBankPays, youLend, words, action}]}]` + **`tranches {rows, current, available, words}`** |
| The Union Bank (once per stock round; pooled cash; its owner's) | **`unionBank {cash, owner, shares, boughtThisRound, value, moves (the UB's buys and pars now), words}`** (its owner's menu only); each UB buy / par is in `buy` / `par` with `forUnionBank` and the money split |
| Exchanges MC / VR / SB (a reserved Shortline share), IB (a market share) | **`exchanges [{company, name, corp, share, percent, from reserved / market, action, words}]`** (also during a split: Ruby's non-blocking Exchange step) |
| The split: start; branch; tokens (done); par; trains (done); money; Hunslet | **`split {start [{corp, name, presidentPercent, tokensPlaced, byUnionBank, branches, action, words}], state {state branch / tokens / par / trains / money / hunslet, corp, name, branch, branchName, description, options [{choice, label, hex?, exchange?, action}], amount {min, max, action, range, words} (money), words, parentCash, parentTrains}}`**; each par option's `exchange {holders [{holder, name, parentBefore, parentAfter, branchAfter, words}], parentTreasury, parentCapitalization, branchCash, branchPresident}` (on a copy: the share exchange it makes). The engine's hidden auto-choices (one token, one par price) are made inside the step |
| Track (one lay or upgrade + a second yellow $20; terrain), SBC's '9', VR's N18 | `tileHexes`, `layCost {lay, words}`, `tileDear` / `dearTileOptions` (lays the treasury can't pay, as 1822 / 1846), **`sbc {tile 9, company, words}`** when a '9' lay is offered, **`consent [{hex, company, companyName, from {id, name}, log, words}]`** (§6); `tileOptions(hex)` each with `cost` and `consent` |
| Stations | `tokens [{hex, city, cities, price, action}]` |
| Runs (H by hex edges, + with free towns) | `routes {pending, routerOnly: true, trains [{id, name, words}], words}`; `autoRoute()` |
| Dividends (the PEIR's half pay; the 400 bonus) | `dividend [{kind payout / half / withhold, action, preview {revenue, toTreasury, players [{id, amount}], unionBank, priceFrom, priceTo, bonus {perShare 40, words} | null, words}}]` |
| Trains (the depot's next; own companies' only; the PEIR one an OR); the emergency issue first | `trains [{train, name, price, short, mayContribute, presCash, words, action}]`, `trainBuy {corp, cash, mustBuy, presidentMayContribute, president, unionBankPresides, unionBankCash, others [own corporations' trains, ranged, with `faceValue`], canIssue, peir {oneDepotTrainPerOR, boughtThisOR, neverMustBuy}, presidentSold, othersWords, words (also why it needn't buy)}`, **`issue [{corp, shares, percent, receives, priceFrom, priceTo, action, words}]`**, `sell` (the president's or the Union Bank's: `unionBank: true`, entity -1) + **`mustSell {kind train, forced: true, owed, corp, sell}` only where the company must buy a train** (the sales fund it), else **`freeSell {corp, cash, owed, cheapest, reason, fundsTrain: false, blocksOtherTrains, unionBankPresides, words}`** with each sale `fundsTrain: false`, `blocksOtherTrains`, `words` (Ruby offers such sales whenever the company can't pay the cheapest train, but only a company that must buy may take its president's money: §13) |
| The Hunslet's train, any time in the turn | **`hunslet {company HSE, name, corp, train {id, name, price}, action, words}`** |
| The Hunslet into a company ($1-200, the president's own) | `buyCompany {corp, cash, offers [{sym, name, value, min, max, action, range, words}], blocking, window}` |
| Discard | `discard [{corp, train, name, own, action}]` |
| Bankrupt | `bankrupt {action, player, cash, endsGame, words}` (the move on a copy) |
| Programs | `programs` (the stock round: buy shares, share pass); the Auto tab: `programInfo` with `fromMarketOnly: true`, `ipoName` "Treasury" |

### 4.4 StaticInfo

`layout` "flat"; `corporations` in Ruby's order with `name` (full name), `type`, `capitalization`, `floatPercent`,
`shares`; `companies` (with `peir`, `minPrice`, `maxPrice`, and `comesWith` from Ruby's `shares` abilities as the seed
drew the Mainline and the Shortline: RA and RF a Mainline 10%, ML its president's certificate, SL the Shortline's;
§13); **`market`** the 2-D grid with Ruby's cell types (`par`,
`par_1`, `par_2`, `par_3`, `pays_bonus`) and **`marketZones`** (each type's words and the movement: right on payout, up
at a row's end, left on withhold, down at column 0, down a row a sale, up when sold out; the PEIR's half pay doesn't
move), `marketType` "2d"; `trainTypes` with `num`, `unlimited` (the D), `words`; `phases`; `bankStart` (Ruby's: the
unlimited bank pays the starting cash and the PEIR's $200), `bankUnlimited: true`, `startingCash` (the title's) and
`startingCashNow` (under `pdf_starting_cash` $460 at 4 players), `certLimit`, `ruleOptions`, `marketShareLimit` (null
under `pdf_unlimited_pool`), `turnSellLimit` 30, `mainline`, `shortline`, `unionBank {id -1, name, company}`.

### 4.5 The shadow key: 1871's fields

v2's fields (`corps` = `@game.corporations` not closed; `president` a player's id, -1 the Union Bank, null; `acting`
Ruby's `active_players_id`, empty where the UB presides) plus: `corps[sym].certs` ([id, percent, holder] by index; holder
`p<id>`, `ub`, `c<sym>`, `market`, `deleted` for a PEIR share Ruby deleted), `reserved`, `operated`, `ipoed`,
`capitalization`, `name`; `union_bank {owner, cash, shares, value}`; `peir {owner, share_percent, shares [[id,
holder]]}`; `tranches {rows, current}`; `split [state, corp, branch]` while a split runs; `piles`; `auction
{auctioning, auctioneer, player1, player2, receiver, bids}` (the auction round); `stock {bank_bought, last_to_act,
pass_order, sold {sym: percent} (the turn's sell left is 30 - it), players_sold}` (the stock round); `operating {order,
bought_trains, last_sale}` (the operating round); `hunslet`; `reservations`; `par_prices`; `cert_limit`; `bankrupt`.
The Ruby expression of each is in `key.rs`'s module doc; each is a field RL_18xx `scripts/ruby_dump.rb`'s 1871 branch
already dumps (the port compared them action by action), so B's `lib/engine_shadow.rb` side is a port of that branch.

### 4.6 site_engine and site_replay

`site_engine` `state`, `keys`, `act`, `move`, `start`, `view` for 1871 (no new command). `site_replay --generate-1871 N
[--steady] [--rules-policy] [--players n] [--seed s] [--moves m] --out dir`, `--restricted-check --title 1871 <files>`,
`--router-times [--at ids] <files>`, `--authority <files>` (shared).

### 4.7 Package and the title pack

- Package: `$A/pkg/<commit>/` (`pkg/engine_rs.js`, `pkg/engine_rs_bg.wasm`, `pkg/engine_rs.d.ts`, `pkg/BUILD.json`,
  `bin/site_engine`); `$A/pkg/current` -> the final one (§9). `version()` titles: 1830, 1867, 1822, 1822CA, 1817, 1846,
  The Old Prince 1871.
- Title pack: **`$A/pack/title-1871.json`** (living-board's `scripts/rust/titlepack.cjs --title "The Old Prince 1871"`
  against :9301's Opal bundles, GETs only, **run from scratch copies `$A/../bin/titlepack_1871.cjs` and
  `$A/../bin/opal_1871.cjs`** with one change: `FS_NAMES` gains `'The Old Prince 1871': 'g_1871'` (the title's bundle
  is `g_1871`, not one derived from its full name) and the copies' paths. **C**: the same `FS_NAMES` entry belongs in
  `test/rust/opal.cjs`; the pack's file name is C's to choose (the title has spaces). 458 tile specs, 1 variant (3
  players: the companies without the Ice Boats, the cert limit), the P companies the seed deals (P2, P6) in
  `extraCompanies`; 179,186 bytes raw, 8,757 brotli. Opal has no optional rules for 1871: the switches change values
  only the engine gives (StaticInfo `startingCashNow`, the companies' `value`). The pack check against StaticInfo
  (`$A/../bin/pack_check_1871.cjs`: cert limit, bank start, currency, layout, corporations, companies, market, trains,
  phases, hexes; 3 and 4 players, seed 1): **20 / 20**.

## 5. The Union Bank (the design, for B and C)

- **The engine** holds it as Ruby does: `Ent::UnionBank`, holder `player:-1`, its own cash (`G1871State::ub_cash`), out
  of `BaseGame::players`. Its purchases are a player's `buy_shares` / `par` with `purchase_for: -1` and `borrow_from:
  <the owner>` (`purchase_for_type` / `borrow_from_type` "player"), once a stock round, its owner's only (the
  generator's both sets); the UB pays first and the owner lends the rest (`unionBankPays` / `youLend` on each fact).
  Its emergency sales (a forced train buy of a company it presides) are `sell_shares` with **entity -1**, posted by its
  owner: `authority::entity_player` maps -1 to the owner (Ruby's `acting_for_player`), so the owner is the valid actor;
  `ruby_shape` keeps the action's `user` (Ruby's `from_h` compares it with `entity.player.id`, -1).
- **Seats and turns**: never in `players[]`, the order, `activePlayers`, the result or the bot view's `acting`
  (checked at every scrape position: `unionBankLeaks` 0). At the turn of a corporation it presides Ruby's
  `active_players` is **its owner**: Base#active_players maps each active entity's player through
  `acting_for_player`, which G1871 maps from the UB to the UB company's owner, before G1871#active_players rejects the
  UB itself. The site's `acting` (`authority::state`), the snapshot's `activePlayers`, the key's `acting` and the bot
  view's `acting` are that list (`g1871::active_players`; `site_acting` is None in 1871), and the owner has the menu.
  The bot view's `entity.player` is Ruby's `entity.player&.id`: -1 for a corporation the UB presides
  (`ruby_player_site`). (Package A had Ruby's list empty there and the bot view's player the owner; rl18xx-next's Ruby
  side of the key and its bot-view comparison found both: package B's `6d61bfb`, §12.) Test:
  `the_acting_list_is_the_menus_and_rubys` (every fixture and generated position: the key's acting = the state's = the
  menus' players; at the UB's turns [owner], and the bot view's player -1).
- **Shown**: `g1871.unionBank` (owner, cash, value, shares, certificates, the companies it presides, its purchase this
  round), `corps[].president -1` / `actingPlayer`, `corps[].unionBankPct`, the dividend previews' `unionBank` amount,
  the menu's `actor.for` ("The Union Bank presides X: you act for it as the Union Bank's owner"). **C**: a pseudo-seat
  drawn beside its owner's seat (not a seat of its own), in the share table as a row, never in the turn order; its
  colour distinct from the corporations' (§10 gap 6).

## 6. The Vernon River Bridge's consent (the design)

- **What upstream does** (the port's §13.3 row 6): Ruby's engine never blocks N18 (`blocks_hexes_consent` is not a
  `blocks_hexes` the tracker checks); upstream's site asks the laying player to confirm that VR's owner consents and
  posts a `log` "• confirmed receiving consent from X" before the lay (189 such confirmations in 121 scrape games, VR's
  and cross-player train buys'). The record: `{type: "log", entity: <the laying company's president: a player's id, -1
  when the UB presides>, entity_type: "player", message: "• confirmed receiving consent from <VR owner's name>"}`.
- **The site (the code's reading, the default)**: the engine offers the lay; the menu's `consent` fact names the hex,
  the company, the owner and the exact `log` action to post first; `tileOptions(N18)` carries it on every option. The
  page confirms (honour system: the PDF's "with the permission of the owner"), posts the log (a free action: the
  authority stores it as the site stores chat logs), then the lay. Nothing refuses a lay posted without the log (Ruby
  doesn't either: the confirmation is the page's). No fact when the laying company's player owns VR or VR is closed.
- **`pdf_vr_owner_only`**: the engine offers N18 lays only to VR's owner's companies (`g1871_hex_blocked`); no consent
  fact; another player's lay is refused by the engine's own words.
- **Not built** (by decision): a real consent request the owner answers (a new action and a waiting step).
- Checked: 2,908 scrape positions and 5 generated games carry the fact; the test posts the log then the lay at every
  such generated position (both taken) and finds no other player's N18 lay under `pdf_vr_owner_only`.

## 7. Ruby's check (for B): the fork against upstream, and the decision

- **The difference** (re-checked today): rl18xx-next's `lib/engine/game/g_1871` against tobymao 0721e11 (`$P71/foundation/
  tobymao`): **3 files, 40 diff lines**, exactly upstream's aa398538 (the UB's owner may split a UB-presided company)
  and 8fedbd60 (a par with the UB's help counts in `can_ipo_any?`). `tranches.rb`, the data files, the auction, the
  exchange, the split step, `buy_train`, `hunslet_purchase_train`, `dividend` are identical. The shared files that differ
  change no 1871 rule (port §13.2).
- **Recommendation: sync** -- copy those three files from upstream into rl18xx-next (no shared file, no other title
  touched: `g_1871` is only 1871's), rebuild the Opal bundle `g_1871.js`, and run the fork's 1871 fixtures. Then Ruby's
  check and Opal match the reference the engine follows; without it every game where the UB's owner splits a
  UB-presided company or pars only with the UB's help would be a Ruby refusal of a legal move. The 4 scrape records
  played before those commits stop at the same actions under the synced Ruby as under the engine (port §13.48: classed
  as upstream rules changes made after the game) -- they are history, not site games.
- **MRI's arity bug**: `hex_route_distance` calls `hex_edge_cost(conn, route.train)` with two arguments; MRI raises on
  28 of 67 fixture runs (Opal ignores it). Ruby's check needs RL_18xx `scripts/ruby_shims.rb`'s G1871 prepend
  (`hex_edge_cost(conn, _train = nil)` -> `super(conn)`), as the port's rig loads it; or it compares 1871's runs without
  Ruby's pricing, as 1822CA's check does.
- **The printed-rules switches**: Ruby has no 1871 options. A game naming a `pdf_<x>` can't be checked by Ruby (it
  would replay under the code's reading): B should class such games apart (e.g. `rust_only_rules`) or skip Ruby's check
  for them. With every default the code's, a game naming none is checkable as it is.
- **Refused classes** (as 1817's R10, 1846's): a run other than the router's ("Only the best run can be posted for X in
  this title on this site (the auto-router's, $N)").

## 8. Verification

The site fixtures are rl18xx-next `public/fixtures/1871` (2 games: 4p bankrupt, 3p final phase; each with a split,
exchanges and Union Bank purchases); the scrape `human_games/scrape_2026_10/The_Old_Prince_1871` (917 games, read in
place, read only); generated games under `$A/gen_v*`.

### 8.1 Replay, the package

| Check | Result |
|---|---|
| The 2 fixtures through the site layer (`fixtures_replay_to_their_results`) | **2 / 2 to the end, results and end reasons equal** |
| The scrape through the site layer (inside the RESTRICTED check, §8.2) | **911 / 917 to their end**; the 6 others stop at the action the port's §13.48 classes (229769 @230, 233107 @439, 235530 @500, 253807 @259, 257603 @177, 257638 @195: upstream rules changes made after the games) |
| The wasm package against native (`scripts/site_engine/pkg_smoke.cjs --native`, the final package `98d756df9ad9`) | **5 / 5** (the 2 fixtures and the 3 generated games): replayed in the wasm, key = `site_engine state`'s; `version()` with `ruleOptions` and `playerRanges` |
| Title pack vs StaticInfo | **20 / 20** (§4.7) |

### 8.2 The RESTRICTED-vs-menu comparison (the binding check)

`g1871::check` / `site_replay --restricted-check --title 1871`: at every position, the acting players' menus against
`g1871_legal_moves_with(RESTRICTED)` in both directions (a position where the engine's RESTRICTED set falls back to
Ruby's counted apart); every fact's action is a move and every move has a fact; Ruby's set beyond the own-only one =
the menu's `othersLeftOut`; the Union Bank in no snapshot's players, order or acting.

| Set | Positions | Menu = RESTRICTED | Fallback | Moves | Menu-only / engine-only | Facts outside moves / moves without a fact | Cross-player named | UB turns | Consent | deadEnd | UB leaks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixtures (2) | 1,023 | **1,023** | 0 | 9,409 | 0 / 0 | 0 / 0 | 211 / 211 | 0 | 7 | 0 | 0 |
| Generated (3, test data) | 2,426 | **2,426** | 0 | 17,094 | 0 / 0 | 0 / 0 | 574 / 574 | 106 | 11 | 0 | 0 |
| **The whole scrape** (911 whole games + the 6 to their stop; v1 = ad1924e, 4 processes) | **519,014** | **519,014** | 0 | 5,409,943 | **0 / 0** | **0 / 0** | 111,405 / 111,405 | 3,051 | 2,908 | 0 | 0 |

The scrape's moves by type (own-only menus): lay_tile 3,221,194, sell_shares 731,204, pass 369,407, buy_shares 358,713,
par 183,081, buy_train 161,791, dividend 121,927, place_token 79,258, run_routes 58,027, bid 38,239, offer 35,213,
choose 21,309, split 19,008, buy_company 7,717, purchase_train 3,513, bankrupt 191, discard_train 151.

### 8.3 Recorded moves through the authority

`site_replay --authority` (each kept move decided at its position as `site_engine move` decides it, Rust's auto actions
against the recorded ones):

| Set | Moves | Accepted | Refused | Auto-action groups equal | Runs stored as recorded |
|---|---|---|---|---|---|
| Fixtures (2; `every_recorded_move_...`) | 1,023 | 1,005 | **18 runs** other than the router's (equal-revenue alternatives and lower runs), nothing else | 52 / 53: the one other is a program's reason naming the player by the name stored when the game was played (the fixture's players renamed since: "Vivijar" / "Player 3") | 86 / 86 |
| Scrape, the 20 games with the most auto actions (v1) | 9,974 | 9,713 | **261 runs** other than the router's, nothing else | **859 / 861**: the 2 others the renamed-player class ("Beancrump (slower through the weekend, sorry)" stored, "Beancrump" now) | 843 / 901: the 58 others the same stops over other track or the other way round, stored in the router's form (as 1846's) |
| Scrape, the next 20 such games (v2 = e70ccb8) | 12,844 | 12,495 | **349 runs**, nothing else | **1,067 / 1,068**: the other the renamed-player class ("Milu" / "Milu42") | 1,072 / 1,115 |
| Scrape, 40 random games (seed 1871; v2) | 23,636 | 22,993 | **643 runs**, nothing else (254929's 63: the check lists 60, its 105 kept runs = 42 accepted + 63) | **1,174 / 1,174** | 1,998 / 2,065 |
| **The 80 games together** | **46,454** | **45,201** | **1,253 runs** (the router's only, §10 1), nothing else | **3,100 / 3,103** (the 3: players renamed since) | 3,913 / 4,081 |

### 8.4 Generated games through the site layer

`site_replay --generate-1871 --steady` (3 and 4 players and the three rule sets in turn: the code's readings, all
twelve switches, `pdf_emr_treasury_first`; moves from the site's menus, or `--rules-policy` from Ruby's set; posted by
`act`, the consent log first where the menu says; the written JSON replayed):

| Batch | Games | Moves | Cross-player accepted | Consents | Refused by `act` | Replays to the walk's key | Ends |
|---|---|---|---|---|---|---|---|
| v1 own-only (ad1924e) | 12 | 9,449 | 0 | 1 | **0** | **12 / 12** | the D's end 12 |
| v1 Ruby's set | 6 | 4,949 | 33 | 0 | **0** | **6 / 6** | the D's end 5, bankruptcy 1 |
| v2 own-only (e70ccb8) | 40 | 32,326 | 0 | 5 | **0** | **40 / 40** | the D's end 40 |
| v2 own-only, not steady | 12 | 3,263 | 0 | 0 | **0** | **12 / 12** | bankruptcy 12 (phases 6H-7) |
| v2 Ruby's set | 20 | 15,173 | 102 | 0 | **0** | **20 / 20** | the D's end 19, bankruptcy 1 |
| **All** | **90** | **65,160** | 135 | 6 | **0** | **90 / 90** | |

The v2 own-only and random games' moves by kind (52 games): pass 13,831, lay_tile 6,395, run_routes 6,528, dividend 6,502, buy_shares
2,402 (+ 259 for the UB), buy_train 2,329, bid 1,067, offer 732, sell_shares 625 (+ 31 by the UB, 30 issues), place_token
584, par 239 (+ 43 for the UB), choose 254, exchanges 212, buy_company 52, split 50, purchase_train 42, discard 19,
bankrupt 13, consent logs 5. No Ruby dead end, no leniency noted in any.

### 8.5 Speed

| Where | What | Time |
|---|---|---|
| Native (`site_replay --router-times`, load ~40) | the 20 largest scrape games' 1,648 run positions | router mean 1.08 ms, worst 236 ms (261284 @1035, MS: the router not provably exact, its budget ran out; the menu 226 ms, autoRoute after it 0.7 ms) |
| wasm (package cf7dfd7, wasm-opt -Oz) | menu + autoRoute at every run position | fixtures and the 3 generated games' 479: p50 2, p90 11, p99 28, max 53 ms; the 20 largest scrape games' 1,658: p50 1, p90 6, p99 31, max 425 ms (261284 @1035) |
| wasm | every acting player's menu at every position of 261284, 231967 and the 3-player fixture (2,874 menus) | p50 7, p90 48, p99 169 ms, max 1.12 s (261284 @1034: a Track step of a well-built map; the generator checks every lay on a copy) |
| `site_engine move` (load + replay + check + key) | 204 sampled moves of the 12 largest scrape games (load ~30) | p50 37, p95 72, max 125 ms |
| | 85 sampled moves of the fixtures and generated games | p50 33, p95 79, max 95 ms |

The browser runs the engine in its worker. **Move timeout**: the default `ENGINE_RS_MOVE_TIMEOUT` (5 s) is ample.

### 8.6 Sizes

| | raw | gzip -9 |
|---|---|---|
| `engine_rs_bg.wasm` (98d756d; 1846's 90f464c: 3,630,959 / 1,288,563) | 4,216,544 | 1,484,264 (+196 KB: the 1871 engine and its site layer) |
| `engine_rs.js` | 23,958 | 4,100 |
| `site_engine` | 14,263,776 | |
| title pack | 179,186 | (brotli 8,757) |

## 9. Neutrality and the gate

Every row under `taskset -c 24-31,56-63 nice -n 19`, no GPU; cargo links pyo3 against the worktree venv's Python
(`PYO3_PYTHON`, `LD_LIBRARY_PATH` its libdir); the script `$A/../gate.sh`.

| Gate | After the merge (4f3dbdb; `$A/../merge/gate`) | At the code head (`$A/../final/gate`, `gate2`) |
|---|---|---|
| `cargo test --release --no-default-features --features python` | **371 passed, 0 failed, 13 ignored** | **371 passed, 0 failed, 13 ignored** (e70ccb8; 98d756d changes one site test, not compiled in this feature) |
| `cargo test --release --no-default-features --features site` | **455 passed, 0 failed, 16 ignored** | **464 passed, 0 failed, 16 ignored** (98d756d: + the 9 1871 tests; e70ccb8's run had the version test's title list to update: 98d756d) |
| The pins, in both runs | **22 neutrality tests ok**: the 1830, 1867, 1822 pins and their determinism tests (`src/neutrality.rs`), the three 1817, three 1846 and four 1871 pins and their determinism tests; G1's `map::tests::the_flat_walk_equals_the_reference_on_generated_1867_games` ok | the same 22 ok, G1's check ok |
| `cargo check --release --target wasm32-unknown-unknown --no-default-features --features wasm` and `... wasm,site-titles` | clean | clean (the warnings are the merge's: `core.rs`, `g1822/operating.rs`, `site/log.rs`, `site/g1817/generate.rs`; none in `g1871` or `site/g1871`) |
| default `cargo check` | clean | clean (the same warnings) |
| `uv sync` + `pytest tests/ -q -x` in the worktree's own venv (`OMP_NUM_THREADS=4`) | **2,158 passed, 7 skipped, 2 deselected, 0 failed** (21:47) | **2,158 passed, 7 skipped, 2 deselected, 0 failed** (19:28; the wheel rebuilt at 98d756d) |
| `site/build-site.sh` | | the package **`98d756df9ad9`** (`$A/pkg/current`); `pkg_smoke.cjs --native` 5 / 5, key = native; the pack check 20 / 20 |

The pins never moved: the branch changes no file they read (§2), and `src/neutrality.rs`, `src/g1817/**`,
`src/g1846/**`, `src/g1871/**` are the merged branches' own.

## 10. Known gaps

1. **Runs: only the router's run.** Another run of the same revenue, or a lower one, is refused "Only the best run can
   be posted for X in this title on this site (the auto-router's, $N)" (fixtures 18 of 104 recorded runs; the 20
   program games 261 of 1,162; the 80 scrape games 1,253 of 5,334). An Opal page posts its own auto-route, which may be another equal run: refused. Where
   the router is not provably exact (its budget ran out: 261284 @1035) its run is still the one taken.
2. **Log lines**: Ruby's templates for the main beats only (setup, auction, shares, the Union Bank's, exchanges, the
   split, lays, stations, runs, dividends with the PEIR's half and the 400 bonus, trains, the Hunslet, presidents, price
   moves, closings, phases, rounds); missing or shorter: the steps' "has no valid actions and passes", the events'
   texts, the PEIR's hand-off and re-sizing lines, the split's share-exchange lines ("X exchanges 2 shares of S for the
   president cert of BB"), the auction's "does not have $N" auto-pass line and the privates' payout lines; not compared
   with Opal (C's goldens).
3. **The consent is an honour system** (as upstream's site): nothing checks the log was posted before the lay.
4. **The printed-rules switches can't be checked by Ruby** (§7).
5. **Programs' reasons** name players by their names now (Ruby's stored ones may name them as they were).
6. **Colours** (for C, living-board `src/titles/palette.ts`; CIE76 ΔE from the pack's colours): the closest pairs are MS
   #fcea18 / WB #bdbd00 (21.8, both yellows), Gt #9a9a9d / CB #baa4cb (22.3), Gt / A #b58168 (28.7), A / PEIR #ec767c
   (29.7), MR #37b2e2 / MB #0a70b3 (29.7); the rest >= 30. Pale against a light map or card (contrast vs white): MS 1.24,
   WB 2.01, CB 2.27, MR 2.43: their tokens and chips want a dark outline (WB a darker shade). The Union Bank pseudo-seat
   needs a colour of its own (none in Ruby's data): one far from the yellows and greys.
7. Not supported (`unsupported:`): 1871 with 2 or 5+ players; Ruby has no other 1871 options.

## 11. For B, C and the training session

- **B**: `RUST_ENGINE_TITLES` / `ENGINE_AUTHORITY_TITLES` += `The Old Prince 1871` on dev; `lib/titles.rb` a site title
  (3-4 players; its optional rules = `version().ruleOptions[...]` syms, their words from there), not a bot title; the
  key's 1871 fields in `lib/engine_shadow.rb` (§4.5, a port of RL `scripts/ruby_dump.rb`'s 1871 branch); Ruby's check:
  the sync of `g_1871` (§7), the MRI shim, games with a `pdf_` rule classed apart; refused classes as 1846's (a run
  that isn't the router's); the move timeout (default ample). The package `$A/pkg/current`; the pin a branch commit.
- **C**: hands on §4.3's new facts (`offer`, `auction` + `forcedBuy`, `tranches`, `unionBank`, `exchanges`, `split` with
  its per-state options and each par's exchange, `sbc`, `consent` (confirm-first, then post its `log`, then the lay),
  `issue`, `hunslet`), the plain list on `moves` for anything else; `Snapshot.g1871`; the Union Bank as a pseudo-seat
  (§5); the 2-D market with `marketZones`; the pack `$A/pack/title-1871.json` (and `FS_NAMES` in `opal.cjs`); the lobby's
  rules from `ruleOptions`; colours (§10 6); confirm-first everywhere with the consequences given; only the router's
  run (`routes.routerOnly`); phones per `docs/MOBILE.md`.
- **Training session**: E1 (the merge's `rules_titles` doc comment, 4f3dbdb), E2 (site tooling, ad1924e); no rules
  change, no engine edit; the pins unchanged.
- **1871 as an RL title (2026-12-17, branch `claude/rl-1871`)**: natively 1871 is in the RL registry
  (`title::all_titles()`: layout `1871-v1`, encoder v5), while the site's wasm build (`site-titles`) keeps it a rules
  title (the `site-titles` lists are unchanged). **`src/site` and `src/g1871` stay off the RL registry**: nothing there
  branches on `all_titles()` / `rules_titles()` membership, `crate::rl` or a layout (only `title::resolve`, which
  searches both lists), so the site plays 1871 alike in every build. The one shared table built over `all_titles()`,
  `crate::abilities`' ability maps, has nothing for 1871 in either build because 1871's `CompanyDef::abilities` stay
  empty (its abilities are `COMPANY_ABILITIES`, read by `crate::g1871`); cargo
  `rl::g1871::tests::shared_company_abilities_stay_empty_for_1871` pins that. The RL side's one new hook in the title,
  `GameTitle::rl_companies` (P1-P7 for the RL vocabularies), is read by `crate::rl` alone.

## 12. Package B (the server, rl18xx-next `next/rust-1871`; 2026-12-01)

rl18xx-next's record is its `docs/rl18xx-next/ENGINE_RS.md` "The Old Prince 1871, package B". On this branch:

| Commit | What |
|---|---|
| 960637e | merge `rules/raw-1846-1817` (6bdfa16: Caleb's printed-rule defaults for 1846 and 1817, the pin rl18xx-next had since its CLIENT.md §37) into `site/engine-rs-1871`, so the server pins one engine with both. engine-rs merged cleanly (`g1846/**`, `g1817/**`, their site layers and title files against `g1871` and `src/site/g1871`); the one conflict was `docs/RUST_PORT_1817_1871_1846.md` (§12.53 and §13 both kept, in that order). The 1846 / 1817 pins are the raw branch's (re-pinned there, intended); the 1830, 1867, 1822 and 1871 pins unchanged |
| 6d61bfb | `src/site/g1871` only (and two comments in `authority.rs`): Ruby's `active_players` at a corporation the Union Bank presides is its owner (`active_players`, `finished_acting`: `ruby_acting`; `site_acting` None); the bot view's `entity.player` Ruby's (`ruby_player_site`: -1); the key's `operating.last_sale` `[sold, issued?]` (G1871's BuyTrain sets `@last_share_issued_price` from the bundle after the sale, the engine from before it; both read only whether it is set: the final-phase fixture @547-548). Found by rl18xx-next's Ruby side of the key (`capture_1871`) against `site_engine keys` (gen-1871-7106: 51 positions, Ruby [owner] against []) and its bot-view comparison. The test `the_acting_list_is_the_menus_and_rubys` (was `..._and_the_key_keeps_rubys`) |
| 34b12bf | `src/site/g1871` only: a stored run's `revenue_str` is the site's Ruby's, rl18xx-next's fork's `Route#visited_hexes` (c57803b: the stops in the order the train reaches them), not the route's hexes joined as stored (upstream's `route.hexes`): "F14-D14", not "D14-F14" (`act::revenue_str_of`, the 1822 family's `g1822::act::visited`). Found by rl18xx-next's Ruby check of a live re-post (two `action.routes` rows). The test `a_stored_runs_revenue_str_follows_the_stops` |
| 5449f8e | `src/site/g1871` only: a share move keeps the certificates posted when the engine takes them as posted on a copy (no Ruby leniency noted), where the generator's matching move names others of the same holder, size, president's certificate and percent (`act::posted_certificates`). Found by rl18xx-next's authority replay of the scrape: 254771 @280, a Shortline treasury sale of three buyable shares stored as the generator's cumulative bundle with a reserved exchange share (the key's `ipo` / `reserved` apart from there), and 235425 @148, an exchange's reserved share stored as another. The test `a_share_move_keeps_the_certificates_posted` |
| (this) | this section and the corrections in §0 and §5 |

**Edits outside `src/site`**: none (960637e is a merge of two reviewed branches; 6d61bfb, 34b12bf and 5449f8e are
`src/site` only). **No rules change.** Menus, the snapshot and the log are unchanged by the three.

**Checks** (rl18xx-next's record has them all): on `6d61bfb`, Ruby's key (rl18xx-next `capture_1871`) = engine-rs's at
**every position of the 2 fixtures, the 2 generated games of the code's readings and 95 scrape games (62,976
positions)** (the generated game of all twelve switches is apart by design: Ruby has none of them); the bot API's view
(`bot_view_compare.rb`) byte for byte Ruby's at **2,748 / 2,748** positions (the Union Bank's turns among them); the
authority replay of 100 games (86,376 recorded moves): every refusal a run that isn't the router's (1,792), the key
after each = Ruby's but 5449f8e's two moves; a live re-post of 21 games (14,458 moves) with Ruby's check equal but
34b12bf's two rows. On `5449f8e`: the authority replay of the fixtures, gen-1871-7101 / 7106, 235425 and 254771 has no key difference
left (4,389 moves, every refusal a run); a second live re-post (21 games, 13,697 moves) with **Ruby's check equal at
every move but the expected classes** (13,812 `equal`, 54 R10 refusals, the twelve-switch game `raw_1871_pdf_rules`,
0 `unclassified`); engine time per move in the requests p50 46 ms, p95 102, max 247 (load ~30-40).

**The gate** (`$B=…/scratchpad/site1871/b`, `gate_full.sh`: every row under `taskset -c 24-31,56-63 nice -n 19`, no
GPU): after the merge (960637e) and at the code head (`5449f8e`):

| Gate | 960637e | 5449f8e |
|---|---|---|
| `cargo test --release --no-default-features --features python` | **383 passed, 0 failed, 13 ignored** (A's 371 + the raw branch's 12) | **383 / 0 / 13** |
| `cargo test --release --no-default-features --features site` | **479 passed, 0 failed, 16 ignored** (A's 464 + the raw branch's 15) | **481 / 0 / 16** (+ B's two tests) |
| The pins | the 1830, 1867, 1822 pins and their determinism tests, the three 1817 and three 1846 pins (the raw branch's re-pinned ones), the four 1871 pins, G1's `the_flat_walk_equals_the_reference_on_generated_1867_games`: ok | the same, ok |
| wasm32 `--features wasm` and `wasm,site-titles`, default `cargo check` | clean (the known warnings) | clean |
| `uv sync` + `pytest tests/ -q -x` (the worktree's venv) | **2,158 passed, 7 skipped, 2 deselected, 0 failed** | **2,158 passed, 7 skipped, 2 deselected, 0 failed** |

## 13. The verification's findings (2026-12-01): the fixes on the three branches

The verification of packages A, B and C (on its integration branches: rl18xx-next `verify/rust-1871-int` 7fa4699 =
`next/rust-1871` f99ca57 + living-board `rust-1871` aab9bae in `client/`, RL_18xx `verify/site-1871-int` = 9d6875e)
found three major and four minor points. Scratch: `$F=…/scratchpad/site1871/fix`. Every build, test and sweep under
`taskset -c 24-31,56-63 nice -n 19`, no GPU.

### 13.1 Commits

| Branch | Commit | What |
|---|---|---|
| RL_18xx `site/engine-rs-1871` | 05fc109 | **F3** each printed-rules switch's reading named by its own words (`RULE_WORDS`: a name and a line for each reading; `rule_options_with`) |
| | 1d56327 | **F5** the P companies and the item up named in the menus (the game's names), `trainBuy.others[].faceValue`, StaticInfo `comesWith` for RA, RF, ML, SL |
| | baccdde, 680bccb | **F2** the train step's sales: `mustSell` (`forced: true`) only in a forced buy, `freeSell` where the company needn't buy, each such sale `fundsTrain: false` with its words |
| | (this) | this section and §4's corrections |
| living-board `rust-1871` | 3dceec9 | **F2** the hand: a "must buy" row for a forced buy only, a "needn't buy a train" row with engine-rs's words, the sales' warnings (pill and question), the Union Bank's sales' question; **F3** Set a table's defaults line wherever any 1871 switch is offered, in either reading; `hand1871.cjs` checks both facts |
| rl18xx-next `next/rust-1871` | 712b7e5 | **F4** Ruby's check: a printed-rules reading classes only the rows it parts, where it acts, and Ruby's later rows of the game |
| | 9ba185c | **F3** the lobby's list carries `defaultName`; the titles spec reads the new words |
| | 11d5be7 | **F7** the production image builds engine-rs with the dev build's cargo home and target |
| | d60a79d, c708d57 | **F1** engine-rs/ re-pinned to 680bccb; `client/` = living-board `rust-1871` (subtree pull) |

**Edits outside `src/site`**: none (every RL commit above is `src/site/g1871/*` or this doc). **No rules change** in
`src/g1871`, no engine edit, no pin moved.

### 13.2 The findings and what was done

| # | Finding | Fix | Checked |
|---|---|---|---|
| F1 (major) | The three branches didn't line up: `next/rust-1871` had living-board master de568b2 in `client/` (no 1871 hands, no title pack); C tested on 98d756d / 6d61bfb only | `next/rust-1871` pulls living-board `rust-1871` into `client/` (c708d57) and pins this branch; the client checks ran on the pinned package (below). Landing (not done here: the parent's): living-board master fast-forwarded to `rust-1871`; `rl18xx-next` merges `next/rust-1871` (its `client/` is then master's by the same commits) | the client's hand on the pinned package; the scratch stack of `next/rust-1871` (engine 680bccb, client 3dceec9) |
| F2 (major) | At the train step, where the company has a train (or is the PEIR, or has no route) but can't pay the cheapest train, Ruby offers the president's and the Union Bank's sales (`EBUY_CAN_SELL_SHARES`, no must-buy check), but `president_may_contribute?` is `must_buy_train?`: no sale lets the company buy a train. The menu said `mustSell {kind train}` and the hand told the player the sales would fund one (live game 27 @642) | The moves are unchanged (Ruby's reading, the default). The facts: `mustSell` only where `g1871_must_buy_train`; elsewhere `freeSell` (why it needn't buy, the cheapest train, its cash, whether a sale takes away the trains of the president's other companies -- G1871's `buyable_trains` drops them after a president's sale while the company can't pay the cheapest) and each sale `fundsTrain: false`, `blocksOtherTrains`, `words` ("This sale doesn't fund a train: the $78 is yours, and C still can't buy one"), computed on a copy. The hand words them so and asks with them | `a_train_steps_sales_say_whether_they_fund_a_train`: fixtures + generated, 18 forced positions, 102 free (603 sales): after every free sale Ruby's set offers no depot train beyond the company's cash. `hand1871.cjs` on 680bccb: 8 games (the 5 corpus games and live games 18, 26, 27), 6,129 positions, 29 forced, 193 free, 0 wrong |
| F3 (major) | Flipping a default wasn't one line: `RULE_WORDS` named only the printed reading, so a flip offered `code_<x>` as "18xx.games code: Bids in multiples of $5" for any bid; the client took that name over its own | `RULE_WORDS` (suffix, (printed name, line), (code name, line)), the names living-board's `SWITCHES_1871` less their prefixes; `rule_options` offers the non-default reading under its own name and line, `default` / `defaultName` the default's. The client's defaults line shows for either reading. A flip is now `PDF_RULES`' line, plus Set a table's defaults words (Caleb's "lobby default text") | `a_flipped_default_offers_the_code_reading_under_its_own_name` (all twelve flipped, and one alone: names, lines and defaults by reading); the binary's `version` |
| F4 (minor) | Ruby's check classed every non-equal row of a game naming any `pdf_` rule `raw_1871_pdf_rules`, also for readings that only take moves away | rl18xx-next 712b7e5 (below, §13.3) | the re-post on the scratch stack (§13.4) |
| F5 (minor) | P companies and the item up with `name: ""` ("must buy  at its face value"); `trainBuy.others[]` without a face value; StaticInfo without `comesWith` for RA, RF, ML, SL | `menu.rs` names companies by `G1871#company_name` (the game's: the P companies are made at the setup); `faceValue`; `view::comes_with` from Ruby's `shares` abilities and the drawn Mainline / Shortline (as the title pack has them) | `companies_are_named_and_say_what_they_come_with` (both fixtures: every pile card named, no empty name in any menu of the first 40 positions, RA / RF / ML / SL / MC's `comesWith`; every other company's train with a face value) |
| F6 (minor, a rules question for Caleb) | A 13th printed-rules difference, not among the twelve switches: Ruby lets the president (and the Union Bank's owner, for its shares) sell at the train step whenever the company can't pay the cheapest train, also where it needn't buy one; the printed rules 7.6.4 give emergency money only for a forced purchase. The verification counted 239 such positions of 294 with a train-step sale (4 live, 4 scrape games and the fixtures) and 38 recorded sales at them | **Not changed: Caleb's call.** The code's reading stays (as the twelve's defaults), and F2 makes the menus say what these sales do. The options: (a) keep it; (b) a 13th switch, `pdf_ebuy_sales_forced_only` (a rules change in `src/g1871`, its own commit: the generator's BuyTrain sales and `g1871_ebuy_can_sell` when the company needn't buy; default the code's; the lobby would offer a thirteenth rule; a flip one line), not built because Caleb's lobby has the twelve; (c) a menu-only cut (the site's menus leave them out, `act` / `check` and Ruby's check still take them; menus = RESTRICTED would then hold less these by design) | -- |
| F7 (minor) | The production image's engine files weren't byte-identical to the dev build of the same pin (the same behaviour at 2,460 positions) | rl18xx-next 11d5be7: the difference was only the crates' source paths rustc writes into the outputs (`/usr/local/cargo/registry` in the production stage, `/cache/cargo/registry` in `scripts/engine-build.sh`); `Dockerfile.next-prod`'s engine stage now builds with `CARGO_HOME=/cache/cargo CARGO_TARGET_DIR=/cache/target` | the production stage's build reproduced in the dev toolchain image (a fresh cargo home and target at those paths, root, no git: the commit from `PINNED`) against `scripts/engine-build.sh`'s of 680bccb: `engine_rs_bg.wasm` 8e522719…, `engine_rs.js` 9341e03c…, `site_engine` 78705336…, **byte for byte equal** (before: b91bc7f2… / 57faf672…). The parent's next production image build is the definitive check |

### 13.3 Ruby's check of a game with printed-rules readings (F4, rl18xx-next 712b7e5)

`Classes::PDF_PARTS_1871` says where each reading can part Ruby's replay (the code's readings) from engine-rs's: the
4-player starting cash at the start and in the auction; the private values, the forced buy's and the first stock
round's ties in the auction (the latter also in the first stock round); the King's Mail by the PEIR's cash; the
unlimited pool and the president's certificate at a sale, in the stock round and at the train step; presidency ties by
a president's change; the Union Bank's and the treasury's emergency order at the train step (the former only where the
Union Bank presides). `vr_owner_only` and `bid_multiple_of_5` only take moves away and part nothing: Ruby checks such a
game exactly. Rust's refusals of a move a reading takes away (`PDF_REFUSALS_1871`) are the class too. Ruby's later rows
of a game parted so carry the class (known, differs, ruby_refused, ruby_stuck, autos_differ), and `pdf_stuck_1871`
skips Ruby's load only after a stop the readings explain; any other row is classed as in any 1871 game, so a bug
shows as `unclassified`. Hints (`move_hints_1871`): the round, the first stock round, the step, the Union Bank
presiding, a lay's hex.

### 13.4 The checks

| Check | On | Result |
|---|---|---|
| The site layer's tests (`cargo test --features site site::g1871`) | 680bccb | **14 passed** (the 11 before and the three above) |
| RESTRICTED against the menus (`site_replay --restricted-check --title 1871`, `$F/restricted`) | 680bccb; 115 whole scrape games (every 8th of A's list) | **59,958 / 59,958 positions equal**, 624,238 moves, 0 menu-only / engine-only, 0 facts outside the moves, 0 moves without a fact, 12,533 / 12,533 cross-player positions named, 280 Union Bank turns, 357 consent positions, 0 fallback / dead end / Union Bank leak (the moves are unchanged: F2, F3 and F5 change facts and words only) |
| The client's hand (living-board `test/rust/hand1871.cjs`) | package 680bccb50d7c, client 3dceec9 | 8 games (the 2 fixtures, the 3 generated games, the verification's live games 18, 26, 27), **6,129 positions**: 46,543 moves, 0 without a control, 0 controls off the menu, 6,095 / 6,095 recorded moves offered, 6,749 / 6,749 controls' actions accepted by the engine; train-step sales: 29 forced (`mustSell`, the company must buy), 193 free (`freeSell`, every sale `fundsTrain: false` and its words on the pill), **0 wrong** |
| The verification's live games re-posted with Ruby's check (rl18xx-next `next/rust-1871` d60a79d + c708d57 on a scratch stack, test users only) | engine 680bccb, client 3dceec9 | 7 games, **6,850 moves, all accepted**; Ruby's rows 3,550 `equal`, 198 `raw_1871_pdf_rules`, 3,109 `skipped` after a parted game's stop, **0 `unclassified`**. Live 26 (`pdf_ub_emr_order`, `pdf_emr_treasury_first`) 986 / 986 and live 28 (`pdf_emr_treasury_first`) 1,379 / 1,379 equal (checked whole now); live 27 (no rule) 1,092 / 1,092; live 18 equal to 73, parted there by `no_presidents_certificate_sale` (its first stock round); the twelve-switch game from its start, the two with printed private values from their auctions (5, 15) |
| The hand on the stack at live 27 @642 (desk, phone; the Union Bank's sale asked and confirmed) | same | "C needn't buy a train" with the words; every sale "This sale doesn't fund a train"; the question "... the $225 is the Union Bank's, and C still can't buy one"; no overflow, no phone control under 44 px, no page error |
| The production stage's engine build against the dev build (F7) | 680bccb | byte for byte equal (wasm 8e522719…, glue 9341e03c…, `site_engine` 78705336…) |

**The gate** (`$F/gate`, `…/b/gate_full.sh`, at 680bccb, the code head; the doc commit after it changes no code):

| Gate | Result |
|---|---|
| `cargo test --release --no-default-features --features python` | **383 passed, 0 failed, 13 ignored** |
| `cargo test --release --no-default-features --features site` | **484 passed, 0 failed, 16 ignored** (481 + the three tests above) |
| The pins, in both runs | the 1830, 1867, 1822 pins and their determinism tests, the three 1817, three 1846 and four 1871 pins (and their determinism tests), G1's `the_flat_walk_equals_the_reference_on_generated_1867_games`: **23 ok in each run, none moved** |
| wasm32 `--features wasm` and `wasm,site-titles`, default `cargo check` | clean (the known warnings: `core.rs`, `g1822/operating.rs`, `site/log.rs`, `site/g1817/generate.rs`; none in `g1871` or `site/g1871`) |
| `uv sync` + `pytest tests/ -q -x` (the worktree's venv, `OMP_NUM_THREADS=4`) | **2,158 passed, 7 skipped, 2 deselected, 0 failed** (18:47; the wheel rebuilt at 680bccb) |

### 13.5 For Caleb, B, C and the training session

- **Caleb**: F6, the 13th printed-rules difference (§13.2: keep, a 13th switch, or a menu-only cut). The twelve
  switches' defaults stay the code's; a flip is `PDF_RULES`' line plus Set a table's defaults words.
- **Landing** (the parent's): living-board master fast-forwards to `rust-1871`; rl18xx-next merges `next/rust-1871`
  (its `client/` and `engine-rs/` are this round's).
- **Training session**: nothing new to review outside `src/site` (E1 and E2 of §2 stay the only edits there); no rules
  change, no pin moved.

## 14. Upstream 389f41a (2026-12-17): the rules sync, the site's part

Caleb's standing decision for 1871 is that the rules on 18xx.games are the official version and the site follows them
when they change. Upstream changed them twice after 0721e11 (c6f8bd434, the auto-floating programs; cc975d0c8, the
Union Bank's emergency money and the treasury's issue first): the engine side is `docs/RUST_PORT_1817_1871_1846.md`
§13.49 (branch `rules/1871-upstream-sync`, the commits 22331ae, df2970d, 1738ee1); the server side is rl18xx-next
`next/1871-upstream-sync` (its `docs/rl18xx-next/ENGINE_RS.md` "Re-pinned to RL_18xx 1738ee1"). Scratch:
`$U=/tmp/claude-1000/-home-revys-workspace/252285c2-5545-52b0-bcda-165a3e4e9ceb/scratchpad/1871-sync`.

**`src/site/g1871` changes** (in the two rules commits; nothing else outside `src/g1871`):
- `autos.rs` (22331ae): a buy program for a company not started is disabled at once, "<corp> has not been started
  yet", before Base's end condition (Ruby's order). The page offers buy programs only for started companies already
  (`view.rs` `programs`' `buyable`: ipoed, with market shares), so this answers only a program posted for another; the
  auto-float itself ("buy until floated", always from the market: `fromMarketOnly`) is unchanged.
- `mod.rs` (df2970d): the lobby's words for the two switches the code now shares most of. `ub_emr_order`: the code's
  reading is "Union Bank pays first, one sale a company" (the Union Bank pays and sells first, then its owner; the two
  share one sale of each company's shares, as 18xx.games plays it), the printed rules' "Union Bank pays first, sales
  apart" (each may sell a company's shares once, the owner only what the Union Bank's cash leaves short).
  `emr_treasury_first`: the code's "Forced train buy: the treasury first, any part" (as many treasury shares as the
  company chooses, then the president pays), the printed rules' "the whole treasury first" (all of it in one sale).
  Before, the code's readings were worded "pool their money" and "the president may sell first", no longer true.
- `menu.rs` (df2970d): a Union-Bank-presided company's forced buy says "its treasury shares are sold first, then the
  Union Bank pays and sells, then you" (was "the Union Bank's and your money (pooled)").
- The menus themselves follow the generator: in a forced buy of a company the Union Bank presides, its owner's sales
  appear only once the Union Bank has nothing left to sell and its cash and the company's are short; no president's,
  Union Bank's or owner's sale while the company's emergency issue is due (the issue's facts, `issue`, come first);
  no bankruptcy then; a stock-round turn left with only an exchange lists `pass` (and the company's exchange).

**Checks** (the new engine `1738ee1`):

| Check | Result |
|---|---|
| The menus against RESTRICTED (`site_replay --restricted-check --title 1871`, §8.2's binding check) | the scrape: **513,626 / 513,626 positions equal** (883 whole games and the 34 records upstream 389f41a refuses, to that action), 5,326,911 moves, **0 menu-only, 0 engine-only, 0 fallback, 0 facts outside the moves, 0 moves without a fact**, 110,406 / 110,406 cross-player positions named, 3,047 Union Bank turns, 2,908 consent positions, 0 dead ends, 0 Union Bank leaks; the fixtures, generated games and the case: **3,702 / 3,702** |
| Recorded moves through the authority (`site_replay --authority`, every 7th of the 699 scrape games with a buy program: 100 games) | 58,289 moves, 56,937 accepted: the refusals are 1,347 runs that aren't the router's (§10 1) and the 5 president's sales of those games that cc975d0c8 refuses (each game stops there); **auto-action groups 3,230 / 3,263 equal**: the 33 others are 31 programs the record disabled after a purchase ("Cannot buy X from market") where the new rules pass and go on buying (several to "X is floated"), 1 program for a company not started (now disabled at once), and 2 of the renamed-player class (§8.3) |
| The pages' engine (the wasm packages `67f07725c66a` and `1738ee108e78`) | the six other titles' fixtures and generated games: identical everywhere; 1871 (6 games, 7,408 positions, 13,125 menus): 78 menus differ, 70 only in Ruby's `types` of an exchange-only stock turn (c6f8bd434), 3 forced buys without the president's sales while the issue is due, 1 company the Union Bank presides that needn't buy without its owner's two sales, 4 forced buys with the new words |
| rl18xx-next (dev :9301, the scratch stack) | rl18xx-next `ENGINE_RS.md` "Re-pinned to RL_18xx 1738ee1": production's 41 games identical on both binaries; :9301's seven 1871 games (1348 and 1349 now stop at a Union Bank owner's sale cc975d0c8 refuses); fresh test games covering a buy program from the market, programs for a company not started and a Union-Bank-presided forced buy, Ruby 389f41a's check equal at all 2,382 moves; specs 612 / 0 |
