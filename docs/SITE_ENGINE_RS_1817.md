# The site on engine-rs: 1817 (package A, the engine site layer)

*Today (2026-12-25; dates Pacific): merged into master (f522f8e, 2026-11-30) and on production since 2026-11-30; still
people only, no bots. The status below is of the day it was written.*

Status: **package A built, 2026-11-29; on the dev site :9301 since 2026-11-30 (§13)** (branch `site/engine-rs-1817`, RL_18xx worktree
`.claude/worktrees/site-engine-1817`, from `port/g1817` 5649d7f; nothing pushed, nothing merged). Base 1817 joins
1830, 1867, 1822 and 1822CA on the site's Rust engine: human play only (no bot seat; `BOT_TITLES` unchanged), 3-6
players, the four optional rules in any combination. This is the record of what was built: the commits, every edit
outside `src/site` function by function, the API for packages B (server) and C (client), the verification, the
RESTRICTED-vs-menu comparison, the router's timings, and the gaps.

Read with: `docs/RUST_PORT_1817_1871_1846.md` (§5 the site layer per title, §5.2 every 1817 decision, §11 the port
log, §11.47 the final record), `docs/SITE_ENGINE_RS_1822.md` (step 4, the template), `docs/SITE_ENGINE_RS.md`,
`_1867.md`, `_STEP3.md`. Scratch: `$A=/tmp/claude-1000/-home-revys-workspace/252285c2-5545-52b0-bcda-165a3e4e9ceb/scratchpad/site1817/a`.
Every build, test and sweep ran under `taskset -c 24-31,56-63 nice -n 19`, no GPU.

---

## 0. In one page

| Question | Answer |
|---|---|
| What the site plays | `1817` (base, Ruby `G1817`), **3-6 players** (the engine keeps Ruby's 3-12; the site refuses others `unsupported:`), the optional rules `short_squeeze`, `five_shorts`, `modern_trains`, `volatility` in any of their 16 combinations (any other rule `unsupported:`). Ruby's seed (`settings.seed`, else the id's digits): volatility's draws. 1817NA / WO / 18DE / 18USA are other titles: `unsupported:`. |
| Own companies only | Menus from the generator's **RESTRICTED** set (no train from another president's corporation, no merger with another president's corporation; **hostile acquisitions stay**: the acquisition round's offers, bids on any offered corporation and the winner's buying corporation are the generator's unrestricted moves). **No fallback** to Ruby's set: where only cross-player deals are left the menu says so (`deadEnd`, `othersLeftOut`). `act` / `check` take Ruby's set (`RULES`), so an Opal page or a bot posting a cross-player move is accepted, as Ruby accepts it. |
| Out of turn | **Offered.** The moves Ruby takes from a player who isn't the one to act (the generator's separate list, `g1817_out_of_turn_moves_with`): Acquire's bids and passes by the auction's bidders, PostConversion's buys, sales and passes by any player, PostConversionLoans', and while DiscardTrain blocks the operating corporation's loan and another crowded corporation's discard. A player who may act out of turn gets a menu (`outOfTurn`, the moves flagged `outOfTurn: true`); `act` / `check` accept them. Refused: another player's pass declining an offer for its owner (Ruby takes it from anyone). Left out of the menus but **accepted** when posted, as Ruby takes them (the stored pass only adds a log line, "X passes on Y"; Ruby's check `equal`): passes that do nothing while an acquisition auction runs (a corporation's, a non-bidder's) (§12). |
| Ruby's dead ends | The engine follows the printed rules (port §11.47's five): it refuses the move that would lead Ruby into one, so no position is one. A page posting such a move gets the engine's words (`refused: …`, e.g. "H cannot be parred", "1817: no open city location for X's starting station marker"); the menus never offer them. |
| The integer size | `choose {choice}` is an integer in and out: `site/json.rs` reads a number (Ruby compares `choices.include?(size)`), every stored and checked 1817 `choose` carries the number (the generator's wire form), as Ruby's pages post it; the fixtures store integers. |
| Runs | The router's only (the same trains over the same stops), stored in a form Ruby rebuilds as the router's run, `revenue_str` Ruby's (`visited_hexes`), `extra_revenue` / `subsidy` 0. |
| Programs | Step 3a's Programmer for 1817's stock round (`program_share_pass`, `program_buy_shares`, G1817's shenanigans: "Short bought", 60% secure, the auction win's Par) and **`program_merger_pass`** in the merger and acquisition rounds (Ruby `ProgrammerMergerPass`: `disable_others`, `corporations_by_round` MR / AR). On the fixture with programs every recorded auto action equals Ruby's (52 / 52 groups). |
| Verification | 5 / 5 site fixtures replay to their stored results; menus = RESTRICTED (both directions, every fact an offered move, every move a fact) at **4,751 / 4,751** fixture positions, **503,292 / 503,292** positions of the 477 scrape games of 3-6 players, and **39,765 / 39,765** positions of 96 final generated games (both policies, out-of-turn moves interjected; 83,474 / 83,474 with a first batch), out-of-turn menus = the engine's list everywhere, the cross-player deals named at every position Ruby's set has them; every non-run recorded move accepted by the authority (fixtures and 33 scrape games), the programs' auto actions = Ruby's (52 / 52 and 1,370 / 1,370 groups); 96 / 96 final generated games (39,765 moves, 412 out of turn, 517 cross-player) with 0 refusals replay to the walk's key; title pack = StaticInfo 640 / 640; wasm = native on the fixtures. The scrape: §8.2. |
| Router | Natively the worst scrape position (229015 @1766) takes 1.8 s (menu 1.9 s); in the browser's wasm (in the worker: the page never freezes) **9.5-14.5 s** there on this machine's loaded cores (load 45-58; 3.6-8× native), 1.5-5 s at the next two, and on the fixtures' 263 run positions p50 1 ms / p99 53-163 ms / max 70-253 ms (menu + autoRoute: one router call, the menu keeps its run for autoRoute). `site_engine move` at the worst position 3.2 s; on 200 sampled fixture moves p50 72 / p95 191 / max 280 ms. **`ENGINE_RS_MOVE_TIMEOUT_1817` 25 s** recommended (= UNICORN_TIMEOUT 30 − 5 in production). |
| Edits outside `src/site` | Three commits: the `site-titles` registry offers 1817 (`title/mod.rs` `rules_titles`), three acquisition helpers visible to the crate (`g1817/acquisition.rs`, visibility only), and site tooling flags in `bin/site_replay.rs`. No rules fix was needed in `src/g1817`. §2. |
| Neutrality | 1830, 1867, 1822 pins (`src/neutrality.rs`) and the three 1817 pins (`src/g1817/neutrality.rs`) unchanged at every commit (§9). |

---

## 1. Commits

| Commit | What |
|---|---|
| 6276aa7 | **E1** (outside `src/site`): the `site-titles` registry offers 1817 |
| fc45ddc | `site/json.rs`: an integer `choice`; `take_loan`, `payoff_loan`, `short` |
| 55b2066 | **E2** (outside `src/site`): `g1817_max_bid_for_corporation`, `g1817_can_acquire`, `g1817_starting_bid` visible to the crate |
| 5897a0e | the 1817 site layer, first cut (`src/site/g1817/*`, the shared entry points' dispatch, the site fixtures `engine-rs/site/fixtures/g1817/`, tests); **E3** site tooling (`bin/site_replay.rs`) |
| ce44d3e | the router's run cached per position, `site_replay --router-times`, steady generated games, the out-of-turn passes that do nothing left out, interest in operating rounds only, StaticInfo's `bankStart`; tests |
| 147cbd6 | log lines in Ruby's words; Ruby's `ipo_shares` for an unstarted corporation |
| 04750fe | the shared version test lists 1817 |
| d7b89fa | a presidentless corporation finishing its operating turn offered to every player (`menu_players`); a vendored generated game (`engine-rs/site/fixtures/g1817_gen/`, test data) and its test |
| 207b16e | log: Ruby's dividend lines, a run's revenue and string from the engine where the record has none |
| (this) | this record |

## 2. Every edit outside `src/site`, function by function (for the training session)

| # | Commit | File | Function(s) | Edit |
|---|---|---|---|---|
| E1 | 6276aa7 | `engine-rs/src/title/mod.rs` | `rules_titles` | the two cfg arms (`#[cfg(any(test, not(feature = "site-titles")))]` → `[G1817]`, `#[cfg(all(not(test), feature = "site-titles"))]` → `[]`) become one body `[&g1817::G1817]` for every build; the doc comment says the site offers 1817. `all_titles` (the RL registry) and every other function unchanged: only the browser's `site-titles` wasm build now constructs 1817 too. |
| E2 | 55b2066 | `engine-rs/src/g1817/acquisition.rs` | `g1817_max_bid_for_corporation`, `g1817_can_acquire`, `g1817_starting_bid` | `fn` → `pub(crate) fn`, bodies unchanged (the acquisition menu shows each buying corporation's maximum and the starting bid with Ruby's own numbers) |
| E3 | 5897a0e, ce44d3e | `engine-rs/src/bin/site_replay.rs` (the `site` feature's own binary, site tooling, not engine code) | `main` | flags `--generate-1817 N [--steady] [--interject P] [--players n] [--rules-policy]`, `--restricted-check --title 1817`, `--router-times [--at ids]` |
| (data) | 5897a0e, d7b89fa | `engine-rs/site/fixtures/g1817/*.json` (the 5 site fixtures, copies of rl18xx-next `public/fixtures/1817`), `engine-rs/site/fixtures/g1817_gen/gen-1817-4027-140.json` (a generated game, no user data) | | test data read only by `src/site/g1817/tests.rs` |

No `site_rules` branch, no record hook in `src/g1817` (the site layer observes the records), no rules fix (none was
found: every fixture and scrape game replays as the port left it). Nothing touches policy layouts, `mcts*.rs`, the
encoder, `action_index.rs`, `src/rl`, `src/neutrality.rs`, `src/g1817/neutrality.rs`, `map.rs` (G1's reference walk and
its check unchanged), Python or Ruby. Inside `src/site` but shared with the other titles: `json.rs` (fc45ddc, its own
commit), the dispatch arms (`game.rs`, `view.rs`, `menu.rs`, `shadow.rs`, `authority.rs`, `details.rs`,
`programs.rs`, `mod.rs`), and `g1822/act.rs`'s run helpers made `pub(crate)` (`visited`, `with_ruby_hexes`,
`is_local`, `hex_of`, `ruby_form`, `stop_hexes`, `node_hexes`: bodies unchanged, reused for 1817's runs). 1830, 1867,
1822 and 1822CA keep their paths: every step-1 to step-4 site test passes unchanged.

## 3. What the site layer does (`src/site/g1817/*`)

| Module | |
|---|---|
| `mod.rs` | title `1817`, 3-6 players (`PLAYERS`), Ruby's seed (the 1822 helper); the active step and entity (`g1817_active_step`, `g1817_step_current_entity`), Ruby's step class names and round names ("Auction Round", "Stock Round", "Operating Round", "Merger and Conversion Round", "Acquisition Round"; short ISR / SR / OR / MR / AR), `active_players` (Ruby's: the entity's player, else every player not bankrupt: a corporation whose auction just opened has no president while its home station is placed; a bankrupt president's corporation finishing its operating turn), `menu_players` (the site gives the home station to the player who opened the auction, a presidentless corporation's operating moves to every player not bankrupt, as Ruby), Ruby's actions, members (all twenty: 1817 resets, never closes), the end reason, the run's prices, the bot view. Seat ids: the site's (1817's syms are letters) |
| `apply.rs` | one engine action and the records around it: operating history (each corporation's dividend: an action, or `Dividend#skip!`'s withhold with the run's revenue; a reset corporation's history gone), players' values for every round a move finished (several rounds in one move walked through 1817's cycle), the programs each new round drops (Ruby `disable?`: buy shares in a stock round, a share pass in a stock round unless indefinite, a merger pass in MR or AR), the turn in progress, the companies' order, the share holders' order, the Programmer's history (the auction win's Par with the settling move's id), last runs and lays, the log |
| `act.rs` | the authority's check: the posted move must match a move of the generator's Ruby set or of the moves out of turn (Ruby's), compared on what decides it (type, entity, company / corporation, the bundle's holders and size, hex / tile / rotation, city / slot, train type and seller, choice, kind, target), a ranged move by range and step; stored as the generator's wire with the posted price (an integer `choice`). Refusals say why: the engine's own words where it refuses (Ruby's dead ends), else what isn't on offer. A run must be the router's (`checked_run`, 1822's forms reused). `router_run`: the router once per position |
| `autos.rs` | the Programmer: `stock_programs` (G1817's `normal_pass?`, `should_stop_applying_program` via `programs::should_stop_1817`), `merger_pass` (Conversion: the corporation; Acquire: the offer's owner; `disable_others` with `others_acted?` = converts / acquired, unless the program is the last action) |
| `menu.rs` | RawMenu (§4.3) |
| `view.rs` | the Snapshot (shared fields, players in Ruby's `@players` order, signed certificates) + `g1817`; StaticInfo's engine part; round info, Ruby's step descriptions and pass descriptions; details (last run, tiles, liquidity, the Auto tab) |
| `key.rs` | the shadow key: v2 + 1817's fields (§4.5; the Ruby expression of each in the module doc) |
| `log.rs` | Ruby's templates for the main beats (§7 gaps) |
| `generate.rs`, `check.rs` | generated games (random or steady picks, out-of-turn interjections, both policies); the RESTRICTED-vs-menu check |

Shared entry points dispatch by `g1817.is_some()`: `SiteGame::load / apply / apply_engine / log_start / end_reason`,
the manual end's player info, `view::snapshot / static_info / step_json`, `menu::menu / tile_options / auto_route /
legal_actions`, `shadow::key`, `authority::check / entity_player / ruby_active_players / bot_view / finished_acting /
check_program` (the merger pass offered), `details::meta / restart_info / last_run_info / details (tiles) / liquidity /
program_info`, `programs::stock_turn / observe ("short", "take_loan", the win's Par) / owner / percent_of / sale_timing
(`operated?`) / shenanigan / auto_actions`, `json::action_from_json`.

## 4. API additions (contracts K1'/K3'/K4/K10/K12 for B and C)

### 4.1 Version

`titles` = `["1830","1867","1822","1822CA","1817"]`; api 3 and key 2 unchanged; WasmGame's methods unchanged.
`SiteGame::load` refuses `unsupported:` for 1817 with fewer than 3 or more than 6 players, or any rule but the four.

### 4.2 Snapshot

- `activePlayers`: Ruby's `active_players`, but at a new corporation's home station while its auction is open the
  player who opened it (`g1817::site_active_players`, §12).
- Shared fields as 1822's, with 1817's meanings: `players[].certs` signed (a short is negative), `players[].biddingPower`
  (cash + privates' value); `corps[]` for all twenty with `size` (2 / 5 / 10), `loans`, `zone` (`liquidation`,
  `acquisition`, `safe_par`, `par` or null), `ipoed` (started), `ipoPct` (the treasury's percent), `poolPct`, `par` (the
  market price once started: Ruby's `always_market_price`); `companies[]` in Ruby's `@companies` order;
  `hexes[h].asg` (`mine`, `ranch`, `bridge`); `round.name` / `short` / `label` ("Merger and Conversion Round 2.1",
  "Acquisition Round 2.1"); `trainLimit` 1817's.
- **`g1817`**: `corps {sym: {size, sizeName, loans, maxLoans, shorts, zone, started, operated, interestOwed,
  tokensNeeded, maxOwnership}}`, `shorts {player: {corp: count}}`, `interest {rate, fixed, future, loansLeft,
  loansTaken, totalLoans, loanValue, min, max, perStep, stepPct, upAfter}`, `sizes` (the phase's), `privateAuction
  {lots, pyramid, biddable, seedMoney, lot, bids, activeBidders}` (auction round), `corpAuction {corp, bids,
  activeBidders, triggerer, winner, size}` (stock round), `merger {converted, convertedPrice, tokensNeeded, converts,
  removingTokens, startPrices}` (MR / AR), `acquisition {offering, acquired, offer, auctioning, mode, bids,
  activeBidders, winner, buyer, ownerWhenLiquidated}` (AR), `cashCrisis`, `pittsburghPrivate`,
  `finalOperatingRounds`, `operatingRounds`, `noNewShorts`, `options {shortSqueeze, fiveShorts, modernTrains,
  volatility}`.

### 4.3 RawMenu

Every move also in `moves: [{type, action, range: {min, max, step} | null, outOfTurn?}]`; `step` the step's Ruby
class; `deadEnd` when the player has no own-only move; `othersLeftOut [{kind train / merger / discard, sym, from?,
owner, ownerName}]`; `pass {action, consequence?}`. 1817's facts (§5.2 of the plan, decision by decision):

| Decision | Fact |
|---|---|
| Private auction: bid, pass; seed money; the pyramid | `auction [{sym, name, value, start, minBid, maxBid, high {player, name, price}, mine, action, range}]`, **`seed {money, lots [{sym, value, start}]}`** (the start: value − seed money left), **`pyramid {rows, biddable}`** (volatility), `auctionState {lot, bidders, cash}` |
| Open a corporation auction / bid / pass; its home | **`corpAuction {phase open / bid / won, corp, corps [{corp, name, min, max, ranges [{min, max, step, action}] (the bids payable with cash and privates), pars [{from: bid, par}] (the par a bid gives: `find_share_price(bid / 2)`), homes}], high, mine, bidders, cash, privates, biddingPower, maxBid, certs, certLimit, increment, winner}`**; the home station: `homeToken {corp, name, hexes}` + `tokens [{hex, city, cities, price 0, home: true, action}]` |
| The size (2 / 5 / 10 by phase) | **`sizeChoice {corp, name, cash, options [{size, name, tokens, tokensToBuy, tokenCost, cost, affordable, price, action}]}`** (`action.choice` an integer) |
| Privates into the new corporation | **`subsidiaries {corp, name, corpCash, cash, mustCover (negative cash), canPass, options [{company, name, value, cashAfter, corpCashAfter, action}]}`** |
| Buy (treasury or market), sell, pass | `buy [{corp, kind Treasury / market, percent, price, closesShort, action}]`, `sell [{corp, percent, price, sale {priceFrom, priceTo, left, cellFrom, cellTo, pres}, action}]`, `turn {bought, sold, mustSell, certs, certLimit, didBuy}` |
| Short; close a short | **`shorts {eligible [{corp, name, receive, price, shorts, action}], open [{corp, count, closeCost}], why}`**; closing is a buy with `closesShort: true` |
| Corporate SR turn: loans, redeem | **`loans [{corp, name, count, max, rate, fixed, future, rateAfter, cash, cashAfter, price, priceAfter, loanValue, loansLeft, action}]`**, `redeem [{corp, percent, price, action}]`, `corporateAction {corp}` |
| OR: a loan any time; interest; the Loan window | `loans` (above), `payoff [{corp, count, cash, cashAfter, price, priceAfter, rateAfter, action}]`, **`interest {corp, rate, loans, owed, cash, paid, autoLoans, unpayable, buyingPower}`** |
| Mines, PSM, ranches; bridges | `tileHexes`, `abilities [{company, name, owner, hexes}]` (a company's lays), **`bridges [{company, name, hex, action}]`**, `tilePower` |
| Track, stations, runs, dividends, trains, discards | `tileHexes`, `tokens`, `routes {pending, routerOnly}`, `dividend [{kind, action, preview {revenue, perShare, toTreasury, players, priceFrom, priceTo}}]`, `trains [{train, name, price, short, loansNeeded, action}]`, `trainBuy {corp, cash, buyingPower, others [same president's trains: range], loans {count, max, value, rate}, noTrainLiquidates}`, `discard [{corp, train, name, own, action}]` |
| No train at the turn's end; interest unpaid | `pass.consequence {corp, liquidated, noTrain, interest, interestPaid, loansTaken, presidentPays, words}`: "No train: X is liquidated", "X can't pay its $N interest: liquidated, you pay $M", "X takes 2 loans to pay its $N interest", "X pays $N interest" (the pass applied on a copy) |
| MR: convert, merge, pass | **`mergerRound {corp, name, state, convert {from, to, tokensNeeded, tokenCost, price, cash, action}, merges [{partner, name, partnerState, after {price, size, president, loans, cash, zone}, president, swap [{player, name, survivor, partner, after}], action}], why}`** (merges of the same president only; another president's in `othersLeftOut`) |
| MR: ReduceTokens, PostConversion, PostConversionLoans | **`reduceTokens {corp, others, limit, tokens [{hex, city, slot, corp, action}]}`**, `buy` / `sell` + **`postConversion {corp, name, state, needsMoney?, tokensNeeded?, tokenCost?}`**, `loans` |
| AR: offer or pass | **`acquisition {phase: "offer", corp, name, state, startingBid, treasuryCompensation, trains, holdings, action}`** |
| AR: bid ($10 grid to max), pass | **`acquisition {phase: "bid", corp, mode, state, high, mine, bidders, min, max, step 10, byCompany [{corp, name, max}], perShareAtMin, payoutAtMin, holdings {percent, shares, shorts}, owner, ownerWhenLiquidated, action, range}`** |
| AR: the winner's buying corporation; loans after | **`acquisition {phase: "buyer", corp, price, winner, state, buyers [{corp, name, state, max, action}]}`**, **`acquisition {phase: "loans", buyer, state, unpaidLoans, take, payoff, loanValue}`** |
| CashCrisis; bankrupt | `mustSell {kind cash, owed, cash, sell}`, `bankrupt {action, player, cash}` |
| Programs | `programs` (SR: buy shares, share pass; MR / AR: merger pass); the Auto tab: `programInfo` with `available` (the three), `ipoName` "Treasury", **`mergerPass {rounds [{round MR / AR, name, corps}], options ["disable_others"]}`** |
| Out of turn | **`outOfTurn [{type, action, range, corp? / price? / percent? / name?}]`**; a player not to act gets `{actor, description, roundName, step, types [], waitingFor, moves (all outOfTurn), outOfTurn}` |

`tileOptions(hex, via)`: the generator's lays on the hex (the engine's instance), each `{tile, name, rotation, cost,
action}`. `autoRoute()`: `{action (the run as `act` stores it), revenue, subsidy 0, routes (+track)}`.
`legalActions()`: the menus' moves of the player to act (out of turn aside).

### 4.4 StaticInfo

`corporations [{sym, name, home, tokenCount, floatPercent, capitalization, sharePercent, maxOwnership}]`, companies in
Ruby's `@companies` order (volatility's included), the 1-D market with Ruby's cell types (`liquidation`,
`acquisition`, `par`, `safe_par`), trains (the 8 unlimited), phases with `corporationSizes`, `layout` "pointy",
`bankStart` (the unlimited bank: −players' cash), `bankUnlimited`, `startingCash`, `loanValue`, `interest {min, max,
perStep, stepPct}`, `corporationSizes`, `tokensBySize`, `tokenCost`, `seedMoney` (null under volatility).

### 4.5 The shadow key: 1817's fields

v2's fields (`corps[sym].ipo` Ruby's `ipo_shares`: an unstarted corporation's 100%; `president` a player's id or
null; `players[].shares` signed) plus: `corps[sym].started`, `size`, `loans`, `zone`, `certs` ([id, percent, holder]
by index: Ruby's share ids, shorts' new ones included); `interest {fixed, rate, future}`, `loans_left`; `seed_money`
and `pyramid` (auction round); `auction {lot, bids [[player, price]]}` (the private, corporation or acquisition
auction up); `shorts {player: {corp: count}}`; `merger {converted, converts, tokens_needed, offering, acquired, offer,
buyer, start_prices}` (MR / AR); `cash_crisis`; `bankrupt`; `assignments {hex: [mine / ranch / bridge]}`. The Ruby
expression of each is in `key.rs`'s module doc; B writes Ruby's side (`lib/engine_shadow.rb`).

### 4.6 site_engine and site_replay

`site_engine` `state`, `keys`, `act`, `move`, `start`, `view` for 1817 (no new command). `site_replay --generate-1817
N [--steady] [--interject P] [--players n] [--rules-policy] [--seed s] [--moves m] --out dir`, `--restricted-check
--title 1817 <files>`, `--router-times [--at id,...] <files>`, `--authority <files>` (shared).

### 4.7 Packages and the title pack

- Packages: `$A/pkg/<commit>/` (`engine_rs.js`, `engine_rs_bg.wasm`, `engine_rs.d.ts`, `BUILD.json`, `site_engine`),
  `$A/pkg/current` the latest: **`207b16e7d108`** (the skeleton was `5897a0ea0a91`, then `04750fed379a`,
  `d7b89facac95`).
- Title pack: `$A/pack/title-1817.json` (living-board's `scripts/rust/titlepack.cjs --title 1817` unchanged, against
  :9301's Opal bundles, GETs only): 248 tile specs, 152 variants (3-12 players × the 16 rule subsets: `certLimit`,
  `companies`, `bankStart`), hexes with borders C10, D11; 700,632 bytes raw, 7,642 brotli. C commits it.

## 5. Own companies only, out of turn, dead ends (Caleb's decisions as built)

- **Menus = RESTRICTED.** 1817's generator has no fallback (unlike 1822's): RESTRICTED ⊆ RULES and the difference is
  exactly the cross-player trains and mergers (port §11.29), which the menu names in `othersLeftOut` at every position
  where Ruby's set has them (§8.2: named at every such position). Hostile acquisitions are the generator's unrestricted
  Acquire moves (both policies equal there).
- **`act` / `check` = RULES + the moves out of turn** (Ruby's sets). A cross-player train or merger posted by an Opal
  page or a bot is accepted and stored as the generator's wire.
- **Out of turn: offered** (Caleb's "offer what Ruby/Opal lets a player do out of turn"). The site's menu offers each
  player their own moves Ruby takes out of turn (§0). Not offered and refused: another player's pass that would decline
  an offer for its owner (Ruby takes it from anyone: 69 recorded in the scrape, all replay-only). Not offered but
  accepted (`check_move` takes the engine's whole out-of-turn list, `out_of_turn(RULES)`; Ruby takes them too, so its
  check is `equal`): passes that do nothing in an acquisition auction (a corporation's, a non-bidder's), which only add
  a log line. Ruby's turn checks are otherwise unchanged.
- **Dead ends**: the five of port §11.47 are refused with the engine's words; `deadEnd` in a menu is only the own-only
  rule's "The only moves left are deals with other players' companies, which this site doesn't offer" (none occurs in
  the fixtures or the generated games) or "No move is open to you here".
- **A corporation without a president.** Ruby lets anyone act for it (`active_players` is every player not
  bankrupt): a new corporation's home station (its auction just opened) and a bankrupt president's corporation finishing
  its operating turn. The site's menu gives the home station to the player who opened the auction, and the
  presidentless corporation's operating moves to every player not bankrupt (as Ruby; the first post wins); the
  authority takes them from any player, as Ruby does. Since §12 the home station is also the opener's turn where the
  site says who acts (`site_acting`): the server's `acting` (the authority's state) and the snapshot's `activePlayers`;
  the shadow key keeps Ruby's `acting` (every player), so Ruby's check is unchanged.

## 6. Programs

`program_merger_pass {corporations_by_round: {MR: [...], AR: [...]}, options: [] | ["disable_others"]}`: in the merger
round a pass for the corporation up when the program names it for MR; in the acquisition round a pass for the
offer's owner when the offered corporation is named for AR; with `disable_others`, a `program_disable` ("Other players
have acted and requested to stop") once another corporation has converted (MR) or been acquired (AR), unless the
program was just enabled. Dropped at a round change into a round that isn't MR or AR. The stock round's programs are
step 3a's with G1817's rules (above). On `1817_game_end_bankrupt` (10 merger-pass and 26 share-pass programs): 52 / 52
auto-action groups equal Ruby's recorded ones (passes, "Corporation B&A parred", "Other players have acted and
requested to stop").

## 7. Known gaps

1. **Runs: only the router's run.** A run drawn by hand, or another run of the same revenue, is refused "Only the best
   run can be posted for X in this title on this site (the auto-router's, $N)". On the fixtures 113 of 263 recorded
   runs are other runs than the router's (the router is never below a recorded run: port §11.39). An Opal page posts
   its own auto-route, which may be another equal run: refused.
2. **The router in the browser**: up to ~7-10 s at the densest scrape position (menu; autoRoute then cached), in the
   worker. Natively 1.8 s, up to ~12 s on a busy machine (port §11.42).
3. **Log lines**: Ruby's templates for the main beats only (auction bids and wins with seed money, corporation
   auctions, wins and starts, subsidiaries, passes, buys, redemptions, sales, shorts, loans, payoffs, interest, lays
   with location names, stations, runs with their strings, "does not run", withholds and payouts with their receivers,
   trains, discards, conversions, mergers and acquisitions in short form, liquidations, resets, price moves, phases,
   round headers). Missing or shorter than Ruby's: merger and acquisition settlement lines (share swaps,
   shareholders' settlement, golden parachute), the market's short closes, the Inventor's and the mines' income,
   tokens bought at sizing, the events' texts, the end-of-SR price moves' reasons. Not yet compared with Opal (C's
   goldens).
4. **Loan ids**: a stored `take_loan` names the generator's loan (the bank's last), where Ruby's pages post its
   first; Ruby takes any loan of the pool, the state is the same.
5. **B's Ruby side of the key's 1817 fields** does not exist yet (`key.rs`'s module doc lists each).
6. **`pass.consequence`** is the pass applied on a copy: a liquidation that comes later in the turn (the Loan window
   still to pass) shows only on the pass that ends the turn; `trainBuy.noTrainLiquidates` warns earlier.
7. **Colours** (for C, living-board `src/titles/palette.ts`): Ruby's 1817 colours that clash on the board (CIE76 ΔE):
   B&A #ef4223 / SR #e31f21 (9.4), H #bedef3 / PW #bec8cc (13.1), GT #e48329 / WT #e96f2c (13.3), Belt #f2a847 / GT
   (16.3); next A&A / DL&W (24.3), PSNR / R (26.0).
8. Not supported (`unsupported:`): 1817 with 2 or 7-12 players, 1817NA / WO / 18DE / 18USA (other titles).

## 8. Verification

Code head 207b16e (the package `$A/pkg/207b16e7d108` = `$A/pkg/current`; the generated batches and the timings ran on
04750fe, whose code differs only in `menu_players` and log lines, and were checked again on d7b89fa); the site fixtures are rl18xx-next
`public/fixtures/1817` (5 games: 15528 4p, 16281 4p, 16852 4p, 1817_game_end_bankrupt 5p volatility with programs,
20758 5p), vendored in `engine-rs/site/fixtures/g1817/`.

### 8.1 Replay

| Check | Result |
|---|---|
| The 5 site fixtures through the site layer (`g1817::tests::fixtures_replay_to_their_results`) | **5 / 5 to the end, results 5 / 5 equal** (1 final phase, 1 bankruptcy, 3 ended by hand) |
| The wasm package vs native (`scripts/site_engine/pkg_smoke.cjs --native`: replay, view, the key equal to `site_engine state`'s) | 5 / 5, key = native |
| Title pack vs StaticInfo (`$A/pack_check.cjs`: cert limit, bank start, currency, layout, corporations, companies, market with cell types, trains, phases, hexes; 3-6 players × the 16 rule subsets) | **640 / 640** |

### 8.2 The RESTRICTED-vs-menu comparison (the binding check)

`g1817::check` / `site_replay --restricted-check --title 1817`: at every position, the acting player's menu (out-of-turn
moves aside) against `g1817_legal_moves_with(RESTRICTED)` in both directions; every fact's action is a move and every
move has a fact; each other player's out-of-turn menu against the engine's out-of-turn list (the do-nothing auction
passes aside, §5); Ruby's set: RESTRICTED ⊆ RULES and the moves only RULES has = the menu's `othersLeftOut`.

| Set | Positions | Menu = RESTRICTED | Moves | Menu-only / engine-only | Facts outside moves / moves without a fact | Out of turn equal | Cross-player named | deadEnd |
|---|---|---|---|---|---|---|---|---|
| Fixtures (5) | 4,751 | **4,751** | 46,957 | 0 / 0 | 0 / 0 | 351 / 351 | 854 / 854 | 0 |
| Generated, own-only menus (64 games, §8.4) | 26,534 | **26,534** | 292,045 | 0 / 0 | 0 / 0 | 1,125 / 1,125 | 1,836 / 1,836 | 0 |
| Generated, Ruby's set (32 games, §8.4) | 13,231 | **13,231** | 156,219 | 0 / 0 | 0 / 0 | 624 / 624 | 898 / 898 | 0 |
| A first generated batch (96 games on ce44d3e) | 43,709 | **43,709** | 498,912 | 0 / 0 | 0 / 0 | 2,252 / 2,252 | 3,252 / 3,252 | 0 |
| The RL scrape (`human_games/scrape_2026_10/1817`, read in place, read only: the 477 games of 3-6 players; the 12 of 7-12 `unsupported:`) on 147cbd6 | 503,292 | **503,292** | 6,003,556 | 0 / 0 | 0 / 0 | 33,646 / 33,646 | 82,204 / 82,204 | 0 |

**Mismatches: none at the code head.** Two were found and fixed on the way, both a corporation without a president
(§5): the first cut had 49 fixture positions where a new corporation's home station was the engine's and no player's
menu (5897a0e → `menu_player`); the final generated batch (Ruby's set) had 6 positions where a bankrupt president's
corporation finished its operating turn (gen-1817-4027 @133-138: 15 engine-only moves) → `menu_players` (d7b89fa),
after which that batch is 13,231 / 13,231.

### 8.3 Recorded moves through the authority

`site_replay --authority` (each kept move decided at its position as `site_engine move` decides it, Rust's auto
actions against the recorded ones):

| Set | Moves | Accepted | Refused | Auto-action groups equal |
|---|---|---|---|---|
| Fixtures (5) | 4,748 | 4,635 | **113 runs** other than the router's (80 of equal revenue, 33 lower; none higher), nothing else | **52 / 52** |
| Scrape, first 33 games (the rest stopped for CPU) | 34,423 | 33,208 | 1,177 runs other than the router's; **2 passes** "may not act now": players' passes declining another player's offer (§5, replay-only) | **1,370 / 1,370** |

### 8.4 Generated games through the site layer

`site_replay --generate-1817 --steady --interject 0.2` (3-6 players in turn, the 16 rule subsets in turn, moves from the
site's menus or Ruby's set, moves out of turn interjected at 0.2, posted by `act`, the written JSON replayed):

| Batch | Games | Moves | Out of turn played | Cross-player accepted | Refused by `act` | Replays to the walk's key | Ends |
|---|---|---|---|---|---|---|---|
| Own-only menus | 64 | 26,534 | 232 | 0 | **0** | **64 / 64** | 48 bankruptcies, 11 dnf, 5 final phase; phases reached: 8 in 18 games |
| Ruby's set | 32 | 13,231 | 180 | 517 | **0** | **32 / 32** | 21 bankruptcies, 7 dnf, 4 final phase; 8 in 12 games |

(A first batch on 5897a0e-ce44d3e: 96 games, 43,709 moves, 679 out of turn, 539 cross-player, 0 refused, 96 / 96.)

### 8.5 The router's speed

| Where | Position | Time |
|---|---|---|
| Native (`site_replay --router-times`, load ~34) | 229015 @1766 (the scrape's worst) | router 1,787 ms, menu 1,924 ms, autoRoute after the menu 6.6 ms |
| | 248284 @2256 | 449 ms (menu 439) |
| | 226991 @2479 | 764 ms (menu 774) |
| wasm, development build (no wasm-opt), load ~45 | the same three | menu 9,501 / 1,454 / 3,035 ms; autoRoute after it 26 / 11 / 4 ms (cached); before the cache (5897a0e) autoRoute ran the router again: 6,868 / 1,276 / 3,911 ms |
| wasm, the published package (wasm-opt -Oz), load ~58 | the same three | menu 14,509 / 2,638 / 5,100 ms; autoRoute 70 / 22 / 11 ms; the game replayed to there 9.0 / 4.9 / 3.9 s; node's RSS 635-695 MB |
| wasm, the fixtures' 263 run positions (menu + autoRoute) | | dev build: p50 1, p90 6, p99 53, max 70 ms; the package at load ~58: p50 1, p90 9, p99 163, max 253 ms |
| `site_engine move` (load + replay + check + key) | the three dense positions (the recorded run, refused) | 3.2 s (194 MB), 0.66 s, 0.93 s |
| | 200 sampled fixture moves | p50 72, p95 191, max 280 ms (04750fe, load ~45); p50 127, p95 475, max 647 ms (207b16e, load ~55 with pytest beside it); 196 accepted, 4 runs refused |

The browser runs the engine in its worker, so the page never freezes; the timings above are on this machine's loaded
cores (the 1846 port's checks and these checks beside them). **Move timeout**: `ENGINE_RS_MOVE_TIMEOUT_1817` **25 s**
(UNICORN_TIMEOUT 30 − 5 in production; dev's 60 − 5 allows 55): the worst move measured is 3.2 s here, and the port saw
one router call take 12.2 s on a busy machine.

### 8.6 Sizes

| | raw | gzip -9 |
|---|---|---|
| `engine_rs_bg.wasm` (207b16e; step 4's 2030139: 2,557,896 / 919,013) | 3,124,028 | 1,119,873 (+201 KB) |
| `engine_rs.js` | 22,942 | 4,009 |
| `site_engine` | 10,475,976 | |
| `title-1817.json` | 700,632 | (brotli 7,642) |

## 9. Neutrality and the gate

At 147cbd6, 04750fe, d7b89fa and the code head 207b16e:

| Gate | Result |
|---|---|
| `cargo test --release --no-default-features --features python` (147cbd6) | **308 passed, 0 failed, 11 ignored**; the pins `neutrality::training_neutrality_1830_walks`, `_1867_walks`, `_1822_walks` and their determinism tests, `g1817::neutrality::training_neutrality_1817_walks`, `_1817_full_walks`, `_1817_legal_move_walks` and their determinism tests: all ok, unchanged; `map::tests::the_flat_walk_equals_the_reference_on_generated_1867_games` (G1's check) ok |
| `cargo test --release --no-default-features --features site` | 147cbd6: 364 passed, **1 failed** (`site::tests::g1867_two_players_and_grid_market_are_unsupported`: its `version()` titles list lacked 1817; updated in 04750fe); 04750fe: 365 passed, 0 failed, 14 ignored; d7b89fa and **207b16e: 366 passed, 0 failed, 14 ignored**; the same pins and G1's check ok in each |
| wasm32 checks `--features wasm,site-titles` and `--features wasm` | clean (147cbd6, d7b89fa; 207b16e: `wasm` checked, `wasm,site-titles` built by `build-site.sh`) |
| default `cargo check` | clean (147cbd6, d7b89fa, 207b16e) |
| `site/build-site.sh` (the wasm package `site,wasm,site-titles` + wasm-opt, `site_engine`) | 207b16e: built; `pkg_smoke.cjs --native` 5 / 5 key = native; the pack check 640 / 640 |
| `uv sync` + `pytest tests/ -q -x` in the worktree's venv (the wheel of ce44d3e: the default features compile no `src/site` code, and the edits outside it, E1 and E2, came before, so the head's wheel is the same) | **1,921 passed, 7 skipped, 2 deselected, 0 failed** (1:38:25 on cores shared with the 1846 port's gate and these checks) |

The pins hold at every commit by construction as well: E1 changes only the `site-titles` build (no pin runs there), E2
is visibility only, everything else is behind the `site` feature (the python build doesn't compile it) or test-only.
`src/neutrality.rs`, `src/g1817/neutrality.rs`, `map.rs`, `mcts*.rs` and the policy layouts are unchanged since 5649d7f.

## 10. For B, C and the training session

- **B**: `RUST_ENGINE_TITLES` / `ENGINE_AUTHORITY_TITLES` += 1817 on dev; `ENGINE_RS_MOVE_TIMEOUT_1817` 25 s (kept 5 s
  under `UNICORN_TIMEOUT`); the key's 1817 fields in `lib/engine_shadow.rb` (§4.5); `lib/titles.rb` 1817 a site title
  (3-6 players, the four rules), not a bot title; `round.name` as §3; Ruby's check compares 1817 runs by Ruby's own
  pricing (MRI prices 1817 runs: port §11.39). The package `$A/pkg/current`, the pin a branch commit.
- **C**: the hands on §4.3's new facts (`seed`, `pyramid`, `corpAuction`, `sizeChoice`, `subsidiaries`, `shorts`,
  `loans`, `payoff`, `interest`, `bridges`, `pass.consequence`, `mergerRound`, `reduceTokens`, `postConversion`,
  `acquisition`, `outOfTurn`, `deadEnd`, `othersLeftOut`, `mergerPass`), the plain list on `moves` for anything else;
  `Snapshot.g1817`; the pack `$A/pack/title-1817.json`; the colours (§7 7); confirm-first everywhere; only the router's
  run (`routes.routerOnly`).
- **Training session**: the three outside edits of §2 (E1 6276aa7, E2 55b2066, E3 in 5897a0e / ce44d3e); no rules
  change; the pins unchanged.

## 11. After package C's parity (2026-11-29)

Package C (living-board `rust-1817`, `test/rust/parity.cjs --title 1817` against the site's Opal snapshot over the 5
fixtures) found the board drew no laid track on Rust pages: 1817's `Hex#lay` names a laid tile by its definition
(`tile.name` "6") and the instance by `tile.id` ("6-0"), and the snapshot's `hexes[h].k` read the instance form from
`tile.name`, so every laid tile was keyed as its hex's preprinted drawing ("H9@2" for "6@2": no such drawing in the
title pack). The key (`key.rs`) was right.

| Commit | File | Function | Edit |
|---|---|---|---|
| 2a60d41 | `engine-rs/src/site/g1817/view.rs` (inside `src/site`) | `hex_states` | a laid tile (`g1817::track::tile_laid`) keyed by its instance id's name (`tile_name(tile.id)`, else `tile.name`); a hex not laid on as before |
| 2a60d41 | `engine-rs/src/site/g1817/view.rs` | `step_label` | Ruby's descriptions: the stock round's "Buy or Sell Shares" (Base `SELL_BUY_ORDER :sell_buy_or_buy_sell`; was "Buy and Sell Shares"), the Loan step's "Take Loans" unless it may pay off (`G1817::Step::Loan#description`; was always "Payoff Loans") |
| 2a60d41 | `engine-rs/src/site/g1817/tests.rs` | `laid_tiles_are_keyed_by_their_supply_name` | new test: every hex's key on the 5 fixtures' last positions |

No edit outside `src/site`; no rules change. The gate at 2a60d41: `cargo test --release --no-default-features --features
site` 367 passed, 0 failed, 14 ignored (the new test with them); `--features python` 308 passed, 0 failed, 11 ignored (the
1830, 1867, 1822 pins and the three 1817 pins, G1's check: all ok, unchanged); the wasm32 checks (`wasm,site-titles`,
`wasm`) and default `cargo check` clean; `pytest` not re-run (the default and python builds compile no `src/site` code:
the wheel is ce44d3e's, as §9 says). Package: `site/build-site.sh` →
`/tmp/claude-1000/-home-revys-workspace/252285c2-5545-52b0-bcda-165a3e4e9ceb/scratchpad/site1817/c/pkg/2a60d416bd1b`
(engine_rs_bg.wasm 3,124,248 bytes, gzip 1,120,295; `version()` titles 1830, 1867, 1822, 1822CA, 1817). B's pin should be
2a60d41 or later.

## 12. After the verification (2026-11-29)

The verification (an integration of the three packages: RL_18xx `verify/site-1817-int` b8f68d6, rl18xx-next
`verify/rust-1817-int`) found the branches apart and three things to fix here. Everything of this section is inside
`src/site` (and this doc): **no edit outside `src/site`, no rules change in `src/g1817`**, nothing for the training
session's list beyond §2's E1-E3.

**One branch.** `site/engine-rs-1817` was fast-forwarded to the verification's integration `b8f68d6`: package B's three
`src/site` commits, found by rl18xx-next's checks on `site/engine-rs-1817-key`, cherry-picked onto `6c81548` (package
C's `2a60d41` and its docs). Their changed lines are the originals' line for line (`git show` +/- lines; `b787c8c` and
`b8f68d6` patch-id equal, `54cf818` differs from `7d33eca` only in a hunk's context, `tests.rs` having 2a60d41's test
above it).

| Commit | Was (on `site/engine-rs-1817-key`) | File | Function(s) | Edit |
|---|---|---|---|---|
| 54cf818 | 7d33eca | `src/site/g1817/apply.rs`, `key.rs`, `tests.rs`; `src/site/game.rs` | `apply::after_free_action` (new); `key::priority`; `SiteGame::process_next` / `apply` (the call for a message or a log action) | the key and state as Ruby's after actions the engine doesn't process (Ruby's operating round's `after_process` for a message: the cash crisis's start), the key's priority at a game ended by hand |
| b787c8c | 590427c | `src/site/g1817/apply.rs`, `tests.rs` | `apply::records` (the operating history) | a corporation whose turn starts with its dividend skipped (`Dividend#skip!`) |
| b8f68d6 | 1d9581f | `src/site/g1817/mod.rs`, `key.rs`, `tests.rs`; `src/site/authority.rs` | `g1817::ruby_current_entity`, `finished_acting` (new); `key::priority`; `authority::finished_acting`'s 1817 arm | a finished game's acting and priority as Ruby's (its Message step blocks once the game is over and names the round's player at its index) |

**The verification's findings, and what each became:**

| # | Finding | What was done |
|---|---|---|
| V1 | No branch carried everything verified: rl18xx-next pinned `1d9581f` (without 2a60d41: Rust pages drew no laid track), this branch lacked B's three commits, the client was only on living-board | this branch = b8f68d6 + the fixes below; rl18xx-next `next/rust-1817` re-pinned to this branch's head and `client/` pulled from living-board `rust-1817` (rl18xx-next ENGINE_RS.md "1817, the verification's fixes") |
| V2 | §0 and §5 said the passes that do nothing in an acquisition auction are refused; the authority and `WasmGame#check` take them (`check_move` matches the engine's whole out-of-turn list, `out_of_turn(RULES)`), as Ruby does, and the stored pass adds a log line only (Ruby's check `equal`) | docs only: §0 and §5 corrected (left out of the menus, accepted). Unchanged code: the menus leave them out (`act::out_of_turn_offered`), the authority takes them. rl18xx-next's R12 comment corrected likewise |
| V3 | A new corporation's home station (placed as its auction opens, the corporation without a president while others may still bid) went only to the opener's menu, while the server's `acting` and the snapshot's `activePlayers` were Ruby's every player: every seated player's page said "Your turn", the others with an empty hand, and every one was sent a turn notice (25 times in one game) | **309bd8d**, below: the site says the opener acts there; the shadow key keeps Ruby's `acting`; the authority still takes the move from anyone |
| V8 | Confirmed known gaps: only the router's run can be posted (R10: 115 of 115 refused fixture actions are runs); the hand can take seconds to come at the densest positions in the browser (in the worker: the page never freezes), never below the record | unchanged (§7 1, 2) |

(V4-V7 were rl18xx-next's and living-board's: the lobby's seat range, the bank tray's "IPO none" sentence, the "New
here" note's loans gap, a harness's count; rl18xx-next `docs/rl18xx-next/ENGINE_RS.md` "The verification's findings,
1817", living-board `docs/RUST_ENGINE.md` §12.5.)

**309bd8d** (inside `src/site`):

| File | Function | Edit |
|---|---|---|
| `src/site/g1817/mod.rs` | `site_acting` (new) | `Some(menu_players)` where it differs from Ruby's `active_players`: the active step is `HomeToken` in a stock round and its corporation has no player (its auction still open); `None` elsewhere |
| `src/site/g1817/mod.rs` | `site_active_players` (new) | `site_acting`, else `active_players` |
| `src/site/g1817/view.rs` | `snapshot`'s `activePlayers` | `site_active_players` (was `active_players`) |
| `src/site/authority.rs` | `state` | 1817, game not over: `acting` = `site_acting` where it is `Some`, else the key's (was always the key's); every other title and field unchanged |
| `src/site/g1817/tests.rs` | `a_new_corporations_home_station_is_the_openers_turn` (new) | at every fixture position: the state's `acting` = the key's except where `site_acting` is `Some`; there (49 positions) the step is `HomeToken`, the key's `acting` is Ruby's (every player), the state's and the snapshot's are the one player the menu gives the home station to, the others' menus have none, and the authority takes the station |

Not changed: the shadow key (`key.rs`: Ruby's `acting`), `ruby_active_players` and `actors` (Ruby's `valid_actors`:
a non-opener's post of the station is taken, as Ruby takes it, and is "for others" as before), the bot view's `acting`
(Ruby's), `menu_players`. Where the auction's opening bid wins at once the corporation has its president already
(Ruby names the winner, as the site always did): no change there.

**The gate at 309bd8d** (`taskset -c 24-31,56-63 nice -n 19`, no GPU, load 40-55 with the 1846 port's checks beside it):

| Gate | Result |
|---|---|
| `cargo test --release --no-default-features --features python` | **308 passed, 0 failed, 11 ignored**: the pins `neutrality::training_neutrality_1830_walks`, `_1867_walks`, `_1822_walks` and their determinism tests, `g1817::neutrality::training_neutrality_1817_walks`, `_1817_full_walks`, `_1817_legal_move_walks` and theirs: ok, unchanged; G1's `map::tests::the_flat_walk_equals_the_reference_on_generated_1867_games` ok |
| `cargo test --release --no-default-features --features site` | **370 passed, 0 failed, 14 ignored** (2a60d41's 367 + B's two + the new test); the same pins ok |
| wasm32 `--features wasm,site-titles` and `--features wasm`; default `cargo check` | clean |
| `site/build-site.sh` | the package `/tmp/claude-1000/-home-revys-workspace/252285c2-5545-52b0-bcda-165a3e4e9ceb/scratchpad/site1817/f/pkg/309bd8daf909` (`engine_rs_bg.wasm` 3,125,270 bytes, gzip 1,120,090); `pkg_smoke.cjs --native` on the 5 fixtures: 5 / 5, key = native |
| `uv sync` + `pytest tests/ -q -x` in the worktree's own venv | **1,921 passed, 7 skipped, 2 deselected, 0 failed** (1:03:14) |

**Checks of the fix** beyond the test: the RESTRICTED-vs-menu test over the fixtures unchanged (`menu_players` is
untouched); rl18xx-next's `authority_replay.rb` over the 5 fixtures (5,338 actions; its Ruby state now
`Corpus.site_acting_ids`, Ruby's `active_players_id` but the stock round's `last_to_act` at an open auction's home
station): no state difference, the key equal but the old unpriced runs' revenues, 115 refusals all R10; its specs 530 /
0 in four modes; living-board's `parity.cjs --title 1817`: `homeTurn` 49 / 49, snapKnown 4,756 / 4,756; a live 3-player
game on a scratch stack (game 14) to 375 moves with the server's `acting` equal to the players with a move at every
position, and at its home station only the opener's page saying "Your turn".

## 13. On the dev site, and one fix (2026-11-30)

**The dev site :9301 runs 1817 on engine-rs since 2026-11-30 05:40 UTC**, on this branch's `a5566ce` (rl18xx-next
`526a50f`: `next/rust-1817` merged, `client/` = living-board master `4019b8b`; rl18xx-next `docs/rl18xx-next/CLIENT.md`
§27 has the switch and every check): `ENGINE_AUTHORITY_TITLES` and `RUST_ENGINE_TITLES` `1830,1867,1822,1822CA,1817`,
people only. Its Ruby check found one difference the documented classes don't cover, fixed here (`1e2953e`, inside
`src/site` only: **no edit outside `src/site`, no rules change in `src/g1817`**, nothing for the training session's list
beyond §2's E1-E3).

**The finding** (:9301 game 1319 of the test users, five_shorts + modern_trains, @811; Ruby's check `autos_differ`):
Player 1 (56) opened A&A's auction at $115 (808, its home station 809); Player 4 (59), the bidder to act, turned on
`program_share_pass` (810) and then had their corporation R redeem a share instead of bidding (811). That corporate
action passes them out of the auction (Ruby's log at 811: "lbfb_p3 passes on A&A", then "lbfb_p2 wins bid on A&A",
"pars A&A"), both engines alike: the move itself was equal. The auction is won and A&A parred **within** 811, and Ruby's
`win_bid` Par takes the move's id (`action.id = current_action_id`), after the program: Ruby's Programmer disables the
share pass (`program_disable`, "Corporation A&A parred") where the site passed for 59 (and so 59's turn ended). The
site's Programmer history tracked the par of an auction settled within one move only for a bid or a pass.

| Commit | File | Function | Edit |
|---|---|---|---|
| 1e2953e | `src/site/g1817/apply.rs` | `apply` (the `won` passed to `programs::observe`) | an auction settled and its corporation parred and sized within one move is looked for after **any** move of a stock round (a corporation started by it that wasn't before), not only a `CorporationBid` or a `Pass`: the winner's par is tracked with the move's id, as Ruby's `win_bid` |
| 1e2953e | `src/site/tests_authority.rs` | `fixture` (a new arm), `an_auction_settled_by_a_corporate_action_stops_a_share_pass_program` (new) | the dev game cut before 811 (`site/fixtures/g1817_gen/dev-1319-811.json`: the dev site's test users' game, the players renamed Player 1-4, no user data): the authority's auto action is Ruby's `program_disable` with its reason (`pass` before the fix: the test fails on `a5566ce`'s `apply.rs`) |

**The gate at `1e2953e`** (`taskset -c 24-31,56-63 nice -n 19`, no GPU, load ~50 with the 1846 port's checks and the
dev site's checks beside it):

| Gate | Result |
|---|---|
| `cargo test --release --no-default-features --features site` | **371 passed, 0 failed, 14 ignored** (309bd8d's 370 + the new test) |
| `cargo test --release --no-default-features --features python` | **308 passed, 0 failed, 11 ignored**: the pins `neutrality::training_neutrality_1830_walks`, `_1867_walks`, `_1822_walks` and their determinism tests, `g1817::neutrality::training_neutrality_1817_walks`, `_1817_full_walks`, `_1817_legal_move_walks` and theirs: ok, unchanged; G1's `map::tests::the_flat_walk_equals_the_reference_on_generated_1867_games` ok |
| wasm32 `--features wasm,site-titles` and `--features wasm`; default `cargo check` | clean |
| pytest | not run again: the default and `python` builds don't compile `src/site` and the test data isn't in the wheel (§9's reasoning, as for 2a60d41); 309bd8d's run stands (1,921 passed, 0 failed) |

`src/neutrality.rs`, `src/map.rs` and `src/g1817/*` are unchanged (`git diff a5566ce 1e2953e` names the two `src/site`
files and the test data only). The dev site re-pinned to this branch's head and the checks after it: rl18xx-next
CLIENT.md §27.


## 14. Caleb's rules decisions (2026-12-01): the no-cap auction kept, the printed cap as an option

Branch `rules/raw-1846-1817` (RL_18xx worktree `.claude/worktrees/raw-1846-1817`, with 1846's: `SITE_ENGINE_RS_1846.md`
§15), from `site/site-polish-1` 05fd367; the engine side, every item's rule, commit and test:
`RUST_PORT_1817_1871_1846.md` §11.48. What the site layer adds (`src/site/g1817` only):

| Item | The site |
|---|---|
| D4, rules 4.2 as an option | **A new optional rule, `capped_private_bids`, "Private bids capped at face value"** (the title's `OPTIONAL_RULES`; the start log names it). The auction lots carry **`cap`** (the face value, or null) and `maxBid` stops at it; the menu's **`bidCap`** words; snapshot `g1817.options.cappedPrivateBids`; a bid above face posted: "No bid may exceed <Name>'s face value of $<V> (1817 rules 4.2; this table caps private bids at face value)". Default (no rule): Ruby's no cap, unchanged |
| D5 | no change here: `five_shorts` is the printed base rule, its wording the server's ("Five shorts (printed base rule)") |
| D6a, rules 8 | the game's result (`g.result()`, the key's `result`) leaves the privates out; the players' `value` stays Ruby's `Player#value` |
| D6b, rules 7.4 | a bankruptcy posted while selling could still cover the debt: "<Player> can still cover the $<N> owed by selling shares: a player goes bankrupt only after selling all the shares possible (1817 rules 7.4)" (`act::printed_rule_refusal`); the menus offer it only once no sale can |
| D6c, rules 7.4 | snapshot `companies[]` of a bankrupt player's private in the open market: `owner` null, **`market: true`, `inert`** words; the key's `companies.<SYM>` is `market` (Ruby's: the bankrupt player) |
| D6d, rules 7.1 | a merger with another president's corporation posted: "<CORP> may not merge with <OTHER>: the presidents of both companies must agree to a merger (1817 rules 7.1), and this site has no step for the other president's consent; only a merger of two of your own corporations is taken" (the menus already left them out; `othersLeftOut` no longer names them, as Ruby's set -- the generator's `"rules"` -- no longer has them) |

**Tests** (`src/site/g1817/tests.rs`): `rules_4_2_capped_private_bids_in_the_hand_and_the_authority` (both ways: the
lots' `maxBid` and `cap`, `bidCap`, a bid above face refused or taken, the snapshot's option);
`rules_7_4_and_7_1_refusals_in_the_authority` (every fixture position where a player in a cash crisis could still sell
enough, or another president's corporation is mergeable: the posted move refused with the rule's words).

**Later commits**: 5687b1f (the results: the players' current values while the game runs -- Ruby's `result`, which
the key compares at every position -- and the final scores without the privates once it has ended; found by
rl18xx-next's specs), a6508bf (the bankruptcy's menu fact `companiesToMarket` and words), 90100a7 (under the cap, who
stays in an auction is Ruby's -- the cash -- so a bidder the cap stops passes and Ruby's check stays `equal`; found on
:9301, game 1337).

**On the dev site** (rl18xx-next CLIENT.md §37): tables 1336 / 1340 (no rule: a $45 bid for a $40 private taken) and
1337 / 1341 (`capped_private_bids`: the hand's bids stop at face value, $45 refused with 4.2's words -- Ruby's check
`raw_1817_bid_cap` -- $40 taken, the other two bidders' only move a pass; every other Ruby check row `equal`).

**The gate** at the code head: RUST_PORT_1817_1871_1846.md §12.53.
