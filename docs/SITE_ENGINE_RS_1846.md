# The site on engine-rs: 1846 (package A, the engine site layer)

*Today (2026-12-25; dates Pacific): merged into master (2026-12-01), on production since 2026-12-01, with bots since
2026-12-19 (3-5 players, no optional rule; `docs/advisor_and_bots.md`). The status below is of the day it was
written.*

Status: **package A built, 2026-11-30; the verification's findings fixed, 2026-12-01 (§14)** (branch `site/engine-rs-1846`, RL_18xx worktree
`.claude/worktrees/site-engine-1846`, from `site/engine-rs-1817` 669c551 with `port/g1846` efc59a2 merged; nothing
pushed, nothing merged into master). Base 1846 joins 1830, 1867, 1822, 1822CA and 1817 on the site's Rust engine:
human play only (no bot seat; `BOT_TITLES` unchanged), 3-5 players, `first_ed` or `second_ed_co` (not both). This is
the record of what was built: the commits, every edit outside `src/site` function by function, the API for packages
B (server) and C (client), the receivership's automatic run, the blind draft's hiding, the printed-rule choices, the
verification, the RESTRICTED-vs-menu comparison, the router's timings, and the gaps.

Read with: `docs/RUST_PORT_1817_1871_1846.md` (§8 1846, §8.5 the site layer, §8.8 R13-R17, §12 the port log, §12.52
the final record), `docs/SITE_ENGINE_RS_1817.md` (the template; its §12-§13 findings were kept in mind: one branch,
the acting lists, the lobby range from engine-rs, Ruby's words, the title pack's notes), `docs/SITE_ENGINE_RS_1822.md`.
Scratch: `$A=/tmp/claude-1000/-home-revys-workspace/252285c2-5545-52b0-bcda-165a3e4e9ceb/scratchpad/site1846/a`.
Every build, test and sweep ran under `taskset -c 24-31,56-63 nice -n 19`, no GPU (`CUDA_VISIBLE_DEVICES=`).

---

## 0. In one page

| Question | Answer |
|---|---|
| What the site plays | `1846` (base, Ruby `G1846`), **3-5 players** (Ruby's PLAYER_RANGE), the optional rules `first_ed` ("1st Edition Private Companies") or `second_ed_co` ("Guarantee 2E and C&O"), **not both** (Ruby's MUTEX_RULES: "Cannot guarantee 2nd Edition companies if using 1st Edition"). Ruby's seed (`settings.seed`, else the id's digits): the deck's shuffle, the removals, the draft's redraws. "1846 2p Variant" (a separate title) and the `two_player` rule: `unsupported:`. |
| Own companies only | Menus = the generator's own-only moves (Ruby's set, `RULES`, less the cross-player ones: a train from a corporation another player presides, a private or minor another player owns; exactly the generator's RESTRICTED filter), **no fallback** to Ruby's set (`deadEnd`, `othersLeftOut`, as 1822 / 1817). `act` / `check` take Ruby's set, so an Opal page or a bot posting a cross-player move is accepted, as Ruby accepts it. |
| Held-back moves (printed rules) | Moves the generator holds back only because Ruby's game stops after them (a sale into the stock round's close cell, an emergency sale into Ruby's `must_spend` dead end, a player's sale of a receivership corporation's shares that Ruby's menu leaves out, a stock-round move into a recorded Ruby dead end): **accepted when posted** (the engine goes on by the printed rules), offered in a menu only when nothing else is (flagged `heldBack`). §5. |
| Receivership | **The run is automatic** (Caleb's decision): the move that brings a corporation in receivership to its Route step carries the router's best run as an auto action the site makes itself; no player is asked (the site's acting list is empty there); replayed like 1822's automatic moves. Everything else Ruby does for it (the withhold, the cheapest train, the skipped steps) is the engine's. §6. |
| The blind draft | Views and menus hide what Ruby hides (`DraftDistribution#visible?` / `players_visible?`): no company names its owner while the draft runs, no player's companies (Ruby's `Player#companies` fill when it settles), no deck (its size only); the chooser's menu alone has their offered cards with prices, their own picks and the last company's forced rule; the board's step names no company for a pick. After the draft, the normal public state. §7. |
| Ruby's dead ends | The engine follows the printed rules (port §12.52's nine): refused where the printed rules refuse (the draft's overspend, a bankruptcy while another step blocks, Little Miami's first lay no second can complete), gone on from where they allow (the close cell, the stale memo, `must_spend`, the receivership without a route); never a crash. |
| Runs | The router's only, the same trains over the same stops (two unrun trains of a type paired either way), stored in a form Ruby rebuilds as the router's run with G1846's `revenue_str` (paid stops plain, visited ones not paid in brackets, " + Boomtown / Meat-Packing / Port / E/W / Mail Contract"). |
| Programs | Step 3a's Programmer for 1846's stock round (`program_share_pass`, `program_buy_shares`; Base `normal_pass?`, `corporation_secure_percent` 50, G1846's `SELL_AFTER :p_any_operate` in the par shenanigan). |
| Verification | 12 / 12 site fixtures replay to their results and end reasons; menus = RESTRICTED at **3,179 / 3,179** fixture positions and at all **1,490,037** positions of the scrape's 4,180 games (the 143 others: the receivership's automatic run; §8.2); recorded moves through the authority (§8.3); generated games through the site layer 0 refused, all replay to their keys (§8.4); wasm = native on the 12 fixtures; title pack = StaticInfo 90 / 90. |
| Router | Native: mean 0.7 ms a call over the 20 largest scrape games' 1,225 runs, worst 26 ms; wasm §8.5. |
| Edits outside `src/site` | E1 the merge's `rules_titles` (one body), E2 `g1846_legal_moves_split` and E4 `g1846_has_legal_move` (`src/g1846/legal.rs`: the generator's lists unchanged; E4 a performance fix, a pair company's first lay cost minutes a position), E3 site tooling (`bin/site_replay.rs`), test data. No rules change in `src/g1846`. §2. |
| Neutrality | 1830, 1867, 1822 pins (`src/neutrality.rs`), the three 1817 pins, the three 1846 pins and G1's check unchanged at every commit; the gate passed at the head (§12). |

---

## 1. Commits

| Commit | What |
|---|---|
| d19b1a3 | merge `port/g1846` (efc59a2) into `site/engine-rs-1846`; the one conflict, `title/mod.rs` `rules_titles`: one body `[&g1817::G1817, &g1846::G1846]` (**E1**) |
| 1b85575 | **E2** (outside `src/site`): `g1846_legal_moves_split` (the generator's moves before its fallbacks), `g1846_legal_moves_with` unchanged in behaviour |
| a82621d | test data: the site's 12 fixtures (`engine-rs/site/fixtures/g1846/`) |
| f7bb741 | the 1846 site layer, first cut (`src/site/g1846/*`), the shared entry points' dispatch |
| b38f9b5 | **E3** site tooling (`bin/site_replay.rs`): `--restricted-check --title 1846`, `--generate-1846`, `--router-times` for 1846 |
| 68cb290 | test data: a generated game with receivership runs (`engine-rs/site/fixtures/g1846_gen/gen-1846-5.json`) |
| 8485e52 | runs with identical trains paired either way; an auto-made program's time in the shenanigan check; the menus' reserved and teleport stations, the minor's train words, the president-sold rule; minors' float percent; the receivership and own-only tests |
| 724fd89 | the operating history of operators passing their whole turn in an operating round a move starts (found by Ruby's key comparison, §8.1) |
| 6f0f4c3 | log: the Steamboat's skip in Ruby's words, a price move's steps, a skipped dividend's "does not run" and the receivership's trainless line |
| e9f7775 | tests: held-back moves taken when posted (the port's regression walks), a receivership without a route |
| 3d9970d | the operating history reads the operators a move passed in the round's order after it (`recalculate_order` may reorder the ones after the operator up) |
| 90f464c | **E4** (outside `src/site`): `g1846_has_legal_move`; `g1846_pair_completes` asks it instead of building the whole list (found by the scrape check: 258074 @120 took over a minute a position) |
| (this) | this record |

## 2. Every edit outside `src/site`, function by function (for the training session)

| # | Commit | File | Function(s) | Edit |
|---|---|---|---|---|
| E1 | d19b1a3 (the merge) | `engine-rs/src/title/mod.rs` | `rules_titles` | the merge's one conflict: 1817's branch had one body `[&g1817::G1817]` (its E1), `port/g1846` two cfg arms (`[G1817, G1846]` / `[]` under `site-titles`); resolved to **one body `[&g1817::G1817, &g1846::G1846]`** for every build, the doc comment naming both site docs. `all_titles` (the RL registry), `is_registered`, `resolve` unchanged: only the browser's `site-titles` wasm build now constructs 1846 too |
| E2 | 1b85575 | `engine-rs/src/g1846/legal.rs` | `g1846_legal_moves_split` (new, `pub(crate)`), `g1846_legal_moves_with` | the body of `g1846_legal_moves_with` up to its two fallbacks moved into `g1846_legal_moves_split`, which returns (the moves offered, the held-back moves); `g1846_legal_moves_with` calls it and applies the same two fallbacks in the same order (RESTRICTED in the operating round with nothing offered → Ruby's set; nothing offered → the held-back moves). Behaviour identical (the 1846 legal-move-walk pin, which compares the lists move by move, unchanged). Why: the site's menus have no cross-player fallback and take a posted held-back move, so they need both lists |
| E4 | 90f464c | `engine-rs/src/g1846/legal.rs` | `g1846_has_legal_move` (new, `pub(crate)`), `g1846_pair_completes` | **performance only**: `g1846_pair_completes` (a pair company's first lay is offered only if the company then has a move) built the pending pair's whole move list (`!g1846_legal_moves_with(policy).is_empty()`), each of its moves checked on a clone, for every first lay; a corporation holding Michigan Central, Ohio & Indiana and Little Miami made each position of its turn cost minutes (the scrape's 258074 @120: over 60 s for one menu; the first scrape check stalled there). `g1846_has_legal_move(policy)` walks the same candidates with the same checks (`g1846_move_check`, `g1846_pair_completes`) and the same fallback (a policy other than RULES in the operating round: Ruby's set), returning at the first move that passes (usually the pair's pass): the same boolean (a held-back move counts, as the list offers it when nothing else is), so the lists are identical (the 1846 legal-move-walk pin compares them move by move: unchanged); 258074 @120 now 0.14 s, the whole game's check 12.7 s |
| E3 | b38f9b5 | `engine-rs/src/bin/site_replay.rs` (the `site` feature's own binary, site tooling) | `main` | flags `--restricted-check --title 1846`, `--generate-1846 N [--steady] [--rules-policy] [--players n]`; `--router-times` takes 1846 games too |
| (data) | a82621d, 68cb290 | `engine-rs/site/fixtures/g1846/*.json` (rl18xx-next `public/fixtures/1846`; four hotseat fixtures' players numbered 1..n, README), `engine-rs/site/fixtures/g1846_gen/gen-1846-5.json` (generated, no user data) | | test data read only by `src/site/g1846/tests.rs` |

No `site_rules` branch, no record hook in `src/g1846` (the site layer observes the records), **no rules fix** (none was
found: every fixture replays as the port left it, and the scrape's checks found nothing in the engine). Nothing touches
policy layouts, `mcts*.rs`, the encoder, `action_index.rs`, `src/rl`, `src/neutrality.rs`, `src/g1817/**`,
`src/g1846/neutrality.rs`, `map.rs` (G1's reference walk and its check unchanged), Python or Ruby. Inside `src/site` but
shared with the other titles: the dispatch arms (`mod.rs` `TITLES`, `game.rs`, `view.rs`, `menu.rs`, `shadow.rs`,
`authority.rs`, `details.rs`, `programs.rs`), `programs.rs`'s 1846 arms (`stock_turn`, `owner`, `percent_of`,
`sale_timing`, `shenanigan`'s par and bigger-certificate checks, the new `should_stop_1846`) and the version test's
titles; 1830, 1867, 1822, 1822CA and 1817 keep their paths (every earlier site test passes unchanged).

## 3. What the site layer does (`src/site/g1846/*`)

| Module | |
|---|---|
| `mod.rs` | title `1846`, 3-5 players, the two rules (`table_problem`: the count, an unknown rule, `two_player`, both rules); the active step and entity, Ruby's step class names and round names ("Draft Round", "Stock Round", "Operating Round"; short DR / SR / OR); `active_players` (Ruby's: the entity's player, else every player not bankrupt), `menu_players` (a receivership corporation's Route step: nobody; its discard: every player not bankrupt, as Ruby), `site_acting` (§6), `receivership_run`, Ruby's actions, members (`@corporations` in play), `listed` (the corporations and minors of the game, the GREEN removals left out), the end reason, the run's prices, the bot view |
| `apply.rs` | one engine action and the records around it: the raw `share_price` / `percent` set on the engine first (an issue's price, the receivership certificate), operating history (each operator's dividend: an action, a minor's half pay or a receivership's withhold inside its run, `Dividend#skip!`'s withhold of nothing, also for operators whose whole turn passed inside a move), players' values at each finished round (the draft's "DR" too), the programs each new round drops, the turn in progress, the companies' and share holders' order, the Programmer's history, last runs and lays, the log |
| `act.rs` | the authority's check: Ruby's set and the held-back moves (§5), compared on what decides a move; `cross_player` (the own-only rule); `checked_run` (the router's run; identical trains paired either way) and `revenue_strs` (G1846#revenue_str); `router_action` (the run as stored); `router_run` (one router call a position) |
| `autos.rs` | the receivership's automatic run (§6) and the Programmer (`stock_programs`) |
| `menu.rs` | RawMenu (§4.3) |
| `view.rs` | the Snapshot + `g1846`; StaticInfo's engine part; round info, Ruby's step and pass descriptions; details (last run, tiles, liquidity, the Auto tab); the draft's hiding (§7) |
| `key.rs` | the shadow key: v2 + 1846's fields (§4.5; the Ruby expression of each in the module doc) |
| `log.rs` | Ruby's templates for the main beats (§9 gaps) |
| `generate.rs`, `check.rs` | generated games (own-only menus or Ruby's set, steady picks); the RESTRICTED-vs-menu check |

## 4. API additions (for B and C)

### 4.1 Version

`titles` = `["1830","1867","1822","1822CA","1817","1846"]`; api 3 and key 2 unchanged; WasmGame's methods unchanged.
`SiteGame::load` refuses `unsupported:` 1846 with fewer than 3 or more than 5 players ("2 players"), `two_player` ("the
1846 2p Variant"), any other rule ("optional rule X"), and both rules together ("optional rules first_ed and
second_ed_co together (Cannot guarantee 2nd Edition companies if using 1st Edition)"). For the lobby (B): 1846's
range is `g1846::PLAYERS` = (3, 5), its rules `g1846::RULES`.

### 4.2 Snapshot

- `activePlayers`: Ruby's `active_players`, but empty at a receivership corporation's Route step (`site_acting`, §6).
- Shared fields with 1846's meanings: `players[].companies` Ruby's `Player#companies` (empty during the draft);
  `corps[]` the corporations in play at the start (closed ones `closed: true`) and the minors MS, BIG4 (`type`
  "minor" / "major"), with `receivership`, `ipoPct` (the treasury's percent: "Treasury", G1846's `ipo_name`),
  `poolPct`, `par` (the market price once parred: `always_market_price`), `trains[].obsolete`; `companies[]` in Ruby's
  `@companies` order without the Pass cards, `owner` null for every company while the draft runs; `hexes[h].asg` (SC,
  MPC, BT), `hexes[h].res` (`[[city, [reservation...]]]`: a corporation's reserved slot, C&WI's) and `hexes[h].ic` (the
  names of the icons on the hex's tile now, Ruby's `hex.tile.icons.map(&:name)`: §16); `round.label`
  "Operating Round 2.1 (of 2)"; `trainLimit` the phase's; `bids`, `auction` empty.
- **`g1846`**: `draft {chooser, deckSize, drawSize, picks {player: count}, lastCompany {sym, name, price, value, floor,
  forcedAt} | null}` (during the draft; §7), `removedCompanies [{sym, name}]`, `removedCorporations [{sym, name,
  home}]` (their homes hold a blocking token), `certLimit`, `corporationsInPlay`, `receivership [sym]`,
  `emergencyIssued`, `minors {MS|BIG4: {owner (hidden in the draft), cash, trains, token, home, closed, floated}}`,
  `assignments [{company SC|MPC|BT, name, bonus, perIcon, hexes, corps, owner, closed, removed}]` (the bonuses outlive
  the companies until the 6-train), `steamboatBlocks`, `pairedLay` (a company between its two lays), `firstOrAscending`
  (OR 1.1: ascending price), `operatingRounds`, `lastSoldPrice`, `lastIssuedPrice`, `options {firstEd, secondEdCo}`.

### 4.3 RawMenu

Every move also in `moves: [{type, action, range | null, heldBack?, forfeitsPair?}]`; `step` the step's Ruby class;
`deadEnd` when the player has no own-only move; `othersLeftOut [{kind train / company / minor, sym, from?, owner,
ownerName}]`; `pass {action, consequence?}`. 1846's facts (port §8.5, decision by decision):

| Decision | Fact |
|---|---|
| Draft: take one of the offered cards (blind); pass on the last company | **`draft {offered [{sym, name, price, value, pass (a Pass card), minor, treasury, affordable, action}], mine [{sym, name, price}] (the chooser's picks so far), committed, cash, deckSize, drawSize, lastCompany {sym, name, price, afterPass, floor, passForcesNext, next {id, name, cash}, passAction, words}, blind: true}`** (the chooser's menu only; a card the chooser can't pay for on top of their picks has no action: the printed rules, port §12.52 dead end 2) |
| Par, buy (treasury at market), sell (blocks), pass; the receivership certificate | `par [{corp, name, cash, floatPercent 20, presPercent 20, sharePercent 10, home, subsidy (IC), prices [{price, cost, action}]}]`, `buy [{corp, kind Treasury / market, percent, price, presidentsCert, becomesPresident, receivership {chargedAs 10, words}?, heldBack?, action}]`, `sell [{corp, percent, price, sale {priceFrom, priceTo, left, cellFrom, cellTo, pres {kind none / keep / pass / receivership}, closes}, heldBack?, words?, action}]`, `turn {bought, sold, mustSell, certs, certLimit, didBuy, sellBeforeBuy}` |
| The Steamboat at OR start; MPC, Boomtown, a corporation's Steamboat | **`assignments [{company, name, owner, orStart, current {hex, corp}, targets [{kind hex / corporation / minor, target, name, bonus (words), action}], skip}]`** |
| Company lays: MC / O&I (two together), LSL, Little Miami; the forfeit | `tileHexes`, `abilities [{company, name, owner, hexes, pair, paired, desc}]`, **`pairedLay {company, name, corp, hexes, pass, othersForfeit, words}`** while a pair's second lay is due; each other move `forfeitsPair: <company>`; the pair's pass `consequence {words, forfeitsPair}` |
| Stations: the corporation's (reserved, teleport), C&WI's | `tokens [{hex, city, cities, price, reserved, special {words, price, teleportPrice, teleport}?, via (C&WI), tokener, action}]` |
| A private or minor bought in ($1..face, own only, phases I-II) | **`buyCompany {corp, cash, blocking, window, offers [{sym, name, value, min, max, minor, transfer {cash, train, trainRan, token, words, trainRoom}, action, range}]}`** |
| Track and token in one step ($20 a lay) | `tileHexes`, `tilePower` (track buying power, the minors' cash it may bring), `layCost {min 20, words}`; `tileOptions` gives each lay's cost |
| Issue / redeem (before dividends) | **`issue [{corp, shares, percent, receives, sharePrice, priceFrom, priceTo, action}]`**, `redeem [{corp, shares, percent, price, sharePrice, priceFrom, priceTo, action}]` |
| Run | `routes {pending, routerOnly: true, bonuses {assigned [{company, name, hex}], mail, eastWest}}` |
| Dividend | `dividend [{kind payout / half / withhold, action, preview {revenue, perShare, toTreasury, players, priceFrom, priceTo}}]` |
| Trains: the variants, others' (own only), emergency issue, the president's sales | `trains [{train, name (the variant), variant, base, price, discarded, short, mayContribute, presCash, action}]`, `trainBuy {corp, cash, buyingPower, mustBuy, presidentMayContribute, president, others [range], canIssue, emergencyIssued, presidentSold, othersWords, variantRule}`, **`emergencyIssue [{..., words}]`**, `sell` + `mustSell {kind train, owed, corp, sell}` |
| Discard (a crowded corporation, a receivership one's by any player) | `discard [{corp, train, name, own, action}]` |
| Bankrupt | `bankrupt {action, player, cash, receivership [sym], presidencies [{corp, to, name}], minorsClosed, companiesClosed, endsGame, words}` (the move on a copy) |
| Programs | `programs` (SR: buy shares, share pass); the Auto tab: `programInfo` with `available` (the two), `ipoName` "Treasury" |

`tileOptions(hex, via)`: the generator's lays on the hex, each `{tile, name, rotation, cost, action}`. `autoRoute()`:
`{action (the run as `act` stores it), revenue, subsidy 0, routes (+track)}`. `legalActions()`: the menus' moves.

### 4.4 StaticInfo

`corporations [{sym, name, home, tokenCount, tokenPrices, floatPercent (minors 0, as Ruby), capitalization
"incremental", sharePercent, maxOwnership, type}]` (the game's: the GREEN removals left out), `companies` in Ruby's
`@companies` order (the Pass cards with `pass: true`, the minors' companies with `treasury`, `discount` the floor),
the 1-D market with Ruby's cell types (`par`, `close`), `trainTypes` with `variants [{name, price, pay, visit}]`,
`obsoleteOn`, `num` (the player count's), `phases`, `layout` "pointy", `bankStart`, `startingCash`, `certLimit`,
`certLimits [{corporations, limit}]` (it drops as corporations close), `tileCost` 20, `marketShareLimit`,
`maxOwnership`, `removedCompanies`, `removedCorporations`.

### 4.5 The shadow key: 1846's fields

v2's fields (`corps` = `@game.corporations`: in play, the closed ones gone; `corps[sym].ipo` the treasury's percent,
`president` a player's id or null) plus: `corps[sym].receivership`, `corps[sym].certs` ([id, percent, holder] by
index: Ruby's share ids); `minors {MS|BIG4: {owner, cash, trains, tokens}}` (open ones); `draft {deck, choices}`
while it runs (the key is the server's); `removals`; `cert_limit`; `emergency_issued`; `assignments {hex: [...],
"corp:<sym>": [...]}`; `reservations {"<hex>-<city>": [...]}`; `last_sale [sold, issued]` (OR); `or_order` and
`paired_lay` (OR); `bankrupt`. The Ruby expression of each is in `key.rs`'s module doc; B writes Ruby's side.

### 4.6 site_engine and site_replay

`site_engine` `state`, `keys`, `act`, `move`, `start`, `view` for 1846 (no new command). `site_replay --generate-1846
N [--steady] [--rules-policy] [--players n] [--seed s] [--moves m] --out dir`, `--restricted-check --title 1846
<files>`, `--router-times [--at ids] <files>`, `--authority <files>` (shared).

### 4.7 Packages and the title pack

- Packages: `$A/pkg/<commit>/` (`pkg/engine_rs.js`, `pkg/engine_rs_bg.wasm`, `pkg/engine_rs.d.ts`, `pkg/BUILD.json`,
  `bin/site_engine`), `$A/pkg/current` the latest: **`90f464cd726b`** (the code head; the skeleton was
  `b38f9b51ef0c`, then `6f0f4c30a500`). `version()` titles: 1830, 1867, 1822, 1822CA, 1817, 1846.
- Title pack: `$A/pack/title-1846.json` (living-board's `scripts/rust/titlepack.cjs --title 1846` against :9301's Opal
  bundles, GETs only, **with one change, run from a scratch copy `$A/../bin/titlepack_1846.cjs`**: the script loads
  every subset of the optional rules, and Opal refuses `first_ed` + `second_ed_co` (OptionError); the copy keeps the
  subsets Opal loads (3 rule sets), for the variants, the seeds' companies and the trains. **C**: the same filter
  belongs in `titlepack.cjs` (Ruby's MUTEX_RULES). 364 tile specs, 8 variants (3-5 players × the 3 rule sets:
  `corporations`, `companies`, `trainTypes`, `bankStart`, `certLimit`), hexes with borders; 180,206 bytes raw, 7,392
  brotli. C commits it. The pack check against StaticInfo (`$A/../bin/pack_check.cjs`: cert limit, bank start,
  currency, layout, corporations, companies, market, trains, phases, hexes; 3-5 players × 3 rule sets, seed 1): **90 /
  90** (after the minors' float percent: Opal's 0).

## 5. Own companies only, held-back moves, dead ends (Caleb's decisions as built)

- **Menus = RESTRICTED.** The site reads Ruby's set from the generator (`g1846_legal_moves_split(RULES)`) and leaves
  out the cross-player moves by the generator's own RESTRICTED filter (`act::cross_player`: a `buy_train` of a train a
  corporation of another president holds, a `buy_company` of a private or minor another player owns). Where nothing
  own is left, the held-back own moves (the generator's RESTRICTED order); where none either, `deadEnd` names why and
  `othersLeftOut` the deals left out. The engine's RESTRICTED generator falls back to Ruby's set in the operating round
  where it would offer nothing; the site does not (§8.2 counts those positions apart: none in the fixtures).
- **`act` / `check` = Ruby's set + the held-back moves.** A cross-player train or company posted by an Opal page or a
  bot is accepted and stored as the generator's wire.
- **Printed-rule choices** (Caleb: printed rules by default; each reported):
  1. *A held-back move posted is accepted*: a sale (or a stock-round buy) into the stock round's close cell, an
     emergency sale or issue into Ruby's `must_spend` dead end, a player's sale of a receivership corporation's shares.
     The printed rules allow them; the engine goes on by them where Ruby's game would stop (port §12.52, dead ends 3,
     8; finding 11). Offered in a menu only where nothing else is (as the generator does), flagged `heldBack` with
     words.
  2. *Refused when posted* (the printed rules refuse them; Ruby takes them, so an Opal page could post them): a
     card in the draft the chooser can't pay for (Ruby raises at the draft's end), a pass on the last company that
     forces the next player beyond their cash, a bankruptcy while a step other than BuyTrain blocks (Ruby raises after
     mutating), Little Miami's first lay no second can complete (Ruby's round then blocks with no move), and Ruby's
     replay-only leniencies (a depot train at any price, a receivership corporation's train or company by a player, the
     presidents' BuyTrain sales the printed rules don't allow, any bundle at the action's price in IssueShares, a
     buy of an unparred corporation's certificate, a par at a non-par cell). The words are the engine's own.
  3. *The receivership's run* is the router's, automatic (§6). A receivership corporation without a valid route posts
     an empty run (dead end 9: the engine withholds nothing).
  4. *Runs*: only the router's (as 1822 / 1817); identical unrun trains may be paired either way (the same run).
- **Ruby's dead ends**: none reaches a crash; the site's words are the engine's (`refused: ...`).

## 6. The receivership's automatic run (the design, for B)

- **When**: after every move (and every auto action) the site asks `g1846::autos::auto_actions`: if the active step is
  Route, its corporation is in receivership (`receivership?`: the pool holds its president's certificate) and it may
  run (`run_routes` in its actions), the auto action is the router's best run in the stored form
  (`act::router_action`): `{type run_routes, entity <corp>, entity_type corporation, created_at <the move's time>,
  routes [{train, connections, hexes, nodes, revenue, revenue_str}], extra_revenue 0, subsidy 0}`. The engine then
  withholds (G1846 `Round::Operating#after_process`) and goes on; the loop runs again (a second receivership
  corporation next in order gets its own run in the same move). A corporation with no valid route posts `routes []`.
- **Who**: nobody is asked. `menu_players` is empty there; `site_acting` is `Some([])`, so the server's `acting`
  (`authority::state`) and the snapshot's `activePlayers` are empty; the shadow key keeps Ruby's `acting` (every
  player not bankrupt), so the key is Ruby's. In practice no stored position stands there: the move that leads to it
  carries the run. Only a game stored before (Ruby-decided) can stand at one: there **any next post makes the run**
  (a chat message's `decide` runs the auto actions too), and a player's post of the router's run is accepted (Ruby's
  set: any player may post it).
- **Replay**: a stored auto action replays like any other (`SiteGame::apply_auto`), like 1822's automatic moves.
- **Ruby's check (B)**: Ruby's own `add_auto_actions` makes no run, so a row whose stored autos hold a receivership run
  is `autos_differ` (Rust's list = Ruby's + `run_routes` of a receivership corporation) and its key differs (Ruby stands
  at the Route step). Suggested: a class for it, or better, after Ruby's own auto actions, while Ruby's round is at a
  receivership corporation's Route step and the stored autos hold that corporation's run, process the stored run in
  Ruby (MRI prices 1846 runs) and compare the keys after: then the row is `equal`. Ruby's later rows load the stored
  autos and agree. On the scrape's receivership games: §8.3.
- **Tests**: `a_receivership_runs_automatically` (the decided move's autos = the stored ones; a game cut at the Route
  step: `site_acting` empty, no menu, the key's acting every player, the router's run posted by a player accepted, a
  chat message makes the run).

## 7. The blind draft (what is hidden, and where)

| Ruby | The site |
|---|---|
| `players_visible?` false (the players' companies) | `players[].companies` = Ruby's `Player#companies`, filled when the draft settles (`action_finalized`) |
| `company.owner` set at a pick, the views hide it | `companies[].owner` null for every company while the draft runs; `g1846.assignments[].owner`, `g1846.minors.*.owner`, `corps[]` minors' `president` null too |
| `visible?` = `only_one_company?` | `g1846.draft.lastCompany` (sym, price, floor) only when one company is left; otherwise only `deckSize`, `drawSize`, `chooser` and each player's number of picks (the log's "X chooses a company" is public) |
| the offered cards (`available`) to the chooser | the chooser's menu `draft.offered` (with prices and affordability), `draft.mine` (their picks so far) and `committed`; every other player's menu is null |
| the log | "X chooses a company" (or "chooses <company>" for the last one); the purchases when the draft settles ("X buys Y for $Z", "X chose Pass (n)") |
| the board's step | `action_lite` of a pick drops `company` and `price` |

The engine holds the whole state (the browser holds the whole game either way, as Opal's does: the hiding is the
UI's); the shadow key holds the deck and the picks (the server's). Checked at every draft position of the fixtures
(§8.2: 137 / 137 hidden) and the scrape.

## 8. Verification

Code head 90f464c (the binaries named per row: v3 = 8485e52, v4 = 724fd89's `site_engine`, v6 = 90f464c; the packages
`6f0f4c30a500` and the final `90f464cd726b`; between v3 and the head: the operating history of operators passing a
whole turn in a new operating round (724fd89, 3d9970d), log lines (6f0f4c3), tests, and E4, which changes only the
generator's speed). The site fixtures are rl18xx-next `public/fixtures/1846` (12
games: 3p 6, 4p 2, 5p 4; base 4, `first_ed` 8; ends bank 3, all closed 1, bankruptcy 1, dnf 1, by hand 6), vendored
in `engine-rs/site/fixtures/g1846/`.

### 8.1 Replay, the key against Ruby's, the package

| Check | Result |
|---|---|
| The 12 site fixtures through the site layer (`g1846::tests::fixtures_replay_to_their_results`) | **12 / 12 to the end, results and end reasons 12 / 12 equal** |
| **Ruby's key against Rust's at every position** (rl18xx-next `scripts/engine_rs/shadow_replay.rb --files --titles 1846`, the site's Ruby in a throwaway `18xx_rack:dev`, `--network none`; Ruby's capture has v2's shared fields, not yet 1846's own, so those differ everywhere and are left aside) | fixtures: **3,576 positions, v2's fields equal at 3,468**; 106 differ only in `last_action.revenues` (the fixtures' runs carry no revenue: Ruby's key reads the record's nil, Rust prices it: the class known since step 3a), 2 in the dnf fixture's two undone sales onto the close cell (@78, @80: Ruby's dead end, the engine goes on by the printed rules). It found one bug, fixed in 724fd89 (`hs_sudambau` @61: a bankruptcy that starts OR 1.2, where B&O in receivership without trains passes its whole turn: Ruby's operating history has its withhold). The scrape (`site_engine` v4 = 724fd89; read in place, read only): **the 70 games with receivership runs 41,783 / 41,783, the 40 games with the most programs 19,884 / 19,884, 80 random games (seed 1846) 38,819 / 38,819: v2's fields equal at all 100,486 positions** |
| Ruby replaying the site's automatic receivership runs (8 generated games with 14 moves carrying them: `authority_replay.rb --files --titles 1846` and `shadow_replay.rb`) | **3,873 moves accepted, Ruby's state = Rust's after every move, runs 476 / 476 equal; v2's key fields 3,881 / 3,881 equal** |
| The wasm package vs native (`scripts/site_engine/pkg_smoke.cjs --native`: replay, view, the key equal to `site_engine state`'s) | 13 / 13 (the 12 fixtures and the generated game), key = native, on `6f0f4c30a500` and on the final `90f464cd726b` |
| Title pack vs StaticInfo (`$A/../bin/pack_check.cjs`; 3-5 players × 3 rule sets) | **90 / 90** |

### 8.2 The RESTRICTED-vs-menu comparison (the binding check)

`g1846::check` / `site_replay --restricted-check --title 1846`: at every position, the acting players' menus against
`g1846_legal_moves_with(RESTRICTED)` in both directions (a position where the engine falls back to Ruby's set counted
apart, as a receivership's Route step: the site's automatic run); every fact's action is a move and every move has a
fact; Ruby's set beyond the own-only one = the menu's `othersLeftOut`; at every draft position no snapshot names a pick,
no menu but the chooser's exists and the snapshot holds no deck.

| Set | Positions | Menu = RESTRICTED | Fallback | Auto run | Moves | Menu-only / engine-only | Facts outside moves / moves without a fact | Cross-player named | Draft hidden | deadEnd | heldBack |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixtures (12) | 3,179 | **3,179** | 0 | 0 | 49,965 | 0 / 0 | 0 / 0 | 1,143 / 1,143 | 137 / 137 | 0 | 0 |
| **The whole scrape** (`human_games/scrape_2026_10/1846`, 4,180 games, read in place, read only) on the head's binary (v6 = 90f464c: `--restricted-check --title 1846 --verbose`, up to 6 processes) | 1,490,037 | **1,489,894** | 0 | 143 (70 games) | 28,467,381 | **0 / 0** | **0 / 0** | 414,213 / 414,213 | 53,642 / 53,642 | 0 | 0 |

Every scrape position is equal or a receivership's automatic run (the 143: no menu, nobody acting): **no mismatch**. One
game stops early on its own record: 227179 @480 ("Blocking step Route cannot process action run_routes (entity GT)";
the record, as in every earlier check). Before E4 the first cut's binary (b38f9b5) had checked about 2,282 of the games
with nothing printed but 227179, until one shard stalled at 258074 @120 (E4's case).

### 8.3 Recorded moves through the authority

`site_replay --authority` (each kept move decided at its position as `site_engine move` decides it, Rust's auto actions
against the recorded ones):

| Set | Moves | Accepted | Refused | Auto-action groups equal |
|---|---|---|---|---|
| Fixtures (12) | 3,171 | 3,002 | **169 runs** other than the router's (equal-revenue alternatives, e.g. a route without the router's unpaid zero-value stop, and lower runs; 22 more were the router's run with two unrun trains of a type paired the other way: accepted since 8485e52), nothing else | 1 / 1 |
| Scrape, the 40 games with the most programs | 15,345 | 14,566 | **779 runs** other than the router's, nothing else | **654 / 655**: the one other is a receivership's automatic run (Rust's, by decision); the programs' groups all equal (an auto-made program's time: 8485e52) |
| Scrape, the 70 games with receivership runs (49 done in the hour's limit, on v2 = b38f9b5 + the trains' pairing) | 21,323 | 20,152 | 1,171 runs other than the router's, nothing else | 1,017 / 1,111: **92 are the receivership's automatic runs** (Rust's by decision: §6), 1 a program's reason naming a player renamed since (Ruby's stored "Prof Kronax" against the game's "PrKronax": R8), 1 the auto-made program's time (fixed since in 8485e52; the 40 program games above ran with the fix) |

Stored runs: of the runs accepted on the 40 program games, 928 / 1,068 store the record's fields; the 140 others are the
same stops over other track or the other way round (the record's connections are not ones Ruby rebuilds as the
router's route): stored in the router's form.

### 8.4 Generated games through the site layer

`site_replay --generate-1846 --steady` (3-5 players and the three rule sets in turn; moves from the site's menus, or
`--rules-policy` from Ruby's set, posted by `act`, the written JSON replayed), on v3:

| Batch | Games | Moves | Cross-player accepted | Receivership automatic runs (games) | Refused by `act` | Replays to the walk's key | Ends |
|---|---|---|---|---|---|---|---|
| Own-only menus | 60 | 33,284 | 0 | 65 (23) | **0** | **60 / 60** | bank 59, bankruptcy 1; phases reached II 32, III 23, IV 5 |
| Ruby's set | 30 | 16,276 | 413 | 58 (12) | **0** | **30 / 30** | bank 29, bankruptcy 1; I 1, II 12, III 14, IV 3 |

### 8.5 Speed

| Where | What | Time |
|---|---|---|
| Native (`site_replay --router-times`, load ~50) | the 20 largest scrape games' 1,225 run positions | router mean 0.72 ms, worst 26 ms (253808 @958; menu 30 ms, autoRoute after it 0.3 ms); every call exact. Fixtures' 324: worst 1.6 ms |
| wasm, the final package `90f464cd726b` (wasm-opt -Oz), load ~67 | menu + autoRoute at every run position | fixtures' 325: p50 4, p90 13, p99 29, max 65 ms; the 20 largest scrape games and 258074: 1,342: p50 2, p90 11, p99 29, max 209 ms (the package `6f0f4c30a500` at load ~50: 2 / 6 / 136 / 202 and 2 / 5 / 16 / 140) |
| wasm, `90f464cd726b`, load ~70 | every acting player's menu at every position of 3099, 230407, 253808, 258074 (3,912 menus) | p50 18, p90 171, p99 472 ms, max 2.95 s (one stall: the same menu, 3099 @374, a TrackAndToken of 146 moves, takes 0.49-0.55 s when repeated; natively the whole position's dump 0.09 s): the generator checks every lay on a copy |
| wasm | a whole game replayed with a snapshot per step | the largest scrape games 0.6-1.7 s; fixtures 24-540 ms |
| `site_engine move` (load + replay + check + key) | 204 sampled fixture moves (load ~46) | p50 14, p95 65, max 137 ms |
| | 204 sampled moves of the 12 largest scrape games (load ~56) | p50 63, p95 209, max 377 ms |

The browser runs the engine in its worker. **Move timeout**: the default `ENGINE_RS_MOVE_TIMEOUT` (5 s) is ample for
1846 (worst measured 0.38 s on these loaded cores); no per-title setting is needed.

### 8.6 Sizes

| | raw | gzip -9 |
|---|---|---|
| `engine_rs_bg.wasm` (90f464c; 1817's 207b16e: 3,124,028 / 1,119,873) | 3,630,959 | 1,288,563 (+169 KB) |
| `engine_rs.js` | 22,942 | 4,009 |
| `site_engine` | 12,350,384 | |
| `title-1846.json` | 180,206 | (brotli 7,392) |

## 9. Known gaps

1. **Runs: only the router's run.** Another run of the same revenue (e.g. a route without the router's unpaid
   zero-value stop) or a lower one is refused "Only the best run can be posted for X in this title on this site (the
   auto-router's, $N)". An Opal page posts its own auto-route, which may be another equal run: refused.
2. **Log lines**: Ruby's templates for the main beats only. Missing or shorter: the steps' "skips" lines, the events'
   texts (close companies, remove bonuses / reservations) and the obsolete trains' rusting line, IC's subsidy line,
   an assignment's "is unassigned from" line, the privates' revenue at the operating round's start; not yet compared
   with Opal (C's goldens).
3. **The receivership run against Ruby's check**: `autos_differ` until B handles it (§6).
4. ~~**`tileDear`** (hexes whose lays the treasury can't pay) is not given; the generator leaves those lays out.~~
   Given since 52f962b (§14 V2): `tileDear`, `dearTileOptions`, as the 1822 family's.
5. **Colours** (for C, living-board `src/titles/palette.ts`): Ruby's 1846 colours don't clash (CIE76 ΔE: C&O
   #ADD8E6 / BIG4 cyan 38.0, C&O / MS pink 38.0, PRR #FF0000 / GT #f58121 43.2; the rest ≥ 58), but four are pale
   against a light map or card (contrast vs white: ERIE #FFF500 1.15, BIG4 cyan 1.25, C&O 1.53, MS pink 1.54): their
   tokens and chips want a dark outline or a darker shade.
6. Not supported (`unsupported:`): 1846 with 2 or 6 players, "1846 2p Variant", `two_player`, both rules together.

## 10. For B, C and the training session

- **B**: `RUST_ENGINE_TITLES` / `ENGINE_AUTHORITY_TITLES` += 1846 on dev; the key's 1846 fields in
  `lib/engine_shadow.rb` (§4.5); `lib/titles.rb` 1846 a site title (3-5 players, the two rules, their mutex), not a
  bot title (`Lib::Bots::NEVER` += 1846); the receivership's automatic run in Ruby's check (§6); Ruby's check prices
  1846 runs (MRI: `RunRevenue::VERIFIED` has 1846); refused classes as 1817's R10 (a run that isn't the router's) plus
  the printed-rule refusals of §5 (2); the move timeout (§8.5: the default 5 s is ample). The package `$A/pkg/current`, the pin a branch commit.
- **C**: hands on §4.3's new facts (`draft`, `assignments`, `pairedLay` / `forfeitsPair`, `buyCompany`, `issue`,
  `emergencyIssue`, the receivership buy, `bankrupt` words, `heldBack`, `othersLeftOut`, `deadEnd`), the plain list on
  `moves` for anything else; `Snapshot.g1846`; the pack `$A/pack/title-1846.json` (and the mutex filter in
  `titlepack.cjs`); the colours (§9 5); confirm-first everywhere with the consequences given; only the router's run
  (`routes.routerOnly`); nobody's hand at a receivership's run.
- **Training session**: E1 (the merge's `rules_titles`, d19b1a3), E2 (`g1846_legal_moves_split`, 1b85575), E4
  (`g1846_has_legal_move`, 90f464c: the generator was exponential-ish at a corporation with several pair companies,
  which also concerns any RL walk of 1846), E3 (site tooling, b38f9b5); no rules change; the pins unchanged.
- **1846 as an RL title (2026-12-17, branch `claude/rl-1846-enc`)**: natively 1846 is in the RL registry
  (`title::all_titles()`: layout `1846-v1`, encoder v4, the pipeline's `TitleSpec`), while the site's wasm build
  (`site-titles`) keeps it a rules title. **`src/site` and `src/g1846` stay off the RL registry**: nothing there
  branches on `all_titles()` / `rules_titles()` membership, `crate::rl` or a layout (only `title::resolve`, which
  searches both lists), so the site plays 1846 alike in every build. The one shared table built over `all_titles()`,
  `crate::abilities`' ability maps (which `src/site` reads for any title), has nothing for 1846 in either build
  because 1846's `CompanyDef::abilities` stay empty (its abilities are `crate::g1846`'s family table); cargo
  `rl::g1846::tests::shared_company_abilities_stay_empty_for_1846` pins that and fails if they are filled while the
  native and wasm registries differ.

## 11. Ruby against the rulebook: differences noticed (for Caleb)

Where Ruby and the printed rules differ, the site follows the printed rules (§5); these are the cases met (the port's
§12.52 has the engine side of each):

1. **The draft's overspend**: Ruby lets a player pick cards they can't pay for and raises when the draft settles; the
   printed rules: you buy what you choose. The site offers only cards the chooser can pay for, and the last company's
   pass only if it doesn't force the next player beyond their cash.
2. **The close cell in a stock round**: a corporation sold onto `0c` closes; Ruby's round is left with no active step
   while a player hasn't passed (its game stops). The printed rules go on; the site takes the sale.
3. **A bankruptcy declared while another step blocks**: Ruby does the bankruptcy, then raises. The printed rules: a
   president goes bankrupt when the corporation must buy a train and can't; the site offers and takes it only there.
4. **Little Miami's first lay with no possible second**: Ruby takes it and the round blocks with no legal move; the
   printed rules allow no such lay; refused.
5. **The last operator closing as its turn begins**, **the stale memoized step**: Ruby's round never ends / every
   action fails; the printed rules go on (the engine does).
6. **The emergency sale's `must_spend`**: after a sale Ruby accepted, Ruby's variant rule can leave no train the money
   reaches; the printed rules let the corporation buy one; the site takes the sale.
7. **A receivership corporation with no valid route**: Ruby refuses both the empty run and the pass; the printed rules:
   it runs nothing and withholds; the site's automatic run is the empty run.
8. **Ruby's leniencies** (a buy of an unparred corporation's certificate, a par at a non-par cell, a depot train at
   any price, presidents' sales larger than needed while the corporation holds trains, any issue price): refused.
9. **To check against the rulebook (not changed)**: OR 1.1's order (Ruby: the corporations by ascending price, "as
   coded" per the port); trains from another corporation in an emergency (Ruby forbids them only once the president
   has sold shares, `EBUY_FROM_OTHERS :never` read with `@last_share_sold_price`); a corporation's president may sell
   the president's certificate into the pool, putting it into receivership (Ruby's `@allow_president_sale`).

## 12. Neutrality and the gate

| Gate | Result |
|---|---|
| After the merge (d19b1a3): `cargo test --release --no-default-features --features python` | **336 passed, 0 failed, 11 ignored**: the pins `neutrality::training_neutrality_1830_walks`, `_1867_walks`, `_1822_walks` and their determinism tests, `g1817::neutrality::training_neutrality_1817_walks`, `_1817_full_walks`, `_1817_legal_move_walks`, `g1846::neutrality::training_neutrality_1846_walks`, `_1846_full_walks`, `_1846_legal_move_walks` and theirs: ok, unchanged; G1's `map::tests::the_flat_walk_equals_the_reference_on_generated_1867_games` ok |
| After the merge: `--features site` | **400 passed, 0 failed, 14 ignored**; the same pins ok |
| After the merge: wasm32 `--features wasm,site-titles` and `--features wasm`; default `cargo check` | clean |
| After the merge: `uv sync` + `pytest tests/ -q -x` in the worktree's own venv | **2,003 passed, 7 skipped, 2 deselected, 0 failed** (24:17) |
| Final, at the code head 90f464c (E4): `--features python` | **336 passed, 0 failed, 11 ignored** (291 s); every pin above ok, unchanged; G1's check ok |
| Final, 90f464c: `--features site` | **410 passed, 0 failed, 14 ignored** (328 s: the 400 + 1846's 10); the pins ok |
| Final, 90f464c: wasm32 `wasm,site-titles` and `wasm`; default `cargo check` | clean |
| Final, 90f464c: `uv sync` (the wheel rebuilt with E2 and E4) + `pytest tests/ -q -x` | **2,003 passed, 7 skipped, 2 deselected, 0 failed** (the merge's counts), in three runs at the same head and wheel, together every one of the 2,010 tests: the whole `tests/` ran tests 1-1,317 (1,315 passed, 2 skipped) before the gate's 2-hour background limit stopped it in `test_search_learning_auction.py` (the cores shared with another session's torch-heavy pytest); the rest by file (an args file: a first try with the file names on its command line got a SIGTERM after 4 tests, when another session restarted its own pytest over the same files), from that file on (tests 1,314-1,419: 106 passed; stopped by me at a torch test crawling under the threads' contention) and from `test_train_divergence.py` to the end with `OMP_NUM_THREADS=4` (tests 1,418-2,010: 588 passed, 5 skipped, 5 min) |
| Earlier, at 6f0f4c3 / e9f7775 (E2) | the same counts: python 336 / 0 / 11, site 410 / 0 / 14, wasm and check clean |

The pins hold at every commit by construction as well: E1 changes only the `site-titles` build (no pin runs there), E2
is behaviour-preserving (the 1846 legal-move-walk pin, which compares the generator's lists move by move, unchanged),
E4 returns the boolean the whole list gave (the same pin, unchanged at 90f464c), everything else is behind the `site`
feature (the python build doesn't compile it) or test data. `src/neutrality.rs`,
`src/map.rs`, `src/g1817/**`, `src/g1846/neutrality.rs`, `mcts*.rs` and the policy layouts are unchanged since the
merge (`git diff d19b1a3 -- engine-rs/src` names `src/g1846/legal.rs`, `src/bin/site_replay.rs` and `src/site/**`).


## 13. Package B (the server): what its checks found, and the three fixes

Package B (rl18xx-next branch `next/rust-1846`, `docs/rl18xx-next/ENGINE_RS.md` "1846, package B") pinned this branch,
wrote Ruby's side of §4.5's key (`lib/engine_shadow.rb` `fields_1846`: every 1846 field equal to `key.rs`'s at every
fixture position) and §6's automatic receivership run in Ruby's check (`lib/ruby_check.rb` `receivership_runs`: after
Ruby's own auto actions Ruby processes the stored run, priced by MRI; 111 / 111 moves with 128 runs equal on the
generated games, and every one of the 49 in its live re-post), and ran every recorded action of 68 games through
`site_engine move` (`authority_replay.rb`) and 33 games live through the server under Ruby's check, and compared the bot
API's view with Ruby's at every fixture position (`bot_view_compare.rb`). Three site-layer defects came out; each is
fixed here, `src/site` only, its own commit with a test. **No edit outside `src/site`
(the test data aside), no rules change in `src/g1846`.**

| # | Commit | File | Function(s) | Edit |
|---|---|---|---|---|
| B1 | b816db7 | `engine-rs/src/site/g1846/act.rs`, `tests.rs` | `shares_key`, `key` (the authority's match of a posted move) | a posted share bundle was matched on its certificates only, and a bundle with the president's certificate is offered whole and partial (Ruby's `partial_bundles_for_presidents_share`: `[NYC_0]` at 20 sells the certificate into the pool, at 10 swaps a share back), so **a whole sale of the president's certificate was stored as the partial bundle** (all 630 of the scrape's: the seller kept a swapped share and was paid for one less). The match now includes the bundle's percent: the action's, else the certificates' sum (Ruby's `ShareBundle.new(shares, percent)`). Test `a_presidents_certificate_sale_is_stored_with_its_percent` (a whole and a partial sale of the fixtures, the other bundle stored with its own percent, a percent left out = whole). After it the scrape's whole sales 40 / 40, partial 40 / 40 and president's-certificate buys 8 / 8 sampled are stored as posted |
| B2 | 89ac867 | `engine-rs/src/site/game.rs`, `programs.rs`, `g1846/tests.rs`; test data `engine-rs/site/fixtures/g1846_cases/` | `SiteGame::program_made_in` (new field: its clone and default), `SiteGame::note_program`, `should_stop_1846` | Ruby's Programmer compares a program without an id (made by an auto action: a buy program's `auto_pass_after` makes a share-pass program) by `created_at` with the history's actions; 8485e52 counted such a program made at the move's second as later than the move's actions (Ruby's live `Time.now` in that move) also when an **earlier move of the same second** had made it, so the site passed where Ruby's check (which loads every time as a whole second, `action < program` false) disables the program ("... bought on corporation PRR and is unsecure"). `note_program` now keeps the current action id for a program without an id, and `should_stop_1846` counts the program as later only when the move being decided made it. Read by `should_stop_1846` only: 1830, 1867, 1822 and 1817 unchanged. Test `a_program_an_earlier_move_of_the_same_second_made_sees_this_moves_buy` (at both seconds), data `same_second_program.json` (players Player 1-4, from a re-posted record, no user data) |
| B3 | a1683e2 | `engine-rs/src/site/g1846/mod.rs`, `tests.rs` | `bot_view` | the bot API's view named a minor's turn (MS, BIG4) `minor`; rl18xx-next `lib/bot_view.rb` names an entity `player`, `corporation`, `company`, else `other`, and Ruby's minors are `Engine::Minor`: now `other`, so the view is byte for byte Ruby's (`bot_view_compare.rb`: 4,072 / 4,074 positions of the 12 fixtures and the generated game, the 2 others the dnf fixture's close-cell sales, Ruby's dead end; before, every minor's turn differed). Test `the_bot_view_names_a_minor_other_as_ruby_does` |

**The gate at a1683e2** (taskset -c 24-31,56-63 nice -n 19, no GPU): `--features python` 336 passed, 0 failed, 11 ignored
(every pin of §12 and G1's check ok, unchanged); `--features site` **413 passed, 0 failed, 14 ignored** (§12's 410 + B1's, B2's and B3's tests); wasm32 `wasm,site-titles` and `wasm`, default
`cargo check` clean (and at b816db7: 336 / 411 / clean; at 89ac867: 336 / 412 / clean);
`uv sync` + `pytest tests/ -q -x` in the worktree's own venv: **2,003 passed, 7 skipped, 0 failed** (§12's counts) in three parts:
tests 1-1,448 on 89ac867's wheel (1,447 passed, 3 skipped; `-x` stopped at `test_tree_reuse.py::test_trees_follow_the_servers_version_not_the_tasks`,
a 4-second generation run in which no game finished at load ~50), that file alone at a1683e2 (11 passed) and the
remaining 61 files at a1683e2 (554 passed, 4 skipped). B1-B3 are `src/site` only, which the python build
doesn't compile (the wheel is 90f464c's). The branch merges into `origin/master` 56eb92e (which has `port/g1846`
and `site/engine-rs-1817`) with one conflict, E1's doc comment above `title/mod.rs` `rules_titles` (the body merges
cleanly; take this branch's comment, which names 1846).

**For the training session**: B1-B3 (above), nothing outside `src/site`; package A's E1-E4 (§2) unchanged. Not seen
in their checks but worth knowing: 1830's, 1867's, 1822's and 1817's shenanigan checks have no "made in this move" rule
for a program an auto action made (B2 is 1846's).

## 14. The verification's findings (2026-12-01): the fixes, and the branches lined up

The verification (scratch `…/site1846/v`) integrated the three branches and checked them live; its findings for this
branch, and what came of each. **No edit outside `src/site`** in this round (the merges aside, below), **no rules
change in `src/g1846`**; the pins unchanged.

| # | Commit | File | Function(s) | Edit |
|---|---|---|---|---|
| V1 | faa3275 | `engine-rs/src/site/g1846/view.rs`, `tests.rs` | `snapshot` (the corporations' list) | a minor a corporation bought (Ruby's BuyCompany: `@game.minors.delete(minor)`) stayed in `corps[]` open (`closed: false`, the player its president, $0) while `g1846.minors` dropped it (live games 15, 16, 18; C's 10264 @179). Now closed, no president, so its former owner's `president` list drops it too. Test `a_bought_minor_is_closed_in_the_snapshot` (10264 at 179 / 180; every fixture position after the draft, 3,000+) |
| V2 | 52f962b, a8e8c53 | `engine-rs/src/site/g1846/menu.rs`, `src/site/menu.rs`, `tests.rs` | `dear_lays` (new), `dear_lays_besides`, `dear_operator`, `dear_tile_options` (new), `tile_color` (new), `operating_parts` (the menu's `tileDear`), `tile_options` (`color`); shared `menu::dear_tile_options` (1846's arm) | §9 4 closed: the lays the rules allow but the treasury can't pay for, as the 1822 family's (b759f9d): the operator's own TrackAndToken lays found on a copy with a deep treasury (the generator's candidates `g1846_gen_or`, each applied on a fresh deep copy: its cost) less those offered now; the menu's `tileDear` (a hex with no affordable lay, the cheapest lay's words: "B16: $60 to upgrade, MS has $40"), `WasmGame#dearTileOptions` (a ringed hex's dear rotations, greyed with the words, no action); only while Ruby's step offers the operator a lay at all (its track buying power at least $20, a minor's cash it may bring included; a
track buying power under $20 has no tile selector in Ruby either); a8e8c53: a treasury under the $20 every lay costs
(Ruby lets it lay because a minor's cash may come in) gives every hex the same words, "every lay costs at least $20, IC
has $10", which the page says once. `tile_options` names each tile's colour (the shared shape). Tests `dear_lays_are_the_rules_lays_the_treasury_cant_pay` (every operating position of the 12 fixtures where the operator may lay: 1,715; 964 dear lays, each not offered, dearer than the treasury and refused when applied now with "cannot spend"; 189 `tileDear` hexes, never ringed; the picker's greyed options are dear lays; the offers unchanged), `tile_options_name_the_tiles_colour` |
| (merge) | f0b7ae0, 0211f63 | | | `site/fix-1822-borders` (6148592, then b76bdd0) merged, so the pin the server takes carries both lines: the 1822 family's dear lays and their words (b759f9d, 091f95e: `src/site/g1822`, `src/site/menu.rs`, `src/site/wasm.rs`) and `origin/master` 84866b8's lineage (the advisor's analysis, already on master). The one conflict, f0b7ae0's: `title/mod.rs`'s doc comment above `rules_titles` (this branch's, which names 1846; the body the same) |

The other findings were not this branch's: the lounge's ticker and the Opal fallback naming the draft's picks, the
"IPO" wording, the title pack (living-board `rust-1846`, `docs/RUST_ENGINE.md` §13.5); the branches' integration and
the bot-view spec (rl18xx-next `next/rust-1846`, `docs/rl18xx-next/ENGINE_RS.md` "1846, package B": the spec's
seedless fixture). C's other reports for this branch: the reservations "keeping a home slot after the station" were
not seen (at every position of the 12 fixtures no reservation names a corporation whose station is in that city:
`City#place_token`'s `remove_reservation!` is `g1846_consume_reservation`); a player's minors in their holdings and
the minors' `toFloat` stay the client's (`with1846`, as Opal's adapter words them).

**Speed**: `dear_lays` 8.8 ms a call on average and 102 ms at worst over the 1,715 positions (native, the test's
timing, with the offers asked again inside it; the menu passes its own offers). In the browser (the wasm package in node, the
verification's dense set: 258074, 253808, 230407 and 3099, every acting menu timed, load ~40-50): the slowest menu
231 ms (3099 @388, a TrackAndToken turn) against 190 ms before (258074 @218, BuyTrain, unchanged now at 185); the
other positions as before.

**The gate** at the code head a8e8c53: `--features site` **417 passed, 0 failed, 14 ignored**, every pin ok and unchanged, G1's check ok; wasm32 `wasm,site-titles` and `wasm`, default `cargo
check`: clean; the package `site/build-site.sh` built (a8e8c53 is `src/site` only: the python build, which doesn't compile `src/site`, is 0211f63's).
At 0211f63 (taskset -c 24-31,56-63 nice -n 19, no GPU): `--features python` (PYO3_PYTHON the
worktree venv's) **336 passed, 0 failed, 11 ignored**, every pin of §12 ok and unchanged (1830, 1867, 1822 in
`src/neutrality.rs`; 1817's three; 1846's three; G1's `the_flat_walk_equals_the_reference_on_generated_1867_games`);
`--features site` **417 passed, 0 failed, 14 ignored** (§13's 413 + 1822's dear-lays test + V1's + V2's two), the pins ok; wasm32 `wasm,site-titles` and `wasm`, default `cargo check`: clean; `uv sync` + `pytest
tests/ -q -x` in the worktree's venv (the wheel rebuilt at 0211f63, `OMP_NUM_THREADS=4`): **2,124 passed, 7 skipped, 2 deselected,
0 failed** (34:38, one run; the 121 more than §12's are `origin/master`'s advisor tests the merge brought). At 52f962b (before the second merge, 091f95e's words): site 417 passed, 0 failed,
14 ignored, wasm and default checks clean.

**For the training session**: V1 and V2 are `src/site` only; the merges bring nothing outside `src/site` that isn't
already on `origin/master` or on `site/fix-1822-borders` (its own record, `SITE_ENGINE_RS_1822.md` §8.11). Package
A's E1-E4 (§2) unchanged.


## 15. Caleb's rules decisions (2026-12-01): the printed rules by default, Ruby's issue timing as an option

Branch `rules/raw-1846-1817` (RL_18xx worktree `.claude/worktrees/raw-1846-1817`), from `site/site-polish-1` 05fd367
(production's pin); the engine side and every item's rule, commit and test: `RUST_PORT_1817_1871_1846.md` §12.53 (1846)
and §11.48 (1817). Nothing pushed or merged into master. What the site layer adds (`src/site/g1846` only):

| Item | The site |
|---|---|
| D1, rules 6.2 by default | **A new optional rule, `issue_until_dividends`, "Issue or redeem until dividends (18xx.games)"** (`RULES`; the mutex still names only `first_ed` / `second_ed_co`; the start log names it). Without it the menus offer an issue or redemption only as the operating corporation's first step; once it has laid, placed a station, passed its track step or run, a posted one is refused: "<CORP> may issue or redeem shares only as the first step of its turn (1846 rules 6.2), before it lays track, places a station or runs; it has begun those steps this turn. (A table may play the optional rule "Issue or redeem until dividends (18xx.games)".)" (`act::issue_timing_refusal`). The menu's new fact **`issueTiming {rule "6.2" \| "until_dividends", open, closed, words}`** -- given where an issue / redemption is offered, or where Ruby's timing would offer one that 6.2 has closed (`closed: true`: the hand's "why not"). Snapshot `g1846.options.issueUntilDividends`. Ruby's check: Ruby takes everything the site takes (the site's set is a subset of Ruby's), and the key's `actions` are Ruby's (IssueShares' state is Ruby's), so no row differs |
| D2a, rules 7.13 | a player's sale of a receivership corporation's shares: refused with the engine's words "A player may not sell shares of <CORP>: it is in receivership (1846 rules 7.13: ...)" (was a held-back move, taken when posted) |
| D2f, rules 6.93 | a minor's `transfer.words`: "... its 2-train (it runs for <CORP> from the next operating round: 1846 rules 6.93) ..." |
| D3, the designer's ruling | snapshot `companies[]` of a bankrupt player's private: `owner` null, `closed` false, **`bank: true`, `inert`** words; a lay in a hex it still blocks is refused: "<HEX> is blocked by <Name> (1846 ruling: a bankrupt player's private is the bank's, inert until phase III, and keeps its hex blocks)"; the key's `companies.<SYM>` is `bank` (Ruby's `closed`) |
| D2b-D2e | no site-layer change (the engine's): the bankruptcy's re-sort shows in `or_order`, the virtual 10% in `corps.<CORP>.certs`, the $600 redemption in the issue menu's price, the tenth 6-train in `depot` |

**Ruby's check** (rl18xx-next `lib/ruby_check.rb`): the site-only rule is stripped from Ruby's load
(`EngineAuthority.ruby_rules`); each printed-rule difference is an expected class of its own (`raw_1846_*`: ENGINE_RS.md
"The expected classes").

**Tests** (`src/site/g1846/tests.rs`): `rules_6_2_an_issue_after_step_a_is_refused_and_the_variant_takes_it` (every
recorded issue / redemption of the 12 fixtures after step A refused with 6.2's words; 10264 @43's menu has no issue and
`issueTiming.closed`; with `issue_until_dividends` the same move is taken and the menu offers it);
`recorded_moves_match_the_authority` now loads the fixtures with Ruby's timing (`rubys_timing`); `a_receivership_runs_
automatically`: the generated game `gen-1846-5` (made before §15) stops at its action 380, a lay in B10 that Michigan
Central -- the bank's since its owner's bankruptcy -- still blocks.

**After the client's work** (a6508bf, `src/site` only): the bankruptcy's menu fact `bankrupt` gives
**`companiesToBank`** (the player's privates, going to the bank, inert) and words to match ("their privates (...) go to
the bank, inert until phase III removes them (they pay nothing; their blocks and assignments stay)"); `companiesClosed`
no longer lists them, nor the minors' own cards (`minorsClosed` names the minors). living-board `raw-rules` reads it.

**On the dev site** (rl18xx-next CLIENT.md §37): tables 1338 / 1342 (no rule: an issue at step A taken, after the lay
the menu's `issueTiming.closed` and the posted issue refused with 6.2's words, Ruby's check `raw_1846_issue_timing`) and
1339 / 1343 (`issue_until_dividends`: the issue after a lay taken, every Ruby check row `equal`).

**The gate** at the code head: RUST_PORT_1817_1871_1846.md §12.53.

## 16. The view's icons per hex, `ic` (2026-12-18, branch `site/view-icons-res` from master 1761be3)

The site's Rust pages drew 1846's icons from the title pack -- one seed's preprinted icons, none on a laid tile --
because the view did not say which icons a hex's tile holds (living-board `docs/RUST_ENGINE.md` §18.4: 35,383 of
37,924 checked hex positions as Ruby's tile). Commit `4d48b73`, `src/site/g1846` only:

- `view.rs` **`tile_icons(game, hex index)`**: the names of the icons on the tile the hex holds now, in Ruby's order --
  Ruby's `hex.tile.icons.map(&:name)` -- derived read only from the engine's `G46State.icons` (the hex's printed icons
  less every name Ruby took off: `G1846::Game#setup`'s `remove_icons` for the seed's removed companies and
  corporations, `event_close_companies!`'s LSL and Little Miami icons, `event_remove_bonuses!` /
  `remove_steamboat_bonuses!`'s ports and bonuses, `TrackAndToken#lay_tile_action`'s LSL icon on an upgrade; Opal's
  semantics, as the engine's `g1846_remove_icons` notes). The engine keeps them by hex through the lays; Ruby's
  `Hex#lay` hands a laid tile its own icons, then the old tile's **sticky** ones (a copy each, handed on again at the
  next lay) but one of a name the new tile has of its own (`next if new_icons[icon.name]&.pop`), and leaves the rest on
  the old tile. So: on the map's tile, the engine's list; on a laid tile, the tile's own icons (from its DSL; 1846's
  supply tiles have none) and the engine's list's sticky icons (their stickiness from the hex's printed DSL, matched in
  order: the list is the printed one less whole names), less one per name the tile has. IC's `ic` icons (E5, F6, G5,
  H6, J4) are not sticky: they leave with the first lay, as in Ruby.
- `view.rs` **`dsl_icons_sticky(dsl)`**: a tile DSL's icons with their stickiness (Ruby's `Tile#part`: `name:` or the
  image's last path part; `sticky` is `!!params['sticky']`).
- `view.rs` **`hex_states`**: each hex gains **`ic`** (`["port", "lsl"]`), left out when empty.

**Unchanged**: `G46State` and every field of it (the RL encoder v4's hex icon columns read `icons`), `src/g1846`, the
shadow key, every other module. The client's part (living-board `view-icons-res`): `HexState.gone` from `ic`
(`steps.ts RubyIcons`), the title pack's 1846 drawings the printed map's; `test/rust/specs.cjs` then finds every 1846
hex's marks on Rust as Ruby's tile: **37,924 / 37,924** (8 fixtures that load on Rust, every 5th action).

**Test** `the_view_sends_each_hexs_icons_as_rubys_tile_has_them` (`tests.rs`): every position of the nine 1846 fixtures
(3,191 positions; 48,139 hex positions with icons on the map's tile, 3,476 on a laid tile): `ic` is the engine's list on
the map's tile, its sticky part on a laid tile, never IC's icon there; 10264's opening as Ruby has it (D14 `port`,
`lsl`; G13 none, Little Miami removed; E5 `ic`; I1 `port`, `meat`, `20`).

The checks and the gate: `SITE_ENGINE_RS_1822.md` §8.14 (one branch, both changes).
