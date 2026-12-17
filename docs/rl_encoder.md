# Title-generic token encoder (RL bridge milestone B1)

*2026-11-13. Design: `docs/rl_bridge_design.md` §3 (and the user's decisions of 2026-11-13 at its top);
package B of `docs/rl_bridge_work_packages.md`. Encoder version 5 (`ENCODER_VERSION`): version 2 added the
1822 family's state (section "Version 2: the 1822 family"); 1830's and 1867's encodings are version 1's
bit for bit, with every appended column 0. Version 3 (2026-11-14) appended 1822's optional rules as four global
flags (section "Version 3: 1822's optional rules"); every other title's and base-rules 1822's encodings are
version 2's bit for bit. Version 4 (2026-12-17) added 1846 (section "Version 4: 1846"): its state, the blind
draft's hidden picks, the receivership mover; every other title's encodings are version 3's bit for bit. Version 5
(2026-12-17) added 1871, "The Old Prince 1871" (section "Version 5: 1871"): its state, the Union Bank as its company's
token, the pile-and-offer auction, the split; every other title's encodings are version 4's bit for bit.*

The 1830 encoder (`engine-rs/src/encoder.rs`, `encoder.py`) is a flat vector whose layout is tied to 1830's
corporations, privates and map; it stays frozen for the 1830 models. This encoder turns a position of **any**
registered title (1830, 1867, 1822, 1822PNW, 1822MX, 1822CA, 1846, 1871) into a bundle of typed tokens for a transformer:

* **hex tokens**, one per map hex, with title-generic tile, track, stop, revenue, terrain/cost and border features.
  A token in a city slot is a **pointer** to the owning corporation's entity token, not a per-corporation one-hot;
* **entity tokens**: one global token, six seat tokens (seat 0 = the player to move), the title's corporations
  (major / minor / national), companies (private / concession / minor proxy), train types and phases, each type with a
  fixed, title-independent feature schema;
* a sparse **relation list** (shares, presidencies, companies owned, trains held, standing bids, sales this round)
  for an attention bias;
* **meta** ints (title, round kind, step kind, acting entity, seats, rotation, ...) for FiLM conditioning.

What is title-specific -- entity lists, hex order and geometry, tile table, normalizers -- is derived from the title
data into an `RlSpec` per title. The vocabularies a model embeds (titles, round / step kinds, labels, terrains, phase
statuses, market zones, entity types, relation kinds) are global, append-only lists, so ids never move when a title
is added.

## Code and API

| | |
|---|---|
| `engine-rs/src/rl/encode/mod.rs` | constants, entity types, relation kinds, global vocabularies |
| `engine-rs/src/rl/encode/schema.rs` | feature names per token type (the encoder writes exactly these, in order) |
| `engine-rs/src/rl/encode/spec.rs` | `RlSpec` per title (`rl_spec_for(title)`), track features, tile table |
| `engine-rs/src/rl/encode/encode.rs` | `BaseGame::encode_tokens() -> TokenEncoding` |
| `engine-rs/src/rl/encode/py.rs` | PyO3: `rl_encode_batch`, `rl_encoder_schema`, `rl_spec_info` |
| `engine-rs/src/rl/encode/tests.rs` | cargo tests (walks of every title, vocab coverage, geometry, batching, bench) |
| `rl18xx/agent/alphazero/generic_tokens.py` | `encode_batch`, `to_torch`, `TitleGeometry`, the `TokenTrunkStub` module |
| `tests/agent/alphazero/test_generic_tokens.py` | pytest: 1830 / 1867 walks, batching, stub forward / backward, benchmark |

The encoder is a submodule of milestone A1's RL bridge module (`engine-rs/src/rl/`, `docs/rl_descriptors.md`):
registered by one line in `rl/mod.rs`, its Python functions added by `rl::py::register`. Nothing else in the crate
depends on it. Its entity, hex and tile orders are A1's descriptor vocabularies (`rl::Vocab`), so a descriptor's
`ent0` / `ent1` / `via` / `hex` / `tile` index addresses a token directly (see "Descriptors" below).

```python
import engine_rs
arrays = engine_rs.rl_encode_batch(games, dedupe_maps=False)   # any titles / player counts in one call
schema = engine_rs.rl_encoder_schema()                         # widths, feature names, vocabularies
info = engine_rs.rl_spec_info("1867")                          # hex order + geometry, entity names, tile table, normalizers
```

### Batch arrays

H, E, R are the batch maxima (hexes, entities, relations); padding is masked.

| key | shape | dtype | content (padding) |
|---|---|---|---|
| `hex_feat` | (M, H, 117) | f32 | hex features (0) |
| `hex_ptr` | (M, H, 8) | i32 | entity index of the token in each slot; -1 empty slot / no slot, -2 a token of no corporation (1867's neutral placeholders) |
| `hex_res` | (M, H, 8) | i32 | entity index of the corporation a slot is reserved for (home reservations, 1867's CN reserve, 1822's and 1846's city / tile reservations; 1846's C&WI holds a Chicago slot: its company token); -1 none |
| `hex_slot_city` | (M, H, 8) | i32 | the city (0..) each slot belongs to; -1 = no such slot |
| `hex_ids` | (M, H, 2) | i32 | (label id, tile id) -- see Vocabularies |
| `hex_mask` | (M, H) | bool | real hexes |
| `map_index` | (B,) or None | i64 | with `dedupe_maps`: the hex block (row of the M) of each position |
| `ent_type` | (B, E) | i32 | entity type id (0 = padding, incl. absent seats) |
| `ent_feat` | (B, E, 58) | f32 | per-type features packed from column 0, the rest 0 |
| `ent_ptr` | (B, E, 4) | i32 | entity pointers (-1 none) |
| `ent_hex` | (B, E, 2) | i32 | hex pointers (-1 none) |
| `ent_mask` | (B, E) | bool | `ent_type != 0` |
| `rel` | (B, R, 3) | i32 | (src entity, dst entity, kind); padding (0, 0, 0) |
| `rel_val` | (B, R) | f32 | relation value |
| `rel_mask` | (B, R) | bool | real relations |
| `meta` | (B, 8) | i32 | see Meta |

Without `dedupe_maps` M = B. With it, positions whose hex arrays are bit-identical share one block (as 1830's
`encode_games(dedupe_maps=True)`): pointers name corporations, whose entity indices do not depend on the seat rotation,
so the positions of one map share a block whoever is to move. A search's leaves mostly share their tree's map.

Every float is clipped to [-16, 16] and NaN / inf become 0 (`FEATURE_CLIP`); the normalizers keep almost everything
in [-1, 2], cash and net worth of a rich late-game player in 1830 reach ~8.

## Entities

### Layout (per title, fixed)

Entity index: `0` global, `1..=6` seats, then the title's corporations, companies, train types and phases, each in
title-data order (`rl_spec_info(title)["entity_names"]`, `["entity_offsets"]`).

| title | layout | hexes H | entities E | corporations | companies | train types | phases | tiles |
|---|---|---|---|---|---|---|---|---|
| 1830 | pointy | 93 | 33 | 8 | 6 | 6 | 6 | 46 |
| 1867 | flat | 94 | 54 | 25 (8 major, 16 minor, CN national) | 6 (incl. the hidden "3") | 9 | 7 | 68 |
| 1822 | flat | 211 | 127 | 40 (30 minors, 10 majors) | 61 (21 P, 10 C, 30 M) | 12 | 7 | 62 |
| 1822PNW | pointy | 163 | 102 | 31 | 45 | 12 | 7 | 57 |
| 1822MX | pointy | 130 | 108 | 32 | 49 | 13 | 7 | 53 |
| 1822CA | flat | 279 | 138 | 41 | 70 | 13 | 7 | 97 |
| 1846 | pointy | 76 | 44 | 9 (7 major, MS and BIG4 minor) | 17 (12 privates incl. the minors' cards, 5 Pass cards) | 7 (2 4 3/5 5 4/6 6 7/8) | 4 | 48 |
| The Old Prince 1871 | flat | 110 | 60 | 14 (7 town companies, the PEIR, 6 branches; all major) | 19 (12 privates incl. the concessions and the Union Bank, the PEIR companies P1-P7) | 10 (2H 3H 4H 5H 6H 2+ 3+ 4+ 7 D) | 10 | 58 |

Entity types (`ENTITY_TYPES`): 0 pad, 1 global, 2 player, 3 major, 4 minor, 5 national, 6 private,
7 concession, 8 minor_proxy, 9 train_type, 10 phase. Corporation kinds come from `CorpType`, except 1822MX's
NdeM (a major in the title data), which is typed national since version 2: no player presides it, the pool owns
it, its shareholders lay its track and it pays out by itself, as 1867's CN does. Company kinds are "private"
except in the 1822 family, where `C<n>` is a concession (linked to the major it founds) and `M<x>` is the
bid-box proxy of minor `<x>` (linked to it).

Closed corporations and companies keep their tokens (with `closed` = 1): indices never move during a game. 1846
(v4): a corporation the setup removed (the GREEN group's) reads `closed`, and so does a company of the title's list
the game does not hold (`first_ed`'s Boomtown and Little Miami, the Pass cards beyond the player count). 1871 (v5)
likewise: the Ice Boats at 3 players and the two PEIR companies the Mainline's and the Shortline's towns never get.

### Seats

Seats are the players in seating order (`BaseGame.players`, the descriptor vocabulary's players), rotated so that
seat 0 is the player deciding the current move -- the mover rule of 1830's canonical encoding
(`acting_player_id_pub`: the active player, or the active corporation's president), and for the 1822 family Ruby's
`acting_for_entity` (`g1822_acting_player`'s logic: a company's owner, the NdeM's chooser, ...), and for 1846
`g1846_acting_player`'s rule plus its receivership rule (v4: the first non-bankrupt player decides a receivership
corporation's moves; "Version 4"), and for 1871 Ruby's `acting_for_entity` (v5: the Union Bank's owner decides the
Union Bank's moves and those of a corporation it presides; "Version 5"). With nobody to move
(a finished game) the rotation is 0. `meta[5]` is the rotation: seat k is player `(k + rotation) mod n` of the seating
order. (1830's legacy encoder rotates the players sorted by id; every game `titles.new_game` builds numbers its
players 1..n in seating order, so the two agree there.) The 1822 family reorders `BaseGame.players` every Stock Round
(by cash, Ruby's `reorder_players`), so there the rotation indexes the order *as it stands*, not the order the game
started in: per-player values kept in the starting order (outcomes, rewards) reach the seats by player id
(`generic_data.seat_order`; `docs/rl_model.md` "1822 family", "Seats"). 1846 reorders its players every Stock Round
too (Ruby's `reorder_players`, after the last to act): the same holds. Python reads the mover as
`BaseGame.rl_mover()` (= `players[meta[5]]`). Seats beyond the player count are padding
(type 0, masked).
Every per-seat column (`pct_seat_k`, `bid_seat_k`) and seat pointer uses the rotated seats. `MAX_SEATS` stays 6.

### Feature schemas

Money is divided by **sc** = the game's starting cash per player; share-market prices by the title's highest market
price; stop revenues by its highest stop revenue (catalog tiles, preprinted hexes, offboard tiers); lay and border
costs by its highest such cost; train prices by its dearest train; company revenue by its highest company revenue.
The values are in `rl_spec_info(title)["normalizers"]`.

Version 2's columns (marked v2) come after version 1's in every schema and are 0 for 1830 and 1867; version 4's
(v4) come next and are 0 for every title but 1846; version 5's (v5) come last and are 0 for every title but 1871.

**global** (52)

| feature | value |
|---|---|
| bank_cash | bank / initial bank |
| bank_broken, game_end_triggered, final_turn_set, finished | flags (1822 family: its latched trigger; final_turn_set = the game ends after this OR, "current_or", vs after the set) |
| turn | turn / 20 |
| round_num, total_ors | OR k of the set / ORs in the set; ORs in the set / 3 |
| phase_index | phase / (phases - 1) |
| num_seats, cert_limit, starting_cash | n / 6; limit / 30; sc / initial bank |
| loans_remaining, loan_value, loan_interest | / title loans; / sc; / loan value (0 without loans) |
| market_pool_limit | percent / 100 |
| tiles_laid_this_turn, tokens_placed_this_turn, route_revenue | / 2; count; this turn's revenue / sc |
| auction_discount, auction_active | / sc; a lot (waterfall auction, single-item lot, 1867 stock-round minor auction) is running |
| sold_this_turn, bought_this_turn, parred_this_turn, consecutive_passes | stock-round turn state; passes / seats |
| events_fired, trainless_majors, pending_tokens, crowded_corps | / 8, / 4, / 2, / 2 |
| sr_idle (v2) | in a stock round with nothing sold, bought or bid yet this game (the first SR ending so ends the game: Ruby `GAME_END_ON_NOTHING_SOLD_IN_SR1`) |
| debt_interest, bid_tokens (v2) | player debt interest rate / 100; bidding tokens per player / 10 |
| bids_this_turn (v2) | bids this stock turn / bids allowed per turn (`bidding_tokens_per_action`) |
| upgraded_this_turn (v2) | the operator has upgraded a tile this turn |
| pullman_attached, grain_attached, attach_skipped (v2) | this turn's route choices: the pullman / 1822CA's grain train attached; attachments declined / 2 |
| rule_plus_expansion, rule_plus_no_removals, rule_plus_single_stack, rule_tax_haven_multiple (v3) | 1822's optional rules in play (`schema::RULE_FLAGS`): 1822+, its No Removals / Single Stack modifiers (0 without 1822+, which they need), the multi-share tax haven; 0 for every other title |
| rule_first_ed, rule_second_ed_co, rule_issue_until_dividends (v4) | 1846's optional rules in play (`schema::RULE_FLAGS_1846`); 0 for every other title |
| issue_window_open (v4) | 1846: the operating corporation may still issue or redeem this turn (rules 6.2: step A only; with `issue_until_dividends` until Dividend) |
| draft_cards_left (v4) | 1846: cards left in the blind draft's deck / 20 (public: the deck's size) |
| tranche_open, tranche_slots_free, tranches_filled (v5) | 1871: a company may be started (par, split) now -- a free tranche slot, the tranche before done (`tranch_available?`); free slots in the current tranche / 3; tranches filled / 4 |
| split_state (v5) | 1871: the split's choice under way / 6 (1 branch, 2 stations, 3 par, 4 trains, 5 money, 6 the Hunslet) |
| ub_bought, par_prices_left (v5) | 1871: the Union Bank's one purchase of the stock round is made; the market's par cells left / 4 (the 5H, the 3+ and the 7 each remove one) |

**player** (26): present, is_mover, cash (/ sc), certs (/ cert limit, counted as the engine's
`num_certs_internal`; the 1822 family: `g1822_num_certs`, which takes P16 / P11 off and leaves the NdeM and owner-only
companies out), cert_room, priority_deal, order_pos (stock / auction order from the priority deal / (n - 1)),
committed_bids (/ sc; the 1822 family: Ruby's `committed_cash`, the bids the player is winning), net_worth (cash +
shares at market + company face values, / sc / 4; the 1822 family: the engine's score, `g1822_player_value`: debt off,
the tax haven's value on), share_value (/ sc / 4), company_value (/ sc), bankrupt, passed, presidencies (/ 4),
sold_corps (corporations sold this stock round / 4), debt (1822 player debt / sc); v2: bid_tokens_left (bidding tokens
not on a company / tokens per player: the generator's bid limit), certs_with_bids (certificates + winning bids / cert
limit: the limit a new bid checks), double_cash (chose P7 / P9's double cash this round), in_queue and queue_pos
(the player is in the current sub-step's queue and where, / (n - 1): 1822MX's NdeM tile layers, token choosers,
bidders still in), tax_haven_value (the tax haven this player owns, its cash + shares / sc); v4: draft_picks (cards
the player has taken in 1846's blind draft / 4: public, one a turn); v5 (1871): auctioneer (offers the lot up, or with
none up is to offer next), receiver (must buy the lot at face if both bidders pass), pile_left (companies left in the
player's auction pile / 5). 1871 also fills v2's in_queue / queue_pos with the lot's two bidders and tax_haven_value
with the Union Bank's worth (cash + shares at market) for its owner.

**corporation** (major / minor / national, 58)

| feature | value |
|---|---|
| started, floated, operated, closed | flags |
| cash | / sc |
| share_price, par_price | / max market price |
| market_row, market_col | / rows, / columns |
| zone_par .. zone_endgame (9) | the current cell's types over `MARKET_ZONES` (a 1867 cell can carry several) |
| ipo_units, market_units, other_units | share units in the treasury / IPO, the market pool, other holders (another corporation, 1822's tax haven), / total units |
| total_units, president_units | units / 10; president cert units / total |
| share_unit_pct, float_pct, incremental_cap | / 100; / 100; flag |
| tokens_total, tokens_placed, next_token_price | / 8; placed / total; / max token price |
| loans, max_loans | / the class's max loans; max loans / 10 |
| trains, train_room, train_limit | / 4 (the phase's limit for its class) |
| or_order_pos, in_or_order, operated_this_or, is_acting | position in the live OR's order / (n - 1) |
| has_president, max_ownership, market_price_ipo, startable | startable = `corporation_startable` in this phase |
| home_reserved | its home reservation is on the map |
| destination_pending, exchange_tokens | 1822: destination token not placed; exchange tokens / 4 |
| pct_seat_0 .. pct_seat_5, pct_market, pct_ipo | percent / 100 |
| payouts (v2) | 1822PNW's regionals: dividends paid / 2 (acquirable after two) |
| winding_down (v2) | 1822MX: the NdeM is being privatized (its last run, the share cash-out, the token auction) |
| subject (v2) | the current decision is about it besides the actor: 1822PNW's merger (new major, both minors), an acquisition's selected minor, 1822CA's acquiring major in its bonus lay, a converting major, P20's minor, 1822MX's NdeM in its token auction |
| token_abilities (v2) | live corporation token abilities / 2 (1822: SECR's English Channel token, minor 14's £20 token) |
| pending_token (v2) | a home / float token waits to be placed |

**company** (private / concession / minor proxy, 39): value (/ sc), revenue (/ max; 1822's current revenue), closed,
owner_seat, owner_corp, unowned, auctionable, up_for_auction (remaining in the waterfall, the single-item lot, or in
an 1822 bid box -- in every round: the boxes the next stock round auctions), min_bid (/ sc: the waterfall's
`min_bid_for`; else the high bid + the title's bid step, or the company's `min_bid`), high_bid, num_bids (/ seats),
discount, no_buy, ability_used, ability flags (blocks_hexes, tile_lay, teleport, exchange, no_buy, shares, hex_bonus,
close; 1822 family: tile lay / teleport from the family ability table), bid_seat_0..5 (/ sc); v2: cash (the company's
own money / sc: the tax haven's cash, 1822's phase-revenue privates' accrued cash), holdings_value (the tax haven's
shares at market / sc), bidbox_slot ((k + 1) / boxes in its row, 0 = in no box), bidbox_first (the first minor box:
unbid at the round's end it is removed with the next train exported; 1822MX: the NdeM takes it over), uses_left
(remaining ability uses / 3, an ability without a count 1, P5's own token ability included), used_this_or (per-OR uses
spent / allowed: 1822CA's P14-P18), assigned (its assignment is on the map; its `ent_hex` home is that hex),
subject (a company mid-use: SpecialTrack / SpecialChoose; 1822CA's sawmill while its owner chooses), holds_train (a
train private's reserved train: also a `trains` relation to the type); v4: hidden (its holder is hidden from the
mover: 1846's blind draft, the deck below the offered cards or another player's pick); v5: in_pile (1871: in a
player's auction pile, not yet offered; the seat is a `pile` relation).

**train type** (20): distance (/ 8, capped), unlimited_distance (>= 99: 1822's E, P+), multiplier (/ 2), price
(/ max), depot_count (/ base count; unlimited supply: 1 while any), depot_log (log1p / log1p(20)), pool_count (/ 4),
unlimited_supply, base_count (/ 10; unlimited 1), held_count (/ 8), rusted, obsolete (its phase reached), available
(next up, or `available_on` reached with cards in the depot), next_up, max_discount (best trade-in / price), events
(/ 3), variant (a type without cards of its own: 1822's '2', 'E'; 1846's N/M variants); v4: visit (an N/M train's
stops visited / 8: 1846's 3/5, 4/6, 7/8, whose `distance` is the N they pay; 0 for a plain train); v5: hex_distance
(1871's H trains: the distance counts hex edges crossed, every stop scores), towns_free (1871's + trains: towns do not
count toward the distance).

**phase** (22): current, past, index (/ (n - 1)), train_limit, minor_train_limit (/ 4), operating_rounds (/ 3), tiles
yellow / green / brown / gray, a flag per `PHASE_STATUSES` entry, st_other.

### Entity pointers (`ent_ptr`, 4 columns: owner, link, phase_a, phase_b)

| type | owner | link | phase_a | phase_b |
|---|---|---|---|---|
| global | acting entity | priority-deal seat | current phase | current lot (company or corporation); 1822 family (v2): the decision's subject, the first corporation (else company) with the `subject` feature |
| corporation | president seat (1871, v5: the Union Bank's company where the Union Bank presides) | 1822PNW: associated major (of a minor); 1822: the founding concession (of a major) | | |
| company | owning seat or corporation (1822CA's closed sawmill, v2: the corporation its bonus goes to; 1846's draft: only the mover's own picks) | 1822: the minor a proxy stands for / the major a concession founds; 1846 (v4): the corporation it is assigned to (Meat Packing, the Steamboat, Boomtown); 1871 (v5): a PEIR company's town company (P<n>: town n) | | |
| train type | | | rusts-on phase | obsolete-on phase, else available-on phase |
| phase | | | train type whose purchase starts it | |

`ent_hex` (home, destination): corporation home (title data; 1822PNW's P20 override; else the hex of its first placed
token, which covers 1867's chosen homes) and 1822 destination; company: the first hex its abilities name (v2: once
an assignable company is assigned -- 1822PNW's P15 paper mill / P17 ski haus, 1822CA's P13 sawmill -- the hex it is
assigned to).

## Hexes

Hex order = map order (`GameTitle::hex_definitions()` = `BaseGame.hexes` = the descriptor vocabulary's `hex`), so a
descriptor's `hex` addresses the hex token directly. (1830's frozen action layout keeps its historical hex order for
its indices; its descriptors already map into map order.)
`rl_spec_info(title)` carries `hex_coords`, `hex_axial` (H, 2) (axial (q, r); hex distance = (|dq| + |dr| + |dq + dr|) / 2,
pointy maps from doubled-width, flat from doubled-height coordinates), `hex_neighbors` (H, 6) (spec hex index across
each edge, -1 off-map; the engine's adjacency) and `hex_pos` (H, 2) (normalized x across, y down).

**Hex features** (117)

| columns | features |
|---|---|
| 0-1 | pos_x, pos_y |
| 2-7 | tile color one-hot: white, yellow, green, brown, gray, red |
| 8-10 | tile_laid, preprinted (the map's own tile: city / town / offboard / path / preprinted DSL), has_label |
| 11-16 | rotation one-hot (laid tiles only; track bits are already rotated) |
| 17-21 | cities / 6, slots / 6, free_slots / 6, towns / 2, offboard |
| 22-29 | max city revenue, max town revenue, offboard revenue in the current phase, its yellow / green / brown / gray tiers (undefined tiers fall through as `phase_revenue` does), offboard_grouped -- revenues / max stop revenue |
| 30 | upgrade_cost / max lay cost |
| 31-37 | terrain flags over `TERRAINS` (mountain, water, hill, swamp, forest, river), terrain_other |
| 38-43 | impassable wall per edge |
| 44-49 | unpaid border crossing cost per edge / max lay cost (1867's waters, 1822's live borders) |
| 50-98 | track (49): 15 direct edge-edge pair bits, 15 edge-edge bits joined through a stop or junction, per edge whether it reaches a city / town / offboard (6 x 3), junction flag |
| 99-105 | blocked (a live private blocks lays here), hex_bonus (open companies' route bonus here / max stop revenue), tokens / 6, neutral_tokens / 6, extra_tokens / 2 (1822CA's tokens outside slots), reserved_slots / 6, laid_this_turn |
| 106-116 (v2) | cubes (builder cubes on the hex's tile / 2: 1822PNW, 1822MX), forest (1822PNW's forest marker: +$10 a route crossing it, no upgrade), assigned (company assignments on the hex: 1822PNW's P15 / P17, 1822CA's P13), assignment_bonus (the route bonus of the hex's assignments and forest / max stop revenue: forest 10, ski haus 30, the paper mill's phase amount, the sawmill's chosen bonus), grain_elevator, port_west, port_east (1822CA), dest_tokens / 2, coal_tokens / 2 (1822PNW) -- the kinds of the slots' tokens --, token_for_sale (1822MX's NdeM token auction: the next price of the token here / sc), token_on_block (that token is the one being bid on) |

The track block replaces 1830's per-city edge bits: "edges i and j share a stop" identifies an OO city, a three-city
Montreal or 1822's six-city London without a per-city slot dimension. Edge numbers are relative to the title's layout
(pointy vs flat); the title embedding tells them apart.

**Slots.** Each city's slots, then its extra tokens, in city order, up to `S_MAX` = 8 per hex (the most on any
registered map is 6; the tests assert no tile in any catalog exceeds 7 and no walk truncates). `hex_slot_city` gives
each slot's city.

**Tile ids** (`hex_ids[..., 1]`): 0 no laid tile (blank, preprinted), `k + 1` = `tile_ids[k]`
(`rl_spec_info(title)["tile_ids"]`, the title's tile manifest order `tile_counts()` = the descriptor vocabulary's
`tile`), `len + 1` a tile not in the list.
`rl_spec_info(title)["tile_feat"]` (T, 64) gives each catalog tile at rotation 0: color, label flag, stops, revenues,
upgrade cost, the same 49 track features and its supply -- for tile embeddings that generalize across titles (the
LayTile head's P(tile | hex) in B2).

## Relations (`rel`)

| kind | src -> dst | value |
|---|---|---|
| 1 shares | seat or corporation -> corporation; the 1822 family's tax haven (its company, P16 / P11) -> corporation (v2); 1871's Union Bank (its company, UB) -> corporation (v5) | percent held / 100 |
| 2 president | seat -> corporation; 1871's Union Bank company -> a corporation it presides (v5) | 1 |
| 3 owns_company | seat or corporation -> company | 1 |
| 4 trains | corporation -> train type; an 1822 train private -> the type of the train it reserves (v2) | trains of that type / 4 |
| 5 bid | seat -> company (waterfall, single-item, 1822 bid boxes) or corporation (1867's stock-round minor auction; 1822MX's NdeM token auction, the high bid, v2) | price / sc (may be 0) |
| 6 sold | seat -> corporation sold this stock round | 1 this turn, 0.5 earlier |
| 7 pile (v5) | seat -> company in its auction pile, not yet offered (1871) | 1 |

Treasury, IPO and market-pool holdings are corporation features, not relations. Relations come in a fixed order
(corporations in title order, then companies, bids, sales), so an encoding is deterministic. The longest list seen in
the walks: 80 (1830), 69 (1867), 52 (1822CA).

## Meta

`meta[b]` = (title id, round kind, step kind, acting entity index or -1, number of seats, rotation, finished, OR k of
the set or 0).

* **Round kind**: the live round (1822 family: its own round, `Choices` and PNW's `Merger` included; 1846: its own,
  the blind draft `Draft`, which `g1846_sync_round_view` mirrors as a stock round).
* **Step kind**: the step the current decision belongs to. 1822 family and 1846: Ruby's `active_step` (1846's two
  BuyCompany steps are one id). 1830 / 1867: read off the
  round state without the step machinery's `&mut` evaluation: MajorTrainless, pending home tokens, discards and a
  pending DH teleport first, then the auction / stock / merger round's step or the operating turn's program counter;
  1867's in-stock-round minor auction is its own id (`BuySellParSharesViaBid`). On 9,318 positions of 1867 walks it
  equals the step of the generator's legal moves every time (cargo test `random_walks_1867`).

## Vocabularies

| list | ids |
|---|---|
| `TITLES` | 1830, 1867, 1822, 1822PNW, 1822MX, 1822CA, 1846, The Old Prince 1871 -> 1..8 (0 unknown) |
| `ROUND_KINDS` | none, Auction, Stock, Operating, Merger, Choices, Draft (6, v4: 1846's blind draft) |
| `STEP_KINDS` | none + the shared `StepKind` names + the 1822 `g1822::Step` names (a shared name is one id) + `BuySellParSharesViaBid` (38 entries to version 3), then 1846's own: DraftDistribution (38), TrackAndToken (39); its other steps share existing names; then 1871's own (v5): Auction (40, its pile-and-offer auction), SplitCorporation (41), HunsletPurchaseTrain (42); its BuySellParSplitShares is BuySellParShares, its other steps share existing names |
| `LABELS` | 0 none, 1 unknown, then B, NY, OO, M, O, T, Y, BM, C, EC, L, S, Por, Sea, MC, A, CP, Q, W, YP, then 1846's Chi, E, Z (v4), then 1871's X, CX (v5; its T is 1867's) |
| `TERRAINS` | mountain, water, hill, swamp, forest, river (+ other) |
| `PHASE_STATUSES` | can_buy_companies, export_train, can_buy_trains, can_acquire_minor_bidbox, can_par, full_capitalisation, minors_green_upgrade, minor_float_phase1/2/3on, can_convert_concessions (+ other) |
| `MARKET_ZONES` | par, par_1, par_2, convert_range, max_price, no_cert_limit, unlimited, multiple_buy, endgame (1871's cells, v5: `par`, `par_1`, `par_2` as named, `par_3` ($58) reads `par` alone, the 400 cell's `pays_bonus` reads `max_price`; no zone appended, the corporation token being full) |
| `RELATION_KINDS` | pad, shares, president, owns_company, trains, bid, sold, then pile (v5) |

`vocab_covers_every_title` (cargo) fails when a title's tiles, preprinted hexes, phases or market use a label,
terrain, status or zone missing from these lists: a new title appends to them (never reorders) and bumps nothing else.

## Throughput (single thread, CPU, release build)

Positions from random walks, 4 players, encode only (cargo `bench_encoders`, ignored by default):

| title | token encoder | 1830 encoder (`encode_canonical`) |
|---|---|---|
| 1830 | 24-27 us (~38k/s) | 18-19 us (~55k/s) |
| 1867 | 36-41 us (~26k/s) | -- |
| 1822 | 78-110 us (~10k/s) | -- |
| 1822CA (5p) | ~100 us (~10k/s) | -- |

So on 1830 the token encoder costs ~1.4x the frozen encoder (it writes ~10k hex floats against ~3.6k). Stacking a
batch costs ~3 us per position (1830 / 1867, plain) and ~8-10 us with map de-duplication (hashing the hex block);
1822 maps are 2-3x larger. Through Python (`rl_encode_batch` incl. numpy, `pytest -m benchmark`): 1830 25-28k
positions/s against `encode_games`' 42-50k/s; 1867 20-22k/s. Timings vary +-15% on the shared machine (+-30% on
a loaded one).

**Version 2, the 1822 family** (same bench, now with every family title; 2026-11-13, load high):

| title | token encoder | of which Ruby's active step |
|---|---|---|
| 1830 4p | 22-25 us (~42k/s) | -- |
| 1867 4p | 42-45 us (~23k/s) | -- |
| 1822 4p | 87-92 us (~11k/s) | 11 us |
| 1822PNW 4p | 77-83 us (~12.5k/s) | 7-8 us |
| 1822MX 4p | 64-69 us (~15k/s) | 8 us |
| 1822CA 5p | 105-112 us (~9k/s; one run at 136) | 13-17 us |

Version 1 evaluated Ruby's `active_step` twice per encoding (mover, step kind); version 2 evaluates it once and
hands it to both. That saves the second, cache-warm evaluation (~3-5 us), within the machine's noise: before / after
on the same bench, 1822 95 -> 87-92 us, 1822CA 105-112 -> 105-112 us. Where the rest goes (a section timer, warm,
1822 / 1822CA): the hex loop ~21 / ~27 us (211 / 279 hexes, ~100 ns a hex), the entities ~24 / ~27 us (127 / 138
tokens: per company and corporation several `BTreeMap<String, _>` lookups into the family's state), holdings and
reservations ~6 us, relations ~2 us, the family state (bid boxes, subjects, assignments) ~2-6 us, the clip pass ~4 us.
A further 1.5-2x would need those per-entity string-keyed lookups turned into per-title indexed arrays; not done (the
encoder is ~1% of a position's model forward on the CPU, see `docs/rl_model.md` "Model fit across titles").

**Version 4, 1846** (same bench, 2026-12-17, the machine loaded by a training run): 1846 4p 44.5 us (~22k/s; its
active step is the round's memo); the other titles as before (1830 22.7, 1867 47.7, 1822 88.3, 1822PNW 91.4,
1822MX 87.4, 1822CA 5p 113.9 us).

**Version 5, 1871** (2026-12-17, the machine loaded by a training run; Python `rl_encode_batch` one position at a time,
numpy included, so not comparable to the cargo bench above): 1871 4p ~72 us a position against 1846 4p ~41 us measured
the same way (1871's tranches, piles and Union Bank are read per corporation / company from its own state).

## Tests

```bash
# cargo (the PyO3 test binary needs the venv's libpython; docs/verification_rituals.md)
PY="$(pwd)/.venv/bin/python"; LIBDIR="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
(cd engine-rs && PYO3_PYTHON="$PY" LD_LIBRARY_PATH="$LIBDIR" cargo test --release --no-default-features rl::encode)
(cd engine-rs && PYO3_PYTHON="$PY" LD_LIBRARY_PATH="$LIBDIR" cargo test --release --no-default-features rl::encode::tests::bench -- --ignored --nocapture)
CUDA_VISIBLE_DEVICES= uv run pytest tests/agent/alphazero/test_generic_tokens.py
CUDA_VISIBLE_DEVICES= uv run pytest -m benchmark -s tests/agent/alphazero/test_generic_tokens.py
```

Cargo: random walks of 1830 at 2-6 players, 1867 at 3-6 and each 1822-family title at both ends of its 3-6 range,
encoding every position and checking shapes, finite and clipped values, entity types and padding, pointer validity
(token / reservation pointers name corporations, owners name seats or corporations, train / phase pointers name
phases / train types), every token on the map appears exactly once among the pointers, share holdings add up to each
corporation's certificates, cert counts equal the engine's, seat 0 is the mover, relations valid and unique, the
1867 step kind agrees with the generator, determinism (twice and on a clone); vocabulary coverage of every title;
geometry (axial coordinates vs the engine's adjacency, both ways); the 1822 company kinds; mixed-title batch padding
and map de-duplication; seat rotation. pytest: the same on 1830 / 1867 walks through the Python API, plus
`TokenTrunkStub` forward / backward on a mixed 1830 + 1867 batch and padding invariance (a position alone or in a
padded mixed batch gives the same value logits).

Version 2 added: `v1_columns_of_1830_and_1867_unchanged` (cargo: digests of version 1's columns over six fixed
walks -- 1830 at 3 / 4 / 6 players, 1867 at 3 / 4 / 6, ~6,600 positions -- taken from version 1's encoder, and every
appended column 0 / pointer -1; see "Version 2" below), `g1822_family_v2_features` (cargo: 2,500-move walks of each
family title at both ends of its range; which v2 features the walks reach, a company is up for auction exactly when
it is in a bid box, the net worth is the engine's score, the lot pointer names a subject, the tax haven's shares come
from its company), pytest `test_v2_columns_are_zero_for_1830_and_1867`, `test_g1822_family_encodes` (family positions
in a batch with 1830's).

## The PyTorch stub

`generic_tokens.TokenTrunkStub` exists to prove the arrays are consumable; it is not the model (B2 is): a per-type input
projection of `ent_feat` (+ type embedding + the owner pointer's embedding), hex features + label embedding with each
slot's token and reservation pointer resolved to the corporation's embedding, entity self-attention with a relation
bias (a learned per-head constant and value scale per relation kind and direction), hex self-attention with a per-head
bias per clipped hex distance (from `hex_axial`), entity -> hex cross-attention biased where the corporation holds a
token, FiLM on embedding(title) + embedding(round kind) + embedding(step kind), and per-seat value logits (six, absent
seats -1e4). No policy or price head.

## Descriptors -> tokens

A1's descriptor fields (`docs/rl_descriptors.md` §2, §4) index the tokens without a lookup table:

| descriptor field | token |
|---|---|
| `hex` | hex token `hex` (same map order) |
| `city` | the slots of that hex whose `hex_slot_city` is `city` |
| `tile` | tile table row `tile` (`tile_feat`; `hex_ids` tile id = `tile + 1`) |
| `ent0` / `ent1` of kind corporation / company / train | entity `base[kind] + index`, `base` = `rl_spec_info(title)["descriptor_entity_base"]` (`e_corp0`, `e_company0`, `e_train0`) |
| `via` (a company) | entity `base["company"] + via` |
| a player (seating-order index p) | seat token `1 + (p - rotation) mod n` (`RlSpec::descriptor_entity`) |

Pinned by `token_orders_are_the_descriptor_vocabularies` (every title's orders equal `rl::Vocab::for_title`, and
`BaseGame.hexes` is that hex order), `descriptors_index_the_tokens` (every one of 1830-v1's 26,537 descriptors names
the token of its vocabulary entry) and pytest `test_descriptors_address_tokens` (legal 1830 indices of walk positions:
their hexes, cities and entities are real tokens of the same encoding).

## Version 2: the 1822 family (2026-11-13)

Version 1 listed as not encoded: 1822 player debt interest, the tax haven's holdings as a holder token, 1822PNW's
builder cubes and hex assignments, 1822MX's NdeM state, 1822CA's sawmill and grain. Version 2 encodes them and the
rest of the family's state a player acts on, as generic columns and relations rather than per-title slices (every
column above marked v2). Per title:

| | what version 2 adds |
|---|---|
| all four | the bid boxes (`bidbox_slot`, `bidbox_first`: an unbid first minor box is removed with a train), bidding tokens (`bid_tokens`, `bid_tokens_left`, `bids_this_turn`, `certs_with_bids`), the debt interest rate, `sr_idle` (the first SR ending idle ends the game), the train privates' reserved trains (`holds_train` + a `trains` relation), ability uses left, live corporation token abilities, pending home tokens, destination / coal token kinds in the slots, `upgraded_this_turn`, the pullman attachment, double cash, the decision's subject (merger, acquisition, conversion, a company mid-use) as a feature and the global lot pointer; fixed for the family: game-end flags (version 1 read the shared engine's, which the family never sets: always 0), committed cash (winning bids, Ruby's), cert count (the family's own), net worth (the score) |
| 1822 | the tax haven (P16) as a holder: `shares` relations from its company token, its `cash` and `holdings_value`, the owner's `tax_haven_value`; P15 / P20's accrued phase revenue as company `cash`; SECR's / minor 14's token abilities |
| 1822PNW | builder cubes per hex, forest markers, the paper mill (P15) and ski haus (P17) assignments (hex `assigned`, `assignment_bonus`; the company's `ent_hex` home = its hex), regionals' payouts toward acquisition, the merger's minors and new major as subjects |
| 1822MX | the NdeM typed national, `winding_down` while privatized, its token auction (hex `token_for_sale` / `token_on_block`, the high bid as a `bid` relation to the NdeM, choosers / bidders as the player queue), its shareholders' tile-laying queue; builder cubes |
| 1822CA | the sawmill (P13: its hex, open / closed bonus, the closed sawmill's owner corporation as the company's owner pointer), grain elevators and east / west ports per hex, the grain attachment and declined attachments, per-OR uses of P14-P18, the tax haven (P11, several shares) |

**1830 and 1867 are unchanged**: every version-1 column is bit-identical and every appended column 0 (pointers -1).
Checked two ways: cargo `v1_columns_of_1830_and_1867_unchanged` pins digests of version 1's columns over six fixed
walks (~6,600 positions; the digests were taken with version 1's `rl/encode` sources, 46c879b, and are the same on
six runs), and before the change 7,616 positions of 1830 (2-6 players) and 1867 (3-6) random walks were encoded by
version 1 and again by version 2 and compared array by array (all identical; the family's changed version-1 columns
were exactly the intended ones: game-end flags, certs / cert_room, committed_bids, net_worth, the lot pointer, the
assigned companies' hex, the closed sawmill's owner, the NdeM's type, the new relations).

**Pointer targets for the family's descriptors** (for the action-layout side, `docs/rl_descriptors.md`): every
choice the family's generators offer points at an existing token -- no new token kind is needed:

| choice | token |
|---|---|
| a bid on a bid-box company; a concession's par; P20's / a merger's minor; a token-auction winner's buying major (`merge`) | the company / corporation token (`descriptor_entity_base`) |
| the NdeM token up for auction (`remove_token`), a pending / destination / P10 extra token, an assignment (`assign` hex) | hex token `hex` (+ `city`: the slots whose `hex_slot_city` is that city); the auctioned token's hex carries `token_for_sale` / `token_on_block` |
| a train choice (attach the pullman / grain train to a train, discard) | the train-type token of the chosen train (instances of one type are interchangeable for these choices; the attachment state is a global feature) |
| the tax haven's buys (`<CORP>_ipo` / `<CORP>_market`) | the corporation token (+ the source as the descriptor's choice / flags) |
| a bid on the NdeM token | the NdeM corporation token (the high bid is its `bid` relation) |

A multi-step decision's other party (the minor being acquired, the merger's new major, the auctioned NdeM) is marked
`subject` and named by the global lot pointer, so a descriptor row need not carry it.

## Version 3: 1822's optional rules (2026-11-14)

The user moved 1822's data and self-play onto the 1822+ rules (2026-11-14, `docs/rl_model.md` "1822+: the optional
rules"), so one 1822 network plays every combination of 1822's four options (Ruby `g_1822/meta.rb`): 1822+
(`plus_expansion`: six more minors, three more privates, the privates in three category bid boxes, three privates
removed at setup), its modifiers No Removals (`plus_expansion_no_removals`) and Single Stack
(`plus_expansion_single_stack`), and the multi-share tax haven (`tax_haven_multiple`). What the state already shows
and what it does not:

| option | visible in a version 2 encoding? |
|---|---|
| 1822+ | partly: base rules close minors 25-30 and P19-P21 at setup (their tokens read `closed`), but closed companies are common later (bought minors, phase closures), so late positions do not tell |
| No Removals | at setup only (three privates closed), and its effect ends there |
| Single Stack | no: which private fills an emptied box (one stack vs the next of the same category) is a rule, not state |
| tax haven multiple | no: whether P16 may buy more shares is a rule |

Version 3 appends one global flag per option (`schema::RULE_FLAGS`, global columns 37-40): 1 when the game's
`optional_rules` hold it and, for the modifiers, 1822+ too (a modifier without 1822+ changes nothing in Ruby or the
engine: it reads 0, and the pipeline drops it from a game's rules, `titles.TitleSpec.canonical_rules`). Flags are
read from 1822 games only: 1822CA's built-in multi-share tax haven is its title's rule, and 1830's / PNW's / MX's
own options are not flags (those titles play base rules), so every other title's flags are 0. The packed entity
width `F_ENT` (58) does not change (the global token's 41 columns fit), so model shapes do not either, and a
version 2 checkpoint loads under version 3 (`model_generic.COMPATIBLE_ENCODER_VERSIONS`): its inputs are unchanged
everywhere it was trained; the flags meet untrained weights (fine-tune on 1822+ data before use there).

**Bit-identity.** Before the change 105,169 positions were encoded by version 2 and again by version 3 and
compared array by array (every token array, the global token's columns from 37 on aside): the replays of up to 8
fixtures of every title (1830, 1867, 1822 including its 1822+ fixtures, PNW, MX, CA), 4 scrape games of each of
1822's 16 recorded rules combinations (inert modifiers included) and 6 scrape games each of PNW, MX (3 with
`higher_cert_limit`) and CA. Every version 2 column was identical; the new columns were 0 except 1822's flags,
which named each game's options exactly (16 combinations; a modifier without 1822+ read 0). Tests: cargo
`rule_flags_follow_the_options` (walks under seven combinations, the flags on every position; a fresh game under
the tax-haven option encodes as the base game but for its flag; other titles' flags 0) and
`v1_columns_of_1830_and_1867_unchanged` (its digests unchanged, appended columns 0); pytest
`test_v3_rule_flags_name_the_1822_options`, `test_v2_columns_are_zero_for_1830_and_1867` (now also the v3 columns),
`test_checkpoint_round_trip_and_refusals` (a version 2 checkpoint loads, version 1 does not).

## Version 4: 1846 (2026-12-17)

Step 2 of making 1846 an RL title (step 1: its layout `1846-v1`, `docs/rl_descriptors.md` §10). 1846 runs on its own
step machine (`crate::g1846`) with its own share pool, market and round state in `G1846State`; the shared fields the
encoder reads for 1830 / 1867 (`Corporation::shares`, `share_price`, the shared stock and operating round) stay empty
or are a fresh mirror for it, so version 4 reads 1846's state where it lives, as version 2 does for the 1822 family:

| | 1846's source |
|---|---|
| mover, round, step | `g1846_active_step` (Ruby's memo) and its current entity; the draft is round kind `Draft`; steps by Ruby class (DraftDistribution and TrackAndToken new ids) |
| holdings | the share pool: a corporation's own certificates are its treasury (`ipo_*`), the pool's the market's, a player's their seat's (`rl_g1846_holdings`); presidents are `Corporation#owner` (none before the par and in receivership), a minor's owner |
| corporations | the 1-D market cell (price, row / column, `zone_par`; no par price is kept: `par_price` 0, `market_price_ipo` 1), `CorpSt` (`ipoed` = started, `operated?`), units from the pool (10, the president's 2), trains toward the limit without the obsolete ones, live token abilities (ERIE's, IC's, PRR's, B&O's reserved stations); a removed corporation is `closed`; a receivership one is started, floated and without a president |
| companies | the family's ability table for the `ab_*` flags and `uses_left` / `used_this_or` (the Steamboat's per-OR use), the hex it is assigned to (`assigned`, `ent_hex`), the corporation it is assigned to (the `link` pointer), a bankrupt player's inert private as `no_buy`, a company mid-way through its paired lays as `subject` |
| seats | `g1846_num_certs` (companies count once the draft has paid them), `Player#value` as `net_worth`, `passed` / `order_pos` from its draft / stock round (from the player to act), its stock round's sales |
| global | the game-end trigger, the operating turn's lays / token / revenue, the stock turn's sale / buy / par, passes, crowded corporations, `upgraded_this_turn`, the draft's last company as the lot (`auction_active`, the lot pointer) |
| hexes | the borders still standing (a paid one is gone on both sides), MC's and O&I's blocked hexes (`blocks_hexes`, a bankrupt player's inert private's too), the turn's laid hexes, the reservations (`city_reservations` / `tile_reservations`); the v2 columns `assigned` / `assignment_bonus` (Meat Packing $30, Boomtown $20, the Steamboat $20 a port icon), `port_west` / `port_east` (the `W` hexes and the `E` group: the east-west route bonus) and `hex_bonus` (the E/W icons' amount there) |
| trains | the N/M variants are train types of their own (`GameTitle::rl_train_types`: 2 4 3/5 5 4/6 6 7/8; a variant has its train's phases, its own price and pay, `variant` 1, `visit` its M); counts by player count (`num_trains`); rust / obsolete triggers name trains, so the spec maps them to the phase that train starts |

**The blind draft (hidden information).** Ruby's `DraftDistribution` sets `company.owner` at once and keeps the deck
in order, but at the table a player sees only their own picks and their hand. While the draft runs the encoding
shows the mover (seat 0) their own picks (owner seat 0, their price in `committed_bids`), the offered cards (the
deck's top `players + 2`: `up_for_auction` with their price) and every other card -- below the offer in the deck or
picked by another player -- the same way: no owner, `hidden` 1. The number of cards each player has taken is public
(`draft_picks`, one a turn), and so is the deck's size (`draft_cards_left`). Nothing else reads the picks: certs and
net worth come from Ruby's own counts, which add a company once the draft pays for it; MC's and O&I's blocks hold
whether a player or nobody owns them. After the draft every owner is public. Tested by cargo
`g1846_draft_hides_other_picks`: at every draft position of 12 drafts (3-5 players), the deck below the offer
reversed (60 positions) and each other player's pick traded with an unseen card (156) encode identically for the
mover, while the same trade of the mover's own pick changes the encoding (24); `g1846_check` (below) asserts the
view on every walk position. The legal moves never showed more (the generator offers the chooser their hand). A
search tree still holds the true state (out of scope here: see the open points).

**The receivership mover.** A receivership corporation has no president (`g1846_acting_player` is None). Its run is
one forced move; a crowded one's DiscardTrain is a real decision that Ruby and the site take from any non-bankrupt
player. The RL rule (agreed with the site session): **the first non-bankrupt player in the current order**
(`BaseGame.players`, reordered every stock round) decides every move of a receivership corporation's turn. It is
`rl_mover_id`, so it is the encoder's seat 0 / rotation (`meta[5]`), the seat a search tree backs up (`mcts.rs`), and
Python's new `BaseGame.rl_mover()`. Tested by cargo `g1846_receivership_discard_mover` (8 discards built from walk
positions: a receivership corporation crowded with trains of two types during another operator's BuyTrain; seat 0,
the step kind, the acting entity, the generator's discard moves, a bankrupt first player passing it on) and on every
walk and human-game position.

**Rule flags.** `rule_first_ed`, `rule_second_ed_co` and `rule_issue_until_dividends` (the issue / redeem timing:
the printed rule 6.2 by default, Ruby's timing with the option; human games replay with it, self-play plays the
default) are global flags, and `issue_window_open` says whether the operator may still issue now.

**Widths and checkpoints.** The appended columns fit the packed widths: global 41 -> 46, player 22 -> 23, company
37 -> 38, train 17 -> 18 (`F_ENT` stays 58, the corporation's width; `F_HEX` stays 117), so model shapes do not
change. Version 2 and 3 checkpoints load (`model_generic.COMPATIBLE_ENCODER_VERSIONS = {4: (2, 3)}`): their inputs
are bit for bit the same on their titles, and they refuse 1846 positions (`check_inputs`: title id 7 is past their
vocabulary) until extended and trained.

**Verification (2026-12-17).**

* Bit-identity with version 3: 442,208 positions encoded by the version 3 engine (this branch's base, 2fd7788) and by
  version 4, every array compared by digest (`rl_encode_batch` of each position: shapes, dtypes, bytes): all
  identical. Fixtures of the six titles, `human_games/scrape_2026_10` samples (1830 120 raw exports, 1867 90, 1822
  110, 1822PNW / MX / CA 50 each) and 150 games of `human_games/1830_clean_all`: 1830 117,105, 1867 48,729, 1822
  100,445, 1822PNW 59,853, 1822MX 53,313, 1822CA 62,763 positions. Cargo `v1_columns_of_1830_and_1867_unchanged`
  (digests unchanged) and every earlier encoder test pass unchanged.
* Checkpoints: gpg1867_a4 u2000, gpg1822_a4 u800, gpg1822CA_a4 u1000 and bridge_1822PNW_sl final load under version 4
  and give bit-identical outputs (policy log-probs, price cells, win logits, scores) to version 3 on 160 positions
  each of their titles' scrape games.
* 1846: every position of step 1's index fuzz walks (`rl::g1846::tests::walks(1)`: 3-5 players x five rule sets x
  both policies, 30 games to their ends: 11,645 positions, 362 in the draft, 29 receivership turns) through the shared
  invariants and `g1846_check` (mover, draft view, scores, prices, removals) and on clones (cargo
  `g1846_fuzz_walks_encode`); random walks at 3-5 players (`random_walks_1846`); two lockstep walks, one encoded at
  every position, offer the same moves throughout (`g1846_encoding_leaves_the_game_alone`); 1,000 scrape games
  replayed with `issue_until_dividends` (949 base, 32 `second_ed_co`, 19 `first_ed`): 368,993 positions encoded
  without a panic, seat 0 = `rl_mover()` everywhere, 19 receivership runs, a fresh model's `check_inputs` on 10,745
  of their positions with legal rows; pytest `test_g1846_encodes`, `test_v4_columns_are_zero_for_other_titles`,
  `test_v4_rule_flags_name_the_1846_options`, `test_g1846_positions` (a small `GenericPolicyValueModel` forward /
  backward on 1846 batches mixed with 1830 / 1867, the Draft round included; a six-title model refuses them).

## Version 5: 1871 (2026-12-17)

Step 2 of making "The Old Prince 1871" an RL title (step 1: its layout `1871-v1`, `docs/rl_descriptors.md` §11). 1871
runs on its own step machine (`crate::g1871`) with its own share pool, 2-D market and round state in `G1871State`; the
shared round is a fresh stock-round mirror (`g1871_sync_round_view`) and the shared certificates are empty, so version
5 reads 1871's state where it lives, as version 4 does for 1846. The rules are the code's (the `pdf_*` options off, as
the recorded games and the training); no option is a flag.

| | 1871's source |
|---|---|
| mover, round, step | `g1871_active_step` and its current entity; rounds Auction / Stock / Operating; steps by Ruby class (`Auction`, `SplitCorporation`, `HunsletPurchaseTrain` new ids; BuySellParSplitShares = BuySellParShares, the two Exchange and the two BuyCompany steps one id each) |
| holdings | the share pool without the PEIR's deleted certificates: a corporation's own certificates are its treasury (`ipo_*`), the market's the market's, a player's their seat's, **the Union Bank's its company's** (`other_units`, a `shares` relation from the UB company, as 1822's tax haven) |
| presidents | `Corporation#owner`: a player's seat, or the Union Bank -- `has_president` 1, the owner pointer and a `president` relation from the UB company |
| corporations | the 2-D market cell (price, par price, row / column, zones above), `CorpSt` (`ipoed` = started, `operated?`, `float_percent`, the capitalization: a split parent's `incremental_cap`), the PEIR's shrinking shares (`total_units` = its certificates left, `share_unit_pct` its forced percent), trains toward the limit without the obsolete ones, `startable` = `can_par?` (the tranches), the split's parent and branch as `subject` |
| companies | the auction (`up_for_auction`, the minimum bid, the high bid and each seat's bid on the lot; `in_pile` and a `pile` relation from its seat for a company waiting in a pile), 1871's own ability table for the `ab_*` flags (VR blocks N18, MC / VR / SB / IB exchange, the concessions' and RA / RF's shares, the closes), the Union Bank company's `cash` (the Union Bank's) and `holdings_value` (its shares at market), a PEIR company's `link` to its town company, the Hunslet as `subject` while the split asks about it |
| seats | `g1871_num_certs` / the cert limit, `Player#value` as `net_worth` (the Union Bank's worth to its owner), the Union Bank's worth as `tax_haven_value`, `passed` / `order_pos` from the auction / stock round (from the player to act), its sales, the lot's two bidders as the queue, the auctioneer, the receiver, the pile |
| global | the game-end trigger (the D) and final turn, the operating turn's lays / token / revenue / upgrade, the stock turn's sale / buy / par, passes, crowded corporations, the lot (the company up, or the corporation being split), the tranches, the split's choice, the Union Bank's purchase, the par cells left; the bank is unlimited: `bank_cash` and `starting_cash` (/ the bank) read 0 |
| hexes | the city reservations (the town companies' homes), the PEIR's tokens (pointers to the PEIR), the neutral token at G11 (`neutral`), VR's block on N18 while it is open (`blocked`), the turn's laid hexes; no borders |
| trains | H trains (`hex_distance`) and + trains (`towns_free`), the unlimited D (`unlimited_supply`) |

**The Union Bank** (Ruby's `Player.new(-1, 'Union Bank')`) is not a seat: it never takes a turn, its owner acts for
it (`acting_for_entity`). It is its company's token (the UB company, owned by the seat that bought it): the
certificates it holds (`shares` relations from the company, the corporation's `other_units`), its cash (`cash`), its
holdings at market (`holdings_value`), and the corporations it presides (a `president` relation from the company, the
company as their owner pointer). **The mover** of a Union Bank move -- its purchase or par made by its owner, its
emergency sale -- and of a corporation it presides is the Union Bank's owner (`rl_mover_id`, the encoder's seat 0,
`BaseGame.rl_mover()`, the search tree's backed-up seat); with no step entity, the first non-bankrupt player.

**Widths and checkpoints.** The appended columns fit the packed widths: global 46 -> 52, player 23 -> 26, company 38 ->
39, train 18 -> 20 (`F_ENT` stays 58, the corporation's width, which gains nothing; `F_HEX` stays 117), so model shapes
do not change. The vocabularies grow append-only (title 8, steps 40-42, labels X / CX, relation kind 7 `pile`). Version
2, 3 and 4 checkpoints load (`model_generic.COMPATIBLE_ENCODER_VERSIONS = {5: (2, 3, 4)}`): their inputs are bit for
bit the same on their titles, and they refuse 1871 positions (`check_inputs`: title id 8 is past their vocabulary)
until extended and trained.

**Verification (2026-12-17).**

* Bit-identity with version 4: **248,383 positions in 414 games encoded by the version 4 engine (master d294baf's
  wheel) and by version 5, every array of `rl_encode_batch` digested per game (keys, dtypes, shapes, bytes): all
  identical**. The replays of the fixtures of the seven other titles, samples of `human_games/scrape_2026_10` (1830 60,
  1867 50, 1822 40, 1822PNW / MX / CA 25 each, 1846 50 games) and 80 games of `human_games/1830_clean_all`, every
  position before every action: 1830 62,526, 1867 26,861, 1822 36,763, 1822PNW 35,543, 1822MX 28,727, 1822CA 37,065,
  1846 20,898. (Eight 7-player 1822 / 1822CA games encode nowhere under either version: the encoder's seats stop at
  `MAX_SEATS` = 6 and a seventh player's bid indexes `bid_seat_6` -- a panic in version 4 already, outside the
  pipeline's 3-6 players.) Cargo `v1_columns_of_1830_and_1867_unchanged` (digests unchanged) and every earlier encoder
  test pass unchanged.
* Checkpoints: gpg1867_a4 u2000, gpg1822_a4 u800, gpg1822CA_a4 u1000 and bridge_1846_sl final load under version 5 and
  give bit-identical outputs (policy log-probs, price cells, win logits, scores) and inputs to version 4 on 160
  positions each of their titles' scrape games (2,594 / 2,450 / 4,175 / 3,095 legal rows).
* 1871: every position of step 1's index fuzz walks (`rl::g1871::tests::walks(1, true)`: 3 and 4 players x both
  policies, the code's rules and every printed-rules option, 8 games to their ends: 5,641 positions; 4,766 on upstream
  389f41a's rules, `claude/rl-1871-v2`, whose test floor is 4,000) through the shared invariants and `g1871_check`
  (mover, scores, prices, the Union Bank's cash / holdings / presidencies, the absent companies, the piles, the lot,
  the split) and on clones (cargo `g1871_fuzz_walks_encode`); two lockstep walks per
  player count, one encoded at every position, offer the same moves throughout (`g1871_encoding_leaves_the_game_alone`);
  `g1871_spec`; 300 scrape games replayed (297 whole, 3 refused records): 167,524 positions encoded without a panic,
  finite and clipped, seat 0 = `rl_mover()` everywhere, a fresh model's `check_inputs` and forward on 227 of their
  positions with legal rows (2,081). Pytest: `test_g1871_encodes`, `test_v5_columns_are_zero_for_other_titles`,
  `test_g1871_positions` (a small `GenericPolicyValueModel` forward / backward on 1871 batches mixed with 1830 / 1867; a
  seven-title model refuses them), `tests/test_rl_g1871_index.py` (the spec's entities are the layout's vocabularies).

## Open points for B2 and later

* The per-(title, entity) learned id embedding of design §3.3 is left to the model: an entity's index is stable within a
  title, so `(title, index)` keys it.
* 1846's hidden draft is hidden from the encoding only: a search tree over draft positions (`mcts.rs`) clones the
  true state, so its leaves would see the other players' picks through the values of later positions. Searching the
  draft needs determinization (sampling the unseen cards' holders) or policy-only play there.
* 1871: the Union Bank is a company token, not a seat, so the value head has no output for it: its worth reaches its
  owner's score (`Player#value`). Rules flags for the `pdf_*` options are not encoded (the training plays the code's
  rules); a variant run would append them. The 30% a company per turn sale limit and the PEIR's one depot train a
  round are read by the legal moves only.
* 1846 keeps no par price (`par_price` 0) and no per-hex id embedding carries the E/W bonus amounts beyond
  `hex_bonus`; the Steamboat's, Meat Packing's and Boomtown's candidate hexes are only their `ent_hex` first hex.
* Not encoded (version 2): the order of the companies still in the stacks behind the bid boxes (the shuffled stack
  order is hidden information at the table; only what sits in the boxes is encoded), 1822's consent rights on
  London's stub hexes and minor 14's London exit (rotation constraints the legal moves already carry), 1822PNW's
  starting packets (setup only), per-turn bookkeeping that only gates legality (`bought_from_ipo`,
  `tax_haven_bought`, `teleported`, the turn's acquired companies), a history of recent actions.
* 1830's factored enumeration lists a token's city choices in hash order (`map.rs`'s graph, `tokenable_cities`), so
  the ORDER of its legal moves varies run to run (the legal set does not). Anything that picks a move by its position
  in that list with a seeded RNG is not reproducible; the cargo walks sort the choices by layout index.
* The 1830 / 1867 step kind is read off the round state, not from the step machinery; it agreed with the 1867
  generator on every walk position, and 1830's legacy encoder uses only the round type. If a mismatch appears,
  `step_offers()` (which needs `&mut self`) is the oracle.
