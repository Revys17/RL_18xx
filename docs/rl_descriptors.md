# RL action descriptors: the schema

*Milestones A1 (the schema, the frozen 1830 layout), A2 (the 1867 layout and its index API) and A4
(the 1822 family's layouts and the schema extensions they need) of the title-generic RL bridge
(2026-11-13; design `docs/rl_bridge_design.md` §2, work packages `docs/rl_bridge_work_packages.md`
package A). Code: `engine-rs/src/rl/`, `rl18xx/agent/alphazero/action_descriptors.py`,
`rl18xx/agent/alphazero/titles.py`.*

Every title gets **one index space** (its *layout*): a policy index per distinct legal move, the
price of a price-bearing move excepted (prices go to price heads). Every index of every layout also
gets a **descriptor**: one row of small integers that says what the index means in
title-independent terms. A generic policy head never keeps one output per index; it scores the
legal indices of a state from their descriptors, so the same weights score "buy a share of X" or
"lay tile T on hex H" in any title, and a layout can be any size (1822CA's tile lays alone are
162k indices).

Six layouts exist: **1830 v1**, the frozen flat layout of `action_index.rs::build_layout` (26,537
indices) with a descriptor for every index; **1867 v1** (38,875 indices), a registry layout built
from title data whose index function maps the moves of 1867's legal-move generator
(`g1867/legal.rs`) to indices (§8); and the 1822 family's four registry layouts over its generator
(`g1822/legal.rs` and the variants' `*_legal.rs`): **1822-v1**, **1822PNW-v1**, **1822MX-v1** and
**1822CA-v1** (§9, with the schema extensions they needed). Since 2026-12-17 (draft, branch
`claude/rl-1846`) a seventh: **1846-v1** (23,106 indices) over 1846's generator (`g1846/legal.rs`,
`legal_or.rs`), 1846 having moved from the rules titles into the RL registry (§10); and an eighth:
**1871-v1** (39,370 indices) over 1871's generator (`g1871/legal.rs`, `legal_or.rs`), "The Old Prince 1871"
moved into the RL registry the same way (§11, branch `claude/rl-1871`). Every registered title is bridge-ready.

## 1. Where it lives, how to read it

| What | Where |
|---|---|
| Schema, global vocabularies | `engine-rs/src/rl/descriptor.rs` |
| Block registry, descriptors per index, fingerprint | `engine-rs/src/rl/layout.rs` |
| 1830's frozen layout as a registry | `engine-rs/src/rl/factored_layout.rs` |
| 1867's layout and its move -> index function | `engine-rs/src/rl/g1867.rs` (tests: `rl/g1867/tests.rs`) |
| The 1822 family's layouts and their move -> index function | `engine-rs/src/rl/g1822.rs` (tests: `rl/g1822/tests.rs`, `tests/test_rl_g1822_index.py`; corpus: `scripts/g1822_completeness.py --index`) |
| 1846's layout and its move -> index function | `engine-rs/src/rl/g1846.rs` (tests: `rl/g1846/tests.rs`, `tests/test_rl_g1846_index.py`; corpus: `scripts/g1846_completeness.py --index`) |
| 1871's layout and its move -> index function | `engine-rs/src/rl/g1871.rs` (tests: `rl/g1871/tests.rs`, `tests/test_rl_g1871_index.py`; corpus: `scripts/g1871_completeness.py`) |
| Index API of generator titles (legal indices, decode, apply, price range) | `engine-rs/src/rl/generator.rs`: Rust `BaseGame::rl_indexed_moves` / `rl_move_for_index` / `rl_apply_index` (1867's `Move`), `rl_g1822_indexed_moves` / `rl_g1822_move_for_index` / `rl_g1822_apply_index` (the 1822 family's), `rl_g1846_*` (1846's), `rl_g1871_*` (1871's), generic `rl_*_of::<M: GenMove>`; Python (every generator title) `BaseGame.rl_legal_indices`, `rl_legal_moves_json`, `rl_decode_index`, `rl_apply_index`, `rl_price_range` |
| Python surface | `engine_rs.rl_layout_info(title)`, `engine_rs.rl_descriptor_vocab()`, `engine_rs.rl_title_status(title)` (`engine-rs/src/rl/py.rs`) |
| Python wrapper (cached, numpy) | `rl18xx.agent.alphazero.action_descriptors.action_descriptors(title)` |
| Readiness per title | `GameTitle::rl_layout_kind` / `rl_layout_ready` / `rl_encoder_ready` / `rl_token_encoder_ready` (`engine-rs/src/title/mod.rs`) |

```python
from rl18xx.agent.alphazero.action_descriptors import action_descriptors

d = action_descriptors("1830")            # RuntimeError "not bridge-ready" for a title without a layout
legal = game.factored_legal_indices()     # the 1830 path's legal indices (sorted);
                                          # 1867: game.rl_legal_indices()
rows = d.gather(legal)                    # int32 [n_legal, 14], columns d.fields
fam = rows[:, d.col("family")]            # ids into d.families
d.describe(139 + 46 * 6 + 2 * 6 + 5)      # {'family': 'LayTile', 'hex': 'I1', 'tile': '16', 'rot': 5, ...}
```

`rl_layout_info(title)` returns: `title`, `version`, `kind`, `total`, `fingerprint` (16 hex
digits), `fields`, `descriptors` (int32 numpy `[total, len(fields)]`), `blocks` (name, family,
family_id, offset, size, price_kind, flags, axes with their entries), `vocab` (the title's
corporation / company / train / hex / tile lists), and the global vocabularies of
`rl_descriptor_vocab()` (`families`, `map_families`, `ent_kinds`, `price_kinds`,
`price_cell_types`, `choices`, `flags`, `none`).

## 2. The descriptor: fields and types

All fields are int32; **-1 means "none"** in every field (`NONE`). A family uses only some fields;
the others stay -1.

| # | Field | Meaning | Values |
|---|---|---|---|
| 0 | `family` | The kind of decision | id in the global family vocabulary (§3) |
| 1 | `ent0_kind` | Kind of the first entity the move refers to | id in `ent_kinds`: player 0, corporation 1, company 2, train 3 |
| 2 | `ent0` | That entity | index in the title vocabulary of its kind (§4). Since the 1822 family also: a combined lay's second company (`LayTile`, Ruby `combo_entities`), the train a state-list choice picks (`Choose` pullman / grain attachments), the train whose revenue a dividend choice is about (`Dividend` of the extra train), an ability's target (`ChooseAbility`: the tax haven's major, the stack's company) |
| 3 | `ent1_kind` | Kind of the second entity | as `ent0_kind` |
| 4 | `ent1` | The second entity | as `ent0` |
| 5 | `via` | The company whose **ability** performs the move (1830: DH's teleport, CS's lay, MH's exchange; the 1822 family: every company lay, token, assignment and ability choice, and the company a `Choose` is about) | company vocabulary index; -1 when the acting player or corporation acts itself |
| 6 | `hex` | Hex | hex vocabulary index (map order) |
| 7 | `city` | City on that hex's tile | 0-based city index of the tile on the hex |
| 8 | `tile` | Tile laid | tile vocabulary index |
| 9 | `rot` | Rotation | 0-5 |
| 10 | `param` | The family's number | Par: par price in $; BuyShares / SellShares / RedeemShares / IssueShares: percent moved; Choose: a number the choice names (1822PNW's share counts, a merger's par $) or, for a pick from a state list of trains, the picked train's rank among the corporation's trains of its type (§9) |
| 11 | `choice` | A categorical option | id in the global choice vocabulary (§3): share source, dividend kind, a named choice |
| 12 | `price_kind` | How the move's price is expressed (§6) | id in `price_kinds`, -1 = no price parameter |
| 13 | `flags` | Bits | `dead` 1, `train_from_state` 2, `president_cert` 4, `unran_train` 8 (§3) |

Two conventions:

- **The acting entity is never in the descriptor.** It is the state's current entity (the
  operating corporation, the player to act), which the encoder already gives the model. `via` is
  the one exception: a company acting through its ability, because the legal set can hold the
  same move by the corporation and by its company (1830's CS lay on B20 vs the corporation's own
  lay there).
- **Entities are typed slots, not per-family columns.** `ent0`/`ent1` say *which* entity token the
  head reads (`tok[a]`, `tok[b]` in design §2.6): the encoder's entity sequence is
  `[players..., corporations..., companies..., train types..., ...]`, and token =
  `base[kind] + index`. Train types are entities (design §3.1).

## 3. Global vocabularies (title-independent, append-only)

A trained model embeds these ids. **Never renumber or reuse an id; append new entries at the end**
(`descriptor.rs`, pinned by `global_vocab_ids_are_pinned`). Appending does not change an existing
layout's fingerprint.

**Families** (`family`; the map families are the ones a head factors over the map, §5):

| id | family | refers to | used by |
|---|---|---|---|
| 0 | `Pass` | - | all |
| 1 | `Bid.company` | ent0 company; price `bid` | 1830 waterfall, 1867 single-item auction, 1822 bid boxes |
| 2 | `Bid.corporation` | ent0 corporation; price `bid` | 1867 SR minor bids |
| 3 | `Par` | ent0 corporation, param par $ | all |
| 4 | `BuyShares` | ent0 corporation, choice source, param percent where bundles exist | all |
| 5 | `SellShares` | ent0 corporation, param percent | all |
| 6 | `RedeemShares` | param percent (the acting corporation's own shares) | 1867, 1822 |
| 7 | `IssueShares` | param percent | 1822 |
| 8 | `ExchangeShares` | via company, ent0 corporation, choice source | 1830 MH -> NYC |
| 9 | `PlaceToken` (map) | hex, city; via for company tokens | all (also 1867 SR home tokens) |
| 10 | `RemoveToken` (map) | hex, city | 1867 ReduceTokens, 1822MX NdeM |
| 11 | `LayTile` (map) | hex, tile, rot; via for company lays | all |
| 12 | `BuyTrain.depot` | ent0 train type (or `train_from_state`) | all |
| 13 | `BuyTrain.pool` | ent0 train type (a discarded train at face) | all |
| 14 | `BuyTrain.exchange` | ent0 new train type, ent1 traded train type | 1830 D, 1867 8 / 2+2 / 5+5E |
| 15 | `BuyTrain.corp` | ent0 selling corporation, ent1 train type; price `train_transfer` | all |
| 16 | `DiscardTrain` | ent0 train type | all |
| 17 | `Dividend` | choice dividend kind | all |
| 18 | `BuyCompany` | ent0 company; price `company_purchase` | 1830, 1867 |
| 19 | `RunRoutes` | - (the router's optimum) | all |
| 20 | `Bankrupt` | - | 1830, 1822 |
| 21 | `Merge` | ent0 corporation | 1867, 1822 (minor acquisition, PNW mergers, MX NdeM) |
| 22 | `Convert` | - | 1867 |
| 23 | `Choose` | choice (or param, §9) | 1867 nationalize, 1822 family |
| 24 | `AcquireCompany` | ent0 company | 1822 |
| 25 | `ChooseAbility` | via company, choice | 1822 |
| 26 | `HexToken` (map) | hex, choice token type | 1822 destination tokens |
| 27 | `Assign` | via company, hex or ent0 corporation | 1822PNW, 1822CA |
| 28 | `PayoffPlayerDebt` | - | 1822 |
| 29 | `PayoffPlayerDebtPartial` | price `amount` | 1822 |
| 30 | `Bid.token` | hex, city of the token the state puts up for auction; price `bid` (not a map family: one such index is legal at a time) | 1822MX's NdeM token auction (since `1822MX-v1`) |
| 31 | `Draft` | ent0 company: the card taken; no price kind (its price is the state's) | 1846's blind draft (since `1846-v1`) |
| 32 | `Offer` | ent0 company: put up for auction from the acting player's own pile; no price kind | 1871's pile-and-offer auction (since `1871-v1`) |
| 33 | `Split` | ent0 corporation: split into a branch (the branch, stations, par, trains, money and the Hunslet are the `Choose` steps that follow) | 1871 (since `1871-v1`) |

**Entity kinds** (`ent0_kind`, `ent1_kind`): 0 `player`, 1 `corporation`, 2 `company`, 3 `train`.

**Price kinds** (`price_kind`, §6): 0 `bid` (cells "Bid"), 1 `train_transfer` ("BuyTrain"),
2 `company_purchase` ("BuyCompany"), 3 `amount` (cells not fixed yet), 4 `bid_range` ("BuyTrain"
cells for a bid: range-relative, with an atom at the all-in top; since `1867-v1`, §8 price census).

**Choices** (`choice`): 0 `source:ipo`, 1 `source:market`, 2 `dividend:payout`,
3 `dividend:withhold`, 4 `dividend:half`, 5 `choose:nationalize`, 6 `train_source:depot`,
7 `train_source:pool` (6-7 since `1867-v1`: where a trade-in's new train comes from). Since the 1822
family's layouts (8-31, every named choice its generator makes; §9): 8 `choose:double`,
9 `ability:token`, 10 `ability:discount`, 11 `ability:exchange`, 12 `ability:available`,
13 `ability:close`, 14 `stack:top`, 15 `stack:bottom`, 16 `route:pullman`, 17 `route:grain`,
18 `route:skip`, 19 `merge_pay:money`, 20 `merge_pay:one_share`, 21 `merge_pay:two_shares`,
22 `merge_token:replace`, 23 `merge_token:exchange`, 24 `merge_token:remove`, 25 `convert:shares`,
26 `merge:par`, 27 `merge:shares`, 28 `choose:replace_minor`, 29 `sawmill:open`, 30 `sawmill:closed`,
31 `token:destination`. Since `1846-v1`: 32 `train_variant:other` (a train bought as the other variant of
its N/M pair, §10). Since `1871-v1` (the split's `Choose` steps, §11): 33 `split:branch`, 34 `split:token`,
35 `split:tokens_done`, 36 `split:par`, 37 `split:train`, 38 `split:trains_done`, 39 `split:money`,
40 `split:hunslet_yes`, 41 `split:hunslet_no`.

**Flags** (`flags`, bits):

- `dead` (1): the index is never legal. Only in frozen layouts: slots the index function never
  produces (1830: the 13 extra price slots of every cross-corporation train, the "max" slot of
  every BuyCompany; 630 indices). A head can mask them once.
- `train_from_state` (2): the train is decided by the state, not by the index (1830: the single
  depot slot = the depot's next train; the D trade-in = which owned train is traded).
- `president_cert` (4, since `1822MX-v1`): the index buys the corporation's president's certificate
  (the presidentless NdeM's first certificate, a 10% share the market offers beside its plain
  ones: two distinct moves). The generic model reads 8 flag bits (`NUM_FLAG_BITS`), so it sees it.
- `unran_train` (8, since `1871-v1`): the train picked has never run -- a 4+, which goes obsolete
  instead of rusting when the D comes (`G1871#rust`) -- told apart from a run train of its type where
  a move picks one train of a type (a discard, another corporation's train, a split's train). Inside
  the model's 8 flag bits.

## 4. Title vocabularies

Entity, hex and tile fields index lists that come from the title data, in its order
(`layout::Vocab`; `rl_layout_info(title)["vocab"]`):

| Vocabulary | Order | 1830 | 1867 | 1822 / PNW / MX / CA |
|---|---|---|---|---|
| `corporation` | `GameTitle::corporations()` (every kind: majors, minors, nationals) | PRR NYC CPR B&O C&O ERIE NYNH B&M | 8 majors, 16 minors, the CN (25) | 10+30 / 7+24 (PNW's regionals A B C are minors) / 8+24 (the NdeM is a major) / 11+30 |
| `company` | `GameTitle::companies()` (auctionable or not; the 1822 family's minors M1.. and concessions C1.. are companies too) | SV CS DH MH CA BO | C&SL NFB MB QB SCT and the hidden "3" | 61 / 45 / 49 / 70 |
| `train` | `GameTitle::rl_train_types()`: the `trains()` names, variants included (1822's "2" is the L card's variant) | 2 3 4 5 6 D | 2 3 4 5 6 7 8 2+2 5+5E | L 3 4 5 6 7 2P LP 5P P+ 2 E (MX + 3/2P; CA P and G for P+) |
| `hex` | `GameTitle::hex_definitions()` = `BaseGame.hexes` order | 93 hexes, map order | 94 hexes | 211 / 163 / 130 / 279 |
| `tile` | `GameTitle::tile_counts()` (the title's tile manifest) | 46 tiles | 68 tiles | 62 / 57 / 53 / 97; PNW's and MX's include the pseudo-tiles `BC` (a builder cube: a white tile with an icon, no track) and the port tiles `P1` / `P2` |
| players | the game's seating order (seat index; no 1830 / 1867 / 1822-family family refers to a player) | - | - | - |

1846 (§10): corporations PRR NYC B&O C&O ERIE GT IC and the minors MS BIG4 (9); companies MS BIG4
(the minors' cards) C&WI MAIL TBC MPC SC LSL MC O&I BT LM and the Pass cards `Pass (1)` .. `Pass (5)`
(17); trains 2 4 3/5 5 4/6 6 7/8 (the N/M variants after their trains: `rl_train_types`); 76 hexes;
48 tiles.

1871 (§11): corporations So A MS MR S Gt C (the seven town companies), PEIR, CB SB MB BB WB HRB (the branches)
(14); companies MC VR IB RA RF SB HSE ML SBC SL UB KM and the PEIR companies P1 .. P7 the setup creates
(`GameTitle::rl_companies`: five a game, one for each town company that is neither the Mainline nor the Shortline)
(19; the company SB, Shipbuilding, and the corporation SB, the Stratford Branch, share a sym in different
vocabularies); trains 2H 3H 4H 5H 6H 2+ 3+ 4+ 7 D; 110 hexes; 58 tiles.

These are **not** the frozen layout's orders: 1830's action layout keeps its historical hex and
tile orders (`action_hex_order`, `action_tile_order`), and its descriptors map them into the map /
manifest order. A descriptor's `hex` is therefore the hex token's position in the encoder's
natural hex order, whatever order the layout's indices run in. The generic encoder (package B)
must order its hex and entity tokens by these vocabularies (or map through them); the vocab lists
are part of the layout fingerprint.

## 5. How a policy head consumes descriptors

1. **Only legal indices are scored.** A state's legal index list (from the 1830 path,
   `factored_legal_indices`; for new titles, the generator's moves mapped to indices) is gathered
   into descriptor rows: `rows = d.gather(legal)`. Nothing is computed per layout index; cost
   scales with the legal-move count (usually under 200, tile-lay states up to a few thousand).
2. **Non-map families** score each row:
   `logit = MLP(trunk ⊕ E_family[family] ⊕ tok(ent0) ⊕ tok(ent1) ⊕ E_company[via] ⊕ E_choice[choice] ⊕ f(param))`,
   with a learned "none" embedding wherever a field is -1, and `param` fed as a scaled number
   (Par: $ / the title's max market price; percents / 100).
3. **Map families** keep the autoregressive factorization over the map:
   - `LayTile`: **P(hex) · P(tile | hex) · P(rot | hex, tile)**, each factor a softmax over the
     values that occur among the legal lays only (the legal hexes; for a hex, its legal tiles; for
     a (hex, tile), its legal rotations). `hex` indexes the hex tokens; `tile` indexes a tile
     table whose embeddings come from **tile features** (color, exits, stops, revenue, label), so
     tiles generalize across titles; `rot` 0-5 is relative to the hex's layout (pointy / flat).
     A company lay (`via` set) is the same factorization conditioned on the company.
   - `PlaceToken` / `RemoveToken`: P(hex) · P(city | hex). `HexToken`: P(hex) (· the token type).
4. **Between blocks**: each family's logits are combined into one softmax over the whole legal set
   (a map family contributes log P(hex) + log P(tile|hex) + log P(rot|hex,tile) + a learned
   family bias as its index's logit), so the training target stays a distribution over the legal
   indices (sparse `pi`, design §5.1) and the 1830 per-block normalization is a special case.
5. **Masks**: a legal index is never `dead` (tested); `flags` can still be fed as features
   (`train_from_state` tells the head the train comes from the state's depot).

The 1830 index space feeds the generic model through these descriptors without re-indexing: the
model's output for index i is computed from row i, so 1830 data (`pi` over 1830 indices) trains
it directly (design §4.4's 1830 check).

## 6. Prices: price heads, never a fixed price menu

A price-bearing move is **one** index. Its descriptor's `price_kind` says how the price is
expressed; the legal range comes from the state:

- **Legal range**: `[lo, hi]` and its step are read from the state whenever the index is legal —
  1830: `price_range_for_index` (the factored enumeration), new titles: the generator's
  `PriceRange { lo, hi, step }`. They are never part of the layout.
- **Price head**: for each legal priced index, a head conditioned on the same descriptor inputs
  (`trunk ⊕ E_family ⊕ tok(ent0) ⊕ tok(ent1)`, design §2.7) emits `NUM_CELLS` (24) logits; the
  cells are `price_pmf`'s for the kind's cell type (`price_cell_types`):
  - `bid` -> "Bid": a ladder of 20 atoms `lo + step·j` plus one bin (1830: step = the title's
    `bid_price_step`, $5);
  - `train_transfer` -> "BuyTrain": atoms at lo, hi, hi-1 plus 20 bins;
  - `company_purchase` -> "BuyCompany": atoms at lo, hi plus 8 bins;
  - `amount` (the 1822 family's partial debt payoff) -> "BuyTrain": atoms at lo, hi, hi-1 plus
    20 bins (since the family's layouts: 78% of human payments pay everything the player can, §9
    price census);
  - `bid_range` -> "BuyTrain" cells for a bid: atoms at lo, hi, hi-1 plus 20 bins (1867 minor
    bids: a quarter go all-in, §8 price census).
  `P(price) = softmax(nonempty cell logits)[cell] / |cell|` (`price_pmf.rs`), exactly as 1830's
  head; MCTS progressive widening over prices is unchanged.
- **One call for every layout: `BaseGame.rl_price_range(idx)` -> `(lo, hi, step)`** (None for an
  index without a price; RuntimeError for an illegal index). How to read it is the layout's
  `price_units` (`rl_layout_info(title)["price_units"]`, `ActionDescriptors.price_units` /
  `.price_grid`):
  - **"step" (generator layouts: 1867, the 1822 family)**: the move's own `PriceRange`; legal
    prices are exactly `lo + step·k <= hi` (1867: $5 for both auctions, Ruby
    `MUST_BID_INCREMENT_MULTIPLE`; $1 for trains and companies; the 1822 family: $5 for the bid
    boxes, $10 for 1822MX's NdeM token bids, $1 for trains and debt payoffs; never a title
    constant). The cells are taken in step units, `k = (price
    - lo) / step` over `PriceCells(cell_type, 0, (hi - lo) / step, 1)`, so every cell holds legal
    prices only (`bid`'s 20 atoms are the same ladder as `PriceCells("Bid", lo, hi, step)`).
  - **"price" (1830)**: `(lo, hi)` exactly as `price_range_for_index` (a depot train's degenerate
    `lo == hi` included), `step` = the title's `bid_price_step` ($5) for a bid and 1 otherwise;
    every integer in `[lo, hi]` is legal and the cells are the legacy head's,
    `PriceCells(cell_type, lo, hi, step)`.

  `action_descriptors.range_price_cells(cell_type, lo, hi, step, grid)` (`RangePriceCells`) gives
  either partition addressed in prices (`cell_of(price)`, `member(cell, u)` -> price,
  `counts`, `nonempty`); Rust: `rl::generator::price_cells` / `price_at` / `price_step`.
  `model_generic.legal_actions(game)` reads the ranges this way for both titles
  (`LegalActions.price_grid`, `inputs["price_grid"]`, `price_cells_for(..., grid=)`); its 1830
  values are unchanged. Code that builds cells or samples prices itself (the generic policy player,
  policy gradient, evals) must pass `grid=` the position's `price_grid` before it plays 1867.
- **No price kind** means the price is not a decision: par cost, a depot or pool train at face, a
  token's price, a trade-in's fixed discount. (1830's enumeration carries a degenerate range
  `lo == hi` for depot trains; that is not a price parameter.)
- The frozen 1830 layout keeps its legacy price slots (14 per cross-corporation train, min/max
  per company) as indices, but only the first of each is live; the rest are `dead`. The legacy
  60-slot price head (`price_head_slot_for_index`, `mcts.rs::price_head_entity_key`) stays for
  legacy checkpoints; a generic head keys prices by descriptor instead.

## 7. Layouts: blocks, versions, fingerprints

A layout is an ordered list of **blocks**: one family over a tuple of **axes** whose entries come
from the title data (`layout::Axis`: entity lists, hexes, (hex, city) slots, tiles, rotations,
numbers, choices, legacy price slots). `index = block.offset + mixed_radix(positions)`, the first
axis slowest; an axis with one entry pins a field for the whole block (the company of a company
block). Axes come from title data through `Axis::companies(title, auctionable_only)`,
`Axis::corporations(title, kind)`, `Axis::trains`, `Axis::map_hexes`, `Axis::tiles`,
`Axis::par_prices(title, kind)` (the market's cells of the title's par types for a corporation
kind); `RlLayout::build` refuses an axis entry the title vocabulary lacks, an empty block or a
repeated block name.

A layout is identified by `(title, version)` and **frozen once a checkpoint trained on it
exists**. Its **fingerprint** (FNV-1a 64 over the version, the field list, the title
vocabularies, every block with its axes, and every descriptor row) is pinned per title by
`rl::tests::layout_fingerprints_are_pinned_per_title`; every title with a layout must be pinned
there. Any change of what an index means changes the fingerprint and needs a version bump (and a
re-converted dataset).

| Title | Version | Total | Fingerprint |
|---|---|---|---|
| 1830 | `1830-v1` | 26,537 | `e721aa6520116e2a` |
| 1867 | `1867-v1` | 38,875 | `4987cd19b7e912e2` |
| 1822 | `1822-v1` | 747,618 | `e14224b87f0bceda` |
| 1822PNW | `1822PNW-v1` | 197,711 | `9e28492a5e6f1838` |
| 1822MX | `1822MX-v1` | 256,264 | `3e7e94f94384898b` |
| 1822CA | `1822CA-v1` | 390,157 | `c65c38fd4001b44f` |
| 1846 | `1846-v1` | 23,106 | `a8c43a968b2bfa9e` |
| The Old Prince 1871 | `1871-v1` | 39,370 | `a0e7a4595aa6340e` |
| TEST-5SHARE (test builds only) | `TEST-5SHARE-v1` | 26,513 | `7196801649141472` |

The registry builds a title's layout on its first use (`rl::registry`, one `OnceLock` per title
since A4): the 1822 family's layouts hold 0.2-0.75M descriptors each, which a process that plays
another title never builds.

### The frozen 1830 layout (`1830-v1`)

`factored_layout.rs` walks the `SlotLayout` that `build_layout` builds (unchanged, still pinned by
`layout_matches_frozen_1830_constants`) and refuses to build unless every block lands at the
`SlotLayout`'s own offset. Nothing computes an index from the registry: the index function stays
`action_index::legal_action_to_index_in`.

| Block | Family | Offset | Size | Axes |
|---|---|---|---|---|
| Pass | Pass | 0 | 1 | (also every company's pass) |
| Bid | Bid.company | 1 | 6 | company; price `bid` |
| Par | Par | 7 | 48 | corporation x par $ (67, 71, 76, 82, 90, 100) |
| BuyShares | BuyShares | 55 | 16 | corporation x source (ipo, market) |
| SellShares | SellShares | 71 | 40 | corporation x percent (10..50) |
| PlaceToken | PlaceToken | 111 | 28 | (hex, city) of every city on the initial map |
| LayTile | LayTile | 139 | 25,668 | hex (frozen order) x tile (frozen order) x rot |
| BuyTrain | BuyTrain.depot | 25,807 | 1 | `train_from_state`: the depot's next train |
| BuyTrain.pool | BuyTrain.pool | 25,808 | 6 | train type |
| BuyTrain.corp | BuyTrain.corp | 25,814 | 672 | corporation x train type x 14 legacy price slots (first live); price `train_transfer` |
| DiscardTrain | DiscardTrain | 26,486 | 6 | train type |
| Dividend | Dividend | 26,492 | 2 | payout, withhold |
| BuyCompany | BuyCompany | 26,494 | 12 | company x (min live, max dead); price `company_purchase` |
| Bankrupt | Bankrupt | 26,506 | 1 | |
| RunRoutes | RunRoutes | 26,507 | 1 | |
| CompanyBuyShares | ExchangeShares | 26,508 | 2 | via MH, NYC x source |
| CompanyLayTile:DH | LayTile | 26,510 | 6 | via DH, hex F16, tile 57 x rot |
| CompanyLayTile:CS | LayTile | 26,516 | 18 | via CS, hex B20, tiles 3/4/58 x rot |
| CompanyPlaceToken:DH | PlaceToken | 26,534 | 1 | via DH, F16 city 0 |
| BuyTrainDFull | BuyTrain.depot | 26,535 | 1 | train D |
| BuyTrainDTradeIn | BuyTrain.exchange | 26,536 | 1 | new D, traded train `train_from_state` |

Legacy collapses the descriptors cannot undo (they are in the index function, which is frozen):

- `BuyTrain.pool` slots also take a trade-in of a train whose name is in the pool (Python's
  check order); the descriptor says "pool train of type T".
- A teleport company's lay with a tile outside its block falls through to the regular `LayTile`
  slots (Python parity), so a slot without `via` may carry a company lay.
- `Pass` is shared by every passing entity (the state says who).

Verified (all green): every index against `ActionMapper.actions` (the static table the Python
decode reads, `tests/test_rl_descriptors.py`); every legal index of random-walk states against
the Python `ActionMapper` decode (same file) and against the factored enumeration plus the native
Rust decode (`rl::tests::descriptors_agree_with_the_index_function_and_decode_on_1830_walks`:
9,394 states at 2-6 players, every family offered).

### Readiness: the "not bridge-ready" seam

`GameTitle::rl_layout_kind()` (`None` / `Factored`) splits the old `alphazero_bridge_ready`
(which stays the per-title override and default of both): `rl_layout_ready()` = a layout exists,
`rl_encoder_ready()` = the legacy flat encoder can be derived. Every 1830-path index computation
now takes its layout from the game's own title (`BaseGame::factored_layout()`):
`factored_legal_indices`, `decode_index` / `apply_action_index`, `price_range_for_index`,
`price_head_slot_for_index`, the Rust MCTS tree (its layout is fixed from the root game), and the
Gumbel / dense policy vectors. For a title whose kind is `None` each of these raises
`RuntimeError: title 1867 is not bridge-ready: ...` instead of silently indexing the game with
1830's layout (which `factored_legal_indices` used to do). 1830 resolves to the very same
`SlotLayout` as before (pointer-equal), so its behaviour is unchanged.

A title whose moves come from its own generator has the third kind, **`Generator`** (1867 and,
since A4, the 1822 family): a registry layout built from title data plus an index function from the
generator's moves to indices (§8, §9). It never goes through `build_layout`. The 1830 index path
refuses it with its own message ("indexed by its generator layout ... not by the 1830 factored
index path"), and the generator API (`rl_legal_indices`, ...) refuses 1830 ("index it through
factored_legal_indices"). `rl_title_status` / `rl_layout_info` report the kind (`"none"`,
`"factored"`, `"generator"`); `rl_encoder_ready` stays false for 1867 and the 1822 family (the
generic encoder is package B's). No registered title is "not bridge-ready" any more; the seam
stays for the next title (`rl::tests::titles_without_a_layout_refuse_every_index_path`). 1846 is
`Generator` too (§10) but the first title whose layout precedes its token encoder:
`GameTitle::rl_token_encoder_ready` (default true) is false for it, so `rl_spec_for` builds no spec
for it, `rl_spec_info` refuses it and the encoder's per-title tests skip it until the encoder step. 1871 (§11)
went the same way: layout first (`rl_token_encoder_ready` false), then its encoder (version 5).

## 8. The 1867 layout (`1867-v1`)

A registry layout built from title data (`rl/g1867.rs::block_specs`, kind `Generator`): 38,875
indices, fingerprint `4987cd19b7e912e2`. Every move of the legal-move generator
(`g1867/legal.rs`) maps to exactly one index (`rl/g1867.rs::move_key` -> `RlLayout::index_of`); a
state's moves map to distinct indices; a price-bearing move is one index whose range comes from the
move. 98.7% of the indices are tile lays.

| Block | Family | Offset | Size | Axes (title data) | Generator moves (step: action) |
|---|---|---|---|---|---|
| Pass | Pass | 0 | 1 | - | every step's pass (whose pass, and what it means, is state) |
| Bid.company | Bid.company | 1 | 5 | auctionable companies C&SL NFB MB QB SCT (the hidden "3" is not) | SingleItemAuction: bid on the lot up for auction; price `bid` ($5 grid; dutch mode: the asking price only, `lo == hi`) |
| Bid.corporation | Bid.corporation | 6 | 16 | minors | BuySellParShares: a minor's opening bid ($100+) or a raise in its live auction (never both in one state); price `bid_range` |
| Par | Par | 22 | 88 | majors x the market's major par cells (par_2 + par: $70 80 90 100 110 120 135 150 165 180 200) | BuySellParShares: par |
| BuyShares | BuyShares | 110 | 16 | majors x {`source:ipo` (treasury), `source:market`} | BuySellParShares: buy one certificate; PostMergerShares: buy a treasury share of the converted major (`source:ipo`) |
| SellShares | SellShares | 126 | 40 | majors x percent 10..50 (one unit up to the pool limit) | BuySellParShares: sell a bundle (one bundle per percent) |
| RedeemShares | RedeemShares | 166 | 5 | percent 10..50 | RedeemShares: the acting major buys back its own pool shares (cumulative bundles) |
| PlaceToken | PlaceToken | 171 | 19 | city slots `(hex, city)` | HomeToken (SR, and an OR re-placement): a home city; Token: a connected city (the distance price is state) |
| RemoveToken | RemoveToken | 190 | 19 | city slots | ReduceTokens: one of the merged major's tokens (duplicates in a city are removed by the merge, so `(hex, city)` names the token) |
| BuyTrain.depot | BuyTrain.depot | 209 | 9 | trains 2 3 4 5 6 7 8 2+2 5+5E | BuyTrain: a depot train at face (the head, or a phase-available later type) |
| BuyTrain.pool | BuyTrain.pool | 218 | 9 | trains | BuyTrain: a discarded train at face |
| BuyTrain.exchange | BuyTrain.exchange | 227 | 36 | new (8, 2+2, 5+5E: the trains with a discount table) x traded (5 6 7 8 2+2 5+5E: the types those tables discount) x {`train_source:depot`, `train_source:pool`} | BuyTrain: a phase-8 trade-in; the source axis tells a depot train from a pool train of the same type (the generator offers both; 186 such states in the fuzz below) |
| BuyTrain.corp | BuyTrain.corp | 263 | 216 | majors + minors (the CN only holds tokens) x trains | BuyTrain: another corporation's train; price `train_transfer` |
| DiscardTrain | DiscardTrain | 479 | 9 | trains | DiscardTrain |
| Dividend | Dividend | 488 | 3 | `dividend:payout`, `dividend:half`, `dividend:withhold` | Dividend |
| BuyCompany | BuyCompany | 491 | 5 | auctionable companies | BuyCompany / BuyCompanyPreloan: a player's private for $1..face; price `company_purchase` |
| RunRoutes | RunRoutes | 496 | 1 | - | Route: the auto-router's optimum (`g1867_auto_routes`), one move |
| Merge | Merge | 497 | 24 | majors + minors | Merge: add a minor to the merge set, or name the major (unfloated) that takes the set or a conversion; the two never share a legal set |
| Convert | Convert | 521 | 1 | - | Merge: convert |
| Choose | Choose | 522 | 1 | `choose:nationalize` | MajorTrainless: nationalize (the decline is the pass) |
| LayTile | LayTile | 523 | 38,352 | 94 hexes x 68 tiles x 6 rotations | Track: either of the turn's two lays (the slot rules, the $20 second lay, terrain and border costs are state) |

Choices of the layout:

- **Not in the layout**: `bankrupt` (replay-only: Ruby 1867 has no Bankrupt step), a BuyTrain
  step's `sell_shares` (1867's EMR never sells), and the replay-only out-of-order decisions
  (`g1867_remaining_work.md` "Replay-only"). A future rules change that generates one of them adds
  a block and bumps the version.
- **City slots** = for each hex the most cities over its upgrade closure (its initial tile and
  every manifest tile reachable by `g1867_upgrades_to`, phases and supply ignored): 19 slots on 16
  hexes. The closure adds none today: L12 (Montreal) already starts as the triple city, and 1867's
  upgrades never add a city to a hex. A `city` is the city's position on the hex's current tile.
- **Pass is one index** for every passing entity and step; the fuzz and both corpora never show
  two passes in one legal set (the API would raise on it).
- **Indices mean the same move under either cross-player policy**: the title's policy only removes
  moves (`policy=None` vs `"rules"`).

### The index API (`rl/generator.rs`)

| Rust (`BaseGame`) | Python (`engine_rs.BaseGame`) | |
|---|---|---|
| `rl_indexed_moves(policy)` | `rl_legal_indices(policy=None)`, `rl_legal_moves_json(policy=None)` | the state's moves with their indices, ascending: `[{"index", "block", "wire", "range": [lo, hi, step] or null, "step"}]`; raises if a move has no index or two share one |
| `rl_move_for_index(idx, price, policy)` | `rl_decode_index(idx, price=None, policy=None)` | index -> the move (18xx.games action dict in Python) with `price` checked against its range and step (None: `lo`) |
| `rl_apply_index(idx, price, policy)` | `rl_apply_index(idx, price=None, policy=None)` | apply it and log its action dict (so `raw_actions` replays the game) |
| - | `rl_price_range(idx, policy=None)` | `(lo, hi, step)` or None |
| `rl::generator::price_cells(kind, range)`, `price_at`, `price_step` | `price_pmf.price_cells(cell_type, 0, K, 1)` | the price head's cells in step units (§6) |

`policy`: None = the title's cross-player policy (`RESTRICTED`), `"rules"` = everything Ruby
accepts. `rl_layout_info("1867")` / `action_descriptors("1867")` give the descriptors (kind
`"generator"`). Game records of the 1867 path carry `rl18xx.layout` = `{title, layout_kind,
layout_version, layout_fingerprint}` (`titles.layout_metadata`, `game_records.make_game_record(...,
title="1867")`, `scripts/g1867_fuzz.py`; written, not enforced). 1830 records are unchanged.

### Verification (2026-11-13)

- **Layout**: blocks contiguous, every descriptor row distinct, no `dead` index, price kinds on
  exactly the four priced blocks, fingerprint pinned (`rl::g1867::tests::layout_blocks`,
  `rl::tests::layout_fingerprints_are_pinned_per_title`, `tests/test_rl_g1867_index.py`).
- **Fuzz through the index API** (`rl::g1867::tests::index_fuzz_many`, `G1867_INDEX_SEEDS=5`):
  40 walks, 3-6 players x 5 seeds x {title's policy, rules' policy}, every game to its end: 48,535
  states, 339,600 legal moves. At every state: every move indexed, indices distinct, each
  index's descriptor agrees with its move (entity, hex/city, tile/rotation, percent, par $,
  choice, train type and source), decode(index) through the API gives back the chosen move at its
  chosen price, both ends of every price range apply (96,486 price checks), and apply-by-index
  leaves the same state (serialized) and logs the same action dict as apply-by-move; the walk
  advances by index. Every block was offered and played; 186 states offered one trade-in pair
  from both the depot and the pool. The default test (`index_fuzz_3_to_6_players`, 6 walks) runs
  in ~75 s.
- **Index-level corpus completeness** (`scripts/g1867_completeness.py --index`, rules' moves,
  every human decision including `run_routes`, which matches the RunRoutes index by type): for an
  exact match also `rl_decode_index` == the human action (key and price) and `rl_apply_index`
  leaves the state the human action leaves (players' cash, corporations' cash / price / trains /
  certificates, companies, tiles and tokens, depot, bank, round and step).

  | Corpus | Games in scope (3/4/5/6 p) | Decisions | Exactly one index | Ambiguous | Decode / apply mismatch | Policy-excluded | Replay-only classes | Missing |
  |---|---|---|---|---|---|---|---|---|
  | 2026-10 scrape (`human_games/scrape_2026_10/1867`) | 316 (46/219/43/8) | 181,947 | 181,944 (99.998%) | 0 | 0 / 0 | 7 (2 companies, 5 merger adds) | 3 (out-of-turn post-merger passes) | 0 |
  | 2020-22 corpus (`human_games/1867`, all 1,027 files) | 727 (222/397/96/12) | 390,709 | 389,807 (99.769%) | 0 | 0 / 0 | 31 (1 company, 5 trains, 25 merger adds) | 862 (429 pre-#9655 merger-order buys, 370 passes and 63 choices out of order) | 40 |

  "Exactly one index" counts the policy-excluded decisions (legal under the rules, one index).
  The 40 misses of the old corpus (place_token 22, buy_train 6, buy_shares 3, lay_tile 3,
  discard_train 2, pass 2, merge 1, run_routes 1) are the generator's own misses: the index layer
  adds none (every generated move has exactly one index). 23 are the action at which the replay
  itself then stops (24 old games end in a replay rejection, recounted in A3: e.g. 23812@607, 32537@630,
  24437@929, 87092@379). The other 17 are old records the generator does not offer: 11
  place_token (21494@776 is the documented home token Ruby HEAD also refuses; 28418@641,
  29292@510, 32894@633, 39631@631, 42154@657, 42964@581, 48185@477, 67332@710, 81411@536 and
  31586@669 lie beyond the 300-file sample `g1867_remaining_work.md` probed), 3 buy_shares
  (39631@693/@702, 41062@688) and 3 lay_tile in games the replay rejects a few actions later
  (24437@899, 45921@503, 72923@336). Probed against Ruby HEAD 849c522 in A3 (`docs/rl_model.md` "Ruby HEAD
  check of A2's 17 unexplained misses"): none is a generator bug -- 11 are refused by a live player at Ruby HEAD
  in the same state (9 home tokens in Toronto / Montreal / N12, 2 tile rotations on M11), 6 lie past Ruby HEAD's
  replay horizon (pre-#9655 merger order, or after a home token Ruby refuses). The 2026-10 scrape, which Ruby HEAD
  replays, has none.

### Price census and price specs

Human prices of the price-bearing indices, both corpora (exact matches only;
`--census-rows`), against `price_pmf` cell layouts taken in step units (§6). "Bits" = E[log2
|cell of the human price|], the resolution a cell layout leaves (0 = every human price is a cell
of its own):

| Block (n) | Where humans price | "Bid" cells | "BuyTrain" cells | "BuyCompany" cells | Spec |
|---|---|---|---|---|---|
| Bid.company (16,871) | 72-83% at the minimum bid, 99% within 5 steps; never beyond 19 steps | 100% on atoms, 0.00 bits | 0.23 | 0.51 | `bid` ("Bid" ladder, step $5 from the move) |
| Bid.corporation (18,148) | openings (11,481): 29-33% at $100, 27-29% all-in (hi = the bidder's limit), 18-20% beyond 19 steps; raises (6,667): 51-59% at the minimum raise, 13-18% all-in | 0.45 (openings 0.69: the all-in bids and everything past the ladder fall in one bin of ~150 prices) | **0.20** (openings 0.26, raises 0.09) | 0.60 | **`bid_range`** ("BuyTrain" cells: atoms lo, hi, hi-1 + 20 bins) |
| BuyTrain.corp (6,797) | $1: 18-20%; all the buyer's cash (hi): 43-55%; hi-1: 3-8%; the train's face value 4-5% (2-trains are 66% of these purchases) | 4.54 | **0.78** (69-77% on atoms) | 1.37 | `train_transfer` ("BuyTrain") |
| BuyCompany (4,077) | at hi 96-97% (face, when the buyer can pay it: 87-92% at face), $1: 0.5% | 4.85 | 0.05 | **0.09** (97% on atoms) | `company_purchase` ("BuyCompany") |

The only spec that differs from 1830's is the minor bid: price kind `bid_range` (appended to the
price-kind vocabulary, id 4) with "BuyTrain" cells. A face-value atom for train transfers would
catch 4-5% more; not worth a new cell layout. Pars are an index axis, not a price: 1,055 human pars
used all 11 cells ($70: 49, $80: 41, $90: 40, $100: 67, $110: 59, $120: 65, $135: 55, $150: 84,
$165: 67, $180: 108, $200: 420).

**1867 has no `amount` price**: its loans are automatic (Ruby `AutomaticLoan` in the Track and
BuyTrain steps takes them while a cost exceeds cash; `LoanOperations` pays the interest and repays
them; there is no `take_loan` action), and redemptions are indices (`RedeemShares[percent]`), not
prices. The kind's first user is the 1822 family's partial player-debt payoff, whose census (§9)
gave it its cells.

## 9. The 1822 family's layouts (`1822-v1`, `1822PNW-v1`, `1822MX-v1`, `1822CA-v1`)

*Milestone A4 (2026-11-13).* Four registry layouts built from title data
(`rl/g1822.rs::block_specs`, kind `Generator`), one per title, whose index function
(`rl/g1822.rs::move_key` -> `RlLayout::index_of`) maps every move of the family's legal-move
generator (`g1822/legal.rs` and the variants' `pnw_legal.rs`, `mx_legal.rs`, `ca_legal.rs`) to
exactly one index; a state's moves map to distinct indices; a price-bearing move is one index whose
range and step come from the move. The index API is §8's (`rl_legal_indices`, `rl_legal_moves_json`,
`rl_decode_index`, `rl_apply_index`, `rl_price_range`; Rust `rl_g1822_*`, generic over the
generator's move type through `generator::GenMove`); `rl_layout_info(title)` /
`action_descriptors(title)` give the descriptors.

| Title | Version | Total | Of which tile lays | Fingerprint |
|---|---|---|---|---|
| 1822 | `1822-v1` | 747,618 | 744,894 (99.6%) | `e14224b87f0bceda` |
| 1822PNW | `1822PNW-v1` | 197,711 | 195,882 (99.1%) | `9e28492a5e6f1838` |
| 1822MX | `1822MX-v1` | 256,264 | 252,840 (98.7%) | `3e7e94f94384898b` |
| 1822CA | `1822CA-v1` | 390,157 | 386,058 (98.9%) | `c65c38fd4001b44f` |

### Schema extensions (all append-only)

The 1830 and 1867 layouts, descriptors and fingerprints do not change (still pinned): no field was
added (the canonical field list is part of every fingerprint), every new id is appended.

| A1 gap (§9 of A2) | Resolved as |
|---|---|
| 1. Multi-company tile lays (`combo_entities`; one `via`) | `via` = the laying company, **`ent0` (kind company) = the combined company**. One block per lay company (`LayTile:<company>`) and per (company, partner) of its ability's combo list (`LayTile:<company>+<partner>`); the generator combines at most two (a third would raise "more than two companies") |
| 2. Choices that index a state list | Where the option is an entity, hex or token the descriptor names it: the pullman / grain attachment picks a corporation's train -> `Choose` + `route:pullman` / `route:grain`, **`ent0` = the train's type, `param` = its rank** among the corporation's trains of that type (the choice's position in the state's list is state); 1822CA's city choice is a `place_token` with a city -> `PlaceToken.destination` (hex, city) + `token:destination`; the acquisition's pay and token choices are fixed strings (`merge_pay:*`, `merge_token:*`), not positions; PNW's share counts and merger pars are numbers -> `param` |
| 3. 1822MX's bid on the NdeM token up for auction (no company) | New family **`Bid.token`** (id 30) over city slots: `hex` / `city` = the token's city (read from the auction's state when indexing); price `bid`, its $10 step from the move |
| 4. Builder cubes and port tiles | Nothing to add: `BC`, `P1` and `P2` are in 1822PNW's and 1822MX's tile manifests (`tile_counts()`), hence in the tile vocabulary and the encoder's tile table (`BC`: a white tile with a cube icon and no track; ports: blue single-city tiles). A cube lay is `LayTile` with tile `BC` (rotation 0) |
| 5. Many named choices | 24 choices appended (ids 8-31, §3), enumerated from the generator's `choose` / `choose_ability` strings; `via` names the company the choice is about |
| (new) the NdeM's first certificate, a 10% share the market offers beside its plain ones (two distinct moves) | Flag **`president_cert`** (4) on a `BuyShares.president` block (MX only) |
| (new) the Dividend step's `choose`: how the permanent extra train's (2P / LP / MX 3/2P) revenue is paid | `Dividend` family with **`ent0` = the extra train** (`Dividend.extra`), the regular dividend has none |
| `amount` price kind without cells | Cells: **"BuyTrain"** (atoms at lo, hi -- everything the player can pay, 79% of human payments -- and hi-1, plus 20 bins), from the family's price census below; `model_generic` takes it from the vocabulary (`price_cell_types`), and its checkpoint check accepts a checkpoint written while `amount` had no cells (it never priced the kind) |

### Blocks

Small blocks first, the tile lays last. Sizes per title (lay and token blocks of companies: total
size and number of blocks in brackets); `-` = the title has no such move:

| Block | Family | 1822 | 1822PNW | 1822MX | 1822CA |
|---|---|---|---|---|---|
| Pass | Pass | 1 | 1 | 1 | 1 |
| Bid.company | Bid.company | 31 | 21 | 25 | 40 |
| Bid.minor | Bid.company | 30 | 24 | 24 | 30 |
| Par | Par | 60 | 63 | 48 | 66 |
| BuyShares | BuyShares | 20 | 14 | 16 | 22 |
| SellShares | SellShares | 200 | 140 | 160 | 220 |
| RedeemShares | RedeemShares | 20 | 20 | 20 | 20 |
| IssueShares | IssueShares | 20 | 20 | 20 | 20 |
| PayoffPlayerDebt | PayoffPlayerDebt | 1 | 1 | 1 | 1 |
| PayoffPlayerDebtPartial | PayoffPlayerDebtPartial | 1 | 1 | 1 | 1 |
| ChooseAbility.tax_haven | ChooseAbility | 20 | - | - | 22 |
| ChooseAbility.stack | ChooseAbility | 122 | 90 | - | - |
| ChooseAbility | ChooseAbility | 6 | 1 | 1 | 2 |
| Choose.double | Choose | 1 | - | 1 | 1 |
| Choose.egr | Choose | 2 | - | - | - |
| PlaceToken | PlaceToken | 1,266 | 326 | 780 | 1,116 |
| PlaceToken:<company> | PlaceToken | 6 (1) | - | - | 4 (1) |
| HexToken | HexToken | 211 | 163 | 130 | 279 |
| BuyTrain.depot | BuyTrain.depot | 12 | 12 | 13 | 13 |
| BuyTrain.pool | BuyTrain.pool | 12 | 12 | 13 | 13 |
| BuyTrain.exchange | BuyTrain.exchange | 1 | 1 | 1 | 1 |
| BuyTrain.corp | BuyTrain.corp | 480 | 372 | 416 | 533 |
| DiscardTrain | DiscardTrain | 12 | 12 | 13 | 13 |
| Dividend | Dividend | 3 | 3 | 3 | 3 |
| Dividend.extra | Dividend | 6 | 6 | 9 | 6 |
| RunRoutes | RunRoutes | 1 | 1 | 1 | 1 |
| Choose.pullman | Choose | 72 | 72 | 78 | 78 |
| AcquireCompany | AcquireCompany | 61 | 45 | 49 | 70 |
| Merge | Merge | 40 | 31 | 32 | 41 |
| Choose.acquire | Choose | 6 | 6 | 6 | 6 |
| LayTile | LayTile | 78,492 | 55,746 | 41,340 | 162,378 |
| LayTile:<company> | LayTile | 204,918 (7) | 85,368 (9) | 77,340 (8) | 96,456 (11) |
| LayTile:<company>+<partner> | LayTile | 461,484 (16) | 54,768 (4) | 134,160 (10) | 127,224 (4) |
| Choose.convert | Choose | - | 6 | - | - |
| Choose.merge_par | Choose | - | 9 | - | - |
| Choose.merge_shares | Choose | - | 6 | - | - |
| Choose.replace_minor | Choose | - | 24 | - | - |
| Assign | Assign | - | 326 | - | 279 |
| BuyShares.president | BuyShares | - | - | 2 | - |
| RemoveToken | RemoveToken | - | - | 780 | - |
| Bid.token | Bid.token | - | - | 780 | - |
| PlaceToken.destination | PlaceToken | - | - | - | 1,116 |
| Choose.grain | Choose | - | - | - | 78 |
| Choose.route_skip | Choose | - | - | - | 1 |
| Choose.sawmill | Choose | - | - | - | 2 |

Axes (title data): companies (all, the bid boxes' minors `M*` and concessions `C*` included),
majors / minors / all corporations, trains (variants included), map hexes, the manifest's tiles,
par prices = every market cell of a par type, percents = every share unit up to 200%, city slots.

- `Pass`: one index for every passing entity (the fuzz and the corpora never show two passes in
  one legal set; the API would raise on it).
- Bid boxes ($5 steps from the move): `Bid.company` (a concession or a private, price `bid`) and
  `Bid.minor` (a minor's company `M<minor>`, PNW's regionals `MA`..`MC` included, price
  `bid_range`: the price census); `Par`, `BuyShares` (one 10% certificate per
  move: IPO or market), `SellShares` (a bundle per percent), `RedeemShares` / `IssueShares` (the
  operating major's own shares), `PayoffPlayerDebt`, `PayoffPlayerDebtPartial` (price `amount`).
- `ChooseAbility.tax_haven` (1822 P16, CA P11: a major's share into the haven, ipo / market),
  `ChooseAbility.stack` (1822 LUR P17, PNW P21: a bank company to the top / bottom of its stack),
  `ChooseAbility` (an exchange token: 1822 LCDR / CHPR, CA CHPR, PNW P21; MX P16's closure),
  `Choose.double` (the choices round's double cash: 1822 P9, MX / CA P7), `Choose.egr` (1822 EGR P8:
  token or discount) -- each variant's blocks follow its `company_choices` override.
- `PlaceToken` (every city slot: the Token step, the pending London / QMOO tokens),
  `PlaceToken:<company>` (1822 LCDR in the English Channel, CA P10 in Winnipeg), `HexToken` (a
  destination token on a hex), CA `PlaceToken.destination` (ICR's / the exit-specific
  destination's city).
- MX: `RemoveToken` (the chooser's NdeM token), `Bid.token`, `BuyShares.president`.
- Trains: `BuyTrain.depot` (a depot card as one of its variants: L or 2, 7 or E), `BuyTrain.pool`
  (a discarded train: the same type can sit in the depot and the pool), `BuyTrain.exchange` (the L
  -> 2 upgrade of an owned L, $80), `BuyTrain.corp` (another corporation's train, price
  `train_transfer`), `DiscardTrain`, `Dividend` / `Dividend.extra`, `RunRoutes` (the auto-router's
  optimum), `Choose.pullman` (+ CA `Choose.grain`, `Choose.route_skip`).
- `AcquireCompany` (a private), `Merge` (MinorAcquisition's minor, PNW's merger, the NdeM winner's
  major), `Choose.acquire` (pay and token choices); PNW `Choose.convert`, `Choose.merge_par`,
  `Choose.merge_shares`, `Choose.replace_minor` (P20); `Assign` (PNW P15 / P17, CA P13 on a hex),
  CA `Choose.sawmill`.
- `LayTile` (the operating corporation's lay: every hex x every manifest tile x 6) and the company
  blocks: a company's hexes are its tile-lay abilities' hexes (all hexes where an ability names
  none), its tiles the abilities' tiles (the manifest where none names any; a combo takes the union
  of the non-empty lists, Ruby `SpecialTrack#potential_tiles`); the cube companies (PNW P10, MX
  P10 / P11) lay `BC` only; companies on the shared generator path also get `BC` and `PNW5` where
  the title has them (an extra-track company's cube, the coal mine's upgrade).

### Choices of the layout

- **City slots** = every hex x the most cities any tile of the title has (its manifest and every
  preprinted tile: 1822 6, PNW 2, MX 6, CA 4) -- a superset by construction, where 1867 took each
  hex's upgrade closure: the family's company lays (P2 / P29 / P30 town removal, PNW's boom town,
  ports) and extra slots (CA P10) do not follow the plain upgrade rules. A `city` is the city's
  position on the hex's current tile.
- **Percents** run to 200%: 1822MX's NdeM gains a 10% share for every minor it replaces and
  redeemed 110% in the fuzz.
- **Which train or tile instance**: the generator offers one move per train type (a discard,
  another corporation's train) and one instance per tile (since 2026-11-14 the one Ruby's UI
  offers: the first of the name in Ruby's supply order, `g1822_remaining_work.md` "Tile
  instances"; before, the lowest-numbered free one), and the index names the type; a human
  picking another instance of the same type is the same index (the states differ only in the
  order of identical trains -- or, in PNW, in the builder cubes a reused tile instance brings
  back: see the verification below).
- **A train's type is its card's, not its current name** (`rl::g1822::train_type`): an
  attachment renames a train for the run (the pullman "<name>+" / CA "<name>+<2d>", CA's grain
  train "<name>G" / "<name>-G"), and in 1822CA the grain name can stay on for good -- Ruby skips the
  Route step when the attachment took the corporation's last L / LP and it has no route, so nothing
  detaches it (`g1822_remaining_work.md` CA known issues, 2026-11-14). Choose.grain /
  Choose.pullman / BuyTrain.* / DiscardTrain name an "LP-G" (or "LP-GG", "LG") as "LP" ("L"). Before
  that fix a policy game died on `Choose.grain ["route:grain", "LP-G", "0"] is not in the layout`;
  the layouts did not change.
- **Indices mean the same move under either cross-player policy**: the title's policy only
  removes moves.
- **Not in the layout**: the generator's replay-only classes (`g1822_remaining_work.md`
  "Replay-only": out-of-turn tax-haven buys, out-of-order discards of another crowded
  corporation, UI-stale choices, raising one's own bid, re-acquiring an owned company).
- **Size**: 1822's layout holds 747,618 indices, 99.6% of them tile lays and nine in ten of those
  by companies and their combos (P10, P12 and their combos lay any tile anywhere; the corporation's
  own lays are 78,492). The descriptors take ~42 MB in Rust and as
  much as the numpy table (`action_descriptors`): the registry builds a title's layout on its first
  use only (`rl::registry`, lazy per title since A4), so a process that plays 1830 alone never pays
  for it. A lazily computed descriptor (block + mixed radix, no table) would remove the cost; not
  done because the encoder's tests and `rl_layout_info` read the materialized table.

### Verification (2026-11-13)

- **Layouts** (`rl::g1822::tests::layout_blocks`, `index_of_matches_the_descriptors`,
  `rl::tests::layout_fingerprints_are_pinned_per_title`, `tests/test_rl_g1822_index.py`): blocks
  contiguous, every descriptor row distinct, no `dead` index, price kinds exactly on the priced
  blocks (`Bid.company`, `Bid.minor`, MX `Bid.token`, `BuyTrain.corp`, `PayoffPlayerDebtPartial`),
  fingerprints pinned; the 1830 and 1867 pins unchanged.
- **Fuzz through the index API** (`rl::g1822::tests::index_fuzz_many`, `G1822_INDEX_SEEDS=3`):
  every title at its player counts (1822 and CA 3-6, PNW and MX 3-5) x 3 seeds x {the title's
  policy (`RESTRICTED`), the rules'}, 1822+ and MX's higher cert limit on every other seed, up to
  6,000 moves. At every state: every move indexed, indices distinct, each index's descriptor
  agrees with its move (entity, via / combo partner, hex / city, tile / rotation, percent, par $,
  choice, train type and rank, source, the president flag), decode(index) through the API gives
  back the chosen move (combo included) at its chosen price, both ends of every price range apply,
  and apply-by-index leaves the same state (the family's whole state, hash sets sorted) and logs
  the same action dict as apply-by-move; the walk advances by index.

  | Title | Walks | Finished | Ruby dead ends | States | Legal moves indexed | Most in a state | Price ends applied |
  |---|---|---|---|---|---|---|---|
  | 1822 | 24 | 23 | 1 | 23,936 | 344,270 | 448 | 26,630 |
  | 1822PNW | 18 | 18 | 0 | 12,113 | 98,629 | 247 | 15,054 |
  | 1822MX | 18 | 9 | 9 | 13,606 | 105,761 | 230 | 16,880 (1 a Ruby dead end) |
  | 1822CA | 24 | 22 | 2 | 27,623 | 364,537 | 476 | 38,674 |

  Ruby dead ends are states the engine mirrors from a Ruby crash (`g1822::fuzz::ruby_dead_end`;
  `g1822_remaining_work.md`: MX's NdeM out of tokens for an 11th home or holding cash at `close!`,
  a ranged payoff that ends the round into the 11th home, ...); the walk stops there as the
  generator's own fuzz does. (Since 2026-11-14 the NdeM's 11th home follows the printed rules -- a
  new token, an intentional deviation from Ruby -- and is no dead end; the layout did not change:
  its token blocks are indexed by city slot.) Every
  block of every title was offered and played except blocks no walk reached (1822: none; PNW:
  `ChooseAbility` (P21's exchange token); MX: none; CA: none). The defaults (`index_fuzz_1822`,
  `..._1822pnw`, `..._1822mx`, `..._1822ca`: one seed per player count and policy) run in ~1 min
  each. `tests/test_rl_g1822_index.py` walks every title through the Python surface and checks
  apply-by-index against `process_action` of the decoded dict, and that the logged `raw_actions`
  replay to the same state in a fresh engine.
- **Index-level corpus completeness** (`scripts/g1822_completeness.py --index --title <t>`, the
  2026-10 scrape, games at the pipeline's player counts, the rules' moves, every human decision
  including `run_routes`, which matches the RunRoutes index by type and entity): for an exact match
  also `rl_decode_index` == the human action (key and price) and `rl_apply_index` leaves the state
  the human action leaves (`g1822_snapshot` with each corporation's trains as a multiset, players'
  cash, corporations' cash / price / trains / certificates, companies, tiles and tokens, depot,
  pool, bank).

  | Title | Games in scope (3/4/5/6 p) | Decisions | Exactly one index | Ambiguous | Decode / apply mismatch | Policy-excluded | Missing |
  |---|---|---|---|---|---|---|---|
  | 1822 | 683 (180/364/111/28) | 627,506 | 627,427 (99.9874%) | 0 | 0 / 0 | 18 (7 privates, 6 trains, 5 minors) | 79 |
  | 1822PNW | 597 (204/300/93) | 533,995 | 533,950 (99.9916%) | 0 | 0 / 10 | 16 (10 privates, 2 trains, 4 minors) | 35 |
  | 1822MX | 335 (123/159/53) | 287,936 | 287,921 (99.9948%) | 0 | 0 / 0 | 14 (2 privates, 6 trains, 6 minors) | 15 |
  | 1822CA | 151 (31/84/26/10) | 171,365 | 171,343 (99.9872%) | 0 | 0 / 0 | 12 (5 privates, 4 trains, 3 minors) | 22 |

  "Exactly one index" counts the policy-excluded decisions (legal under the rules, one index).
  The games in scope include every optional rule; 1822's per rules combination (`--by-rules`, 2026-11-14,
  same totals on the final layout): every one of its ten combinations (base, `th`, 1822+ with any of No
  Removals / Single Stack / `th`) replays without a rejection and has only these replay-only misses
  (`docs/rl_model.md` "1822+: the optional rules").
  Every miss is one of the generator's documented replay-only classes or a record Ruby HEAD
  rejects (`g1822_remaining_work.md`): 1822: 72 out-of-order discards, 2 re-acquisitions of an
  owned company, 2 UI-stale minor-acquisition choices, 1 raise of one's own highest bid, 1
  out-of-turn tax-haven buy, and 1 `run_routes` by a corporation that is not the one operating
  (248432 @1074: Ruby and the replay accept it; the generator offers the operator's run);
  PNW: exactly the generator's 35 (8 at records Ruby HEAD rejects, 14 out-of-order discards, 3
  re-acquisitions, 3 raises of one's own bid, 5 UI-stale choices, 1 cube on a hex that holds none,
  1 partial payoff above the player's cash); MX: 12 out-of-order discards, 2 re-acquisitions, 1 `run_routes` by a
  non-operating corporation (259775 @1067); CA: 13 out-of-order discards, 1 re-acquisition, and 8
  at records Ruby HEAD rejects (7 passes where Ruby requires a run or a discard -- old rules -- and
  263806's stale-graph lay), where the replay stops too. The index layer adds no miss: every
  generated move has exactly one index. **PNW's 10 apply mismatches are a generator finding, not an
  index one**: the generator lays the lowest-numbered free instance of a tile ("9-2"), the human
  (Ruby's UI) a fresh one ("9-13"); in PNW an instance upgraded off the map keeps its builder
  cubes and brings their discount back when laid again, so the two lays cost $10 apart
  (232649 @1168, 237656 @637, 248980 @893, 249210 @809, 251260 @914, 256962 @1213, ...). Same
  index either way (the descriptor names the tile type); the generator should pick the instance
  Ruby's UI offers -- it does since 2026-11-14 (the PNW rerun: 0 apply mismatches, the rest
  unchanged). Two apply mismatches the first run found were the same
  state with a corporation's identical trains in another order (a human discarding / buying the
  other instance of a type the generator offers once), now compared as multisets; one layout bug
  it found is fixed (CA: the pullman offered to a grain-attached train, renamed "LP-G" for the run
  -- the descriptor names the type before the attachment; 255116 @1481, 264405 @1616 now pass).
  The four runs predate the last layout change (the minors' bids moved to their own block,
  `Bid.minor`); 1822 and PNW also predate dropping unused ability-choice blocks and the CA fix
  (outside CA no attachment renames a train before a route choice). None of these changes another
  move's key; the fuzz above re-checks every move on the final layouts.
- **The 2020-22 corpus** (`human_games/1822`, a 10% sample: the 307 files ending in 7): it is not
  a usable completeness source. Its records follow older rules -- Ruby HEAD rejects 2,538 of its
  games itself (`g1822_remaining_work.md`), and our replay stops by file action 168 (the first
  rounds) in 238 of the sample's 278 games in scope (bid boxes, the minors' first turn and routes
  changed since). Of the 14,563 decisions before those stops, 9,630 match exactly one index (0
  ambiguous, 0 decode / apply mismatches); the 4,933 misses are bids on companies outside today's
  bid boxes (4,767: the stack the seed shuffles today is not the one these games had) and
  FirstTurnHousekeeping / route actions of the old rules.

### Price census and price specs

Human prices of the price-bearing indices, the four 2026-10 scrapes (exact matches, from
`--census-rows`), against `price_pmf`'s cell layouts taken in step units (§6). "Bits" = E[log2
|cell of the human price|] (0 = every human price is a cell of its own), with the share of human
prices on an atom:

| Block (n) | Where humans price | "Bid" cells | "BuyTrain" cells | "BuyCompany" cells | Spec |
|---|---|---|---|---|---|
| Bid.company: concessions and privates (195,037) | 81% at the minimum bid (concessions 93%), 99.9% within 20 steps of it | **0.01** (99.9% on atoms) | 0.17 | 0.37 | `bid` ("Bid" ladder, $5 step from the move) |
| Bid.minor: the minors' companies (45,726; PNW's regionals included) | 79% at the minimum, 2.7% all-in (hi), 7.9% beyond 20 steps (p99: 148 steps) | 0.46 (92% on atoms; the tail in one wide bin) | **0.24** | 0.47 | **`bid_range`** ("BuyTrain" cells, as 1867's minor bids) |
| Bid.token: the NdeM's tokens (1,627, MX) | 92% at the minimum, never above 2 steps ($10 each) | **0.00** | 0.09 | 0.19 | `bid` |
| BuyTrain.corp (11,052) | $1: 29%, all the buyer's cash (hi): 31%, hi-1: 13% | 4.88 | **1.11** (69% on atoms) | 2.07 | `train_transfer` ("BuyTrain") |
| PayoffPlayerDebtPartial (151) | everything the player can pay (hi): 79%; the rest round sums | 6.56 | **0.67** (79% on atoms) | 0.95 | **`amount`: "BuyTrain" cells** |

Two specs follow from it: the bid-box block is split by what is bid on (`Bid.company` with the
"Bid" ladder for concessions and privates, `Bid.minor` with `bid_range` for the minors -- the
split takes the bids from 0.09 to 0.05 bits and gives the minors' long tail 20 bins), and the
`amount` price kind gets the "BuyTrain" cells (lo, hi, hi-1 + 20 bins; the "BuyCompany" layout's 8
bins resolve the round sums worse). Loans: the family has no loan decision but the player's debt
payoff (`PayoffPlayerDebt` in full -- an index -- or partly at a price). Pars, the L -> 2 upgrade,
depot and pool trains, tokens and acquisitions are indices with the state's cost, not prices.

### Generator speed

`rl_legal_indices()` (the title's policy: the generator plus the index function) per human
decision, one process, 20 games of the 2026-10 scrape per title, on the shared machine's cores
24-31 / 56-63 beside other jobs (milliseconds; `g1822_legal_moves_json()`, the generator and its
wire dicts alone, is within 2% of it: the index function costs nothing measurable):

| Title | Decisions | p50 | p90 | p99 | max | mean | Where the time goes |
|---|---|---|---|---|---|---|---|
| 1822 | 18,413 | 2.2 | 31.6 | 220 | 1,300 | 14.1 | Track 58% (53 ms a decision), stock round 22%, Token 7% |
| 1822PNW | 21,020 | 1.7 | 19.7 | 599 | 1,624 | 24.9 | Track 88% (141 ms a decision: every PNW lay is applied to a clone), stock round 5% |
| 1822MX | 15,262 | 1.5 | 15.2 | 87 | 334 | 6.7 | Track 52% (20 ms), stock round 28% |
| 1822CA | 23,777 | 2.8 | 31.0 | 150 | 7,262 | 15.4 | stock round 27%, Track 25%, Route 23% (31 ms; the auto-router runs inside the generator: up to 7 s on a dense late map), Token 13% |

1867's generator takes 1.2 ms per decision on average since its speed-up (5.7 ms before): the 1822
family is 6-21x slower on average (MX 6x, 1822 12x, CA 13x, PNW 21x) and has a long tail (tile
lays checked by applying them to a
clone, PNW's on every lay; minor acquisitions' connection checks; CA's router). The corpus runs
above, 16-22 processes on 16 logical cores, measured 2-3x these numbers (1822: mean 38 ms, p99
577 ms, max 8.7 s; CA: max 17 s). Worth a dedicated speed-up before self-play, as 1867 had.

**Since 2026-11-14** (`g1822_remaining_work.md` "Generator speed": the same moves, the old code
kept as the reference generator and compared state by state on every corpus decision and on
fuzz walks), the same samples (more decisions than above; `scripts/g1822_generator_profile.py`, thread
CPU, the machine under load ~45-60): per human decision before -> after, p50 / p99 / mean ms --
1822 4.6 / 413 / 31.4 -> 1.3 / 51 / 4.4 (7x); 1822PNW 3.8 / 1,129 / 54.0 -> 0.9 / 66 / 4.5 (12x);
1822MX 3.6 / 189 / 16.1 -> 0.9 / 24 / 2.4 (7x); 1822CA 7.2 / 332 / 33.8 -> 1.7 / 40 / 5.3 (6x; the
router still takes ~30 ms a call on average and up to 5-9 s on the densest maps). The
self-play worker's legal list per random-walk position: 1822 22.8 -> 5.6 ms, PNW 42.0 -> 7.5,
MX 7.6 -> 3.7, CA 10.5 -> 4.1.

## 10. 1846's layout (`1846-v1`) -- draft

*Step 1 of making 1846 an RL title (2026-12-17, branch `claude/rl-1846`; step 2, the token encoder, is
`docs/rl_encoder.md` "Version 4"; steps 3-7 -- the pipeline's `TitleSpec`, the importer, the dataset, start files, the
recipe and its CPU dry run -- are `docs/rl_model.md` "1846: data, starts, caps and the CPU dry run"; bots and search
are later steps).* 1846 moved from the rules
titles (`title::rules_titles`) into the RL registry (`title::all_titles`) with `rl_layout_kind`
`Generator`; the site's trimmed wasm package (`site-titles`) keeps it a rules title, so the site plays
it exactly as before. A registry layout from title data (`rl/g1846.rs::block_specs`: the 1846 family
table's company abilities, the trains' N/M variants, the market's par cells), 23,106 indices,
fingerprint `a8c43a968b2bfa9e`; the index function `rl/g1846.rs::move_key` maps every move of
1846's generator (`g1846/legal.rs`, `legal_or.rs`) to exactly one index. The index API is §8's
(Python `rl_legal_indices`, `rl_legal_moves_json`, `rl_decode_index`, `rl_apply_index`,
`rl_price_range`, the `g1846` branch; Rust `rl_g1846_*`). The cross-player policy is the title's
(`RESTRICTED`: no train from another player's corporation, no private or minor of another player's;
the generator's fallback offers them where nothing else is left), `policy="rules"` = Ruby's set;
indices mean the same move under either.

| Block | Family | Offset | Size | Axes | Generator moves |
|---|---|---|---|---|---|
| Pass | Pass | 0 | 1 | - | every pass (the draft's last card, a track step, BuyTrain, BuyCompany, a company pair's end, the Steamboat's skip) |
| Draft | Draft | 1 | 17 | companies (the privates, MS, BIG4, the Pass cards) | DraftDistribution: take an offered card (the price is the state's) |
| Par | Par | 18 | 77 | majors x par cells $40 .. $150 | BuySellParShares |
| BuyShares | BuyShares | 95 | 14 | majors x {`source:ipo` (the treasury), `source:market`} | a 10% certificate (any one of a holder) |
| BuyShares.president | BuyShares | 109 | 7 | majors x {`source:market`}; flag `president_cert` | the receivership buy of the pool's president's certificate (the site's 20%) |
| SellShares | SellShares | 116 | 70 | majors x percent 10 .. 100 | a player's bundle (the stock round, the president's emergency sale) |
| IssueShares | IssueShares | 186 | 10 | percent | the operating corporation's issue, or its emergency issue in BuyTrain |
| RedeemShares | RedeemShares | 196 | 10 | percent | a redemption |
| BuyCompany | BuyCompany | 206 | 12 | companies but the Pass cards; price `company_purchase` | a private or a minor's card at $1 .. face |
| Assign | Assign | 218 | 228 | via MPC / SC / BT x map hexes | MPC's, the Steamboat's, Boomtown's hex |
| Assign.corporation | Assign | 446 | 27 | via MPC / SC / BT x corporations (majors, minors) | the Steamboat's corporation or minor |
| PlaceToken | PlaceToken | 473 | 304 | city slots (every hex x 4: Chicago's four cities, the superset of §9) | a station (a reserved / teleport city included) |
| PlaceToken:C&WI | PlaceToken | 777 | 4 | via C&WI x D6's slots | C&WI's token in Chicago |
| BuyTrain.depot | BuyTrain.depot | 781 | 7 | trains | the depot's next train as the variant named (4 or 3/5, ...) |
| BuyTrain.pool | BuyTrain.pool | 788 | 7 | trains | a discarded train as it is |
| BuyTrain.pool.variant | BuyTrain.pool | 795 | 6 | variant trains x {`train_variant:other`} | a discarded train as the other variant of its pair (the train named is the one the buyer gets) |
| BuyTrain.corp | BuyTrain.corp | 801 | 63 | corporations x trains; price `train_transfer` | another corporation's train as it is, $1 .. the buyer's cash |
| BuyTrain.corp.variant | BuyTrain.corp | 864 | 54 | corporations x variant trains x {`train_variant:other`}; `train_transfer` | another corporation's train as its other variant |
| DiscardTrain | DiscardTrain | 918 | 7 | trains | a crowded corporation's discard |
| Dividend | Dividend | 925 | 3 | payout, half, withhold | Dividend |
| RunRoutes | RunRoutes | 928 | 1 | - | the router's run (a receivership corporation's one move) |
| Bankrupt | Bankrupt | 929 | 1 | - | the president's bankruptcy |
| LayTile | LayTile | 930 | 21,888 | 76 hexes x 48 tiles x 6 | TrackAndToken's lays |
| LayTile:LSL / :MC / :O&I / :LM | LayTile | 22,818 | 72 / 36 / 36 / 144 | via the company x its ability's hexes x tiles x 6 | the companies' lays (MC, O&I and Little Miami lay pairs) |

Choices of the layout:

- **The draft** is the appended family `Draft` (id 31): a card is taken, not bid on (no price
  decision; the last card's discount is the state's). The generator offers the chooser only their
  own cards (the blind draft); see the open questions.
- **Train variants.** A train's type is its current name; Ruby lets the buyer of another
  corporation's train, or of a discarded one, take it as either variant of its N/M pair, and both
  are moves. The train field names the type the BUYER gets; a purchase that turns the train into
  its other variant is the `.variant` block (choice `train_variant:other`, id 32), so the
  as-it-is purchases have 1830 / 1867 / 1822's shape. The depot's next train is always its base
  type: `BuyTrain.depot` names the variant directly, as 1822 names the L card's 2.
- **One move per train type.** 1846's generator offers every train of a crowded corporation and
  every train another corporation holds (the site lists them); trains of one type are
  interchangeable, so the index API keeps the first of each (`rl::g1846::rl_moves`) -- the 1867 and
  1822 generators offer one per type. They differ at most in Ruby's `operated` flag, which no rule
  reads before the next OR's reset (a corporation that has not run this OR holds only trains that
  have not run; trains change hands in the operating corporation's BuyTrain, after its run). The
  fuzz checks every dropped move against the kept one.
- **City slots** are §9's superset (every hex x the most cities of any tile: 4).
- **Not in the layout**: the generator's replay-only classes (`g1846_generator_status`), e.g. a
  player's `buy_company` in the stock round.

Verification (2026-12-17):

- **Layout** (`rl::g1846::tests::layout_blocks`, `index_of_matches_the_descriptors`,
  `the_index_paths_stay_apart`; `tests/test_rl_g1846_index.py`): blocks contiguous, descriptors
  distinct, nothing dead, price kinds exactly on the three priced blocks; the fingerprint pinned in
  `rl::tests`; every earlier pin, `global_vocab_ids_are_pinned` (extended by the two new ids) and
  the 1846 neutrality pins unchanged.
- **Fuzz through the index API** (`rl::g1846::tests::index_fuzz_1846`; more seeds:
  `G1846_INDEX_SEEDS=n ... index_fuzz_many -- --ignored`): 3-5 players x {base, `first_ed`,
  `second_ed_co`, `issue_until_dividends`, `second_ed_co` + `issue_until_dividends`} x {the title's
  policy, the rules'}, every game to its end. At every state: every move indexed, indices distinct,
  each descriptor against its move (entity, via, hex / city, tile / rotation, percent, par $,
  certificate holder and president flag, train type, variant choice and where the train is, price
  kind), both ends of every price range applied, every dropped same-type train move leaving the
  kept one's state (train ids, order and `operated` aside); decode of the chosen index at a random
  price gives the move back, and apply-by-index leaves the state (serialized, the 1846 state
  included) and logs the dict apply-by-move does.

  | Run | Walks (finished) | States | Legal moves indexed | Most in a state | Price ends applied | Dropped same-type moves checked |
  |---|---|---|---|---|---|---|
  | default (`index_fuzz_1846`, 1 seed, ~12 s on 12 threads) | 30 (30) | 11,615 | 100,175 | 117 | 8,264 | 1,923 |
  | `G1846_INDEX_SEEDS=3` (`index_fuzz_many`) | 90 (90) | 33,985 | 288,470 | 120 | 23,664 | 5,295 |

  Every block was offered and played (the rarest: `BuyTrain.pool` / `.pool.variant` 8 offers each,
  `DiscardTrain` 15). No state ever offered two passes or two moves of one index outside the
  same-type train blocks.
- **Index-level corpus check** (`scripts/g1846_completeness.py --index`, the 2026-10 scrape, the
  rules' moves): at every decision the generator matches exactly once (and every `run_routes`),
  exactly one index, decode gives the row back at the recorded price, and apply-by-index leaves the
  recorded action's state (`g1846_snapshot` with certificates, trains and tiles by kind).
  The first 600 games of the scrape (`human_games/scrape_2026_10/1846`, `--limit 600`): **215,685
  decisions (188,950 the generator matched + 26,735 runs), exactly one index each; 0 ambiguous, 0
  decode and 0 apply mismatches**; 21 policy-excluded (legal under the rules, outside `RESTRICTED`).
  The generator level's own unmatched decisions there (3,338; in a 120-game breakdown all
  corporations' issues and redemptions later in the turn -- rules 6.2, the generator's default since
  2026-12-01, where the records followed Ruby's timing) and one refused record are not the layout's.
  A record without a variant buys the train as the variant it is (Ruby's `Train#variant=` ignores
  nil); the generator-level matcher reads it as the base type, so 11 such purchases in a 24-game
  sample "matched" there the other variant's move (the index level matches them right).
- **Legal-move walks** (`scripts/legal_move_walk.py`): the six RL titles' `all` digest
  `ca92d55d...` and the 1817 / 1846 / 1871 generator walks are the same before and after; the new
  `1846rl` walk (the 18 1846 cases through the index API) digests to `63e9e5fa3fe5...`, apart from
  `all`.

Open questions for the next steps:

- **The draft's hidden information.** The legal set reveals only the chooser's own offered cards,
  but the state (and `g1846_sync_round_view`, which reports the draft as a stock round) holds every
  player's picks and the deck's order. Resolved in the token encoder (version 4, step 2:
  `docs/rl_encoder.md` "Version 4"): the mover sees their own picks and hand, every other card the
  same way (`hidden`), the draft as its own round kind. A search tree still clones the true state.
- **Receivership.** A receivership corporation has no president (`g1846_acting_player` is None):
  its run is one move (the router's: forced), but a crowded receivership corporation holding trains
  of several types has a real discard decision that no seat owns. Resolved (step 2, agreed with the
  site session): the first non-bankrupt player in the current order decides it -- `rl_mover_id`,
  the encoder's seat 0, Python's `BaseGame.rl_mover()`.
- **Search.** The Rust tree's `TreeMoves::Generator` knows 1867's and the 1822 family's move types
  only: a 1846 root errs there until its branch is added.

## 11. 1871's layout (`1871-v1`)

*Step 1 of making "The Old Prince 1871" an RL title (2026-12-17, branch `claude/rl-1871`; step 2, the token encoder,
is `docs/rl_encoder.md` "Version 5"; step 3 -- the pipeline's `TitleSpec`, the importer, the dataset, start files, the
recipe and its CPU dry run -- is `docs/rl_model.md` "1871: data, starts, caps and the CPU dry run"; bots and search are
later steps).*
1871 moved from the rules titles (`title::rules_titles`, which keeps 1817 alone in native builds) into the RL registry
(`title::all_titles`) with `rl_layout_kind` `Generator`; the site's trimmed wasm package (`site-titles`) keeps it a
rules title, so the site plays it exactly as before. **Rules: the code's** (the user, 2026-12-01: the 18xx.games
version is the official one): the engine's `pdf_*` options stay at their defaults, as in the recorded games. A
registry layout from title data (`rl/g1871.rs::block_specs`: the companies with the PEIR companies P1-P7, the town
companies, the PEIR and the branches, the trains, the market's par cells $58 / $65 / $74 / $80), 39,370 indices,
fingerprint `a0e7a4595aa6340e`; the index function `rl/g1871.rs::move_key` maps every move of 1871's generator
(`g1871/legal.rs`, `legal_or.rs`) to exactly one index. The index API is §8's (Python `rl_legal_indices`,
`rl_legal_moves_json`, `rl_decode_index`, `rl_apply_index`, `rl_price_range`, the `g1871` branch; Rust `rl_g1871_*`;
the move's `pending` -- `purchase_for` / `borrow_from`, the entity type, a par's cell -- travels in its dict and is
set on apply). The cross-player policy is the title's (`RESTRICTED`: no train from another player's corporation, no
Hunslet of another player's, no Union Bank purchase but its owner's; the rules' set where nothing else is left),
`policy="rules"` = Ruby's set; indices mean the same move under either.

| Block | Family | Offset | Size | Axes | Generator moves |
|---|---|---|---|---|---|
| Pass | Pass | 0 | 1 | - | every pass (the auction, the stock round, Track, Token, BuyTrain, the blocking BuyCompany) |
| Offer | Offer | 1 | 18 | companies but KM | the auctioneer offers a company of their pile |
| Bid | Bid.company | 19 | 18 | companies but KM; price `bid` | a bid on the company up: the minimum (value + $5, the high bid + $5) .. the bidder's cash |
| Par | Par | 37 | 28 | town companies x par $ | a par (the president's certificate from the market at twice the price) |
| Par.ub | Par | 65 | 28 | via UB x town companies x par $ | a par for the Union Bank (`purchase_for` -1, its owner lending) |
| BuyShares | BuyShares | 93 | 28 | corporations x {`source:ipo` (the treasury), `source:market`} | a player's purchase of one certificate |
| BuyShares.ub | BuyShares | 121 | 28 | via UB x corporations x source | the Union Bank's once-a-round purchase, made by its owner |
| SellShares | SellShares | 149 | 210 | corporations x percent (multiples of 10 and the PEIR's 100/n shares: 25, 33, 66, 75, 99) | a player's bundle (the stock round, the president's emergency sale) |
| SellShares.ub | SellShares | 359 | 210 | via UB x corporations x percent | the Union Bank's emergency sale (entity -1) |
| ExchangeShares | ExchangeShares | 569 | 56 | via MC / VR / SB / IB x corporations | an exchange: a reserved Shortline share (MC, VR, SB), a market share (IB) |
| IssueShares | IssueShares | 625 | 15 | percent | the operating corporation's emergency issue |
| Split | Split | 640 | 13 | corporations but the PEIR | a split |
| Choose.branch | Choose | 653 | 6 | branches x {`split:branch`} | the split's branch |
| Choose.token | Choose | 659 | 110 | city slots x {`split:token`} | a parent's station swapped for the branch's (the token's city) |
| Choose.par | Choose | 769 | 4 | par $ x {`split:par`} | the branch's par (a market cell) |
| Choose.train | Choose | 773 | 10 | trains x {`split:train`} | a parent's train to the branch |
| Choose.train.unran | Choose | 783 | 1 | 4+ x {`split:train`}; flag `unran_train` | a parent's unrun 4+ to the branch |
| Choose.money | Choose | 784 | 1 | {`split:money`}; price `amount` | the money given, $0 .. the parent's cash |
| Choose.split | Choose | 785 | 4 | `split:tokens_done`, `split:trains_done`, `split:hunslet_yes`, `split:hunslet_no` | the stations / trains done, the Hunslet to the branch or not |
| BuyCompany | BuyCompany | 789 | 1 | HSE (the companies with a price range); price `company_purchase` | the Hunslet from its player, $1 .. $200 (the cash caps it) |
| PlaceToken | PlaceToken | 790 | 110 | city slots (every hex x 1: no 1871 tile has two cities) | a station |
| BuyTrain.depot | BuyTrain.depot | 900 | 10 | trains | the depot's next train |
| BuyTrain.depot:HSE | BuyTrain.depot | 910 | 10 | via HSE x trains | the Hunslet's `purchase_train` (it closes; its corporation buys the depot's next train, named by the state) |
| BuyTrain.corp | BuyTrain.corp | 920 | 140 | corporations x trains; price `train_transfer` | another corporation's train, $1 .. the buyer's cash |
| BuyTrain.corp.unran | BuyTrain.corp | 1,060 | 14 | corporations x 4+; `train_transfer`, flag `unran_train` | another corporation's unrun 4+ |
| DiscardTrain | DiscardTrain | 1,074 | 10 | trains | a crowded corporation's discard |
| DiscardTrain.unran | DiscardTrain | 1,084 | 1 | 4+; flag `unran_train` | an unrun 4+ discarded |
| Dividend | Dividend | 1,085 | 3 | payout, half, withhold | Dividend (the PEIR also half) |
| RunRoutes | RunRoutes | 1,088 | 1 | - | the router's run |
| Bankrupt | Bankrupt | 1,089 | 1 | - | the bankruptcy (BuyTrain, when the corporation must buy and can't) |
| LayTile | LayTile | 1,090 | 38,280 | 110 hexes x 58 tiles x 6 | Track's lays |

Choices of the layout:

- **The auction** is a company offered (the appended family `Offer`, id 32) and then bid on
  (`Bid.company`) or passed; who must buy a lot nobody bids on is the state's (the receiver, the richest).
- **The Union Bank** (Ruby's `Player.new(-1)`, not a seat): its moves are made by its owner and name it through
  its company, `via` = UB: a purchase or par for it (`purchase_for` -1, `borrow_from` the owner) and its
  emergency sale are the `.ub` blocks. The encoder makes the UB company the holder of its shares and cash
  (version 5).
- **The split** is the appended family `Split` (id 33) and its six choices, family `Choose` with the appended
  choices 33-41; a sub-step's one-off choices (stations done, trains done, the Hunslet) share a block. The
  engine makes the split's hidden auto-choices (one station, one par cell) itself.
- **The Hunslet's train** is a depot purchase through the company (`via` HSE), the train the depot's next.
- **One move per (train type, ran).** The generator offers every train of a crowded corporation, of another
  corporation and of a splitting parent; trains of one type are interchangeable except for whether a 4+ has run
  (an unrun 4+ goes obsolete when the D comes, a run one rusts: `G1871#rust`), so the index API keeps the first
  of each pair (`rl::g1871::rl_moves`) and an unrun 4+ is its own `.unran` block (flag `unran_train`, 8).
  `BaseGame.rl_g1871_train_key(train)` gives a train's (holder, type, unrun) for matching records. The fuzz
  checks every dropped move against the kept one (states compared with trains by type, `ever_operated` kept
  for the 4+).
- **Percents** cover the PEIR's shrinking shares (`readjust_peir`: n certificates of `100 / n`% each).
- **Price kinds** from the scrape's census (`scripts/g1871_completeness.py --census`, 917 games): bids 95.4% at
  the minimum and 99.6% within $19 of it (`bid`: the "Bid" ladder's 20 atoms in $1 steps); the Hunslet 89.6% at
  the top of its range (`company_purchase`: atoms at both ends); another corporation's train 32% at $1 and 29%
  at the cash (`train_transfer`); the split's money 72% at $0, 9% at the top (`amount`). Under
  `pdf_bid_multiple_of_5` a bid's range steps by $5 (the cells in step units, §6).
- **Not in the layout**: the generator's replay-only classes (`g1871_generator_status`: `bankrupt` outside
  BuyTrain, the non-blocking BuyCompany's pass) and Ruby's leniencies the engine notes.

Verification (2026-12-17):

- **Layout** (`rl::g1871::tests::layout_blocks`, `index_of_matches_the_descriptors`,
  `the_index_paths_stay_apart`, `shared_company_abilities_stay_empty_for_1871`; `tests/test_rl_g1871_index.py`):
  blocks contiguous, descriptors distinct, nothing dead, price kinds exactly on the five priced blocks, the
  `unran_train` flag exactly on the `.unran` blocks; the fingerprint pinned in `rl::tests`; every earlier pin,
  `global_vocab_ids_are_pinned` (extended by the new ids) and the neutrality pins unchanged.
- **Fuzz through the index API** (`rl::g1871::tests::index_fuzz_1871`; more seeds:
  `G1871_INDEX_SEEDS=n ... index_fuzz_many -- --ignored`): 3 and 4 players x {the title's policy, the rules'}
  under the code's rules, and every printed-rules option at once, every game to its end. At every state: every
  move indexed, indices distinct, each descriptor against its move (entity, via, the Union Bank's
  `purchase_for` / `borrow_from`, hex / city, tile / rotation, percent, par $, certificate holder, train type and
  holder, the unrun flag, the split's sub-step, price kind), both ends of every price range applied, no Ruby
  leniency taken, every dropped same-key train move leaving the kept one's state; decode of the chosen index at a
  random price gives the move back (its `pending` included), and apply-by-index leaves the state (serialized, the
  1871 state included) and logs the dict apply-by-move does.

  | Run | Walks (finished) | States | Legal moves indexed | Most in a state | Price ends applied | Dropped same-key moves checked |
  |---|---|---|---|---|---|---|
  | default (`index_fuzz_1871`, 2 seeds + the options, ~18 s on 8 threads) | 12 (12) | 8,427 | 54,100 | 65 | 20,116 | 2,549 |
  | `G1871_INDEX_SEEDS=10` (`index_fuzz_many`) | 44 (44) | 22,616 | 147,715 | 82 | 49,002 | 7,277 |

  Every block was offered (the rarest: `Choose.train.unran` once, `DiscardTrain.unran` 8 times, `Choose.money`
  27, `BuyTrain.depot:HSE` 137).
- **Index-level corpus check** (`scripts/g1871_completeness.py`, the whole 2026-10 scrape, 917 games, the rules'
  moves; 9:50 on 12 workers): **531,108 decisions; 531,098 match exactly one index (57,963 runs among them), 0
  ambiguous, 0 decode mismatches**, 15 outside the title's policy (legal, one index). The 6 unmatched are the 6
  records the engine and Ruby refuse (229769, 233107, 235530, 253807, 257603, 257638: upstream rules changes
  after those games). **4 apply mismatches**, all emergency issues: the record sells other treasury certificates
  than the index's move -- the generator's code-default issue bundles are cumulative over the whole treasury,
  the Shortline's reserved (unbuyable) exchange certificates included, where Ruby's `emergency_issuable_bundles`
  takes buyable ones; same index, another certificate (an open question for the site session's generator).
- **Legal-move walks** (`scripts/legal_move_walk.py`): the six RL titles' `all` digest `ed6cdfb6...` and the
  1817 / 1846 / 1846rl / 1871 walks are the same before and after; the new `1871rl` walk (the 16 1871 cases through
  the index API) digests to `7d3fe89399c5...` (11,172 positions), apart from `all`.
- **On upstream 389f41a's rules** (`claude/rl-1871-v2` = `rules/1871-upstream-sync` db22126 + this layout, 2026-12-17):
  the layout is unchanged (`a0e7a4595aa6340e`, 39,370); the index-level corpus check gives **525,602 decisions,
  525,568 exactly one index, 0 ambiguous, 0 decode and 0 apply mismatches** (the 4 emergency issues above are Ruby's
  since 67f0772), 15 outside the title's policy, and the 34 refused records' 34 refused actions unmatched (v1's 6 + 28
  president's sales while the company's issue was due, cc975d0c8); the walk's `all` stays `ed6cdfb6...`, `1871` is
  `ce661f3e...` and `1871rl` `98b1abf48346...` (10,370 positions: 5 of the 8 code-rules walks change, the 8
  all-options walks are the same). `docs/rl_model.md` "1871" has the data rebuilt on these rules.

Open questions for the next steps:

- **The emergency issue's certificates** (above): whether the generator's code-default bundles should leave the
  Shortline's reserved certificates out, as Ruby's UI does (the site session's call; the index is the same).
- **Who acts for the Union Bank.** Its owner (Ruby's `acting_for_entity`): the encoder's mover for a Union Bank
  move and for a corporation it presides (version 5); a training seat credits it to the owner.
- **Search.** The Rust tree's `TreeMoves::Generator` knows 1867's and the 1822 family's move types only: a 1871
  root errs there until its branch is added.

## 12. What the schema cannot express yet

Nothing the 1830, 1867, 1822-family, 1846 or 1871 generators produce: every move of every registered title
has exactly one index and a descriptor that names it (§8, §9, §10, §11). What is left, for the next titles and
the model:

1. **Per-variant knowledge in the 1822 layouts.** Most blocks come from title data (the family
   table's company roles, the companies' tile-lay abilities and combos, the extra trains), but a
   few mirror the generators' own special cases: the cube-only companies (PNW P10, MX P10 / P11),
   the companies whose lays take a variant's own path (`special_lay`), MX's P16 closure, PNW's
   assignment companies (P15 / P17) and CA's P10 / P13 (`rl/g1822.rs`). A new variant (1822CA ERS /
   WRS, 1822PNW's short scenario, 1822MRS / NRS / Africa) needs those rows checked; the fuzz and the
   corpus check catch a missing one as "not in the layout".
2. **State-list picks by (type, rank).** A pullman / grain attachment names the train's type and
   its rank among the corporation's trains of that type, not the train itself; trains of one type
   are interchangeable for the generator (it offers one discard / purchase per type), so this loses
   nothing today.
3. **Memory.** The descriptor tables are materialized: 1822's is 747,618 rows (~42 MB in Rust and
   ~42 MB as the numpy table `action_descriptors` caches), CA's 390k. Descriptors computed on
   demand from the blocks (mixed radix, no table) would remove it; the fingerprint can be streamed.
   Not done here because `rl_layout_info` and the encoder's tests read the table.
4. **Map families and company lays.** A company lay is a `LayTile` row with `via` (and `ent0` for a
   combo), so the generic head factors it P(hex) · P(tile | hex) · P(rot | ...) within its own
   (family, via, ent0) group, as 1830's DH / CS lays: a corporation's own lays and each company's
   are separate groups.
