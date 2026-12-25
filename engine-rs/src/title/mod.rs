pub mod g1817;
pub mod g1817_data;
pub mod g1822;
pub mod g1822ca;
pub mod g1822ca_data;
pub mod g1822mx;
pub mod g1822mx_data;
pub mod g1822pnw;
pub mod g1822pnw_data;
pub mod g1846;
pub mod g1846_data;
pub mod g1871;
pub mod g1871_data;
pub mod g1830;
pub mod g1867;
#[cfg(test)]
pub mod test_title;

use std::collections::HashMap;
use std::sync::Arc;

use crate::steps::{FinishedRound, RoundTransition, StepDesc};
use crate::tiles::TileDef;

// ---------------------------------------------------------------------------
// The GameTitle trait — THE title-dispatch funnel.
//
// Everything the shared rules engine needs from a title goes through this
// trait: the static game data (corporations, companies, trains, phases, map,
// tiles) and the per-title machinery descriptions (ordered step lists, the
// round-flow function). One impl per title; `resolve()` maps the game's
// `title` string to the impl. Engine code must not call `g1830::*` directly
// (the per-title AlphaZero bridge — action layout, encoder — is separate and
// still 1830-pinned; see the multi-title roadmap).
// ---------------------------------------------------------------------------

pub trait GameTitle: Sync {
    /// The title string stored on the game (`BaseGame.title`).
    fn name(&self) -> &'static str;

    // -- round/step machinery descriptions --
    fn auction_steps(&self) -> &'static [StepDesc];
    fn stock_steps(&self) -> &'static [StepDesc];
    fn operating_steps(&self) -> &'static [StepDesc];
    /// The merger-round step list (1867). Only consulted while a
    /// `Round::Merger` is live, which only a flow function returning
    /// `RoundStart::Merger` can create.
    fn merger_steps(&self) -> &'static [StepDesc] {
        &[]
    }
    /// The title's round flow (Ruby/Python `next_round!`): the round that
    /// just finished decides what starts next. `phase_name` lets flows
    /// branch on the phase (1867 interleaves merger rounds in phases 3-7).
    fn next_round(
        &self,
        finished: FinishedRound,
        phase_name: &str,
        phase_operating_rounds: u8,
    ) -> RoundTransition;
    /// Operating order: floated minors operate before majors (1867;
    /// Ruby G1867 `operating_order` partitions after the price sort).
    fn minors_operate_first(&self) -> bool {
        false
    }
    /// Ruby `SELL_BUY_ORDER`: whether a player may still sell in the same
    /// stock turn after buying (1830 `:sell_buy_sell` = true; 1867
    /// `:sell_buy` = false — after the buy the turn has nothing left and
    /// auto-advances with no recorded pass).
    fn stock_sell_after_buy(&self) -> bool {
        true
    }
    /// Major-corp dividend share-price movement: with `Standard` (1830,
    /// base Step::Dividend) any positive distribution moves right and zero
    /// moves left; with `RightIfGePrice` (1867, G1867::Step::Dividend) the
    /// price only moves right when the distributed amount is at least the
    /// share price, zero still moves left, anything between stays put.
    fn dividend_movement(&self) -> DividendMovement {
        DividendMovement::Standard
    }
    /// Ruby `SELL_MOVEMENT` (base.rb `sell_shares_and_change_price`): how a
    /// player's sale moves the share price. 1830 `:down_share` — one step
    /// down per share sold; 1867 `:down_block_pres` — ONE step down per sale
    /// (the whole bundle), and only when the seller was the president
    /// before it (non-president sales leave the price alone).
    fn sell_movement(&self) -> SellMovement {
        SellMovement::DownShare
    }
    /// G1867::StockMarket#right (g_1867/stock_market.rb): a MINOR whose
    /// current cell carries `max_price` never moves right (1-D: it stays;
    /// 2-D: it moves up instead). The 1867 column market caps minors at
    /// $165. Default false (1830 has no minors and no max_price cells).
    fn minor_capped_at_max_price(&self) -> bool {
        false
    }
    /// The per-share price Ruby's `can_ipo_any?` affordability check uses
    /// for an UNPARRED corporation: `can_buy?(entity, president_bundle)`
    /// prices it at `Share#price_per_share` = `corporation.min_price`
    /// (no par yet). 1867 sets every corp's `min_price` to $50 (majors:
    /// the cheapest `can_par?` cell incl. the minor-only `par_1` cells;
    /// minors: MINIMUM_MINOR_PRICE), so a player with $100-139 is OFFERED
    /// "par" although no major par is affordable — and must pass
    /// explicitly. None (default, 1830): the cheapest par cell.
    fn unparred_min_share_price(&self) -> Option<i32> {
        None
    }
    /// Token cost = charter price × straight-line hex distance from the
    /// corp's nearest placed token (1867, G1867::Step::Token
    /// `adjust_token_price_ability!`). Default: flat charter price.
    fn token_price_by_distance(&self) -> bool {
        false
    }
    /// Ruby `SELL_AFTER` (base check_sale_timing): when shares become
    /// sellable. 1830 `:first` (any time after the first stock round);
    /// 1867 `:operate` (only shares of corporations that have operated).
    fn sell_after(&self) -> SellAfter {
        SellAfter::FirstStockRound
    }

    // -- static game data --
    fn starting_cash(&self, num_players: u8) -> i32;
    fn cert_limit(&self, num_players: u8) -> u8;
    fn bank_cash(&self) -> i32;
    fn companies(&self) -> Vec<CompanyDef>;
    fn corporations(&self) -> Vec<CorporationDef>;
    /// The title's train types. `TrainDef.count` is the BASE-rules count —
    /// the encoder normalizes by it, so it never varies per game; the depot
    /// a game actually starts with comes from `num_trains`.
    fn trains(&self) -> Vec<TrainDef>;
    fn phases(&self) -> Vec<PhaseDef>;

    // -- optional rules (Ruby Meta::OPTIONAL_RULES) --

    /// The optional-rule syms this title implements. The constructors reject
    /// any other rule: replaying a game under a rule the engine ignores would
    /// silently diverge from Ruby (and from the Python engine).
    fn optional_rules(&self) -> &'static [&'static str] {
        &[]
    }
    /// Ruby `num_trains`: how many of a train type the depot starts with,
    /// given the game's (validated) optional rules. Default: the title data.
    fn num_trains(&self, td: &TrainDef, _optional_rules: &[String]) -> u32 {
        td.count
    }
    /// Ruby `multiple_buy_only_from_market?` (base
    /// `MULTIPLE_BUY_ONLY_FROM_MARKET = false`), given the game's (validated)
    /// optional rules: a stock turn's further buys of a "multiple_buy"-zone
    /// corporation must come from the market pool, not the IPO
    /// (`BuySellParShares#can_buy_multiple?`). Default: off.
    fn multiple_buy_only_from_market(&self, _optional_rules: &[String]) -> bool {
        false
    }
    /// Ruby `TILE_RESERVATION_BLOCKS_OTHERS == :always` (base `:never`): a
    /// LAID tile's tile-level reservation (a home hex with several cities and
    /// no city given -- 1830 ERIE on E11) blocks every other corporation from
    /// tokening it. Preprinted tiles keep `:never` (slot counting).
    fn laid_tile_reservations_block_others(&self) -> bool {
        false
    }
    fn hex_definitions(&self) -> Vec<HexDef>;
    /// The label printed on a NON-preprinted map hex (Ruby map DSL
    /// `label=` on a white hex — 1867's `city=revenue:0;label=Y` on E17,
    /// D16, O7, J12): upgrades must match it (`upgrades_to_correct_label?`).
    /// Default: none (1830's labelled hexes are all preprinted tiles).
    fn hex_label(&self, _coord: &str) -> Option<&'static str> {
        None
    }
    /// Ruby `future_label` (map DSL `future_label=label:L,color:C`): when a
    /// tile of colour `C` replaces the hex's tile, it must carry label `L`
    /// instead of the current one (1867 J12 Ottawa: Y until the gray X8
    /// `O`). Returns (label, colour name). Default: none.
    fn hex_future_label(&self, _coord: &str) -> Option<(&'static str, &'static str)> {
        None
    }
    /// The preprinted tile DSL + color for a map hex, if any.
    fn preprinted_hex_dsl(&self, coord: &str) -> Option<(&'static str, &'static str)>;
    fn tile_counts(&self) -> Vec<(&'static str, u32)>;
    /// City slot counts for a catalog tile id (fallback when the catalog
    /// entry carries no city geometry).
    fn tile_cities(&self, tile_id: &str) -> Option<Vec<u8>>;
    fn tile_catalog(&self) -> Arc<HashMap<String, TileDef>>;
    /// The raw stock-market grid (rows of cells; None = empty cell).
    fn market_grid(&self) -> Vec<Vec<Option<MarketCell>>>;
    /// How share prices move on the market (Ruby's movement modules).
    fn market_movement(&self) -> MarketMovement;
    /// Max percent of one corporation the open market pool may hold
    /// (Ruby `market_share_limit`; 50 for 1830/1867).
    fn market_pool_limit(&self) -> u8 {
        50
    }
    /// The price grid step for auction bids (1830: bids move in $5 steps).
    /// Used by the MCTS price sampler's snap grid.
    fn bid_price_step(&self) -> i64 {
        5
    }
    /// Whether a corporation may be STARTED (parred / bid-founded) in the
    /// given phase (1867: the six green minors join from phase 3, majors
    /// from phase 4). Default: always startable (1830).
    fn corporation_startable(&self, _sym: &str, _phase_name: &str) -> bool {
        true
    }
    /// Market zone types whose cells are legal par prices for a
    /// corporation of the given class (Ruby G1867::Step::BuySellParShares
    /// #get_all_par_prices: majors par on `%i[par_2 par]`, minors on
    /// `%i[par_1 par]`). 1830's market carries only plain `p` cells, so
    /// the default `["par"]` is exact there.
    fn par_price_types(&self, _corp_type: CorpType) -> &'static [&'static str] {
        &["par"]
    }
    /// The per-OR-turn tile-lay allowance (Ruby `TILE_LAYS`), one slot per
    /// permitted lay in order. Default: 1830's single unrestricted lay.
    fn tile_lays(&self) -> &'static [TileLayDef] {
        const ONE: &[TileLayDef] = &[TileLayDef {
            lay: true,
            upgrade: UpgradeAllowance::Yes,
            cost: 0,
            cannot_reuse_same_hex: false,
        }];
        ONE
    }
    /// The map's hex orientation (Ruby `LAYOUT`). Edge numbers in tile DSL,
    /// borders and stubs are all relative to it. 1830: pointy-top;
    /// 1867: flat-top.
    fn hex_layout(&self) -> HexLayout {
        HexLayout::Pointy
    }

    // -- loans (Ruby InterestOnLoans titles; zero/off for 1830) --

    /// Face value of one loan; 0 = the title has no loans.
    fn loan_value(&self) -> i32 {
        0
    }
    /// Interest per loan per OR. Taking a loan nets `value - interest`
    /// (1867: $50 - $5 = $45); repaying costs the full value.
    fn loan_interest_rate(&self) -> i32 {
        0
    }
    /// Total loans in the bank pool (1867: 72).
    fn num_loans(&self) -> u32 {
        0
    }
    /// Max loans a corporation of the given class may hold.
    fn max_loans(&self, _corp_type: CorpType) -> u32 {
        0
    }

    // -- national corporation (1867's CN; Ruby G1867 setup/add_neutral_tokens) --

    /// The title's non-operating national corporation, if any: which corp
    /// def is the national, the map spots its setup tokens occupy, and the
    /// hexes where a token is held in reserve (Ruby `NATIONAL_RESERVATIONS`).
    /// `None` (default) = the title has no national.
    fn national_setup(&self) -> Option<&'static NationalSetup> {
        None
    }

    // -- train-market rules --

    /// Whether a train may be bought as a trade-in (`exchange`) in phase
    /// `phase` (Ruby BuyTrain#discountable_trains_allowed?). 1867: phase 8
    /// only, so never with the first 8-train. Ruby enforces it in the UI
    /// and in the step's activity, not in process_buy_train; the engine's
    /// handler rejects it too. Default: always (1830's D-train trade-in).
    fn trade_in_allowed(&self, _phase: &str) -> bool {
        true
    }

    /// Whether a corp may buy trains from corps with a DIFFERENT president
    /// (Ruby `ALLOW_TRAIN_BUY_FROM_OTHER_PLAYERS`; 1830 false, 1867 true).
    fn train_buy_from_other_players(&self) -> bool {
        false
    }

    /// Legal-move generator POLICY, not a rule: which purchases across
    /// players the generator (self-play) offers. Replay and
    /// `process_action` follow the title's rules whatever this says. The
    /// default forbids them all (the project's choice: seller consent and
    /// negotiated prices are not modelled; 1867: mergers only of one
    /// player's minors). The 1822 and 1867 generators read it; 1830 has
    /// no such generator.
    fn generator_cross_player(&self) -> CrossPlayerPolicy {
        CrossPlayerPolicy::RESTRICTED
    }
    /// Whether the president may fund an emergency train buy from hand
    /// (1830's EMR). False for loans-only EMR titles (1867: no share
    /// selling, no president cash — loans are the emergency money).
    fn ebuy_president_may_contribute(&self) -> bool {
        true
    }
    /// Ruby `MUST_BUY_TRAIN`: `:route` (1830 — the obligation needs a
    /// runnable route) vs `:always` (1867 — a trainless corp must buy
    /// regardless of routes; true here).
    fn must_buy_train_always(&self) -> bool {
        false
    }
    /// Whether ending the BuyTrain step still trainless nationalizes the
    /// corp on the spot (Ruby G1867::Step::BuyTrain#pass!,
    /// g_1867/step/buy_train.rb:28-31: `@game.nationalize!(current_entity)
    /// if current_entity.trains.empty?`). Fires on an explicit pass AND on
    /// the step's auto-skip — Ruby `Base#skip!` (step/base.rb:60-63) just
    /// calls `pass!`, so a trainless corp that cannot buy anything (no
    /// obligation, nothing affordable) is nationalized without any
    /// recorded action. 1830: false (no national, EMR forces the buy).
    fn buy_train_pass_nationalizes(&self) -> bool {
        false
    }

    // -- game-end timing (Ruby GAME_END_CHECK; base.rb game_end_check /
    //    end_now?) --

    /// GAME_END_CHECK `bank:` — when a broken bank actually ends the game.
    /// 1830: `:full_or` (the current OR SET completes). 1867: `:current_or`
    /// (the next operating round to finish is the last).
    fn bank_game_end_timing(&self) -> GameEndTiming {
        GameEndTiming::FullOr
    }
    /// GAME_END_CHECK `final_phase:` — whether reaching the LAST phase is a
    /// game-end trigger (1867: `:one_more_full_or_set`; 1830 has none).
    /// The timing is always OneMoreFullOrSet for titles that use it.
    fn final_phase_game_end(&self) -> bool {
        false
    }
    /// Ruby GAME_END_TIMING_PRIORITY: when several triggers have latched,
    /// the timing listed FIRST wins (base.rb game_end_check keeps a new
    /// trigger only if its timing has a LOWER index than the latched one).
    /// Base order: current_or, full_or, one_more_full_or_set (after
    /// :immediate/:current_round, which no title here uses). 1867 REORDERS
    /// it (game.rb:316 `%i[one_more_full_or_set current_or]`): once phase 8
    /// is reached, a later bank break does NOT cut the final OR set short.
    fn game_end_timing_priority(&self) -> &'static [GameEndTiming] {
        &[GameEndTiming::CurrentOr, GameEndTiming::FullOr, GameEndTiming::OneMoreFullOrSet]
    }
    /// `game_end_set_final_turn!` override (g_1867 game.rb:787-790): once
    /// ANY game-end trigger latches, the FINAL OR set built at the next
    /// SR→OR transition has this many ORs (1867: 3) and `final_turn` is
    /// pinned to `turn + 1`. None (default) = the base no-op: set size
    /// stays `phase.operating_rounds` and `final_turn` is only consulted
    /// by titles that set it here.
    fn game_end_final_ors(&self) -> Option<u8> {
        None
    }

    /// Company purchase price bounds for in-OR company buys, derived from
    /// face value. Ruby base `Company`: ceil(value/2) .. 2×value; 1867's
    /// `CompanyPriceUpToFace` setup module: $1 .. face. The lower bound also
    /// gates whether the BuyCompany step blocks (a corp with $1 can always
    /// be asked under up-to-face pricing).
    fn company_buy_price_range(&self, value: i32) -> (i32, i32) {
        ((value + 1) / 2, value * 2)
    }

    /// Engine-computed revenue for a recorded route (its `connections`
    /// chains) that carries NO revenue of its own (1867 imports may record
    /// connections without revenue). A recorded revenue is always
    /// authoritative — Ruby `Route#revenue` is `@revenue ||= ...`, seeded
    /// from the record — so this only prices the bare routes; None = the
    /// title never computes (1830). The replay tests still cross-check the
    /// computation against every recorded value (`route_revenue_py`).
    fn recorded_route_revenue(
        &self,
        _game: &crate::game::BaseGame,
        _corp_sym: &str,
        _route: &crate::actions::RouteData,
    ) -> Option<Result<i32, crate::actions::GameError>> {
        None
    }

    // -- AlphaZero-bridge orders (action layout + encoder) --
    //
    // The flat action layout and the encoder need a pinned iteration order
    // for hexes and tiles. The defaults derive them from the title data
    // (map order / tile-catalog order); 1830 OVERRIDES both with frozen
    // historical orders (artifacts of the Python ActionMapper's original
    // construction) because trained checkpoints depend on the exact slots.

    /// The umbrella default of the two RL-bridge readiness flags below
    /// (`rl_layout_kind`, `rl_encoder_ready`), kept as the per-title
    /// override point: a RULES title registers with `false` — 1867 and the
    /// 1822 family play and replay long before their action layout and
    /// encoder land (the flat 1830-shaped slot layout cannot express 1867's
    /// three discounted trains, choose/merge actions, …). Callers never read
    /// this directly: they ask for the layout or the encoder.
    fn alphazero_bridge_ready(&self) -> bool {
        true
    }

    /// How the RL bridge indexes this title's actions (design §2,
    /// `docs/rl_descriptors.md`). `Factored`: the flat
    /// `action_index::build_layout` slot layout over `factored.rs`'s
    /// enumeration — 1830's frozen v1 layout (and the test-only
    /// TEST-5SHARE). `None`: not bridge-ready — every index path
    /// (`factored_legal_indices`, `decode_index`, the price-head slot, the
    /// MCTS tree, `rl_layout_info`) raises "not bridge-ready" instead of
    /// silently indexing the game with 1830's layout. `Generator`: a
    /// registry layout built from title data (`crate::rl`) whose index
    /// function maps the title's own legal-move generator's moves to
    /// indices (1867: `g1867/legal.rs`, layout `1867-v1`); it never goes
    /// through `build_layout`.
    fn rl_layout_kind(&self) -> RlLayoutKind {
        if self.alphazero_bridge_ready() {
            RlLayoutKind::Factored
        } else {
            RlLayoutKind::None
        }
    }

    /// Whether the title has an RL action layout (index space +
    /// descriptors).
    fn rl_layout_ready(&self) -> bool {
        self.rl_layout_kind() != RlLayoutKind::None
    }

    /// Whether the legacy flat encoder (`encoder::spec_for`) can be derived
    /// for this title. Independent of the layout: the generic token encoder
    /// (design §3) has its own readiness.
    fn rl_encoder_ready(&self) -> bool {
        self.alphazero_bridge_ready()
    }

    /// Whether the title-generic token encoder (`crate::rl::encode`,
    /// `docs/rl_encoder.md`) covers this title: `rl_spec_for` builds its
    /// spec and `rl_spec_info` serves it. Default true; false for a title
    /// whose action layout lands before its encoder, so no encoder table,
    /// test or vocabulary iterates it until then (1846 between `1846-v1`
    /// and encoder version 4).
    fn rl_token_encoder_ready(&self) -> bool {
        true
    }

    /// The train types the RL vocabularies name (`crate::rl::Vocab::trains`:
    /// the descriptors' train entities, the encoder's train-type tokens), in
    /// order. Default: the `trains()` names (first occurrence). A title
    /// whose trains turn into another type when bought lists those types
    /// too: 1846's N/M variants (a 4 bought as a 3/5 is a 3/5 from then on).
    fn rl_train_types(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        for t in self.trains() {
            if !out.contains(&t.name) {
                out.push(t.name);
            }
        }
        out
    }

    /// The companies the RL vocabularies name (`crate::rl::Vocab::companies`:
    /// the descriptors' company entities, the encoder's company tokens), in
    /// order. Default: `companies()`. A title whose setup creates companies
    /// its data does not list appends them: 1871's PEIR companies P1-P7
    /// (`setup_preround` makes one for each town company that is neither the
    /// Mainline nor the Shortline: five a game, auctioned with the privates).
    fn rl_companies(&self) -> Vec<CompanyDef> {
        self.companies()
    }

    /// Whether the title is 1822 or one of its `G1822::Game` subclasses.
    /// Such games are driven end to end by `crate::g1822` (a Ruby-faithful
    /// step machine) instead of the shared 1830/1867 round code; every
    /// 1822-specific branch in shared files keys off `BaseGame::g1822`,
    /// which is `Some` exactly for these titles. Default false.
    fn is_g1822_family(&self) -> bool {
        false
    }
    /// The 1822-family constants table (`crate::g1822::family`: Ruby's
    /// `self.class::` constants and the data the step machine reads) —
    /// `Some` exactly for the 1822-family titles.
    fn g1822_family(&self) -> Option<&'static crate::g1822::family::Family> {
        None
    }

    /// Hex order for the flat action layout.
    fn action_hex_order(&self) -> Vec<&'static str> {
        self.hex_definitions().iter().map(|h| h.coord).collect()
    }
    /// Tile order for the flat action layout.
    fn action_tile_order(&self) -> Vec<&'static str> {
        self.tile_counts().iter().map(|(id, _)| *id).collect()
    }
}

/// How the RL bridge indexes a title's actions (`GameTitle::rl_layout_kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RlLayoutKind {
    /// Not bridge-ready: no action layout.
    None,
    /// The flat `action_index::build_layout` slot layout over `factored.rs`
    /// (1830 v1, frozen; TEST-5SHARE).
    Factored,
    /// A registry layout from title data over the title's own legal-move
    /// generator (`crate::rl::generator`; 1867, the 1822 family, 1846, 1871).
    Generator,
}

impl RlLayoutKind {
    pub fn name(self) -> &'static str {
        match self {
            RlLayoutKind::None => "none",
            RlLayoutKind::Factored => "factored",
            RlLayoutKind::Generator => "generator",
        }
    }
}

/// Which purchases between DIFFERENT players' holdings the legal-move
/// generator offers (see `GameTitle::generator_cross_player`). "Other
/// player" = the seller (a corporation's president, a minor's or a
/// company's owning player) is not the buying corporation's president;
/// a seller or buyer without a president counts as another player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrossPlayerPolicy {
    /// Buy a train from a corporation (or minor) another player presides.
    pub trains: bool,
    /// Acquire a private company another player owns.
    pub companies: bool,
    /// Acquire / merge a minor another player owns (bank minors: always;
    /// 1867: a merger round add of a minor the initiator's owner does not
    /// own).
    pub minors: bool,
}

impl CrossPlayerPolicy {
    /// Nothing across players (the default policy).
    pub const RESTRICTED: Self = Self { trains: false, companies: false, minors: false };
    /// Everything the rules allow (Ruby-faithful; replay checks, audits).
    pub const RULES: Self = Self { trains: true, companies: true, minors: true };
}

/// One slot of a title's per-OR-turn tile-lay allowance (one Ruby
/// `TILE_LAYS` entry; 1867: `[{lay, upgrade}, {lay, upgrade:
/// :not_if_upgraded, cost: 20, cannot_reuse_same_hex: true}]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileLayDef {
    /// May this slot lay a NEW (yellow) tile?
    pub lay: bool,
    /// May this slot upgrade an existing tile?
    pub upgrade: UpgradeAllowance,
    /// Extra cost for using this slot (1867: $20 for the second lay).
    pub cost: i32,
    /// This slot may not target a hex already laid this turn (1867's
    /// second lay).
    pub cannot_reuse_same_hex: bool,
}

/// Whether a tile-lay slot may upgrade (Ruby's `upgrade:` values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpgradeAllowance {
    Yes,
    No,
    /// Allowed unless an EARLIER lay this turn was an upgrade (1867).
    NotIfUpgraded,
}

/// How share prices move on the stock market grid (Ruby's
/// `TwoDimensionalMovement` / `OneDimensionalMovement` modules).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarketMovement {
    /// 2-D grid (1830): right/up on gains, left/down on losses; an edge
    /// move falls back to the perpendicular direction (right→up, left→down).
    TwoDimensional,
    /// Single-row market (1867): prices only move along the row; there is
    /// no vertical movement and no edge fallback.
    OneDimensional,
    /// 2-D grid whose `up` falls back to DOWN-RIGHT (r+1, c+1) when no cell
    /// sits above (G1822::StockMarket#up — the compressed upper market);
    /// otherwise TwoDimensional. Ruby's base movement moves `down` without
    /// an existence check and `move` ignores a missing target cell; the
    /// helpers here stay put instead, which is the same outcome.
    TwoDimensionalUpDownRight,
}

/// 1830: Railways & Robber Barons.
pub struct G1830;

impl GameTitle for G1830 {
    fn name(&self) -> &'static str {
        "1830"
    }
    fn auction_steps(&self) -> &'static [StepDesc] {
        g1830::auction_steps()
    }
    fn stock_steps(&self) -> &'static [StepDesc] {
        g1830::stock_steps()
    }
    fn operating_steps(&self) -> &'static [StepDesc] {
        g1830::operating_steps()
    }
    fn next_round(
        &self,
        finished: FinishedRound,
        _phase_name: &str,
        phase_operating_rounds: u8,
    ) -> RoundTransition {
        g1830::next_round(finished, phase_operating_rounds)
    }
    fn starting_cash(&self, num_players: u8) -> i32 {
        g1830::starting_cash(num_players)
    }
    fn cert_limit(&self, num_players: u8) -> u8 {
        g1830::cert_limit(num_players)
    }
    fn bank_cash(&self) -> i32 {
        g1830::BANK_CASH
    }
    fn companies(&self) -> Vec<CompanyDef> {
        g1830::companies()
    }
    fn corporations(&self) -> Vec<CorporationDef> {
        g1830::corporations()
    }
    fn trains(&self) -> Vec<TrainDef> {
        g1830::trains()
    }
    fn optional_rules(&self) -> &'static [&'static str] {
        g1830::OPTIONAL_RULES
    }
    fn num_trains(&self, td: &TrainDef, optional_rules: &[String]) -> u32 {
        g1830::num_trains(td, optional_rules)
    }
    fn multiple_buy_only_from_market(&self, optional_rules: &[String]) -> bool {
        g1830::multiple_buy_only_from_market(optional_rules)
    }
    /// G1830 `TILE_RESERVATION_BLOCKS_OTHERS = :always`.
    fn laid_tile_reservations_block_others(&self) -> bool {
        true
    }
    fn phases(&self) -> Vec<PhaseDef> {
        g1830::phases()
    }
    fn hex_definitions(&self) -> Vec<HexDef> {
        g1830::hex_definitions()
    }
    fn preprinted_hex_dsl(&self, coord: &str) -> Option<(&'static str, &'static str)> {
        g1830::preprinted_hex_dsl(coord)
    }
    fn tile_counts(&self) -> Vec<(&'static str, u32)> {
        g1830::tile_counts()
    }
    fn tile_cities(&self, tile_id: &str) -> Option<Vec<u8>> {
        g1830::tile_cities(tile_id)
    }
    fn tile_catalog(&self) -> Arc<HashMap<String, TileDef>> {
        crate::tiles::tile_catalog_1830()
    }
    fn market_grid(&self) -> Vec<Vec<Option<MarketCell>>> {
        g1830::market_grid()
    }
    fn market_movement(&self) -> MarketMovement {
        MarketMovement::TwoDimensional
    }
    fn action_hex_order(&self) -> Vec<&'static str> {
        g1830::action_hex_order()
    }
    fn action_tile_order(&self) -> Vec<&'static str> {
        g1830::action_tile_order()
    }
}

/// Every implemented title. New titles register here. Test builds also
/// register the synthetic `TEST-5SHARE` title (see `test_title.rs`) so the
/// per-title memoized maps (abilities, layouts, encoder specs) and the
/// frozen-1830 pins are exercised with MORE than one title.
pub fn all_titles() -> &'static [&'static dyn GameTitle] {
    #[cfg(test)]
    {
        static TITLES: [&'static dyn GameTitle; 9] = [
            &G1830,
            &g1867::G1867,
            &g1822::G1822,
            &g1822pnw::G1822Pnw,
            &g1822mx::G1822Mx,
            &g1822ca::G1822Ca,
            &g1846::G1846,
            &g1871::G1871,
            &test_title::Test5Share,
        ];
        &TITLES
    }
    // The wasm package trimmed to the site's titles (site/build-site.sh, docs/SITE_ENGINE_RS_1867.md §3.10; 1822 and
    // 1822CA: docs/SITE_ENGINE_RS_1822.md §4.4, P4; 1822PNW: §9, P6): the other titles left out of the registry. 1846
    // and 1871 stay rules titles there (`rules_titles`): the site plays them, nothing in the browser indexes them.
    #[cfg(all(not(test), feature = "site-titles"))]
    {
        static TITLES: [&'static dyn GameTitle; 5] =
            [&G1830, &g1867::G1867, &g1822::G1822, &g1822ca::G1822Ca, &g1822pnw::G1822Pnw];
        &TITLES
    }
    #[cfg(all(not(test), not(feature = "site-titles")))]
    {
        static TITLES: [&'static dyn GameTitle; 8] = [
            &G1830,
            &g1867::G1867,
            &g1822::G1822,
            &g1822pnw::G1822Pnw,
            &g1822mx::G1822Mx,
            &g1822ca::G1822Ca,
            &g1846::G1846,
            &g1871::G1871,
        ];
        &TITLES
    }
}

/// RULES titles: titles the engine plays and replays that are NOT in the RL
/// registry `all_titles()` (no RL layout, encoder or vocabulary iterates
/// them, so registering one leaves the training's per-title tables and pins
/// untouched by construction). 1817
/// (docs/RUST_PORT_1817_1871_1846.md: bots later, at Caleb's discretion).
/// 1846 and 1871 moved into the RL registry with their layouts `1846-v1`
/// (`crate::rl::g1846`) and `1871-v1` (`crate::rl::g1871`), except in the
/// site's trimmed wasm package (`site-titles`), whose registry stays the
/// site's RL titles: there they are still rules titles. The site layer
/// offers 1817, 1846 and 1871 in every build (docs/SITE_ENGINE_RS_1817.md,
/// docs/SITE_ENGINE_RS_1846.md, docs/SITE_ENGINE_RS_1871.md); a title is in
/// exactly one of the two lists.
pub fn rules_titles() -> &'static [&'static dyn GameTitle] {
    #[cfg(all(not(test), feature = "site-titles"))]
    {
        static TITLES: [&'static dyn GameTitle; 3] = [&g1817::G1817, &g1846::G1846, &g1871::G1871];
        &TITLES
    }
    #[cfg(any(test, not(feature = "site-titles")))]
    {
        static TITLES: [&'static dyn GameTitle; 1] = [&g1817::G1817];
        &TITLES
    }
}

/// Whether `name` is a title this build can construct: the RL registry
/// (`all_titles`) or a rules title (`rules_titles`).
pub fn is_registered(name: &str) -> bool {
    all_titles().iter().chain(rules_titles()).any(|t| t.name() == name)
}

/// The title impl for a game's `title` string. Unknown names panic — the
/// string is engine-internal (set from `GameTitle::name` at construction),
/// so a miss is a bug, not user input.
pub fn resolve(name: &str) -> &'static dyn GameTitle {
    all_titles()
        .iter()
        .chain(rules_titles())
        .copied()
        .find(|t| t.name() == name)
        .unwrap_or_else(|| panic!("unknown game title: {name}"))
}

// ---------------------------------------------------------------------------
// Shared hex-grid geometry (pointy-top, letter+number coordinates) — the
// coordinate scheme tobymao/18xx titles share. Moved out of g1830.rs because
// it is math over coordinates, not title data.
// ---------------------------------------------------------------------------

/// Parses a hex coordinate like "H12" into (row_letter_index, number).
/// Letter part → x as Ruby `Hex::LETTERS` / `NEGATIVE_LETTERS` index it:
/// A=0..Z=25, AA=26..AZ=51, a=-1..z=-26 (1822CA's map spans "a6" to
/// "AP8"). Number part → y (raw number).
pub fn parse_coord(coord: &str) -> (i32, i32) {
    let letters: String = coord.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
    let number: i32 = coord[letters.len()..].parse().expect("invalid hex coordinate number");
    let b = letters.as_bytes();
    let letter = match b {
        [c] if c.is_ascii_uppercase() => (c - b'A') as i32,
        [c] if c.is_ascii_lowercase() => -((c - b'a') as i32 + 1),
        [b'A', c] if c.is_ascii_uppercase() => 26 + (c - b'A') as i32,
        _ => panic!("invalid hex coordinate letters in {coord}"),
    };
    (letter, number)
}

/// A map's hex orientation (Ruby `Engine::Hex::DIRECTIONS` keys / a title's
/// `LAYOUT`). Determines which neighbor sits across each numbered edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HexLayout {
    /// Pointy-top hexes (1830).
    Pointy,
    /// Flat-top hexes (1867).
    Flat,
}

/// Pointy-top hex direction deltas in (d_letter, d_number) space.
///
/// The Python engine's pointy-top direction deltas are in
/// (dx, dy) = (d_number, d_letter) space:
///   0:(-1,1), 1:(-2,0), 2:(-1,-1), 3:(1,-1), 4:(2,0), 5:(1,1)
///
/// We store coordinates as (letter_index, number), so we swap to (dy, dx):
const HEX_DELTAS: [(i32, i32); 6] = [
    (1, -1),  // 0: upper-right  (Python dx=-1, dy=+1)
    (0, -2),  // 1: right        (Python dx=-2, dy= 0)
    (-1, -1), // 2: lower-right  (Python dx=-1, dy=-1)
    (-1, 1),  // 3: lower-left   (Python dx=+1, dy=-1)
    (0, 2),   // 4: left         (Python dx=+2, dy= 0)
    (1, 1),   // 5: upper-left   (Python dx=+1, dy=+1)
];

/// Flat-top hex direction deltas in (d_letter, d_number) space.
///
/// Ruby `Hex::DIRECTIONS[:flat]` maps `[other.x - x, other.y - y]` to the
/// edge number with x = letter index, y = number:
///   [0,2]=>0, [-1,1]=>1, [-1,-1]=>2, [0,-2]=>3, [1,-1]=>4, [1,1]=>5
/// (verified against the 1867 map: G15's `stub=edge:1` points at Toronto
/// F16; F16's city paths a:1 → E17 Hamilton and a:4 → G15 Peterborough;
/// D2 Timmins' a:1 pairs with C3's a:4.)
const HEX_DELTAS_FLAT: [(i32, i32); 6] = [
    (0, 2),   // 0
    (-1, 1),  // 1
    (-1, -1), // 2
    (0, -2),  // 3
    (1, -1),  // 4
    (1, 1),   // 5
];

/// Format (letter_index, number) back to a coordinate string like "H12"
/// (the inverse of [`parse_coord`]).
fn format_coord(letter: i32, number: i32) -> String {
    if letter < 0 {
        let ch = (b'a' + (-letter - 1) as u8) as char;
        return format!("{}{}", ch, number);
    }
    if letter >= 26 {
        let ch = (b'A' + (letter - 26) as u8) as char;
        return format!("A{}{}", ch, number);
    }
    let ch = (b'A' + letter as u8) as char;
    format!("{}{}", ch, number)
}

/// Compute hex adjacency from a set of hex coordinates.
/// Returns hex_id -> { direction -> neighbor_hex_id } for all valid neighbors.
pub fn compute_adjacency(coords: &[&str], layout: HexLayout) -> HashMap<String, HashMap<u8, String>> {
    let deltas = match layout {
        HexLayout::Pointy => &HEX_DELTAS,
        HexLayout::Flat => &HEX_DELTAS_FLAT,
    };
    let coord_set: std::collections::HashSet<String> =
        coords.iter().map(|c| c.to_string()).collect();

    let mut adjacency: HashMap<String, HashMap<u8, String>> = HashMap::new();

    for &coord in coords {
        let (letter, number) = parse_coord(coord);
        let mut neighbors = HashMap::new();

        for (dir, (dl, dn)) in deltas.iter().enumerate() {
            let nl = letter + dl;
            let nn = number + dn;
            // (negative letters: 1822CA's a6 / a8; no other map has them)
            if (-26..52).contains(&nl) {
                let neighbor = format_coord(nl, nn);
                if coord_set.contains(&neighbor) {
                    neighbors.insert(dir as u8, neighbor);
                }
            }
        }

        adjacency.insert(coord.to_string(), neighbors);
    }

    adjacency
}

/// The hex edges track may never cross, per hex: Ruby's impassable borders
/// (`border=edge:N,type:impassable`), from the title's `HexDef.borders`
/// (`impassable: true`) and from the preprinted-hex DSL. Ruby
/// `Game::Base#connect_hexes` drops exactly these from `hex.neighbors`
/// (`border.type == :impassable`); a border with no type (1830's I1/J2/A9/
/// A11, 1867's D2/C3/E1/A17/A19 — drawn between hexes of one offboard
/// group) or a cost-only border (1867's $80 waters) is NOT a wall. Edges
/// are sorted, deduplicated; hexes without walls are absent.
pub fn title_walls(title: &dyn GameTitle) -> HashMap<String, Vec<u8>> {
    let mut out: HashMap<String, Vec<u8>> = HashMap::new();
    for d in title.hex_definitions() {
        let mut edges: Vec<u8> = d.borders.iter().filter(|b| b.impassable).map(|b| b.edge).collect();
        if let Some((dsl, _)) = title.preprinted_hex_dsl(d.coord) {
            edges.extend(dsl_impassable_edges(dsl));
        }
        edges.sort_unstable();
        edges.dedup();
        if !edges.is_empty() {
            out.insert(d.coord.to_string(), edges);
        }
    }
    out
}

/// The `border=edge:N,type:impassable` edges of a hex DSL string.
pub fn dsl_impassable_edges(dsl: &str) -> Vec<u8> {
    dsl.split(';')
        .filter_map(|part| {
            let rest = part.trim().strip_prefix("border=")?;
            let (mut edge, mut impassable) = (None, false);
            for kv in rest.split(',') {
                match kv.split_once(':') {
                    Some(("edge", v)) => edge = v.trim().parse::<u8>().ok(),
                    Some(("type", v)) => impassable = v.trim() == "impassable",
                    _ => {}
                }
            }
            if impassable {
                edge
            } else {
                None
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Title-agnostic definition structs — the shape every title's data module
// fills in (moved here from g1830.rs so future titles share them).
// ---------------------------------------------------------------------------

/// A corporation's class (Ruby `type:`). Drives per-type train limits,
/// operating order, dividend/par/merger rules in titles that mix classes
/// (1867: 16 minors + 8 majors + the CN national). Every 1830 corp is a
/// Major.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CorpType {
    #[default]
    Major,
    /// Single-cert (100%) player-owned company that operates like a small
    /// corporation (1867 minors).
    Minor,
    /// A non-operating national corporation (1867's CN).
    National,
}

/// One map spot a national token occupies from setup (Ruby G1867
/// `add_neutral_tokens`, game.rb:913-930).
pub struct NationalTokenSpot {
    pub hex: &'static str,
    /// Which city on the hex: false = `cities.first`, true = `cities.last`
    /// (1867: L12 Montreal's THIRD city holds the neutral token).
    pub last_city: bool,
    /// A `type: :neutral` placeholder token (removed at
    /// `green_minors_available`; never blocks route traversal) vs one of
    /// the national's own tokens (F16 Toronto holds CN's first).
    pub neutral: bool,
}

/// A title's national-corporation setup (Ruby G1867 `setup`): the corp def
/// whose `corp_type` is [`CorpType::National`] plus its map presence.
pub struct NationalSetup {
    pub sym: &'static str,
    /// Hex ids where a national token is RESERVED for later placement
    /// (Ruby `NATIONAL_RESERVATIONS`; 1867: Montreal L12 — consumed by
    /// `place_639_token` or nationalization on that hex).
    pub reservations: &'static [&'static str],
    pub tokens: &'static [NationalTokenSpot],
}

/// How a corporation's treasury is funded (Ruby `capitalization:`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Capitalization {
    /// On float the corporation receives par × total shares from the bank
    /// (1830).
    #[default]
    Full,
    /// The corporation receives par × shares sold as each share is bought
    /// from the IPO; no lump sum on float (1867). Not yet implemented — no
    /// registered title sets it.
    Incremental,
}

pub struct CorporationDef {
    pub sym: &'static str,
    pub name: &'static str,
    pub token_prices: &'static [i32],
    pub home_hex: &'static str,
    pub home_city_index: u8,
    /// Whether the home hex tile is reserved for this corp (token placed after tile upgrade).
    pub reserved: bool,
    /// Certificate sizes in percent, president first (Ruby `shares:`;
    /// 1830: 20,10×8). The share UNIT is the smallest entry; a cert's unit
    /// count is `percent / unit` (1830 president = 2 units of 10%).
    pub shares: &'static [u8],
    /// Percent of shares that must leave the IPO for the corp to float
    /// (Ruby `float_percent:`; 1830: 60).
    pub float_percent: u8,
    pub capitalization: Capitalization,
    /// The corporation's class (1830: always Major).
    pub corp_type: CorpType,
    /// Max percent one player may hold (Ruby `max_ownership_percent`;
    /// 1830: 60. 1867 minors: 100).
    pub max_ownership_percent: u8,
    /// Treasury/IPO shares sell at market price instead of par (Ruby
    /// `always_market_price`; 1867: true).
    pub always_market_price: bool,
}

pub struct CompanyDef {
    pub sym: &'static str,
    pub name: &'static str,
    pub value: i32,
    pub revenue: i32,
    /// Special powers, transcribed from the title data's `abilities` arrays.
    /// Queried via `crate::abilities` — engine code must not key on company
    /// syms.
    pub abilities: &'static [AbilityDef],
    /// Auction price-floor discount (1867's dutch single-item auction
    /// lowers min_bid by $5/round via this; 0 = none).
    pub discount: i32,
    /// Whether the company is offered in the opening auction (false for
    /// 1867's hidden '3' phase blocker, which exists as an entity but is
    /// never auctioned or owned).
    pub auctionable: bool,
}

pub struct TrainDef {
    pub name: &'static str,
    pub distance: u32,
    pub price: i32,
    pub count: u32,
    pub rusts_on: Option<&'static str>,
    /// Revenue multiplier (1867's 2+2 and 5+5E double route revenue; 1).
    pub multiplier: u32,
    /// Phase on which this train becomes obsolete (runs once more, then
    /// removed — 1867's 6/7/8 vs the hard rust of `rusts_on`). None = never.
    pub obsolete_on: Option<&'static str>,
    /// Event types fired when this train is bought (Ruby/Python `events:`;
    /// 1830: `close_companies` on the first 5-train).
    pub events: &'static [&'static str],
    /// The phase name on which this train becomes purchasable from the depot
    /// even while it is not the head-of-queue train. Mirrors Python's
    /// `Train.available_on` (entities.py:806); in 1830 only the D-train sets
    /// it ("6").
    pub available_on: Option<&'static str>,
    /// Exchange discount: when the buyer trades in a train of the given name,
    /// the depot price drops by the given amount. Mirrors the D-train's
    /// `discount` map (g1830.py:589). Empty for trains without a discount.
    pub discount: &'static [(&'static str, i32)],
}

pub struct PhaseDef {
    pub name: &'static str,
    /// The train purchase that triggers this phase (Ruby/Python `on:`;
    /// None for the opening phase).
    pub on: Option<&'static str>,
    pub train_limit: u8,
    /// Train limit for Minor-class corps when it differs (Ruby's per-type
    /// `train_limit: {minor: 2, major: 4}`; None = same as `train_limit`).
    pub minor_train_limit: Option<u8>,
    pub tiles: &'static [&'static str],
    pub operating_rounds: u8,
    /// Status flags active during this phase (Ruby/Python `status:`;
    /// 1830: `can_buy_companies` in phases 3-4).
    pub status: &'static [&'static str],
}

pub struct MarketCell {
    pub price: i32,
    /// The cell's type flags. 1830 cells carry at most one; 1867 cells
    /// COMBINE them (e.g. `165zCm` = major par + convert range + minor
    /// price cap), which is why this is a list, not a single zone.
    pub zones: Vec<MarketZone>,
}

/// Sale-timing policy (Ruby `SELL_AFTER`; see [`GameTitle::sell_after`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SellAfter {
    /// `:first` — no stock-round sales during the first stock round.
    FirstStockRound,
    /// `:operate` — only shares of corporations that have operated.
    Operate,
}

/// When a latched game-end trigger actually ends the game (Ruby
/// GAME_END_CHECK values; base.rb `end_now?`). When several triggers are
/// latched, the title's `game_end_timing_priority` decides which timing
/// is active (Ruby GAME_END_TIMING_PRIORITY — per title).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GameEndTiming {
    /// `:current_or` — the next operating round to finish is the last.
    CurrentOr,
    /// `:full_or` — the current OR SET completes first.
    FullOr,
    /// `:one_more_full_or_set` — one more FULL OR set after this turn
    /// (`final_turn = turn + 1`, base.rb:2987-2989).
    OneMoreFullOrSet,
}

/// Major-corp dividend price-movement policy (see
/// [`GameTitle::dividend_movement`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DividendMovement {
    /// Base Step::Dividend: positive distribution → right, zero → left.
    Standard,
    /// G1867: right only when the distribution ≥ the share price; zero →
    /// left; in between → no movement.
    RightIfGePrice,
}

/// Sale price-movement policy (see [`GameTitle::sell_movement`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SellMovement {
    /// Ruby `:down_share`: one `move_down` per share sold (1830).
    DownShare,
    /// Ruby `:down_block_pres`: one `move_down` per sale, only when the
    /// seller was president before it (1867; `down` is `left` on a 1-D
    /// market).
    DownBlockPres,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MarketZone {
    Normal,
    /// Par cell (1830; 1867's `p` = par for every corp class).
    Par,
    /// Minor-class par (1867 `x`, Ruby `par_1`).
    Par1,
    /// Major-class par (1867 `z`, Ruby `par_2`).
    Par2,
    /// Minor→major conversion price range (1867 `C`).
    ConvertRange,
    /// Price cap for minor pars (1867 `m`, Ruby `max_price`).
    MaxPrice,
    /// No-cert-limit zone (1830 yellow).
    Yellow,
    /// Unlimited-holdings zone (1830 orange).
    Orange,
    /// Multiple-buy zone (1830 brown).
    Brown,
    /// Game-end cell (1822 `e`, Ruby `:endgame`): reaching it latches the
    /// stock-market game-end trigger.
    EndGame,
}

impl MarketZone {
    /// The Ruby/Python type string (`SharePrice.types` entries).
    pub fn type_str(&self) -> &'static str {
        match self {
            MarketZone::Normal => "normal",
            MarketZone::Par => "par",
            MarketZone::Par1 => "par_1",
            MarketZone::Par2 => "par_2",
            MarketZone::ConvertRange => "convert_range",
            MarketZone::MaxPrice => "max_price",
            MarketZone::Yellow => "no_cert_limit",
            MarketZone::Orange => "unlimited",
            MarketZone::Brown => "multiple_buy",
            MarketZone::EndGame => "endgame",
        }
    }
}

pub struct HexDef {
    pub coord: &'static str,
    pub hex_type: HexType,
    pub terrain_cost: i32,
    /// Per-edge specialities (impassable borders, edge-crossing costs).
    /// Empty for hexes without them (1830: the seven impassable edges of
    /// E7/F8/C11/C13/D12/B16/C17; 1867: impassable river edges + $80
    /// waters). Walls are read through [`title_walls`].
    pub borders: &'static [BorderDef],
}

/// One hex edge's border speciality (Ruby `borders:` entries).
pub struct BorderDef {
    pub edge: u8,
    /// Cost to cross when laying track over this edge (None with
    /// `impassable: false` is unused; None with `impassable: true` is a
    /// hard wall).
    pub cost: Option<i32>,
    pub impassable: bool,
}

pub enum HexType {
    Blank,
    City {
        revenue: i32,
        slots: u8,
    },
    Town {
        revenue: i32,
    },
    DoubleCity {
        revenue: i32,
    },
    DoubleTown,
    Offboard {
        yellow_revenue: i32,
        brown_revenue: i32,
    },
    Path,
}

// ---------------------------------------------------------------------------
// Shared, title-agnostic private-company ability definitions.
//
// Mirrors the Ruby tobymao/18xx `abilities:` arrays (and the Python engine's
// title data, e.g. rl18xx/game/engine/game/title/g1830.py). Each title's
// `CompanyDef` carries a static list of these; engine code queries them via
// `crate::abilities` instead of keying on company syms, so adding a new
// title's privates means writing data, not engine code.
// ---------------------------------------------------------------------------

/// Who must own the company for the ability to be live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerType {
    Player,
    Corporation,
}

/// Timing gate (mirrors Ruby/Python `when:`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbilityWhen {
    /// Usable at any step of the owning corporation's OR turn (CS tile lay).
    OwningCorpOrTurn,
    /// Usable at any time (MH exchange `when: "any"`).
    Any,
    /// Triggered when the named corporation buys its first train (BO close).
    BoughtTrain,
}

/// Share sources an exchange ability may draw from (`from: [ipo, market]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShareSource {
    Ipo,
    Market,
}

/// A single private-company ability, transcribed from the title data.
#[derive(Debug)]
pub enum AbilityDef {
    /// Tile lays / upgrades on `hexes` are forbidden while the company is
    /// owned by an entity of `owner_type` (1830: all player-owned blocks).
    BlocksHexes {
        owner_type: OwnerType,
        hexes: &'static [&'static str],
    },
    /// Bonus tile lay on `hexes` restricted to `tiles` (CS on B20).
    TileLay {
        owner_type: OwnerType,
        hexes: &'static [&'static str],
        tiles: &'static [&'static str],
        when: AbilityWhen,
        count: u32,
    },
    /// Lay a tile + station token on an unconnected hex (DH on F16).
    /// Like Ruby's Teleport, timing is implicitly the track step.
    Teleport {
        owner_type: OwnerType,
        hexes: &'static [&'static str],
        tiles: &'static [&'static str],
    },
    /// Exchange the company for a share of one of `corporations` (MH -> NYC).
    Exchange {
        owner_type: OwnerType,
        corporations: &'static [&'static str],
        from: &'static [ShareSource],
        when: AbilityWhen,
    },
    /// The company may not be bought by a corporation (BO).
    NoBuy,
    /// Buying the company grants the share `<corporation>_<share_index>`.
    /// Index 0 is the president's certificate — granting it triggers a
    /// pending par for the corporation (BO -> B&O). Index > 0 is a normal
    /// share granted outright (CA -> PRR_1).
    Shares {
        corporation: &'static str,
        share_index: u8,
    },
    /// +`amount` route revenue for routes visiting any of `hexes` while the
    /// company is owned by an entity of `owner_type` (1867's NFB/MB/QB/SCT).
    HexBonus {
        owner_type: OwnerType,
        hexes: &'static [&'static str],
        amount: i32,
    },
    /// The company closes when the trigger fires (BO closes when B&O buys
    /// its first train).
    Close {
        when: AbilityWhen,
        corporation: &'static str,
    },
}
