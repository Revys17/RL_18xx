//! **1817**, Ruby `G1817::Game` (lib/engine/game/g_1817/ of the site's fork,
//! ~/workspace/18xx-next: tobymao 24e59e1 + rl18xx-next; the reference for
//! this port, docs/RUST_PORT_1817_1871_1846.md "Port log").
//!
//! The data (companies, the volatility companies, corporations, trains,
//! phases, market, tiles, map) is GENERATED from the Ruby constants into
//! `g1817_data.rs` (scripts/g1817_title_data.{rb,py}); this module holds the
//! `GameTitle` registration and the family table. The rules (the selection
//! auction with seed money, the stock round's corporation auctions and
//! sizes, shorts, loans and interest, the operating round, the merger and
//! conversion round, the acquisition round, liquidation, cash crisis and
//! bankruptcy) live in `crate::g1817`: an own step machine and an own share
//! pool, as the 1822 family has, so the shared 1830 / 1867 rounds never run
//! a 1817 game. The title's shared step lists are empty and
//! `BaseGame::process_action_internal` hands every action of a 1817 game to
//! `crate::g1817`.
//!
//! 1817 is a RULES title: it is registered for play and replay
//! (`title::rules_titles`), not in the RL registry (`title::all_titles`), so
//! no RL layout, encoder or vocabulary sees it (docs §0.1: bots later).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use super::g1817_data as data;
use super::{
    BorderDef, CompanyDef, CorporationDef, GameTitle, HexDef, HexType, MarketCell, MarketMovement, MarketZone,
    PhaseDef, TrainDef,
};
use crate::g1817::family::{Family, Variant};
use crate::steps::{FinishedRound, RoundStart, RoundTransition, StepDesc};
use crate::tiles::{parse_tile, TileDef};

pub use data::TITLE;

/// 1817.
pub struct G1817;

impl GameTitle for G1817 {
    fn name(&self) -> &'static str {
        TITLE
    }
    // 1817's rounds are driven by crate::g1817 (a Ruby-faithful step
    // machine), not by the shared step lists — see the module docs.
    fn auction_steps(&self) -> &'static [StepDesc] {
        &[]
    }
    fn stock_steps(&self) -> &'static [StepDesc] {
        &[]
    }
    fn operating_steps(&self) -> &'static [StepDesc] {
        &[]
    }
    /// Never consulted (crate::g1817 sequences its own rounds — game.rb
    /// next_round!: Auction → SR → [OR n → MR n → AR n] × the set → SR);
    /// kept total for the trait.
    fn next_round(&self, finished: FinishedRound, _phase_name: &str, phase_operating_rounds: u8) -> RoundTransition {
        let (increment_turn, start) = match finished {
            FinishedRound::Auction | FinishedRound::Merger { .. } => (false, RoundStart::Stock),
            FinishedRound::Stock => (false, RoundStart::Operating { round_num: 1, total_ors: phase_operating_rounds }),
            FinishedRound::Operating { round_num, total_ors } if round_num < total_ors => {
                (false, RoundStart::Operating { round_num: round_num + 1, total_ors })
            }
            FinishedRound::Operating { .. } => (true, RoundStart::Stock),
        };
        RoundTransition { increment_turn, start }
    }
    fn starting_cash(&self, num_players: u8) -> i32 {
        data::starting_cash(num_players)
    }
    fn cert_limit(&self, num_players: u8) -> u8 {
        data::cert_limit(num_players)
    }
    /// `bank_starting_cash` (0 for BANK_CASH = :unlimited).
    fn bank_cash(&self) -> i32 {
        data::BANK_CASH
    }
    /// The whole catalogue: COMPANIES, then VOLATILITY_COMPANIES. The step
    /// machine's setup keeps Ruby's `game_companies` (the volatility ones
    /// only under the rule, and one city-tile private of four).
    fn companies(&self) -> Vec<CompanyDef> {
        let mut v = data::companies();
        v.extend(data::volatility_companies());
        v
    }
    fn corporations(&self) -> Vec<CorporationDef> {
        data::corporations()
    }
    fn trains(&self) -> Vec<TrainDef> {
        data::trains()
    }
    fn phases(&self) -> Vec<PhaseDef> {
        data::phases()
    }
    fn optional_rules(&self) -> &'static [&'static str] {
        OPTIONAL_RULES
    }
    fn hex_definitions(&self) -> Vec<HexDef> {
        hex_definitions()
    }
    fn hex_label(&self, coord: &str) -> Option<&'static str> {
        let (dsl, _) = hex_dsl(coord)?;
        dsl.split(';').find_map(|p| p.trim().strip_prefix("label="))
    }
    fn preprinted_hex_dsl(&self, coord: &str) -> Option<(&'static str, &'static str)> {
        let (dsl, color) = hex_dsl(coord)?;
        // Plain white hexes are blank (no preprinted tile).
        if dsl.is_empty() {
            return None;
        }
        Some((dsl, color))
    }
    fn tile_counts(&self) -> Vec<(&'static str, u32)> {
        data::TILES.iter().map(|(n, c, _, _, _)| (*n, *c)).collect()
    }
    fn tile_cities(&self, _tile_id: &str) -> Option<Vec<u8>> {
        None
    }
    fn tile_catalog(&self) -> Arc<HashMap<String, TileDef>> {
        tile_catalog()
    }
    /// The shared market view of MARKET (a 1-D row). Only `p` maps to a
    /// shared zone; the liquidation (`l`), acquisition (`a`) and safe-par
    /// (`s`) cells are `Normal` here — crate::g1817 keeps its own market
    /// with Ruby's cell types (`g1817::market`), and the shared
    /// `StockMarket` is never moved for a 1817 game.
    fn market_grid(&self) -> Vec<Vec<Option<MarketCell>>> {
        data::MARKET.iter().map(|row| row.iter().map(|c| market_cell(c)).collect()).collect()
    }
    fn market_movement(&self) -> MarketMovement {
        MarketMovement::OneDimensional
    }
    fn hex_layout(&self) -> super::HexLayout {
        super::HexLayout::Pointy
    }
    /// ALLOW_TRAIN_BUY_FROM_OTHER_PLAYERS (true): replay accepts trains
    /// bought from another player's corporation.
    fn train_buy_from_other_players(&self) -> bool {
        data::ALLOW_TRAIN_BUY_FROM_OTHER_PLAYERS
    }
    /// The generator offers nothing across players by default (the
    /// project's policy, docs §0.1 / §5.4); `policy="rules"` = Ruby's set.
    fn generator_cross_player(&self) -> super::CrossPlayerPolicy {
        super::CrossPlayerPolicy::RESTRICTED
    }
    /// A rules title: no RL bridge (no layout, no encoder; docs §0.1).
    fn alphazero_bridge_ready(&self) -> bool {
        false
    }
    fn rl_layout_kind(&self) -> super::RlLayoutKind {
        super::RlLayoutKind::None
    }
}

/// Parse one Ruby market code (`p` par; `l` liquidation, `a` acquisition and
/// `s` safe par read as Normal — see `market_grid`).
fn market_cell(code: &str) -> Option<MarketCell> {
    if code.is_empty() {
        return None;
    }
    let digits: String = code.chars().take_while(|c| c.is_ascii_digit()).collect();
    let price: i32 = digits.parse().expect("market price");
    let zones = if code[digits.len()..].contains('p') { vec![MarketZone::Par] } else { vec![MarketZone::Normal] };
    Some(MarketCell { price, zones })
}

pub fn tile_catalog() -> Arc<HashMap<String, TileDef>> {
    static CATALOG: OnceLock<Arc<HashMap<String, TileDef>>> = OnceLock::new();
    CATALOG
        .get_or_init(|| {
            Arc::new(
                data::TILES
                    .iter()
                    .map(|(id, _, color, dsl, _)| (id.to_string(), parse_tile(id, dsl, super::g1822::color_of(color))))
                    .collect(),
            )
        })
        .clone()
}

/// The tile DSL for a catalog id: (DSL, color).
pub fn tile_dsl(id: &str) -> Option<(&'static str, &'static str)> {
    data::TILES.iter().find(|(t, _, _, _, _)| *t == id).map(|(_, _, color, dsl, _)| (*dsl, *color))
}

/// The preprinted hex DSL for a coordinate: (DSL, color). The first row of
/// `HEX_DSL` with that coordinate (Ruby's HEXES is a hash per color, so a
/// coordinate is listed once).
pub fn hex_dsl(coord: &str) -> Option<(&'static str, &'static str)> {
    static IDX: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    let idx = IDX.get_or_init(|| {
        let mut m = HashMap::new();
        for (i, (c, _, _)) in data::HEX_DSL.iter().enumerate() {
            m.entry(*c).or_insert(i);
        }
        m
    });
    idx.get(coord).map(|&i| (data::HEX_DSL[i].1, data::HEX_DSL[i].2))
}

fn parsed_borders() -> &'static HashMap<&'static str, Vec<BorderDef>> {
    static BORDERS: OnceLock<HashMap<&'static str, Vec<BorderDef>>> = OnceLock::new();
    BORDERS.get_or_init(|| {
        let mut out = HashMap::new();
        for (coord, dsl, _) in data::HEX_DSL {
            let mut v = Vec::new();
            for part in dsl.split(';') {
                let Some(attrs) = part.trim().strip_prefix("border=") else { continue };
                let mut edge = 0u8;
                let mut cost = None;
                let mut kind = "";
                for kv in attrs.split(',') {
                    let (k, val) = kv.split_once(':').unwrap_or((kv, ""));
                    match k {
                        "edge" => edge = val.parse().unwrap(),
                        "cost" => cost = Some(val.parse().unwrap()),
                        "type" => kind = val,
                        _ => {}
                    }
                }
                v.push(BorderDef { edge, cost, impassable: kind == "impassable" });
            }
            out.insert(*coord, v);
        }
        out
    })
}

pub fn hex_definitions() -> Vec<HexDef> {
    let borders = parsed_borders();
    data::HEX_DSL
        .iter()
        .map(|(coord, dsl, color)| {
            let hex_type = if *color == "red" && dsl.starts_with("offboard") {
                HexType::Offboard { yellow_revenue: 0, brown_revenue: 0 }
            } else if dsl.contains("city=") {
                HexType::City { revenue: 0, slots: 1 }
            } else if dsl.contains("town=") {
                HexType::Town { revenue: 0 }
            } else if dsl.contains("path=") {
                HexType::Path
            } else {
                HexType::Blank
            };
            HexDef {
                coord,
                hex_type,
                terrain_cost: 0,
                borders: borders.get(coord).map(|v| -> &'static [BorderDef] { v.as_slice() }).unwrap_or(&[]),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The family table (Ruby G1817::Game's `self.class::` constants)
// ---------------------------------------------------------------------------

/// The optional rules the engine plays: Ruby meta's OPTIONAL_RULES (`data::OPTIONAL_RULES`) and the engine's own,
/// which Ruby doesn't have (Caleb's decision, 2026-12-01): `capped_private_bids`, the printed rule 4.2 as an option
/// (no bid for a private above its face value; Ruby's no cap, the 18xx.games way, is the default).
pub const OPTIONAL_RULES: &[&str] = &["short_squeeze", "five_shorts", "modern_trains", "volatility", "capped_private_bids"];

pub static FAMILY: Family = Family {
    variant: Variant::G1817,
    title: TITLE,
    player_range: (data::MIN_PLAYERS, data::MAX_PLAYERS),
    cert_limit: data::cert_limit,
    starting_cash: data::starting_cash,
    bank_unlimited: data::BANK_UNLIMITED,
    bank_cash: data::BANK_CASH,
    optional_rules: OPTIONAL_RULES,

    seed_money: data::SEED_MONEY,
    min_bid_increment: data::MIN_BID_INCREMENT,
    must_bid_increment_multiple: data::MUST_BID_INCREMENT_MULTIPLE,

    min_loan: data::MIN_LOAN,
    max_loan: data::MAX_LOAN,
    loans_per_increment: data::LOANS_PER_INCREMENT,
    loan_interest_increments: data::LOAN_INTEREST_INCREMENTS,
    // init_loans: `@loan_value = 100`
    loan_value: 100,

    companies: data::companies,
    volatility_companies: data::volatility_companies,
    company_abilities: data::COMPANY_ABILITIES,
    mine_companies: data::MINE_COMPANIES,
    ranch_companies: data::RANCH_COMPANIES,
    volatility_city_tile_companies: data::VOLATILITY_CITY_TILE_COMPANIES,
    // setup_preround: `@companies.find { |c| c.id == 'PSM' }`
    pittsburgh_private: "PSM",
    train_station_private: data::TRAIN_STATION_PRIVATE_NAME,
    ranch_hexes: data::RANCH_HEXES,

    corporation_sizes: data::CORPORATION_SIZES,
    phase_corporation_sizes: data::PHASE_CORPORATION_SIZES,
    // tokens_needed: `{ 2 => 1, 5 => 2, 10 => 4 }`
    tokens_by_size: &[(2, 1), (5, 2), (10, 4)],
    // round/merger.rb token_cost / step/buy_sell_par_shares.rb: $50 a token
    token_cost: 50,
    limit_tokens_after_merger: data::LIMIT_TOKENS_AFTER_MERGER as u32,
    market_share_limit: data::MARKET_SHARE_LIMIT,

    market: data::MARKET,
    trains: data::trains,
    phases: data::phases,
    hex_dsl_all: data::HEX_DSL,
    tiles: data::TILES,
    hex_index: data::hex_index,
    location_names: data::LOCATION_NAMES,
    tile_lays: data::TILE_LAYS,

    game_end_check: data::GAME_END_CHECK,
};
