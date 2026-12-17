//! **1871** "The Old Prince 1871", Ruby `G1871::Game`
//! (lib/engine/game/g_1871/ of tobymao/18xx master — the reference for this
//! port, Caleb 2026-11-30: the newest upstream, not the site's fork;
//! docs/RUST_PORT_1817_1871_1846.md "13. Port log (1871)").
//!
//! The data (companies, corporations with the PEIR and the six branches,
//! trains with the H and + distances, phases, the 2-D market, tiles with the
//! custom PEI tiles, the map) is GENERATED from the Ruby constants into
//! `g1871_data.rs` (scripts/g1871_title_data.{rb,py}); this module holds the
//! `GameTitle` registration. The rules (the pile-and-offer auction, the Union
//! Bank, the PEIR, tranches, the split, the exchanges, the Hunslet) live in
//! `crate::g1871`: an own step machine, share pool and market, as the 1822,
//! 1817 and 1846 families have, so the shared 1830 / 1867 rounds never run a
//! 1871 game. The title's shared step lists are empty and
//! `BaseGame::process_action_internal` hands every action of a 1871 game to
//! `crate::g1871`.
//!
//! 3-4 players (Ruby's PLAYER_RANGE). Ruby has no optional rules for 1871;
//! the engine's optional rules are the printed rules' differences from the
//! code (`crate::g1871::rules`: `pdf_<x>` / `code_<x>`).
//!
//! 1871 is in the RL registry (`title::all_titles`) with the generator
//! layout `1871-v1` (`crate::rl::g1871`, docs/rl_descriptors.md "1871"); its
//! token encoder is not there yet (`rl_token_encoder_ready` false), and the
//! legacy flat encoder never will be. The site's trimmed wasm package keeps
//! it a rules title (`title::rules_titles`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use super::g1871_data as data;
use super::{
    BorderDef, CompanyDef, CorporationDef, GameTitle, HexDef, HexType, MarketCell, MarketMovement, MarketZone,
    PhaseDef, TrainDef,
};
use crate::steps::{FinishedRound, RoundStart, RoundTransition, StepDesc};
use crate::tiles::{parse_tile, TileDef};

pub use data::TITLE;

/// 1871.
pub struct G1871;

impl GameTitle for G1871 {
    fn name(&self) -> &'static str {
        TITLE
    }
    // 1871's rounds are driven by crate::g1871 (a Ruby-faithful step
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
    /// Never consulted (crate::g1871 sequences its own rounds — Game::Base
    /// next_round!: Auction → SR → OR × the set → SR); kept total for the
    /// trait.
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
    /// BANK_CASH :unlimited: the bank starts at 0 and is never broken
    /// (crate::g1871's setup pays the starting cash from it).
    fn bank_cash(&self) -> i32 {
        0
    }
    /// COMPANIES (the Ice Boats included: the step machine's setup keeps
    /// Ruby's `@companies`, without them at 3 players, and appends the P
    /// companies `setup_preround` creates).
    fn companies(&self) -> Vec<CompanyDef> {
        data::companies()
    }
    /// CORPORATIONS: the seven town companies, the PEIR, the six branches.
    fn corporations(&self) -> Vec<CorporationDef> {
        data::corporations()
    }
    fn trains(&self) -> Vec<TrainDef> {
        data::trains()
    }
    fn phases(&self) -> Vec<PhaseDef> {
        data::phases()
    }
    /// The printed rules' differences from the code (`pdf_<x>` / `code_<x>`,
    /// crate::g1871::rules); Ruby itself has none for 1871.
    fn optional_rules(&self) -> &'static [&'static str] {
        crate::g1871::rules::accepted_rule_names_static()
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
    /// The shared market view of MARKET (seven rows). The par types map to
    /// the shared Par zone, the rest to Normal — crate::g1871 keeps its own
    /// market with Ruby's cell types (`g1871::market`), and the shared
    /// `StockMarket` is never moved for a 1871 game.
    fn market_grid(&self) -> Vec<Vec<Option<MarketCell>>> {
        data::MARKET.iter().map(|row| row.iter().map(|c| market_cell(c)).collect()).collect()
    }
    fn market_movement(&self) -> MarketMovement {
        MarketMovement::TwoDimensional
    }
    fn hex_layout(&self) -> super::HexLayout {
        super::HexLayout::Flat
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
    /// No legacy flat encoder (the 1830-shaped slot layout and encoder).
    fn alphazero_bridge_ready(&self) -> bool {
        false
    }
    /// The RL layout `1871-v1` (`crate::rl::g1871`): a registry layout over
    /// the generator's moves (`g1871/legal.rs`, `legal_or.rs`).
    fn rl_layout_kind(&self) -> super::RlLayoutKind {
        super::RlLayoutKind::Generator
    }
    /// The token encoder comes with the next step (its spec, vocabularies,
    /// the Union Bank as a holder).
    fn rl_token_encoder_ready(&self) -> bool {
        false
    }
    /// COMPANIES, then the PEIR companies P1-P7 `setup_preround` creates (one
    /// for each town company but the Mainline and the Shortline: five a
    /// game, $80, no revenue, `no_buy`; auctioned with the privates, each
    /// carrying its PEIR share), by the town's number.
    fn rl_companies(&self) -> Vec<CompanyDef> {
        let mut v = data::companies();
        for (sym, name) in PEIR_COMPANIES {
            v.push(CompanyDef {
                sym,
                name,
                value: 80,
                revenue: 0,
                abilities: &[],
                discount: 0,
                auctionable: true,
            });
        }
        v
    }
}

/// The PEIR companies `setup_preround` may create ("P<number>", named "PEIR -
/// <the town company's name>"), by the town's number (`data::NUMBERS`).
pub const PEIR_COMPANIES: [(&str, &str); 7] = [
    ("P1", "PEIR - Souris - 1"),
    ("P2", "PEIR - Alberton - 2"),
    ("P3", "PEIR - Mount Stewart - 3"),
    ("P4", "PEIR - Murray River - 4"),
    ("P5", "PEIR - Summerside - 5"),
    ("P6", "PEIR - Georgetown - 6"),
    ("P7", "PEIR - Charlottetown - 7"),
];

/// Parse one Ruby market code (the par types `p`, `x`, `z`, `w` read as Par;
/// `B`, the 400 cell, as Normal — see `market_grid`).
fn market_cell(code: &str) -> Option<MarketCell> {
    if code.is_empty() {
        return None;
    }
    let digits: String = code.chars().take_while(|c| c.is_ascii_digit()).collect();
    let price: i32 = digits.parse().expect("market price");
    let zones = if code[digits.len()..].chars().any(|c| matches!(c, 'p' | 'x' | 'z' | 'w')) {
        vec![MarketZone::Par]
    } else {
        vec![MarketZone::Normal]
    };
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
                    match k.trim() {
                        "edge" => edge = val.trim().parse().unwrap(),
                        "cost" => cost = Some(val.trim().parse().unwrap()),
                        "type" => kind = val.trim(),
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
