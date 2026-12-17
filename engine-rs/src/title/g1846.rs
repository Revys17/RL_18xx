//! **1846** "The Race for the Midwest", Ruby `G1846::Game`
//! (lib/engine/game/g_1846/ of the site's fork, ~/workspace/18xx-next:
//! tobymao 24e59e1 + rl18xx-next; the reference for this port,
//! docs/RUST_PORT_1817_1871_1846.md "Port log (1846)").
//!
//! The data (companies, the Pass cards, corporations, minors, trains with
//! their N/M variants, phases, market, tiles, map) is GENERATED from the Ruby
//! constants into `g1846_data.rs` (scripts/g1846_title_data.{rb,py}); this
//! module holds the `GameTitle` registration and the family table. The rules
//! (the blind draft with its Pass cards, the random removals, the minors,
//! the stock round, the operating round with track-and-token, issue and
//! redeem, receivership, the company's bankruptcy) live in `crate::g1846`:
//! an own step machine and an own share pool, as the 1822 and 1817
//! families have, so the shared 1830 / 1867 rounds never run a 1846 game.
//! The title's shared step lists are empty and
//! `BaseGame::process_action_internal` hands every action of a 1846 game to
//! `crate::g1846`.
//!
//! Base 1846 only (Caleb, 2026-11-29): the "1846 2p Variant" title and the
//! `two_player` optional rule are refused; `first_ed` and `second_ed_co`
//! (mutually exclusive, as Ruby's MUTEX_RULES) are supported; 3-5 players.
//!
//! 1846 is in the RL registry (`title::all_titles`) with the generator
//! layout `1846-v1` (`crate::rl::g1846`, docs/rl_descriptors.md "1846"); its
//! token encoder is not there yet (`rl_token_encoder_ready` false), and the
//! legacy flat encoder never will be. The site's trimmed wasm package keeps
//! it a rules title (`title::rules_titles`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use super::g1846_data as data;
use super::{
    BorderDef, CompanyDef, CorporationDef, GameTitle, HexDef, HexType, MarketCell, MarketMovement, MarketZone,
    PhaseDef, TrainDef,
};
use crate::g1846::family::{Family, Variant};
use crate::steps::{FinishedRound, RoundStart, RoundTransition, StepDesc};
use crate::tiles::{parse_tile, TileDef};

pub use data::TITLE;

/// 1846.
pub struct G1846;

impl GameTitle for G1846 {
    fn name(&self) -> &'static str {
        TITLE
    }
    // 1846's rounds are driven by crate::g1846 (a Ruby-faithful step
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
    /// Never consulted (crate::g1846 sequences its own rounds — Game::Base
    /// next_round!: Draft → SR → OR × the set → SR); kept total for the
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
    /// The limit with every corporation in play (the first CERT_LIMIT
    /// entry); the step machine's setup sets Ruby's `init_cert_limit` once
    /// the removals are made.
    fn cert_limit(&self, num_players: u8) -> u8 {
        data::cert_limits(num_players).first().map_or(0, |(_, l)| *l)
    }
    /// The 5-player bank; the step machine's setup sets the bank of the
    /// game's player count (BANK_CASH is keyed by players).
    fn bank_cash(&self) -> i32 {
        data::bank_cash(data::MAX_PLAYERS)
    }
    /// The whole catalogue: COMPANIES, then the Pass cards (one per player
    /// up to five). The step machine's setup keeps Ruby's `@companies`
    /// (`first_ed` drops Boomtown and Little Miami; as many Pass cards as
    /// players).
    fn companies(&self) -> Vec<CompanyDef> {
        let mut v = data::companies();
        v.extend(data::pass_cards());
        v
    }
    /// CORPORATIONS, then the MINORS (MS, BIG4) as single-certificate
    /// minors.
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
    /// The shared market view of MARKET (one row). Only `p` maps to a shared
    /// zone; the `c` (close) cell is `Normal` here — crate::g1846 keeps its
    /// own market with Ruby's cell types (`g1846::market`), and the shared
    /// `StockMarket` is never moved for a 1846 game.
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
    /// No legacy flat encoder (the 1830-shaped slot layout and encoder).
    fn alphazero_bridge_ready(&self) -> bool {
        false
    }
    /// The RL layout `1846-v1` (`crate::rl::g1846`): a registry layout over
    /// the generator's moves (`g1846/legal.rs`, `legal_or.rs`).
    fn rl_layout_kind(&self) -> super::RlLayoutKind {
        super::RlLayoutKind::Generator
    }
    /// The token encoder comes with the next step (its spec, vocabularies
    /// and the draft's hidden picks).
    fn rl_token_encoder_ready(&self) -> bool {
        false
    }
    /// The trains and, after each, its N/M variants (TRAIN_VARIANTS): 2, 4,
    /// 3/5, 5, 4/6, 6, 7/8. A train bought as a variant is that type (its
    /// `name`), so the descriptors and the encoder name it as one.
    fn rl_train_types(&self) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        for t in data::trains() {
            if !out.contains(&t.name) {
                out.push(t.name);
            }
            for (base, variant, _, _, _) in data::TRAIN_VARIANTS {
                if *base == t.name && !out.contains(variant) {
                    out.push(variant);
                }
            }
        }
        out
    }
}

/// Parse one Ruby market code (`p` par; `c` close reads as Normal — see
/// `market_grid`).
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

/// G1846#num_trains: '2' players + 4, '4' players + 1, '5' players, '6' 9
/// (the 2p variant's counts are not built: base 1846 only).
fn num_trains(name: &str, players: u8) -> u32 {
    let n = players as u32;
    match name {
        "2" => n + 4,
        "4" => n + 1,
        "5" => n,
        "6" => 9,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// The family table (Ruby G1846::Game's `self.class::` constants)
// ---------------------------------------------------------------------------

/// The optional rules the engine plays: Ruby meta's OPTIONAL_RULES (`data::OPTIONAL_RULES`) and the engine's own,
/// which Ruby doesn't have (Caleb's decision, 2026-12-01): `issue_until_dividends`, Ruby's issue / redeem timing as an
/// option (the printed rule 6.2 is the default).
pub const OPTIONAL_RULES: &[&str] = &["first_ed", "second_ed_co", "issue_until_dividends"];

pub static FAMILY: Family = Family {
    variant: Variant::G1846,
    title: TITLE,
    player_range: (data::MIN_PLAYERS, data::MAX_PLAYERS),
    bank_cash: data::bank_cash,
    starting_cash: data::starting_cash,
    cert_limits: data::cert_limits,
    optional_rules: OPTIONAL_RULES,
    mutex_rules: data::MUTEX_RULES,
    game_variants: data::GAME_VARIANTS,

    companies: data::companies,
    pass_cards: data::pass_cards,
    company_abilities: data::COMPANY_ABILITIES,
    corporation_abilities: data::CORPORATION_ABILITIES,
    minors: data::MINORS,
    // init_companies under `first_ed`: `companies.partition { |c| %w[BT LM].include?(c.id) }`
    second_ed_companies: &["BT", "LM"],
    // remove_from_group! under `second_ed_co`: `removals_group -= ['Boomtown', 'Little Miami', 'C&O']`
    second_ed_co_kept: &["Boomtown", "Little Miami", "C&O"],
    orange_group: data::ORANGE_GROUP,
    blue_group: data::BLUE_GROUP,
    green_group: data::GREEN_GROUP,
    ability_icons: data::ABILITY_ICONS,
    boomtown_hexes: data::BOOMTOWN_HEXES,
    little_miami_hexes: data::LITTLE_MIAMI_HEXES,
    lsl_hexes: data::LSL_HEXES,
    meat_hexes: data::MEAT_HEXES,
    steamboat_hexes: data::STEAMBOAT_HEXES,
    tile_cost: data::TILE_COST,

    // Game::Base MARKET_SHARE_LIMIT (G1846 keeps the default)
    market_share_limit: 50,
    // Corporation's default (G1846#corporation_opts sets 70 for the 2p variant only)
    max_ownership_percent: 60,
    // CORPORATIONS' `float_percent: 20`
    float_percent: 20,

    market: data::MARKET,
    trains: data::trains,
    train_variants: data::TRAIN_VARIANTS,
    num_trains,
    phases: data::phases,
    hex_dsl_all: data::HEX_DSL,
    tiles: data::TILES,
    hex_index: data::hex_index,
    location_names: data::LOCATION_NAMES,
    tile_lays: data::TILE_LAYS,
    impassable_hex_colors: data::IMPASSABLE_HEX_COLORS,

    game_end_check: data::GAME_END_CHECK,
};
