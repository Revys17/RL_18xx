//! Per-title constants of the 1817 family: Ruby's `self.class::X` class
//! constants and the data the step machine reads directly. G1817 is the
//! family's host the way G1822 is the 1822 family's: 1817NA, 1817WO, 18DE
//! (`g_1817_de`) and 18USA, 1877, 18 Hiawatha, 18FR subclass `G1817::Game`,
//! and a `self.class::` constant a subclass overrides applies inside the
//! inherited code. The [`Family`] table is that lookup; [`Variant`] is what
//! a behaviour branch tests when a subclass overrides a METHOD.
//!
//! Only base 1817 is built (docs/RUST_PORT_1817_1871_1846.md §0.1: NA, WO
//! and 18DE are out of scope, 18USA later), so `Variant` has one value and
//! no branch tests it yet; a variant is a new title module with its own
//! data and table, plus `Variant` arms where its Ruby class overrides a
//! method.

use crate::title::{CompanyDef, PhaseDef, TrainDef};

use super::abilities::AbilityDef;

/// The family's titles whose Ruby subclass overrides methods (behaviour
/// branches test this; constants never do).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    G1817,
}

pub struct Family {
    pub variant: Variant,
    pub title: &'static str,
    /// meta.rb PLAYER_RANGE (the constructor rejects other counts).
    pub player_range: (u8, u8),
    pub cert_limit: fn(u8) -> u8,
    pub starting_cash: fn(u8) -> i32,
    /// BANK_CASH = :unlimited (the bank starts at 0 and goes negative).
    pub bank_unlimited: bool,
    pub bank_cash: i32,
    pub optional_rules: &'static [&'static str],

    // -- the initial auction (SelectionAuction) ------------------------------
    /// SEED_MONEY (nil under `volatility`).
    pub seed_money: i32,
    pub min_bid_increment: i32,
    pub must_bid_increment_multiple: bool,

    // -- loans and interest (InterestOnLoans, game.rb) ---------------------------
    pub min_loan: i32,
    pub max_loan: i32,
    pub loans_per_increment: i32,
    pub loan_interest_increments: i32,
    /// `@loan_value` (init_loans).
    pub loan_value: i32,

    // -- companies --------------------------------------------------------------
    pub companies: fn() -> Vec<CompanyDef>,
    /// VOLATILITY_COMPANIES (added by the `volatility` optional rule).
    pub volatility_companies: fn() -> Vec<CompanyDef>,
    pub company_abilities: &'static [(&'static str, &'static [AbilityDef])],
    pub mine_companies: &'static [&'static str],
    pub ranch_companies: &'static [&'static str],
    pub volatility_city_tile_companies: &'static [&'static str],
    /// The non-volatility `@pittsburgh_private` (setup_preround: PSM).
    pub pittsburgh_private: &'static str,
    /// TRAIN_STATION_PRIVATE_NAME.
    pub train_station_private: &'static str,
    pub ranch_hexes: &'static [&'static str],

    // -- corporations and shares -------------------------------------------------
    /// CORPORATION_SIZES: (total shares, size name).
    pub corporation_sizes: &'static [(u32, &'static str)],
    /// PHASES `corporation_sizes` by phase name.
    pub phase_corporation_sizes: &'static [(&'static str, &'static [u32])],
    /// `tokens_needed`'s table: tokens a corporation of N shares holds.
    pub tokens_by_size: &'static [(u32, u32)],
    /// The price of each token bought at sizing / conversion.
    pub token_cost: i32,
    /// LIMIT_TOKENS_AFTER_MERGER.
    pub limit_tokens_after_merger: u32,
    /// MARKET_SHARE_LIMIT (1000: notionally unlimited).
    pub market_share_limit: i32,

    // -- market, trains, phases, map ------------------------------------------
    pub market: &'static [&'static [&'static str]],
    pub trains: fn() -> Vec<TrainDef>,
    pub phases: fn() -> Vec<PhaseDef>,
    /// map.rb HEXES (coord, DSL, color) in Ruby order, and TILES (name,
    /// count, color, DSL, hidden).
    pub hex_dsl_all: &'static [(&'static str, &'static str, &'static str)],
    pub tiles: &'static [(&'static str, u32, &'static str, &'static str, bool)],
    pub hex_index: fn(&str) -> u8,
    pub location_names: &'static [(&'static str, &'static str)],
    /// TILE_LAYS: (lay, upgrade, cost, cannot_reuse_same_hex).
    pub tile_lays: &'static [(bool, &'static str, i32, bool)],

    // -- game end -------------------------------------------------------------
    /// GAME_END_CHECK: (reason, timing).
    pub game_end_check: &'static [(&'static str, &'static str)],
}

impl Family {
    /// `x == self.class::CONST` for a possibly-nil constant ("" = nil).
    #[inline]
    pub fn is(c: &str, x: &str) -> bool {
        !c.is_empty() && c == x
    }

    /// The abilities of company `sym`.
    pub fn abilities(&self, sym: &str) -> &'static [AbilityDef] {
        super::abilities::abilities_of(self.company_abilities, sym)
    }

    /// The corporation sizes the phase allows (`@phase.status`'s
    /// `corporation_sizes`).
    pub fn sizes_in_phase(&self, phase: &str) -> &'static [u32] {
        self.phase_corporation_sizes.iter().find(|(p, _)| *p == phase).map(|(_, s)| *s).unwrap_or(&[])
    }

    /// The tokens a corporation of `total_shares` must hold
    /// (`tokens_needed`'s `{ 2 => 1, 5 => 2, 10 => 4 }`).
    pub fn tokens_for_size(&self, total_shares: u32) -> u32 {
        self.tokens_by_size.iter().find(|(s, _)| *s == total_shares).map(|(_, t)| *t).unwrap_or(0)
    }
}

/// The family table of a title name, `Some` exactly for the 1817-family
/// titles this build registers. The constructor and every 1817 branch in
/// shared code key off this (through `BaseGame::g1817`), so the other
/// titles never take them.
pub fn family_of(title: &str) -> Option<&'static Family> {
    match title {
        crate::title::g1817::TITLE => Some(&crate::title::g1817::FAMILY),
        _ => None,
    }
}
