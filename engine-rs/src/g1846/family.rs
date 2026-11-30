//! Per-title constants of the 1846 family: Ruby's `self.class::X` class
//! constants and the data the step machine reads directly. G1846 is the
//! family's host the way G1822 and G1817 host theirs: 18 Los Angeles and
//! 18 Los Angeles 1 subclass `G1846::Game` (18MO and 1833NE borrow its
//! steps), and a `self.class::` constant a subclass overrides applies inside
//! the inherited code. The [`Family`] table is that lookup; [`Variant`] is
//! what a behaviour branch tests when a subclass overrides a METHOD.
//!
//! Only base 1846 is built (Caleb, 2026-11-29: no "1846 2p Variant", no
//! `two_player` rule), so `Variant` has one value and no branch tests it
//! yet; a later family member is a new title module with its own data and
//! table, plus `Variant` arms where its Ruby class overrides a method.

use crate::title::{CompanyDef, PhaseDef, TrainDef};

use super::abilities::AbilityDef;

/// The family's titles whose Ruby subclass overrides methods (behaviour
/// branches test this; constants never do).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    G1846,
}

pub struct Family {
    pub variant: Variant,
    pub title: &'static str,
    /// meta.rb PLAYER_RANGE (the constructor rejects other counts).
    pub player_range: (u8, u8),
    /// BANK_CASH by player count.
    pub bank_cash: fn(u8) -> i32,
    pub starting_cash: fn(u8) -> i32,
    /// CERT_LIMIT by player count: (corporations in play, limit), Ruby's
    /// hash order.
    pub cert_limits: fn(u8) -> &'static [(u8, u8)],
    pub optional_rules: &'static [&'static str],
    /// meta.rb MUTEX_RULES (`check_options` refuses a game with both).
    pub mutex_rules: &'static [&'static [&'static str]],
    /// meta.rb GAME_VARIANTS syms: separate titles, refused as optional
    /// rules (the 2p variant is out of scope).
    pub game_variants: &'static [&'static str],

    // -- companies, corporations, minors ----------------------------------
    pub companies: fn() -> Vec<CompanyDef>,
    /// The Pass cards (`Pass (1)` .. `Pass (5)`); a game keeps one per
    /// player (`num_pass_companies`).
    pub pass_cards: fn() -> Vec<CompanyDef>,
    pub company_abilities: &'static [(&'static str, &'static [AbilityDef])],
    pub corporation_abilities: &'static [(&'static str, &'static [AbilityDef])],
    /// MINORS (syms, Ruby order).
    pub minors: &'static [&'static str],
    /// The 2nd edition companies `first_ed` leaves out (init_companies).
    pub second_ed_companies: &'static [&'static str],
    /// The names `second_ed_co` keeps out of every removal group.
    pub second_ed_co_kept: &'static [&'static str],
    /// ORANGE_GROUP / BLUE_GROUP (company names), GREEN_GROUP (corporation
    /// syms = Ruby `Corporation#name`).
    pub orange_group: &'static [&'static str],
    pub blue_group: &'static [&'static str],
    pub green_group: &'static [&'static str],
    /// ABILITY_ICONS: (entity id, icon name).
    pub ability_icons: &'static [(&'static str, &'static str)],
    pub boomtown_hexes: &'static [&'static str],
    pub little_miami_hexes: &'static [&'static str],
    pub lsl_hexes: &'static [&'static str],
    pub meat_hexes: &'static [&'static str],
    pub steamboat_hexes: &'static [&'static str],
    /// TILE_COST (every lay costs at least this).
    pub tile_cost: i32,

    // -- shares -------------------------------------------------------------------
    /// MARKET_SHARE_LIMIT (the pool's cap per corporation, percent).
    pub market_share_limit: i32,
    /// `Corporation#max_ownership_percent` (`corporation_opts`: 70 in the 2p
    /// variant, else the default 60).
    pub max_ownership_percent: i32,
    /// The corporations' `float_percent` (entities.rb: 20 each).
    pub float_percent: i32,

    // -- market, trains, phases, map ------------------------------------------
    pub market: &'static [&'static [&'static str]],
    pub trains: fn() -> Vec<TrainDef>,
    /// TRAINS' variants: (train, variant, price, pay, visit).
    pub train_variants: &'static [(&'static str, &'static str, i32, u32, u32)],
    /// G1846#num_trains (by train name and player count).
    pub num_trains: fn(&str, u8) -> u32,
    pub phases: fn() -> Vec<PhaseDef>,
    /// map.rb HEXES (coord, DSL, color) in Ruby order, and TILES (name,
    /// count, color, DSL, hidden).
    pub hex_dsl_all: &'static [(&'static str, &'static str, &'static str)],
    pub tiles: &'static [(&'static str, u32, &'static str, &'static str, bool)],
    pub hex_index: fn(&str) -> u8,
    pub location_names: &'static [(&'static str, &'static str)],
    /// TILE_LAYS: (lay, upgrade, cost, cannot_reuse_same_hex).
    pub tile_lays: &'static [(bool, &'static str, i32, bool)],
    pub impassable_hex_colors: &'static [&'static str],

    // -- game end -------------------------------------------------------------
    /// GAME_END_CHECK: (reason, timing). Base 1846 drops `final_train`
    /// (`game_end_check_values`: 2p only).
    pub game_end_check: &'static [(&'static str, &'static str)],
}

impl Family {
    /// The abilities of company `sym`.
    pub fn company_abilities_of(&self, sym: &str) -> &'static [AbilityDef] {
        super::abilities::abilities_of(self.company_abilities, sym)
    }

    /// The abilities of corporation `sym`.
    pub fn corporation_abilities_of(&self, sym: &str) -> &'static [AbilityDef] {
        super::abilities::abilities_of(self.corporation_abilities, sym)
    }

    /// ABILITY_ICONS[id] (None for an entity without an icon: MC, O&I, TBC).
    pub fn ability_icon(&self, id: &str) -> Option<&'static str> {
        self.ability_icons.iter().find(|(e, _)| *e == id).map(|(_, i)| *i)
    }

    /// Base#init_cert_limit for a CERT_LIMIT hash: the limit of the smallest
    /// key not below the corporations in play, else the hash's first value.
    pub fn cert_limit(&self, players: u8, corporations: usize) -> u8 {
        let table = (self.cert_limits)(players);
        table
            .iter()
            .filter(|(k, _)| (*k as usize) >= corporations)
            .min_by_key(|(k, _)| *k)
            .or_else(|| table.first())
            .map_or(0, |(_, l)| *l)
    }

    /// The (pay, visit) of an N/M train variant, None for a plain train.
    pub fn variant_distance(&self, variant: &str) -> Option<(u32, u32)> {
        self.train_variants.iter().find(|(_, v, _, _, _)| *v == variant).map(|(_, _, _, p, m)| (*p, *m))
    }

    /// The variants of a train (name, price): the train itself first, then
    /// TRAINS' `variants:` (Ruby `Train#variants`).
    pub fn variants_of(&self, train: &str) -> Vec<(&'static str, i32)> {
        let mut v = Vec::new();
        if let Some(td) = (self.trains)().into_iter().find(|t| t.name == train) {
            v.push((td.name, td.price));
        }
        for (t, name, price, _, _) in self.train_variants {
            if *t == train {
                v.push((*name, *price));
            }
        }
        v
    }
}

/// The family table of a title name, `Some` exactly for the 1846-family
/// titles this build registers. The constructor and every 1846 branch in
/// shared code key off this (through `BaseGame::g1846`), so the other
/// titles never take them.
pub fn family_of(title: &str) -> Option<&'static Family> {
    match title {
        crate::title::g1846::TITLE => Some(&crate::title::g1846::FAMILY),
        _ => None,
    }
}

/// The constructor's checks for a 1846-family game (`new_titled`): Ruby's
/// PLAYER_RANGE, and meta.rb `check_options` / MUTEX_RULES (a game with both
/// `first_ed` and `second_ed_co` is refused: "Cannot guarantee 2nd Edition
/// companies if using 1st Edition"). The optional rules themselves are
/// already checked against OPTIONAL_RULES, which leaves the 2p variant's
/// `two_player` out.
pub fn check_construction(f: &Family, players: usize, rules: &[String]) -> Result<(), String> {
    let n = players as u8;
    if players > u8::MAX as usize || !(f.player_range.0..=f.player_range.1).contains(&n) {
        return Err(format!("{}: unsupported player count {players}", f.title));
    }
    for group in f.mutex_rules {
        let on: Vec<&str> = group.iter().copied().filter(|r| rules.iter().any(|x| x == r)).collect();
        if on.len() > 1 {
            return Err(format!(
                "{}: optional rules {on:?} are mutually exclusive (Cannot guarantee 2nd Edition companies if using \
                 1st Edition)",
                f.title
            ));
        }
    }
    if let Some(v) = rules.iter().find(|r| f.game_variants.contains(&r.as_str())) {
        return Err(format!("{}: the {v} variant is not supported", f.title));
    }
    Ok(())
}
