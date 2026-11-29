//! The 1817 family's company abilities as data: one [`AbilityDef`] per Ruby
//! `abilities:` hash (entities.rb), generated into `title::g1817_data`
//! (`COMPANY_ABILITIES`). The shared `title::AbilityDef` enum is closed and
//! 1830-shaped, so the family keeps its own table (the shared
//! `CompanyDef::abilities` of a 1817 company is empty); the step machine
//! reads it through [`abilities_of`].
//!
//! A field Ruby leaves out is its empty value here (`""`, `&[]`, `None`,
//! `0`, `false`), so a generated literal names only what the Ruby hash has.

/// One Ruby ability hash (`Engine::Ability::*` constructor arguments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbilityDef {
    /// `type:` (tile_lay, tile_income, tile_discount, assign_hexes,
    /// additional_token, revenue_change, train_scrapper).
    pub kind: &'static str,
    pub hexes: &'static [&'static str],
    pub tiles: &'static [&'static str],
    /// `when:` ("" = Ruby's default).
    pub when: &'static str,
    /// `owner_type:` ("" = any).
    pub owner_type: &'static str,
    /// `count:` (None = unlimited).
    pub count: Option<u32>,
    pub discount: i32,
    pub terrain: &'static str,
    /// tile_income's `income:`.
    pub income: i32,
    /// revenue_change's `revenue:`.
    pub revenue: i32,
    /// tile_lay's `free:` (None = not given).
    pub free: Option<bool>,
    pub consume_tile_lay: bool,
    pub closed_when_used_up: bool,
    /// tile_lay's `special:` (None = not given).
    pub special: Option<bool>,
    pub owner_only: bool,
    /// train_scrapper's `scrap_values:` (train name, value).
    pub scrap_values: &'static [(&'static str, i32)],
}

impl AbilityDef {
    pub const EMPTY: AbilityDef = AbilityDef {
        kind: "",
        hexes: &[],
        tiles: &[],
        when: "",
        owner_type: "",
        count: None,
        discount: 0,
        terrain: "",
        income: 0,
        revenue: 0,
        free: None,
        consume_tile_lay: false,
        closed_when_used_up: false,
        special: None,
        owner_only: false,
        scrap_values: &[],
    };
}

/// The abilities of company `sym` in a family table (empty for unknown).
pub fn abilities_of(table: &'static [(&'static str, &'static [AbilityDef])], sym: &str) -> &'static [AbilityDef] {
    table.iter().find(|(s, _)| *s == sym).map(|(_, a)| *a).unwrap_or(&[])
}
