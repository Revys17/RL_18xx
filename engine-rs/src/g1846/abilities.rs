//! The 1846 family's company and corporation abilities as data: one
//! [`AbilityDef`] per Ruby `abilities:` hash (entities.rb), generated into
//! `title::g1846_data` (`COMPANY_ABILITIES`, `CORPORATION_ABILITIES`). The
//! shared `title::AbilityDef` enum is closed and 1830-shaped, so the family
//! keeps its own table (the shared `CompanyDef::abilities` of a 1846 company
//! is empty); the step machine reads it through [`abilities_of`].
//!
//! A field Ruby leaves out is its empty value here (`""`, `&[]`, `None`,
//! `0`, `false`), so a generated literal names only what the Ruby hash has.

/// One Ruby ability hash (`Engine::Ability::*` constructor arguments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AbilityDef {
    /// `type:` (token, reservation, close, tile_discount, assign_hexes,
    /// assign_corporation, tile_lay, blocks_hexes, base).
    pub kind: &'static str,
    /// `when:` (a string or a list in Ruby; empty = Ruby's default).
    pub when: &'static [&'static str],
    /// `owner_type:` ("" = any).
    pub owner_type: &'static str,
    pub hexes: &'static [&'static str],
    pub tiles: &'static [&'static str],
    /// reservation's `hex:`.
    pub hex: &'static str,
    /// token / reservation `city:`.
    pub city: Option<u32>,
    /// reservation `slot:`.
    pub slot: Option<u32>,
    /// token `price:` / `teleport_price:`.
    pub price: Option<u32>,
    pub teleport_price: Option<u32>,
    /// `count:` (None = unlimited).
    pub count: Option<u32>,
    /// `count_per_or:`.
    pub count_per_or: Option<u32>,
    pub discount: i32,
    pub terrain: &'static str,
    /// `remove:` (when the ability goes: "sold", "IV", "par").
    pub remove: &'static str,
    /// close's `on_phase:`.
    pub on_phase: &'static str,
    /// tile_lay's `free:` / `special:` / `connect:` / `reachable:` (None =
    /// not given).
    pub free: Option<bool>,
    pub special: Option<bool>,
    pub connect: Option<bool>,
    pub reachable: Option<bool>,
    pub must_lay_together: bool,
    /// token's `extra_action:`.
    pub extra_action: bool,
    pub passive: bool,
    /// `description:` (a corporation's abilities name themselves).
    pub description: &'static str,
}

impl AbilityDef {
    pub const EMPTY: AbilityDef = AbilityDef {
        kind: "",
        when: &[],
        owner_type: "",
        hexes: &[],
        tiles: &[],
        hex: "",
        city: None,
        slot: None,
        price: None,
        teleport_price: None,
        count: None,
        count_per_or: None,
        discount: 0,
        terrain: "",
        remove: "",
        on_phase: "",
        free: None,
        special: None,
        connect: None,
        reachable: None,
        must_lay_together: false,
        extra_action: false,
        passive: false,
        description: "",
    };
}

/// The abilities of entity `sym` in a family table (empty for unknown).
pub fn abilities_of(table: &'static [(&'static str, &'static [AbilityDef])], sym: &str) -> &'static [AbilityDef] {
    table.iter().find(|(s, _)| *s == sym).map(|(_, a)| *a).unwrap_or(&[])
}
