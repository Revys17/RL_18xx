//! Track (mechanisms B): Engine::Step::Track with the Tracker module
//! (`get_tile_lay`, `lay_tile_action`, `lay_tile`, `check_track_restrictions!`,
//! `legal_tile_rotation?`), the tile supply (`update_tile_lists`) and
//! `Hex#lay` (the tokens and reservations follow their city) —
//! docs/RUST_PORT_1817_1871_1846.md §13. Adapted from `g1846/track.rs`
//! (copied, not shared).
//!
//! 1871's TILE_LAYS: a lay or an upgrade, then a second yellow for $20
//! unless the first was an upgrade. A lay costs the old tile's terrain
//! (`upgrade_cost`: mountains $80, water $60 / $80 / $120) plus the slot's
//! cost; no border, no company lays, no tile discount. The Vernon River
//! Bridge's `blocks_hexes_consent` on N18 blocks nothing in Ruby's engine
//! (the site asks for consent and logs it); under `pdf_vr_owner_only` the
//! engine blocks N18 to every corporation whose acting player does not own
//! the open VR (the printed rules' consent read strictly).
//!
//! Ruby checks the rotation and the track restrictions only outside
//! `@game.loading`; the Ruby rig replays every action outside loading, so the
//! engine always checks them.

use crate::actions::GameError;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::tiles::{TileColor, TileDef};
use crate::title::g1871_data as data;

use super::tile_rules::{g1871_city_map, g1871_track_restrictions_ok_for};
use super::{err, Ent};

/// Whether a hex's tile was laid (not the map's preprinted tile: a laid
/// tile's id is its Ruby instance, `<name>-<index>`).
pub(crate) fn tile_laid(t: &crate::graph::Tile) -> bool {
    !t.id.is_empty() && !t.id.starts_with("preprinted_")
}

/// A TILE_LAYS slot as Tracker#get_tile_lay answers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileLay {
    pub lay: bool,
    pub upgrade: bool,
    pub cost: i32,
}

impl BaseGame {
    // -- the tile supply ----------------------------------------------------------

    /// TILES' count; None for a tile not in it.
    pub(crate) fn g1871_tile_count(&self, name: &str) -> Option<u32> {
        data::TILES.iter().find(|t| t.0 == name).map(|t| t.1)
    }

    fn g1871_tiles_on_map(&self, name: &str) -> u32 {
        self.hexes.iter().filter(|h| h.tile.name == name && tile_laid(&h.tile)).count() as u32
    }

    /// Whether a tile named `name` is in `@tiles` (an upgraded-over tile goes
    /// back to the supply: `update_tile_lists`).
    pub(crate) fn g1871_tile_in_supply(&self, name: &str) -> bool {
        self.g1871_tile_count(name).map_or(false, |n| self.g1871_tiles_on_map(name) < n)
    }

    /// An instance of `name` in the supply (the lowest index no hex holds).
    pub(crate) fn g1871_supply_instance(&self, name: &str) -> Option<String> {
        let n = self.g1871_tile_count(name)?;
        (0..n).map(|i| format!("{name}-{i}")).find(|id| !self.hexes.iter().any(|h| h.tile.id == *id))
    }

    /// The catalog tile an action's tile id names ("57-2" → 57, "PEI3-0" →
    /// PEI3).
    pub(crate) fn g1871_tile_def(&self, tile_id: &str) -> Result<TileDef, GameError> {
        let base = tile_id.rsplit_once('-').map_or(tile_id, |(b, _)| b).to_string();
        let base = if self.tile_catalog.contains_key(&base) { base } else { tile_id.to_string() };
        self.tile_catalog.get(&base).cloned().ok_or_else(|| GameError::new(format!("Unknown tile {tile_id}")))
    }

    // -- Tracker ------------------------------------------------------------------

    /// Tracker#get_tile_lay.
    pub(crate) fn g1871_get_tile_lay(&self) -> Option<TileLay> {
        let (lay, upgrade, cost) = *data::TILE_LAYS.get(self.or71().num_laid_track as usize)?;
        let upgraded = self.or71().upgraded_track;
        let lay = match lay {
            "not_if_upgraded" => !upgraded,
            "false" => false,
            _ => true,
        };
        Some(TileLay { lay, upgrade, cost })
    }

    /// Tracker#can_lay_tile? (no 1871 tile-lay ability): a slot left, a
    /// token (any), its cost in cash, a lay or an upgrade.
    pub(crate) fn g1871_can_lay_tile(&self, corp: &str) -> bool {
        let Some(l) = self.g1871_get_tile_lay() else { return false };
        let c = &self.corporations[self.g1871_ci(corp)];
        !c.tokens.is_empty() && c.cash >= l.cost && (l.lay || l.upgrade)
    }

    /// Engine::Step::Track#actions.
    pub(crate) fn g1871_track_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1871_or_entity().as_deref() != Some(c.as_str()) || !self.g1871_can_lay_tile(c) {
            return vec![];
        }
        vec!["lay_tile", "pass"]
    }

    /// Engine::Step::Track#process_lay_tile: `lay_tile_action`, then the step
    /// passes when no lay is left.
    pub(crate) fn g1871_track_process(&mut self, i: usize, ent: &Ent, hex_id: &str, tile_id: &str, rotation: u8) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Track: not a corporation") };
        let c = c.clone();
        let hi = *self.hex_idx.get(hex_id).ok_or_else(|| GameError::new(format!("Unknown hex {hex_id}")))?;
        self.g1871_lay_tile_action(&c, hi, tile_id, rotation)?;
        if !self.g1871_can_lay_tile(&c) {
            self.g1871_step_pass(i);
        }
        Ok(())
    }

    /// Tracker#lay_tile_action: the slot's rules, the lay, the counters.
    fn g1871_lay_tile_action(&mut self, corp: &str, hi: usize, tile_id: &str, rotation: u8) -> Result<(), GameError> {
        let def = self.g1871_tile_def(tile_id)?;
        let tile_lay = self.g1871_get_tile_lay();
        let upgrade = self.hexes[hi].tile.color != TileColor::White;
        if upgrade && !tile_lay.map_or(false, |l| l.upgrade) {
            return err("Cannot lay an upgrade now");
        }
        if def.color == TileColor::Yellow && !tile_lay.map_or(false, |l| l.lay) {
            return err("Cannot lay a yellow now");
        }
        let Some(tl) = tile_lay else { return err("Cannot lay an upgrade now") };
        let hex_id = self.hexes[hi].id.clone();
        self.g1871_lay_tile(corp, hi, tile_id, &def, rotation, tl.cost)?;
        if upgrade {
            self.or71m().upgraded_track = true;
            self.or71m().num_upgraded_track += 1;
        }
        self.or71m().num_laid_track += 1;
        self.or71m().laid_hexes.push(hex_id);
        Ok(())
    }

    /// Tracker#ability_blocking_hex (Ruby: none — VR's `blocks_hexes_consent`
    /// is no `blocks_hexes`); `pdf_vr_owner_only`: N18 while VR is open and
    /// the corporation's acting player does not own it.
    pub(crate) fn g1871_hex_blocked(&self, corp: &str, hi: usize) -> Option<String> {
        if !self.g1871_pdf("vr_owner_only") {
            return None;
        }
        let hex = self.hexes[hi].id.as_str();
        let blockers = self.g71().blockers.get(hex)?;
        for co in blockers {
            let Some(i) = self.g1871_co_idx(co) else { continue };
            if self.companies[i].closed {
                continue;
            }
            let owner = self.companies[i].owner.player_id();
            if owner.is_some() && owner == self.g1871_corp_player(corp) {
                continue;
            }
            return Some(co.clone());
        }
        None
    }

    /// `hex_neighbors(entity, hex)`: the corporation's connected edges of
    /// the hex (the kept compute).
    pub(crate) fn g1871_lay_neighbors(&self, corp: &str, hi: usize) -> Option<Vec<u8>> {
        self.g1871_rb_graph(corp).connected_hexes.get(&hi).cloned()
    }

    /// Tracker#legal_tile_rotation? (base) for the layer.
    pub(crate) fn g1871_lay_rotation_ok(&self, corp: &str, hi: usize, def: &TileDef, rotation: u8) -> bool {
        let Some(connected) = self.g1871_lay_neighbors(corp, hi) else { return false };
        let nb_exits: Vec<u8> = self.g1871_neighbors().get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default();
        self.g1871_legal_rotation(hi, def, rotation, &connected, &nb_exits)
    }

    /// G1871's terrain cost of laying on a hex (`upgrade_cost`: the old
    /// tile's `upgrades` costs; no discount).
    pub(crate) fn g1871_upgrade_cost(&self, hi: usize) -> i32 {
        self.hexes[hi].tile.upgrades.iter().map(|u| u.cost).sum()
    }

    /// Tracker#lay_tile.
    fn g1871_lay_tile(&mut self, corp: &str, hi: usize, tile_id: &str, def: &TileDef, rotation: u8, extra_cost: i32) -> Result<(), GameError> {
        let base = def.name.clone();
        let hex_id = self.hexes[hi].id.clone();
        if let Some(b) = self.g1871_hex_blocked(corp, hi) {
            return err(format!("{hex_id} is blocked by {}", self.g1871_company_name(&b)));
        }
        if !self.g1871_upgrades_to(hi, def) {
            return err(format!("{} is not upgradeable to {}", self.hexes[hi].tile.name, base));
        }
        if !self.g1871_lay_rotation_ok(corp, hi, def, rotation) {
            return err(format!("{} is not legally rotated for {}", self.hexes[hi].tile.name, base));
        }
        // update_tile_lists
        if !self.g1871_tile_in_supply(&base) {
            return err(format!("No tile {base} left"));
        }
        let instance = if tile_id.contains('-') && tile_id.rsplit_once('-').map_or(false, |(b, _)| b == base) {
            tile_id.to_string()
        } else {
            self.g1871_supply_instance(&base).unwrap_or_else(|| format!("{base}-0"))
        };
        if let Some(h) = self.hexes.iter().find(|h| h.tile.id == instance) {
            return err(format!("Cannot lay tile {instance}; it is already on hex {}", h.id));
        }
        let old_tile = self.hexes[hi].tile.clone();
        let terrain = self.g1871_upgrade_cost(hi);
        self.g1871_hex_lay(hi, def, rotation, &instance)?;
        self.g1871_graph_clear();
        // check_track_restrictions! (a corporation's lay)
        let g = self.g1871_rb_graph(corp);
        let paths: Vec<usize> = g.connected_paths.iter().filter(|(h, _)| *h == hi).map(|(_, p)| *p).collect();
        let ct_old = super::tile_rules::TV::from_tile(&old_tile);
        let ct_new = super::tile_rules::TV::from_tile(&self.hexes[hi].tile);
        if !super::tile_rules::cities_towns_kept(&ct_old, &ct_new) {
            return err("New track must override old one");
        }
        if !g1871_track_restrictions_ok_for(&old_tile, &self.hexes[hi].tile, &paths) {
            return err("Must use new track or change city value");
        }
        let cost = terrain + extra_cost;
        if cost > 0 {
            self.g1871_spend(&EntityId::corporation(corp), &EntityId::bank(), cost, None)?;
        }
        Ok(())
    }

    /// Ruby `Hex#lay`: the new tile with its instance id; each old city's
    /// reservations and tokens to the new city that takes over its exits
    /// (`get_slot`: its reservation, else the first open slot).
    pub(crate) fn g1871_hex_lay(&mut self, hi: usize, def: &TileDef, rotation: u8, instance: &str) -> Result<(), GameError> {
        let old = self.hexes[hi].tile.clone();
        let hex_id = self.hexes[hi].id.clone();
        let mut new_tile = BaseGame::tile_from_def(def, rotation);
        new_tile.id = instance.to_string();
        new_tile.name = def.name.clone();
        let map = g1871_city_map(&old, &new_tile);
        {
            let st = self.g71m();
            let mut moved: Vec<(usize, Vec<Option<String>>)> = Vec::new();
            for (oi, m) in map.iter().enumerate() {
                let v = st.city_reservations.remove(&format!("{hex_id}#{oi}")).unwrap_or_default();
                if let Some(nc) = m {
                    moved.push((*nc, v));
                }
            }
            for (nc, v) in moved {
                if v.is_empty() {
                    continue;
                }
                st.city_reservations.entry(format!("{hex_id}#{nc}")).or_default().extend(v);
            }
        }
        self.hexes[hi].tile = new_tile;
        let mut per: Vec<Vec<crate::entities::Token>> = vec![Vec::new(); self.hexes[hi].tile.cities.len()];
        for (oi, m) in map.iter().enumerate() {
            let toks: Vec<crate::entities::Token> = old.cities[oi].tokens.iter().flatten().cloned().collect();
            match m {
                Some(nc) => per[*nc].extend(toks),
                None if toks.is_empty() => {}
                None => return err(format!("No city found on new tile {instance}")),
            }
        }
        for (nc, toks) in per.into_iter().enumerate() {
            for t in toks {
                let slot = self.g1871_get_slot(hi, nc, &t.corporation_id).unwrap_or(self.hexes[hi].tile.cities[nc].tokens.len());
                let city = &mut self.hexes[hi].tile.cities[nc];
                while city.tokens.len() <= slot {
                    city.tokens.push(None);
                }
                city.tokens[slot] = Some(t);
            }
        }
        self.clear_graph_cache();
        Ok(())
    }
}
