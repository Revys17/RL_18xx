//! Track: the Tracker module (`get_tile_lay`, `lay_tile_action`,
//! `lay_tile`, `remove_border_calculate_cost!`, `check_track_restrictions!`,
//! `legal_tile_rotation?`), the lay half of `G1846::Step::TrackAndToken`
//! (two lays — two yellows or a yellow and an upgrade —, each costing
//! G1846#upgrade_cost: at least TILE_COST $20, the terrain less TBC's
//! mountain discount, plus the borders crossed; IC's free yellows on its
//! five hexes; the Lake Shore Line icon), `G1846::Step::SpecialTrack` (the
//! companies' lays: LSL's free green, Michigan Central's and Ohio &
//! Indiana's two free yellows `must_lay_together`, Little Miami's two lays
//! $20 off), the tile supply (`update_tile_lists`, `add_extra_tile`) and
//! `Hex#lay` (tokens and reservations follow their city, the borders move to
//! the new tile) — docs/RUST_PORT_1817_1871_1846.md §8.2 mechanisms 2 and 5.
//!
//! Ruby checks the blockers (MC's and O&I's hexes while a player owns
//! them), the rotation and the track restrictions only outside
//! `@game.loading`; the Ruby rig replays every action outside loading, so the
//! engine always checks them.

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::tiles::{TileColor, TileDef};

use super::abil::AbilRef;
use super::tile_rules::{g1846_city_map, g1846_track_restrictions_ok_for};
use super::{err, Ent, Step};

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
    pub upgrade_cost: i32,
    pub cannot_reuse_same_hex: bool,
}

impl BaseGame {
    // -----------------------------------------------------------------------
    // The tile supply
    // -----------------------------------------------------------------------

    /// map.rb TILES' count (u32::MAX: unlimited); None for a tile not in it.
    pub(crate) fn g1846_tile_count(&self, name: &str) -> Option<u32> {
        self.fam46().tiles.iter().find(|t| t.0 == name).map(|t| t.1)
    }

    fn g1846_tiles_on_map(&self, name: &str) -> u32 {
        self.hexes.iter().filter(|h| h.tile.name == name && tile_laid(&h.tile)).count() as u32
    }

    /// Whether a tile named `name` is in `@tiles` (an unlimited tile always
    /// is: each lay adds the next copy).
    pub(crate) fn g1846_tile_in_supply(&self, name: &str) -> bool {
        match self.g1846_tile_count(name) {
            None => false,
            Some(u32::MAX) => true,
            Some(n) => self.g1846_tiles_on_map(name) < n,
        }
    }

    /// An instance of `name` in the supply (the lowest index Ruby created
    /// and no hex holds): what the generator names.
    pub(crate) fn g1846_supply_instance(&self, name: &str) -> Option<String> {
        let created = match self.g1846_tile_count(name)? {
            u32::MAX => 1 + self.g46().tile_extra.get(name).copied().unwrap_or(0),
            n => n,
        };
        (0..created).map(|i| format!("{name}-{i}")).find(|id| !self.hexes.iter().any(|h| h.tile.id == *id))
    }

    // -----------------------------------------------------------------------
    // Tracker
    // -----------------------------------------------------------------------

    /// Tracker#get_tile_lay (G1846 TILE_LAYS: a lay and an upgrade, then a
    /// lay and an upgrade unless upgraded).
    pub(crate) fn g1846_get_tile_lay(&self) -> Option<TileLay> {
        let (lay, upgrade, cost, reuse) = *self.fam46().tile_lays.get(self.or46().num_laid_track as usize)?;
        let upgraded = self.or46().upgraded_track;
        let upgrade = match upgrade {
            "not_if_upgraded" => !upgraded,
            "false" => false,
            _ => true,
        };
        Some(TileLay { lay, upgrade, cost, upgrade_cost: cost, cannot_reuse_same_hex: reuse })
    }

    /// Tracker#can_lay_tile? (no 1846 tile lay ability blocks a step, and no
    /// company sold to a corporation lays at `track_and_token`):
    /// tokens, the slot's cost, a lay or an upgrade left.
    fn g1846_tracker_can_lay_tile(&self, corp: &str) -> bool {
        let Some(l) = self.g1846_get_tile_lay() else { return false };
        !self.corporations[self.g1846_ci(corp)].tokens.is_empty()
            && self.g1846_track_buying_power(corp) >= l.cost
            && (l.lay || l.upgrade)
    }

    /// TrackAndToken#can_lay_tile?: a free lay left on a preprinted hex of
    /// one of the corporation's tile_lay abilities (free, or a discount of
    /// at least TILE_COST: IC's), or $20 of track buying power; then
    /// Tracker's.
    pub(crate) fn g1846_tt_can_lay_tile(&self, corp: &str) -> bool {
        let tile_cost = self.fam46().tile_cost;
        let mut free = false;
        for a in self.g1846_abilities(&Ent::Corp(corp.to_string()), "tile_lay") {
            let ok = a.def.free == Some(true) || a.def.discount >= tile_cost;
            if !ok {
                continue;
            }
            for h in a.def.hexes {
                if let Some(&hi) = self.hex_idx.get(*h) {
                    if !tile_laid(&self.hexes[hi].tile) {
                        free = true;
                    }
                }
            }
        }
        (free || self.g1846_track_buying_power(corp) >= tile_cost) && self.g1846_tracker_can_lay_tile(corp)
    }

    /// Tracker#lay_tile_action: the slot's rules, then the lay, then the
    /// round's counters (G1846 TrackAndToken: an upgrade on an LSL hex drops
    /// the new tile's LSL icon).
    fn g1846_lay_tile_action(&mut self, corp: &str, hi: usize, tile_id: &str, rotation: u8) -> Result<(), GameError> {
        let def = self.g1846_tile_def(tile_id)?;
        let tile_lay = self.g1846_get_tile_lay();
        let upgrade = self.hexes[hi].tile.color != TileColor::White;
        if upgrade && !tile_lay.map_or(false, |l| l.upgrade) {
            return err("Cannot lay an upgrade now");
        }
        if def.color == TileColor::Yellow && !tile_lay.map_or(false, |l| l.lay) {
            return err("Cannot lay a yellow now");
        }
        let Some(tl) = tile_lay else { return err("Cannot lay an upgrade now") };
        let hex_id = self.hexes[hi].id.clone();
        if tl.cannot_reuse_same_hex && self.or46().laid_hexes.contains(&hex_id) {
            return err(format!("{hex_id} cannot be laid as this hex was already laid on this turn"));
        }
        let extra_cost = if def.color == TileColor::Yellow { tl.cost } else { tl.upgrade_cost };
        self.g1846_lay_tile(&Ent::Corp(corp.to_string()), corp, hi, tile_id, &def, rotation, extra_cost, Step::TrackAndToken)?;
        if upgrade {
            self.or46m().upgraded_track = true;
            self.or46m().num_upgraded_track += 1;
        }
        self.or46m().num_laid_track += 1;
        self.or46m().laid_hexes.push(hex_id.clone());
        // G1846 TrackAndToken#lay_tile_action: the LSL icon
        let fam = self.fam46();
        if self.g1846_co_idx(super::operating::LSL).is_some() && self.or46().upgraded_track && fam.lsl_hexes.contains(&hex_id.as_str()) {
            if let Some(icon) = fam.ability_icon(super::operating::LSL) {
                if let Some(v) = self.g46m().icons.get_mut(&hex_id) {
                    v.retain(|i| i != icon);
                }
                self.g46m().icons.retain(|_, v| !v.is_empty());
            }
        }
        Ok(())
    }

    /// The catalog tile an action's tile id names ("57-2" → 57).
    pub(crate) fn g1846_tile_def(&self, tile_id: &str) -> Result<TileDef, GameError> {
        let base = tile_id.rsplit_once('-').map_or(tile_id, |(b, _)| b).to_string();
        let base = if self.tile_catalog.contains_key(&base) { base } else { tile_id.split('-').next().unwrap_or(tile_id).to_string() };
        self.tile_catalog.get(&base).cloned().ok_or_else(|| GameError::new(format!("Unknown tile {tile_id}")))
    }

    /// Tracker#ability_blocking_hex: an open company's (or corporation's)
    /// `blocks_hexes` ability on the hex (MC's and O&I's, while a player
    /// owns them), not the layer's own.
    pub(crate) fn g1846_ability_blocking_hex(&self, entity: &Ent, hi: usize) -> Option<String> {
        let hex = self.hexes[hi].id.as_str();
        let comps = self.g46().companies.clone();
        for co in comps {
            if &Ent::Company(co.clone()) == entity {
                continue;
            }
            if self.g1846_co_idx(&co).map_or(true, |i| self.companies[i].closed) {
                continue;
            }
            for a in self.g1846_abilities(&Ent::Company(co.clone()), "blocks_hexes") {
                if a.def.hexes.contains(&hex) {
                    return Some(co);
                }
            }
            // a bankrupt player's private, the bank's and inert until phase III: its block stays (the designer's
            // ruling), though no player owns it
            if self.g1846_inert_company(&co) {
                let blocks = self.g1846_all_abilities(&Ent::Company(co.clone()));
                if blocks.iter().any(|a| a.def.kind == "blocks_hexes" && a.def.hexes.contains(&hex)) {
                    return Some(co);
                }
            }
        }
        None
    }

    /// `hex_neighbors(entity, hex)`: a corporation's — its graph's connected
    /// hexes (the kept compute) —, a company's — SpecialTrack#hex_neighbors:
    /// every neighbour of a hex its ability names (no 1846 lay is
    /// `reachable`).
    pub(crate) fn g1846_lay_neighbors(&self, entity: &Ent, corp: &str, hi: usize) -> Option<Vec<u8>> {
        match entity {
            Ent::Company(co) => {
                let a = self.g1846_special_track_ability(co)?;
                if !a.def.hexes.is_empty() && !a.def.hexes.contains(&self.hexes[hi].id.as_str()) {
                    return None;
                }
                Some(self.g1846_neighbors().get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default())
            }
            _ => self.g1846_rb_graph(corp).connected_hexes.get(&hi).cloned(),
        }
    }

    /// Tracker#legal_tile_rotation? (base) for the layer.
    pub(crate) fn g1846_lay_rotation_ok(&self, entity: &Ent, corp: &str, hi: usize, def: &TileDef, rotation: u8) -> bool {
        let Some(connected) = self.g1846_lay_neighbors(entity, corp, hi) else { return false };
        let nb_exits: Vec<u8> = self.g1846_neighbors().get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default();
        self.g1846_legal_rotation(hi, def, rotation, &connected, &nb_exits)
    }

    /// Tracker#lay_tile.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn g1846_lay_tile(
        &mut self,
        entity: &Ent,
        spender: &str,
        hi: usize,
        tile_id: &str,
        def: &TileDef,
        rotation: u8,
        extra_cost: i32,
        step: Step,
    ) -> Result<(), GameError> {
        let base = def.name.clone();
        let hex_id = self.hexes[hi].id.clone();
        let company = matches!(entity, Ent::Company(_));
        if let Some(b) = self.g1846_ability_blocking_hex(entity, hi) {
            if self.g1846_inert_company(&b) {
                return err(format!(
                    "{hex_id} is blocked by {} (1846 ruling: a bankrupt player's private is the bank's, inert until \
                     phase III, and keeps its hex blocks)",
                    self.g1846_company_name(&b)
                ));
            }
            return err(format!("{hex_id} is blocked by {}", self.g1846_company_name(&b)));
        }
        if !self.g1846_upgrades_to(hi, def, company) {
            return err(format!("{} is not upgradeable to {}", self.hexes[hi].tile.name, base));
        }
        if !self.g1846_lay_rotation_ok(entity, spender, hi, def, rotation) {
            return err(format!("{} is not legally rotated for {}", self.hexes[hi].tile.name, base));
        }
        // the abilities that apply (read before the lay: the time checks
        // look at the steps, which the lay does not change)
        let abilities: Vec<AbilRef> = match entity {
            Ent::Company(co) => self.g1846_special_track_ability(co).into_iter().collect(),
            Ent::Corp(c) => {
                let time = [BaseGame::g1846_step_type(step)];
                self.g1846_abilities_ex(&Ent::Corp(c.clone()), Some("tile_lay"), &time, None, true, true)
            }
            Ent::Player(_) => Vec::new(),
        };
        // update_tile_lists
        if !self.g1846_tile_in_supply(&base) {
            return err(format!("No tile {base} left"));
        }
        let instance = if tile_id.contains('-') {
            tile_id.to_string()
        } else {
            self.g1846_supply_instance(&base).unwrap_or_else(|| format!("{base}-0"))
        };
        if let Some(h) = self.hexes.iter().find(|h| h.tile.id == instance) {
            return err(format!("Cannot lay tile {instance}; it is already on hex {}", h.id));
        }
        if self.g1846_tile_count(&base) == Some(u32::MAX) {
            *self.g46m().tile_extra.entry(base.clone()).or_insert(0) += 1;
        }
        let old_tile = self.hexes[hi].tile.clone();
        self.g1846_hex_lay(hi, def, rotation, &instance)?;
        // clear_graph_for_entity
        self.g1846_graph_clear();
        let mut free = false;
        let mut discount = 0;
        let mut discounted = false;
        let mut ability_found = false;
        let owner_id = match entity {
            Ent::Company(c) | Ent::Corp(c) => c.clone(),
            Ent::Player(p) => p.to_string(),
        };
        for a in &abilities {
            if a.owner != owner_id {
                continue;
            }
            if !a.def.hexes.is_empty() && !a.def.hexes.contains(&hex_id.as_str()) {
                continue;
            }
            if !a.def.tiles.is_empty() && !a.def.tiles.contains(&base.as_str()) {
                continue;
            }
            ability_found = true;
            free |= a.def.free == Some(true);
            discount += a.def.discount;
            if discount > 0 {
                discounted = true;
            }
        }
        if company && !ability_found {
            return err(format!("{} does not have an ability that allows them to lay this tile", entity.id()));
        }
        // check_track_restrictions! (a corporation's own lay)
        if let Ent::Corp(c) = entity {
            let g = self.g1846_rb_graph(c);
            let paths: Vec<usize> = g.connected_paths.iter().filter(|(h, _)| *h == hi).map(|(_, p)| *p).collect();
            let ct_old = super::tile_rules::TV::from_tile(&old_tile);
            let ct_new = super::tile_rules::TV::from_tile(&self.hexes[hi].tile);
            if !super::tile_rules::cities_towns_kept(&ct_old, &ct_new) {
                return err("New track must override old one");
            }
            if !g1846_track_restrictions_ok_for(&old_tile, &self.hexes[hi].tile, &paths) {
                return err("Must use new track or change city value");
            }
        }
        let cost = if free {
            let _ = self.g1846_remove_border_cost(hi, spender);
            extra_cost
        } else {
            let border = self.g1846_remove_border_cost(hi, spender);
            let base_cost = self.g1846_upgrade_cost(&old_tile, &hex_id, spender) + border + extra_cost;
            let d = if discounted { base_cost.min(discount) } else { 0 };
            base_cost - d
        };
        if cost > 0 {
            self.g1846_spend(&EntityId::corporation(spender), cost, &EntityId::bank())?;
        }
        Ok(())
    }

    /// G1846#upgrade_cost: `[TILE_COST, super].max`, super = the old tile's
    /// terrain costs less the corporation's `tile_discount` for exactly that
    /// terrain (TBC: mountains).
    pub(crate) fn g1846_upgrade_cost(&self, old: &crate::graph::Tile, hex: &str, corp: &str) -> i32 {
        let sum: i32 = old.upgrades.iter().map(|u| u.cost).sum();
        let mut terrains: Vec<&str> = old.upgrades.iter().map(|u| u.terrain.as_str()).filter(|t| !t.is_empty()).collect();
        terrains.dedup();
        let mut discount = 0;
        for a in self.g1846_all_abilities(&Ent::Corp(corp.to_string())) {
            if a.def.kind != "tile_discount" || (!a.def.hexes.is_empty() && !a.def.hexes.contains(&hex)) {
                continue;
            }
            if terrains.len() == 1 && terrains[0] == a.def.terrain {
                discount += a.def.discount;
            }
        }
        let base = sum - sum.min(discount);
        base.max(self.fam46().tile_cost)
    }

    /// Tracker#remove_border_calculate_cost!: each costed border of the new
    /// tile whose hexes face each other is paid (less TBC's discount for a
    /// mountain border) and goes, the neighbour's border on that edge too.
    fn g1846_remove_border_cost(&mut self, hi: usize, corp: &str) -> i32 {
        let hex_id = self.hexes[hi].id.clone();
        let borders = self.g46().borders.get(&hex_id).cloned().unwrap_or_default();
        let nbs = self.g1846_neighbors().get(&hi).cloned().unwrap_or_default();
        let mut total = 0;
        for (edge, kind, cost) in borders {
            if cost <= 0 {
                continue;
            }
            let Some(&ni) = nbs.get(&edge) else { continue };
            let inv = (edge + 3) % 6;
            let me_targets = self.hexes[hi].tile.paths.iter().any(|p| p.a.edge_num() == Some(edge) || p.b.edge_num() == Some(edge));
            let nb_targets = self.hexes[ni].tile.paths.iter().any(|p| p.a.edge_num() == Some(inv) || p.b.edge_num() == Some(inv));
            if !me_targets || !nb_targets {
                continue;
            }
            let nb_id = self.hexes[ni].id.clone();
            if let Some(v) = self.g46m().borders.get_mut(&hex_id) {
                if let Some(pos) = v.iter().position(|b| b.0 == edge && b.1 == kind && b.2 == cost) {
                    v.remove(pos);
                }
            }
            if let Some(v) = self.g46m().borders.get_mut(&nb_id) {
                v.retain(|b| b.0 != inv);
            }
            total += cost - self.g1846_border_cost_discount(corp, &kind, cost, &hex_id);
        }
        self.g46m().borders.retain(|_, v| !v.is_empty());
        total
    }

    /// Tracker#border_cost_discount: the first `tile_discount` of the
    /// corporation's abilities for the border's terrain.
    fn g1846_border_cost_discount(&self, corp: &str, kind: &str, cost: i32, hex: &str) -> i32 {
        for a in self.g1846_all_abilities(&Ent::Corp(corp.to_string())) {
            if a.def.kind != "tile_discount" || a.def.terrain.is_empty() || a.def.terrain != kind {
                continue;
            }
            if !a.def.hexes.is_empty() && !a.def.hexes.contains(&hex) {
                continue;
            }
            return a.def.discount.min(cost);
        }
        0
    }

    /// The edges of a hex's tile (`Tile#exits`, path order).
    pub(crate) fn g1846_tile_exits(&self, hi: usize) -> Vec<u8> {
        super::tile_rules::TV::from_tile(&self.hexes[hi].tile).exits()
    }

    /// Ruby `Hex#lay`: the new tile with its instance id; each old city's
    /// reservations and tokens to the new city that takes over its exits
    /// (`get_slot`: its reservation, else the first open slot); the borders
    /// stay with the hex.
    pub(crate) fn g1846_hex_lay(&mut self, hi: usize, def: &TileDef, rotation: u8, instance: &str) -> Result<(), GameError> {
        let old = self.hexes[hi].tile.clone();
        let hex_id = self.hexes[hi].id.clone();
        let mut new_tile = BaseGame::tile_from_def(def, rotation);
        new_tile.id = instance.to_string();
        new_tile.name = def.name.clone();
        let map = g1846_city_map(&old, &new_tile);
        // reservations: old city i's list to its new city
        {
            let st = self.g46m();
            let mut moved: Vec<(usize, Vec<Option<String>>)> = Vec::new();
            for (oi, m) in map.iter().enumerate() {
                let key = super::tokens::res_key(&hex_id, oi);
                let v = st.city_reservations.remove(&key).unwrap_or_default();
                if let Some(nc) = m {
                    moved.push((*nc, v));
                }
            }
            for (nc, v) in moved {
                if v.is_empty() {
                    continue;
                }
                st.city_reservations.entry(super::tokens::res_key(&hex_id, nc)).or_default().extend(v);
            }
        }
        self.hexes[hi].tile = new_tile;
        // tokens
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
                let res = self.g1846_city_res(&hex_id, nc);
                let city = &self.hexes[hi].tile.cities[nc];
                let reservation = res.iter().position(|r| r.as_deref() == Some(t.corporation_id.as_str()));
                let open = (0..city.tokens.len()).find(|&i| city.tokens[i].is_none() && res.get(i).map_or(true, |r| r.is_none()));
                let slot = reservation.or(open).unwrap_or(city.tokens.len());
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

    // -----------------------------------------------------------------------
    // TrackAndToken (the lay half; the token half is in tokens.rs)
    // -----------------------------------------------------------------------

    /// TrackAndToken#actions (G1846: nothing in receivership).
    pub(crate) fn g1846_tt_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1846_or_entity().as_deref() != Some(c.as_str()) || self.g1846_receivership(c) {
            return vec![];
        }
        let mut v = Vec::new();
        if self.g1846_tt_can_lay_tile(c) {
            v.push("lay_tile");
        }
        if self.g1846_tt_can_place_token(c) {
            v.push("place_token");
        }
        if !v.is_empty() {
            v.push("pass");
        }
        v
    }

    pub(crate) fn g1846_tt_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("TrackAndToken: not a corporation") };
        let c = c.clone();
        match action {
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                let hi = *self.hex_idx.get(hex_id.as_str()).ok_or_else(|| GameError::new(format!("Unknown hex {hex_id}")))?;
                self.g1846_lay_tile_action(&c, hi, tile_id, *rotation)?;
                if !self.g1846_tt_can_lay_tile(&c) && self.or46().tt_tokened {
                    self.g1846_step_pass(i);
                }
                // G1846: place_token_on_upgrade (2p only)
                Ok(())
            }
            Action::PlaceToken { hex_id, city_index, .. } => {
                let hex = self.g1846_resolve_hex(hex_id)?;
                let hi = self.hex_idx[&hex];
                self.g1846_place_token(&c, hi, *city_index as usize, None, true)?;
                self.or46m().tt_tokened = true;
                if !self.g1846_tt_can_lay_tile(&c) {
                    self.g1846_step_pass(i);
                }
                Ok(())
            }
            _ => err(format!("TrackAndToken cannot process {}", action.action_type())),
        }
    }

    // -----------------------------------------------------------------------
    // SpecialTrack (G1846::Step::SpecialTrack on Engine's)
    // -----------------------------------------------------------------------

    /// SpecialTrack#abilities(company): its tile_lay ability now
    /// (`just_sold_company` at `sold` — no 1846 lay has that time — else
    /// `%current_step%`, `owning_corp_or_turn`, ..., `stock_round`).
    pub(crate) fn g1846_special_track_ability(&self, co: &str) -> Option<AbilRef> {
        let ent = Ent::Company(co.to_string());
        if self.or46().just_sold_company.as_deref() == Some(co) {
            if let Some(a) = self.g1846_abilities_ex(&ent, Some("tile_lay"), &["sold"], None, true, true).into_iter().next() {
                return Some(a);
            }
        }
        let times = [
            "%current_step%",
            "owning_corp_or_turn",
            "owning_player_or_turn",
            "owning_player_track",
            "or_between_turns",
            "stock_round",
        ];
        self.g1846_abilities_ex(&ent, Some("tile_lay"), &times, None, true, true).into_iter().next()
    }

    pub(crate) fn g1846_special_track_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Company(co) = ent else { return vec![] };
        if self.g1846_special_track_ability(co).is_some() {
            vec!["lay_tile", "pass"]
        } else {
            vec![]
        }
    }

    /// The company's corporation (Ruby `owner`: a corporation, else the
    /// current entity).
    pub(crate) fn g1846_company_corp(&self, co: &str) -> Option<String> {
        let i = self.g1846_co_idx(co)?;
        self.companies[i].owner.corp_sym().map(str::to_string)
    }

    /// G1846 SpecialTrack#process_lay_tile / Engine's process_pass.
    pub(crate) fn g1846_special_track_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Company(co) = ent else { return err("SpecialTrack: not a company") };
        let co = co.clone();
        match action {
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                let Some(a) = self.g1846_special_track_ability(&co) else {
                    return err(format!("{co} has no tile lay now"));
                };
                let fam = self.fam46();
                if co == fam_lsl_id() {
                    let icon = fam.ability_icon(&co);
                    self.g1846_remove_icons(fam.lsl_hexes, icon);
                }
                let owner = self.g1846_company_corp(&co).ok_or_else(|| GameError::new(format!("{co} has no corporation")))?;
                let hi = *self.hex_idx.get(hex_id.as_str()).ok_or_else(|| GameError::new(format!("Unknown hex {hex_id}")))?;
                let def = self.g1846_tile_def(tile_id)?;
                self.g1846_lay_tile(&Ent::Company(co.clone()), &owner, hi, tile_id, &def, *rotation, 0, Step::SpecialTrack)?;
                // ability.laid_hexes << hex.id; @round.laid_hexes << hex
                let key = super::abil::abil_key(&a.owner, a.idx);
                let def_count = a.def.count.map(|c| c as i32);
                self.g46m()
                    .abil
                    .entry(key)
                    .or_insert_with(|| super::abil::AbilRt { count: def_count, ..Default::default() })
                    .laid_hexes
                    .push(hex_id.clone());
                self.or46m().laid_hexes.push(hex_id.clone());
                self.g1846_check_connect(&a)?;
                self.g1846_use_ability(&a);
                if a.def.must_lay_together {
                    let left = self.g1846_abil_count(&a).unwrap_or(0);
                    self.or46m().st_company = if left > 0 { Some(co.clone()) } else { None };
                }
                Ok(())
            }
            Action::Pass { .. } => {
                if self.or46().st_company.as_deref() != Some(co.as_str()) {
                    return err(format!("Not {co}'s turn"));
                }
                if let Some(a) = self.g1846_special_track_ability(&co) {
                    self.g1846_remove_ability(&a);
                }
                self.or46m().st_company = None;
                Ok(())
            }
            _ => err(format!("SpecialTrack cannot process {}", action.action_type())),
        }
    }

    /// SpecialTrack#check_connect (MC, O&I: `connect` defaults to true; LM
    /// sets it false): after the second of a pair, the two tiles' paths
    /// must meet.
    fn g1846_check_connect(&self, a: &AbilRef) -> Result<(), GameError> {
        if a.def.connect == Some(false) || a.def.hexes.len() < 2 {
            return Ok(());
        }
        let start = a.def.count.map(|c| c as i32);
        let now = self.g1846_abil_count(a);
        if start.map_or(true, |s| s < 2) || start == now {
            return Ok(());
        }
        let laid = self.g1846_abil_rt(a).laid_hexes;
        let his: Vec<usize> = laid.iter().filter_map(|h| self.hex_idx.get(h.as_str()).copied()).collect();
        let mut connected = vec![false; his.len()];
        for (x, &h) in his.iter().enumerate() {
            if connected[x] {
                continue;
            }
            for (y, &o) in his.iter().enumerate() {
                if h == o {
                    continue;
                }
                if self.g1846_tiles_connect(h, o) {
                    connected[x] = true;
                    connected[y] = true;
                }
            }
        }
        if connected.iter().any(|c| !c) {
            return err("Paths must be connected");
        }
        Ok(())
    }

    /// Some path of hex `a`'s tile `connects_to?` a path of hex `b`'s (they
    /// share the edge between the neighbours).
    fn g1846_tiles_connect(&self, a: usize, b: usize) -> bool {
        let Some(nb) = self.g1846_neighbors().get(&a) else { return false };
        let Some((&edge, _)) = nb.iter().find(|(_, &n)| n == b) else { return false };
        let inv = (edge + 3) % 6;
        let ea = self.hexes[a].tile.paths.iter().any(|p| p.a.edge_num() == Some(edge) || p.b.edge_num() == Some(edge));
        let eb = self.hexes[b].tile.paths.iter().any(|p| p.a.edge_num() == Some(inv) || p.b.edge_num() == Some(inv));
        ea && eb
    }
}

/// G1846 LSL_ID.
fn fam_lsl_id() -> &'static str {
    super::operating::LSL
}
