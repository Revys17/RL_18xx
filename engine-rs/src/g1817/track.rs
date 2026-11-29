//! Track: `G1817::Step::Track` and `G1817::Step::SpecialTrack` (on Engine's
//! Track / SpecialTrack and the Tracker module), `G1817::Step::Assign`
//! (bridges), the tile supply (`update_tile_lists`, `add_extra_tile`),
//! `Hex#lay` (tokens follow their city) and the companies' track abilities
//! (docs/RUST_PORT_1817_1871_1846.md §1.2 mechanism 7).
//!
//! The rules Ruby checks outside `@game.loading` — every lay the Ruby rig
//! replays and every live lay — are checked here too (`tile_rules.rs`):
//! `upgrades_to?`, `legal_tile_rotation?` and, after a corporation's own
//! lay, `check_track_restrictions!`.
//!
//! Ruby quirks kept: G1817 Track#lay_tile asks `@game.abilities(psm,
//! 'tile_lay')` with a String type, which never matches the ability's
//! Symbol, so the Pittsburgh Steel Mill never closes when another tile goes
//! on F13 (it keeps an ability it can no longer use); G1817 Assign takes a
//! bridge on any hex (its ability's hexes are the UI's).

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::tiles::{TileColor, TileDef};

use super::abilities::AbilityDef;
use super::graph::NodeKind;
use super::tile_rules::{g1817_city_map, g1817_track_restrictions_ok_for};
use super::{err, Ent, Step};

/// Whether a hex's tile was laid (not the map's preprinted tile nor a
/// blank hex: a laid tile's id is its Ruby instance, `<name>-<index>`).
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
    // Abilities
    // -----------------------------------------------------------------------

    /// Times a company's ability `kind` was used (`ability.use!`).
    pub(crate) fn g1817_ability_uses(&self, co: &str, kind: &str) -> u32 {
        self.g17().ability_uses.get(&format!("{co}:{kind}")).copied().unwrap_or(0)
    }

    /// The company's ability `kind` while it is not used up (`count`
    /// abilities are removed at zero: `remove_when_used_up`).
    pub(crate) fn g1817_company_ability(&self, co: &str, kind: &str) -> Option<&'static AbilityDef> {
        let i = self.g1817_co_idx(co)?;
        if self.companies[i].closed || self.companies[i].owner.is_none() {
            return None;
        }
        let a = super::abilities::abilities_of(self.fam17().company_abilities, co).iter().find(|a| a.kind == kind)?;
        if let Some(n) = a.count {
            if self.g1817_ability_uses(co, kind) >= n {
                return None;
            }
        }
        Some(a)
    }

    /// `ability.use!`: one use; a tile lay or assignment used up closes the
    /// company if `closed_when_used_up`.
    pub(crate) fn g1817_use_ability(&mut self, co: &str, kind: &str) {
        let Some(a) = self.g1817_company_ability(co, kind) else { return };
        *self.g17m().ability_uses.entry(format!("{co}:{kind}")).or_insert(0) += 1;
        if let Some(n) = a.count {
            if self.g1817_ability_uses(co, kind) >= n && a.closed_when_used_up {
                self.g1817_close_company(co);
            }
        }
    }

    /// The step `ability_blocking_step` names (its `type`): the first of
    /// Track, Token, Route, Dividend, BuyTrain not passed (SpecialTrack never
    /// blocks in 1817).
    pub(crate) fn g1817_ability_blocking_step(&self) -> Option<Step> {
        let r = self.r17();
        for (i, s) in r.steps.iter().enumerate() {
            if matches!(s, Step::Track | Step::Token | Step::Route | Step::Dividend | Step::BuyTrain)
                && !r.passed[i]
                && self.g1817_step_active(i)
            {
                return Some(*s);
            }
        }
        None
    }

    /// The company's corporation, when one owns it.
    pub(crate) fn g1817_company_corp(&self, co: &str) -> Option<String> {
        let i = self.g1817_co_idx(co)?;
        self.companies[i].owner.corp_sym().map(str::to_string)
    }

    /// SpecialTrack#abilities(company) in the operating round: its tile_lay
    /// ability (`when: 'track'`: while the Track step is the blocking step
    /// of its corporation's turn).
    pub(crate) fn g1817_track_ability(&self, co: &str) -> Option<&'static AbilityDef> {
        let a = self.g1817_company_ability(co, "tile_lay")?;
        let corp = self.g1817_company_corp(co)?;
        if self.r17().kind != super::RoundKind::Operating {
            return None;
        }
        if a.when == "track" {
            if self.g1817_ability_blocking_step() != Some(Step::Track) {
                return None;
            }
            if self.or17().current_operator.as_deref() != Some(corp.as_str()) {
                return None;
            }
        }
        Some(a)
    }

    // -----------------------------------------------------------------------
    // The tile supply
    // -----------------------------------------------------------------------

    /// map.rb TILES' count (u32::MAX: unlimited); None for a tile not in it.
    fn g1817_tile_count(&self, name: &str) -> Option<u32> {
        self.fam17().tiles.iter().find(|t| t.0 == name).map(|t| t.1)
    }

    fn g1817_tiles_on_map(&self, name: &str) -> u32 {
        self.hexes.iter().filter(|h| h.tile.name == name && tile_laid(&h.tile)).count() as u32
    }

    /// Whether a tile named `name` is in `@tiles` (an unlimited tile always
    /// is: each lay adds the next copy).
    pub(crate) fn g1817_tile_in_supply(&self, name: &str) -> bool {
        match self.g1817_tile_count(name) {
            None => false,
            Some(u32::MAX) => true,
            Some(n) => self.g1817_tiles_on_map(name) < n,
        }
    }

    /// An instance of `name` in the supply (the lowest index Ruby created
    /// and no hex holds): what the generator names.
    pub(crate) fn g1817_supply_instance(&self, name: &str) -> Option<String> {
        let created = match self.g1817_tile_count(name)? {
            u32::MAX => 1 + self.g17().tile_lays.get(name).copied().unwrap_or(0),
            n => n,
        };
        (0..created).map(|i| format!("{name}-{i}")).find(|id| !self.hexes.iter().any(|h| h.tile.id == *id))
    }

    // -----------------------------------------------------------------------
    // Tracker
    // -----------------------------------------------------------------------

    /// G1817#tile_lays (TILE_LAYS with the Express and Efficient Track's
    /// costs).
    fn g1817_tile_lays(&self, corp: &str) -> Vec<(bool, &'static str, i32, bool)> {
        let mut v: Vec<(bool, &'static str, i32, bool)> = self.fam17().tile_lays.to_vec();
        if self.g1817_volatility() && v.len() >= 2 {
            let express = self.g1817_owns_company(corp, "P18");
            let efficient = self.g1817_owns_company(corp, "P19");
            if express && efficient {
                v[1].2 = 0;
            } else if express {
                v[0].2 = 10;
                v[1].2 = 0;
            } else if efficient {
                v[1].2 = 10;
            }
        }
        v
    }

    /// Tracker#get_tile_lay for the corporation (a company lays in its
    /// corporation's slot).
    pub(crate) fn g1817_get_tile_lay(&self, corp: &str) -> Option<TileLay> {
        let lays = self.g1817_tile_lays(corp);
        let (lay, upgrade, cost, reuse) = *lays.get(self.or17().num_laid_track as usize)?;
        let upgraded = self.or17().upgraded_track;
        let upgrade = match upgrade {
            "not_if_upgraded" => !upgraded,
            "false" => false,
            _ => true,
        };
        Some(TileLay { lay, upgrade, cost, upgrade_cost: cost, cannot_reuse_same_hex: reuse })
    }

    /// Tracker#can_lay_tile? (no tile lay ability blocks, no company to buy).
    pub(crate) fn g1817_can_lay_tile(&self, corp: &str) -> bool {
        let Some(l) = self.g1817_get_tile_lay(corp) else { return false };
        !self.corporations[self.g1817_ci(corp)].tokens.is_empty()
            && self.g1817_buying_power(corp) >= l.cost
            && (l.lay || l.upgrade)
    }

    pub(crate) fn g1817_track_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1817_or_entity().as_deref() != Some(c.as_str()) || !self.g1817_can_lay_tile(c) {
            return vec![];
        }
        vec!["lay_tile", "pass"]
    }

    pub(crate) fn g1817_track_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Track: not a corporation") };
        let c = c.clone();
        match action {
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                let hi = *self.hex_idx.get(hex_id.as_str()).ok_or_else(|| GameError::new(format!("Unknown hex {hex_id}")))?;
                // G1817 Track#lay_tile
                if self.g1817_assigned(hex_id, "mine") {
                    return err("Cannot upgrade mines");
                }
                if self.g1817_assigned(hex_id, "ranch") {
                    return err("Cannot upgrade ranches");
                }
                self.g1817_lay_tile_action(&Ent::Corp(c.clone()), &c, hi, tile_id, *rotation)?;
                if !self.g1817_can_lay_tile(&c) {
                    self.r17m().passed[i] = true;
                }
                Ok(())
            }
            Action::Pass { .. } => {
                self.r17m().passed[i] = true;
                Ok(())
            }
            _ => err(format!("Track cannot process {}", action.action_type())),
        }
    }

    /// Tracker#lay_tile_action: the slot's rules, then the lay.
    fn g1817_lay_tile_action(&mut self, entity: &Ent, corp: &str, hi: usize, tile_id: &str, rotation: u8) -> Result<(), GameError> {
        let base = tile_id.split('-').next().unwrap_or(tile_id).to_string();
        let def = self.tile_catalog.get(&base).cloned().ok_or_else(|| GameError::new(format!("Unknown tile {tile_id}")))?;
        let tile_lay = self.g1817_get_tile_lay(corp);
        let upgrade = self.hexes[hi].tile.color != TileColor::White;
        if upgrade && !tile_lay.map_or(false, |l| l.upgrade) {
            return err("Cannot lay an upgrade now");
        }
        if def.color == TileColor::Yellow && !tile_lay.map_or(false, |l| l.lay) {
            return err("Cannot lay a yellow now");
        }
        let Some(tl) = tile_lay else { return err("Cannot lay an upgrade now") };
        let hex_id = self.hexes[hi].id.clone();
        if tl.cannot_reuse_same_hex && self.or17().laid_hexes.contains(&hex_id) {
            return err(format!("{hex_id} cannot be laid as this hex was already laid on this turn"));
        }
        let extra_cost = if def.color == TileColor::Yellow { tl.cost } else { tl.upgrade_cost };
        self.g1817_lay_tile(entity, corp, hi, tile_id, &def, rotation, extra_cost)?;
        if upgrade {
            self.or17m().upgraded_track = true;
            self.or17m().num_upgraded_track += 1;
        }
        self.or17m().num_laid_track += 1;
        self.or17m().laid_hexes.push(hex_id);
        Ok(())
    }

    /// The edges `hex_neighbors(entity, hex)` answers for a lay.
    fn g1817_lay_neighbors(&self, entity: &Ent, corp: &str, hi: usize) -> Option<Vec<u8>> {
        match entity {
            Ent::Company(co) if self.g17().pittsburgh_private.as_deref() == Some(co.as_str()) => {
                // SpecialTrack#hex_neighbors: the ability's hexes; not
                // `reachable`: every neighbour
                let a = self.g1817_track_ability(co)?;
                if !a.hexes.is_empty() && !a.hexes.contains(&self.hexes[hi].id.as_str()) {
                    return None;
                }
                Some(self.g1817_neighbors().get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default())
            }
            Ent::Company(co) => {
                // G1817 SpecialTrack#hex_neighbors
                let a = self.g1817_track_ability(co)?;
                if !a.hexes.is_empty() && !a.hexes.contains(&self.hexes[hi].id.as_str()) {
                    return None;
                }
                if self.fam17().ranch_companies.contains(&co.as_str()) && self.g1817_next_to_b_city(hi) {
                    return None;
                }
                self.g1817_graph(corp).connected_hexes.get(&hi).cloned()
            }
            _ => {
                let g = self.g1817_graph(corp);
                self.g1817_note_routes(corp, &g);
                g.connected_hexes.get(&hi).cloned()
            }
        }
    }

    /// `hex.neighbors.any? { b_city_tile?(h.tile) }` (a B-labelled tile next
    /// door).
    fn g1817_next_to_b_city(&self, hi: usize) -> bool {
        self.g1817_neighbors()
            .get(&hi)
            .map_or(false, |m| m.values().any(|&n| self.hexes[n].tile.label.as_deref() == Some("B")))
    }

    /// Tracker#legal_tile_rotation? with G1817 SpecialTrack's extra rule
    /// (not for the Pittsburgh private): some exit faces a neighbour with a
    /// revenue center that either exits back or can still be upgraded.
    fn g1817_lay_rotation_ok(&self, entity: &Ent, corp: &str, hi: usize, def: &TileDef, rotation: u8) -> bool {
        let Some(connected) = self.g1817_lay_neighbors(entity, corp, hi) else { return false };
        let nb_exits: Vec<u8> = self.g1817_neighbors().get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default();
        if !self.g1817_legal_rotation(hi, def, rotation, &connected, &nb_exits) {
            return false;
        }
        let Ent::Company(co) = entity else { return true };
        if self.g17().pittsburgh_private.as_deref() == Some(co.as_str()) {
            return true;
        }
        let new_tile = BaseGame::tile_from_def(def, rotation);
        let exits: Vec<u8> = super::tile_rules::TV::from_tile(&new_tile).exits();
        let nbs = self.g1817_neighbors();
        exits.iter().any(|&e| {
            let Some(&n) = nbs.get(&hi).and_then(|m| m.get(&e)) else { return false };
            let nt = &self.hexes[n].tile;
            let has_rc = !nt.cities.is_empty() || !nt.offboards.is_empty() || !nt.towns.is_empty();
            let inv = (e + 3) % 6;
            let back = nt.paths.iter().any(|p| p.a.edge_num() == Some(inv) || p.b.edge_num() == Some(inv));
            has_rc && (back || self.g1817_potential_future_tiles_any(n))
        })
    }

    /// A company's lay rotation check (the generator's).
    pub(crate) fn g1817_special_rotation_ok(&self, co: &str, corp: &str, hi: usize, def: &TileDef, rotation: u8) -> bool {
        self.g1817_lay_rotation_ok(&Ent::Company(co.to_string()), corp, hi, def, rotation)
    }

    /// G1817 SpecialTrack#potential_future_tiles(entity, hex).any?: some
    /// supply tile upgrades the hex.
    fn g1817_potential_future_tiles_any(&self, hi: usize) -> bool {
        let mut names: Vec<&String> = self.tile_catalog.keys().collect();
        names.sort();
        names.into_iter().any(|n| self.g1817_tile_in_supply(n) && self.g1817_upgrades_to(hi, &self.tile_catalog[n], false))
    }

    /// Tracker#lay_tile.
    #[allow(clippy::too_many_arguments)]
    fn g1817_lay_tile(
        &mut self,
        entity: &Ent,
        spender: &str,
        hi: usize,
        tile_id: &str,
        def: &TileDef,
        rotation: u8,
        extra_cost: i32,
    ) -> Result<(), GameError> {
        let base = def.name.clone();
        let hex_id = self.hexes[hi].id.clone();
        let company = matches!(entity, Ent::Company(_));
        if !self.g1817_upgrades_to(hi, def, company) {
            return err(format!("{} is not upgradeable to {}", self.hexes[hi].tile.name, base));
        }
        if !self.g1817_lay_rotation_ok(entity, spender, hi, def, rotation) {
            return err(format!("{} is not legally rotated for {}", self.hexes[hi].tile.name, base));
        }
        // update_tile_lists
        if !self.g1817_tile_in_supply(&base) {
            return err(format!("No tile {base} left"));
        }
        let instance = if tile_id.contains('-') {
            tile_id.to_string()
        } else {
            self.g1817_supply_instance(&base).unwrap_or_else(|| format!("{base}-0"))
        };
        if let Some(h) = self.hexes.iter().find(|h| h.tile.id == instance) {
            return err(format!("Cannot lay tile {instance}; it is already on hex {}", h.id));
        }
        if self.g1817_tile_count(&base) == Some(u32::MAX) {
            *self.g17m().tile_lays.entry(base.clone()).or_insert(0) += 1;
        }
        let old_tile = self.hexes[hi].tile.clone();
        let old_terrain: Vec<String> = old_tile.upgrades.iter().map(|u| u.terrain.clone()).filter(|t| !t.is_empty()).collect();
        self.g1817_hex_lay(hi, def, rotation, &instance)?;
        // clear_graph_for_entity
        self.g1817_ruby_graph_clear(None);
        // the abilities of the laying company (a mine's discount)
        let mut discount = 0;
        let mut ability_found = false;
        if let Ent::Company(co) = entity {
            if let Some(a) = self.g1817_track_ability(co) {
                let hex_ok = a.hexes.is_empty() || a.hexes.contains(&hex_id.as_str());
                let tile_ok = a.tiles.is_empty() || a.tiles.contains(&base.as_str());
                if hex_ok && tile_ok {
                    ability_found = true;
                    discount += a.discount;
                }
            }
            if !ability_found {
                return err(format!("{co} does not have an ability that allows them to lay this tile"));
            }
        }
        // check_track_restrictions! (a corporation's own lay)
        if let Ent::Corp(c) = entity {
            let g = self.g1817_graph(c);
            self.g1817_note_routes(c, &g);
            let paths: Vec<usize> = g.connected_paths.iter().filter(|(h, _)| *h == hi).map(|(_, p)| *p).collect();
            if !g1817_track_restrictions_ok_for(&old_tile, &self.hexes[hi].tile, &paths) {
                return err("Must use new track or change city value");
            }
        }
        // cost: upgrade_cost (terrain, the bridge companies' water discount)
        // + extra cost, less the ability's discount
        let mut cost = self.g1817_upgrade_cost(&old_tile, spender) + extra_cost;
        if discount > 0 {
            cost -= cost.min(discount);
        }
        if cost > 0 {
            let cash = self.corporations[self.g1817_ci(spender)].cash;
            if cost > cash {
                return err(format!("{spender} has {cash} and cannot spend {cost}"));
            }
            self.g1817_spend(&EntityId::corporation(spender), cost, &EntityId::bank());
        }
        // tile income (Mountain Engineers: the owner earns per mountain)
        self.g1817_tile_income(entity, spender, &old_terrain);
        Ok(())
    }

    /// Game#upgrade_cost: the old tile's terrain costs less the
    /// corporation's `tile_discount` abilities for exactly that terrain.
    pub(crate) fn g1817_upgrade_cost(&self, old: &crate::graph::Tile, corp: &str) -> i32 {
        let sum: i32 = old.upgrades.iter().map(|u| u.cost).sum();
        let terrains: Vec<&str> = {
            let mut v: Vec<&str> = old.upgrades.iter().map(|u| u.terrain.as_str()).filter(|t| !t.is_empty()).collect();
            v.dedup();
            v
        };
        let mut discount = 0;
        for co in self.g1817_corp_companies(corp) {
            for a in super::abilities::abilities_of(self.fam17().company_abilities, &co) {
                if a.kind == "tile_discount" && terrains.len() == 1 && terrains[0] == a.terrain {
                    discount += a.discount;
                }
            }
        }
        sum - sum.min(discount)
    }

    /// The open companies a corporation owns (Ruby's @companies order).
    pub(crate) fn g1817_corp_companies(&self, corp: &str) -> Vec<String> {
        let me = EntityId::corporation(corp);
        self.g17()
            .companies
            .iter()
            .filter(|s| self.g1817_co_idx(s).map_or(false, |i| !self.companies[i].closed && self.companies[i].owner == me))
            .cloned()
            .collect()
    }

    /// Tracker#lay_tile's `tile_income` payouts.
    fn g1817_tile_income(&mut self, entity: &Ent, spender: &str, terrain: &[String]) {
        let order = self.g17().companies.clone();
        for co in order {
            let Some(i) = self.g1817_co_idx(&co) else { continue };
            if self.companies[i].closed {
                continue;
            }
            let Some(owner) = self.companies[i].owner.corp_sym().map(str::to_string) else { continue };
            for a in super::abilities::abilities_of(self.fam17().company_abilities, &co) {
                if a.kind != "tile_income" {
                    continue;
                }
                if !a.terrain.is_empty() {
                    let n = terrain.iter().filter(|t| t.as_str() == a.terrain).count() as i32;
                    if n == 0 {
                        continue;
                    }
                    let layer = match entity {
                        Ent::Corp(c) => Some(c.clone()),
                        Ent::Company(c) => Some(c.clone()),
                        _ => None,
                    };
                    if a.owner_only && layer.as_deref() != Some(owner.as_str()) && spender != owner {
                        continue;
                    }
                    self.g1817_spend(&EntityId::bank(), a.income * n, &EntityId::corporation(&owner));
                } else {
                    self.g1817_spend(&EntityId::bank(), a.income, &EntityId::corporation(&owner));
                }
            }
        }
    }

    /// Ruby `Hex#lay`: the new tile, its instance id, and the tokens moved to
    /// the cities that take over the old cities' exits.
    pub(crate) fn g1817_hex_lay(&mut self, hi: usize, def: &TileDef, rotation: u8, instance: &str) -> Result<(), GameError> {
        let old = self.hexes[hi].tile.clone();
        let mut new_tile = BaseGame::tile_from_def(def, rotation);
        new_tile.id = instance.to_string();
        new_tile.name = def.name.clone();
        let map = g1817_city_map(&old, &new_tile);
        let get_slot = |city: &crate::graph::City, cheater: bool| -> usize {
            if cheater {
                return city.tokens.len();
            }
            (0..city.tokens.len()).find(|&i| city.tokens[i].is_none()).unwrap_or(city.tokens.len())
        };
        if old.cities.len() == 1 && map.len() == 1 {
            if let Some(nc) = map[0] {
                for (idx, t) in old.cities[0].tokens.iter().enumerate() {
                    let Some(t) = t else { continue };
                    let cheater = idx >= old.cities[0].slots as usize;
                    let city = &mut new_tile.cities[nc];
                    let slot = get_slot(city, cheater);
                    while city.tokens.len() <= slot {
                        city.tokens.push(None);
                    }
                    city.tokens[slot] = Some(t.clone());
                }
                let ex = old.cities[0].extra_tokens.clone();
                new_tile.cities[nc].extra_tokens.extend(ex);
            }
        } else if old.cities.len() > 1 {
            // move_tokens_to_new_tile_multi_city!: per new city (first old
            // city's order), its tokens; cheater past the normal slots
            let mut order: Vec<usize> = Vec::new();
            let mut per: Vec<Vec<crate::entities::Token>> = vec![Vec::new(); new_tile.cities.len()];
            for (oi, m) in map.iter().enumerate() {
                let toks: Vec<crate::entities::Token> = old.cities[oi].tokens.iter().flatten().cloned().collect();
                match m {
                    Some(nc) => {
                        if !order.contains(nc) {
                            order.push(*nc);
                        }
                        per[*nc].extend(toks);
                    }
                    None if toks.is_empty() => {}
                    None => return err(format!("No city found on new tile {instance}")),
                }
            }
            for nc in order {
                let toks = std::mem::take(&mut per[nc]);
                for (index, t) in toks.into_iter().enumerate() {
                    let city = &mut new_tile.cities[nc];
                    let cheater = index >= city.slots as usize;
                    let slot = get_slot(city, cheater);
                    while city.tokens.len() <= slot {
                        city.tokens.push(None);
                    }
                    city.tokens[slot] = Some(t);
                }
            }
            for (oi, m) in map.iter().enumerate() {
                if let Some(nc) = m {
                    let ex = old.cities[oi].extra_tokens.clone();
                    new_tile.cities[*nc].extra_tokens.extend(ex);
                }
            }
        }
        self.hexes[hi].tile = new_tile;
        self.clear_graph_cache();
        Ok(())
    }

    /// Whether hex `hex` carries assignment `what` (mine, ranch, bridge).
    pub(crate) fn g1817_assigned(&self, hex: &str, what: &str) -> bool {
        self.g17().assignments.get(hex).map_or(false, |v| v.iter().any(|x| x == what))
    }

    fn g1817_assign_hex(&mut self, hex: &str, what: &str) {
        let v = self.g17m().assignments.entry(hex.to_string()).or_default();
        if !v.iter().any(|x| x == what) {
            v.push(what.to_string());
        }
    }

    // -----------------------------------------------------------------------
    // SpecialTrack
    // -----------------------------------------------------------------------

    pub(crate) fn g1817_special_track_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Company(co) = ent else { return vec![] };
        if self.g1817_track_ability(co).is_some() {
            vec!["lay_tile", "pass"]
        } else {
            vec![]
        }
    }

    /// G1817 SpecialTrack#process_lay_tile (consume_tile_lay: the lay uses
    /// the corporation's slot), then the mine / ranch markers, the Pittsburgh
    /// private clearing the ranches next door; `ability.use!`.
    pub(crate) fn g1817_special_track_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Company(co) = ent else { return err("SpecialTrack: not a company") };
        let co = co.clone();
        match action {
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                if self.g1817_track_ability(&co).is_none() {
                    return err(format!("{co} has no tile lay now"));
                }
                let corp = self.g1817_company_corp(&co).ok_or_else(|| GameError::new("no owner"))?;
                let hi = *self.hex_idx.get(hex_id.as_str()).ok_or_else(|| GameError::new(format!("Unknown hex {hex_id}")))?;
                self.g1817_lay_tile_action(&Ent::Company(co.clone()), &corp, hi, tile_id, *rotation)?;
                let fam = self.fam17();
                if self.g17().pittsburgh_private.as_deref() == Some(co.as_str()) {
                    let nbs: Vec<usize> = self.g1817_neighbors().get(&hi).map(|m| m.values().copied().collect()).unwrap_or_default();
                    for n in nbs {
                        let id = self.hexes[n].id.clone();
                        if let Some(v) = self.g17m().assignments.get_mut(&id) {
                            v.retain(|x| x != "ranch");
                        }
                    }
                } else if fam.mine_companies.contains(&co.as_str()) {
                    self.g1817_assign_hex(hex_id, "mine");
                } else if fam.ranch_companies.contains(&co.as_str()) {
                    self.g1817_assign_hex(hex_id, "ranch");
                }
                self.g17m().assignments.retain(|_, v| !v.is_empty());
                self.g1817_use_ability(&co, "tile_lay");
                Ok(())
            }
            Action::Pass { .. } => err(format!("Not {co}'s turn")),
            _ => err(format!("SpecialTrack cannot process {}", action.action_type())),
        }
    }

    // -----------------------------------------------------------------------
    // Assign (bridges)
    // -----------------------------------------------------------------------

    /// `@game.abilities(company, :assign_hexes)` (`when:
    /// 'owning_corp_or_turn'`: its corporation's turn of an operating round).
    pub(crate) fn g1817_assign_ability(&self, co: &str) -> Option<&'static AbilityDef> {
        let a = self.g1817_company_ability(co, "assign_hexes")?;
        let corp = self.g1817_company_corp(co)?;
        if self.r17().kind != super::RoundKind::Operating || self.or17().current_operator.as_deref() != Some(corp.as_str()) {
            return None;
        }
        Some(a)
    }

    pub(crate) fn g1817_assign_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Company(co) = ent else { return vec![] };
        if self.g1817_assign_ability(co).is_some() {
            vec!["assign"]
        } else {
            vec![]
        }
    }

    /// G1817 Assign#process_assign: a bridge on the target hex.
    pub(crate) fn g1817_assign_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Company(co) = ent else { return err("Assign: not a company") };
        let Action::Assign { target, .. } = action else {
            return err(format!("Assign cannot process {}", action.action_type()));
        };
        let co = co.clone();
        if self.g1817_assign_ability(&co).is_none() {
            return err(format!("Could not assign {co} to {target}; :assign_hexes ability not found"));
        }
        if !self.hex_idx.contains_key(target.as_str()) {
            return err(format!("Invalid target {target}"));
        }
        if co == "UBC" || co == "OBC" {
            if self.g1817_assigned(target, "bridge") {
                return err(format!("Bridge already on {target}"));
            }
            self.g1817_assign_hex(target, "bridge");
            self.g1817_use_ability(&co, "assign_hexes");
        }
        Ok(())
    }

    /// The stops of a hex the router prices: whether a node is on a bridged
    /// hex (+$10 a stop).
    pub(crate) fn g1817_bridged(&self, hi: usize) -> bool {
        self.g1817_assigned(&self.hexes[hi].id, "bridge")
    }

    /// Whether a node is a city tokened by `corp` (modern trains).
    pub(crate) fn g1817_node_tokened(&self, hi: usize, kind: NodeKind, index: usize, corp: &str) -> bool {
        kind == NodeKind::City && self.hexes[hi].tile.cities.get(index).map_or(false, |c| c.tokened_by(corp))
    }
}
