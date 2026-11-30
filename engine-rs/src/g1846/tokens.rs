//! 1846 station tokens (adapted from `g1822::tokens`): City#get_slot /
//! place_token with Ruby's positional reservation model, `init_hexes`'
//! reservations (the corporations' homes, then the reservation abilities:
//! PRR's E11, B&O's H12, ERIE's D20 second slot, IC's I5, C&WI's Chicago
//! slot), their teardown, and the home tokens the setup places (the removed
//! GREEN corporations' blocking tokens, the minors'). The operating round's
//! stage adds the Token / SpecialToken steps, teleports and the
//! reservations' removal at phase IV.

use crate::actions::GameError;
use crate::game::BaseGame;

use super::abilities::AbilityDef;

pub(crate) fn res_key(hex: &str, city: usize) -> String {
    format!("{hex}#{city}")
}

impl BaseGame {
    pub(crate) fn g1846_city_res(&self, hex: &str, city: usize) -> Vec<Option<String>> {
        self.g46().city_reservations.get(&res_key(hex, city)).cloned().unwrap_or_default()
    }

    /// Tile#add_reservation!(entity, city, slot): a single-city tile
    /// reserves its city; the slot is `get_slot` unless given; `@reservations
    /// .insert(slot, entity)` (padding with nil past the end). With no city,
    /// a tile-level reservation.
    pub(crate) fn g1846_add_reservation(&mut self, hex: &str, city: Option<usize>, slot: Option<usize>, ent: &str) {
        let Some(&hi) = self.hex_idx.get(hex) else { return };
        let n = self.hexes[hi].tile.cities.len();
        let city = if n == 1 { Some(0) } else { city };
        match city {
            Some(c) if c < n => {
                let slot = slot.or_else(|| self.g1846_get_slot(hi, c, ent));
                let Some(slot) = slot else {
                    self.g46m().tile_reservations.entry(hex.to_string()).or_default().push(ent.to_string());
                    return;
                };
                let v = self.g46m().city_reservations.entry(res_key(hex, c)).or_default();
                while v.len() < slot {
                    v.push(None);
                }
                v.insert(slot, Some(ent.to_string()));
            }
            _ => self.g46m().tile_reservations.entry(hex.to_string()).or_default().push(ent.to_string()),
        }
    }

    /// init_hexes' reservations: `reservation_corporations` (every
    /// corporation of CORPORATIONS, the minors not) at their homes (`city:`
    /// nil), then `(corporations + companies)`' reservation abilities
    /// (`city: ability.city.to_i`, `slot: ability.slot.to_i`), each hex's in
    /// that order.
    pub(crate) fn g1846_init_reservations(&mut self) {
        let fam = self.fam46();
        let mut by_hex: Vec<(String, Option<usize>, Option<usize>, String)> = Vec::new();
        let corp_defs = self.title_def().corporations();
        for cd in corp_defs.iter().filter(|c| !fam.minors.contains(&c.sym)) {
            by_hex.push((cd.home_hex.to_string(), None, None, cd.sym.to_string()));
        }
        for cd in corp_defs.iter().filter(|c| !fam.minors.contains(&c.sym)) {
            for a in fam.corporation_abilities_of(cd.sym) {
                if a.kind == "reservation" {
                    by_hex.push((
                        a.hex.to_string(),
                        Some(a.city.unwrap_or(0) as usize),
                        Some(a.slot.unwrap_or(0) as usize),
                        cd.sym.to_string(),
                    ));
                }
            }
        }
        for co in (fam.companies)() {
            for a in fam.company_abilities_of(co.sym) {
                if a.kind == "reservation" {
                    by_hex.push((
                        a.hex.to_string(),
                        Some(a.city.unwrap_or(0) as usize),
                        Some(a.slot.unwrap_or(0) as usize),
                        co.sym.to_string(),
                    ));
                }
            }
        }
        // (Ruby walks the hexes in map order and applies each hex's list in
        // insertion order; the lists of different hexes don't interact.)
        let hexes: Vec<String> = self.hexes.iter().map(|h| h.id.clone()).collect();
        for h in hexes {
            for (hex, city, slot, ent) in by_hex.iter().filter(|r| r.0 == h) {
                self.g1846_add_reservation(hex, *city, *slot, ent);
            }
        }
    }

    /// Ability::Reservation#teardown: `tile.cities[@city]
    /// .remove_reservation!(owner)` (the slot becomes nil).
    pub(crate) fn g1846_teardown_reservation(&mut self, owner: &str, a: &AbilityDef) {
        let key = res_key(a.hex, a.city.unwrap_or(0) as usize);
        if let Some(v) = self.g46m().city_reservations.get_mut(&key) {
            if let Some(pos) = v.iter().position(|r| r.as_deref() == Some(owner)) {
                v[pos] = None;
            }
        }
    }

    /// City#place_token's `remove_reservation!` (the slot becomes nil) and
    /// `tile.reservations.delete`.
    pub(crate) fn g1846_consume_reservation(&mut self, hex: &str, city: usize, corp: &str) {
        let st = self.g46m();
        if let Some(v) = st.city_reservations.get_mut(&res_key(hex, city)) {
            if let Some(pos) = v.iter().position(|r| r.as_deref() == Some(corp)) {
                v[pos] = None;
            }
        }
        if let Some(v) = st.tile_reservations.get_mut(hex) {
            v.retain(|r| r != corp);
        }
    }

    /// City#get_slot(corporation): its reservation, else the first open
    /// slot (no token, no reservation).
    pub(crate) fn g1846_get_slot(&self, hi: usize, ci: usize, corp: &str) -> Option<usize> {
        let hex = &self.hexes[hi];
        let city = &hex.tile.cities[ci];
        let res = self.g1846_city_res(&hex.id, ci);
        let reservation = res.iter().position(|r| r.as_deref() == Some(corp));
        let open = (0..city.tokens.len()).find(|&i| city.tokens[i].is_none() && res.get(i).map_or(true, |r| r.is_none()));
        reservation.or(open)
    }

    /// Put the corporation's token `token_idx` into city (hi, ci)
    /// (City#exchange_token: `get_slot`) and consume the reservation.
    pub(crate) fn g1846_put_token(&mut self, corp: &str, token_idx: usize, hi: usize, ci: usize) -> Result<(), GameError> {
        let slot = self
            .g1846_get_slot(hi, ci, corp)
            .ok_or_else(|| GameError::new(format!("{corp} cannot lay token - no token slots available")))?;
        let hex_id = self.hexes[hi].id.clone();
        let cix = self.g1846_ci(corp);
        let mut tok = self.corporations[cix].tokens[token_idx].clone();
        tok.used = true;
        tok.city_hex_id = hex_id.clone();
        self.corporations[cix].tokens[token_idx].used = true;
        self.corporations[cix].tokens[token_idx].city_hex_id = hex_id.clone();
        let city = &mut self.hexes[hi].tile.cities[ci];
        while city.tokens.len() <= slot {
            city.tokens.push(None);
        }
        city.tokens[slot] = Some(tok);
        self.g1846_consume_reservation(&hex_id, ci, corp);
        self.clear_graph_cache();
        Ok(())
    }

    /// Game::Base#place_home_token for a corporation whose home is a
    /// single-city tile with paths (every 1846 home): the city it reserves,
    /// else the first; its first unused token (the free home token).
    pub(crate) fn g1846_place_home_token(&mut self, corp: &str) {
        let cix = self.g1846_ci(corp);
        if self.corporations[cix].tokens.first().map_or(true, |t| t.used) {
            return;
        }
        let Some(token_idx) = self.corporations[cix].tokens.iter().position(|t| !t.used) else { return };
        let home = self.title_def().corporations().iter().find(|c| c.sym == corp).map(|c| c.home_hex).unwrap_or("");
        let Some(&hi) = self.hex_idx.get(home) else { return };
        let ncities = self.hexes[hi].tile.cities.len();
        let ci = (0..ncities)
            .find(|&c| self.g1846_city_res(home, c).iter().any(|r| r.as_deref() == Some(corp)))
            .unwrap_or(0);
        if ncities == 0 {
            return;
        }
        let _ = self.g1846_put_token(corp, token_idx, hi, ci);
    }
}

// ---------------------------------------------------------------------------
// The operating round: Tokener (TrackAndToken's token half), SpecialToken
// (C&WI), the minors' tokens bought with them
// ---------------------------------------------------------------------------

use crate::actions::Action;
use crate::entities::EntityId;

use super::abil::AbilRef;
use super::graph::{Node, NodeKind};
use super::{err, Ent};

impl BaseGame {
    /// The hex a PlaceToken action names (`__tile:<instance>`: a laid tile's
    /// instance, else the preprinted tile named after its hex).
    pub(crate) fn g1846_resolve_hex(&self, hex_id: &str) -> Result<String, GameError> {
        if let Some(inst) = hex_id.strip_prefix("__tile:") {
            if let Some(h) = self.hexes.iter().find(|h| h.tile.id == inst) {
                return Ok(h.id.clone());
            }
            let base = inst.split('-').next().unwrap_or(inst);
            if let Some(h) = self.hexes.iter().find(|h| h.id == base && !super::track::tile_laid(&h.tile)) {
                return Ok(h.id.clone());
            }
            return err(format!("No hex with tile {inst}"));
        }
        if self.hex_idx.contains_key(hex_id) {
            return Ok(hex_id.to_string());
        }
        err(format!("No hex {hex_id}"))
    }

    /// The corporation's first unused normal token (`find_token_by_type`).
    pub(crate) fn g1846_next_token(&self, corp: &str) -> Option<usize> {
        let ci = self.g1846_ci(corp);
        self.corporations[ci].tokens.iter().position(|t| !t.used && (t.token_type.is_empty() || t.token_type == "normal"))
    }

    /// City#tokenable?(corp, free:, tokens: [token of `price`]): a slot
    /// (its reservation or an open one), the cash unless free, no token of
    /// the corporation on the tile (1846 has no tile-level reservation
    /// blocking).
    pub(crate) fn g1846_city_tokenable_with(&self, corp: &str, hi: usize, ci: usize, free: bool, price: i32) -> Result<(), String> {
        if self.g1846_get_slot(hi, ci, corp).is_none() {
            return Err(format!("{corp} cannot lay token - no token slots available on {}", self.hexes[hi].id));
        }
        if !free && price > self.corporations[self.g1846_ci(corp)].cash {
            return Err(format!("{corp} cannot lay token - cannot afford token on {}", self.hexes[hi].id));
        }
        if self.hexes[hi].tile.cities.iter().any(|c| c.tokens.iter().flatten().any(|t| t.corporation_id == corp)) {
            return Err(format!("{corp} cannot lay token - already has a token on {}", self.hexes[hi].id));
        }
        Ok(())
    }

    /// `node.tokenable?(corporation, free: true)` with its `tokens_by_type`
    /// (Graph#can_token?): an unused token and a slot on a tile without its
    /// token.
    pub(crate) fn g1846_city_tokenable(&self, corp: &str, hi: usize, ci: usize, free: bool) -> bool {
        let Some(t) = self.g1846_next_token(corp) else { return false };
        let price = self.corporations[self.g1846_ci(corp)].tokens[t].price;
        self.g1846_city_tokenable_with(corp, hi, ci, free, price).is_ok()
    }

    /// Tokener#min_token_price: the next token's price and every token
    /// ability's price and teleport price (C&WI's $0 when owned).
    pub(crate) fn g1846_min_token_price(&self, corp: &str) -> Option<i32> {
        let t = self.g1846_next_token(corp)?;
        let mut prices = vec![self.corporations[self.g1846_ci(corp)].tokens[t].price];
        for a in self.g1846_abilities(&Ent::Corp(corp.to_string()), "token") {
            if let Some(p) = a.def.price {
                prices.push(p as i32);
            }
            if let Some(p) = a.def.teleport_price {
                prices.push(p as i32);
            }
        }
        prices.into_iter().min()
    }

    /// TrackAndToken#can_place_token? (Tokener's, and not yet this turn).
    pub(crate) fn g1846_tt_can_place_token(&self, corp: &str) -> bool {
        if self.or46().tokened || self.or46().tt_tokened {
            return false;
        }
        let Some(min) = self.g1846_min_token_price(corp) else { return false };
        if min > self.g1846_track_buying_power(corp) {
            return false;
        }
        self.g1846_can_token(corp)
    }

    /// Tokener#adjust_token_price_ability!: the first of the corporation's
    /// token abilities for this hex and city — a company's (C&WI) gives a
    /// new $0 token (`Token.new(entity)`, the action's token, nil when the
    /// corporation has none left, replaced), the corporation's own its
    /// reserved price when reachable, else its teleport price. Returns (the
    /// token index, its price, the ability), None for no token at all.
    fn g1846_adjust_token_price(&mut self, corp: &str, hi: usize, ci: usize, token: Option<usize>) -> Option<(usize, i32, Option<AbilRef>)> {
        let hex = self.hexes[hi].id.clone();
        let reachable = self.g1846_rb_graph(corp).connected_paths.iter().any(|(h, _)| *h == hi);
        let cix = self.g1846_ci(corp);
        for a in self.g1846_abilities(&Ent::Corp(corp.to_string()), "token") {
            if !a.def.hexes.is_empty() && !a.def.hexes.contains(&hex.as_str()) {
                continue;
            }
            if let Some(c) = a.def.city {
                if c as usize != ci {
                    continue;
                }
            }
            let idx = if a.company {
                // a new token for the corporation (`entity.tokens << token`)
                self.corporations[cix].tokens.push(crate::entities::Token::new(corp.to_string(), 0));
                self.corporations[cix].tokens.len() - 1
            } else {
                token?
            };
            let mut price = self.corporations[cix].tokens[idx].price;
            if let Some(tp) = a.def.teleport_price {
                price = tp as i32;
            }
            if reachable {
                if let Some(p) = a.def.price {
                    price = p as i32;
                }
            }
            self.corporations[cix].tokens[idx].price = price;
            return Some((idx, price, Some(a)));
        }
        let t = token?;
        let price = self.corporations[cix].tokens[t].price;
        Some((t, price, None))
    }

    /// Tokener#place_token(entity, city, token, connected:, special_ability:).
    pub(crate) fn g1846_place_token(
        &mut self,
        corp: &str,
        hi: usize,
        ci: usize,
        special: Option<&AbilRef>,
        connected: bool,
    ) -> Result<(), GameError> {
        if ci >= self.hexes[hi].tile.cities.len() {
            return err(format!("{} has no city {ci}", self.hexes[hi].id));
        }
        let extra_action = special.map_or(false, |a| a.def.extra_action);
        if connected {
            // check_connected: the kept compute's connected nodes
            let g = self.g1846_rb_graph(corp);
            if !g.connected_nodes.contains(&Node { hex: hi, kind: NodeKind::City, index: ci }) {
                return err(format!("Cannot place token on {} because it is not connected", self.hexes[hi].id));
            }
        }
        if let Some(a) = special {
            if let Some(c) = a.def.city {
                if c as usize != ci {
                    return err(format!("{} can only place token on {} city {c}, not on city {ci}", a.owner, self.hexes[hi].id));
                }
            }
        }
        if !extra_action && self.or46().tokened {
            return err("Token already placed this turn");
        }
        let token = self.g1846_next_token(corp);
        let Some((idx, price, ability)) = self.g1846_adjust_token_price(corp, hi, ci, token) else {
            return err(format!("{corp} cannot lay token - has no tokens left"));
        };
        if let Some(a) = &ability {
            // entity.remove_ability(ability): only a corporation's own goes
            if !a.company {
                self.g1846_remove_ability(a);
            }
        }
        let free = price <= 0;
        if let Err(e) = self.g1846_city_tokenable_with(corp, hi, ci, free, price) {
            return err(e);
        }
        self.g1846_put_token(corp, idx, hi, ci)?;
        if !free {
            self.g1846_spend(&EntityId::corporation(corp), price, &EntityId::bank())?;
        }
        if !extra_action {
            self.or46m().tokened = true;
        }
        self.g1846_graph_clear();
        Ok(())
    }

    // -- SpecialToken (C&WI) ----------------------------------------------------

    /// SpecialToken#ability(company): its token ability now.
    pub(crate) fn g1846_special_token_ability(&self, co: &str) -> Option<AbilRef> {
        self.g1846_abilities(&Ent::Company(co.to_string()), "token").into_iter().next()
    }

    pub(crate) fn g1846_special_token_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Company(co) = ent else { return vec![] };
        // available_tokens: a new token (no `from_owner`)
        if self.g1846_special_token_ability(co).is_some() && self.g1846_company_corp(co).is_some() {
            vec!["place_token"]
        } else {
            vec![]
        }
    }

    /// SpecialToken#process_place_token: a hex the ability names, not
    /// connected, then the ability is used.
    pub(crate) fn g1846_special_token_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Company(co) = ent else { return err("SpecialToken: not a company") };
        let co = co.clone();
        let Action::PlaceToken { hex_id, city_index, .. } = action else {
            return err(format!("SpecialToken cannot process {}", action.action_type()));
        };
        let Some(a) = self.g1846_special_token_ability(&co) else { return err(format!("{co} has no token ability")) };
        let hex = self.g1846_resolve_hex(hex_id)?;
        if !a.def.hexes.is_empty() && !a.def.hexes.contains(&hex.as_str()) {
            return err(format!("Cannot place token on {hex}"));
        }
        let corp = self.g1846_company_corp(&co).ok_or_else(|| GameError::new(format!("{co} has no corporation")))?;
        let hi = self.hex_idx[&hex];
        self.g1846_place_token(&corp, hi, *city_index as usize, Some(&a), false)?;
        self.g1846_use_ability(&a);
        Ok(())
    }

    /// G1846 BuyCompany: a minor's token to its buyer — swapped for a new
    /// token of the buyer unless the buyer already has one in that city
    /// (then the minor's simply leaves).
    pub(crate) fn g1846_minor_token_to(&mut self, minor: &str, corp: &str) {
        let mi = self.g1846_ci(minor);
        let Some(t) = self.corporations[mi].tokens.first().cloned() else { return };
        if !t.used {
            return;
        }
        let Some(&hi) = self.hex_idx.get(t.city_hex_id.as_str()) else { return };
        let Some(ci) = self.hexes[hi].tile.cities.iter().position(|c| c.tokens.iter().flatten().any(|x| x.corporation_id == minor)) else {
            return;
        };
        let gained = !self.hexes[hi].tile.cities[ci].tokens.iter().flatten().any(|x| x.corporation_id == corp);
        // remove! the minor's token
        for slot in self.hexes[hi].tile.cities[ci].tokens.iter_mut() {
            if slot.as_ref().map_or(false, |x| x.corporation_id == minor) {
                *slot = None;
            }
        }
        self.corporations[mi].tokens[0].used = false;
        self.corporations[mi].tokens[0].city_hex_id.clear();
        if gained {
            // `Token#swap!` places the new token if the city takes it;
            // `entity.tokens << token` either way
            let tokenable = self.g1846_city_tokenable_with(corp, hi, ci, true, 0).is_ok();
            let cix = self.g1846_ci(corp);
            let mut nt = t.clone();
            nt.corporation_id = corp.to_string();
            nt.price = 0;
            nt.used = false;
            nt.city_hex_id.clear();
            nt.token_type = "normal".to_string();
            self.corporations[cix].tokens.push(nt);
            let idx = self.corporations[cix].tokens.len() - 1;
            if tokenable {
                let _ = self.g1846_put_token(corp, idx, hi, ci);
            }
        }
        self.clear_graph_cache();
    }
}
