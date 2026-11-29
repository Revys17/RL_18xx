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
