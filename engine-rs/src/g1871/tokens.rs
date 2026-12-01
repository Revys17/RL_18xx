//! Station tokens (mechanisms B): Engine::Step::Token with Tokener
//! (`can_place_token?`, `place_token`, `check_connected`), City#tokenable? /
//! #place_token with Ruby's positional reservations (`G1871State::
//! city_reservations`) — docs/RUST_PORT_1817_1871_1846.md §13. Adapted from
//! `g1846/tokens.rs` (copied, not shared): 1871 has no token ability, no
//! teleport and no tile-level reservation; its corporations' tokens cost $0
//! (the home) and $80, the PEIR's five $0 tokens all start on the map, and
//! the neutral token fills Malpeque Shipyard (G11).

use crate::actions::GameError;
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::graph::{Node, NodeKind};
use super::{err, Ent};

impl BaseGame {
    /// The hex a PlaceToken action names (`__tile:<instance>`: a laid tile's
    /// instance, else the preprinted tile named after its hex).
    pub(crate) fn g1871_resolve_hex(&self, hex_id: &str) -> Result<String, GameError> {
        if let Some(inst) = hex_id.strip_prefix("__tile:") {
            if let Some(h) = self.hexes.iter().find(|h| h.tile.id == inst) {
                return Ok(h.id.clone());
            }
            let base = inst.rsplit_once('-').map_or(inst, |(b, _)| b);
            if let Some(h) = self.hexes.iter().find(|h| h.id == base && !super::track::tile_laid(&h.tile)) {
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
    pub(crate) fn g1871_next_token(&self, corp: &str) -> Option<usize> {
        let ci = self.g1871_ci(corp);
        self.corporations[ci].tokens.iter().position(|t| !t.used && (t.token_type.is_empty() || t.token_type == "normal"))
    }

    /// City#tokenable?(corp, free:, tokens: [a token of `price`]): a slot (its
    /// reservation or an open one), the cash unless free, no token of the
    /// corporation on the tile.
    pub(crate) fn g1871_city_tokenable_with(&self, corp: &str, hi: usize, ci: usize, free: bool, price: i32) -> Result<(), String> {
        if self.g1871_get_slot(hi, ci, corp).is_none() {
            return Err(format!("{corp} cannot lay token - no token slots available on {}", self.hexes[hi].id));
        }
        if !free && price > self.corporations[self.g1871_ci(corp)].cash {
            return Err(format!("{corp} cannot lay token - cannot afford token on {}", self.hexes[hi].id));
        }
        if self.hexes[hi].tile.cities.iter().any(|c| c.tokens.iter().flatten().any(|t| t.corporation_id == corp)) {
            return Err(format!("{corp} cannot lay token - already has a token on {}", self.hexes[hi].id));
        }
        Ok(())
    }

    /// `node.tokenable?(corporation, free:)` with `tokens_by_type` (an
    /// unused token; with an explicit `tokens:` list Ruby's swap asks the
    /// same of the branch's next token).
    pub(crate) fn g1871_city_tokenable(&self, corp: &str, hi: usize, ci: usize, free: bool) -> bool {
        let Some(t) = self.g1871_next_token(corp) else { return false };
        let price = self.corporations[self.g1871_ci(corp)].tokens[t].price;
        self.g1871_city_tokenable_with(corp, hi, ci, free, price).is_ok()
    }

    /// Tokener#min_token_price (no 1871 token ability): the next token's.
    pub(crate) fn g1871_min_token_price(&self, corp: &str) -> Option<i32> {
        let t = self.g1871_next_token(corp)?;
        Some(self.corporations[self.g1871_ci(corp)].tokens[t].price)
    }

    /// Tokener#can_place_token?: the current operator, not yet this turn, a
    /// token, its price in cash, the graph's `can_token?` (cached).
    pub(crate) fn g1871_can_place_token(&self, corp: &str) -> bool {
        if self.g1871_or_entity().as_deref() != Some(corp) || self.or71().tokened {
            return false;
        }
        let Some(min) = self.g1871_min_token_price(corp) else { return false };
        if min > self.corporations[self.g1871_ci(corp)].cash {
            return false;
        }
        self.g1871_can_token(corp)
    }

    /// Engine::Step::Token#actions.
    pub(crate) fn g1871_token_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match ent {
            Ent::Corp(c) if self.g1871_can_place_token(c) => vec!["place_token", "pass"],
            _ => vec![],
        }
    }

    /// Engine::Step::Token#process_place_token: the hex reachable
    /// (`tokener_available_hex`: the kept compute's paths), `place_token`,
    /// the step passed.
    pub(crate) fn g1871_token_process(&mut self, i: usize, ent: &Ent, hex_id: &str, ci: usize) -> Result<(), GameError> {
        let Ent::Corp(corp) = ent else { return err("Token: not a corporation") };
        let corp = corp.clone();
        let hex = self.g1871_resolve_hex(hex_id)?;
        let hi = self.hex_idx[&hex];
        let reachable = self.g1871_rb_graph(&corp).connected_paths.iter().any(|(h, _)| *h == hi);
        if !reachable {
            return err(format!("{corp} cannot place token in City {ci} on hex {hex}"));
        }
        self.g1871_place_token(&corp, hi, ci)?;
        self.g1871_step_pass(i);
        Ok(())
    }

    /// Tokener#place_token(entity, city, token): `check_connected` (the kept
    /// compute's nodes), not yet this turn, the token unused, City#place_token
    /// (tokenable: a slot, the cash, none of the corporation's on the tile),
    /// the price paid, `tokened`, `Graph#clear`.
    pub(crate) fn g1871_place_token(&mut self, corp: &str, hi: usize, ci: usize) -> Result<(), GameError> {
        if ci >= self.hexes[hi].tile.cities.len() {
            return err(format!("{} has no city {ci}", self.hexes[hi].id));
        }
        let g = self.g1871_rb_graph(corp);
        if !g.connected_nodes.contains(&Node { hex: hi, kind: NodeKind::City, index: ci }) {
            return err(format!("Cannot place token on {} because it is not connected", self.hexes[hi].id));
        }
        if self.or71().tokened {
            return err("Token already placed this turn");
        }
        let Some(idx) = self.g1871_next_token(corp) else {
            return err(format!("{corp} cannot lay token - has no tokens left"));
        };
        let cix = self.g1871_ci(corp);
        let price = self.corporations[cix].tokens[idx].price;
        let free = price <= 0;
        if let Err(e) = self.g1871_city_tokenable_with(corp, hi, ci, free, price) {
            return err(e);
        }
        self.g1871_put_token(corp, idx, hi, ci)?;
        if !free {
            self.g1871_spend(&EntityId::corporation(corp), &EntityId::bank(), price, None)?;
        }
        self.or71m().tokened = true;
        self.g1871_graph_clear();
        Ok(())
    }

    /// City#place_token's placement: the token into `get_slot`, the
    /// corporation's reservation there consumed (`remove_reservation!`).
    pub(crate) fn g1871_put_token(&mut self, corp: &str, token_idx: usize, hi: usize, ci: usize) -> Result<(), GameError> {
        let slot = self
            .g1871_get_slot(hi, ci, corp)
            .ok_or_else(|| GameError::new(format!("{corp} cannot lay token - no token slots available")))?;
        let hex_id = self.hexes[hi].id.clone();
        let cix = self.g1871_ci(corp);
        self.corporations[cix].tokens[token_idx].used = true;
        self.corporations[cix].tokens[token_idx].city_hex_id = hex_id.clone();
        let tok = self.corporations[cix].tokens[token_idx].clone();
        let city = &mut self.hexes[hi].tile.cities[ci];
        while city.tokens.len() <= slot {
            city.tokens.push(None);
        }
        city.tokens[slot] = Some(tok);
        if let Some(v) = self.g71m().city_reservations.get_mut(&format!("{hex_id}#{ci}")) {
            if let Some(pos) = v.iter().position(|r| r.as_deref() == Some(corp)) {
                v[pos] = None;
            }
        }
        Ok(())
    }
}
