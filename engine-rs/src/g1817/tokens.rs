//! `Engine::Step::Token` (Tokener) for 1817: one token a turn into a city
//! the corporation's graph reaches, free (1817's tokens are bought at
//! sizing and conversion, `$50` each, so placing one costs nothing), into
//! the city's first open slot (docs/RUST_PORT_1817_1871_1846.md §1.2
//! mechanism 7).

use crate::actions::{Action, GameError};
use crate::game::BaseGame;

use super::graph::{Node, NodeKind};
use super::{err, Ent};

impl BaseGame {
    /// Tokener#can_place_token?: not yet this turn, an unused token, and
    /// the graph's `can_token?` (some connected city the corporation could
    /// token for free).
    pub(crate) fn g1817_can_place_token(&self, corp: &str) -> bool {
        if self.or17().tokened {
            return false;
        }
        let ci = self.g1817_ci(corp);
        if !self.corporations[ci].tokens.iter().any(|t| !t.used) {
            return false;
        }
        // Graph#can_token? (cached until the next Graph#clear)
        if let Some(b) = self.g17().rb_tokens.get(corp) {
            return b;
        }
        let g = self.g1817_graph(corp);
        let b = g
            .connected_nodes
            .iter()
            .any(|n| n.kind == NodeKind::City && self.g1817_city_tokenable(corp, n.hex, n.index));
        self.g17().rb_tokens.insert(corp, b);
        if !b {
            // a compute that found nothing ran to its end: the connected
            // sets and route_info stored
            self.g1817_note_compute(corp, std::sync::Arc::new(g));
        }
        b
    }

    pub(crate) fn g1817_token_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1817_or_entity().as_deref() != Some(c.as_str()) || !self.g1817_can_place_token(c) {
            return vec![];
        }
        vec!["place_token", "pass"]
    }

    /// Token#process_place_token: the hex must be reachable
    /// (`reachable_hexes`: a walked path on it), the city connected
    /// (`check_connected`) and tokenable; then the step passes.
    pub(crate) fn g1817_token_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Token: not a corporation") };
        let c = c.clone();
        match action {
            Action::PlaceToken { hex_id, city_index, .. } => {
                let hex = self.g1817_resolve_hex(hex_id)?;
                let hi = self.hex_idx[&hex];
                let ci = *city_index as usize;
                if ci >= self.hexes[hi].tile.cities.len() {
                    return err(format!("{hex} has no city {ci}"));
                }
                // available_hex (reachable_hexes) and check_connected
                // (connected_nodes): the kept compute
                let g = self.g1817_rb_graph(&c);
                if !g.connected_paths.iter().any(|(h, _)| *h == hi) {
                    return err(format!("{c} cannot place token in City {hex}-{ci} on hex {hex}"));
                }
                if !g.connected_nodes.contains(&Node { hex: hi, kind: NodeKind::City, index: ci }) {
                    return err(format!("Cannot place token on {hex} because it is not connected"));
                }
                if self.or17().tokened {
                    return err("Token already placed this turn");
                }
                if !self.g1817_city_tokenable(&c, hi, ci) {
                    return err(format!("{c} cannot lay token on {hex}"));
                }
                self.g1817_put_token(&c, hi, ci)?;
                self.or17m().tokened = true;
                self.r17m().passed[i] = true;
                Ok(())
            }
            Action::Pass { .. } => {
                self.r17m().passed[i] = true;
                Ok(())
            }
            _ => err(format!("Token cannot process {}", action.action_type())),
        }
    }
}
