//! The operating round's legal moves (the generic action-dict shape of
//! `legal.rs`): for the acting entity, every active step up to the blocking
//! one gives its moves (Ruby's `actions_for`), and the acting corporation's
//! companies give their abilities' moves (the mines' and ranches' lays, the
//! Pittsburgh private's X00, the bridges).
//!
//! * Track: every connected hex, every supply tile the phase allows that
//!   upgrades it (`potential_tiles`), every legal rotation, the UI's
//!   `max_exits` filter on city hexes; the second lay's $20 and the terrain
//!   are paid at application, so an unaffordable lay fails the clone check.
//! * Token: every connected city the corporation could token.
//! * Route: the router's best run (the generator offers only it, as for
//!   1822 and 1867; its wire leaves `revenue` out so that Ruby prices it).
//! * Dividend: payout, half, withhold.
//! * BuyTrain: the depot's buyable trains at face value; another
//!   corporation's train over the prices `check_spend` and the buyer's cash
//!   allow (an open range), only from the buyer's president's corporations
//!   under the RESTRICTED policy.
//! * The loans, DiscardTrain, the cash crisis's sales and bankruptcy.
//! * While DiscardTrain blocks, also what Ruby takes then from the acting
//!   president's other corporations: another crowded corporation's discards
//!   and the operating corporation's loan (`g1817_discard_others`; another
//!   president's are out of turn: `g1817_out_of_turn_moves_with`).

use crate::actions::{Action, DividendKind};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::tiles::TileColor;
use crate::title::CrossPlayerPolicy;

use super::graph::NodeKind;
use super::legal::{Move, PriceRange};
use super::{Ent, Step};

impl BaseGame {
    /// The operating round's candidate moves for the acting entity.
    pub(crate) fn g1817_gen_or(&self, bi: usize, ent: &Ent, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        self.g1817_gen_or_entity(bi, ent, policy, out);
        // the acting corporation's companies' abilities
        if let Ent::Corp(c) = ent {
            for co in self.g1817_corp_companies(c) {
                self.g1817_gen_or_entity(bi, &Ent::Company(co), policy, out);
            }
        }
    }

    pub(crate) fn g1817_gen_or_entity(&self, bi: usize, ent: &Ent, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        for i in 0..=bi {
            if !self.g1817_step_active(i) {
                continue;
            }
            let acts = self.g1817_step_actions(i, ent);
            if acts.is_empty() {
                continue;
            }
            let step = self.r17().steps[i];
            let eid = ent.id();
            match step {
                Step::Loan => {
                    if acts.contains(&"payoff_loan") {
                        let loan = self.g17().corps.get(&eid).and_then(|c| c.loans.last().copied());
                        out.push(Move::plain(Action::PayoffLoan { entity_id: eid.clone(), loan }));
                    }
                    if acts.contains(&"take_loan") {
                        let loan = self.g17().loans.last().copied();
                        out.push(Move::plain(Action::TakeLoan { entity_id: eid.clone(), loan }));
                    }
                    if acts.contains(&"pass") {
                        out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                    }
                }
                Step::SpecialTrack => self.g1817_gen_special_track(&eid, out),
                Step::Assign => self.g1817_gen_assign(&eid, out),
                Step::Track => {
                    self.g1817_gen_track(&eid, out);
                    out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                }
                Step::Token => {
                    self.g1817_gen_token(&eid, out);
                    out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                }
                Step::Route => {
                    let run = self.g1817_auto_routes(&eid);
                    out.push(Move::plain(Action::RunRoutes { entity_id: eid.clone(), routes: run.routes, extra_revenue: 0 }));
                }
                Step::Dividend => {
                    for kind in [DividendKind::Payout, DividendKind::Half, DividendKind::Withhold] {
                        out.push(Move::plain(Action::Dividend { entity_id: eid.clone(), kind }));
                    }
                }
                Step::DiscardTrain => {
                    let ci = self.g1817_ci(&eid);
                    for t in &self.corporations[ci].trains {
                        out.push(Move::plain(Action::DiscardTrain { entity_id: eid.clone(), train_name: t.id.clone() }));
                    }
                }
                Step::BuyTrain => {
                    if acts.contains(&"buy_train") {
                        self.g1817_gen_buy_train(&eid, policy, out);
                    }
                    if acts.contains(&"pass") {
                        out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                    }
                }
                Step::CashCrisis => {
                    let Ent::Player(pid) = *ent else { continue };
                    let me = EntityId::player(pid);
                    for c in &self.corporations {
                        for b in self.g1817_bundles_for_corporation(&me, &c.sym) {
                            if self.g1817_crisis_can_sell(pid, &b) {
                                out.push(self.g1817_share_move(&eid, &b, true));
                            }
                        }
                    }
                }
                // rules 7.4 (Caleb's decision, 2026-12-01): a player in a cash crisis goes bankrupt only once every
                // possible sale can't cover the debt; otherwise they must sell (Ruby offers the bankruptcy at any
                // time in the crisis; replay takes a recorded one, as Ruby did)
                Step::Bankrupt => {
                    if let Ent::Player(pid) = *ent {
                        if self.g1817_crisis_sales_cover(pid) {
                            continue;
                        }
                    }
                    out.push(Move::plain(Action::Bankrupt { entity_id: eid.clone() }))
                }
                _ => {}
            }
        }
    }

    /// Track: the corporation's lays.
    fn g1817_gen_track(&self, corp: &str, out: &mut Vec<Move>) {
        let Some(tl) = self.g1817_get_tile_lay(corp) else { return };
        // (Ruby's kept compute: what `hex_neighbors` checks the lay against)
        let g = self.g1817_rb_graph(corp);
        let nbs = self.g1817_neighbors();
        for (&hi, edges) in &g.connected_hexes {
            let hex = &self.hexes[hi];
            let white = hex.tile.color == TileColor::White;
            if (white && !tl.lay) || (!white && !tl.upgrade) {
                continue;
            }
            if !white && tl.cannot_reuse_same_hex && self.or17().laid_hexes.contains(&hex.id) {
                continue;
            }
            if self.g1817_assigned(&hex.id, "mine") || self.g1817_assigned(&hex.id, "ranch") {
                continue;
            }
            let nb_exits: Vec<u8> = nbs.get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default();
            let mut tiles: Vec<(String, Vec<u8>)> = Vec::new();
            for name in self.g1817_potential_tiles(hi) {
                let def = &self.tile_catalog[&name];
                let rots: Vec<u8> = (0..6u8).filter(|&r| self.g1817_legal_rotation(hi, def, r, edges, &nb_exits)).collect();
                if !rots.is_empty() {
                    tiles.push((name, rots));
                }
            }
            let names: Vec<String> = tiles.iter().map(|t| t.0.clone()).collect();
            let kept = self.g1817_max_exits(hi, names);
            for (name, rots) in tiles {
                if !kept.contains(&name) {
                    continue;
                }
                let Some(inst) = self.g1817_supply_instance(&name) else { continue };
                for r in rots {
                    out.push(Move::plain(Action::LayTile {
                        entity_id: corp.to_string(),
                        hex_id: hex.id.clone(),
                        tile_id: inst.clone(),
                        rotation: r,
                    }));
                }
            }
        }
    }

    /// SpecialTrack: a company's ability lays (its hexes, its tiles in the
    /// supply, `upgrades_to?` as a special lay, the legal rotations).
    fn g1817_gen_special_track(&self, co: &str, out: &mut Vec<Move>) {
        let Some(a) = self.g1817_track_ability(co) else { return };
        let Some(corp) = self.g1817_company_corp(co) else { return };
        let hexes: Vec<usize> = if a.hexes.is_empty() {
            (0..self.hexes.len()).collect()
        } else {
            a.hexes.iter().filter_map(|h| self.hex_idx.get(*h).copied()).collect()
        };
        let mut names: Vec<String> = if a.tiles.is_empty() {
            let mut v: Vec<String> = self.tile_catalog.keys().cloned().collect();
            v.sort();
            v
        } else {
            a.tiles.iter().map(|t| t.to_string()).collect()
        };
        names.retain(|n| self.g1817_tile_in_supply(n));
        let special = a.special.unwrap_or(true);
        for hi in hexes {
            let mut tiles: Vec<(String, Vec<u8>)> = Vec::new();
            for name in &names {
                let Some(def) = self.tile_catalog.get(name) else { continue };
                if !self.phase.tiles.iter().any(|c| c == super::tile_rules::color_name(def.color)) {
                    continue;
                }
                if !self.g1817_upgrades_to(hi, def, special) {
                    continue;
                }
                let rots: Vec<u8> =
                    (0..6u8).filter(|&r| self.g1817_special_rotation_ok(co, &corp, hi, def, r)).collect();
                if !rots.is_empty() {
                    tiles.push((name.clone(), rots));
                }
            }
            let kept = self.g1817_max_exits(hi, tiles.iter().map(|t| t.0.clone()).collect());
            for (name, rots) in tiles {
                if !kept.contains(&name) {
                    continue;
                }
                let Some(inst) = self.g1817_supply_instance(&name) else { continue };
                for r in rots {
                    out.push(Move::plain(Action::LayTile {
                        entity_id: co.to_string(),
                        hex_id: self.hexes[hi].id.clone(),
                        tile_id: inst.clone(),
                        rotation: r,
                    }));
                }
            }
        }
    }

    /// Assign: a bridge on each of the ability's hexes that has none.
    fn g1817_gen_assign(&self, co: &str, out: &mut Vec<Move>) {
        let Some(a) = self.g1817_assign_ability(co) else { return };
        for h in a.hexes {
            if self.g1817_assigned(h, "bridge") {
                continue;
            }
            out.push(Move::plain(Action::Assign { entity_id: co.to_string(), target: h.to_string(), target_type: "hex".to_string() }));
        }
    }

    /// Token: every connected, tokenable city.
    fn g1817_gen_token(&self, corp: &str, out: &mut Vec<Move>) {
        // (Ruby's kept compute: what `check_connected` checks against)
        let g = self.g1817_rb_graph(corp);
        let mut nodes: Vec<_> = g.connected_nodes.iter().copied().filter(|n| n.kind == NodeKind::City).collect();
        nodes.sort();
        for n in nodes {
            if !self.g1817_city_tokenable(corp, n.hex, n.index) {
                continue;
            }
            out.push(Move::plain(Action::PlaceToken {
                entity_id: corp.to_string(),
                hex_id: self.hexes[n.hex].id.clone(),
                city_index: n.index as u8,
            }));
        }
    }

    /// BuyTrain: the buyable trains.
    fn g1817_gen_buy_train(&self, corp: &str, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        let bp = self.g1817_buying_power(corp);
        let pres = self.g1817_corp_owner(corp);
        for (owner, t) in self.g1817_buyable_trains(corp) {
            match owner {
                None => {
                    out.push(Move::plain(Action::BuyTrain {
                        entity_id: corp.to_string(),
                        train_name: t.id.clone(),
                        price: t.price,
                        from: "depot".to_string(),
                        variant: Some(t.name.clone()),
                        exchange: None,
                    }));
                }
                Some(o) => {
                    if !policy.trains && self.g1817_corp_owner(&o) != pres {
                        continue;
                    }
                    let max = if bp < t.price {
                        let pc = self.g1817_corp_player(corp).map_or(0, |p| self.g1817_player_cash(p));
                        t.price.min(bp + pc)
                    } else {
                        bp
                    };
                    let hi = max.min(cash);
                    if hi < 1 {
                        continue;
                    }
                    out.push(Move {
                        action: Action::BuyTrain {
                            entity_id: corp.to_string(),
                            train_name: t.id.clone(),
                            price: 1,
                            from: o.clone(),
                            variant: Some(t.name.clone()),
                            exchange: None,
                        },
                        price: Some(PriceRange { lo: 1, hi, step: 1 }),
                        shares: Vec::new(),
                    });
                }
            }
        }
    }
}
