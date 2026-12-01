//! The operating round's legal moves (the generic action-dict shape of
//! `legal.rs`): for the acting entity, every active step up to the blocking
//! one gives its moves (Ruby's `actions_for`), and the acting corporation's
//! companies give their abilities' moves (MPC's, Boomtown's and a
//! corporation's Steamboat's assignments, C&WI's token, the LSL / MC / O&I /
//! Little Miami lays); while BuyTrain blocks, the president's emergency
//! sales too (Ruby's BuyTrain gives the president `sell_shares`).
//!
//! * Assign (the Steamboat at the OR's start): each hex and each minor or
//!   corporation it may be assigned to, and the skip (`pass`).
//! * TrackAndToken: every connected hex, every supply tile the phase allows
//!   that upgrades it, every legal rotation (1846 has no max-exits rule); the
//!   $20 and the terrain are paid at application, so an unaffordable lay
//!   fails the clone check; every connected city the corporation could
//!   token (a reserved or teleport city included); the pass.
//! * IssueShares: each issuable bundle (one step left) and each redeemable
//!   one (one step right), with the action's `share_price`.
//! * BuyCompany: each player-owned private or minor at an open price $1 ..
//!   face (the corporation's cash), only the corporation's president's under
//!   the RESTRICTED policy (`companies`, `minors`).
//! * Route: the router's best run (the generator offers only it; for a
//!   receivership corporation that is its one move, §12.1).
//! * Dividend: payout, half, withhold.
//! * BuyTrain: each depot train in each variant the variant rules allow, at
//!   its price; another corporation's train over the open range $1 ..
//!   buying power (the corporation's cash), only from the buyer's
//!   president's corporations under RESTRICTED (`trains`); the emergency
//!   issues; the president's sales; the bankruptcy when it is allowed.
//! * DiscardTrain: each train of the crowded corporation.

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
    pub(crate) fn g1846_gen_or(&self, bi: usize, ent: &Ent, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        if let Ent::Corp(c) = ent {
            if self.g1846_receivership(c) {
                // a receivership corporation (no president): only what blocks
                // its turn — its run, the router's (§12.1: one move, which the
                // site posts), or a discard — never its companies' optional
                // abilities nor the non-blocking steps
                let mut all = Vec::new();
                self.g1846_gen_or_entity(bi, ent, policy, &mut all);
                let blocking = self.r46().steps[bi];
                out.extend(all.into_iter().filter(|m| match blocking {
                    Step::Route => m.action.action_type() == "run_routes",
                    Step::DiscardTrain => m.action.action_type() == "discard_train",
                    _ => false,
                }));
                return;
            }
        }
        self.g1846_gen_or_entity(bi, ent, policy, out);
        if let Ent::Company(x) = ent {
            // a company pair (MC, O&I, Little Miami) between its two lays
            // blocks SpecialTrack: the corporation's other companies can still
            // act at the steps before it (Ruby's `process_action` takes an
            // action of any entity a step up to the blocking one lists);
            // G1846's `preprocess_action` then forfeits the pair's second lay
            if self.r46().steps[bi] == Step::SpecialTrack {
                if let Some(c) = self.g1846_company_corp(x) {
                    if !self.g1846_receivership(&c) {
                        for co in self.g1846_corp_companies(&c) {
                            if &co != x {
                                self.g1846_gen_or_entity(bi, &Ent::Company(co), policy, out);
                            }
                        }
                    }
                }
            }
        }
        if let Ent::Corp(c) = ent {
            // the corporation's companies' abilities
            for co in self.g1846_corp_companies(c) {
                self.g1846_gen_or_entity(bi, &Ent::Company(co), policy, out);
            }
            // the president's emergency sales while BuyTrain blocks
            if self.r46().steps[bi] == Step::BuyTrain {
                if let Some(pid) = self.g1846_corp_owner(c).player_id() {
                    self.g1846_gen_or_entity(bi, &Ent::Player(pid), policy, out);
                }
            }
        }
    }

    fn g1846_gen_or_entity(&self, bi: usize, ent: &Ent, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        for i in 0..=bi {
            if !self.g1846_step_active(i) {
                continue;
            }
            let acts = self.g1846_step_actions(i, ent);
            if acts.is_empty() {
                continue;
            }
            let step = self.r46().steps[i];
            let eid = ent.id();
            match step {
                Step::Assign => self.g1846_gen_assign(&eid, &acts, out),
                Step::SpecialToken => self.g1846_gen_special_token(&eid, out),
                Step::SpecialTrack => self.g1846_gen_special_track(&eid, out),
                Step::BuyCompany | Step::BuyCompanyBlocks => {
                    if acts.contains(&"buy_company") {
                        self.g1846_gen_buy_company(&eid, policy, out);
                    }
                    if acts.contains(&"pass") {
                        out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                    }
                }
                Step::IssueShares => {
                    // rules 6.2 (the default): only as step A, before the corporation's own lay, station, track
                    // pass or run; `issue_until_dividends`: Ruby's timing, until Dividend
                    if !self.g1846_issue_window_open() {
                        continue;
                    }
                    if acts.contains(&"sell_shares") {
                        for b in self.g1846_issuable_shares(&eid) {
                            out.push(self.g1846_share_move(&eid, &b, true));
                        }
                    }
                    if acts.contains(&"buy_shares") {
                        for b in self.g1846_redeemable_shares(&eid) {
                            out.push(self.g1846_share_move(&eid, &b, false));
                        }
                    }
                }
                Step::TrackAndToken => {
                    if acts.contains(&"lay_tile") {
                        self.g1846_gen_track(&eid, out);
                    }
                    if acts.contains(&"place_token") {
                        self.g1846_gen_token(&eid, out);
                    }
                    out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                }
                Step::Route => {
                    let run = self.g1846_auto_routes(&eid);
                    out.push(Move::plain(Action::RunRoutes { entity_id: eid.clone(), routes: run.routes, extra_revenue: 0 }));
                }
                Step::Dividend => {
                    for kind in [DividendKind::Payout, DividendKind::Half, DividendKind::Withhold] {
                        out.push(Move::plain(Action::Dividend { entity_id: eid.clone(), kind }));
                    }
                }
                Step::DiscardTrain => {
                    let ci = self.g1846_ci(&eid);
                    for t in &self.corporations[ci].trains {
                        out.push(Move::plain(Action::DiscardTrain { entity_id: eid.clone(), train_name: t.id.clone() }));
                    }
                }
                Step::BuyTrain => match ent {
                    Ent::Player(pid) => {
                        if acts.contains(&"sell_shares") {
                            let me = EntityId::player(*pid);
                            let corps = self.g46().corporations.clone();
                            for c in corps {
                                for b in self.g1846_bundles_for_corporation(&me, &c) {
                                    // Ruby's check, and the printed rules' (an
                                    // emergency, only the shares needed)
                                    if self.g1846_ebuy_can_sell(*pid, &b) && self.g1846_ebuy_sale_printed(*pid, &b) {
                                        out.push(self.g1846_share_move(&eid, &b, true));
                                    }
                                }
                            }
                        }
                    }
                    _ => {
                        if acts.contains(&"buy_train") {
                            self.g1846_gen_buy_train(&eid, policy, out);
                        }
                        if acts.contains(&"sell_shares") {
                            for b in self.g1846_emergency_issuable_bundles(&eid) {
                                out.push(self.g1846_share_move(&eid, &b, true));
                            }
                        }
                        if acts.contains(&"pass") {
                            out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                        }
                    }
                },
                Step::Bankrupt => {
                    if let Some(pid) = self.g1846_corp_owner(&eid).player_id() {
                        let in_buy_train = self.r46().steps[bi] == Step::BuyTrain;
                        if in_buy_train && self.g1846_must_buy_train(&eid) && self.g1846_can_go_bankrupt(pid, &eid) {
                            out.push(Move::plain(Action::Bankrupt { entity_id: eid.clone() }));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Assign: the Steamboat's OR-start choices (and its skip), MPC's /
    /// Boomtown's hex, a corporation's Steamboat's hex.
    fn g1846_gen_assign(&self, co: &str, acts: &[&str], out: &mut Vec<Move>) {
        let ent = Ent::Company(co.to_string());
        let steamboat = co == super::stock::STEAMBOAT && self.g1846_blocking_for_steamboat();
        let (hex_ab, corp_ab) = if steamboat {
            let t = ["or_start"];
            (
                self.g1846_abilities_ex(&ent, Some("assign_hexes"), &t, None, true, false).into_iter().next(),
                self.g1846_abilities_ex(&ent, Some("assign_corporation"), &t, None, true, false).into_iter().next(),
            )
        } else {
            (self.g1846_abilities(&ent, "assign_hexes").into_iter().next(), self.g1846_abilities(&ent, "assign_corporation").into_iter().next())
        };
        if acts.contains(&"assign") {
            if let Some(a) = hex_ab {
                for h in a.def.hexes {
                    if self.hex_idx.contains_key(*h) && !self.g1846_assigned(h, co) {
                        out.push(Move::plain(Action::Assign { entity_id: co.to_string(), target: h.to_string(), target_type: "hex".to_string() }));
                    }
                }
            }
            if corp_ab.is_some() {
                for c in self.g1846_assignable_corporations(Some(co)) {
                    out.push(Move::plain(Action::Assign { entity_id: co.to_string(), target: c, target_type: "corporation".to_string() }));
                }
            }
        }
        if acts.contains(&"pass") && steamboat {
            out.push(Move::plain(Action::Pass { entity_id: co.to_string() }));
        }
    }

    /// SpecialToken: C&WI's token in its city.
    fn g1846_gen_special_token(&self, co: &str, out: &mut Vec<Move>) {
        let Some(a) = self.g1846_special_token_ability(co) else { return };
        for h in a.def.hexes {
            let Some(&hi) = self.hex_idx.get(*h) else { continue };
            let cities: Vec<usize> = match a.def.city {
                Some(c) => vec![c as usize],
                None => (0..self.hexes[hi].tile.cities.len()).collect(),
            };
            for ci in cities {
                if ci < self.hexes[hi].tile.cities.len() {
                    out.push(Move::plain(Action::PlaceToken { entity_id: co.to_string(), hex_id: h.to_string(), city_index: ci as u8 }));
                }
            }
        }
    }

    /// SpecialTrack: a company's ability lays (its hexes, its tiles in the
    /// supply the phase allows, `upgrades_to?` with the ability's `special`,
    /// the legal rotations), and the pass that ends a pair.
    fn g1846_gen_special_track(&self, co: &str, out: &mut Vec<Move>) {
        if self.or46().st_company.as_deref() == Some(co) {
            out.push(Move::plain(Action::Pass { entity_id: co.to_string() }));
        }
        let Some(a) = self.g1846_special_track_ability(co) else { return };
        let Some(corp) = self.g1846_company_corp(co) else { return };
        let hexes: Vec<usize> = a.def.hexes.iter().filter_map(|h| self.hex_idx.get(*h).copied()).collect();
        let mut names: Vec<String> = if a.def.tiles.is_empty() {
            let mut v: Vec<String> = self.tile_catalog.keys().cloned().collect();
            v.sort();
            v
        } else {
            a.def.tiles.iter().map(|t| t.to_string()).collect()
        };
        names.retain(|n| self.g1846_tile_in_supply(n));
        let special = a.def.special.unwrap_or(true);
        let ent = Ent::Company(co.to_string());
        for hi in hexes {
            for name in &names {
                let Some(def) = self.tile_catalog.get(name) else { continue };
                if !self.phase.tiles.iter().any(|c| c == super::tile_rules::color_name(def.color)) {
                    continue;
                }
                if !self.g1846_upgrades_to(hi, def, special) {
                    continue;
                }
                let Some(inst) = self.g1846_supply_instance(name) else { continue };
                for r in 0..6u8 {
                    if !self.g1846_lay_rotation_ok(&ent, &corp, hi, def, r) {
                        continue;
                    }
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

    /// TrackAndToken's lays.
    fn g1846_gen_track(&self, corp: &str, out: &mut Vec<Move>) {
        let Some(tl) = self.g1846_get_tile_lay() else { return };
        let g = self.g1846_rb_graph(corp);
        let nbs = self.g1846_neighbors();
        let mut hexes: Vec<(usize, Vec<u8>)> = g.connected_hexes.iter().map(|(h, e)| (*h, e.clone())).collect();
        hexes.sort();
        let ent = Ent::Corp(corp.to_string());
        for (hi, edges) in hexes {
            let hex = &self.hexes[hi];
            if matches!(self.g1846_hex_map_color(&hex.id), "gray" | "red" | "blue") {
                continue;
            }
            let white = hex.tile.color == TileColor::White;
            if (white && !tl.lay) || (!white && !tl.upgrade) {
                continue;
            }
            if !white && tl.cannot_reuse_same_hex && self.or46().laid_hexes.contains(&hex.id) {
                continue;
            }
            if self.g1846_ability_blocking_hex(&ent, hi).is_some() {
                continue;
            }
            let nb_exits: Vec<u8> = nbs.get(&hi).map(|m| m.keys().copied().collect()).unwrap_or_default();
            for name in self.g1846_potential_tiles(hi) {
                let def = &self.tile_catalog[&name];
                let Some(inst) = self.g1846_supply_instance(&name) else { continue };
                for r in 0..6u8 {
                    if !self.g1846_legal_rotation(hi, def, r, &edges, &nb_exits) {
                        continue;
                    }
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

    /// TrackAndToken's tokens: every connected city with a slot and no token
    /// of the corporation on its tile.
    fn g1846_gen_token(&self, corp: &str, out: &mut Vec<Move>) {
        let g = self.g1846_rb_graph(corp);
        let mut nodes: Vec<_> = g.connected_nodes.iter().copied().filter(|n| n.kind == NodeKind::City).collect();
        nodes.sort();
        nodes.dedup();
        for n in nodes {
            if self.g1846_get_slot(n.hex, n.index, corp).is_none() {
                continue;
            }
            if self.hexes[n.hex].tile.cities.iter().any(|c| c.tokens.iter().flatten().any(|t| t.corporation_id == corp)) {
                continue;
            }
            out.push(Move::plain(Action::PlaceToken {
                entity_id: corp.to_string(),
                hex_id: self.hexes[n.hex].id.clone(),
                city_index: n.index as u8,
            }));
        }
    }

    /// BuyCompany: each player-owned company at $1 .. face (the cash).
    fn g1846_gen_buy_company(&self, corp: &str, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        let cash = self.corporations[self.g1846_ci(corp)].cash;
        let pres = self.g1846_corp_owner(corp);
        for co in self.g1846_purchasable_companies(corp) {
            let Some(i) = self.g1846_co_idx(&co) else { continue };
            let owner = self.companies[i].owner.clone();
            let minor = self.g46().minors.iter().any(|m| m == &co);
            let allowed = if owner == pres { true } else if minor { policy.minors } else { policy.companies };
            if !allowed {
                continue;
            }
            let hi = self.companies[i].value.min(cash);
            if hi < 1 {
                continue;
            }
            out.push(Move {
                action: Action::BuyCompany { entity_id: corp.to_string(), company_sym: co.clone(), price: 1 },
                price: Some(PriceRange { lo: 1, hi, step: 1 }),
                shares: Vec::new(),
                share_price: None,
            });
        }
    }

    /// BuyTrain: the buyable trains (see the module docs).
    fn g1846_gen_buy_train(&self, corp: &str, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        let cash = self.corporations[self.g1846_ci(corp)].cash;
        let bp = self.g1846_train_buying_power(corp);
        let pres = self.g1846_corp_owner(corp);
        for (owner, t) in self.g1846_buyable_trains(corp) {
            let variants = self.g1846_buyable_train_variants(&t, &owner, corp);
            match owner {
                None => {
                    for v in variants {
                        let price = self.g1846_train_variants(&t).iter().find(|x| x.0 == v).map_or(t.price, |x| x.1);
                        out.push(Move::plain(Action::BuyTrain {
                            entity_id: corp.to_string(),
                            train_name: t.id.clone(),
                            price,
                            from: "depot".to_string(),
                            variant: Some(v.to_string()),
                            exchange: None,
                        }));
                    }
                }
                Some(o) => {
                    if !policy.trains && self.g1846_corp_owner(&o) != pres {
                        continue;
                    }
                    let hi = bp.min(cash);
                    if hi < 1 {
                        continue;
                    }
                    for v in variants {
                        out.push(Move {
                            action: Action::BuyTrain {
                                entity_id: corp.to_string(),
                                train_name: t.id.clone(),
                                price: 1,
                                from: o.clone(),
                                variant: Some(v.to_string()),
                                exchange: None,
                            },
                            price: Some(PriceRange { lo: 1, hi, step: 1 }),
                            shares: Vec::new(),
                            share_price: None,
                        });
                    }
                }
            }
        }
    }
}
