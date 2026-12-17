//! The generator for the operating round and the split (mechanisms B), in
//! `legal.rs`'s shape: one [`Move`] per distinct choice of the acting player,
//! an 18xx.games action dict with an OPEN price range where a price is free,
//! every candidate applied to a clone and kept only if the engine takes it
//! with no Ruby leniency.
//!
//! The acting player's moves at an operating-round position: every active
//! step's up to the blocking one for the operating corporation (Ruby
//! `actions_for`), its Hunslet's `purchase_train`, and while BuyTrain blocks
//! the president's (or the Union Bank's) emergency sales and, when Ruby's
//! `can_go_bankrupt?` holds, the bankruptcy:
//! - Track: every hex the corporation's graph reaches, every supply tile the
//!   phase allows that upgrades it (G1871#upgrades_to?: the 9 only with SBC),
//!   every legal rotation it can pay; `pass`;
//! - Token: every reachable city with a slot and none of its tokens on the
//!   tile, at the next token's price; `pass`;
//! - Route: the router's best run (its wire leaves the revenues out, so that
//!   Ruby prices it);
//! - Dividend: payout, withhold (the PEIR also half);
//! - DiscardTrain: each train of the crowded corporation;
//! - BuyTrain: the depot's train at its price; another corporation's train
//!   over $1 .. the cash; the treasury's emergency issue; `pass` when not
//!   forced; the president's emergency sales (`can_sell?`);
//! - BuyCompany: the Hunslet from its player over $1 .. min($200, cash); the
//!   blocking one's `pass`;
//! - the split: `split` of each company the player may split, then each
//!   `choose` (the money: an open range 0 .. the parent's cash).
//!
//! **Printed rules over Ruby's openings** (never generated, replay accepts
//! them): `bankrupt` outside BuyTrain (Ruby's Bankrupt step takes it at any
//! step when the money test holds; the printed rules: only a corporation that
//! must buy a train and can't), `bankrupt` while the corporation's emergency
//! issue is due and can be made (the printed rules, 7.6.4: the treasury is
//! sold first; Ruby's money test leaves the president's shares out while
//! the issue is due, upstream cc975d0c8, so it can hold before the issue
//! and not after), and BuyCompany's `pass` while it does not block.
//!
//! **`generator_cross_player`** (RESTRICTED by default, `policy="rules"` for
//! Ruby's set): RESTRICTED leaves out a train from a corporation another
//! player acts for and `buy_company` of a private another player owns.

use crate::actions::{Action, DividendKind, RouteData};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::graph::NodeKind;
use super::legal::{GenStatus, Move};
use super::shares::ub_id;
use super::split::{SPLIT_PICK_MONEY, HSE};
use super::legal::PriceRange;
use super::{Ent, Pending, Step};

/// The status table for the operating round's steps.
pub fn g1871_or_generator_status(step: Step, action_type: &str) -> GenStatus {
    use GenStatus::*;
    match (step, action_type) {
        (Step::HunsletPurchaseTrain, "purchase_train") => Generated,
        (Step::Bankrupt, "bankrupt") => Generated,
        (Step::Track, "lay_tile" | "pass") => Generated,
        (Step::Token, "place_token" | "pass") => Generated,
        (Step::Route, "run_routes") => Generated,
        (Step::Dividend, "dividend") => Generated,
        (Step::DiscardTrain, "discard_train") => Generated,
        (Step::BuyTrain, "buy_train" | "sell_shares" | "pass") => Generated,
        (Step::BuyCompany, "buy_company") => Generated,
        (Step::BuyCompanyBlocks, "buy_company" | "pass") => Generated,
        (Step::BuyCompany, "pass") => ReplayOnly("BuyCompany's pass while it does not block"),
        (Step::OrExchange | Step::SpecialTrack, _) => ReplayOnly("no 1871 company exchanges or lays track in an operating round"),
        _ => ReplayOnly("not offered by this step"),
    }
}

impl BaseGame {
    /// The operating round's candidates for the acting player.
    pub(crate) fn g1871_gen_or(&self, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        let Some(bi) = self.g1871_active_step() else { return };
        let Some(corp) = self.g1871_or_entity() else { return };
        let steps = self.r71().steps.clone();
        if steps[bi] == Step::DiscardTrain {
            if let Some(Ent::Corp(c)) = self.g1871_step_current_entity(bi) {
                for t in &self.corporations[self.g1871_ci(&c)].trains {
                    out.push(Move::plain(Action::DiscardTrain { entity_id: c.clone(), train_name: t.id.clone() }));
                }
            }
            return;
        }
        let ent = Ent::Corp(corp.clone());
        for i in 0..=bi {
            if !self.g1871_step_active(i) {
                continue;
            }
            let acts = self.g1871_step_actions(i, &ent);
            match steps[i] {
                Step::BuyCompany | Step::BuyCompanyBlocks => {
                    if acts.contains(&"buy_company") {
                        self.g1871_gen_buy_company(&corp, policy, out);
                    }
                    if steps[i] == Step::BuyCompanyBlocks && acts.contains(&"pass") {
                        out.push(Move::plain(Action::Pass { entity_id: corp.clone() }));
                    }
                }
                Step::Track => {
                    if acts.contains(&"lay_tile") {
                        self.g1871_gen_lays(&corp, out);
                    }
                    if acts.contains(&"pass") {
                        out.push(Move::plain(Action::Pass { entity_id: corp.clone() }));
                    }
                }
                Step::Token => {
                    if acts.contains(&"place_token") {
                        self.g1871_gen_tokens(&corp, out);
                    }
                    if acts.contains(&"pass") {
                        out.push(Move::plain(Action::Pass { entity_id: corp.clone() }));
                    }
                }
                Step::Route => {
                    if acts.contains(&"run_routes") {
                        let run = self.g1871_auto_routes(&corp);
                        out.push(Move::plain(Action::RunRoutes { entity_id: corp.clone(), routes: run.routes, extra_revenue: 0 }));
                    }
                }
                Step::Dividend => {
                    if acts.contains(&"dividend") {
                        for kind in self.g1871_dividend_types(&corp) {
                            out.push(Move::plain(Action::Dividend { entity_id: corp.clone(), kind }));
                        }
                    }
                }
                Step::BuyTrain => {
                    self.g1871_gen_buy_train(&corp, &acts, policy, out);
                }
                _ => {}
            }
        }
        // the Hunslet's train (a non-blocking step, the company acting)
        let hse = Ent::Company(HSE.to_string());
        if let Some(i) = self.r71().step_index(Step::HunsletPurchaseTrain) {
            if self.g1871_step_active(i) && self.g1871_step_actions(i, &hse).contains(&"purchase_train") {
                let mut m = Move::plain(Action::PurchaseTrain { entity_id: HSE.to_string() });
                m.pending.entity_type = Some("company".to_string());
                out.push(m);
            }
        }
    }

    /// Track: every reachable hex, every tile that upgrades it, every legal
    /// rotation, that the corporation can pay.
    fn g1871_gen_lays(&self, corp: &str, out: &mut Vec<Move>) {
        let Some(tl) = self.g1871_get_tile_lay() else { return };
        let g = self.g1871_rb_graph(corp);
        let cash = self.corporations[self.g1871_ci(corp)].cash;
        let mut hexes: Vec<usize> = g.connected_hexes.keys().copied().collect();
        hexes.sort();
        for hi in hexes {
            let color = self.hexes[hi].tile.color;
            let white = color == crate::tiles::TileColor::White;
            if (white && !tl.lay) || (!white && !tl.upgrade) {
                continue;
            }
            if self.g1871_hex_blocked(corp, hi).is_some() {
                continue;
            }
            let cost = self.g1871_upgrade_cost(hi) + tl.cost;
            if cost > cash {
                continue;
            }
            for name in self.g1871_potential_tiles(hi) {
                let def = &self.tile_catalog[&name];
                if def.color == crate::tiles::TileColor::Yellow && !tl.lay {
                    continue;
                }
                let Some(inst) = self.g1871_supply_instance(&name) else { continue };
                for rot in 0..6u8 {
                    if self.g1871_lay_rotation_ok(corp, hi, def, rot) {
                        out.push(Move::plain(Action::LayTile {
                            entity_id: corp.to_string(),
                            hex_id: self.hexes[hi].id.clone(),
                            tile_id: inst.clone(),
                            rotation: rot,
                        }));
                    }
                }
            }
        }
    }

    /// Token: every reachable city the corporation may token.
    fn g1871_gen_tokens(&self, corp: &str, out: &mut Vec<Move>) {
        let g = self.g1871_rb_graph(corp);
        let reach: std::collections::BTreeSet<usize> = g.connected_paths.iter().map(|(h, _)| *h).collect();
        let mut nodes: Vec<_> = g.connected_nodes.iter().copied().filter(|n| n.kind == NodeKind::City).collect();
        nodes.sort();
        for n in nodes {
            if !reach.contains(&n.hex) {
                continue;
            }
            if self.g1871_city_tokenable(corp, n.hex, n.index, false) {
                out.push(Move::plain(Action::PlaceToken {
                    entity_id: corp.to_string(),
                    hex_id: self.hexes[n.hex].id.clone(),
                    city_index: n.index as u8,
                }));
            }
        }
    }

    /// BuyCompany: the Hunslet from its player, $1 .. its max (the cash caps
    /// it); RESTRICTED: only from the corporation's own player.
    fn g1871_gen_buy_company(&self, corp: &str, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        let cash = self.corporations[self.g1871_ci(corp)].cash;
        for co in self.g1871_purchasable_companies(corp) {
            let Some(i) = self.g1871_co_idx(&co) else { continue };
            let owner = self.companies[i].owner.player_id();
            if !policy.companies && owner != self.g1871_corp_player(corp) {
                continue;
            }
            let lo = self.g1871_company_min_price(&co);
            let hi = self.g1871_company_max_price(&co).min(cash);
            if lo > hi {
                continue;
            }
            let mut m = Move::plain(Action::BuyCompany { entity_id: corp.to_string(), company_sym: co.clone(), price: lo });
            m.price = Some(PriceRange { lo, hi, step: 1 });
            out.push(m);
        }
    }

    /// BuyTrain: the corporation's buys, its emergency issue, its pass; the
    /// president's (or the Union Bank's) emergency sales; the bankruptcy.
    fn g1871_gen_buy_train(&self, corp: &str, acts: &[&'static str], policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        let me = self.g1871_corp_player(corp);
        let cash = self.corporations[self.g1871_ci(corp)].cash;
        if acts.contains(&"buy_train") {
            for (owner, t) in self.g1871_buyable_trains(corp) {
                match owner {
                    None => out.push(Move::plain(Action::BuyTrain {
                        entity_id: corp.to_string(),
                        train_name: t.id.clone(),
                        price: t.price,
                        from: "depot".to_string(),
                        variant: Some(t.name.clone()),
                        exchange: None,
                    })),
                    Some(o) => {
                        if !policy.trains && self.g1871_corp_player(&o) != me {
                            continue;
                        }
                        if cash < 1 {
                            continue;
                        }
                        let mut m = Move::plain(Action::BuyTrain {
                            entity_id: corp.to_string(),
                            train_name: t.id.clone(),
                            price: 1,
                            from: o.clone(),
                            variant: Some(t.name.clone()),
                            exchange: None,
                        });
                        m.price = Some(PriceRange { lo: 1, hi: cash, step: 1 });
                        out.push(m);
                    }
                }
            }
        }
        if acts.contains(&"sell_shares") {
            // the corporation's own treasury (when it must buy): the code's
            // reading, any of the cumulative bundles of its buyable treasury
            // shares (`g1871_treasury_bundles`: never the Shortline's reserved
            // exchange shares, which Ruby builds no bundle of); under
            // `pdf_emr_treasury_first` only `emergency_issuable_bundles`'
            // bundle, the largest of them
            let mine = EntityId::corporation(corp);
            let bundles = if self.g1871_pdf("emr_treasury_first") {
                self.g1871_emergency_issuable_bundles(corp)
            } else {
                self.g1871_treasury_bundles(corp)
            };
            for b in bundles {
                if self.g1871_ebuy_can_sell(&mine, &b) {
                    out.push(self.g1871_share_move_pub(corp, &b, true, Pending::default()));
                }
            }
        }
        if acts.contains(&"pass") {
            out.push(Move::plain(Action::Pass { entity_id: corp.to_string() }));
        }
        // the president's (or the Union Bank's) emergency sales
        let owner = self.g71().corps.get(corp).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
        let mut sellers: Vec<(Ent, EntityId)> = Vec::new();
        if let Some(p) = me {
            sellers.push((Ent::Player(p), EntityId::player(p)));
        }
        if owner == ub_id() {
            sellers.push((Ent::UnionBank, ub_id()));
        }
        for (e, h) in sellers {
            if !self.g1871_buy_train_actions(&e).contains(&"sell_shares") {
                continue;
            }
            let id = match &e {
                Ent::Player(p) => p.to_string(),
                _ => "-1".to_string(),
            };
            for c in self.g1871_holder_corps_sorted(&h) {
                for b in self.g1871_bundles_for_corporation(&h, &c) {
                    if self.g1871_ebuy_can_sell(&h, &b) {
                        out.push(self.g1871_share_move_pub(&id, &b, true, Pending::default()));
                    }
                }
            }
        }
        // the bankruptcy (printed rules: only when the corporation must buy a
        // train and can't, its treasury sold first: never while its emergency
        // issue is due and can be made, which Ruby's money test allows since
        // upstream cc975d0c8 left the president's shares out of it then)
        if let Some(p) = me {
            // (and Ruby's dead end's printed-rules bankruptcy: the engine decides)
            if self.g1871_must_buy_train(corp)
                && !self.g1871_issue_due_now(corp)
                && (self.g1871_can_go_bankrupt(p, corp) || self.g1871_bankrupt_raisable(p, corp))
            {
                out.push(Move::plain(Action::Bankrupt { entity_id: corp.to_string() }));
            }
        }
    }

    /// The split's moves: `choose` of each choice now (the money as an open
    /// range).
    pub(crate) fn g1871_gen_split(&self, out: &mut Vec<Move>) {
        let Some(pid) = self.g1871_split_player() else { return };
        let me = pid.to_string();
        let choices = self.g1871_split_choices();
        if self.r71().split == SPLIT_PICK_MONEY {
            let hi: i32 = choices.get(1).and_then(|c| c.parse().ok()).unwrap_or(0);
            let mut m = Move::plain(Action::Choose { entity_id: me, choice: "0".to_string() });
            m.price = Some(PriceRange { lo: 0, hi, step: 1 });
            out.push(m);
            return;
        }
        for c in choices {
            out.push(Move::plain(Action::Choose { entity_id: me.clone(), choice: c }));
        }
    }

    /// The stock round's `split` moves.
    pub(crate) fn g1871_gen_splits(&self, pid: u32, out: &mut Vec<Move>) {
        for c in self.g71().corporations.clone() {
            if self.g1871_can_split(&c, pid) {
                out.push(Move::plain(Action::Split { entity_id: pid.to_string(), corporation_sym: c }));
            }
        }
    }

    /// A run's routes in the wire (no revenue: Ruby prices each route).
    pub(crate) fn g1871_routes_wire(routes: &[RouteData]) -> serde_json::Value {
        serde_json::Value::Array(
            routes
                .iter()
                .map(|r| {
                    serde_json::json!({
                        "train": r.train_name,
                        "connections": r.connections,
                        "hexes": r.hexes,
                        "nodes": r.nodes,
                    })
                })
                .collect(),
        )
    }

    /// The wire city id of a token's city ("<tile id>-<city>"; a preprinted
    /// tile's id is "<hex>-0").
    pub(crate) fn g1871_city_wire(&self, hex: &str, ci: u8) -> String {
        let Some(&hi) = self.hex_idx.get(hex) else { return format!("{hex}-0-{ci}") };
        let t = &self.hexes[hi].tile;
        if super::track::tile_laid(t) {
            format!("{}-{ci}", t.id)
        } else {
            format!("{hex}-0-{ci}")
        }
    }
}

#[allow(dead_code)]
fn _kinds(_: DividendKind) {}
