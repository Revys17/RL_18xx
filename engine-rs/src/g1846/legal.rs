//! 1846 legal-move generation in the generic action-dict shape
//! (docs/RUST_PORT_1817_1871_1846.md §0.1 decision 3, §12.1): for the live
//! state, one [`Move`] per distinct choice the acting entity has — an
//! 18xx.games action dict plus, where a price is free, an OPEN price range
//! ([`PriceRange`], the type 1867's, 1822's and 1817's generators use; the
//! move's action holds the range's low end). No move of the draft or the
//! stock round has a free price (the draft's bid price is ignored; shares
//! cost the market price), so every move here is plain; the operating
//! round's stage brings the ranges (`buy_company` at $1 .. face, trains
//! between corporations).
//!
//! Soundness: each candidate is built from the rules the step checks, then
//! applied to a clone, so every move offered is one the engine — and Ruby,
//! which the engine follows — accepts. Which steps generate what is
//! [`g1846_generator_status`]; the operating round's steps generate nothing
//! until their stage.
//!
//! **The draft** (blind: the generator offers the chooser only their own
//! offered cards, the top players + 2 of the deck). The printed rules say a
//! player buys what they choose; Ruby settles the picks at the draft's end
//! and raises there for a player whose picks cost more than their cash
//! (§12.4). The generator follows the printed reading, so no walk reaches
//! that dead end: a card is offered only if the chooser can pay for it on
//! top of their earlier picks (`committed`; a Pass card always), and on the
//! last company `pass` is offered only if it does not force the next player
//! to take it at its floor beyond what they can pay. (The two cannot both
//! fail: forcing needs the next player's picks above $320 of their $400 for
//! the minors' floors, which leaves the chooser able to pay.)
//!
//! **The cross-player policy** (`GameTitle::generator_cross_player`,
//! RESTRICTED by default, `policy="rules"` for Ruby's set) is taken and kept
//! for the operating round, which has the cross-player choices (trains from
//! another player's corporation, `buy_company` of another player's private
//! or minor). No move of the draft or the stock round involves another
//! player's holdings, so both policies give the same moves there.

use serde_json::{json, Map, Value};

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::corp::Bundle;
use super::{Ent, RoundKind, Step};

pub use crate::g1867::legal::PriceRange;

/// One legal move.
#[derive(Clone, Debug)]
pub struct Move {
    pub action: Action,
    /// The price-bearing parameter's range (the action holds `lo`).
    pub price: Option<PriceRange>,
    /// The certificates' Ruby ids (buy / sell), for the wire form.
    pub shares: Vec<String>,
}

impl Move {
    pub(crate) fn plain(action: Action) -> Move {
        Move { action, price: None, shares: Vec::new() }
    }

    /// The move with its price-bearing parameter set to `p`.
    pub fn with_price(&self, p: i32) -> Move {
        let mut m = self.clone();
        match &mut m.action {
            Action::Bid { price, .. } | Action::BuyTrain { price, .. } | Action::BuyCompany { price, .. } => *price = p,
            _ => {}
        }
        m
    }
}

/// Whether a (step, action type) pair has a generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenStatus {
    Generated,
    /// Never generated; the reason says why replay still accepts it.
    ReplayOnly(&'static str),
    /// The step's stage is not ported yet (nothing processes it either).
    NotPorted,
}

/// The status table: every action type a 1846 step can offer.
pub fn g1846_generator_status(step: Step, action_type: &str) -> GenStatus {
    use GenStatus::*;
    match (step, action_type) {
        (Step::DraftDistribution, "bid" | "pass") => Generated,
        (Step::DraftDistribution, _) => ReplayOnly("not offered by the draft"),
        (Step::BuySellParShares, "par" | "buy_shares" | "sell_shares" | "pass") => Generated,
        (Step::BuySellParShares, "buy_company") => {
            ReplayOnly("never offered in 1846: no phase lets players trade privates, no private is the bank's")
        }
        (Step::BuySellParShares, _) => ReplayOnly("not offered by the stock round"),
        (Step::Assign, "assign" | "pass") => NotPorted,
        (Step::DiscardTrain, "discard_train") => NotPorted,
        (
            Step::Bankrupt
            | Step::SpecialToken
            | Step::SpecialTrack
            | Step::BuyCompany
            | Step::IssueShares
            | Step::TrackAndToken
            | Step::Route
            | Step::Dividend
            | Step::BuyTrain
            | Step::BuyCompanyBlocks,
            _,
        ) => NotPorted,
        (Step::Assign | Step::DiscardTrain, _) => ReplayOnly("not offered by this step"),
    }
}

impl BaseGame {
    /// Whether the live round's steps are ported (the generator moves there).
    pub fn g1846_round_ported(&self) -> bool {
        self.g1846.is_some() && !self.finished && self.r46().kind != RoundKind::Operating
    }

    /// The legal moves under the title's cross-player policy.
    pub fn g1846_legal_moves(&mut self) -> Vec<Move> {
        let policy = self.title_def().generator_cross_player();
        self.g1846_legal_moves_with(policy)
    }

    /// The legal moves under `policy` (see the module docs).
    pub fn g1846_legal_moves_with(&mut self, _policy: CrossPlayerPolicy) -> Vec<Move> {
        if self.finished || self.g1846.is_none() {
            return Vec::new();
        }
        let Some(bi) = self.g1846_active_step() else { return Vec::new() };
        let Some(ent) = self.g1846_step_current_entity(bi) else { return Vec::new() };
        let mut cands: Vec<Move> = Vec::new();
        match self.r46().steps[bi] {
            Step::DraftDistribution => self.g1846_gen_draft(&ent, &mut cands),
            Step::BuySellParShares => self.g1846_gen_bsps(&ent, &mut cands),
            // the operating round: its stage
            _ => {}
        }
        cands.into_iter().filter(|m| self.g1846_move_applies(m)).collect()
    }

    /// The move applies to a clone (a ranged move at both ends).
    fn g1846_move_applies(&self, m: &Move) -> bool {
        let ends: Vec<Move> = match m.price {
            Some(r) if r.hi != r.lo => vec![m.with_price(r.lo), m.with_price(r.hi)],
            _ => vec![m.clone()],
        };
        ends.iter().all(|e| {
            let mut g = self.clone_for_search_without_log();
            g.g1846_process_action(&e.action).is_ok()
        })
    }

    /// The price of a player's picks so far (DraftDistribution's
    /// `committed_cash`, the hidden total).
    pub(crate) fn g1846_draft_committed(&self, pid: u32) -> i32 {
        self.r46()
            .draft
            .choices
            .iter()
            .filter(|(p, _)| *p == pid)
            .flat_map(|(_, cs)| cs.iter())
            .filter(|c| !self.g1846_draft_blank(c))
            .map(|c| self.g1846_min_bid(c).max(0))
            .sum()
    }

    /// Whether `pid` can pay `price` on top of their picks so far.
    fn g1846_draft_affordable(&self, pid: u32, price: i32) -> bool {
        self.g1846_draft_committed(pid) + price.max(0) <= self.g1846_player_cash(pid)
    }

    fn g1846_draft_bid(&self, pid: u32, company: &str) -> Move {
        // (the price is ignored; the site sends the company's value)
        let value = self.g1846_co_idx(company).map_or(0, |i| self.companies[i].value);
        Move::plain(Action::Bid { entity_id: pid.to_string(), company_sym: company.to_string(), price: value })
    }

    fn g1846_gen_draft(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Player(pid) = *ent else { return };
        let actions = self.g1846_draft_actions(ent);
        if !actions.contains(&"bid") {
            return;
        }
        if self.g1846_draft_only_one() {
            let company = self.r46().draft.companies[0].clone();
            let price = self.g1846_min_bid(&company);
            if self.g1846_draft_affordable(pid, price) {
                out.push(self.g1846_draft_bid(pid, &company));
            }
            if actions.contains(&"pass") {
                // a pass that brings the price to its floor forces the next
                // player to take it
                let floor = self.g1846_min_auction_price(&company);
                let forced = price - 10 == floor;
                let next_ok = !forced || {
                    let r = self.r46();
                    let n = r.entities.len().max(1);
                    r.entities
                        .get((r.entity_index + 1) % n)
                        .and_then(|s| s.parse::<u32>().ok())
                        .map_or(true, |next| self.g1846_draft_affordable(next, floor))
                };
                if next_ok {
                    out.push(Move::plain(Action::Pass { entity_id: pid.to_string() }));
                }
            }
            return;
        }
        for c in self.g1846_draft_available() {
            if self.g1846_draft_blank(&c) || self.g1846_draft_affordable(pid, self.g1846_min_bid(&c)) {
                out.push(self.g1846_draft_bid(pid, &c));
            }
        }
    }

    pub(crate) fn g1846_share_move(&self, entity: &str, b: &Bundle, sell: bool) -> Move {
        let shares: Vec<String> = b.shares.iter().map(|i| format!("{}_{}", b.corp, i)).collect();
        let share_indices: Vec<usize> = b.shares.iter().map(|&i| i as usize).collect();
        let action = if sell {
            Action::SellShares {
                entity_id: entity.to_string(),
                corporation_sym: b.corp.clone(),
                shares: Vec::new(),
                percent: b.percent as u8,
                share_indices,
            }
        } else {
            Action::BuyShares {
                entity_id: entity.to_string(),
                corporation_sym: b.corp.clone(),
                shares: Vec::new(),
                percent: b.percent as u8,
                source: "auto".to_string(),
                share_indices,
            }
        };
        Move { action, price: None, shares }
    }

    /// The certificates a holder offers a buyer: its first buyable 10%
    /// share (any one is the same buy), and — the receivership buy (R17) —
    /// the president's certificate in the pool, bought as Ruby's site sends
    /// it (the certificate's 20%; the engine charges it as 10%).
    fn g1846_buy_candidates(&self, holder: &EntityId, corp: &str) -> Vec<Bundle> {
        let mut out = Vec::new();
        let mut plain = false;
        for i in self.g1846_shares_of(holder, corp) {
            let Some(s) = self.g1846_share(corp, i) else { continue };
            if !s.buyable {
                continue;
            }
            if s.president {
                if holder.is_market() && self.g1846_receivership(corp) {
                    out.push(Bundle { corp: corp.to_string(), shares: vec![i], percent: s.percent, share_price: None });
                }
                continue;
            }
            if !plain {
                plain = true;
                out.push(Bundle { corp: corp.to_string(), shares: vec![i], percent: s.percent, share_price: None });
            }
        }
        out
    }

    fn g1846_gen_bsps(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Player(pid) = *ent else { return };
        let me = pid.to_string();
        let actions = self.g1846_bsps_actions(ent);
        let corps = self.g46().corporations.clone();
        if actions.contains(&"sell_shares") {
            let holder = EntityId::player(pid);
            for c in &corps {
                for b in self.g1846_bundles_for_corporation(&holder, c) {
                    if self.g1846_can_sell(pid, &b) {
                        out.push(self.g1846_share_move(&me, &b, true));
                    }
                }
            }
        }
        if actions.contains(&"par") {
            let cash = self.g1846_player_cash(pid);
            let pars: Vec<i32> = {
                let m = &self.g46().market;
                m.par_prices.iter().filter_map(|&at| m.cell(at).map(|c| c.price)).collect()
            };
            for c in &corps {
                if !self.g1846_can_par(c) {
                    continue;
                }
                // (get_par_prices: the president's certificate affordable)
                for &p in &pars {
                    if p * 2 <= cash {
                        out.push(Move::plain(Action::Par {
                            entity_id: me.clone(),
                            corporation_sym: c.clone(),
                            share_price: p,
                        }));
                    }
                }
            }
        }
        if actions.contains(&"buy_shares") {
            for c in &corps {
                let ipoed = self.g46().corps.get(c).map_or(false, |s| s.ipoed);
                let mut holders = Vec::new();
                if ipoed {
                    holders.push(EntityId::corporation(c));
                }
                holders.push(EntityId::market());
                for h in holders {
                    for b in self.g1846_buy_candidates(&h, c) {
                        if self.g1846_can_buy(pid, &b) {
                            out.push(self.g1846_share_move(&me, &b, false));
                        }
                    }
                }
            }
        }
        if actions.contains(&"pass") {
            out.push(Move::plain(Action::Pass { entity_id: me }));
        }
    }

    /// The 18xx.games action dict of a move (the state BEFORE it).
    pub fn g1846_move_wire(&self, m: &Move) -> Value {
        let a = &m.action;
        let mut o = Map::new();
        o.insert("type".into(), json!(a.action_type()));
        let eid = a.entity_id().to_string();
        let (ent_val, ent_type) = match self.g1846_entity(&eid) {
            Ent::Player(p) => (json!(p), "player"),
            Ent::Corp(c) => {
                let t = if self.g46().minors.contains(&c) { "minor" } else { "corporation" };
                (json!(c), t)
            }
            Ent::Company(c) => (json!(c), "company"),
        };
        o.insert("entity".into(), ent_val);
        o.insert("entity_type".into(), json!(ent_type));
        match a {
            Action::Bid { company_sym, price, .. } => {
                o.insert("company".into(), json!(company_sym));
                o.insert("price".into(), json!(price));
            }
            Action::Par { corporation_sym, share_price, .. } => {
                o.insert("corporation".into(), json!(corporation_sym));
                let m = &self.g46().market;
                match m.find_price(*share_price).and_then(|at| m.cell(at)) {
                    Some(c) => o.insert("share_price".into(), json!(c.id())),
                    None => o.insert("share_price".into(), json!(share_price)),
                };
            }
            Action::BuyShares { percent, .. } | Action::SellShares { percent, .. } => {
                o.insert("shares".into(), json!(m.shares));
                o.insert("percent".into(), json!(percent));
            }
            _ => {}
        }
        Value::Object(o)
    }
}
