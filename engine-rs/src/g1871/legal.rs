//! 1871 legal-move generation in the generic action-dict shape (as
//! `g1867::legal`, `g1817::legal`, `g1846::legal`): for the live state, one
//! [`Move`] per distinct choice the acting entity has — an 18xx.games action
//! dict plus, where a price is free, an OPEN price range ([`PriceRange`]; the
//! move's action holds the range's low end).
//!
//! **What is generated** ([`g1871_generator_status`]): the initial auction
//! (`offer` of a company of the auctioneer's own pile; `bid` with the open
//! range from the minimum, the company's value + $5 or the high bid + $5, to
//! the bidder's cash, in steps of $1 — any amount, as the code takes it — or
//! $5 under `pdf_bid_multiple_of_5`; `pass`), and the stock round (`sell_shares`
//! of each bundle `can_sell?` allows; `par` of each company at each par price
//! whose president's certificate the player can pay, and for the Union Bank
//! with its owner's help; `buy_shares` of a market share and of a treasury
//! share of each ipoed company, for the player and for the Union Bank;
//! the exchanges of MC / VR / SB / IB, a company's `buy_shares`, which Ruby's
//! Exchange step takes during the split too; `pass`). No stock-round move has
//! a free price. The split (`split`, `choose`) and the operating round are in
//! `legal_or.rs`.
//!
//! **Soundness**: each candidate is applied to a clone (with its extra fields,
//! [`Pending`]) and offered only if the engine takes it without noting a Ruby
//! leniency, so every move is one Ruby takes and its site offers.
//!
//! **The cross-player policy** (`GameTitle::generator_cross_player`,
//! RESTRICTED by default, `policy="rules"` for Ruby's set): RESTRICTED leaves
//! out trains bought from other players' companies, `buy_company` of a
//! private another player owns, and Union Bank purchases but its owner's
//! own — all of them the operating round's but the last, and in the stock
//! round only the Union Bank's owner may buy for it at all, so both policies
//! give the same moves in the auction and the stock round.

use serde_json::{json, Map, Value};

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::g1871_data as data;
use crate::title::CrossPlayerPolicy;

use super::pool::Bundle;
use super::shares::ub_id;
use super::{Ent, Pending, RoundKind, Step};

pub use crate::g1867::legal::PriceRange;

/// One legal move.
#[derive(Clone, Debug)]
pub struct Move {
    pub action: Action,
    /// The price-bearing parameter's range (the action holds `lo`).
    pub price: Option<PriceRange>,
    /// The certificates' Ruby ids (buy / sell), for the wire form.
    pub shares: Vec<String>,
    /// The action's extra fields (`purchase_for` / `borrow_from`, the entity
    /// type, a par's cell id, the percent).
    pub pending: Pending,
}

impl Move {
    pub(crate) fn plain(action: Action) -> Move {
        Move { action, price: None, shares: Vec::new(), pending: Pending::default() }
    }

    /// The move with its price-bearing parameter set to `p`.
    pub fn with_price(&self, p: i32) -> Move {
        let mut m = self.clone();
        match &mut m.action {
            Action::Bid { price, .. } | Action::BuyTrain { price, .. } | Action::BuyCompany { price, .. } => *price = p,
            Action::Choose { choice, .. } => *choice = p.to_string(),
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
    /// The step's stage is not ported yet.
    NotPorted,
}

/// The status table: every action type a 1871 step can offer.
pub fn g1871_generator_status(step: Step, action_type: &str) -> GenStatus {
    use GenStatus::*;
    match (step, action_type) {
        (Step::Auction, "offer" | "bid" | "pass") => Generated,
        (Step::Auction, _) => ReplayOnly("not offered by the auction"),
        (Step::BuySellParSplitShares, "buy_shares" | "par" | "sell_shares" | "pass") => Generated,
        (Step::BuySellParSplitShares, "split") => Generated,
        (Step::BuySellParSplitShares, _) => ReplayOnly("not offered by the stock round"),
        (Step::Exchange, "buy_shares") => Generated,
        (Step::Exchange, _) => ReplayOnly("the exchange offers buy_shares only"),
        (Step::SplitCorporation, "choose") => Generated,
        (Step::SplitCorporation, _) => ReplayOnly("the split offers choose only"),
        _ => super::legal_or::g1871_or_generator_status(step, action_type),
    }
}

impl BaseGame {
    /// Whether the generator moves here: every round (not an operating round
    /// the stock-round checks park at).
    pub fn g1871_generator_ported(&self) -> bool {
        self.g1871.is_some()
            && !self.finished
            && (matches!(self.r71().kind, RoundKind::Auction | RoundKind::Stock) || !self.g71().park_at_or)
    }

    /// The legal moves under the title's cross-player policy.
    pub fn g1871_legal_moves(&mut self) -> Vec<Move> {
        let policy = self.title_def().generator_cross_player();
        self.g1871_legal_moves_with(policy)
    }

    /// The legal moves under `policy` (see the module docs: the auction and
    /// the stock round have no cross-player move, so both policies agree).
    pub fn g1871_legal_moves_with(&mut self, policy: CrossPlayerPolicy) -> Vec<Move> {
        if !self.g1871_generator_ported() {
            return Vec::new();
        }
        let Some(bi) = self.g1871_active_step() else { return Vec::new() };
        let Some(ent) = self.g1871_step_current_entity(bi) else { return Vec::new() };
        let mut cands: Vec<Move> = Vec::new();
        match self.r71().steps[bi] {
            Step::Auction => self.g1871_gen_auction(&ent, &mut cands),
            Step::BuySellParSplitShares => self.g1871_gen_stock(&ent, &mut cands),
            Step::SplitCorporation => {
                self.g1871_gen_split(&mut cands);
                // Ruby's Exchange step (not blocking, ahead of the split)
                // still lists the splitting player's companies' exchanges
                self.g1871_gen_exchanges(&mut cands);
            }
            _ if self.r71().kind == RoundKind::Operating => self.g1871_gen_or(policy, &mut cands),
            _ => {}
        }
        let mut seen: Vec<String> = Vec::new();
        let mut out = Vec::new();
        for m in cands {
            let key = format!("{}|{:?}", self.g1871_move_wire(&m), m.price.map(|r| (r.lo, r.hi)));
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            if self.g1871_move_sound(&m) {
                out.push(m);
            }
        }
        // RESTRICTED never leaves a position with no move: where only a
        // cross-player move is left (a forced buy whose one way out is another
        // player's train or company), the rules' set is offered.
        if out.is_empty() && policy != CrossPlayerPolicy::RULES && self.r71().kind == RoundKind::Operating {
            return self.g1871_legal_moves_with(CrossPlayerPolicy::RULES);
        }
        out
    }

    /// Whether the move (a ranged move at both ends) applies to a clone with
    /// no Ruby leniency noted.
    fn g1871_move_sound(&self, m: &Move) -> bool {
        let ends: Vec<Move> = match m.price {
            Some(r) if r.hi != r.lo => vec![m.with_price(r.lo), m.with_price(r.hi)],
            _ => vec![m.clone()],
        };
        for e in &ends {
            let mut g = self.clone_for_search_without_log();
            let before = g.g71().leniencies.len();
            if g.g1871_apply_move(e).is_err() || g.g71().leniencies.len() != before {
                return false;
            }
        }
        true
    }

    /// Apply a move (its extra fields set first, as the PyO3 entry does for
    /// a recorded action).
    pub fn g1871_apply_move(&mut self, m: &Move) -> Result<(), crate::actions::GameError> {
        self.g1871_set_pending(m.pending.clone());
        self.g1871_process_action(&m.action)
    }

    // -- the auction ------------------------------------------------------------------

    fn g1871_gen_auction(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Player(pid) = *ent else { return };
        let me = pid.to_string();
        let a = &self.r71().auction;
        match &a.auctioning {
            None => {
                for c in self.g71().unsold.get(&pid).cloned().unwrap_or_default() {
                    if a.companies.contains(&c) {
                        out.push(Move::plain(Action::Offer { entity_id: me.clone(), company_sym: c }));
                    }
                }
            }
            Some(c) => {
                let (mut lo, mut hi) = (self.g1871_min_bid(c), self.g1871_player_cash(pid));
                let step = if self.g1871_pdf("bid_multiple_of_5") {
                    let k = data::MIN_BID_INCREMENT;
                    lo = (lo + k - 1).div_euclid(k) * k;
                    hi = hi.div_euclid(k) * k;
                    k
                } else {
                    1
                };
                if lo <= hi {
                    let mut m = Move::plain(Action::Bid { entity_id: me.clone(), company_sym: c.clone(), price: lo });
                    m.price = Some(PriceRange { lo, hi, step });
                    out.push(m);
                }
                out.push(Move::plain(Action::Pass { entity_id: me }));
            }
        }
    }

    // -- the stock round -----------------------------------------------------------------

    pub(crate) fn g1871_share_move_pub(&self, entity: &str, b: &Bundle, sell: bool, pending: Pending) -> Move {
        self.g1871_share_move(entity, b, sell, pending)
    }

    fn g1871_share_move(&self, entity: &str, b: &Bundle, sell: bool, pending: Pending) -> Move {
        let st = self.g71();
        let shares: Vec<String> = b.shares.iter().map(|&i| st.shares.all[i].id()).collect();
        let share_indices: Vec<usize> = b.shares.iter().map(|&i| st.shares.all[i].index as usize).collect();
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
        let mut pending = pending;
        pending.percent = Some(b.percent);
        Move { action, price: None, shares, pending }
    }

    /// The Union Bank's purchase fields: `purchase_for: -1`, `borrow_from`
    /// the owner.
    fn g1871_ub_pending(pid: u32) -> Pending {
        Pending { purchase_for: Some(-1), borrow_from: Some(pid as i64), ..Pending::default() }
    }

    fn g1871_gen_stock(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Player(pid) = *ent else { return };
        let me = pid.to_string();
        let holder = EntityId::player(pid);
        let actions = self.g1871_bsps_actions(ent);
        let corps = self.g71().corporations.clone();
        let help = self.g1871_ub_owner_can_help(pid);
        if actions.contains(&"sell_shares") {
            for c in &corps {
                for b in self.g1871_bundles_for_corporation(&holder, c) {
                    if self.g1871_can_sell(&holder, &b) {
                        out.push(self.g1871_share_move(&me, &b, true, Pending::default()));
                    }
                }
            }
        }
        if actions.contains(&"par") {
            let pars: Vec<(usize, usize)> = self.g71().market.par_prices.clone();
            for c in &corps {
                if !self.g1871_can_par(c) {
                    continue;
                }
                for &at in &pars {
                    let Some(cell) = self.g71().market.cell(at) else { continue };
                    let (price, id) = (cell.price, cell.id());
                    let action = Action::Par { entity_id: me.clone(), corporation_sym: c.clone(), share_price: price };
                    // get_par_prices: the president's certificate affordable
                    if price * 2 <= self.g1871_player_cash(pid) {
                        let mut m = Move::plain(action.clone());
                        m.pending.share_price_id = Some(id.clone());
                        out.push(m);
                    }
                    // get_par_prices_with_help: with the Union Bank's cash
                    if help && price * 2 <= self.g1871_player_cash(pid) + self.g71().ub_cash {
                        let mut m = Move::plain(action);
                        m.pending = Self::g1871_ub_pending(pid);
                        m.pending.share_price_id = Some(id);
                        out.push(m);
                    }
                }
            }
        }
        if actions.contains(&"buy_shares") {
            for c in &corps {
                if !self.g71().corps.get(c).map_or(false, |s| s.ipoed) {
                    continue;
                }
                for h in [EntityId::market(), EntityId::corporation(c)] {
                    let st = self.g71();
                    let Some(&first) = st.shares.shares_of(&h, c).iter().find(|&&i| st.shares.all[i].buyable) else { continue };
                    let b = Bundle { corp: c.clone(), shares: vec![first], percent: st.shares.all[first].percent };
                    if self.g1871_can_buy(&holder, &b) {
                        out.push(self.g1871_share_move(&me, &b, false, Pending::default()));
                    }
                    if help && self.g1871_can_buy(&ub_id(), &b) {
                        out.push(self.g1871_share_move(&me, &b, false, Self::g1871_ub_pending(pid)));
                    }
                }
            }
        }
        // the exchanges: the player's companies' buy_shares (Ruby's Exchange
        // step lists them whatever BuySellParSplitShares lists, a must-sell
        // turn too)
        self.g1871_gen_exchanges(out);
        if actions.contains(&"split") {
            self.g1871_gen_splits(pid, out);
        }
        if actions.contains(&"pass") {
            out.push(Move::plain(Action::Pass { entity_id: me }));
        }
    }

    /// G1871::Step::Exchange's moves (the stock round's first step, not
    /// blocking, so Ruby's `actions_for(company)` lists them while the split
    /// or BuySellParSplitShares blocks): `buy_shares` of each certificate the
    /// round's player's MC / VR / SB / IB may take (`can_exchange?`:
    /// `owning_player_sr_turn`).
    fn g1871_gen_exchanges(&self, out: &mut Vec<Move>) {
        let Some(Ent::Player(pid)) = self.g1871_round_entity() else { return };
        let Some(ei) = self.r71().steps.iter().position(|s| *s == Step::Exchange) else { return };
        if !self.g1871_step_active(ei) {
            return;
        }
        for co in self.g71().player_companies.get(&pid).cloned().unwrap_or_default() {
            if self.g1871_exchange_actions(&Ent::Company(co.clone())).is_empty() {
                continue;
            }
            for i in self.g1871_exchange_candidates(&co) {
                let pct = self.g71().shares.all[i].percent;
                let b = Bundle { corp: self.g71().shares.all[i].corp.clone(), shares: vec![i], percent: pct };
                let mut p = Pending::default();
                p.entity_type = Some("company".to_string());
                out.push(self.g1871_share_move(&co, &b, false, p));
            }
        }
    }

    /// The 18xx.games action dict of a move (the state BEFORE it).
    pub fn g1871_move_wire(&self, m: &Move) -> Value {
        let a = &m.action;
        let mut o = Map::new();
        o.insert("type".into(), json!(a.action_type()));
        let eid = a.entity_id().to_string();
        let (ent_val, ent_type) = match self.g1871_entity_typed(&eid, m.pending.entity_type.as_deref()) {
            Ent::Player(p) => (json!(p), "player"),
            Ent::UnionBank => (json!(-1), "player"),
            Ent::Corp(c) => (json!(c), "corporation"),
            Ent::Company(c) => (json!(c), "company"),
        };
        o.insert("entity".into(), ent_val);
        o.insert("entity_type".into(), json!(ent_type));
        match a {
            Action::Offer { company_sym, .. } => {
                o.insert("company".into(), json!(company_sym));
            }
            Action::Bid { company_sym, price, .. } => {
                o.insert("company".into(), json!(company_sym));
                o.insert("price".into(), json!(price));
            }
            Action::Par { corporation_sym, share_price, .. } => {
                o.insert("corporation".into(), json!(corporation_sym));
                match &m.pending.share_price_id {
                    Some(id) => o.insert("share_price".into(), json!(id)),
                    None => o.insert("share_price".into(), json!(share_price)),
                };
            }
            Action::BuyShares { percent, .. } | Action::SellShares { percent, .. } => {
                o.insert("shares".into(), json!(m.shares));
                o.insert("percent".into(), json!(percent));
            }
            Action::Split { corporation_sym, .. } => {
                o.insert("corporation".into(), json!(corporation_sym));
            }
            Action::Choose { choice, .. } => {
                // (a token's index and an amount are numbers, as the records')
                match choice.parse::<i64>() {
                    Ok(n) => o.insert("choice".into(), json!(n)),
                    Err(_) => o.insert("choice".into(), json!(choice)),
                };
            }
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                o.insert("hex".into(), json!(hex_id));
                o.insert("tile".into(), json!(tile_id));
                o.insert("rotation".into(), json!(rotation));
            }
            Action::PlaceToken { hex_id, city_index, .. } => {
                o.insert("city".into(), json!(self.g1871_city_wire(hex_id, *city_index)));
                o.insert("tokener".into(), json!(eid));
            }
            Action::RunRoutes { routes, .. } => {
                o.insert("routes".into(), BaseGame::g1871_routes_wire(routes));
                o.insert("extra_revenue".into(), json!(0));
            }
            Action::Dividend { kind, .. } => {
                o.insert("kind".into(), json!(kind.as_str()));
            }
            Action::BuyTrain { train_name, price, variant, .. } => {
                o.insert("train".into(), json!(train_name));
                o.insert("price".into(), json!(price));
                if let Some(v) = variant {
                    o.insert("variant".into(), json!(v));
                }
            }
            Action::DiscardTrain { train_name, .. } => {
                o.insert("train".into(), json!(train_name));
            }
            Action::BuyCompany { company_sym, price, .. } => {
                o.insert("company".into(), json!(company_sym));
                o.insert("price".into(), json!(price));
            }
            _ => {}
        }
        for (k, v) in [("purchase_for", m.pending.purchase_for), ("borrow_from", m.pending.borrow_from)] {
            if let Some(id) = v {
                o.insert(format!("{k}_type"), json!("player"));
                o.insert(k.into(), json!(id));
            }
        }
        Value::Object(o)
    }
}
