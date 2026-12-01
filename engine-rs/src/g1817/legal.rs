//! 1817 legal-move generation in the generic action-dict shape
//! (docs/RUST_PORT_1817_1871_1846.md §0.1 decision 3): for the live state,
//! one [`Move`] per distinct choice the acting entity has — an 18xx.games
//! action dict plus, where a price is free, an OPEN price range
//! ([`PriceRange`], the type 1867's and 1822's generators use; the move's
//! action holds the range's low end).
//!
//! Soundness: each candidate is built from the rules the step checks, then
//! applied to a clone (a ranged move at both ends of its range), so every
//! move offered is one the engine — and Ruby, which the engine follows —
//! accepts. Which steps generate what is [`g1817_generator_status`]; the
//! steps of the stages not ported yet generate nothing.
//!
//! The cross-player policy (`GameTitle::generator_cross_player`,
//! RESTRICTED by default, `policy="rules"` for Ruby's set) is taken and
//! kept for the stages that have cross-player choices (trains bought from
//! another player's corporation, the merger and acquisition rounds); no
//! move of the auction or the stock round involves another player's
//! holdings, so both policies give the same moves there.

use serde_json::{json, Map, Value};

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::corp::Bundle;
use super::stock::{subset_sums, MIN_BID};
use super::{Ent, Step};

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
            Action::Bid { price, .. } | Action::CorporationBid { price, .. } | Action::BuyTrain { price, .. } => *price = p,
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

/// The status table: every action type a 1817 step can offer.
pub fn g1817_generator_status(step: Step, action_type: &str) -> GenStatus {
    use GenStatus::*;
    match (step, action_type) {
        (Step::SelectionAuction, "bid" | "pass") => Generated,
        (Step::HomeToken, "place_token") => Generated,
        (
            Step::BuySellParShares,
            "bid" | "pass" | "choose" | "assign" | "buy_shares" | "sell_shares" | "short" | "take_loan",
        ) => Generated,
        (Step::SelectionAuction | Step::HomeToken | Step::BuySellParShares, _) => {
            ReplayOnly("not offered by this step in 1817")
        }
        // the operating round
        (Step::Loan, "take_loan" | "payoff_loan" | "pass") => Generated,
        (Step::SpecialTrack, "lay_tile") => Generated,
        (Step::SpecialTrack, "pass") => ReplayOnly("Ruby offers it but refuses it (no ability holds the step in 1817)"),
        (Step::Assign, "assign") => Generated,
        (Step::Track, "lay_tile" | "pass") => Generated,
        (Step::Token, "place_token" | "pass") => Generated,
        (Step::Route, "run_routes") => Generated,
        (Step::Dividend, "dividend") => Generated,
        // (also the acting president's other crowded corporations':
        // `g1817_discard_others`; another president's, and the other moves
        // Ruby takes out of turn: `g1817_out_of_turn_moves_with`)
        (Step::DiscardTrain, "discard_train") => Generated,
        (Step::BuyTrain, "buy_train" | "pass") => Generated,
        (Step::BuyTrain, "sell_shares") => {
            ReplayOnly("the president's emergency sale: no train is ever forced in 1817 (MUST_BUY_TRAIN :never), so the sale buys nothing")
        }
        (Step::CashCrisis, "sell_shares") => Generated,
        (Step::Bankrupt, "bankrupt") => Generated,
        // the merger and acquisition rounds
        (Step::ReduceTokens, "remove_token") => Generated,
        (Step::PostConversion, "buy_shares" | "sell_shares" | "pass") => Generated,
        (Step::PostConversionLoans, "take_loan" | "pass") => Generated,
        (Step::Conversion, "convert" | "merge" | "pass") => Generated,
        (Step::Acquire, "bid" | "assign" | "merge" | "take_loan" | "payoff_loan" | "pass") => Generated,
        (
            Step::Loan | Step::SpecialTrack | Step::Assign | Step::Track | Step::Token | Step::Route | Step::Dividend
            | Step::DiscardTrain | Step::BuyTrain | Step::CashCrisis | Step::Bankrupt | Step::ReduceTokens
            | Step::PostConversion | Step::PostConversionLoans | Step::Conversion | Step::Acquire,
            _,
        ) => ReplayOnly("not offered by this step in 1817"),
    }
}

/// The grid prices of `[a, b]` on `min + k * step` (empty: None).
fn grid(a: i32, b: i32, min: i32, step: i32) -> Option<(i32, i32)> {
    let a = a.max(min);
    let lo = min + (a - min + step - 1).div_euclid(step) * step;
    let hi = min + (b - min).div_euclid(step) * step;
    (lo <= hi).then_some((lo, hi))
}

impl BaseGame {
    /// The legal moves under the title's cross-player policy.
    pub fn g1817_legal_moves(&mut self) -> Vec<Move> {
        let policy = self.title_def().generator_cross_player();
        self.g1817_legal_moves_with(policy)
    }

    /// The legal moves under `policy` (see the module docs).
    pub fn g1817_legal_moves_with(&mut self, policy: CrossPlayerPolicy) -> Vec<Move> {
        if self.finished || self.g1817.is_none() {
            return Vec::new();
        }
        // (the generator's own questions leave Ruby's graph caches as the
        // replay's would be)
        let memo =
            (self.g17().rb_tokens.snapshot(), self.g17().rb_routes.snapshot(), self.g17().rb_graphs.snapshot());
        let out = self.g1817_legal_moves_inner(policy);
        self.g17().rb_tokens.restore(memo.0);
        self.g17().rb_routes.restore(memo.1);
        self.g17().rb_graphs.restore(memo.2);
        out
    }

    fn g1817_legal_moves_inner(&mut self, policy: CrossPlayerPolicy) -> Vec<Move> {
        let Some(bi) = self.g1817_active_step() else { return Vec::new() };
        let Some(ent) = self.g1817_step_current_entity(bi) else { return Vec::new() };
        let step = self.r17().steps[bi];
        let mut cands: Vec<Move> = Vec::new();
        match step {
            Step::SelectionAuction => self.g1817_gen_selection_auction(&ent, &mut cands),
            Step::HomeToken => self.g1817_gen_home_token(&ent, &mut cands),
            Step::BuySellParShares => self.g1817_gen_bsps(&ent, &mut cands),
            _ if self.r17().kind == super::RoundKind::Operating => self.g1817_gen_or(bi, &ent, policy, &mut cands),
            _ if matches!(self.r17().kind, super::RoundKind::Merger | super::RoundKind::Acquisition) => {
                self.g1817_gen_ma(bi, &ent, policy, &mut cands)
            }
            _ => {}
        }
        // While DiscardTrain blocks, Ruby also takes the acting player's
        // other entities' moves (`g1817_discard_others`).
        for e in self.g1817_discard_others(bi, &ent) {
            match self.r17().kind {
                super::RoundKind::Operating => self.g1817_gen_or_entity(bi, &e, policy, &mut cands),
                super::RoundKind::Merger | super::RoundKind::Acquisition => {
                    self.g1817_gen_ma(bi, &e, policy, &mut cands)
                }
                _ => {}
            }
        }
        cands.into_iter().filter(|m| self.g1817_move_applies(m)).collect()
    }

    /// The moves Ruby takes now out of turn, from an entity the generator
    /// (`g1817_legal_moves`) doesn't move for: its Acquire, PostConversion
    /// and PostConversionLoans steps check no turn, and while DiscardTrain
    /// blocks it takes any crowded corporation's discard and the operating
    /// corporation's loan. The generator moves for the acting entity (and
    /// its companies in the operating round, and while DiscardTrain blocks
    /// the acting president's other corporations, `g1817_discard_others`);
    /// these are the other entities' moves, of any player, the acting one's
    /// included: per player in Ruby's order, the player's own moves, then
    /// those of the corporations they preside (the corporations' order),
    /// each with the deciding player and applied to a clone as the
    /// generator's are; not the acting entity's own decisions, which Ruby
    /// also takes from anyone (Acquire's offer, and its pass outside an
    /// auction). They are what a table may let a player interject; the
    /// generator's moves take turns, so RL and the pins never see them.
    pub fn g1817_out_of_turn_moves_with(&mut self, policy: CrossPlayerPolicy) -> Vec<(u32, Move)> {
        if self.finished || self.g1817.is_none() {
            return Vec::new();
        }
        let memo =
            (self.g17().rb_tokens.snapshot(), self.g17().rb_routes.snapshot(), self.g17().rb_graphs.snapshot());
        let out = self.g1817_out_of_turn_inner(policy);
        self.g17().rb_tokens.restore(memo.0);
        self.g17().rb_routes.restore(memo.1);
        self.g17().rb_graphs.restore(memo.2);
        out
    }

    fn g1817_out_of_turn_inner(&mut self, policy: CrossPlayerPolicy) -> Vec<(u32, Move)> {
        let Some(bi) = self.g1817_active_step() else { return Vec::new() };
        let Some(ent) = self.g1817_step_current_entity(bi) else { return Vec::new() };
        let kind = self.r17().kind;
        // (the auction's and the stock round's steps check the turn)
        if !matches!(kind, super::RoundKind::Operating | super::RoundKind::Merger | super::RoundKind::Acquisition) {
            return Vec::new();
        }
        // the entities the generator moves for
        let mut own = vec![ent.clone()];
        own.extend(self.g1817_discard_others(bi, &ent));
        let pids: Vec<u32> = self.players.iter().map(|p| p.id).collect();
        let mut out = Vec::new();
        for pid in pids {
            let mut ents = vec![Ent::Player(pid)];
            ents.extend(
                self.corporations.iter().filter(|c| self.g1817_president(&c.sym) == Some(pid)).map(|c| Ent::Corp(c.sym.clone())),
            );
            for e in ents {
                if own.contains(&e) {
                    continue;
                }
                let mut cands = Vec::new();
                if kind == super::RoundKind::Operating {
                    self.g1817_gen_or_entity(bi, &e, policy, &mut cands);
                } else {
                    self.g1817_gen_ma(bi, &e, policy, &mut cands);
                }
                // Ruby's Acquire also takes from anyone the decisions that
                // are the acting entity's: the offer of a corporation for
                // sale (assign), and a pass, which while a corporation is
                // offered declines the offer for its owner and while a buyer
                // decides its loans passes them for it. Those are no
                // interjections; a pass is one while the auction runs (that
                // player leaves it).
                if kind == super::RoundKind::Acquisition {
                    let ma = self.ma17();
                    let auction = ma.auctioning.is_some() && ma.offer.is_none() && ma.buyer.is_none();
                    cands.retain(|m| match m.action {
                        Action::Assign { .. } => false,
                        Action::Pass { .. } => auction,
                        _ => true,
                    });
                }
                out.extend(cands.into_iter().filter(|m| self.g1817_move_applies(m)).map(|m| (pid, m)));
            }
        }
        out
    }

    /// The player who decides for an entity: a player itself, a
    /// corporation's president, a company's owner (or its corporation's
    /// president).
    pub(crate) fn g1817_ent_player(&self, ent: &Ent) -> Option<u32> {
        match ent {
            Ent::Player(p) => Some(*p),
            Ent::Corp(c) => self.g1817_president(c),
            Ent::Company(co) => {
                let o = self.companies[self.g1817_co_idx(co)?].owner.clone();
                match o.corp_sym() {
                    Some(c) => self.g1817_president(c),
                    None => o.player_id(),
                }
            }
        }
    }

    /// While DiscardTrain blocks (`bi`) for a crowded corporation, the other
    /// entities whose moves Ruby also takes then, among those of the same
    /// president: Ruby's DiscardTrain takes any crowded corporation's
    /// discard (`actions` checks `crowded_corps.include?`, not the turn),
    /// and in the operating round the Loan step before it takes the
    /// operating corporation's loan (it doesn't block). The operating
    /// corporation first, then the crowded ones in Ruby's order. Those of
    /// another president are moves out of turn (`g1817_out_of_turn_moves`):
    /// the generator's moves are the acting player's.
    pub(crate) fn g1817_discard_others(&self, bi: usize, ent: &Ent) -> Vec<Ent> {
        if self.r17().steps[bi] != Step::DiscardTrain {
            return Vec::new();
        }
        let Ent::Corp(x) = ent else { return Vec::new() };
        let Some(q) = self.g1817_president(x) else { return Vec::new() };
        let mut cands: Vec<String> = self.g1817_or_entity().into_iter().collect();
        cands.extend(self.g1817_crowded_corps());
        let mut seen: Vec<String> = vec![x.clone()];
        let mut out = Vec::new();
        for c in cands {
            if seen.contains(&c) {
                continue;
            }
            seen.push(c.clone());
            if self.g1817_president(&c) == Some(q) {
                out.push(Ent::Corp(c));
            }
        }
        out
    }

    /// The move applies to a clone (a ranged move at both ends).
    fn g1817_move_applies(&self, m: &Move) -> bool {
        let ends: Vec<Move> = match m.price {
            Some(r) if r.hi != r.lo => vec![m.with_price(r.lo), m.with_price(r.hi)],
            _ => vec![m.clone()],
        };
        ends.iter().all(|e| {
            let mut g = self.clone_for_search_without_log();
            g.g1817_process_action(&e.action).is_ok()
        })
    }

    fn g1817_gen_selection_auction(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Player(pid) = *ent else { return };
        let actions = self.g1817_auction_actions(ent);
        let inc = self.fam17().min_bid_increment;
        let a = &self.r17().auction;
        let lots: Vec<String> = match a.auctioning_with_bids() {
            Some(c) => vec![c.to_string()],
            None => a.companies.iter().filter(|c| self.g1817_auction_may_bid(c)).cloned().collect(),
        };
        if actions.contains(&"bid") {
            for c in lots {
                let min = self.g1817_auction_min_bid(&c);
                let cash = self.g1817_auction_max_bid(pid, &c);
                if let Some((lo, hi)) = grid(min, cash, min, inc) {
                    out.push(Move {
                        action: Action::Bid { entity_id: pid.to_string(), company_sym: c, price: lo },
                        price: Some(PriceRange { lo, hi, step: inc }),
                        shares: Vec::new(),
                    });
                }
            }
        }
        if actions.contains(&"pass") {
            out.push(Move::plain(Action::Pass { entity_id: pid.to_string() }));
        }
    }

    fn g1817_gen_home_token(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Corp(corp) = ent else { return };
        let Some(p) = self.sr().pending_tokens.first() else { return };
        for hex in &p.hexes {
            let Some(&hi) = self.hex_idx.get(hex.as_str()) else { continue };
            for c in 0..self.hexes[hi].tile.cities.len() {
                if self.g1817_city_tokenable(corp, hi, c) {
                    out.push(Move::plain(Action::PlaceToken {
                        entity_id: corp.clone(),
                        hex_id: hex.clone(),
                        city_index: c as u8,
                    }));
                }
            }
        }
    }

    /// The prices from `min` up to `max` on the bid grid that are some subset
    /// of the player's privates plus cash (validate_bid), as maximal ranges.
    fn g1817_bid_ranges(&self, pid: u32, min: i32, max: i32) -> Vec<(i32, i32)> {
        let inc = self.fam17().min_bid_increment;
        let me = EntityId::player(pid);
        let values: Vec<i32> =
            self.companies.iter().filter(|c| !c.closed && c.owner == me).map(|c| c.value).collect();
        let cash = self.g1817_player_cash(pid);
        let mut iv: Vec<(i32, i32)> =
            subset_sums(&values).into_iter().filter_map(|o| grid(o, (o + cash).min(max), min, inc)).collect();
        iv.sort_unstable();
        let mut merged: Vec<(i32, i32)> = Vec::new();
        for (lo, hi) in iv {
            match merged.last_mut() {
                Some(last) if lo <= last.1 + inc => last.1 = last.1.max(hi),
                _ => merged.push((lo, hi)),
            }
        }
        merged
    }

    fn g1817_corp_bid_moves(&self, pid: u32, corp: &str, min: i32, out: &mut Vec<Move>) {
        let max = self.g1817_sr_max_bid(pid);
        let inc = self.fam17().min_bid_increment;
        for (lo, hi) in self.g1817_bid_ranges(pid, min, max) {
            out.push(Move {
                action: Action::CorporationBid { entity_id: pid.to_string(), corporation_sym: corp.to_string(), price: lo },
                price: Some(PriceRange { lo, hi, step: inc }),
                shares: Vec::new(),
            });
        }
    }

    pub(crate) fn g1817_share_move(&self, entity: &str, b: &Bundle, sell: bool) -> Move {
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

    /// One buyable share of each size a holder has (the first in its list).
    fn g1817_buy_candidates(&self, holder: &EntityId, corp: &str) -> Vec<Bundle> {
        let mut seen: Vec<i32> = Vec::new();
        let mut out = Vec::new();
        for i in self.g1817_shares_of(holder, corp) {
            let Some(s) = self.g1817_share(corp, i) else { continue };
            if !s.buyable || s.percent <= 0 || s.president || seen.contains(&s.percent) {
                continue;
            }
            seen.push(s.percent);
            out.push(Bundle { corp: corp.to_string(), shares: vec![i], percent: s.percent });
        }
        out
    }

    fn g1817_gen_bsps(&self, ent: &Ent, out: &mut Vec<Move>) {
        let Ent::Player(pid) = *ent else { return };
        let me = pid.to_string();
        let actions = self.g1817_bsps_actions(ent);
        let st = self.sr();
        if actions.contains(&"choose") {
            for &size in self.fam17().sizes_in_phase(&self.phase.name) {
                out.push(Move::plain(Action::Choose { entity_id: me.clone(), choice: size.to_string() }));
            }
        }
        if actions.contains(&"assign") {
            for c in self.g1817_available_subsidiaries(pid) {
                out.push(Move::plain(Action::Assign {
                    entity_id: me.clone(),
                    target: c,
                    target_type: "company".to_string(),
                }));
            }
        }
        if actions.contains(&"bid") {
            match &st.auctioning {
                Some(corp) => {
                    let min = self.g1817_sr_min_bid();
                    self.g1817_corp_bid_moves(pid, corp, min, out);
                }
                None => {
                    for c in &self.corporations {
                        // (no IPO without an open city location: the printed
                        // rules 5.5, where Ruby dead-ends)
                        if !self.g17().corps.get(&c.sym).map_or(false, |s| s.ipoed)
                            && !self.g1817_home_token_locations(&c.sym).is_empty()
                        {
                            self.g1817_corp_bid_moves(pid, &c.sym, MIN_BID, out);
                        }
                    }
                }
            }
        }
        if actions.contains(&"buy_shares") {
            for c in &self.corporations {
                let sources = [EntityId::market(), EntityId::corporation(&c.sym)];
                for src in &sources {
                    for b in self.g1817_buy_candidates(src, &c.sym) {
                        if self.g1817_player_can_buy(pid, &b) {
                            out.push(self.g1817_share_move(&me, &b, false));
                        }
                    }
                }
            }
        }
        if actions.contains(&"sell_shares") {
            let holder = EntityId::player(pid);
            for c in &self.corporations {
                for b in self.g1817_bundles_for_corporation(&holder, &c.sym) {
                    if self.g1817_can_sell(pid, &b) {
                        out.push(self.g1817_share_move(&me, &b, true));
                    }
                }
            }
        }
        if actions.contains(&"short") {
            for c in &self.corporations {
                if self.g1817_can_short(pid, &c.sym) {
                    out.push(Move::plain(Action::Short { entity_id: me.clone(), corporation_sym: c.sym.clone() }));
                }
            }
        }
        if actions.contains(&"pass") {
            out.push(Move::plain(Action::Pass { entity_id: me.clone() }));
        }
        // the corporate actions of the player's corporations
        for corp in self.g1817_corporate_actors() {
            let ca = self.g1817_bsps_actions(&Ent::Corp(corp.clone()));
            if ca.contains(&"take_loan") {
                let loan = self.g17().loans.last().copied();
                out.push(Move::plain(Action::TakeLoan { entity_id: corp.clone(), loan }));
            }
            if ca.contains(&"buy_shares") {
                for b in self.g1817_redeemable_shares(&corp) {
                    out.push(self.g1817_share_move(&corp, &b, false));
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // The wire form (18xx.games action dicts)
    // -----------------------------------------------------------------------

    /// Ruby's id of a hex's tile (`"<name>-<index>"`; a preprinted tile is
    /// named after its hex).
    pub(crate) fn g1817_wire_tile_id(&self, hi: usize) -> String {
        let t = &self.hexes[hi].tile;
        if t.id.starts_with("preprinted_") || !t.id.contains('-') {
            format!("{}-{}", self.hexes[hi].id, (self.fam17().hex_index)(&self.hexes[hi].id))
        } else {
            t.id.clone()
        }
    }

    /// The 18xx.games action dict of a move (the state BEFORE it).
    pub fn g1817_move_wire(&self, m: &Move) -> Value {
        let a = &m.action;
        let mut o = Map::new();
        o.insert("type".into(), json!(a.action_type()));
        let eid = a.entity_id().to_string();
        let (ent_val, ent_type) = match self.g1817_entity(&eid) {
            Ent::Player(p) => (json!(p), "player"),
            Ent::Corp(c) => (json!(c), "corporation"),
            Ent::Company(c) => (json!(c), "company"),
        };
        o.insert("entity".into(), ent_val);
        o.insert("entity_type".into(), json!(ent_type));
        match a {
            Action::Bid { company_sym, price, .. } => {
                o.insert("company".into(), json!(company_sym));
                o.insert("price".into(), json!(price));
            }
            Action::CorporationBid { corporation_sym, price, .. } => {
                o.insert("corporation".into(), json!(corporation_sym));
                o.insert("price".into(), json!(price));
            }
            Action::PlaceToken { hex_id, city_index, .. } => {
                if let Some(&hi) = self.hex_idx.get(hex_id.as_str()) {
                    let tid = self.g1817_wire_tile_id(hi);
                    o.insert("city".into(), json!(format!("{tid}-{city_index}")));
                    o.insert("slot".into(), json!(self.g1817_city_open_slot(hi, *city_index as usize).unwrap_or(0)));
                    o.insert("tokener".into(), json!(eid));
                }
            }
            Action::Choose { choice, .. } => {
                match choice.parse::<i64>() {
                    Ok(n) => o.insert("choice".into(), json!(n)),
                    Err(_) => o.insert("choice".into(), json!(choice)),
                };
            }
            Action::Assign { target, target_type, .. } => {
                o.insert("target".into(), json!(target));
                o.insert("target_type".into(), json!(target_type));
            }
            Action::BuyShares { percent, .. } | Action::SellShares { percent, .. } => {
                o.insert("shares".into(), json!(m.shares));
                o.insert("percent".into(), json!(percent));
            }
            Action::Short { corporation_sym, .. } => {
                o.insert("corporation".into(), json!(corporation_sym));
            }
            Action::TakeLoan { loan, .. } | Action::PayoffLoan { loan, .. } => {
                o.insert("loan".into(), json!(loan));
            }
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                o.insert("hex".into(), json!(hex_id));
                o.insert("tile".into(), json!(tile_id));
                o.insert("rotation".into(), json!(rotation));
            }
            Action::RunRoutes { routes, extra_revenue, .. } => {
                // no `revenue`: Ruby prices (and checks) each route itself
                let rs: Vec<Value> = routes
                    .iter()
                    .map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes}))
                    .collect();
                o.insert("routes".into(), json!(rs));
                o.insert("extra_revenue".into(), json!(extra_revenue));
                o.insert("subsidy".into(), json!(0));
            }
            Action::Dividend { kind, .. } => {
                let k = match kind {
                    crate::actions::DividendKind::Payout => "payout",
                    crate::actions::DividendKind::Half => "half",
                    crate::actions::DividendKind::Withhold => "withhold",
                };
                o.insert("kind".into(), json!(k));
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
            Action::Merge { corporation_sym, .. } => {
                o.insert("corporation".into(), json!(corporation_sym));
            }
            Action::RemoveToken { hex_id, city_index, slot, .. } => {
                if let Some(&hi) = self.hex_idx.get(hex_id.as_str()) {
                    let tid = self.g1817_wire_tile_id(hi);
                    o.insert("city".into(), json!(format!("{tid}-{city_index}")));
                    o.insert("slot".into(), json!(slot));
                }
            }
            _ => {}
        }
        Value::Object(o)
    }
}
