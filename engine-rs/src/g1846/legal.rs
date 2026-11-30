//! 1846 legal-move generation in the generic action-dict shape
//! (docs/RUST_PORT_1817_1871_1846.md §0.1 decision 3, §12.1): for the live
//! state, one [`Move`] per distinct choice the acting entity has — an
//! 18xx.games action dict plus, where a price is free, an OPEN price range
//! ([`PriceRange`], the type 1867's, 1822's and 1817's generators use; the
//! move's action holds the range's low end). No move of the draft or the
//! stock round has a free price (the draft's bid price is ignored; shares
//! cost the market price), so every move there is plain; the operating
//! round has the ranges (`buy_company` at $1 .. face, trains between
//! corporations).
//!
//! Soundness: each candidate is built from the rules the step checks, then
//! applied to a clone, so every move offered is one the engine — and Ruby,
//! which the engine follows — accepts. Which steps generate what is
//! [`g1846_generator_status`]: every step's actions but two replay-only
//! passes no 1846 step offers. The operating round's moves are
//! `legal_or.rs`'s.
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
//! **Held-back moves** (docs/RUST_PORT_1817_1871_1846.md §12.41): a sale —
//! or any stock-round move — after which the engine records a Ruby dead end
//! (it goes on by the printed rules where Ruby's game stops: the stock
//! round's close cell, the operating round's stale memoized step or closed
//! last operator, the emergency sale's `must_spend`), an emergency sale
//! after which Ruby leaves the corporation no way on, and a player's sale of
//! a receivership corporation's shares (G1846#sellable_bundles lists none)
//! are offered only where no other move is left. Replay takes every such
//! move Ruby takes.
//!
//! **The cross-player policy** (`GameTitle::generator_cross_player`,
//! RESTRICTED by default, `policy="rules"` for Ruby's set) is taken and kept
//! for the operating round, which has the cross-player choices (trains from
//! another player's corporation, `buy_company` of another player's private
//! or minor); where it leaves no move, the dropped moves are offered (the
//! fallback of g1822 and g1867). No move of the draft or the stock round
//! involves another player's holdings, so both policies give the same moves
//! there.

use std::collections::HashMap;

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
    /// A company's issue or redemption: the bundle's `share_price` (Ruby
    /// trusts the action's; the wire carries it).
    pub share_price: Option<i32>,
}

impl Move {
    pub(crate) fn plain(action: Action) -> Move {
        Move { action, price: None, shares: Vec::new(), share_price: None }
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
        (Step::Assign, "assign") => Generated,
        (Step::Assign, "pass") => Generated,
        (Step::DiscardTrain, "discard_train") => Generated,
        (Step::Bankrupt, "bankrupt") => Generated,
        (Step::SpecialToken, "place_token") => Generated,
        (Step::SpecialToken, "pass") => ReplayOnly("SpecialToken's pass is a teleport's; 1846 has none"),
        (Step::SpecialTrack, "lay_tile" | "pass") => Generated,
        (Step::BuyCompany | Step::BuyCompanyBlocks, "buy_company" | "pass") => Generated,
        (Step::IssueShares, "buy_shares" | "sell_shares") => Generated,
        (Step::IssueShares, "pass") => ReplayOnly("IssueShares does not block in 1846: no pass is offered"),
        (Step::TrackAndToken, "lay_tile" | "place_token" | "pass") => Generated,
        (Step::Route, "run_routes") => Generated,
        (Step::Dividend, "dividend") => Generated,
        (Step::BuyTrain, "buy_train" | "sell_shares" | "pass") => Generated,
        (
            Step::Assign
            | Step::DiscardTrain
            | Step::Bankrupt
            | Step::SpecialToken
            | Step::SpecialTrack
            | Step::BuyCompany
            | Step::BuyCompanyBlocks
            | Step::IssueShares
            | Step::TrackAndToken
            | Step::Route
            | Step::Dividend
            | Step::BuyTrain,
            _,
        ) => ReplayOnly("not offered by this step"),
    }
}

impl BaseGame {
    /// Whether the live round's steps are ported (the generator moves there):
    /// every round is, since the operating round's stage.
    pub fn g1846_round_ported(&self) -> bool {
        self.g1846.is_some() && !self.finished
    }

    /// The legal moves under the title's cross-player policy.
    pub fn g1846_legal_moves(&mut self) -> Vec<Move> {
        let policy = self.title_def().generator_cross_player();
        self.g1846_legal_moves_with(policy)
    }

    /// The legal moves under `policy` (see the module docs).
    pub fn g1846_legal_moves_with(&mut self, policy: CrossPlayerPolicy) -> Vec<Move> {
        let (out, held_back) = self.g1846_legal_moves_split(policy);
        if out.is_empty() && policy != CrossPlayerPolicy::RULES && self.g1846.is_some() && self.r46().kind == RoundKind::Operating {
            // the cross-player fallback (g1822's and g1867's CROSS_FALLBACK):
            // where the policy leaves nothing, the moves it dropped (a train
            // from another player's corporation, another player's private or
            // minor) are the corporation's only way on — e.g. after a
            // president's emergency sale the depot's variants can fall below
            // `must_spend` while the other corporations' trains stay buyable
            return self.g1846_legal_moves_with(CrossPlayerPolicy::RULES);
        }
        if out.is_empty() {
            // (only the held-back moves are left: sales off Ruby's menu, or
            // moves into a Ruby dead end, where the engine goes on by the
            // printed rules)
            return held_back;
        }
        out
    }

    /// The generator's moves under `policy` before its two fallbacks: (the
    /// moves offered, the held-back moves). `g1846_legal_moves_with` offers
    /// the first list, else (the operating round, a policy other than
    /// RULES) Ruby's set, else the second list. The site layer reads both
    /// lists (its menus have no cross-player fallback, and a posted
    /// held-back move is one the printed rules allow).
    pub(crate) fn g1846_legal_moves_split(&mut self, policy: CrossPlayerPolicy) -> (Vec<Move>, Vec<Move>) {
        if self.finished || self.g1846.is_none() {
            return (Vec::new(), Vec::new());
        }
        let Some(bi) = self.g1846_active_step() else { return (Vec::new(), Vec::new()) };
        let Some(ent) = self.g1846_step_current_entity(bi) else { return (Vec::new(), Vec::new()) };
        let mut cands: Vec<Move> = Vec::new();
        match self.r46().steps[bi] {
            Step::DraftDistribution => self.g1846_gen_draft(&ent, &mut cands),
            Step::BuySellParShares => self.g1846_gen_bsps(&ent, &mut cands),
            Step::DiscardTrain | Step::Assign if self.r46().kind != RoundKind::Operating => {
                // (the stock round's DiscardTrain / Assign never act in 1846)
            }
            _ => {
                // the operating round: snapshot Ruby's graph caches (the
                // generator's questions must not leave answers Ruby's replay
                // never asked)
                let (t, r, g) = (self.g46().rb_tokens.snapshot(), self.g46().rb_routes.snapshot(), self.g46().rb_graphs.snapshot());
                let memo = self.r46().memo.clone();
                self.g1846_gen_or(bi, &ent, policy, &mut cands);
                self.g46().rb_tokens.restore(t);
                self.g46().rb_routes.restore(r);
                self.g46().rb_graphs.restore(g);
                self.r46m().memo = memo;
            }
        }
        // the same move twice (an entity's step and its company's) once
        let mut seen: Vec<String> = Vec::new();
        let mut out = Vec::new();
        let mut held_back = Vec::new();
        let mut memo = HashMap::new();
        for m in cands {
            let key = format!("{}|{:?}", self.g1846_move_wire(&m), m.price.map(|r| (r.lo, r.hi)));
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);
            let Some(held) = self.g1846_move_check(&m, &mut memo) else { continue };
            if !self.g1846_pair_completes(&m, policy) {
                continue;
            }
            if held {
                held_back.push(m);
            } else {
                out.push(m);
            }
        }
        (out, held_back)
    }

    /// Whether the move applies (a ranged move at both ends: `None` if
    /// not), and whether the generator holds it back: a sale off Ruby's menu
    /// ([`Self::g1846_sale_off_rubys_menu`]) or into a Ruby dead end
    /// ([`Self::g1846_sale_dead_ends`]), or another stock-round move after
    /// which the engine records a Ruby dead end (a buy of a share of a
    /// corporation a bankruptcy left on the close cell: Ruby closes it at the
    /// stock round's next action, whatever it is, and a buy leaves Ruby's
    /// round with no active step where a pass would not; the printed rules
    /// closed it when its price reached the cell).
    fn g1846_move_check(&self, m: &Move, memo: &mut HashMap<String, bool>) -> Option<bool> {
        let ends: Vec<Move> = match m.price {
            Some(r) if r.hi != r.lo => vec![m.with_price(r.lo), m.with_price(r.hi)],
            _ => vec![m.clone()],
        };
        let mut held = false;
        for e in &ends {
            let mut g = self.clone_for_search_without_log();
            if g.g1846_apply_move(e).is_err() {
                return None;
            }
            if matches!(e.action, Action::SellShares { .. }) {
                if self.g1846_sale_off_rubys_menu(e) || self.g1846_sale_dead_ends(&g, memo) {
                    held = true;
                }
            } else if self.r46().kind == RoundKind::Stock && g.g46().ruby_dead_ends > self.g46().ruby_dead_ends {
                held = true;
            }
        }
        Some(held)
    }

    /// A player's sale of a receivership corporation's shares. Ruby's
    /// `process_sell_shares` takes it (the stock round's `can_sell?`, the
    /// emergency's), but G1846#sellable_bundles lists none of them — Ruby's
    /// menu, and the liquidity its emergency counts (`can_go_bankrupt?`,
    /// the bankruptcy's sales) — so the generator, like Ruby's menu, offers
    /// one only where no other move is left (a player who must sell and
    /// holds nothing else). Replay takes it.
    fn g1846_sale_off_rubys_menu(&self, m: &Move) -> bool {
        let Action::SellShares { entity_id, corporation_sym, .. } = &m.action else { return false };
        matches!(self.g1846_entity(entity_id), Ent::Player(_)) && self.g1846_receivership(corporation_sym)
    }

    /// Whether the generator holds the move back (it applies and is a sale
    /// off Ruby's menu or into a Ruby dead end, or another stock-round move
    /// into a Ruby dead end): offered only where no other move is left.
    #[cfg(test)]
    pub(crate) fn g1846_held_back(&self, m: &Move) -> bool {
        self.g1846_move_check(m, &mut HashMap::new()) == Some(true)
    }

    /// A sale (`after` is the state it leaves) that takes Ruby where it
    /// cannot go on, which the generator offers only where nothing else is
    /// left (the engine then goes on by the printed rules; the port log
    /// lists each dead end):
    /// - a sale after which the engine records a Ruby dead end
    ///   (`ruby_dead_ends` grows): in the stock round the close cell's
    ///   (a corporation sold into `0c` while its seller and the next player
    ///   have nothing left to do, so Ruby's round has no active step); in
    ///   the operating round the president's $10 sale that closes another
    ///   corporation into Ruby's stale memoized step or its closed last
    ///   operator, and the emergency sale or issue into Ruby's `must_spend`
    ///   dead end ([`BaseGame::g1846_ebuy_stuck`]). The printed rules allow
    ///   such a sale; Ruby's game stops there;
    /// - an emergency sale or issue (the operating corporation must buy a
    ///   train in BuyTrain, before and after) after which every way on the
    ///   generator offers ends in such a dead end, any number of further
    ///   sales deep ([`BaseGame::g1846_ebuy_way_on_full`]; `memo` is the
    ///   position's).
    fn g1846_sale_dead_ends(&self, after: &BaseGame, memo: &mut HashMap<String, bool>) -> bool {
        if after.g46().ruby_dead_ends > self.g46().ruby_dead_ends {
            return true;
        }
        if self.r46().kind != RoundKind::Operating {
            return false;
        }
        let Some(op) = self.g1846_or_entity() else { return false };
        self.g1846_ebuy_pending(&op) && after.g1846_ebuy_pending(&op) && !after.g1846_ebuy_way_on_full(&op, memo)
    }

    /// A company's first lay of a pair (`must_lay_together`: MC, O&I,
    /// Little Miami) is offered only if the company then has a move: Little
    /// Miami's second lay, or its pass, must connect H12 and G13 (Ruby's
    /// post-check), so a first lay no second can complete would leave the
    /// round with no legal action — Ruby's dead end; the printed rules allow
    /// no such lay (the port log lists this).
    fn g1846_pair_completes(&self, m: &Move, policy: CrossPlayerPolicy) -> bool {
        let Action::LayTile { entity_id, .. } = &m.action else { return true };
        if !matches!(self.g1846_entity(entity_id), Ent::Company(_)) {
            return true;
        }
        let mut g = self.clone_for_search_without_log();
        if g.g1846_apply_move(m).is_err() {
            return false;
        }
        if g.or46().st_company.as_deref() != Some(entity_id.as_str()) {
            return true;
        }
        g.g1846_has_legal_move(policy)
    }

    /// Whether `g1846_legal_moves_with(policy)` would offer anything: the
    /// same candidates, checks and fallback, stopping at the first move that
    /// passes (a pair's pass usually). `g1846_pair_completes` asks this of
    /// every first lay of a pair; building the whole list there made a
    /// corporation holding several pair companies (Michigan Central, Ohio &
    /// Indiana, Little Miami) cost minutes a position (the scrape's 258074
    /// @120). The answer is the list's emptiness exactly: a move offered
    /// under the policy, held back or not, makes the list non-empty (held
    /// moves are offered when nothing else is; in the operating round a
    /// policy other than RULES falls back to Ruby's set, whose candidates
    /// include the policy's).
    pub(crate) fn g1846_has_legal_move(&mut self, policy: CrossPlayerPolicy) -> bool {
        if self.finished || self.g1846.is_none() {
            return false;
        }
        let Some(bi) = self.g1846_active_step() else { return false };
        let Some(ent) = self.g1846_step_current_entity(bi) else { return false };
        let mut cands: Vec<Move> = Vec::new();
        match self.r46().steps[bi] {
            Step::DraftDistribution => self.g1846_gen_draft(&ent, &mut cands),
            Step::BuySellParShares => self.g1846_gen_bsps(&ent, &mut cands),
            Step::DiscardTrain | Step::Assign if self.r46().kind != RoundKind::Operating => {}
            _ => {
                let (t, r, g) = (self.g46().rb_tokens.snapshot(), self.g46().rb_routes.snapshot(), self.g46().rb_graphs.snapshot());
                let memo = self.r46().memo.clone();
                self.g1846_gen_or(bi, &ent, policy, &mut cands);
                self.g46().rb_tokens.restore(t);
                self.g46().rb_routes.restore(r);
                self.g46().rb_graphs.restore(g);
                self.r46m().memo = memo;
            }
        }
        let mut memo = HashMap::new();
        for m in &cands {
            if self.g1846_move_check(m, &mut memo).is_some() && self.g1846_pair_completes(m, policy) {
                return true;
            }
        }
        if policy != CrossPlayerPolicy::RULES && self.r46().kind == RoundKind::Operating {
            return self.g1846_has_legal_move(CrossPlayerPolicy::RULES);
        }
        false
    }

    /// Apply a move (its raw `share_price` / `percent` set first, as the
    /// PyO3 entry does for a recorded action).
    pub fn g1846_apply_move(&mut self, m: &Move) -> Result<(), crate::actions::GameError> {
        match &m.action {
            Action::BuyShares { percent, .. } | Action::SellShares { percent, .. } => {
                self.g1846_set_pending(m.share_price, Some(*percent as i32));
            }
            _ => {}
        }
        self.g1846_process_action(&m.action)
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
        Move { action, price: None, shares, share_price: b.share_price }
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
                if let Some(p) = m.share_price {
                    o.insert("share_price".into(), json!(p));
                }
            }
            Action::LayTile { hex_id, tile_id, rotation, .. } => {
                o.insert("hex".into(), json!(hex_id));
                o.insert("tile".into(), json!(tile_id));
                o.insert("rotation".into(), json!(rotation));
            }
            Action::PlaceToken { hex_id, city_index, .. } => {
                // Ruby City#id: "<tile id>-<index>"
                let tile = self.g1846_ruby_tile_id(hex_id);
                o.insert("city".into(), json!(format!("{tile}-{city_index}")));
            }
            Action::RunRoutes { routes, .. } => {
                // (no revenue: Ruby prices and checks each route)
                let rs: Vec<Value> = routes
                    .iter()
                    .map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes}))
                    .collect();
                o.insert("routes".into(), json!(rs));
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
            Action::Assign { target, target_type, .. } => {
                o.insert("target".into(), json!(target));
                let t = if target_type == "hex" {
                    "hex"
                } else if self.g46().minors.iter().any(|m| m == target) {
                    "minor"
                } else {
                    "corporation"
                };
                o.insert("target_type".into(), json!(t));
            }
            _ => {}
        }
        Value::Object(o)
    }

    /// Ruby `Tile#id` of a hex's tile: a laid tile's instance; a preprinted
    /// tile's "<hex>-<its index in its map.rb HEXES group>" (`Tile.for(...,
    /// index:)` counts the coordinates sharing its colour and code).
    pub(crate) fn g1846_ruby_tile_id(&self, hex: &str) -> String {
        if let Some(&hi) = self.hex_idx.get(hex) {
            if super::track::tile_laid(&self.hexes[hi].tile) {
                return self.hexes[hi].tile.id.clone();
            }
        }
        let all = self.fam46().hex_dsl_all;
        let Some(pos) = all.iter().position(|(c, _, _)| *c == hex) else { return format!("{hex}-0") };
        let (_, dsl, color) = all[pos];
        let idx = all[..pos].iter().filter(|(_, d, c)| *d == dsl && *c == color).count();
        format!("{hex}-{idx}")
    }
}
