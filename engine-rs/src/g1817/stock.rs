//! The stock round: a port of `G1817::Round::Stock` (Engine::Round::Stock),
//! `Engine::Step::HomeToken` and `G1817::Step::BuySellParShares` (on
//! Engine::Step::BuySellParShares, PassableAuction / Auctioner and
//! `ShareBuyingWithShorts`) — docs/RUST_PORT_1817_1871_1846.md §1.2
//! mechanisms 2, 3 (the stock round's loans), 4 and 6.
//!
//! A turn is either a player's (sells, then one buy; a short; a bid that
//! opens a corporation's auction) or corporate actions for ONE of the
//! player's corporations (loans, redeeming pool shares), never both. A
//! corporation is started by an auction ($100-400 on the $5 grid, paid with
//! cash and the bidder's privates): the opener places its home token at
//! once (a pending token, `HomeToken`), whoever wins pays the whole bid into
//! the treasury at par = bid / 2 (the highest cell at or below), chooses
//! the size the phase allows, and assigns privates to it at face value.
//!
//! Ruby details kept: a refused action changes nothing (the step machine is
//! atomic); `pass!` pushes the turn's corporate action (or nil) onto the
//! round's actions, so a turn with only a corporate action is not a pass; an
//! auction's win passes the step for the player whose turn it is; the
//! corporate actions are offered to the current bidder too (Ruby does not
//! close them during an auction).
//!
//! Printed rules over a Ruby dead end: a bid that would open an IPO while no
//! city has an open slot is refused (rules 5.5); Ruby opens the auction and
//! its HomeToken step then waits for a token no hex can take.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::auction::BidRec;
use super::corp::Bundle;
use super::{err, Ent, RoundKind, Step};

/// G1817::Step::BuySellParShares::MIN_BID / MAX_BID.
pub const MIN_BID: i32 = 100;
pub const MAX_BID: i32 = 400;

/// What `@round.current_actions` holds, as the step reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cur {
    Par,
    BuyShares,
    SellShares,
    Short,
    /// A corporate `take_loan` (pushed by `pass!`).
    TakeLoan,
    /// `pass!` pushing a nil `@corporate_action`.
    Nil,
}

impl Cur {
    /// `PURCHASE_ACTIONS` (BuyCompany, BuyShares, Par).
    fn purchase(self) -> bool {
        matches!(self, Cur::Par | Cur::BuyShares)
    }
}

/// `@corporate_action`'s class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CorpAct {
    TakeLoan,
    BuyShares,
}

/// `@round.players_sold[player][corporation]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sold {
    Now,
    Prev,
    Short,
}

/// `@winning_bid` (a `bid` action on a corporation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpBid {
    pub player: u32,
    pub corp: String,
    pub price: i32,
}

/// One `@round.pending_tokens` entry (HomeToken).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingToken {
    pub corp: String,
    /// The hexes the token may go to (Ruby `home_token_locations`, map order).
    pub hexes: Vec<String>,
}

/// The stock round's state: BuySellParShares' ivars and round state, and
/// HomeToken's pending tokens.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StockSt {
    pub corporate_action: Option<(String, CorpAct)>,
    pub winning_bid: Option<CorpBid>,
    pub corporation_size: Option<u32>,
    /// `@auctioning` (a corporation).
    pub auctioning: Option<String>,
    /// `@bids[@auctioning]` (placement order).
    pub bids: Vec<BidRec>,
    pub active_bidders: Vec<u32>,
    pub auction_triggerer: Option<u32>,
    pub players_sold: BTreeMap<u32, BTreeMap<String, Sold>>,
    pub players_bought: BTreeMap<u32, BTreeMap<String, i32>>,
    pub current_actions: Vec<Cur>,
    pub bought_from_ipo: bool,
    pub pending_tokens: Vec<PendingToken>,
}

impl StockSt {
    /// Auctioner#highest_bid (`max_by(&:price)`: the first maximum).
    pub fn highest_bid(&self) -> Option<&BidRec> {
        let mut best: Option<&BidRec> = None;
        for b in &self.bids {
            if best.map_or(true, |x| b.price > x.price) {
                best = Some(b);
            }
        }
        best
    }
}

/// Every subset sum of `values` (Ruby `available_company_options(entity)
/// .map(&:sum)`, as a set).
pub fn subset_sums(values: &[i32]) -> Vec<i32> {
    let mut sums: Vec<i32> = vec![0];
    for &v in values {
        let more: Vec<i32> = sums.iter().map(|s| s + v).collect();
        sums.extend(more);
        sums.sort_unstable();
        sums.dedup();
    }
    sums
}

impl BaseGame {
    pub(crate) fn sr(&self) -> &StockSt {
        &self.r17().stock
    }
    pub(crate) fn srm(&mut self) -> &mut StockSt {
        &mut self.r17m().stock
    }

    fn g1817_bsps_index(&self) -> Option<usize> {
        self.r17().step_index(Step::BuySellParShares)
    }

    // -----------------------------------------------------------------------
    // BuySellParShares: who acts, and what
    // -----------------------------------------------------------------------

    /// BuySellParShares#active_entities[0].
    pub(crate) fn g1817_bsps_current(&self) -> Option<Ent> {
        let st = self.sr();
        if let Some(w) = &st.winning_bid {
            return Some(Ent::Player(w.player));
        }
        if st.auctioning.is_some() {
            let hb = st.highest_bid()?;
            let n = st.active_bidders.len();
            let i = st.active_bidders.iter().position(|&p| p == hb.player)?;
            return Some(Ent::Player(st.active_bidders[(i + 1) % n]));
        }
        self.g1817_round_entity()
    }

    fn g1817_bsps_current_player(&self) -> Option<u32> {
        match self.g1817_bsps_current() {
            Some(Ent::Player(p)) => Some(p),
            _ => None,
        }
    }

    /// `bought?`.
    pub(crate) fn g1817_bought(&self) -> bool {
        self.sr().current_actions.iter().any(|c| c.purchase())
    }

    fn g1817_sold_flag(&self, pid: u32, corp: &str) -> Option<Sold> {
        self.sr().players_sold.get(&pid).and_then(|m| m.get(corp)).copied()
    }

    /// BuySellParShares#min_bid (G1817): MIN_BID to open, else the highest
    /// bid + MIN_BID_INCREMENT.
    pub(crate) fn g1817_sr_min_bid(&self) -> i32 {
        if self.sr().auctioning.is_none() {
            return MIN_BID;
        }
        self.sr().highest_bid().map_or(MIN_BID, |b| b.price + self.fam17().min_bid_increment)
    }

    /// BuySellParShares#max_bid (G1817): 0 at the cert limit, else
    /// min(MAX_BID, bidding power).
    pub(crate) fn g1817_sr_max_bid(&self, pid: u32) -> i32 {
        if self.g1817_num_certs(pid) >= self.g1817_cert_limit() {
            return 0;
        }
        MAX_BID.min(self.g1817_bidding_power(pid))
    }

    /// The values of the player's companies (Ruby `entity.companies.map(&:value)`).
    fn g1817_company_values(&self, pid: u32) -> Vec<(String, i32)> {
        let me = EntityId::player(pid);
        self.companies.iter().filter(|c| !c.closed && c.owner == me).map(|c| (c.sym.clone(), c.value)).collect()
    }

    /// BuySellParShares#validate_bid: the bid is some subset of the player's
    /// privates plus cash.
    pub(crate) fn g1817_bid_payable(&self, pid: u32, price: i32) -> bool {
        let values: Vec<i32> = self.g1817_company_values(pid).into_iter().map(|x| x.1).collect();
        let cash = self.g1817_player_cash(pid);
        subset_sums(&values).iter().any(|&o| price >= o && price <= o + cash)
    }

    /// BuySellParShares#available_subsidiaries: while the player's won
    /// corporation forms, the companies whose value is in some combination
    /// worth between the player's debt and the corporation's cash.
    pub(crate) fn g1817_available_subsidiaries(&self, pid: u32) -> Vec<String> {
        let Some(w) = &self.sr().winning_bid else { return Vec::new() };
        if w.player != pid {
            return Vec::new();
        }
        let max_total = self.corporations[self.g1817_ci(&w.corp)].cash;
        let cash = self.g1817_player_cash(pid);
        let min_total = if cash < 0 { -cash } else { 0 };
        let cos = self.g1817_company_values(pid);
        // the values of every company in some valid combination
        let mut ok_values: Vec<i32> = Vec::new();
        for j in 0..cos.len() {
            let others: Vec<i32> = cos.iter().enumerate().filter(|(k, _)| *k != j).map(|(_, x)| x.1).collect();
            let v = cos[j].1;
            if subset_sums(&others).iter().any(|&s| s + v >= min_total && s + v <= max_total) {
                ok_values.push(v);
            }
        }
        cos.into_iter().filter(|(_, v)| ok_values.contains(v)).map(|(c, _)| c).collect()
    }

    /// `must_sell?(entity)`: over the cert limit, or over a corporation's
    /// holding cap, with something sellable.
    pub(crate) fn g1817_must_sell(&self, pid: u32) -> bool {
        if !self.g1817_can_sell_any(pid) {
            return false;
        }
        if self.g1817_num_certs(pid) > self.g1817_cert_limit() {
            return true;
        }
        let me = EntityId::player(pid);
        self.corporations
            .iter()
            .any(|c| !self.g1817_holding_ok(&me, &c.sym, 0) && self.g1817_can_sell_any_bundles(pid, &c.sym))
    }

    /// G1817 `can_sell?(entity, bundle)`.
    pub(crate) fn g1817_can_sell(&self, pid: u32, b: &Bundle) -> bool {
        let me = EntityId::player(pid);
        if self.g1817_bundle_owner(b) != me {
            return false;
        }
        // check_sale_timing (SELL_AFTER :after_sr_floated)
        let operated = self.g17().corps.get(&b.corp).map_or(false, |c| c.operated);
        let timing = operated || self.r17().kind == RoundKind::Operating;
        // MUST_SELL_IN_BLOCKS false, no TURN_SELL_LIMIT; can_sell_order? = !bought?
        let pool_pct = self.g1817_percent_of(&EntityId::market(), &b.corp);
        timing
            && !self.g1817_bought()
            && b.percent + pool_pct <= self.fam17().market_share_limit
            && self.g1817_can_dump(&me, b)
            && self.sr().corporate_action.is_none()
            && !self.g1817_in_zone(&b.corp)
    }

    fn g1817_can_sell_any_bundles(&self, pid: u32, corp: &str) -> bool {
        self.g1817_bundles_for_corporation(&EntityId::player(pid), corp).iter().any(|b| self.g1817_can_sell(pid, b))
    }

    pub(crate) fn g1817_can_sell_any(&self, pid: u32) -> bool {
        self.corporations.iter().any(|c| self.g1817_can_sell_any_bundles(pid, &c.sym))
    }

    /// ShareBuyingWithShorts#can_gain?.
    pub(crate) fn g1817_can_gain(&self, pid: u32, b: &Bundle) -> bool {
        if self.g1817_bundle_owner(b).is_player() {
            return false;
        }
        let me = EntityId::player(pid);
        if self.g1817_in_zone(&b.corp) {
            return false;
        }
        !self.g1817_entity_shorts(&me, &b.corp).is_empty()
            || (self.g1817_holding_ok(&me, &b.corp, b.percent) && self.g1817_num_certs(pid) < self.g1817_cert_limit())
    }

    /// G1817 `can_buy?(entity, bundle)` for a player (Engine's, with
    /// can_buy_multiple? false: no 1817 cell is `multiple_buy`).
    pub(crate) fn g1817_player_can_buy(&self, pid: u32, b: &Bundle) -> bool {
        if !self.g1817_bundle_buyable(b) {
            return false;
        }
        let me = EntityId::player(pid);
        if self.g1817_bundle_owner(b) == me {
            return false;
        }
        self.g1817_player_cash(pid) >= self.g1817_bundle_price(&b.corp, b.percent)
            && self.g1817_sold_flag(pid, &b.corp).is_none()
            && !self.g1817_bought()
            && self.g1817_can_gain(pid, b)
    }

    /// G1817#redeemable_shares: the corporation's bundles in the pool it can
    /// afford (none in an acquisition / liquidation cell).
    pub(crate) fn g1817_redeemable_shares(&self, corp: &str) -> Vec<Bundle> {
        if self.r17().kind != RoundKind::Stock || self.g1817_in_zone(corp) {
            return Vec::new();
        }
        let bi = self.g1817_bsps_index();
        if !bi.map_or(false, |i| self.g1817_step_active(i)) {
            return Vec::new();
        }
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        self.g1817_bundles_for_corporation(&EntityId::market(), corp)
            .into_iter()
            .filter(|b| cash >= self.g1817_bundle_price(corp, b.percent))
            .collect()
    }

    /// G1817 `can_buy?` for a corporation (a redemption).
    fn g1817_corp_can_buy(&self, corp: &str, b: &Bundle) -> bool {
        if !self.g1817_bundle_buyable(b) || b.corp != corp {
            return false;
        }
        if self.sr().corporate_action.as_ref().map_or(false, |(c, _)| c != corp) {
            return false;
        }
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        // `redeemable_shares(entity).include?(bundle)`: the same certificates
        // and percent (compared as a set: see the port log)
        let mut want = b.shares.clone();
        want.sort_unstable();
        cash >= self.g1817_bundle_price(corp, b.percent)
            && self.g1817_redeemable_shares(corp).iter().any(|r| {
                let mut have = r.shares.clone();
                have.sort_unstable();
                have == want && r.percent == b.percent
            })
    }

    /// `can_buy_shares?(entity, shares)`: the holder's smallest buyable
    /// share is affordable and gainable.
    fn g1817_can_buy_from(&self, pid: u32, holder: &EntityId, corp: &str) -> bool {
        let list = self.g1817_shares_of(holder, corp);
        if list.is_empty() {
            return false;
        }
        if self.g1817_sold_flag(pid, corp).is_some() || self.g1817_bought() {
            return false;
        }
        let mut min: Option<(i32, u32)> = None;
        for i in list {
            let s = self.g1817_share(corp, i).expect("share");
            if s.buyable && min.map_or(true, |(p, _)| s.percent < p) {
                min = Some((s.percent, i));
            }
        }
        let Some((pct, i)) = min else { return false };
        let b = Bundle { corp: corp.to_string(), shares: vec![i], percent: pct };
        self.g1817_player_cash(pid) >= self.g1817_bundle_price(corp, pct) && self.g1817_can_gain(pid, &b)
    }

    /// `can_buy_any?` (the market, then the treasuries of ipoed corporations).
    pub(crate) fn g1817_can_buy_any(&self, pid: u32) -> bool {
        let pool = EntityId::market();
        self.corporations.iter().any(|c| {
            self.g1817_can_buy_from(pid, &pool, &c.sym)
                || (self.g17().corps.get(&c.sym).map_or(false, |s| s.ipoed)
                    && self.g1817_can_buy_from(pid, &EntityId::corporation(&c.sym), &c.sym))
        })
    }

    /// BuySellParShares#can_short?.
    pub(crate) fn g1817_can_short(&self, pid: u32, corp: &str) -> bool {
        let shorts = self.g1817_shorts(corp).len() as i32;
        let total = self.g17().shares.total_shares(corp);
        let ci = self.g1817_ci(corp);
        let me = EntityId::player(pid);
        self.phase.name != "8"
            && total > 2
            && self.corporations[ci].floated
            && (!self.g1817_rule("five_shorts") || shorts < 5)
            && shorts < total
            && self.g1817_num_shares_of(&me, corp) <= 0
            && !self.g1817_in_zone(corp)
            && self.g17().corps.get(corp).map_or(false, |c| c.operated)
            && !self.sr().players_sold.get(&pid).map_or(false, |m| m.values().any(|v| *v == Sold::Short))
    }

    pub(crate) fn g1817_can_short_any(&self, pid: u32) -> bool {
        self.corporations.iter().any(|c| self.g1817_can_short(pid, &c.sym))
    }

    /// BuySellParShares#corporate_actions.
    pub(crate) fn g1817_corporate_actions(&self, corp: &str) -> Vec<&'static str> {
        let st = self.sr();
        if st.winning_bid.is_some() {
            return Vec::new();
        }
        if st.corporate_action.as_ref().map_or(false, |(c, _)| c != corp) {
            return Vec::new();
        }
        let mut a = Vec::new();
        if st.current_actions.is_empty() {
            if self.g1817_can_take_loan(corp) && st.corporate_action.as_ref().map_or(true, |(_, k)| *k != CorpAct::BuyShares)
            {
                a.push("take_loan");
            }
            if !self.g1817_redeemable_shares(corp).is_empty() {
                a.push("buy_shares");
            }
        }
        a
    }

    /// `any_corporate_actions?(entity)`.
    pub(crate) fn g1817_any_corporate_actions(&self, pid: u32) -> bool {
        self.corporations
            .iter()
            .any(|c| self.g1817_corp_owner(&c.sym) == EntityId::player(pid) && !self.g1817_corporate_actions(&c.sym).is_empty())
    }

    /// The corporations whose corporate actions the current player may take
    /// (`actions(corp)` non-empty).
    pub(crate) fn g1817_corporate_actors(&self) -> Vec<String> {
        let Some(cur) = self.g1817_bsps_current_player() else { return Vec::new() };
        if self.g1817_must_sell(cur) {
            return Vec::new();
        }
        self.corporations
            .iter()
            .filter(|c| self.g1817_corp_owner(&c.sym) == EntityId::player(cur))
            .filter(|c| !self.g1817_corporate_actions(&c.sym).is_empty())
            .map(|c| c.sym.clone())
            .collect()
    }

    /// Engine::Step::BuySellParShares#actions (the player's base list).
    fn g1817_base_bsps_actions(&self, pid: u32) -> Vec<&'static str> {
        if self.g1817_must_sell(pid) {
            return vec!["sell_shares"];
        }
        let mut a = Vec::new();
        if self.g1817_can_buy_any(pid) {
            a.push("buy_shares");
        }
        // par: can_ipo_any? is false; buy_company: no company is the bank's
        // or purchasable from players in 1817
        if self.g1817_can_sell_any(pid) {
            a.push("sell_shares");
        }
        if !a.is_empty() {
            a.push("pass");
        }
        a
    }

    /// G1817::Step::BuySellParShares#actions.
    pub(crate) fn g1817_bsps_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let cur = self.g1817_bsps_current_player();
        let pid = match ent {
            Ent::Corp(c) => {
                if cur.is_some() && self.g1817_president(c) == cur && !self.g1817_must_sell(cur.unwrap()) {
                    return self.g1817_corporate_actions(c);
                }
                return Vec::new();
            }
            Ent::Company(_) => return Vec::new(),
            Ent::Player(p) => *p,
        };
        let st = self.sr();
        if st.corporate_action.is_some() {
            if Some(pid) != cur {
                return Vec::new();
            }
            if self.g1817_any_corporate_actions(pid) {
                return vec!["pass"];
            }
            return Vec::new();
        }
        if st.winning_bid.is_some() {
            if st.corporation_size.is_none() {
                return vec!["choose"];
            }
            if !self.g1817_available_subsidiaries(pid).is_empty() {
                let mut a = vec!["assign"];
                if self.g1817_player_cash(pid) >= 0 {
                    a.push("pass");
                }
                return a;
            }
        }
        if Some(pid) != cur {
            return Vec::new();
        }
        if st.auctioning.is_some() {
            return vec!["bid", "pass"];
        }
        let mut a = self.g1817_base_bsps_actions(pid);
        if !self.g1817_bought() {
            if self.g1817_can_short_any(pid) {
                a.push("short");
            }
            if self.g1817_sr_max_bid(pid) >= MIN_BID {
                a.push("bid");
            }
        }
        if (!a.is_empty() || self.g1817_any_corporate_actions(pid)) && !a.contains(&"pass") && !self.g1817_must_sell(pid) {
            a.push("pass");
        }
        a
    }

    // -----------------------------------------------------------------------
    // BuySellParShares: processing
    // -----------------------------------------------------------------------

    pub(crate) fn g1817_bsps_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        match (ent, action) {
            (Ent::Player(p), Action::CorporationBid { corporation_sym, price, .. }) => {
                self.g1817_sr_process_bid(*p, corporation_sym, *price)
            }
            (Ent::Player(_), Action::Pass { .. }) => self.g1817_bsps_pass(),
            (Ent::Player(p), Action::Choose { choice, .. }) => self.g1817_sr_process_choose(*p, choice),
            (Ent::Player(p), Action::Assign { target, .. }) => self.g1817_sr_process_assign(*p, target),
            (Ent::Player(p), Action::Short { corporation_sym, .. }) => self.g1817_sr_process_short(*p, corporation_sym),
            (Ent::Player(p), Action::SellShares { corporation_sym, share_indices, percent, .. }) => {
                let b = self.g1817_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                self.g1817_sr_process_sell(*p, &b)
            }
            (Ent::Player(p), Action::BuyShares { corporation_sym, share_indices, percent, .. }) => {
                let b = self.g1817_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                self.g1817_sr_player_buy(*p, &b)
            }
            (Ent::Corp(c), Action::BuyShares { corporation_sym, share_indices, percent, .. }) => {
                let b = self.g1817_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                self.g1817_sr_corp_buy(c, &b)
            }
            (Ent::Corp(c), Action::TakeLoan { .. }) => self.g1817_sr_process_take_loan(c),
            (_, Action::Bid { .. }) => err("1817: a stock round bid names a corporation"),
            _ => err(format!("1817: {} cannot {} in the stock round", ent.id(), action.action_type())),
        }
    }

    /// BuySellParShares#process_bid.
    fn g1817_sr_process_bid(&mut self, pid: u32, corp: &str, price: i32) -> Result<(), GameError> {
        if !self.corp_idx.contains_key(corp) {
            return err(format!("1817: no corporation {corp}"));
        }
        if self.sr().auctioning.is_some() {
            self.g1817_sr_add_bid(pid, corp, price)
        } else {
            // PassableAuction#selection_bid
            self.g1817_sr_add_bid(pid, corp, price)?;
            self.srm().auction_triggerer = Some(pid);
            self.g1817_sr_auction_entity(corp)
        }
    }

    /// G1817 add_bid: validate_bid; the opening bid (last_to_act, the turn's
    /// actions cleared, the home token pending); Auctioner#add_bid's price
    /// checks; PassableAuction#add_bid (bidders who can no longer reach the
    /// minimum leave); resolve_bids.
    fn g1817_sr_add_bid(&mut self, pid: u32, corp: &str, price: i32) -> Result<(), GameError> {
        if !self.g1817_bid_payable(pid, price) {
            return err(format!(
                "Invalid bid, bids using privates can be supplemented with cash between $0 and ${}",
                self.g1817_player_cash(pid)
            ));
        }
        match self.sr().auctioning.clone() {
            Some(a) if a != corp => {
                // Ruby keys the bid by its target and then fails reading the
                // minimum of a corporation that has no bids (NoMethodError)
                return err(format!("1817: {corp} is not the corporation up for auction ({a})"));
            }
            Some(_) => {}
            None => {
                if self.g17().corps.get(corp).map_or(false, |c| c.ipoed) {
                    // Ruby raises at the win (process_par: can_par?)
                    return err(format!("{corp} cannot be parred"));
                }
                if self.g1817_home_token_locations(corp).is_empty() {
                    // Ruby opens the auction and leaves a pending home token
                    // with no hex (a dead end: HomeToken refuses every
                    // place_token); the printed rules (5.5): "A new company
                    // IPO may not occur if there are no open city locations
                    // to place a starting station marker".
                    return err(format!("1817: no open city location for {corp}'s starting station marker"));
                }
                self.r17m().last_to_act = Some(pid);
                self.srm().current_actions.clear();
                self.g1817_place_home_token(corp);
            }
        }
        let min = self.g1817_sr_min_bid();
        if price < min {
            return err(format!("Minimum bid is ${min} for {corp}"));
        }
        let inc = self.fam17().min_bid_increment;
        if (price - min) % inc != 0 {
            return err(format!("Must increase bid by a multiple of {inc}"));
        }
        let max = self.g1817_sr_max_bid(pid);
        if price > max {
            return err(format!("Cannot afford bid. Maximum possible bid is {max}"));
        }
        let st = self.srm();
        st.bids.retain(|b| b.player != pid);
        st.bids.push(BidRec { player: pid, price });
        if self.sr().auctioning.is_some() {
            let min = self.g1817_sr_min_bid();
            let passing: Vec<u32> = self
                .sr()
                .active_bidders
                .iter()
                .copied()
                .filter(|&p| p != pid && self.g1817_sr_max_bid(p) < min)
                .collect();
            for p in passing {
                self.g1817_sr_remove_from_auction(p)?;
            }
        }
        self.g1817_sr_resolve_bids()
    }

    /// PassableAuction#auction_entity.
    fn g1817_sr_auction_entity(&mut self, corp: &str) -> Result<(), GameError> {
        self.srm().auctioning = Some(corp.to_string());
        let min = self.g1817_sr_min_bid();
        let triggerer = self.sr().auction_triggerer;
        let players: Vec<u32> = self.r17().entities.iter().filter_map(|e| e.parse().ok()).collect();
        let active: Vec<u32> =
            players.into_iter().filter(|&p| Some(p) == triggerer || self.g1817_sr_max_bid(p) >= min).collect();
        self.srm().active_bidders = active;
        self.g1817_sr_resolve_bids()
    }

    /// PassableAuction#remove_from_auction + Auctioner#remove_from_auction.
    fn g1817_sr_remove_from_auction(&mut self, pid: u32) -> Result<(), GameError> {
        let st = self.srm();
        st.active_bidders.retain(|&p| p != pid);
        if st.auctioning.is_some() && !st.bids.is_empty() {
            st.bids.retain(|b| b.player != pid);
        }
        self.g1817_sr_resolve_bids()
    }

    /// PassableAuction#resolve_bids: the last bidder left wins.
    fn g1817_sr_resolve_bids(&mut self) -> Result<(), GameError> {
        let Some(corp) = self.sr().auctioning.clone() else { return Ok(()) };
        let st = self.sr();
        if st.active_bidders.is_empty() {
            return err("1817: an auction with no bidder left");
        }
        if st.active_bidders.len() != 1 || st.bids.is_empty() {
            return Ok(());
        }
        let winner = st.bids[0].clone();
        self.g1817_sr_win_bid(winner, &corp)?;
        let st = self.srm();
        st.bids.clear();
        st.active_bidders.clear();
        st.auctioning = None;
        Ok(())
    }

    /// G1817 BuySellParShares#win_bid: par at the highest cell ≤ bid / 2,
    /// the president's certificate bought at par with cash the bank lends
    /// for the moment, the treasury emptied, the whole bid paid in (the
    /// winner may go negative), the size chosen if the phase allows one.
    fn g1817_sr_win_bid(&mut self, winner: BidRec, corp: &str) -> Result<(), GameError> {
        let pid = winner.player;
        let price = winner.price;
        self.srm().winning_bid = Some(CorpBid { player: pid, corp: corp.to_string(), price });
        let par = price / 2;
        // find_share_price: market[0].reverse.find { price <= par }
        let at = self.g17().market.rows[0]
            .iter()
            .rev()
            .flatten()
            .find(|c| c.price <= par)
            .map(|c| (c.row, c.column))
            .ok_or_else(|| GameError::new(format!("1817: no share price at or below {par}")))?;
        let par_price = self.g17().market.cell(at).map_or(0, |c| c.price);
        let player = EntityId::player(pid);
        self.g1817_spend(&EntityId::bank(), par_price * 2, &player);
        // process_par
        if self.g17().corps.get(corp).map_or(false, |c| c.ipoed) {
            return err(format!("{corp} cannot be parred"));
        }
        // par_corporation (STOCK_MARKET_TOKEN_TIMING :par)
        self.g1817_move_to(corp, at, true);
        let me = EntityId::corporation(corp);
        let Some(&first) = self.g1817_shares_of(&me, corp).first() else {
            return err(format!("1817: {corp} has no treasury share"));
        };
        let pct = self.g1817_share(corp, first).map_or(0, |s| s.percent);
        *self.srm().players_bought.entry(pid).or_default().entry(corp.to_string()).or_default() += pct;
        let b = Bundle { corp: corp.to_string(), shares: vec![first], percent: pct };
        if !self.g1817_player_can_buy(pid, &b) {
            return err(format!("Cannot buy a share of {corp}"));
        }
        self.g1817_pool_buy_shares(&player, &b)?;
        // track_action
        self.r17m().last_to_act = Some(pid);
        self.srm().current_actions.push(Cur::Par);
        // the treasury's par cash back to the bank, then the bid paid in
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        self.g1817_spend(&me, cash, &EntityId::bank());
        self.g1817_spend(&player, price, &me);
        self.srm().corporation_size = None;
        let sizes = self.fam17().sizes_in_phase(&self.phase.name);
        if sizes.len() == 1 {
            self.g1817_sr_size_corporation(sizes[0])?;
        }
        if self.g1817_available_subsidiaries(pid).is_empty() {
            self.g1817_sr_par_corporation()?;
        }
        Ok(())
    }

    /// BuySellParShares#size_corporation.
    fn g1817_sr_size_corporation(&mut self, size: u32) -> Result<(), GameError> {
        self.srm().corporation_size = Some(size);
        if size != 2 {
            let corp = self.sr().winning_bid.as_ref().map(|w| w.corp.clone()).expect("a winning bid");
            self.g1817_size_corporation(&corp, size)?;
        }
        Ok(())
    }

    /// BuySellParShares#par_corporation: once sized, the corporation buys its
    /// tokens, the Ponzi Scheme closes, the auction is over and the step
    /// passes.
    fn g1817_sr_par_corporation(&mut self) -> Result<(), GameError> {
        if self.sr().corporation_size.is_none() {
            return Ok(());
        }
        let corp = self.sr().winning_bid.as_ref().map(|w| w.corp.clone()).expect("a winning bid");
        self.g1817_try_buy_tokens(&corp);
        if self.g1817_volatility() {
            // ponzi_scheme_private (P13)
            let me = EntityId::corporation(&corp);
            if self.g1817_co_idx("P13").map_or(false, |i| !self.companies[i].closed && self.companies[i].owner == me) {
                self.g1817_close_company("P13");
            }
        }
        let st = self.srm();
        st.auctioning = None;
        st.winning_bid = None;
        self.g1817_bsps_pass()
    }

    /// BuySellParShares#process_choose.
    fn g1817_sr_process_choose(&mut self, pid: u32, choice: &str) -> Result<(), GameError> {
        let size: u32 = choice.trim().parse().map_err(|_| GameError::new("Corporation size is invalid"))?;
        if !self.fam17().sizes_in_phase(&self.phase.name).contains(&size) {
            return err("Corporation size is invalid");
        }
        if self.sr().winning_bid.is_none() {
            return err("1817: no corporation to size");
        }
        self.g1817_sr_size_corporation(size)?;
        if self.g1817_available_subsidiaries(pid).is_empty() {
            self.g1817_sr_par_corporation()?;
        }
        Ok(())
    }

    /// BuySellParShares#process_assign: a private into the forming
    /// corporation at face value (the corporation pays the player).
    fn g1817_sr_process_assign(&mut self, pid: u32, company: &str) -> Result<(), GameError> {
        if !self.g1817_available_subsidiaries(pid).iter().any(|c| c == company) {
            return err("Cannot use company in formation");
        }
        let corp = self.sr().winning_bid.as_ref().map(|w| w.corp.clone()).expect("a winning bid");
        let ci = self.g1817_co_idx(company).expect("company");
        let value = self.companies[ci].value;
        let me = EntityId::corporation(&corp);
        if self.corporations[self.g1817_ci(&corp)].cash < value {
            return err(format!("{corp} has ${} and cannot spend ${value}", self.corporations[self.g1817_ci(&corp)].cash));
        }
        self.companies[ci].owner = me.clone();
        self.g1817_spend(&me, value, &EntityId::player(pid));
        // use_on_assign_abilities
        if self.g1817_volatility() && company == "P12" {
            // the Loan Shark: the bank pays $60
            self.g1817_spend(&EntityId::bank(), 60, &me);
        }
        let used = self.g17().used_abilities.iter().any(|(c, k)| c == company && k == "additional_token");
        if !used && self.fam17().abilities(company).iter().any(|a| a.kind == "additional_token") {
            self.g1817_add_tokens(&corp, 1);
            self.g17m().used_abilities.push((company.to_string(), "additional_token".to_string()));
        }
        if self.g1817_available_subsidiaries(pid).is_empty() {
            self.g1817_sr_par_corporation()?;
        }
        Ok(())
    }

    /// BuySellParShares#process_short.
    fn g1817_sr_process_short(&mut self, pid: u32, corp: &str) -> Result<(), GameError> {
        if !self.corp_idx.contains_key(corp) || !self.g1817_can_short(pid, corp) {
            return err(format!("Cannot short {corp}"));
        }
        self.srm().players_sold.entry(pid).or_default().insert(corp.to_string(), Sold::Short);
        self.g1817_short(pid, corp);
        self.r17m().last_to_act = Some(pid);
        self.srm().current_actions.push(Cur::Short);
        Ok(())
    }

    /// Engine BuySellParShares#process_sell_shares (sell_shares: can_sell?).
    fn g1817_sr_process_sell(&mut self, pid: u32, b: &Bundle) -> Result<(), GameError> {
        if !self.g1817_can_sell(pid, b) {
            return err(format!("Cannot sell shares of {}", b.corp));
        }
        let owner = self.g1817_bundle_owner(b).player_id().unwrap_or(pid);
        self.srm().players_sold.entry(owner).or_default().insert(b.corp.clone(), Sold::Now);
        self.g1817_sell_shares_and_change_price(b, true);
        self.r17m().last_to_act = Some(pid);
        self.srm().current_actions.push(Cur::SellShares);
        Ok(())
    }

    /// G1817 process_buy_shares for a player: Engine's (players_bought,
    /// bought_from_ipo, the buy), then a short of the corporation cancelled
    /// against the share, then the tokens a sized corporation still needs.
    fn g1817_sr_player_buy(&mut self, pid: u32, b: &Bundle) -> Result<(), GameError> {
        let me = EntityId::player(pid);
        let unshort = self.g1817_percent_of(&me, &b.corp) < 0;
        *self.srm().players_bought.entry(pid).or_default().entry(b.corp.clone()).or_default() += b.percent;
        if self.g1817_bundle_owner(b).is_corporation() {
            self.srm().bought_from_ipo = true;
        }
        if !self.g1817_player_can_buy(pid, b) {
            return err(format!("Cannot buy a share of {}", b.corp));
        }
        self.g1817_pool_buy_shares(&me, b)?;
        self.r17m().last_to_act = Some(pid);
        self.srm().current_actions.push(Cur::BuyShares);
        if unshort {
            let first = b.shares[0];
            self.g1817_unshort(&me, &b.corp, first);
        }
        self.g1817_try_buy_tokens(&b.corp);
        Ok(())
    }

    /// G1817 process_buy_shares for a corporation: it redeems its own
    /// shares from the pool (a corporate action).
    fn g1817_sr_corp_buy(&mut self, corp: &str, b: &Bundle) -> Result<(), GameError> {
        if !self.g1817_corp_can_buy(corp, b) {
            return err(format!("Cannot buy a share of {}", b.corp));
        }
        self.g1817_pool_buy_shares(&EntityId::corporation(corp), b)?;
        self.r17m().last_to_act = self.g1817_president(corp);
        self.srm().corporate_action = Some((corp.to_string(), CorpAct::BuyShares));
        Ok(())
    }

    /// BuySellParShares#process_take_loan.
    fn g1817_sr_process_take_loan(&mut self, corp: &str) -> Result<(), GameError> {
        if self.sr().corporate_action.as_ref().map_or(false, |(c, _)| c != corp) {
            return err("Cannot act as multiple corporations");
        }
        self.srm().corporate_action = Some((corp.to_string(), CorpAct::TakeLoan));
        self.r17m().last_to_act = self.g1817_president(corp);
        self.g1817_take_loan(corp)?;
        self.g1817_try_buy_tokens(corp);
        Ok(())
    }

    /// G1817 BuySellParShares#pass!: a won corporation finishes forming;
    /// outside an auction the turn ends (Engine's pass!: a turn that did
    /// something unpasses the player, an empty one passes them); in an
    /// auction the bidder leaves it.
    pub(crate) fn g1817_bsps_pass(&mut self) -> Result<(), GameError> {
        if self.sr().winning_bid.is_some() {
            return self.g1817_sr_par_corporation();
        }
        if self.sr().auctioning.is_none() {
            let push = match self.sr().corporate_action.as_ref().map(|x| x.1) {
                Some(CorpAct::TakeLoan) => Cur::TakeLoan,
                Some(CorpAct::BuyShares) => Cur::BuyShares,
                None => Cur::Nil,
            };
            self.srm().current_actions.push(push);
            if let Some(i) = self.g1817_bsps_index() {
                self.r17m().passed[i] = true;
            }
            let cur = self.g1817_bsps_current_player();
            let any = self.sr().current_actions.iter().any(|c| *c != Cur::Nil);
            if let Some(p) = cur {
                if any {
                    self.r17m().pass_order.retain(|&x| x != p);
                    self.g1817_unpass_player(p);
                } else {
                    if !self.r17().pass_order.contains(&p) {
                        self.r17m().pass_order.push(p);
                    }
                    self.g1817_pass_player(p);
                }
            }
            return Ok(());
        }
        if let Some(p) = self.g1817_bsps_current_player() {
            self.g1817_sr_remove_from_auction(p)?;
        }
        self.g1817_sr_resolve_bids()
    }

    /// BuySellParShares#setup (each player's turn start): setup_auction;
    /// the sales of earlier turns become :prev; the turn's actions cleared;
    /// no corporate action.
    pub(crate) fn g1817_bsps_setup(&mut self) {
        let st = self.srm();
        st.bids.clear();
        st.auctioning = None;
        st.active_bidders.clear();
        st.auction_triggerer = None;
        for m in st.players_sold.values_mut() {
            for v in m.values_mut() {
                *v = Sold::Prev;
            }
        }
        st.current_actions.clear();
        st.bought_from_ipo = false;
        st.corporate_action = None;
    }

    // -----------------------------------------------------------------------
    // HomeToken
    // -----------------------------------------------------------------------

    /// Game::Base#place_home_token for a 1817 corporation (no home hex): a
    /// pending token over `home_token_locations` (every hex with a city it
    /// could token for free).
    pub(crate) fn g1817_place_home_token(&mut self, corp: &str) {
        let ci = self.g1817_ci(corp);
        let toks = &self.corporations[ci].tokens;
        if !toks.iter().any(|t| !t.used) || toks.first().map_or(false, |t| t.used) {
            return;
        }
        if self.sr().pending_tokens.iter().any(|p| p.corp == corp) {
            return;
        }
        let hexes = self.g1817_home_token_locations(corp);
        self.srm().pending_tokens.push(PendingToken { corp: corp.to_string(), hexes });
    }

    /// G1817#home_token_locations: every hex with a city the corporation
    /// could token for free (map order).
    pub(crate) fn g1817_home_token_locations(&self, corp: &str) -> Vec<String> {
        (0..self.hexes.len())
            .filter(|&hi| (0..self.hexes[hi].tile.cities.len()).any(|c| self.g1817_city_tokenable(corp, hi, c)))
            .map(|hi| self.hexes[hi].id.clone())
            .collect()
    }

    /// The open slot of a city (Ruby `get_slot`; 1817 has no reservations).
    pub(crate) fn g1817_city_open_slot(&self, hi: usize, c: usize) -> Option<usize> {
        let city = &self.hexes[hi].tile.cities[c];
        (0..city.slots as usize).find(|&i| city.tokens.get(i).map_or(true, |t| t.is_none()))
    }

    /// City#tokenable?(corp, free: true).
    pub(crate) fn g1817_city_tokenable(&self, corp: &str, hi: usize, c: usize) -> bool {
        let ci = self.g1817_ci(corp);
        if !self.corporations[ci].tokens.iter().any(|t| !t.used) {
            return false;
        }
        if self.g1817_city_open_slot(hi, c).is_none() {
            return false;
        }
        !self.hexes[hi].tile.cities.iter().any(|city| {
            city.tokens.iter().flatten().any(|t| t.corporation_id == corp) || city.extra_tokens.iter().any(|t| t.corporation_id == corp)
        })
    }

    /// The hex a PlaceToken action names (`__tile:<instance>`: a laid tile's
    /// instance, else the preprinted tile named after its hex).
    pub(crate) fn g1817_resolve_hex(&self, hex_id: &str) -> Result<String, GameError> {
        if let Some(inst) = hex_id.strip_prefix("__tile:") {
            if let Some(h) = self.hexes.iter().find(|h| h.tile.id == inst) {
                return Ok(h.id.clone());
            }
            let base = inst.split('-').next().unwrap_or(inst);
            if self.hex_idx.contains_key(base) {
                return Ok(base.to_string());
            }
            return err(format!("No hex with tile {inst}"));
        }
        if self.hex_idx.contains_key(hex_id) {
            return Ok(hex_id.to_string());
        }
        err(format!("No hex {hex_id}"))
    }

    /// HomeToken#process_place_token (Tokener#place_token: not connected,
    /// an extra action, free).
    pub(crate) fn g1817_home_token_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Action::PlaceToken { hex_id, city_index, .. } = action else {
            return err(format!("1817: {} in HomeToken", action.action_type()));
        };
        let Some(p) = self.sr().pending_tokens.first().cloned() else { return err("1817: no pending token") };
        if ent != &Ent::Corp(p.corp.clone()) {
            return err(format!("1817: {} has no pending token", ent.id()));
        }
        let hex = self.g1817_resolve_hex(hex_id)?;
        if !p.hexes.contains(&hex) {
            return err(format!("Cannot place token on {hex} as the hex is not available"));
        }
        let hi = self.hex_idx[&hex];
        let c = *city_index as usize;
        if c >= self.hexes[hi].tile.cities.len() {
            return err(format!("1817: {hex} has no city {c}"));
        }
        if !self.g1817_city_tokenable(&p.corp, hi, c) {
            return err(format!("{} cannot lay token on {hex}", p.corp));
        }
        self.g1817_put_token(&p.corp, hi, c)?;
        self.srm().pending_tokens.remove(0);
        Ok(())
    }

    /// City#place_token / exchange_token: the corporation's first unused
    /// token into the city's first open slot.
    pub(crate) fn g1817_put_token(&mut self, corp: &str, hi: usize, c: usize) -> Result<(), GameError> {
        let ci = self.g1817_ci(corp);
        let Some(ti) = self.corporations[ci].tokens.iter().position(|t| !t.used) else {
            return err(format!("{corp} cannot lay token - has no tokens left"));
        };
        let Some(slot) = self.g1817_city_open_slot(hi, c) else {
            return err(format!("{corp} cannot lay token - no token slots available"));
        };
        let hex_id = self.hexes[hi].id.clone();
        self.corporations[ci].tokens[ti].used = true;
        self.corporations[ci].tokens[ti].city_hex_id = hex_id;
        let tok = self.corporations[ci].tokens[ti].clone();
        let city = &mut self.hexes[hi].tile.cities[c];
        while city.tokens.len() <= slot {
            city.tokens.push(None);
        }
        city.tokens[slot] = Some(tok);
        self.clear_graph_cache();
        // Tokener#place_token: clear_graph_for_entity
        self.g1817_ruby_graph_clear(None);
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Round::Stock
    // -----------------------------------------------------------------------

    /// Round::Stock#finished?: every player passed.
    pub(crate) fn g1817_stock_finished(&self) -> bool {
        self.finished || self.r17().entities.iter().all(|e| e.parse().map_or(false, |p| self.g1817_player_passed(p)))
    }

    /// Round::Stock#next_entity! (and start_entity, iteratively).
    pub(crate) fn g1817_stock_next_entity(&mut self) {
        for _ in 0..4096 {
            let n = self.r17().entities.len().max(1);
            if self.g1817_stock_finished() {
                // once more round, back to the priority deal player
                let r = self.r17m();
                r.entity_index = (r.entity_index + 1) % n;
                self.g1817_stock_finish_round();
                return;
            }
            let r = self.r17m();
            r.entity_index = (r.entity_index + 1) % n;
            // start_entity: steps unpass and set up, skip_steps
            let k = self.r17().steps.len();
            for i in 0..k {
                let r = self.r17m();
                r.passed[i] = false;
                r.acted[i] = false;
            }
            self.g1817_bsps_setup();
            self.g1817_skip_steps();
            if self.g1817_active_step().is_some() {
                return;
            }
        }
    }

    /// G1817::Round::Stock#finish_round: sold-out corporations move right
    /// (twice with short_squeeze when players hold over 100%), each pool
    /// share moves a corporation left; an unoperated corporation that
    /// could not buy its tokens liquidates; the Train Station closes if a
    /// corporation owns it.
    pub(crate) fn g1817_stock_finish_round(&mut self) {
        for corp in self.g1817_floated_sorted() {
            if self.g1817_at(&corp).is_none() {
                continue;
            }
            let holders = self.g17().shares.player_share_holders(&corp);
            let long: i32 = holders.iter().map(|x| x.1).filter(|&p| p > 0).sum();
            if self.g17().shares.total_shares(&corp) > 2 && long >= 100 {
                self.g1817_move_right(&corp);
                if self.g1817_rule("short_squeeze") && long > 100 {
                    self.g1817_move_right(&corp);
                }
            }
            let n = self.g17().shares.num_market_shares(&corp);
            for _ in 0..n.max(0) {
                self.g1817_move_left(&corp);
            }
        }
        let floated: Vec<String> = self.corporations.iter().filter(|c| c.floated && !c.closed).map(|c| c.sym.clone()).collect();
        for corp in floated {
            let operated = self.g17().corps.get(&corp).map_or(false, |c| c.operated);
            if !operated && self.g1817_tokens_needed(&corp) > 0 {
                self.g1817_liquidate(&corp);
            }
        }
        let ts = self.fam17().train_station_private;
        if let Some(i) = self.g1817_co_idx(ts) {
            if !self.companies[i].closed && self.companies[i].owner.is_corporation() {
                self.g1817_close_company(ts);
            }
        }
    }
}
