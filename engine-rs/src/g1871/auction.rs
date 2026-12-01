//! G1871::Step::Auction on G1871::Round::Auction: the pile-and-offer
//! auction (lib/engine/game/g_1871/step/auction.rb, with
//! `Engine::Step::Auctioner`).
//!
//! - **The piles** (`setup`): `@game.companies` without the King's Mail,
//!   `sort_by { @game.rand }` (a draw per company: 15 at 3 players, 16 at
//!   4), dealt in seat order, 5 (3p) or 4 (4p) each, as
//!   `Player#unsold_companies`.
//! - **Offer**: the current player offers a company (`offer {company}`);
//!   the next two seats are the bidders (`@player1`, `@player2`), the third
//!   the `@receiver` (at 3 players the auctioneer); the first bidder acts.
//! - **Bid**: at least the company's value + 5, or the high bid + 5, at most
//!   the bidder's cash (any amount: MUST_BID_INCREMENT_MULTIPLE is false;
//!   `pdf_bid_multiple_of_5` asks a multiple of 5); then the other bidder
//!   acts.
//! - **Pass**: with a bid on the company, the first pass awards it to the
//!   high bid; with none, both bidders passing forces it on the receiver at
//!   face, or, if the receiver can't pay, on the richest player
//!   (`entities.max_by(&:cash)`: ties by seat from seat 1;
//!   `pdf_forced_buy_ties_from_auctioneer` breaks them from the
//!   auctioneer), the privates paying out (`payout_companies`, the King's
//!   Mail left out) until someone can.
//! - **The hidden auto actions** (Ruby's `@round.process_action` inside the
//!   step, never in a record): a bidder who can't pay the minimum passes at
//!   once (`auto_pass_if_forced!`), and when the next auctioneer has one
//!   company left it is offered at once (`end_auction!`).
//! - A sale (`assign_item`) pays the bank and runs `after_buy_company`: the
//!   `shares` abilities (the Mainline Concession's president's certificate
//!   with the presidency, RA's and RF's Mainline shares, the Shortline
//!   Concession's), the Union Bank company's value set to 0, a P company's
//!   PEIR share and the PEIR's president. The Mainline floats (at 50%) once
//!   its concession, RA and RF are sold.

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::{err, Ent, KM, UB_COMPANY};

/// The auction step's state.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AuctionSt {
    /// The step's `@companies`: the unsold companies, in the shuffle's order.
    pub companies: Vec<String>,
    /// `@bids`: (company, [(player, price)] in the order placed; a player's
    /// new bid replaces its old one).
    pub bids: Vec<(String, Vec<(u32, i32)>)>,
    /// `@auctioning`.
    pub auctioning: Option<String>,
    /// `@selected_company` (kept after a sale, as Ruby keeps it).
    pub selected_company: Option<String>,
    pub auctioneer: Option<u32>,
    pub player1: Option<u32>,
    pub player2: Option<u32>,
    pub receiver: Option<u32>,
    /// The auctioneer of the last company offered (what
    /// `pdf_first_sr_ties_from_last_auctioneer` reads; Ruby has no such
    /// field).
    pub last_auctioneer: Option<u32>,
}

impl AuctionSt {
    pub fn bids_on(&self, company: &str) -> &[(u32, i32)] {
        self.bids.iter().find(|(c, _)| c == company).map_or(&[], |(_, b)| b.as_slice())
    }
    /// Auctioner#highest_bid (`max_by(&:price)`: the first highest).
    pub fn highest(&self, company: &str) -> Option<(u32, i32)> {
        let mut best: Option<(u32, i32)> = None;
        for &(p, price) in self.bids_on(company) {
            if best.map_or(true, |(_, b)| price > b) {
                best = Some((p, price));
            }
        }
        best
    }
}

impl BaseGame {
    /// `pile_size`: 5 at 3 players, 4 otherwise.
    fn g1871_pile_size(&self) -> usize {
        if self.r71().entities.len() == 3 {
            5
        } else {
            4
        }
    }

    /// Auction#setup: the companies but the King's Mail `sort_by { rand }`,
    /// dealt in the round's entity order.
    pub(crate) fn g1871_auction_setup(&mut self) {
        let comps: Vec<String> = self.g71().companies.iter().filter(|c| c.as_str() != KM).cloned().collect();
        let st = self.g71m();
        let mut keyed: Vec<(u64, usize, String)> =
            comps.into_iter().enumerate().map(|(i, c)| (st.rng.next(), i, c)).collect();
        keyed.sort_by_key(|(r, i, _)| (*r, *i));
        let shuffled: Vec<String> = keyed.into_iter().map(|(_, _, c)| c).collect();
        st.round.auction.companies = shuffled.clone();
        let pile = self.g1871_pile_size();
        let ents = self.r71().entities.clone();
        for (i, p) in ents.iter().enumerate() {
            let lo = (i * pile).min(shuffled.len());
            let hi = (i * pile + pile).min(shuffled.len());
            self.g71m().unsold.insert(*p, shuffled[lo..hi].to_vec());
        }
    }

    /// Auction#actions: the current player's `offer`, or with a company up
    /// `bid` / `pass`; nothing for anyone else.
    pub(crate) fn g1871_auction_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let a = &self.r71().auction;
        if a.companies.is_empty() {
            return Vec::new();
        }
        if Some(ent.clone()) != self.g1871_round_entity() {
            return Vec::new();
        }
        if a.auctioning.is_some() {
            vec!["bid", "pass"]
        } else {
            vec!["offer"]
        }
    }

    pub(crate) fn g1871_auction_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(pid) = *ent else {
            return err("1871: only a player acts in the auction");
        };
        match action {
            Action::Offer { company_sym, .. } => self.g1871_process_offer(pid, company_sym),
            Action::Bid { company_sym, price, .. } => self.g1871_process_bid(pid, company_sym, *price),
            Action::Pass { .. } => self.g1871_process_pass(pid),
            _ => err(format!("1871: the auction cannot process {}", action.action_type())),
        }
    }

    /// `goto_entity!`.
    fn g1871_goto(&mut self, pid: u32) {
        if let Some(i) = self.r71().entities.iter().position(|&p| p == pid) {
            self.r71m().entity_index = i;
        }
    }

    /// Auction#process_offer.
    fn g1871_process_offer(&mut self, pid: u32, company: &str) -> Result<(), GameError> {
        // Ruby takes any company here; the engine takes the unsold ones (an
        // offer outside the auctioneer's pile is a Ruby leniency the site
        // never sends, kept and noted).
        if !self.r71().auction.companies.iter().any(|c| c == company) {
            return err(format!("1871: {company} is not up for auction"));
        }
        if !self.g71().unsold.get(&pid).map_or(false, |v| v.iter().any(|c| c == company)) {
            self.g1871_record_leniency(format!("offer of {company}, not in the auctioneer's pile"));
        }
        let ents = self.r71().entities.clone();
        let n = ents.len();
        let idx = self.r71().entity_index;
        let (p1, p2, rc) = (ents[(idx + 1) % n], ents[(idx + 2) % n], ents[(idx + 3) % n]);
        {
            let a = &mut self.r71m().auction;
            a.selected_company = Some(company.to_string());
            a.auctioneer = Some(pid);
            a.last_auctioneer = Some(pid);
            a.player1 = Some(p1);
            a.player2 = Some(p2);
            a.receiver = Some(rc);
            a.auctioning = Some(company.to_string());
        }
        self.g1871_unpass_player(p1);
        self.g1871_unpass_player(p2);
        self.g1871_goto(p1);
        self.g1871_auto_pass_if_forced()
    }

    /// Auctioner#add_bid (G1871's `max_bid`: the player's cash), then
    /// `next_bidder!`.
    fn g1871_process_bid(&mut self, pid: u32, company: &str, price: i32) -> Result<(), GameError> {
        // Ruby's `add_bid` reads the action's company; a bid on another
        // company than the one up would corrupt the auction (the site never
        // sends one): refused.
        if self.r71().auction.auctioning.as_deref() != Some(company) {
            return err(format!("1871: {company} is not the company up for auction"));
        }
        let min = self.g1871_min_bid(company);
        if price < min {
            return err(format!("Minimum bid is ${min} for {}", self.g1871_company_name(company)));
        }
        if self.g1871_pdf("bid_multiple_of_5") && price % data::MIN_BID_INCREMENT != 0 {
            return err(format!("A bid must be a multiple of {} (printed rules 5.2)", data::MIN_BID_INCREMENT));
        }
        let max = self.g1871_player_cash(pid);
        if price > max {
            return err(format!("Cannot afford bid. Maximum possible bid is {max}"));
        }
        let a = &mut self.r71m().auction;
        let bids = match a.bids.iter().position(|(c, _)| c == company) {
            Some(i) => &mut a.bids[i].1,
            None => {
                a.bids.push((company.to_string(), Vec::new()));
                &mut a.bids.last_mut().unwrap().1
            }
        };
        bids.retain(|(p, _)| *p != pid);
        bids.push((pid, price));
        self.g1871_next_bidder()
    }

    /// Auction#process_pass.
    fn g1871_process_pass(&mut self, pid: u32) -> Result<(), GameError> {
        self.g1871_pass_player(pid);
        let a = self.r71().auction.clone();
        let company = a.auctioning.clone().unwrap_or_default();
        if let Some((winner, price)) = a.highest(&company) {
            // win_item(highest_bid)
            self.g1871_assign_item(winner, &company, price)?;
            return self.g1871_end_auction();
        }
        let both = a.player1.map_or(false, |p| self.g1871_player_passed(p))
            && a.player2.map_or(false, |p| self.g1871_player_passed(p));
        if both {
            return self.g1871_force_item(&company);
        }
        self.g1871_next_bidder()
    }

    /// Auction#min_bid: value + 5 with no bid, else the high bid + 5.
    pub(crate) fn g1871_min_bid(&self, company: &str) -> i32 {
        match self.r71().auction.highest(company) {
            Some((_, price)) => price + data::MIN_BID_INCREMENT,
            None => self.g1871_company_value(company) + data::MIN_BID_INCREMENT,
        }
    }

    /// Auction#next_bidder!: the other bidder, then the auto-pass check.
    fn g1871_next_bidder(&mut self) -> Result<(), GameError> {
        let a = self.r71().auction.clone();
        let cur = self.r71().entities[self.r71().entity_index];
        let next = if Some(cur) == a.player1 { a.player2 } else { a.player1 };
        if let Some(p) = next {
            self.g1871_goto(p);
        }
        self.g1871_auto_pass_if_forced()
    }

    /// Auction#auto_pass_if_forced!: a bidder who can't pay the minimum
    /// passes (Ruby's `@round.process_action(Pass)`: the round's whole
    /// processing, nested; no record).
    fn g1871_auto_pass_if_forced(&mut self) -> Result<(), GameError> {
        let pid = self.r71().entities[self.r71().entity_index];
        let company = self.r71().auction.selected_company.clone().unwrap_or_default();
        let min = self.g1871_min_bid(&company);
        if self.g1871_player_cash(pid) >= min {
            return Ok(());
        }
        self.g1871_round_process(&Action::Pass { entity_id: pid.to_string() })
    }

    /// Auction#assign_item: the company to the player, paid to the bank;
    /// out of the auctioneer's pile and the auction; `after_buy_company`.
    fn g1871_assign_item(&mut self, pid: u32, company: &str, price: i32) -> Result<(), GameError> {
        let cash = self.g1871_player_cash(pid);
        if cash < price {
            return err(format!("Player {pid} has ${cash} and cannot spend ${price}"));
        }
        if let Some(i) = self.g1871_co_idx(company) {
            self.companies[i].owner = EntityId::player(pid);
        }
        self.g71m().player_companies.entry(pid).or_default().push(company.to_string());
        self.g1871_player_mut(pid).cash -= price;
        self.bank.cash += price;
        let auctioneer = self.r71().auction.auctioneer;
        let st = self.g71m();
        if let Some(a) = auctioneer {
            if let Some(v) = st.unsold.get_mut(&a) {
                v.retain(|c| c != company);
            }
        }
        st.round.auction.companies.retain(|c| c != company);
        st.round.auction.bids.retain(|(c, _)| c != company);
        self.g1871_after_buy_company(pid, company);
        Ok(())
    }

    /// G1871#after_buy_company: the `shares` abilities (a 20% certificate
    /// makes the buyer president by hand, then every share is bought free
    /// with no presidency change), the Union Bank company's value set to 0,
    /// and a P company's PEIR share (with the PEIR's president recomputed).
    fn g1871_after_buy_company(&mut self, pid: u32, company: &str) {
        let me = EntityId::player(pid);
        let abilities = data::COMPANY_ABILITIES.iter().find(|(s, _)| *s == company).map(|(_, a)| *a).unwrap_or(&[]);
        for a in abilities {
            let kind = a.iter().find(|(k, _)| *k == "type").map(|(_, v)| *v).unwrap_or("");
            if kind != "shares" {
                continue;
            }
            let ids = a.iter().find(|(k, _)| *k == "shares").map(|(_, v)| *v).unwrap_or("");
            // `shares:` is one id or a list
            let ids: Vec<String> = if ids.starts_with('[') {
                serde_json::from_str(ids).unwrap_or_default()
            } else {
                vec![ids.to_string()]
            };
            for id in ids {
                let Some(i) = self.g1871_share_by_id(&id) else { continue };
                let (corp, pct) = {
                    let s = &self.g71().shares.all[i];
                    (s.corp.clone(), s.percent)
                };
                if pct >= 20 {
                    self.g71m().corps.get_mut(&corp).unwrap().owner = me.clone();
                }
                self.g1871_buy_shares_free(&me, &[i], false);
            }
        }
        if company == UB_COMPANY {
            if let Some(i) = self.g1871_co_idx(company) {
                self.companies[i].value = 0;
            }
        }
        if !company.starts_with('P') {
            return;
        }
        // a P company: its PEIR share to the player; the PEIR's president
        let share = self.g71().peir_company_shares.iter().find(|(p, _)| p == company).map(|(_, s)| s.clone());
        if let Some(i) = share.and_then(|s| self.g1871_share_by_id(&s)) {
            self.g1871_transfer_shares(&[i], &me, false);
        }
        let owner = self.g1871_peir_owner();
        self.g71m().corps.get_mut(super::PEIR).unwrap().owner = owner;
    }

    /// G1871#peir_owner: the holders (players and the Union Bank) with the
    /// most PEIR, the one holding the lowest-numbered PEIR share.
    pub(crate) fn g1871_peir_owner(&self) -> EntityId {
        let st = self.g71();
        let holders = st.shares.player_share_holders(super::PEIR);
        let Some(max) = holders.iter().map(|(_, p)| *p).max() else { return EntityId::none() };
        let mut best: Option<(u32, EntityId)> = None;
        for (o, p) in holders {
            if p != max {
                continue;
            }
            let lowest = st.shares.shares_of(&o, super::PEIR).into_iter().map(|i| st.shares.all[i].index).min();
            if let Some(idx) = lowest {
                if best.as_ref().map_or(true, |(b, _)| idx < *b) {
                    best = Some((idx, o));
                }
            }
        }
        best.map_or_else(EntityId::none, |(_, o)| o)
    }

    /// Auction#force_item: the receiver buys at face if it can, else the
    /// richest player.
    fn g1871_force_item(&mut self, company: &str) -> Result<(), GameError> {
        let value = self.g1871_company_value(company);
        let receiver = self.r71().auction.receiver.unwrap_or_default();
        if self.g1871_player_cash(receiver) >= value {
            self.g1871_assign_item(receiver, company, value)?;
        } else {
            self.g1871_force_on_highest_cash(company)?;
        }
        self.g1871_end_auction()
    }

    /// The player with the most cash: Ruby's `entities.max_by(&:cash)` (the
    /// first in the round's order, seat 1 first); under
    /// `pdf_forced_buy_ties_from_auctioneer` the first from the auctioneer.
    fn g1871_richest(&self) -> u32 {
        let ents = self.r71().entities.clone();
        let n = ents.len();
        let start = if self.g1871_pdf("forced_buy_ties_from_auctioneer") {
            self.r71().auction.auctioneer.and_then(|a| ents.iter().position(|&p| p == a)).unwrap_or(0)
        } else {
            0
        };
        let mut best: Option<(u32, i32)> = None;
        for k in 0..n {
            let p = ents[(start + k) % n];
            let c = self.g1871_player_cash(p);
            if best.map_or(true, |(_, b)| c > b) {
                best = Some((p, c));
            }
        }
        best.map_or(0, |(p, _)| p)
    }

    /// Auction#force_on_highest_cash: the privates pay out (the King's Mail
    /// left out) until the richest player can pay; that player buys at face.
    /// When a payout pays nothing, no payout ever will and Ruby loops forever
    /// (a dead end, `rules::AuctionStall`): the engine's way out,
    /// `rules::AUCTION_STALL`, noted in `ruby_dead_ends`.
    fn g1871_force_on_highest_cash(&mut self, company: &str) -> Result<(), GameError> {
        let value = self.g1871_company_value(company);
        let mut highest = self.g1871_richest();
        let mut guard = 0;
        while self.g1871_player_cash(highest) < value {
            guard += 1;
            if guard > 10_000 || !self.g1871_payout_companies(&[KM]) {
                let cash = self.g1871_player_cash(highest);
                let price = match super::rules::AUCTION_STALL {
                    super::rules::AuctionStall::RichestPaysAllCash => cash,
                    super::rules::AuctionStall::RichestTakesFree => 0,
                };
                self.g71m().ruby_dead_ends.push(format!(
                    "the auction: nobody can buy {company} (${value}) and no private pays out (Ruby loops forever); \
                     Player {highest}, with the most cash (${cash}), buys it for ${price}"
                ));
                return self.g1871_assign_item(highest, company, price);
            }
            highest = self.g1871_richest();
        }
        self.g1871_assign_item(highest, company, value)
    }

    /// Game::Base#payout_companies(ignore:): every company of `@companies`
    /// with an owner and a positive revenue pays it to its owner (from the
    /// bank). Returns whether anything was paid.
    pub(crate) fn g1871_payout_companies(&mut self, ignore: &[&str]) -> bool {
        let list = self.g71().companies.clone();
        let mut paid = false;
        for sym in list {
            if ignore.contains(&sym.as_str()) {
                continue;
            }
            let Some(i) = self.g1871_co_idx(&sym) else { continue };
            let (owner, revenue, closed) =
                (self.companies[i].owner.clone(), self.companies[i].revenue, self.companies[i].closed);
            if owner.is_none() || closed || revenue <= 0 {
                continue;
            }
            self.bank.cash -= revenue;
            if let Some(pid) = owner.player_id() {
                self.g1871_player_mut(pid).cash += revenue;
            } else if let Some(c) = owner.corp_sym() {
                let ci = self.g1871_ci(c);
                self.corporations[ci].cash += revenue;
            } else if owner == super::shares::ub_id() {
                self.g71m().ub_cash += revenue;
            }
            paid = true;
        }
        paid
    }

    /// Auction#end_auction!: the first bidder is the next auctioneer; the
    /// bidders unpassed; the auction's players cleared; a next auctioneer
    /// with one company left offers it at once (Ruby's nested `Offer`).
    fn g1871_end_auction(&mut self) -> Result<(), GameError> {
        let next = self.r71().auction.player1.unwrap_or_default();
        self.g1871_goto(next);
        let a = self.r71().auction.clone();
        for p in [a.player1, a.player2].into_iter().flatten() {
            self.g1871_unpass_player(p);
        }
        {
            let a = &mut self.r71m().auction;
            a.auctioneer = None;
            a.auctioning = None;
            a.player1 = None;
            a.player2 = None;
            a.receiver = None;
        }
        let pile = self.g71().unsold.get(&next).cloned().unwrap_or_default();
        if pile.len() == 1 {
            return self.g1871_round_process(&Action::Offer { entity_id: next.to_string(), company_sym: pile[0].clone() });
        }
        Ok(())
    }
}
