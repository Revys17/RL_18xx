//! The initial auction of the privates: a port of `G1817::Step::
//! SelectionAuction` on `Engine::Step::PassableAuction` and
//! `Engine::Step::Auctioner` (docs/RUST_PORT_1817_1871_1846.md §1.2
//! mechanism 1).
//!
//! In player order each player opens an auction on a private (`bid`) or
//! passes; everyone who can afford the minimum joins, the opener always; a
//! pass leaves that auction and the last bidder left wins. Without
//! `volatility` the bank's SEED_MONEY pays the difference between a
//! company's value and its price, so the opening bid may start at
//! `max(0, value − seed left)`; with it there is no seed money, bids start
//! at 0, nobody may pass outside an auction, and the companies sit in a
//! six-row pyramid (Ruby's RNG) of which only the bottom row is biddable —
//! selling a company there closes a neighbour left without a neighbour of
//! its own. If every player passes in a row, the remaining privates close.
//!
//! Ruby validates a bid's price (the minimum, the $5 grid, the bidder's
//! cash) but not its target: `may_bid?` (the pyramid's bottom row) is the
//! UI's. Replay accepts what Ruby accepts; the generator (a later stage)
//! offers only `may_bid?` companies.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};

use super::{err, Ent};

/// One standing bid (a Ruby `Action::Bid` kept in `@bids[company]`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BidRec {
    pub player: u32,
    pub price: i32,
}

/// SelectionAuction's ivars (and PassableAuction's / Auctioner's).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AuctionSt {
    /// `@companies`: the companies still to be auctioned (Ruby order).
    pub companies: Vec<String>,
    /// `@tiered_companies`: the rows, top first ("" = `empty_auction_slot`).
    /// Without volatility one row of every company.
    pub tiered: Vec<Vec<String>>,
    /// `@seed_money` (None under volatility).
    pub seed_money: Option<i32>,
    /// `@bids`: company -> bids in placement order.
    pub bids: BTreeMap<String, Vec<BidRec>>,
    /// `@auctioning` (the company up for auction).
    pub auctioning: Option<String>,
    /// `@active_bidders` (players still in the auction, round order).
    pub active_bidders: Vec<u32>,
    /// `@auction_triggerer`.
    pub auction_triggerer: Option<u32>,
    /// `@last_auction_winner`.
    pub last_auction_winner: Option<u32>,
}

impl AuctionSt {
    /// Auctioner#highest_bid.
    pub fn highest_bid(&self, company: &str) -> Option<&BidRec> {
        // max_by: the first maximum (bids never tie: each is the minimum or more)
        let bids = self.bids.get(company)?;
        let mut best: Option<&BidRec> = None;
        for b in bids {
            if best.map_or(true, |x| b.price > x.price) {
                best = Some(b);
            }
        }
        best
    }

    /// Auctioner#auctioning (`active_auction`: the company only while it has
    /// bids).
    pub fn auctioning_with_bids(&self) -> Option<&str> {
        let c = self.auctioning.as_deref()?;
        if self.bids.get(c).map_or(true, |b| b.is_empty()) {
            None
        } else {
            Some(c)
        }
    }
}

impl crate::game::BaseGame {
    fn auc(&self) -> &AuctionSt {
        &self.r17().auction
    }
    fn aucm(&mut self) -> &mut AuctionSt {
        &mut self.r17m().auction
    }

    /// SelectionAuction#setup (`setup_auction`, `@companies`,
    /// `setup_tiered_auction`, `@seed_money`).
    pub(crate) fn g1817_auction_setup(&mut self) {
        let fam = self.fam17();
        let volatility = self.g1817_volatility();
        // @companies = @game.companies.reject(&:closed?).dup
        let companies: Vec<String> = self.g17().companies.clone();
        let companies: Vec<String> = companies
            .into_iter()
            .filter(|c| self.g1817_co_idx(c).map_or(false, |i| !self.companies[i].closed))
            .collect();
        let tiered = if volatility {
            // companies.sort_by! { @game.rand }; the pittsburgh private first;
            // 6 rows of 1..6
            let mut keyed: Vec<(u64, usize, String)> = Vec::new();
            for (i, c) in companies.iter().enumerate() {
                let k = self.g17m().rng.next();
                keyed.push((k, i, c.clone()));
            }
            keyed.sort_by_key(|(k, i, _)| (*k, *i));
            let mut order: Vec<String> = keyed.into_iter().map(|(_, _, c)| c).collect();
            let pp = self.g17().pittsburgh_private.clone();
            if let Some(p) = &pp {
                order.retain(|c| c != p);
                order.insert(0, p.clone());
            }
            let mut rows = Vec::new();
            for i in 0..6 {
                let take = (i + 1).min(order.len());
                rows.push(order.drain(..take).collect::<Vec<_>>());
            }
            rows
        } else {
            vec![companies.clone()]
        };
        let a = self.aucm();
        a.companies = companies;
        a.tiered = tiered;
        a.seed_money = if volatility { None } else { Some(fam.seed_money) };
        a.bids.clear();
        a.auctioning = None;
        a.active_bidders.clear();
        a.auction_triggerer = None;
    }

    /// SelectionAuction#active_entities[0].
    pub(crate) fn g1817_auction_current_entity(&self) -> Option<Ent> {
        let a = self.auc();
        if let Some(c) = &a.auctioning {
            if let Some(win) = a.highest_bid(c) {
                if !a.active_bidders.is_empty() {
                    let i = a.active_bidders.iter().position(|&p| p == win.player)?;
                    return Some(Ent::Player(a.active_bidders[(i + 1) % a.active_bidders.len()]));
                }
            }
        }
        self.g1817_round_entity()
    }

    /// SelectionAuction#actions.
    pub(crate) fn g1817_auction_actions(&self, ent: &Ent) -> Vec<&'static str> {
        if self.auc().companies.is_empty() {
            return Vec::new();
        }
        if self.g1817_auction_current_entity().as_ref() != Some(ent) {
            return Vec::new();
        }
        if self.g1817_volatility() && self.auc().auctioning.is_none() {
            return vec!["bid"];
        }
        vec!["bid", "pass"]
    }

    /// SelectionAuction#starting_bid.
    pub(crate) fn g1817_auction_starting_bid(&self, company: &str) -> i32 {
        if self.g1817_volatility() {
            return 0;
        }
        let value = self.g1817_co_idx(company).map_or(0, |i| self.companies[i].value);
        (value - self.auc().seed_money.unwrap_or(0)).max(0)
    }

    /// SelectionAuction#min_bid.
    pub(crate) fn g1817_auction_min_bid(&self, company: &str) -> i32 {
        match self.auc().highest_bid(company) {
            None => self.g1817_auction_starting_bid(company),
            Some(b) => b.price + self.fam17().min_bid_increment,
        }
    }

    /// SelectionAuction#max_bid (the player's cash); with the optional rule `capped_private_bids` (the printed
    /// rule 4.2: "No bid may be negative or exceed the face value of the private company"), at most the company's
    /// face value -- the bid's limit and the generator's range; who stays in the auction is Ruby's (the cash), so a
    /// bidder the cap stops passes, as in Ruby's auction.
    pub(crate) fn g1817_auction_max_bid(&self, pid: u32, company: &str) -> i32 {
        let cash = self.g1817_player_cash(pid);
        match self.g1817_private_bid_cap(company) {
            Some(face) => cash.min(face),
            None => cash,
        }
    }

    /// The face value a bid for `company` may not exceed under `capped_private_bids`, None without the rule.
    pub(crate) fn g1817_private_bid_cap(&self, company: &str) -> Option<i32> {
        if !self.g1817_rule(Self::CAPPED_PRIVATE_BIDS) {
            return None;
        }
        self.g1817_co_idx(company).map(|i| self.companies[i].value)
    }

    /// SelectionAuction#may_bid?: a real company in the pyramid's bottom row
    /// (the UI's and the generator's test; Ruby's processing does not check
    /// it).
    pub(crate) fn g1817_auction_may_bid(&self, company: &str) -> bool {
        !company.is_empty() && self.auc().tiered.last().map_or(false, |row| row.iter().any(|c| c == company))
    }

    pub(crate) fn g1817_auction_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(pid) = *ent else {
            return err(format!("1817: {} cannot act in the auction", ent.id()));
        };
        match action {
            Action::Bid { company_sym, price, .. } => self.g1817_auction_bid(pid, company_sym, *price),
            Action::Pass { .. } => {
                self.g1817_auction_pass(pid);
                Ok(())
            }
            _ => err(format!("1817: {} in the auction", action.action_type())),
        }
    }

    /// SelectionAuction#process_bid.
    fn g1817_auction_bid(&mut self, pid: u32, company: &str, price: i32) -> Result<(), GameError> {
        self.g1817_unpass_player(pid);
        if self.auc().auctioning_with_bids().is_some() {
            self.g1817_auction_add_bid(pid, company, price)
        } else {
            // PassableAuction#selection_bid
            self.g1817_auction_add_bid(pid, company, price)?;
            self.aucm().auction_triggerer = Some(pid);
            self.g1817_auction_entity(company);
            if self.auc().auctioning_with_bids().is_some() {
                self.g1817_auction_next_entity();
            }
            Ok(())
        }
    }

    /// Auctioner#add_bid (the price checks) then PassableAuction#add_bid
    /// (bidders who can no longer afford the minimum leave the auction).
    fn g1817_auction_add_bid(&mut self, pid: u32, company: &str, price: i32) -> Result<(), GameError> {
        if self.g1817_co_idx(company).is_none() {
            return err(format!("1817: no company {company}"));
        }
        let min = self.g1817_auction_min_bid(company);
        if price < min {
            return err(format!("Minimum bid is ${min} for {company}"));
        }
        let inc = self.fam17().min_bid_increment;
        if self.fam17().must_bid_increment_multiple && (price - min) % inc != 0 {
            return err(format!("Must increase bid by a multiple of {inc}"));
        }
        if let Some(face) = self.g1817_private_bid_cap(company) {
            if price > face {
                let name = self.g1817_co_idx(company).map_or(company.to_string(), |i| self.companies[i].name.clone());
                return err(format!(
                    "No bid may exceed {name}'s face value of ${face} (1817 rules 4.2; this table caps private bids at \
                     face value)"
                ));
            }
        }
        let max = self.g1817_auction_max_bid(pid, company);
        if price > max {
            return err(format!("Cannot afford bid. Maximum possible bid is {max}"));
        }
        let bids = self.aucm().bids.entry(company.to_string()).or_default();
        bids.retain(|b| b.player != pid);
        bids.push(BidRec { player: pid, price });

        let Some(auctioning) = self.auc().auctioning.clone() else { return Ok(()) };
        let min = self.g1817_auction_min_bid(&auctioning);
        let passing: Vec<u32> = self
            .auc()
            .active_bidders
            .iter()
            .copied()
            // (Ruby's max_bid, the cash: under `capped_private_bids` a bidder whose cash reaches the minimum but whose
            // cap doesn't stays in and passes, so the auction is Ruby's move for move)
            .filter(|&p| p != pid && self.g1817_player_cash(p) < min)
            .collect();
        for p in passing {
            self.g1817_auction_remove(p);
        }
        Ok(())
    }

    /// PassableAuction#auction_entity.
    fn g1817_auction_entity(&mut self, company: &str) {
        self.aucm().auctioning = Some(company.to_string());
        let min = self.g1817_auction_min_bid(company);
        let triggerer = self.auc().auction_triggerer;
        // initial_auction_entities: the round's entities (the players)
        let players: Vec<u32> = self.r17().entities.iter().filter_map(|e| e.parse().ok()).collect();
        let active: Vec<u32> = players
            .into_iter()
            .filter(|&p| Some(p) == triggerer || self.g1817_player_cash(p) >= min)
            .collect();
        self.aucm().active_bidders = active;
        self.g1817_auction_resolve_bids();
    }

    /// PassableAuction#remove_from_auction + Auctioner#remove_from_auction.
    fn g1817_auction_remove(&mut self, pid: u32) {
        self.aucm().active_bidders.retain(|&p| p != pid);
        if let Some(c) = self.auc().auctioning_with_bids().map(|c| c.to_string()) {
            if let Some(b) = self.aucm().bids.get_mut(&c) {
                b.retain(|x| x.player != pid);
            }
        }
        self.g1817_auction_resolve_bids();
    }

    /// SelectionAuction#process_pass.
    fn g1817_auction_pass(&mut self, pid: u32) {
        if self.auc().auctioning_with_bids().is_some() {
            // pass_auction
            self.g1817_auction_remove(pid);
            self.g1817_auction_resolve_bids();
        } else {
            self.g1817_pass_player(pid);
            let players: Vec<u32> = self.r17().entities.iter().filter_map(|e| e.parse().ok()).collect();
            if players.iter().all(|&p| self.g1817_player_passed(p)) {
                self.g1817_auction_all_passed();
                return;
            }
            self.g1817_auction_next_entity();
        }
    }

    /// SelectionAuction#resolve_bids: PassableAuction's (the last bidder
    /// wins), then every player unpassed and the round back at the player
    /// after the auction's starter (the last winner under volatility, else
    /// the opener) — even when nobody won yet, as Ruby does.
    fn g1817_auction_resolve_bids(&mut self) {
        if let Some(company) = self.auc().auctioning.clone() {
            let n = self.auc().active_bidders.len();
            let first_bid = self.auc().bids.get(&company).and_then(|b| b.first()).cloned();
            // `@active_bidders.none?` never happens (the opener stays in)
            if n == 1 {
                if let Some(winner) = first_bid {
                    self.g1817_auction_win(&company, winner);
                    let a = self.aucm();
                    a.bids.clear();
                    a.active_bidders.clear();
                    a.auctioning = None;
                }
            }
        }
        let players: Vec<u32> = self.r17().entities.iter().filter_map(|e| e.parse().ok()).collect();
        for p in players {
            self.g1817_unpass_player(p);
        }
        let start = if self.g1817_volatility() && self.auc().last_auction_winner.is_some() {
            self.auc().last_auction_winner
        } else {
            self.auc().auction_triggerer
        };
        if let Some(s) = start {
            // goto_entity!(start_player)
            if let Some(i) = self.r17().entities.iter().position(|e| e == &s.to_string()) {
                self.r17m().entity_index = i;
            }
        }
        self.g1817_auction_next_entity();
    }

    /// SelectionAuction#next_entity!: the next player who has not passed.
    fn g1817_auction_next_entity(&mut self) {
        let n = self.r17().entities.len();
        for _ in 0..n {
            let r = self.r17m();
            r.entity_index = (r.entity_index + 1) % n;
            let id: Option<u32> = self.r17().entities[self.r17().entity_index].parse().ok();
            if !id.map_or(false, |p| self.g1817_player_passed(p)) {
                return;
            }
        }
    }

    /// SelectionAuction#win_bid.
    fn g1817_auction_win(&mut self, company: &str, winner: BidRec) {
        let pid = winner.player;
        let price = winner.price;
        self.aucm().last_auction_winner = Some(pid);
        let ci = self.g1817_co_idx(company).expect("auctioned company");
        let value = self.companies[ci].value;
        self.companies[ci].owner = crate::entities::EntityId::player(pid);
        // seed_money_provided
        let seed = (value - price).max(0);
        if let Some(s) = self.auc().seed_money {
            if seed > 0 {
                self.aucm().seed_money = Some(s - seed);
            }
        }
        if price > 0 {
            self.g1817_player_pays_bank(pid, price);
        }
        self.g1817_auction_company_finished(company);
    }

    /// SelectionAuction#company_auction_finished.
    fn g1817_auction_company_finished(&mut self, company: &str) {
        self.aucm().companies.retain(|c| c != company);
        if !self.g1817_volatility() {
            if let Some(row) = self.aucm().tiered.get_mut(0) {
                row.retain(|c| c != company);
            }
            return;
        }
        let in_slot = |row: &[String], i: isize| -> bool {
            i >= 0 && (i as usize) < row.len() && !row[i as usize].is_empty()
        };
        let rows = self.auc().tiered.clone();
        for (ri, row) in rows.iter().enumerate() {
            let Some(index) = row.iter().position(|c| c == company) else { continue };
            let mut row = row.clone();
            let index = index as isize;
            row[index as usize] = String::new();
            let mut closed: Vec<String> = Vec::new();
            if in_slot(&row, index - 1) && !in_slot(&row, index - 2) {
                closed.push(std::mem::take(&mut row[(index - 1) as usize]));
            }
            if in_slot(&row, index + 1) && !in_slot(&row, index + 2) {
                closed.push(std::mem::take(&mut row[(index + 1) as usize]));
            }
            for c in &closed {
                // remove_company_from_slot
                self.g1817_close_company(c);
                self.aucm().companies.retain(|x| x != c);
            }
            let empty = row.iter().all(|c| c.is_empty());
            let tiered = &mut self.aucm().tiered;
            tiered[ri] = row.clone();
            if empty {
                // @tiered_companies.delete(row): every row equal to it
                tiered.retain(|r| r != &row);
            }
            break;
        }
    }

    /// SelectionAuction#all_passed!: the remaining companies close, the round
    /// moves on once more (back to the priority deal player) and the step
    /// passes.
    fn g1817_auction_all_passed(&mut self) {
        let left: Vec<String> = self.auc().companies.clone();
        for c in left {
            self.g1817_close_company(&c);
        }
        let n = self.r17().entities.len();
        let r = self.r17m();
        r.entity_index = (r.entity_index + 1) % n;
        if let Some(i) = r.step_index(super::Step::SelectionAuction) {
            r.passed[i] = true;
        }
    }
}
