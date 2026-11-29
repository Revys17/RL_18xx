//! The acquisition round: `G1817::Round::Acquisition` and
//! `G1817::Step::Acquire` (on PassableAuction / Auctioner and TokenMerger) —
//! docs/RUST_PORT_1817_1871_1846.md §1.2 mechanism 5.
//!
//! The floated corporations are offered in reverse operating order. One in
//! the liquidation cell: the bank takes its cash and loans and auctions it
//! from $10; with no bid the bank liquidates it (tokens off the map, trains
//! gone), the old president settling the debt. One in the acquisition zone:
//! an auction from $10, nobody bound to bid. Any other: its president may
//! offer it (`assign`) when some player could pay its total value, then an
//! auction from that value (the treasury's shares paid by the bank). The
//! auction's winner `merge`s it into one of their corporations: the assets
//! move, loans are taken to pay, more may be taken or paid off, those over
//! the limit are repaid, the unpaid inherited ones move the price left, a
//! liquidated corporation's debt is settled, the shareholders are paid the
//! bid per share (shorts pay), and the acquired corporation is reset.
//!
//! Ruby leniencies kept: Acquire#actions does not check the acting entity
//! (any player may bid or pass on an auction, any entity's pass declines an
//! offer). A bid naming another corporation than the one up is refused (Ruby
//! files it under that corporation and then resolves only the one up).

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::{err, Ent};

const MIN_INCREMENT: i32 = 10;

impl BaseGame {
    /// The round's players (Ruby `@entities`: those with a presidency at its
    /// start).
    fn g1817_ar_players(&self) -> Vec<u32> {
        self.r17().entities.iter().filter_map(|s| s.parse().ok()).collect()
    }

    // -- the bidding power ------------------------------------------------------

    /// `treasury_share_compensation`: an offered corporation's treasury
    /// shares at market price.
    fn g1817_treasury_compensation(&self, corp: &str) -> i32 {
        if self.ma17().mode.as_deref() != Some("offered") {
            return 0;
        }
        let me = EntityId::corporation(corp);
        self.g1817_num_shares_of(&me, corp) * self.g1817_price(corp).unwrap_or(0)
    }

    /// G1817#buying_power(entity, extra_loans:).
    fn g1817_buying_power_extra(&self, corp: &str, extra_loans: i32) -> i32 {
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        let held = self.g17().corps.get(corp).map_or(0, |c| c.loans.len()) as i32;
        let avail = (self.g1817_maximum_loans(corp) as i32 - held).min(self.g17().loans.len() as i32 + extra_loans);
        cash + avail * self.fam17().loan_value
    }

    /// Acquire#max_bid_for_corporation.
    pub(crate) fn g1817_max_bid_for_corporation(&self, buyer: &str, acquired: &str) -> i32 {
        let n = self.g17().corps.get(acquired).map_or(0, |c| c.loans.len()) as i32;
        self.g1817_buying_power_extra(buyer, n) + self.corporations[self.g1817_ci(acquired)].cash
            + self.g1817_treasury_compensation(acquired)
            - n * self.fam17().loan_value
    }

    /// Acquire#can_acquire?.
    pub(crate) fn g1817_can_acquire(&self, corp: &str, buyer: &str) -> bool {
        let bi = self.g1817_ci(buyer);
        self.corporations[bi].floated && buyer != corp && !self.g1817_in_zone(buyer)
    }

    /// Acquire#max_bid (a corporation's own president: at most the minimum).
    pub(crate) fn g1817_acq_max_bid(&self, pid: u32, corp: &str) -> i32 {
        let bid = self
            .g1817_presidencies(pid)
            .into_iter()
            .filter(|c| self.g1817_can_acquire(corp, c))
            .map(|c| self.g1817_max_bid_for_corporation(&c, corp))
            .max()
            .unwrap_or(0);
        if self.g1817_corp_owner(corp) == EntityId::player(pid) {
            bid.min(self.g1817_acq_min_bid(corp))
        } else {
            bid
        }
    }

    /// Acquire#starting_bid: $10 in a zone, else the total value rounded up
    /// to $10.
    pub(crate) fn g1817_starting_bid(&self, corp: &str) -> i32 {
        if self.g1817_in_zone(corp) {
            return 10;
        }
        let v = self.g17().shares.total_shares(corp) * self.g1817_price(corp).unwrap_or(0);
        ((v as f64) / 10.0).ceil() as i32 * 10
    }

    /// Acquire#min_bid.
    pub(crate) fn g1817_acq_min_bid(&self, corp: &str) -> i32 {
        match self.g1817_acq_highest() {
            Some((_, p)) if self.ma17().auctioning.as_deref() == Some(corp) => p + MIN_INCREMENT,
            _ => self.g1817_starting_bid(corp),
        }
    }

    /// Auctioner#highest_bid (`max_by(&:price)`: the first maximum).
    fn g1817_acq_highest(&self) -> Option<(u32, i32)> {
        let mut best: Option<(u32, i32)> = None;
        for &(p, v) in &self.ma17().bids {
            if best.map_or(true, |b| v > b.1) {
                best = Some((p, v));
            }
        }
        best
    }

    /// Acquire#mergeable_by_entity: the player's corporations that can pay
    /// `bid` for `corp` and may acquire it.
    fn g1817_mergeable_by_entity(&self, pid: u32, corp: &str, bid: i32) -> Vec<String> {
        self.g1817_presidencies(pid)
            .into_iter()
            .filter(|c| self.g1817_max_bid_for_corporation(c, corp) >= bid && self.g1817_can_acquire(corp, c))
            .collect()
    }

    /// Acquire#mergeable(corporation) for the winner.
    pub(crate) fn g1817_acq_mergeable(&self) -> Vec<String> {
        let ma = self.ma17();
        if ma.offer.is_some() || ma.buyer.is_some() {
            return vec![];
        }
        match &ma.winner {
            Some((p, c, price)) => self.g1817_mergeable_by_entity(*p, c, *price),
            None => vec![],
        }
    }

    // -- who acts -----------------------------------------------------------------

    /// Acquire#active_entities (its liquidation re-check is
    /// `g1817_acq_recheck`).
    pub(crate) fn g1817_acq_current(&self) -> Option<Ent> {
        let ma = self.ma17();
        if let Some(o) = &ma.offer {
            return self.g1817_corp_player(o).map(Ent::Player);
        }
        if let Some(a) = &ma.auctioning {
            if let Some((hp, _)) = self.g1817_acq_highest() {
                let ab = &ma.active_bidders;
                let i = ab.iter().position(|&p| p == hp)?;
                return Some(Ent::Player(ab[(i + 1) % ab.len()]));
            }
            // the player to the left of the president
            let owner = self.g1817_corp_owner(a);
            let owner = if owner.is_market() {
                self.g17().owner_when_liquidated.get(a).cloned().unwrap_or_else(EntityId::none)
            } else {
                owner
            };
            let at = owner.player_id().and_then(|o| self.players.iter().position(|p| p.id == o)).unwrap_or(0);
            let n = self.players.len();
            return (0..n).map(|k| self.players[(at + 1 + k) % n].id).find(|p| ma.active_bidders.contains(p)).map(Ent::Player);
        }
        if let Some(b) = &ma.buyer {
            return Some(Ent::Corp(b.clone()));
        }
        if let Some((p, _, _)) = &ma.winner {
            return Some(Ent::Player(*p));
        }
        None
    }

    /// The re-checks Ruby makes inside Acquire#active_entities: a bankrupt
    /// next bidder passes; a corporation that entered a zone during the
    /// round (a bankruptcy's liquidation) is no longer auctioned.
    pub(crate) fn g1817_acq_recheck(&mut self) -> Result<(), GameError> {
        for _ in 0..64 {
            let ma = self.ma17();
            let target = ma.offer.clone().or(ma.buyer.clone()).or(ma.auctioning.clone()).or(ma.winner.as_ref().map(|w| w.1.clone()));
            if ma.buyer.is_none() {
                if let Some(t) = target {
                    if self.g1817_entered_zone_this_round(&t) {
                        self.r17m().offering.retain(|c| c != &t);
                        self.ma17m().offer = None;
                        self.g1817_acq_setup_auction()?;
                        continue;
                    }
                }
            }
            // a bankrupt first bidder passes
            if self.ma17().auctioning.is_some() && self.g1817_acq_highest().is_none() {
                if let Some(Ent::Player(p)) = self.g1817_acq_current() {
                    if self.players.iter().any(|x| x.id == p && x.bankrupt) {
                        self.g1817_acq_pass_auction(p)?;
                        continue;
                    }
                }
            }
            return Ok(());
        }
        Ok(())
    }

    /// `corporation_entered_acquisition_this_round?`.
    fn g1817_entered_zone_this_round(&self, corp: &str) -> bool {
        let Some(cell) = self.g1817_cell(corp) else { return false };
        if !(cell.acquisition() || cell.liquidation()) {
            return false;
        }
        let now = cell.kind();
        let then = self
            .g17()
            .stock_prices_start_merger
            .get(corp)
            .cloned()
            .flatten()
            .and_then(|at| self.g17().market.cell(at).and_then(|c| c.kind()));
        now != then
    }

    // -- the step ----------------------------------------------------------------

    fn g1817_acq_can_take_loan(&self, corp: &str) -> bool {
        self.ma17().buyer.as_deref() == Some(corp) && self.g1817_can_take_loan(corp) && !self.ma17().passed_take_loans
    }

    fn g1817_acq_can_payoff(&self, corp: &str) -> bool {
        self.ma17().buyer.as_deref() == Some(corp)
            && self.ma17().unpaid_loans > 0
            && self.corporations[self.g1817_ci(corp)].cash >= self.fam17().loan_value
            && !self.ma17().passed_payoff_loans
    }

    pub(crate) fn g1817_acquire_actions(&self, ent: &Ent) -> Vec<&'static str> {
        if matches!(ent, Ent::Company(_)) {
            return vec![];
        }
        let ma = self.ma17();
        if ma.offer.is_some() {
            return vec!["assign", "pass"];
        }
        if ma.auctioning.is_some() {
            return vec!["bid", "pass"];
        }
        if let Ent::Corp(c) = ent {
            if self.g1817_acq_can_take_loan(c) {
                return vec!["take_loan", "pass"];
            }
            if self.g1817_acq_can_payoff(c) {
                return vec!["payoff_loan", "pass"];
            }
        }
        let mut a = Vec::new();
        if let (Some((p, _, _)), Ent::Player(e)) = (&ma.winner, ent) {
            if p == e {
                a.push("merge");
            }
        }
        a
    }

    /// Acquire#setup_auction.
    pub(crate) fn g1817_acq_setup_auction(&mut self) -> Result<(), GameError> {
        for _ in 0..256 {
            {
                let ma = self.ma17m();
                ma.bids.clear();
                ma.auctioning = None;
                ma.active_bidders.clear();
            }
            let Some(corp) = self.r17().offering.first().cloned() else {
                if let Some(i) = self.r17().step_index(super::Step::Acquire) {
                    self.r17m().passed[i] = true;
                }
                return Ok(());
            };
            self.ma17m().liquidation_cash = 0;
            self.ma17m().liquidation_loans.clear();
            if self.g1817_entered_zone_this_round(&corp) {
                self.r17m().offering.remove(0);
                continue;
            }
            let cell = self.g1817_cell(&corp).cloned();
            if cell.as_ref().map_or(false, |c| c.liquidation()) {
                let ci = self.g1817_ci(&corp);
                let cash = self.corporations[ci].cash;
                let loans = std::mem::take(&mut self.g17m().corps.get_mut(&corp).expect("corp").loans);
                self.ma17m().liquidation_cash = cash;
                self.ma17m().liquidation_loans = loans;
                if cash > 0 {
                    self.g1817_spend(&EntityId::corporation(&corp), cash, &EntityId::bank());
                }
                self.ma17m().mode = Some("liquidate".into());
                return self.g1817_acq_auction_entity(&corp);
            }
            if cell.as_ref().map_or(false, |c| c.acquisition()) {
                self.ma17m().mode = Some("acquisition".into());
                return self.g1817_acq_auction_entity(&corp);
            }
            self.ma17m().mode = Some("offered".into());
            let min = self.g1817_acq_min_bid(&corp);
            let any = self.g1817_ar_players().into_iter().any(|p| self.g1817_acq_max_bid(p, &corp) >= min);
            if any {
                self.ma17m().offer = Some(corp);
                return Ok(());
            }
            self.r17m().offering.remove(0);
        }
        err("1817: the acquisition round's offering did not settle")
    }

    /// PassableAuction#auction_entity: the round's players who can pay the
    /// minimum join, then resolve_bids.
    fn g1817_acq_auction_entity(&mut self, corp: &str) -> Result<(), GameError> {
        self.ma17m().auctioning = Some(corp.to_string());
        let min = self.g1817_acq_min_bid(corp);
        let bidders: Vec<u32> = self.g1817_ar_players().into_iter().filter(|&p| self.g1817_acq_max_bid(p, corp) >= min).collect();
        self.ma17m().active_bidders = bidders;
        self.g1817_acq_resolve_bids()
    }

    /// PassableAuction#resolve_bids.
    fn g1817_acq_resolve_bids(&mut self) -> Result<(), GameError> {
        let Some(corp) = self.ma17().auctioning.clone() else { return Ok(()) };
        let winner: Option<(u32, i32)> = if self.ma17().active_bidders.is_empty() {
            None
        } else {
            if self.ma17().active_bidders.len() != 1 || self.ma17().bids.is_empty() {
                return Ok(());
            }
            self.ma17().bids.first().copied()
        };
        if let Some((p, price)) = winner {
            self.ma17m().winner = Some((p, corp.clone(), price));
        }
        {
            let ma = self.ma17m();
            ma.bids.clear();
            ma.active_bidders.clear();
            ma.auctioning = None;
        }
        self.g1817_acq_post_win_bid(winner.is_some(), &corp)
    }

    /// Acquire#post_win_bid.
    fn g1817_acq_post_win_bid(&mut self, won: bool, corp: &str) -> Result<(), GameError> {
        if won {
            let m = self.g1817_acq_mergeable();
            if m.len() == 1 {
                return self.g1817_process_acquire(&m[0]);
            }
            return Ok(());
        }
        if self.ma17().mode.as_deref() == Some("liquidate") {
            self.g1817_bank_liquidate(corp)?;
        }
        self.r17m().offering.retain(|c| c != corp);
        self.g1817_acq_setup_auction()
    }

    /// Auctioner#pass_auction / PassableAuction#remove_from_auction.
    fn g1817_acq_pass_auction(&mut self, pid: u32) -> Result<(), GameError> {
        self.ma17m().active_bidders.retain(|&p| p != pid);
        self.ma17m().bids.retain(|b| b.0 != pid);
        self.g1817_acq_resolve_bids()
    }

    /// Acquire#process_golden_parachute: the Golden Parachute's corporation's
    /// president gets $100 unless they buy it themselves.
    fn g1817_golden_parachute(&mut self, target: &str, buyer: Option<&str>) {
        if !self.g1817_volatility() || !self.g1817_owns_company(target, "P20") {
            return;
        }
        let owner = self.g1817_corp_owner(target);
        if buyer.map_or(false, |b| self.g1817_corp_owner(b) == owner) || !owner.is_player() {
            return;
        }
        self.g1817_spend(&EntityId::bank(), 100, &owner);
    }

    /// Acquire#process_bank_liquidate.
    fn g1817_bank_liquidate(&mut self, corp: &str) -> Result<(), GameError> {
        self.g1817_golden_parachute(corp, None);
        let ci = self.g1817_ci(corp);
        let placed: Vec<String> =
            self.corporations[ci].tokens.iter().filter(|t| t.used && !t.city_hex_id.is_empty()).map(|t| t.city_hex_id.clone()).collect();
        for h in placed {
            self.g1817_remove_token(corp, &h);
        }
        self.g1817_settle_president(corp)
    }

    /// Acquire#process_acquire.
    fn g1817_process_acquire(&mut self, buyer: &str) -> Result<(), GameError> {
        let Some((wp, acquired, price)) = self.ma17().winner.clone() else { return err("no winner") };
        if !self.g1817_acq_mergeable().iter().any(|c| c == buyer) {
            return err(format!("Choose a corporation to acquire {acquired}"));
        }
        if self.g1817_corp_owner(buyer) != EntityId::player(wp) {
            return err(format!("Target corporation must be owned by {wp}"));
        }
        self.ma17m().buyer = Some(buyer.to_string());
        self.g1817_golden_parachute(&acquired, Some(buyer));
        if self.ma17().mode.as_deref() == Some("offered") {
            let comp = self.g1817_treasury_compensation(&acquired);
            if comp > 0 {
                self.g1817_spend(&EntityId::bank(), comp, &EntityId::corporation(&acquired));
            }
        }
        let (ai, bi) = (self.g1817_ci(&acquired), self.g1817_ci(buyer));
        let cash = self.corporations[ai].cash;
        if cash > 0 {
            self.g1817_spend(&EntityId::corporation(&acquired), cash, &EntityId::corporation(buyer));
        }
        if self.g1817_cell(&acquired).map_or(false, |c| c.liquidation()) {
            self.ma17m().liquidation_cash += price;
        }
        self.ma17m().shareholder_cash = price;
        self.g1817_transfer_companies(&acquired, buyer);
        let loans = std::mem::take(&mut self.g17m().corps.get_mut(&acquired).expect("corp").loans);
        self.ma17m().unpaid_loans = loans.len() as i32;
        self.g17m().corps.get_mut(buyer).expect("corp").loans.extend(loans);
        let trains = std::mem::take(&mut self.corporations[ai].trains);
        for mut t in trains {
            t.owner = EntityId::corporation(buyer);
            self.corporations[bi].trains.push(t);
        }
        let others = vec![acquired.clone()];
        self.g1817_remove_duplicate_tokens(buyer, &others);
        if self.g1817_tokens_above_limits(buyer, &others) {
            self.ma17m().removing_tokens = Some((buyer.to_string(), others.clone()));
        } else {
            self.g1817_move_tokens_to_surviving(buyer, &others)?;
        }
        // mandatory loans for the bid, then the bid paid
        while self.corporations[self.g1817_ci(buyer)].cash < price {
            if !self.g1817_can_take_loan(buyer) {
                return err(format!("Cannot take more than {} loans", self.g1817_maximum_loans(buyer)));
            }
            // `@game.take_loan(buyer, @game.loans.first)`: the pool's last
            self.g1817_take_loan(buyer)?;
        }
        self.g1817_spend(&EntityId::corporation(buyer), price, &EntityId::bank());
        self.ma17m().passed_take_loans = false;
        self.ma17m().passed_payoff_loans = false;
        self.g1817_acquire_post_loan()
    }

    /// Acquire#acquire_post_loan.
    fn g1817_acquire_post_loan(&mut self) -> Result<(), GameError> {
        let Some(buyer) = self.ma17().buyer.clone() else { return Ok(()) };
        if self.g1817_acq_can_take_loan(&buyer) {
            return Ok(());
        }
        // loans over the limit repaid (no price move)
        loop {
            let n = self.g17().corps.get(&buyer).map_or(0, |c| c.loans.len());
            if n <= self.g1817_maximum_loans(&buyer) {
                break;
            }
            let loan = self.g17m().corps.get_mut(&buyer).expect("corp").loans.pop().expect("loan");
            let v = self.fam17().loan_value;
            self.g1817_spend(&EntityId::corporation(&buyer), v, &EntityId::bank());
            self.g17m().loans.push(loan);
            self.loans_remaining = self.g17().loans.len() as u32;
            self.ma17m().unpaid_loans -= 1;
        }
        if self.g1817_acq_can_payoff(&buyer) {
            return Ok(());
        }
        let unpaid = self.ma17().unpaid_loans;
        if unpaid > 0 {
            for _ in 0..unpaid {
                self.g1817_move_left(&buyer);
            }
            if self.g1817_cell(&buyer).map_or(false, |c| c.acquisition()) {
                self.r17m().offering.retain(|c| c != &buyer);
            }
        }
        let acquired = self.ma17().winner.as_ref().map(|w| w.1.clone()).expect("winner");
        self.g1817_settle_president(&acquired)
    }

    /// Acquire#settle_president: a liquidated corporation's loans come back
    /// to the bank; the debt beyond the cash and the bid is the old
    /// president's (check_cash false); what is left goes to the shareholders.
    fn g1817_settle_president(&mut self, corp: &str) -> Result<(), GameError> {
        if self.g1817_cell(corp).map_or(false, |c| c.liquidation()) {
            let president = self.g1817_corp_owner(corp);
            let loans = std::mem::take(&mut self.ma17m().liquidation_loans);
            let loan_value = loans.len() as i32 * self.fam17().loan_value;
            let debt = (loan_value - self.ma17().liquidation_cash).max(0);
            self.g17m().loans.extend(loans);
            self.loans_remaining = self.g17().loans.len() as u32;
            if debt > 0 {
                if !president.is_market() {
                    self.g1817_spend(&president, debt, &EntityId::bank());
                }
                self.ma17m().shareholder_cash = 0;
            } else if loan_value > 0 {
                let lc = self.ma17().liquidation_cash;
                self.ma17m().shareholder_cash = lc - loan_value;
            } else {
                let lc = self.ma17().liquidation_cash;
                self.ma17m().shareholder_cash = lc;
            }
        }
        self.g1817_settle_shareholders(corp)
    }

    /// Acquire#settle_shareholders: each player gets (shorts pay) their
    /// shares × the cash per share.
    fn g1817_settle_shareholders(&mut self, corp: &str) -> Result<(), GameError> {
        let cash = self.ma17().shareholder_cash;
        if cash > 0 {
            let total = self.g17().shares.total_shares(corp).max(1);
            let per = cash / total;
            let ids: Vec<u32> = self.players.iter().map(|p| p.id).collect();
            for p in ids {
                let amount = self.g1817_num_shares_of(&EntityId::player(p), corp) * per;
                if amount != 0 {
                    self.g1817_spend(&EntityId::bank(), amount, &EntityId::player(p));
                }
            }
        }
        self.g1817_finalize_acquisition(corp)
    }

    /// Acquire#finalize_acquisition.
    fn g1817_finalize_acquisition(&mut self, corp: &str) -> Result<(), GameError> {
        let owner = self.g1817_corp_owner(corp);
        let ccp = if owner.is_market() {
            self.g17().owner_when_liquidated.get(corp).and_then(|o| o.player_id())
        } else {
            owner.player_id()
        };
        self.or17m().cash_crisis_player = ccp;
        self.g1817_reset_corporation(corp);
        self.ma17m().shareholder_cash = 0;
        self.ma17m().buyer = None;
        if self.ma17().winner.is_none() {
            return Ok(());
        }
        self.r17m().offering.retain(|c| c != corp);
        self.ma17m().winner = None;
        self.ma17m().acquired.push(corp.to_string());
        self.g1817_acq_setup_auction()
    }

    /// The Acquire step's processing.
    pub(crate) fn g1817_acquire_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        match action {
            Action::CorporationBid { corporation_sym, price, .. } => {
                let Ent::Player(p) = *ent else { return err("Acquire: a bid by a non-player") };
                if self.ma17().auctioning.as_deref() != Some(corporation_sym.as_str()) {
                    return err(format!("{corporation_sym} is not up for auction"));
                }
                if price % 10 != 0 {
                    return err(format!("Bid {price} is not a multple of 10"));
                }
                let min = self.g1817_acq_min_bid(corporation_sym);
                if *price < min {
                    return err(format!("Minimum bid is {min} for {corporation_sym}"));
                }
                if (*price - min) % self.fam17().min_bid_increment != 0 {
                    return err(format!("Must increase bid by a multiple of {}", self.fam17().min_bid_increment));
                }
                let max = self.g1817_acq_max_bid(p, corporation_sym);
                if *price > max {
                    return err(format!("Cannot afford bid. Maximum possible bid is {max}"));
                }
                // A Ruby dead end (docs/RUST_PORT_1817_1871_1846.md §11.24,
                // 5): Ruby's Acquire takes a bid from anyone, also from a
                // player who passed or couldn't bid; while two or more
                // bidders remain, its `active_entities` then raises (the
                // highest bidder isn't among them). The printed rules: a
                // player out of the auction bids no more. (After Ruby's own
                // checks, so that their refusals read as Ruby's.)
                if !self.ma17().active_bidders.contains(&p) {
                    return err(format!("Player {p} is out of the auction for {corporation_sym}"));
                }
                self.ma17m().bids.retain(|b| b.0 != p);
                self.ma17m().bids.push((p, *price));
                // those who can't pay the new minimum leave
                let corp = corporation_sym.clone();
                let min = self.g1817_acq_min_bid(&corp);
                let out: Vec<u32> = self
                    .ma17()
                    .active_bidders
                    .iter()
                    .copied()
                    .filter(|&x| x != p && self.g1817_acq_max_bid(x, &corp) < min)
                    .collect();
                for x in out {
                    self.g1817_acq_pass_auction(x)?;
                    if self.ma17().auctioning.is_none() {
                        return Ok(());
                    }
                }
                self.g1817_acq_resolve_bids()
            }
            Action::Assign { target, .. } => {
                if self.ma17().mode.as_deref() != Some("offered") {
                    return err(format!("Can only assign if offering for sale {target}"));
                }
                if self.ma17().offer.as_deref() != Some(target.as_str()) {
                    return err(format!("Can only offer up {}", self.ma17().offer.clone().unwrap_or_default()));
                }
                self.ma17m().offer = None;
                let t = target.clone();
                self.g1817_acq_auction_entity(&t)
            }
            Action::Merge { corporation_sym, .. } => {
                if self.ma17().winner.is_none() {
                    return err("Nothing to acquire");
                }
                let c = corporation_sym.clone();
                self.g1817_process_acquire(&c)
            }
            Action::TakeLoan { .. } => {
                let Ent::Corp(c) = ent else { return err("take_loan by a non-corporation") };
                let c = c.clone();
                self.g1817_take_loan(&c)?;
                if !self.g1817_acq_can_take_loan(&c) {
                    self.g1817_acquire_post_loan()?;
                }
                Ok(())
            }
            Action::PayoffLoan { .. } => {
                let Ent::Corp(c) = ent else { return err("payoff_loan by a non-corporation") };
                let c = c.clone();
                self.g1817_payoff_loan(&c, false)?;
                self.ma17m().unpaid_loans -= 1;
                self.ma17m().passed_take_loans = true;
                if !self.g1817_acq_can_payoff(&c) {
                    self.g1817_acquire_post_loan()?;
                }
                Ok(())
            }
            Action::Pass { .. } => {
                if self.ma17().offer.is_some() {
                    let o = self.ma17m().offer.take().expect("offer");
                    self.r17m().offering.retain(|c| c != &o);
                    return self.g1817_acq_setup_auction();
                }
                if let Some(b) = self.ma17().buyer.clone() {
                    if self.g1817_acq_can_take_loan(&b) {
                        self.ma17m().passed_take_loans = true;
                    } else {
                        self.ma17m().passed_payoff_loans = true;
                    }
                    return self.g1817_acquire_post_loan();
                }
                match *ent {
                    Ent::Player(p) => self.g1817_acq_pass_auction(p),
                    _ => self.g1817_acq_resolve_bids(),
                }
            }
            _ => err(format!("Acquire cannot process {}", action.action_type())),
        }
    }
}
