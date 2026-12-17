//! Trains (mechanisms B): the Depot (`depot_trains`, `other_trains`,
//! `min_depot_train`; the unlimited D's next copy), Game::Base#buy_train /
//! `remove_train` / `rust_trains!` with G1871#rust (a 4+ that never ran
//! goes obsolete instead of rusting), `Phase#buying_train!` (the phases a
//! train opens, the first 5H's / 3+'s / 7's par removals, the first 4+'s
//! `close_companies` with G1871's exchange of the remaining MC / VR / SB for
//! the Shortline's reserved shares), G1871::Step::BuyTrain (on Engine's
//! BuyTrain, Train and EmergencyMoney: the PEIR's one depot train a round,
//! no train from another company after a treasury sale, the president's
//! contribution with the Union Bank's owner lending, the emergency sales by
//! the president — or the Union Bank, then its owner — and by a split
//! company of its treasury first), Engine::Step::DiscardTrain
//! (DISCARDED_TRAINS `:remove`: a discarded train leaves the game), and the
//! bankruptcy's buying power (Game::Base#can_go_bankrupt?, G1871's
//! `total_emr_buying_power`, `liquidity`), as upstream cc975d0c8 has them,
//! and `pdf_emr_treasury_first` (the printed rules' order: the company's
//! whole treasury first, then the president) —
//! docs/RUST_PORT_1817_1871_1846.md §13.
//!
//! The shared `Depot::trains` is Ruby's `@upcoming`; a corporation's trains
//! are on its shared `Corporation`. What the shared `Train` has no field for
//! is in [`TrainsSt`]: obsolete, `ever_operated`, `buyable = false`, the
//! first trains' events fired, and the trains Ruby still lists with an owner
//! that no longer holds them (the PEIR's when it closes: `remove_train`
//! leaves their owner, so `Depot#other_trains` offers them).

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::{EntityId, Train};
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::pool::Bundle;
use super::shares::ub_id;
use super::stock::Pending;
use super::{err, Ent, Step, PEIR};

/// The trains' Ruby state the shared `Train` lacks.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrainsSt {
    /// `obsolete` (a 4+ that never ran when the D came).
    pub obsolete: Vec<String>,
    /// `ever_operated`.
    pub ever_operated: Vec<String>,
    /// `buyable = false` (a closed corporation's trains).
    pub unbuyable: Vec<String>,
    /// Trains whose `owner` is a corporation that no longer lists them (the
    /// PEIR's when it closes): (owner, train).
    pub ghosts: Vec<(String, Train)>,
    /// Trains out of the game with the depot as owner (discarded:
    /// DISCARDED_TRAINS `:remove`), which `rust_trains!` still visits.
    pub removed: Vec<Train>,
    /// The train syms whose first train's events have fired.
    pub events_done: Vec<String>,
}

/// A train's Ruby `sym` (the id's name part).
pub(crate) fn train_sym(id: &str) -> String {
    id.rsplit_once('-').map_or_else(|| id.to_string(), |(s, _)| s.to_string())
}

/// A train's index (the id's number).
pub(crate) fn train_index(id: &str) -> u32 {
    id.rsplit_once('-').and_then(|(_, n)| n.parse().ok()).unwrap_or(0)
}

/// The order of `@depot.trains` (TRAINS' order, then the index: a D's copies
/// are created in order).
fn train_order(id: &str) -> (usize, u32) {
    let sym = train_sym(id);
    (data::trains().iter().position(|t| t.name == sym).unwrap_or(usize::MAX), train_index(id))
}

impl BaseGame {
    pub(crate) fn g1871_train_obsolete(&self, id: &str) -> bool {
        self.g71().trains.obsolete.iter().any(|t| t == id)
    }

    pub(crate) fn g1871_mark_ever_operated(&mut self, id: &str) {
        if !self.g71().trains.ever_operated.iter().any(|t| t == id) {
            self.g71m().trains.ever_operated.push(id.to_string());
        }
    }

    /// `Train#buyable` (not unbuyable, not obsolete).
    fn g1871_train_buyable(&self, id: &str) -> bool {
        !self.g71().trains.unbuyable.iter().any(|t| t == id) && !self.g1871_train_obsolete(id)
    }

    /// `train_limit` (the phase's).
    pub(crate) fn g1871_train_limit(&self) -> u32 {
        self.phase.train_limit as u32
    }

    /// `num_corp_trains` (OBSOLETE_TRAINS_COUNT_FOR_LIMIT false).
    pub(crate) fn g1871_num_corp_trains(&self, corp: &str) -> u32 {
        let ci = self.g1871_ci(corp);
        self.corporations[ci].trains.iter().filter(|t| !self.g1871_train_obsolete(&t.id)).count() as u32
    }

    /// `crowded_corps` (`@corporations` order).
    pub(crate) fn g1871_crowded_corps(&self) -> Vec<String> {
        let limit = self.g1871_train_limit();
        self.g71().corporations.iter().filter(|c| self.g1871_num_corp_trains(c) > limit).cloned().collect()
    }

    // -- the depot -------------------------------------------------------------

    /// Depot#depot_trains: the next train (no 1871 train has `available_on`;
    /// no discard pile).
    pub(crate) fn g1871_depot_trains(&self) -> Vec<Train> {
        self.depot.trains.first().cloned().into_iter().collect()
    }

    pub(crate) fn g1871_min_depot_train(&self) -> Option<Train> {
        self.g1871_depot_trains().into_iter().next()
    }

    pub(crate) fn g1871_min_depot_price(&self) -> i32 {
        self.g1871_min_depot_train().map_or(0, |t| t.price)
    }

    /// Depot#other_trains(corp): every buyable train a corporation other than
    /// `corp` owns (Ruby's `@depot.trains` order; the PEIR's trains after it
    /// closed among them), as (owner, train).
    pub(crate) fn g1871_other_trains(&self, corp: &str) -> Vec<(String, Train)> {
        let mut v: Vec<(String, Train)> = Vec::new();
        for c in &self.g71().corporations {
            if c == corp {
                continue;
            }
            for t in &self.corporations[self.g1871_ci(c)].trains {
                if self.g1871_train_buyable(&t.id) {
                    v.push((c.clone(), t.clone()));
                }
            }
        }
        for (o, t) in &self.g71().trains.ghosts {
            if o != corp && self.g1871_train_buyable(&t.id) {
                v.push((o.clone(), t.clone()));
            }
        }
        v.sort_by_key(|(_, t)| train_order(&t.id));
        v
    }

    /// `must_buy_train?` (G1871: never the PEIR; MUST_BUY_TRAIN `:route`: no
    /// train, a depot train, and the graph's `route_train_purchase`).
    pub(crate) fn g1871_must_buy_train(&self, corp: &str) -> bool {
        if corp == PEIR {
            return false;
        }
        self.corporations[self.g1871_ci(corp)].trains.is_empty()
            && !self.g1871_depot_trains().is_empty()
            && self.g1871_route_train_purchase(corp)
    }

    /// `room?`.
    pub(crate) fn g1871_train_room(&self, corp: &str) -> bool {
        self.g1871_num_corp_trains(corp) < self.g1871_train_limit()
    }

    /// Train#can_buy_train?: room and the cheapest available train's
    /// `min_price` (a depot train's price; another corporation's: $1).
    pub(crate) fn g1871_can_buy_train(&self, corp: &str) -> bool {
        let mut min: Option<i32> = self.g1871_depot_trains().iter().map(|t| t.price).min();
        if !self.g1871_other_trains(corp).is_empty() {
            min = Some(min.map_or(1, |m| m.min(1)));
        }
        let Some(m) = min else { return false };
        self.g1871_train_room(corp) && self.corporations[self.g1871_ci(corp)].cash >= m
    }

    /// G1871#emergency_issuable_bundles(corp): a corporation with no train
    /// that can't pay the cheapest depot train issues its largest bundle of
    /// treasury shares.
    pub(crate) fn g1871_emergency_issuable_bundles(&self, corp: &str) -> Vec<Bundle> {
        let ci = self.g1871_ci(corp);
        if !self.corporations[ci].trains.is_empty() {
            return Vec::new();
        }
        let Some(t) = self.g1871_min_depot_train() else { return Vec::new() };
        if self.corporations[ci].cash >= t.price {
            return Vec::new();
        }
        let bundles = self.g1871_treasury_bundles(corp);
        bundles.into_iter().max_by_key(|b| b.shares.len()).into_iter().collect()
    }

    /// The bundles a corporation may sell of its own treasury: Ruby's
    /// `bundles_for_corporation(corp, corp, shares: corp.shares_of(corp)
    /// .select(&:buyable))`, the bundles `emergency_issuable_bundles` picks
    /// its largest from (and so the one the site's "Emergency Issue" posts).
    /// The Shortline's reserved exchange certificates (`buyable` false, set
    /// aside for MC, VR and SB: PDF 3, "reserved as exchange shares"; Ruby's
    /// `event_close_companies!` hands them out on the 4+) are never among
    /// them: Ruby's engine would take a bundle that names them (G1871's
    /// BuyTrain#can_sell? does not ask), but nothing in Ruby builds one, and
    /// the cumulative bundles over the whole treasury the generator offered
    /// put them first (the lowest `seq`): scrape 264026 @358, A's 10% issue
    /// was the exchange share A_7 alone and its 30% A_7, A_8 and A_2 (with
    /// 40% and 50% besides) where Ruby's, and the record's, is A_2, A_3 and
    /// A_5; likewise 252530 @430, 254771 @280 and 260109 @362.
    pub(crate) fn g1871_treasury_bundles(&self, corp: &str) -> Vec<Bundle> {
        let me = EntityId::corporation(corp);
        let shares: Vec<usize> = self
            .g71()
            .shares
            .shares_of(&me, corp)
            .into_iter()
            .filter(|&i| self.g71().shares.all[i].buyable)
            .collect();
        self.g1871_bundles_from(corp, shares)
    }

    /// `bundles_for_corporation(corp, corp, shares:)` over given certificates
    /// (no president's certificate among a treasury's).
    fn g1871_bundles_from(&self, corp: &str, mut shares: Vec<usize>) -> Vec<Bundle> {
        if !self.g71().corps.get(corp).map_or(false, |c| c.ipoed) || shares.is_empty() {
            return Vec::new();
        }
        let st = self.g71();
        shares.sort_by_key(|&i| (st.shares.all[i].president as i32, st.shares.all[i].percent));
        let mut out = Vec::new();
        let mut acc = Vec::new();
        let mut pct = 0;
        for i in shares {
            acc.push(i);
            pct += st.shares.all[i].percent;
            out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent: pct });
        }
        out
    }

    /// `must_issue_before_ebuy?(corp)`.
    pub(crate) fn g1871_must_issue_before_ebuy(&self, corp: &str) -> bool {
        self.or71().last_share_issued_price.is_none() && !self.g1871_emergency_issuable_bundles(corp).is_empty()
    }

    /// `pdf_emr_treasury_first` (PDF 7.6.4: "If this is not enough cash to
    /// purchase the train, the company must first sell all of its own shares
    /// held in its treasury. This sale may exceed the 30% sell limitation
    /// ... The stock price will move down one space for the sale. If the
    /// company still does not have the necessary cash, responsibility for
    /// funding the train purchase moves to the president"; the cheat sheet:
    /// "EMR: company issues treasury shares, then president must
    /// contribute"): whether the operating corporation's treasury sale is
    /// still due in a forced train buy — Ruby's `must_issue_before_ebuy?` (G1871 sets
    /// MUST_EMERGENCY_ISSUE_BEFORE_EBUY: no issue yet this step, and
    /// `emergency_issuable_bundles`, all its buyable treasury shares when it
    /// has no train and its cash is under the cheapest depot train) where
    /// that issue can be made now. While it is due, the president's (or the
    /// Union Bank's) emergency sales, the president's contribution and the
    /// bankruptcy wait for it. The code's reading (since upstream cc975d0c8)
    /// has the same guard on the sales alone, `must_issue_before_ebuy?`
    /// whether or not the issue can be made (`g1871_ebuy_can_sell`).
    pub(crate) fn g1871_emr_treasury_due(&self, corp: &str) -> bool {
        if !self.g1871_pdf("emr_treasury_first")
            || self.g1871_or_entity().as_deref() != Some(corp)
            || !self.g1871_must_issue_before_ebuy(corp)
        {
            return false;
        }
        let Some(b) = self.g1871_emergency_issuable_bundles(corp).into_iter().next() else { return false };
        // the issue can be made: the corporation-seller checks of
        // `g1871_ebuy_can_sell` (its own shares, operated, sellable, not sold
        // this turn)
        self.g71().corps.get(corp).map_or(false, |c| c.operated)
            && self.g1871_sellable_bundle(&b)
            && !self.or71().corporations_sold.iter().any(|c| c == corp)
            && self.g1871_must_buy_train(corp)
    }

    /// Whether the operating corporation's emergency issue is due and can be
    /// made now: under `pdf_emr_treasury_first` [`Self::g1871_emr_treasury_due`];
    /// under the code's reading `must_issue_before_ebuy?` with one of its
    /// treasury bundles sellable. The generator offers no bankruptcy then.
    pub(crate) fn g1871_issue_due_now(&self, corp: &str) -> bool {
        if self.g1871_pdf("emr_treasury_first") {
            return self.g1871_emr_treasury_due(corp);
        }
        let me = EntityId::corporation(corp);
        self.g1871_or_entity().as_deref() == Some(corp)
            && self.g1871_must_issue_before_ebuy(corp)
            && self.g1871_treasury_bundles(corp).iter().any(|b| self.g1871_ebuy_can_sell(&me, b))
    }

    /// `pdf_emr_treasury_first`: whether `b` is the operating corporation's
    /// emergency treasury sale — exactly the bundle of
    /// `emergency_issuable_bundles` (every buyable treasury share, one sale;
    /// none when it has a train or its cash pays the cheapest depot train).
    /// Ruby takes any bundle of its treasury (the Shortline's reserved
    /// exchange shares too) whenever it must buy a train.
    fn g1871_is_emr_treasury_bundle(&self, b: &Bundle) -> bool {
        if self.g1871_or_entity().as_deref() != Some(b.corp.as_str()) {
            return false;
        }
        let Some(e) = self.g1871_emergency_issuable_bundles(&b.corp).into_iter().next() else { return false };
        let (mut x, mut y) = (b.shares.clone(), e.shares);
        x.sort_unstable();
        y.sort_unstable();
        x == y
    }

    /// G1871 BuyTrain#buyable_trains(corp): the depot's (only its cheapest
    /// when the corporation can't pay it) and the other corporations' (none
    /// with no cash, none after a president's sale: EBUY_FROM_OTHERS
    /// `:never`), but no second depot train for the PEIR in a round and no
    /// train from another company after a treasury sale.
    pub(crate) fn g1871_buyable_trains(&self, corp: &str) -> Vec<(Option<String>, Train)> {
        let cash = self.corporations[self.g1871_ci(corp)].cash;
        let mut depot: Vec<Train> = self.g1871_depot_trains();
        let mut others = self.g1871_other_trains(corp);
        if cash < self.g1871_min_depot_price() {
            depot = self.g1871_min_depot_train().into_iter().collect();
            if self.or71().last_share_sold_price.is_some() {
                others.clear();
            }
        }
        if cash == 0 {
            others.clear();
        }
        let mut out: Vec<(Option<String>, Train)> = Vec::new();
        let peir_bought = corp == PEIR && self.or71().bought_trains.iter().any(|c| c == PEIR);
        for t in depot {
            if !peir_bought {
                out.push((None, t));
            }
        }
        if self.or71().last_share_issued_price.is_none() {
            for (o, t) in others {
                out.push((Some(o), t));
            }
        }
        out
    }

    // -- the step's actions ----------------------------------------------------

    /// G1871 BuyTrain#actions(entity). The corporation's owner (its
    /// president, or the Union Bank) sells; since upstream cc975d0c8 ("[1871]
    /// fixes EMR for Union Bank", 2026-12-15, PR #12685) the Union Bank's
    /// owner sells for a corporation the Union Bank presides only when it must
    /// help (`ub_owner_must_help?`: the Union Bank has nothing left to sell and
    /// its cash and the corporation's are short of the cheapest depot train).
    /// Under `pdf_ub_emr_order` the owner keeps the action and `can_sell?`
    /// orders the sales (the Union Bank's first).
    pub(crate) fn g1871_buy_train_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Some(cur) = self.g1871_or_entity() else { return vec![] };
        let owner = self.g71().corps.get(&cur).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
        let acting = self.g1871_acting_for(&owner);
        let as_holder = match ent {
            Ent::Player(p) => Some(EntityId::player(*p)),
            Ent::UnionBank => Some(ub_id()),
            _ => None,
        };
        if let Some(h) = &as_holder {
            let is_acting = matches!(ent, Ent::Player(p) if Some(*p) == acting);
            let helps = is_acting && (self.g1871_pdf("ub_emr_order") || self.g1871_ub_owner_must_help(&cur));
            if *h == owner || helps {
                return vec!["sell_shares"];
            }
            return vec![];
        }
        let Ent::Corp(c) = ent else { return vec![] };
        if *c != cur {
            return vec![];
        }
        if self.g1871_must_buy_train(c) {
            return vec!["sell_shares", "buy_train"];
        }
        if self.g1871_can_buy_train(c) {
            return vec!["buy_train", "pass"];
        }
        vec![]
    }

    /// G1871 BuyTrain#ub_owner_must_help?(entity) (upstream cc975d0c8), for
    /// the acting player of the operating corporation `cur`: the Union Bank
    /// presides it, has nothing left to sell (`nothing_left_to_sell?`: its
    /// emergency liquidity is its cash), and its cash and the corporation's
    /// are short of `needed_cash` (EBUY_DEPOT_TRAIN_MUST_BE_CHEAPEST: the
    /// cheapest depot train).
    pub(crate) fn g1871_ub_owner_must_help(&self, cur: &str) -> bool {
        let ub = ub_id();
        self.g71().corps.get(cur).map_or(false, |c| c.owner == ub)
            && self.g1871_nothing_left_to_sell(&ub)
            && self.corporations[self.g1871_ci(cur)].cash + self.g71().ub_cash < self.g1871_min_depot_price()
    }

    /// G1871 BuyTrain#nothing_left_to_sell?(entity): `liquidity(entity,
    /// emergency: true) == entity.cash`.
    pub(crate) fn g1871_nothing_left_to_sell(&self, holder: &EntityId) -> bool {
        self.g1871_liquidity(holder, true) == self.g1871_cash_of(holder)
    }

    /// G1871 BuyTrain#process_buy_train.
    pub(crate) fn g1871_buy_train_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(corp) = ent else { return err("BuyTrain: not a corporation") };
        let Action::BuyTrain { train_name, price, .. } = action else { return err("BuyTrain: not a buy") };
        let corp = corp.clone();
        let price = *price;
        // the train (Ruby `train_by_id`): the depot's, another corporation's, a
        // ghost's
        let depot_t = self.depot.trains.iter().find(|t| t.id == *train_name).cloned();
        let other = self.g1871_find_owned_train(train_name);
        let from_depot = depot_t.is_some();
        let (owner_corp, train) = match (depot_t, other) {
            (Some(t), _) => (None, t),
            (None, Some((o, t))) => (Some(o), t),
            (None, None) => return err(format!("Not a buyable train: {train_name}")),
        };
        // check_spend (a corporation's train only): within $1 .. the cash
        if owner_corp.is_some() {
            let cash = self.corporations[self.g1871_ci(&corp)].cash;
            if price < 1 || price > cash {
                if cash == 0 {
                    return err(format!("{corp} may not buy a train from another corporation."));
                }
                return err(format!("{corp} may not spend ${price} on {train_name}; may only spend between $1 and ${cash}."));
            }
        }
        // Train#buy_train_action's checks
        let buyable = self.g1871_buyable_trains(&corp);
        if buyable.is_empty() {
            return err(format!("Not a buyable train: {train_name}"));
        }
        let available = from_depot && self.g1871_depot_trains().iter().any(|t| t.id == train.id)
            || owner_corp.as_ref().map_or(false, |_| self.g1871_other_trains(&corp).iter().any(|(_, t)| t.id == train.id))
            || buyable.iter().any(|(_, t)| t.id == train.id);
        if !available {
            return err(format!("Not a buyable train: {train_name}"));
        }
        // train_variant_helper: a depot train the corporation's own cash can't
        // pay is no variant while it must issue first (`pdf_emr_treasury_first`:
        // while its treasury sale is due and can be made)
        let must_issue = if self.g1871_pdf("emr_treasury_first") {
            self.g1871_emr_treasury_due(&corp)
        } else {
            self.g1871_must_issue_before_ebuy(&corp)
        };
        if owner_corp.is_none() && must_issue && self.corporations[self.g1871_ci(&corp)].cash < train.price {
            return err(format!("Not a buyable train: {train_name}"));
        }
        if owner_corp.as_deref() == Some(corp.as_str()) {
            return err("An entity cannot buy a train from itself");
        }
        let cash = self.corporations[self.g1871_ci(&corp)].cash;
        let remaining = price - cash;
        if remaining > 0 && self.g1871_must_buy_train(&corp) {
            // check_for_cheapest_train (EBUY_FROM_OTHERS :never: any train)
            if let Some(cheap) = self.g1871_min_depot_train() {
                if train_sym(&train.id) != train_sym(&cheap.id) {
                    return err(format!("Cannot purchase {} train: cheaper train available ({})", train.name, cheap.name));
                }
            }
            if price > train.price && owner_corp.is_none() {
                return err("Cannot buy for more than cost");
            }
            let owner = self.g71().corps[&corp].owner.clone();
            let acting = self.g1871_acting_for(&owner).map(EntityId::player);
            // G1871 BuyTrain#buy_train_action: the Union Bank's owner lends
            // when the Union Bank presides and can only pay with its cash
            let borrow_from = match &acting {
                Some(a) if *a != owner && self.g1871_cash_of(&owner) < price && self.g1871_nothing_left_to_sell(&owner) => {
                    Some(a.clone())
                }
                _ => None,
            };
            let to = EntityId::corporation(&corp);
            let pcash = self.g1871_cash_of(&owner);
            match borrow_from {
                Some(b) if pcash < remaining => {
                    // a $0 contribution is skipped (Train#buy_train_action's
                    // `current_cash.positive?` guard, upstream cc975d0c8; before
                    // it Ruby's `spend(0)` refused the buy, a dead end; the
                    // printed rules and `pdf_ub_emr_order` skip it too)
                    if pcash > 0 {
                        self.g1871_spend(&owner, &to, pcash, None)?;
                    }
                    self.g1871_spend(&b, &to, remaining - pcash, None)?;
                }
                _ => self.g1871_spend(&owner, &to, remaining, None)?,
            }
        }
        // Ruby's leniencies (taken as Ruby takes them, noted, never offered):
        // a depot train at a price other than its own (`check_spend` bounds
        // only another corporation's train; the printed rules, 7.6.4: "at its
        // printed price"), and a train of the closed PEIR (`remove_train`
        // keeps its owner, so `Depot#other_trains` still lists it; the
        // printed rules, 7.7: "the trains/cash remaining in the PEIR are lost
        // forever")
        if from_depot && price != train.price {
            self.g1871_record_leniency(format!(
                "{corp} bought the depot's {} for ${price}, not its price ${}",
                train.id, train.price
            ));
        }
        if self.g71().trains.ghosts.iter().any(|(_, t)| t.id == train.id) {
            self.g1871_record_leniency(format!(
                "{corp} bought {}, a train of the closed {} (out of the game)",
                train.id,
                owner_corp.as_deref().unwrap_or("")
            ));
        }
        self.g1871_buy_train_from(&corp, &train.id, price, owner_corp.clone())?;
        if !self.g1871_can_buy_train(&corp) {
            self.g1871_step_pass(i);
        }
        if from_depot {
            self.or71m().bought_trains.push(corp.clone());
            if self.g1871_buyable_trains(&corp).is_empty() {
                self.g1871_step_pass(i);
            }
        }
        Ok(())
    }

    /// A train a corporation (or a ghost owner) has: (owner, train).
    pub(crate) fn g1871_find_owned_train(&self, id: &str) -> Option<(String, Train)> {
        for c in &self.g71().corporations {
            if let Some(t) = self.corporations[self.g1871_ci(c)].trains.iter().find(|t| t.id == id) {
                return Some((c.clone(), t.clone()));
            }
        }
        self.g71().trains.ghosts.iter().find(|(_, t)| t.id == id).cloned()
    }

    /// Game::Base#buy_train(operator, train, price) and
    /// `Phase#buying_train!`: the price to the seller (the depot: the bank),
    /// the train out of its place (the D's next copy when the depot's D is
    /// bought), to the operator; then the phases, the rusting and the
    /// events.
    pub(crate) fn g1871_buy_train_from(&mut self, corp: &str, id: &str, price: i32, from: Option<String>) -> Result<(), GameError> {
        let payee = match &from {
            Some(o) => EntityId::corporation(o),
            None => EntityId::bank(),
        };
        self.g1871_spend(&EntityId::corporation(corp), &payee, price, None)?;
        let mut t = self.g1871_remove_train(id).ok_or_else(|| GameError::new(format!("1871: no train {id}")))?;
        t.owner = EntityId::corporation(corp);
        let ci = self.g1871_ci(corp);
        self.corporations[ci].trains.push(t.clone());
        self.g1871_phase_buying_train(&t);
        Ok(())
    }

    /// Game::Base#remove_train: out of the depot (`delete_from_upcoming`: the
    /// unlimited D leaves its next copy in its place) or its owner's list.
    pub(crate) fn g1871_remove_train(&mut self, id: &str) -> Option<Train> {
        if let Some(k) = self.depot.trains.iter().position(|t| t.id == id) {
            let t = self.depot.trains.remove(k);
            let sym = train_sym(id);
            if data::UNLIMITED_TRAINS.contains(&sym.as_str()) && self.depot.trains.get(k).map_or(true, |n| train_sym(&n.id) != sym) {
                // (`next_clone_index`: over `@depot.trains`, the train just
                // bought among them)
                let next = self.g1871_max_train_index(&sym).max(train_index(id)) + 1;
                let mut c = t.clone();
                c.id = format!("{sym}-{next}");
                c.owner = EntityId::none();
                c.operated = false;
                self.depot.trains.insert(k, c);
            }
            return Some(t);
        }
        for c in self.g71().corporations.clone() {
            let ci = self.g1871_ci(&c);
            if let Some(k) = self.corporations[ci].trains.iter().position(|t| t.id == id) {
                return Some(self.corporations[ci].trains.remove(k));
            }
        }
        if let Some(k) = self.g71().trains.ghosts.iter().position(|(_, t)| t.id == id) {
            return Some(self.g71m().trains.ghosts.remove(k).1);
        }
        None
    }

    /// The highest index of the trains of a sym anywhere (`next_clone_index`).
    fn g1871_max_train_index(&self, sym: &str) -> u32 {
        let mut m = 0;
        let mut see = |id: &str| {
            if train_sym(id) == sym {
                m = m.max(train_index(id));
            }
        };
        for t in &self.depot.trains {
            see(&t.id);
        }
        for c in &self.corporations {
            for t in &c.trains {
                see(&t.id);
            }
        }
        for (_, t) in &self.g71().trains.ghosts {
            see(&t.id);
        }
        for t in &self.g71().trains.removed {
            see(&t.id);
        }
        m
    }

    /// `Phase#buying_train!(entity, train, source)`: the next phases while
    /// they are `on` the train's sym, `rust_trains!`, the train's events
    /// (only a type's first train carries them, once).
    pub(crate) fn g1871_phase_buying_train(&mut self, t: &Train) {
        let sym = train_sym(&t.id);
        let phases = data::phases();
        loop {
            let next = self.g71().phase_index + 1;
            let Some(p) = phases.get(next) else { break };
            if p.on != Some(sym.as_str()) {
                break;
            }
            self.g71m().phase_index = next;
            self.phase.name = p.name.to_string();
            self.phase.operating_rounds = p.operating_rounds;
            self.phase.train_limit = p.train_limit;
            self.phase.tiles = p.tiles.iter().map(|s| s.to_string()).collect();
        }
        self.g1871_rust_trains(&sym);
        if train_index(&t.id) == 0 && !self.g71().trains.events_done.contains(&sym) {
            self.g71m().trains.events_done.push(sym.clone());
            let events = data::trains().iter().find(|d| d.name == sym).map(|d| d.events.to_vec()).unwrap_or_default();
            for e in events {
                self.g1871_train_event(e);
            }
        }
    }

    /// A train event: `remove_smv_80` / `_74` / `_65` (the par cells [3, 1],
    /// [4, 1], [5, 1] removed), `close_companies`.
    fn g1871_train_event(&mut self, e: &str) {
        let at = match e {
            "remove_smv_80" => Some((3usize, 1usize)),
            "remove_smv_74" => Some((4, 1)),
            "remove_smv_65" => Some((5, 1)),
            _ => None,
        };
        if let Some(at) = at {
            self.g71m().market.remove_par(at);
            return;
        }
        if e == "close_companies" {
            self.g1871_event_close_companies();
        }
    }

    /// G1871#event_close_companies!: each open MC, VR and SB is exchanged
    /// for the Shortline's first reserved share (to its owner, free; the
    /// share made buyable) and closes; then Game::Base's: every company
    /// closes but those with a `close` ability `on_phase: never` (the Union
    /// Bank, the P companies).
    pub(crate) fn g1871_event_close_companies(&mut self) {
        let sl = self.g1871_shortline();
        for co in ["MC", "VR", "SB"] {
            let Some(i) = self.g1871_co_idx(co) else { continue };
            if self.companies[i].closed {
                continue;
            }
            let owner = self.companies[i].owner.clone();
            let me = EntityId::corporation(&sl);
            let first = self.g71().shares.shares_of(&me, &sl).into_iter().find(|&k| !self.g71().shares.all[k].buyable);
            if let Some(k) = first {
                let pct = self.g71().shares.all[k].percent;
                let b = Bundle { corp: sl.clone(), shares: vec![k], percent: pct };
                if !owner.is_none() {
                    let _ = self.g1871_pool_buy(&owner, &b, true, None, true);
                }
                self.g71m().shares.all[k].buyable = true;
            }
            self.g1871_close_company(co);
        }
        let comps = self.g71().companies.clone();
        for co in comps {
            let Some(i) = self.g1871_co_idx(&co) else { continue };
            if self.companies[i].closed {
                continue;
            }
            if co == super::UB_COMPANY || self.g71().peir_companies.contains(&co) {
                continue;
            }
            self.g1871_close_company(&co);
        }
    }

    /// Game::Base#rust_trains!(train): every train whose `rusts_on` is the
    /// bought train's sym rusts (G1871#rust: a 4+ that never ran goes
    /// obsolete instead).
    fn g1871_rust_trains(&mut self, sym: &str) {
        let rusts = |id: &str| -> bool {
            let s = train_sym(id);
            data::trains().iter().find(|d| d.name == s).and_then(|d| d.rusts_on) == Some(sym)
        };
        let mut ids: Vec<String> = Vec::new();
        for c in &self.corporations {
            for t in &c.trains {
                if rusts(&t.id) {
                    ids.push(t.id.clone());
                }
            }
        }
        for (_, t) in &self.g71().trains.ghosts {
            if rusts(&t.id) {
                ids.push(t.id.clone());
            }
        }
        for t in &self.g71().trains.removed {
            if rusts(&t.id) {
                ids.push(t.id.clone());
            }
        }
        for t in &self.depot.trains {
            if rusts(&t.id) {
                ids.push(t.id.clone());
            }
        }
        for id in ids {
            self.g1871_rust(&id);
        }
    }

    /// G1871#rust(train): a 4+ that never ran goes obsolete; any other train
    /// rusts (out of its owner's list, no owner).
    pub(crate) fn g1871_rust(&mut self, id: &str) {
        if train_sym(id) == "4+" && !self.g71().trains.ever_operated.iter().any(|t| t == id) {
            if !self.g1871_train_obsolete(id) {
                self.g71m().trains.obsolete.push(id.to_string());
            }
            return;
        }
        if let Some(k) = self.g71().trains.removed.iter().position(|t| t.id == id) {
            self.g71m().trains.removed.remove(k);
            return;
        }
        let _ = self.g1871_remove_train(id);
        self.g71m().trains.obsolete.retain(|t| t != id);
    }

    /// Dividend#rust_obsolete_trains!(corp).
    pub(crate) fn g1871_rust_obsolete_trains(&mut self, corp: &str) {
        let ids: Vec<String> = self.corporations[self.g1871_ci(corp)]
            .trains
            .iter()
            .filter(|t| self.g1871_train_obsolete(&t.id))
            .map(|t| t.id.clone())
            .collect();
        for id in ids {
            self.g1871_rust(&id);
        }
    }

    /// DiscardTrain#process_discard_train: `Depot#reclaim_train` (DISCARDED_TRAINS
    /// `:remove`: out of the game, the depot its owner).
    pub(crate) fn g1871_discard_process(&mut self, ent: &Ent, train: &str) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("DiscardTrain: not a corporation") };
        let ci = self.g1871_ci(c);
        let Some(k) = self.corporations[ci].trains.iter().position(|t| t.id == train) else {
            // (Ruby would take any train in the game from its owner)
            return err(format!("1871: {train} is not {c}'s train"));
        };
        let mut t = self.corporations[ci].trains.remove(k);
        t.owner = EntityId::none();
        self.g71m().trains.removed.push(t);
        Ok(())
    }

    /// A closing PEIR's trains (`remove_train`: out of its list, its owner
    /// kept).
    pub(crate) fn g1871_ghost_trains_of(&mut self, corp: &str) {
        let ci = self.g1871_ci(corp);
        let ts = std::mem::take(&mut self.corporations[ci].trains);
        for t in ts {
            self.g71m().trains.ghosts.push((corp.to_string(), t));
        }
    }

    // -- the emergency money --------------------------------------------------

    /// G1871 BuyTrain#can_sell?(entity, bundle): the seller's own bundle,
    /// its corporation operated, `sellable_bundle?` (`can_dump?`, the pool's
    /// limit, no presidency swap of the operating corporation), one block a
    /// corporation, no one but the operating corporation while its emergency
    /// issue is due (`must_issue_before_ebuy?`, upstream cc975d0c8), a
    /// treasury's any; a player's at most 30% and only what the train needs
    /// (`selling_minimum_shares?`).
    pub(crate) fn g1871_ebuy_can_sell(&self, seller: &EntityId, b: &Bundle) -> bool {
        if b.shares.is_empty() || self.g1871_bundle_owner(b) != *seller {
            return false;
        }
        if !self.g71().corps.get(&b.corp).map_or(false, |c| c.operated) {
            return false;
        }
        if !self.g1871_sellable_bundle(b) {
            return false;
        }
        let emr_first = self.g1871_pdf("emr_treasury_first");
        if emr_first && *seller == EntityId::corporation(&b.corp) && !self.g1871_is_emr_treasury_bundle(b) {
            // (`pdf_emr_treasury_first`: the company's own sale is all of
            // its treasury shares at once, and only to fund the train)
            return false;
        }
        let ub_order = self.g1871_pdf("ub_emr_order");
        let sold = if ub_order && *seller == ub_id() { &self.or71().ub_corporations_sold } else { &self.or71().corporations_sold };
        if sold.contains(&b.corp) && !self.g1871_treasury_sale_relief(seller, b) {
            return false;
        }
        if !emr_first {
            // the code (upstream cc975d0c8, the base Train#can_sell?'s guard
            // restored): no one but the operating corporation sells while its
            // emergency issue is due (`must_issue_before_ebuy?`), the president,
            // the Union Bank and its owner alike
            if let Some(cur) = self.g1871_or_entity() {
                if *seller != EntityId::corporation(&cur) && self.g1871_must_issue_before_ebuy(&cur) {
                    return false;
                }
            }
        }
        if *seller == EntityId::corporation(&b.corp) {
            return true;
        }
        if emr_first && self.g1871_or_entity().map_or(false, |cur| self.g1871_emr_treasury_due(&cur)) {
            // (`pdf_emr_treasury_first`: the president — or the Union Bank —
            // sells only after the company's treasury: the base
            // Train#can_sell?'s guard, which G1871's override drops)
            return false;
        }
        if b.percent > data::TURN_SELL_LIMIT {
            return false;
        }
        if ub_order && self.g1871_ub_presides_current() && *seller != ub_id() {
            // the Union Bank sells all it may first
            let ub = ub_id();
            for c in self.g1871_holder_corps_sorted(&ub) {
                if self.g1871_bundles_for_corporation(&ub, &c).iter().any(|x| self.g1871_ebuy_can_sell(&ub, x)) {
                    return false;
                }
            }
        }
        self.g1871_selling_minimum_shares(b)
    }

    /// Whether the Union Bank presides the operating corporation.
    pub(crate) fn g1871_ub_presides_current(&self) -> bool {
        self.g1871_or_entity().and_then(|c| self.g71().corps.get(&c).map(|x| x.owner == ub_id())).unwrap_or(false)
    }

    /// EmergencyMoney#sellable_bundle?.
    fn g1871_sellable_bundle(&self, b: &Bundle) -> bool {
        let seller = self.g1871_bundle_owner(b);
        if !self.g1871_can_dump(&seller, b) || !self.g1871_fit_in_bank(b) {
            return false;
        }
        let owner = self.g71().corps.get(&b.corp).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
        if owner != seller {
            return true;
        }
        if self.g1871_or_entity().as_deref() != Some(b.corp.as_str()) {
            return true;
        }
        // causes_president_swap? (player_share_holders(corporate: true))
        let me = EntityId::corporation(&b.corp);
        let holders = self.g71().shares.holders.get(&b.corp).cloned().unwrap_or_default();
        let mine = holders.iter().find(|(o, _)| *o == seller).map_or(0, |(_, p)| *p);
        let next = holders
            .iter()
            .filter(|(o, _)| *o != seller && (o.is_player() || (o.is_corporation() && *o != me)))
            .map(|(_, p)| *p)
            .max()
            .unwrap_or(0);
        mine - b.percent >= next
    }

    /// EmergencyMoney#selling_minimum_shares?: the next smaller bundle would
    /// not raise what the train needs (`needed_cash`: the cheapest depot
    /// train; `available_cash`: the seller's and the corporation's).
    fn g1871_selling_minimum_shares(&self, b: &Bundle) -> bool {
        let Some(cur) = self.g1871_or_entity() else { return false };
        let seller = self.g1871_bundle_owner(b);
        let ccash = self.corporations[self.g1871_ci(&cur)].cash;
        let mut available = if seller == EntityId::corporation(&cur) { ccash } else { self.g1871_cash_of(&seller) + ccash };
        if self.g1871_pdf("ub_emr_order") && seller.player_id().is_some() && self.g1871_ub_presides_current() {
            // (the owner needs only what the Union Bank's cash leaves)
            available += self.g71().ub_cash;
        }
        let additional = self.g1871_min_depot_price() - available;
        let min_share = b.shares.iter().map(|&i| self.g1871_share_price_of(i)).min().unwrap_or(0);
        self.g1871_bundle_price(b) - min_share < additional
    }

    /// Ruby `Share#price` (`(price_per_share * num_shares(ceil: false)).ceil`).
    fn g1871_share_price_of(&self, i: usize) -> i32 {
        let s = &self.g71().shares.all[i];
        let sp = self.g1871_share_percent(&s.corp);
        if sp == 0 {
            return 0;
        }
        (self.g1871_price_per_share(i) as f64 * (s.percent as f64 / sp as f64)).ceil() as i32
    }

    /// Game::Base#sellable_bundles(holder, corp): the bundles the memoized
    /// active step's `can_sell?` allows (BuyTrain's; the stock round's).
    pub(crate) fn g1871_sellable_bundles(&self, holder: &EntityId, corp: &str) -> Vec<Bundle> {
        let Some(ai) = self.g1871_active_step() else { return Vec::new() };
        let bundles = self.g1871_bundles_for_corporation(holder, corp);
        match self.r71().steps[ai] {
            Step::BuyTrain => bundles.into_iter().filter(|b| self.g1871_ebuy_can_sell(holder, b)).collect(),
            Step::BuySellParSplitShares => bundles.into_iter().filter(|b| self.g1871_can_sell(holder, b)).collect(),
            _ => Vec::new(),
        }
    }

    /// Game::Base#liquidity(holder, emergency:) (SELL_AFTER :operate:
    /// `sellable_turn?` is true): the cash, and with `emergency` each
    /// corporation's largest sellable bundle (`value_for_sellable`); without,
    /// G1871#value_for_dumpable of each operated corporation.
    pub(crate) fn g1871_liquidity(&self, holder: &EntityId, emergency: bool) -> i32 {
        let mut v = self.g1871_cash_of(holder);
        let mut corps: Vec<String> = Vec::new();
        for s in self.g71().shares.owned_by(holder) {
            if !corps.contains(&s.corp) {
                corps.push(s.corp.clone());
            }
        }
        for c in corps {
            if emergency {
                v += self.g1871_sellable_bundles(holder, &c).iter().map(|b| self.g1871_bundle_price(b)).max().unwrap_or(0);
            } else {
                if !self.g71().corps.get(&c).map_or(false, |x| x.operated) {
                    continue;
                }
                v += self
                    .g1871_bundles_for_corporation(holder, &c)
                    .into_iter()
                    .filter(|b| b.percent <= data::TURN_SELL_LIMIT && self.g1871_can_dump(holder, b) && self.g1871_fit_in_bank(b))
                    .map(|b| self.g1871_bundle_price(&b))
                    .max()
                    .unwrap_or(0);
            }
        }
        v
    }

    /// `emergency_issuable_cash`.
    pub(crate) fn g1871_emergency_issuable_cash(&self, corp: &str) -> i32 {
        self.g1871_emergency_issuable_bundles(corp).iter().map(|b| self.g1871_bundle_price(b)).max().unwrap_or(0)
    }

    /// Game::Base#total_emr_buying_power(holder, corp): the holder's emergency
    /// liquidity, the corporation's cash and its emergency issue.
    fn g1871_base_emr_buying_power(&self, holder: &EntityId, corp: &str) -> i32 {
        self.g1871_liquidity(holder, true) + self.corporations[self.g1871_ci(corp)].cash + self.g1871_emergency_issuable_cash(corp)
    }

    /// G1871#total_emr_buying_power(holder, corp) (upstream cc975d0c8): for a
    /// corporation the Union Bank presides, Game::Base's for the Union Bank
    /// (its liquidity, the corporation's cash and emergency issue) plus its
    /// owner's emergency liquidity, each party's money once, whoever asks;
    /// else Game::Base's.
    pub(crate) fn g1871_total_emr_buying_power(&self, holder: &EntityId, corp: &str) -> i32 {
        let ub_presides = self.g71().corps.get(corp).map_or(false, |c| c.owner == ub_id());
        match self.g1871_ub_owner() {
            Some(o) if ub_presides => {
                self.g1871_base_emr_buying_power(&ub_id(), corp) + self.g1871_liquidity(&EntityId::player(o), true)
            }
            _ => self.g1871_base_emr_buying_power(holder, corp),
        }
    }

    /// Game::Base#can_go_bankrupt?(player, corp) (G1871's own override, which
    /// counted the corporation's money twice for a corporation the Union Bank
    /// presides, upstream #8831, is gone since cc975d0c8): the buying power
    /// under the cheapest depot train. For a corporation the Union Bank
    /// presides it counts the Union Bank's, the corporation's and the owner's
    /// money once each, the printed rules' test (the UB card) and
    /// `pdf_ub_emr_order`'s.
    pub(crate) fn g1871_can_go_bankrupt(&self, pid: u32, corp: &str) -> bool {
        self.g1871_total_emr_buying_power(&EntityId::player(pid), corp) < self.g1871_min_depot_price()
    }

    /// Whether Ruby takes no move here (the generator's moves under Ruby's
    /// whole set, `policy="rules"`, on a clone where no printed-rules way out
    /// applies), a bankruptcy aside when `bankrupt_aside`. Never on that
    /// clone itself.
    pub(crate) fn g1871_ruby_stuck(&self, bankrupt_aside: bool) -> bool {
        if self.g71().no_relief {
            return false;
        }
        let mut g = self.clone_for_search_without_log();
        g.g71m().no_relief = true;
        g.g1871_legal_moves_with(crate::title::CrossPlayerPolicy::RULES)
            .iter()
            .all(|m| bankrupt_aside && matches!(m.action, Action::Bankrupt { .. }))
    }

    /// Ruby's dead end at a forced train buy of a corporation a player (or
    /// the Union Bank) presides, the treasury form: the corporation's own
    /// treasury sale is refused only because it is in the turn's shared
    /// `corporations_sold` (its president sold its shares first, which Ruby
    /// allows), while Ruby's money test (`total_emr_buying_power`'s
    /// `emergency_issuable_cash`) counts that sale, so Ruby refuses the
    /// bankruptcy too and has no move at all. The printed rules (7.6.4: "the
    /// company must first sell all of its own shares held in its treasury",
    /// no once-a-turn limit) take the sale: allowed there, and only there
    /// (noted in `ruby_dead_ends` when made).
    pub(crate) fn g1871_treasury_sale_relief(&self, seller: &EntityId, b: &Bundle) -> bool {
        *seller == EntityId::corporation(&b.corp)
            && self.g1871_or_entity().as_deref() == Some(b.corp.as_str())
            && !self.g71().no_relief
            && self.g1871_must_buy_train(&b.corp)
            && self.g1871_ruby_stuck(false)
    }

    /// The printed rules' money test at Ruby's dead end (8.1: bankrupt when
    /// the president "fails to raise enough money"): what can be raised now
    /// — the corporation's cash and its largest treasury bundle it may sell,
    /// the acting player's cash and sellable shares, and the Union Bank's
    /// when it presides — under the cheapest depot train. Ruby's
    /// (`can_go_bankrupt?`) counts the emergency issue even where `can_sell?`
    /// refuses it. Used only where Ruby takes no move.
    pub(crate) fn g1871_bankrupt_raisable(&self, pid: u32, corp: &str) -> bool {
        let me = EntityId::corporation(corp);
        // (the treasury bundles the generator offers: its buyable shares)
        let treasury = self
            .g1871_treasury_bundles(corp)
            .into_iter()
            .filter(|b| self.g1871_ebuy_can_sell(&me, b))
            .map(|b| self.g1871_bundle_price(&b))
            .max()
            .unwrap_or(0);
        let owner = self.g71().corps.get(corp).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
        let ub = if owner == ub_id() { self.g1871_liquidity(&ub_id(), true) } else { 0 };
        self.g1871_acting_for(&owner) == Some(pid)
            && self.g1871_must_buy_train(corp)
            && self.corporations[self.g1871_ci(corp)].cash + treasury + self.g1871_liquidity(&EntityId::player(pid), true) + ub
                < self.g1871_min_depot_price()
    }

    /// BuyTrain#process_sell_shares (G1871's, Train's, EmergencyMoney's): the
    /// bundle `can_sell?`, sold with the price's move, the order
    /// recalculated; a player's sale sets `@last_share_sold_price` and
    /// marks the corporation sold; a sale of the operating corporation's
    /// shares sets `@last_share_issued_price`.
    pub(crate) fn g1871_ebuy_sell_process(
        &mut self,
        ent: &Ent,
        corp: &str,
        idx: &[usize],
        pending: &Pending,
    ) -> Result<(), GameError> {
        let seller = match ent {
            Ent::Player(p) => EntityId::player(*p),
            Ent::UnionBank => ub_id(),
            Ent::Corp(c) => EntityId::corporation(c),
            Ent::Company(_) => return err("1871: a company sells no shares"),
        };
        let b = self.g1871_action_bundle(corp, idx, pending.percent)?;
        let cur = self.g1871_or_entity().unwrap_or_default();
        let is_current = matches!(ent, Ent::Corp(c) if *c == cur);
        let pps = b.shares.first().map_or(0, |&i| self.g1871_price_per_share(i));
        if !is_current {
            self.or71m().last_share_sold_price = Some(pps);
        }
        if !self.g1871_ebuy_can_sell(&seller, &b) {
            return err(format!("Cannot sell shares of {}", b.corp));
        }
        if seller == EntityId::corporation(&b.corp) && self.or71().corporations_sold.contains(&b.corp) {
            let n = b.shares.len();
            self.g71m().ruby_dead_ends.push(format!(
                "{}: its treasury sells {n} share(s) after its president's sale (Ruby's money test counts them, its \
                 can_sell? refuses them: no move), by the printed rules' 7.6.4",
                b.corp
            ));
        }
        self.g1871_sell_and_change_price(&b)?;
        self.g1871_or_recalculate_order();
        if !is_current {
            if self.g1871_pdf("ub_emr_order") && seller == ub_id() {
                self.or71m().ub_corporations_sold.push(b.corp.clone());
            } else {
                self.or71m().corporations_sold.push(b.corp.clone());
            }
        }
        if b.corp == cur {
            self.or71m().last_share_issued_price = Some(pps);
        }
        Ok(())
    }
}
