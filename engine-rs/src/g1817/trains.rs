//! Trains: `G1817::Step::BuyTrain` (on Engine's BuyTrain and Train),
//! `Engine::Step::DiscardTrain`, the Depot (`depot_trains`, `other_trains`,
//! the unlimited 8-train's copies), `Phase#buying_train!` (phase changes,
//! `rust_trains!`, the 8-train's `signal_end_game`) and G1817's `rust`
//! (the Scrapper) and `remove_train` (the Inventor) —
//! docs/RUST_PORT_1817_1871_1846.md §1.2 mechanism 7.
//!
//! The shared `Depot` holds Ruby's `@upcoming` (`trains`, in order) and
//! `@discarded`; a train's `obsolete` flag (the 2+ on the first 4) is kept
//! in `G1817State::obsolete_trains`. No train is ever forced on a
//! corporation (MUST_BUY_TRAIN :never) and no loan is taken for one: a
//! corporation pays from its cash, its loans taken beforehand.

use crate::actions::{Action, GameError};
use crate::entities::{EntityId, Train};
use crate::game::BaseGame;

use super::{err, Ent};

impl BaseGame {
    pub(crate) fn g1817_train_obsolete(&self, id: &str) -> bool {
        self.g17().obsolete_trains.iter().any(|t| t == id)
    }

    /// `Phase#train_limit`.
    pub(crate) fn g1817_train_limit(&self) -> u32 {
        (self.fam17().phases)()
            .into_iter()
            .find(|p| p.name == self.phase.name)
            .map_or(self.phase.train_limit as u32, |p| p.train_limit as u32)
    }

    /// `num_corp_trains` (OBSOLETE_TRAINS_COUNT_FOR_LIMIT: every train).
    pub(crate) fn g1817_num_corp_trains(&self, corp: &str) -> u32 {
        self.corporations[self.g1817_ci(corp)].trains.len() as u32
    }

    /// `crowded_corps` (@corporations order).
    pub(crate) fn g1817_crowded_corps(&self) -> Vec<String> {
        let limit = self.g1817_train_limit();
        self.corporations.iter().filter(|c| c.trains.len() as u32 > limit).map(|c| c.sym.clone()).collect()
    }

    // -- the depot -----------------------------------------------------------

    /// Depot#depot_trains: the next train (1817 has no `available_on`) and
    /// the discards, one per name.
    pub(crate) fn g1817_depot_trains(&self) -> Vec<Train> {
        let mut out: Vec<Train> = Vec::new();
        if let Some(t) = self.depot.trains.first() {
            out.push(t.clone());
        }
        let mut names: Vec<&str> = Vec::new();
        for t in &self.depot.discarded {
            if !names.contains(&t.name.as_str()) {
                names.push(&t.name);
                out.push(t.clone());
            }
        }
        out
    }

    /// Depot#min_depot_price (no variants in 1817).
    pub(crate) fn g1817_min_depot_price(&self) -> i32 {
        self.g1817_depot_trains().iter().map(|t| t.price).min().unwrap_or(0)
    }

    /// Depot#min_depot_train (`min_by(&:price)`: the first cheapest).
    fn g1817_min_depot_train(&self) -> Option<Train> {
        let mut best: Option<Train> = None;
        for t in self.g1817_depot_trains() {
            if best.as_ref().map_or(true, |b| t.price < b.price) {
                best = Some(t);
            }
        }
        best
    }

    /// Every train Ruby's `@depot.trains` holds that is in play, in creation
    /// order (`trains.each` of `rust_trains!` and `other_trains`).
    fn g1817_all_trains(&self) -> Vec<(Option<String>, Train)> {
        let mut v: Vec<(Option<String>, Train)> = Vec::new();
        for t in &self.depot.trains {
            v.push((None, t.clone()));
        }
        for t in &self.depot.discarded {
            v.push((None, t.clone()));
        }
        for c in &self.corporations {
            for t in &c.trains {
                v.push((Some(c.sym.clone()), t.clone()));
            }
        }
        for t in &self.g17().ghost_trains {
            v.push((t.owner.corp_sym().map(str::to_string), t.clone()));
        }
        for t in &self.g17().exported_trains {
            v.push((None, t.clone()));
        }
        v.sort_by_key(|(_, t)| self.g1817_train_order(t));
        v
    }

    /// A train's place in Ruby's `@depot.trains` (TRAINS order, then index).
    fn g1817_train_order(&self, t: &Train) -> (usize, u32) {
        let defs = (self.fam17().trains)();
        let ti = defs.iter().position(|d| d.name == t.name).unwrap_or(usize::MAX);
        let idx = t.id.rsplit_once('-').and_then(|(_, i)| i.parse().ok()).unwrap_or(0);
        (ti, idx)
    }

    /// Depot#other_trains(corporation): the buyable (not obsolete) trains of
    /// the other corporations.
    pub(crate) fn g1817_other_trains(&self, corp: &str) -> Vec<(String, Train)> {
        self.g1817_all_trains()
            .into_iter()
            .filter_map(|(o, t)| {
                let o = o?;
                (o != corp && !self.g1817_train_obsolete(&t.id)).then_some((o, t))
            })
            .collect()
    }

    /// Engine::Step::Train#buyable_trains, G1817's: the depot's (only the
    /// cheapest when the corporation's cash is below it) and the other
    /// corporations' (not one in liquidation).
    pub(crate) fn g1817_buyable_trains(&self, corp: &str) -> Vec<(Option<String>, Train)> {
        let mut depot: Vec<Train> = self.g1817_depot_trains();
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        if cash < self.g1817_min_depot_price() {
            depot = self.g1817_min_depot_train().into_iter().collect();
        }
        let mut out: Vec<(Option<String>, Train)> = depot.into_iter().map(|t| (None, t)).collect();
        for (o, t) in self.g1817_other_trains(corp) {
            // (a liquidated corporation's old object sits in the liquidation cell)
            if o.ends_with("@old") || self.g1817_cell(&o).map_or(false, |c| c.liquidation()) {
                continue;
            }
            out.push((Some(o), t));
        }
        out
    }

    /// G1817#buying_power: cash + the loans it may still take.
    pub(crate) fn g1817_buying_power(&self, corp: &str) -> i32 {
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        let held = self.g17().corps.get(corp).map_or(0, |c| c.loans.len()) as i32;
        let avail = (self.g1817_maximum_loans(corp) as i32 - held).min(self.g17().loans.len() as i32).max(0);
        cash + avail * self.fam17().loan_value
    }

    /// Engine::Step::Train#can_buy_train? (`room?` and the cheapest of
    /// `Depot#available`: another corporation's train costs at least 1).
    pub(crate) fn g1817_can_buy_train(&self, corp: &str) -> bool {
        if self.g1817_num_corp_trains(corp) >= self.g1817_train_limit() {
            return false;
        }
        let mut min: Option<i32> = self.g1817_depot_trains().iter().map(|t| t.price).min();
        if !self.g1817_other_trains(corp).is_empty() {
            min = Some(min.map_or(1, |m| m.min(1)));
        }
        min.map_or(false, |m| self.g1817_buying_power(corp) >= m)
    }

    // -- BuyTrain ------------------------------------------------------------

    pub(crate) fn g1817_buy_train_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Some(op) = self.g1817_or_entity() else { return vec![] };
        match ent {
            // `return ['sell_shares'] if entity == current_entity&.owner`
            // (EBUY_CAN_SELL_SHARES)
            Ent::Player(p) if self.g1817_corp_owner(&op) == EntityId::player(*p) => vec!["sell_shares"],
            Ent::Corp(c) if *c == op && self.g1817_can_buy_train(c) => vec!["buy_train", "pass"],
            _ => vec![],
        }
    }

    pub(crate) fn g1817_buy_train_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        match (ent, action) {
            (Ent::Corp(c), Action::BuyTrain { train_name, price, .. }) => {
                let c = c.clone();
                self.g1817_process_buy_train(i, &c, train_name, *price)
            }
            (Ent::Corp(_), Action::Pass { .. }) => {
                self.g1817_buy_train_pass(i);
                Ok(())
            }
            (Ent::Player(p), Action::SellShares { corporation_sym, share_indices, percent, .. }) => {
                let p = *p;
                self.g1817_ebuy_sell_shares(p, corporation_sym, share_indices, *percent as i32)
            }
            _ => err(format!("BuyTrain cannot process {}", action.action_type())),
        }
    }

    /// BuyTrain#pass!.
    pub(crate) fn g1817_buy_train_pass(&mut self, i: usize) {
        self.or17m().last_share_sold_price = None;
        self.r17m().passed[i] = true;
    }

    /// Where a train is (None: the depot, upcoming or discarded).
    fn g1817_find_train(&self, id: &str) -> Option<(Option<String>, Train)> {
        if let Some(t) = self.depot.trains.iter().chain(self.depot.discarded.iter()).find(|t| t.id == id) {
            return Some((None, t.clone()));
        }
        for c in &self.corporations {
            if let Some(t) = c.trains.iter().find(|t| t.id == id) {
                return Some((Some(c.sym.clone()), t.clone()));
            }
        }
        if let Some(t) = self.g17().ghost_trains.iter().find(|t| t.id == id) {
            return Some((t.owner.corp_sym().map(str::to_string), t.clone()));
        }
        None
    }

    /// BuyTrain#process_buy_train: `check_spend`, `buy_train_action`, the
    /// step passes once nothing more can be bought.
    fn g1817_process_buy_train(&mut self, i: usize, corp: &str, train_id: &str, price: i32) -> Result<(), GameError> {
        let Some((owner, train)) = self.g1817_find_train(train_id) else {
            return err(format!("Not a buyable train: {train_id}"));
        };
        // check_spend (spend_minmax; EBUY_FROM_OTHERS :value)
        let bp = self.g1817_buying_power(corp);
        let (min, max) = if bp < train.price {
            let pres = self.g1817_corp_player(corp).map_or(0, |p| self.g1817_player_cash(p));
            (1, train.price.min(bp + pres))
        } else {
            (1, bp)
        };
        if !(min..=max).contains(&price) && owner.is_some() {
            return err(format!(
                "{corp} may not spend {price} on {}'s {} train; may only spend between {min} and {max}.",
                owner.as_deref().unwrap_or(""),
                train.name
            ));
        }
        // buy_train_action: Depot#available (every depot train and the
        // other corporations' trains — those of a liquidating corporation
        // too) or buyable_trains
        let available = match &owner {
            None => self.g1817_depot_trains().iter().any(|t| t.id == train.id),
            Some(o) => o != corp && self.g1817_other_trains(corp).iter().any(|(_, t)| t.id == train.id),
        };
        if !available {
            return err(format!("Not a buyable train: {train_id}"));
        }
        if owner.as_deref() == Some(corp) {
            return err("An entity cannot buy a train from itself");
        }
        // Game#buy_train: the operator pays the owner (the bank for the
        // depot), `check_cash`
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        if price > cash {
            return err(format!("{corp} has {cash} and cannot spend {price}"));
        }
        match owner.as_deref() {
            // a liquidated corporation's old object is paid: the cash leaves play
            Some(o) if o.ends_with("@old") => {
                let ci = self.g1817_ci(corp);
                self.corporations[ci].cash -= price;
            }
            Some(o) => self.g1817_spend(&EntityId::corporation(corp), price, &EntityId::corporation(o)),
            None => self.g1817_spend(&EntityId::corporation(corp), price, &EntityId::bank()),
        }
        self.g1817_remove_train(&train);
        let mut t = train.clone();
        t.owner = EntityId::corporation(corp);
        let ci = self.g1817_ci(corp);
        self.corporations[ci].trains.push(t);
        self.g1817_phase_buying_train(&train);
        if !self.g1817_can_buy_train(corp) {
            self.g1817_buy_train_pass(i);
        }
        Ok(())
    }

    /// The president's emergency sale during BuyTrain (Engine::Step::Train /
    /// EmergencyMoney#process_sell_shares: only the minimum the corporation
    /// and its president lack for the cheapest depot train).
    fn g1817_ebuy_sell_shares(&mut self, pid: u32, corp: &str, idx: &[usize], percent: i32) -> Result<(), GameError> {
        let b = self.g1817_action_bundle(corp, idx, Some(percent))?;
        let op = self.g1817_or_entity().unwrap_or_default();
        let op_cash = self.corporations[self.g1817_ci(&op)].cash;
        let need = self.g1817_min_depot_price() - (self.g1817_player_cash(pid) + op_cash);
        if !self.g1817_emr_can_sell(pid, &b, need, true) {
            return err(format!("Cannot sell shares of {corp}"));
        }
        self.or17m().last_share_sold_price = self.g1817_price(corp);
        self.g1817_sell_shares_and_change_price(&b, true);
        if !self.or17().corporations_sold.iter().any(|c| c == corp) {
            self.or17m().corporations_sold.push(corp.to_string());
        }
        Ok(())
    }

    /// EmergencyMoney#can_sell? (with `selling_minimum_shares?` given the
    /// cash still `need`ed): the owner's bundle, sale timing, `can_dump?`,
    /// no presidency swap (EBUY_PRES_SWAP false), the smallest sufficient.
    /// CashCrisis adds that neither zone may be sold (`zones`).
    pub(crate) fn g1817_emr_can_sell(&self, pid: u32, b: &super::corp::Bundle, need: i32, _ebuy: bool) -> bool {
        let me = EntityId::player(pid);
        if self.g1817_bundle_owner(b) != me {
            return false;
        }
        // check_sale_timing (:after_sr_floated: operated? || the OR — every
        // emergency sale is in an operating or acquisition round; the
        // acquisition round's check is `operated?`)
        if self.r17().kind != super::RoundKind::Operating && !self.g17().corps.get(&b.corp).map_or(false, |c| c.operated) {
            return false;
        }
        if !self.g1817_can_dump(&me, b) {
            return false;
        }
        // causes_president_swap? for the seller's presidencies
        if self.g1817_corp_owner(&b.corp) == me {
            let holders = self.g17().shares.player_share_holders(&b.corp);
            let mine = holders.iter().find(|(p, _)| *p == pid).map_or(0, |x| x.1);
            let next = holders.iter().filter(|(p, _)| *p != pid).map(|x| x.1).max().unwrap_or(0);
            if mine - b.percent < next {
                return false;
            }
        }
        // selling_minimum_shares?: the next smaller bundle would not do
        let min_share = b
            .shares
            .iter()
            .filter_map(|&i| self.g1817_share(&b.corp, i))
            .map(|s| self.g1817_bundle_price(&b.corp, s.percent))
            .min()
            .unwrap_or(0);
        let price = self.g1817_bundle_price(&b.corp, b.percent);
        price - min_share < need
    }

    // -- Game#buy_train's helpers --------------------------------------------

    /// G1817#remove_train (the Inventor) + Game::Base#remove_train: out of
    /// the depot (an unlimited train leaves a copy, `clone_unlimited`) or
    /// its corporation.
    pub(crate) fn g1817_remove_train(&mut self, train: &Train) {
        self.g1817_inventor_payout(&train.name);
        if let Some(pos) = self.depot.trains.iter().position(|t| t.id == train.id) {
            let t = self.depot.trains.remove(pos);
            let unlimited = (self.fam17().trains)().iter().any(|d| d.name == t.name && d.count == u32::MAX);
            if unlimited && self.depot.trains.get(pos).map_or(true, |n| n.name != t.name) {
                let idx: u32 = t.id.rsplit_once('-').and_then(|(_, i)| i.parse().ok()).unwrap_or(0);
                let mut c = t.clone();
                c.id = format!("{}-{}", t.name, idx + 1);
                c.owner = EntityId::none();
                c.operated = false;
                self.depot.trains.insert(pos, c);
            }
            return;
        }
        if let Some(pos) = self.depot.discarded.iter().position(|t| t.id == train.id) {
            self.depot.discarded.remove(pos);
            return;
        }
        for c in &mut self.corporations {
            if let Some(pos) = c.trains.iter().position(|t| t.id == train.id) {
                c.trains.remove(pos);
                return;
            }
        }
        let st = self.g17m();
        if let Some(pos) = st.ghost_trains.iter().position(|t| t.id == train.id) {
            st.ghost_trains.remove(pos);
            return;
        }
        // an exported train rusting
        if let Some(pos) = st.exported_trains.iter().position(|t| t.id == train.id) {
            st.exported_trains.remove(pos);
        }
    }

    /// G1817#inventor_payout: the first removal of each train type pays the
    /// Inventor's corporation (from when a corporation owns it).
    fn g1817_inventor_payout(&mut self, name: &str) {
        if !self.g1817_volatility() {
            return;
        }
        let Some(i) = self.g1817_co_idx("P14") else { return };
        if self.companies[i].closed {
            return;
        }
        let Some(owner) = self.companies[i].owner.corp_sym().map(str::to_string) else { return };
        let st = self.g17m();
        if st.inventor_payouts.is_none() {
            st.inventor_payouts =
                Some([("2", 20), ("3", 30), ("4", 40), ("5", 50), ("6", 60), ("7", 70), ("8", 80)].iter().map(|(n, v)| (n.to_string(), *v)).collect());
        }
        let Some(pay) = st.inventor_payouts.as_mut().and_then(|m| m.remove(name)) else { return };
        self.g1817_spend(&EntityId::bank(), pay, &EntityId::corporation(&owner));
    }

    /// Phase#buying_train!(entity, train, source): the phases the train
    /// opens, `rust_trains!`, the train's events (the first card's only).
    pub(crate) fn g1817_phase_buying_train(&mut self, train: &Train) {
        loop {
            let defs = (self.fam17().phases)();
            let idx = defs.iter().position(|p| p.name == self.phase.name).unwrap_or(0);
            let Some(next) = defs.get(idx + 1) else { break };
            if next.on != Some(train.name.as_str()) && next.on != Some(train.id.as_str()) {
                break;
            }
            self.phase = crate::core::Phase::new(
                next.name.to_string(),
                next.operating_rounds,
                next.train_limit,
                next.tiles.iter().map(|s| s.to_string()).collect(),
            );
        }
        self.g1817_rust_trains(&train.name);
        if train.id.ends_with("-0") {
            let events = (self.fam17().trains)().into_iter().find(|t| t.name == train.name).map(|t| t.events).unwrap_or(&[]);
            let key = format!("{}:events", train.name);
            if !self.events_fired.contains(&key) {
                self.events_fired.push(key);
                for e in events {
                    if *e == "signal_end_game" {
                        self.g1817_event_signal_end_game();
                    }
                }
            }
        }
    }

    /// G1817#event_signal_end_game!: 3 more ORs (the next set has 3 if the
    /// first 8 came in the set's second OR), game_end_check.
    fn g1817_event_signal_end_game(&mut self) {
        let n = self.r17().round_num;
        self.g17m().final_operating_rounds = Some(if n == 2 { 3 } else { 2 });
        self.g1817_game_end_check();
    }

    /// Game::Base#rust_trains!: trains made obsolete by `sym`, then those it
    /// rusts (and obsolete ones in the discard pile).
    fn g1817_rust_trains(&mut self, sym: &str) {
        let defs = (self.fam17().trains)();
        let rule = |name: &str| defs.iter().find(|d| d.name == name).map(|d| (d.rusts_on, d.obsolete_on)).unwrap_or((None, None));
        let all = self.g1817_all_trains();
        for (_, t) in &all {
            if self.g1817_train_obsolete(&t.id) {
                continue;
            }
            if rule(&t.name).1 == Some(sym) {
                self.g17m().obsolete_trains.push(t.id.clone());
            }
        }
        for (owner, t) in all {
            let (rusts_on, obsolete_on) = rule(&t.name);
            let rusts = rusts_on == Some(sym)
                || (obsolete_on == Some(sym) && self.depot.discarded.iter().any(|x| x.id == t.id));
            if rusts {
                self.g1817_rust(owner.as_deref(), &t);
            }
        }
    }

    /// G1817#rust: the train leaves play; the Scrapper pays its corporation.
    pub(crate) fn g1817_rust(&mut self, owner: Option<&str>, t: &Train) {
        self.g1817_remove_train(t);
        self.g17m().obsolete_trains.retain(|x| x != &t.id);
        let Some(o) = owner else { return };
        if self.g1817_volatility() && self.g1817_owns_company(o, "P15") {
            let v = super::abilities::abilities_of(self.fam17().company_abilities, "P15")
                .iter()
                .find(|a| a.kind == "train_scrapper")
                .and_then(|a| a.scrap_values.iter().find(|(n, _)| *n == t.name).map(|x| x.1))
                .unwrap_or(0);
            if v > 0 {
                self.g1817_spend(&EntityId::bank(), v, &EntityId::corporation(o));
            }
        }
    }

    /// Dividend#rust_obsolete_trains!: the corporation's obsolete trains
    /// rust once it has run.
    pub(crate) fn g1817_rust_obsolete_trains(&mut self, corp: &str) {
        let ci = self.g1817_ci(corp);
        let obs: Vec<Train> =
            self.corporations[ci].trains.iter().filter(|t| self.g1817_train_obsolete(&t.id)).cloned().collect();
        for t in obs {
            self.g1817_rust(Some(corp), &t);
        }
    }

    // -- DiscardTrain ----------------------------------------------------------

    pub(crate) fn g1817_discard_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match ent {
            Ent::Corp(c) if self.g1817_crowded_corps().contains(c) => vec!["discard_train"],
            _ => vec![],
        }
    }

    /// DiscardTrain#process_discard_train: Depot#reclaim_train (the train
    /// goes to the discard pile unless obsolete).
    pub(crate) fn g1817_discard_process(&mut self, action: &Action) -> Result<(), GameError> {
        let Action::DiscardTrain { train_name, .. } = action else {
            return err(format!("DiscardTrain cannot process {}", action.action_type()));
        };
        let Some((owner, t)) = self.g1817_find_train(train_name) else {
            return err(format!("No train {train_name}"));
        };
        if owner.is_none() {
            return Ok(());
        }
        self.g1817_remove_train(&t);
        if !self.g1817_train_obsolete(&t.id) {
            // (the card keeps its `operated` flag, as Ruby's does)
            let mut t = t;
            t.owner = EntityId::none();
            self.depot.discarded.push(t);
        }
        Ok(())
    }
}
