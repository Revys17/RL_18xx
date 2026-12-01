//! Trains: `G1846::Step::BuyTrain` (on Engine's BuyTrain, Train and
//! EmergencyMoney), `Engine::Step::DiscardTrain`, the Depot
//! (`depot_trains`, `available`, `other_trains`, `min_depot_train`),
//! Game::Base#buy_train / `remove_train` / `rust` / `rust_trains!`,
//! `Phase#buying_train!` (the phases a train opens, their `remove:`
//! abilities, the first 5's and 6's events) and G1846's emergency issue
//! (`emergency_issuable_bundles`, BuyTrain#process_issue_shares) —
//! docs/RUST_PORT_1817_1871_1846.md §8.2 mechanism 5.
//!
//! The shared `Depot` holds Ruby's `@upcoming` (`trains`, in order) and
//! `@discarded`; a corporation's (or minor's) trains are on its shared
//! `Corporation`. A train's current variant is its `name` / `price` (Ruby
//! `Train#variant=` sets both; the id keeps the train's `sym`); the N/M
//! variants' (pay, visit) come from the family table. `obsolete` and
//! `buyable = false` are `G1846State::obsolete_trains` / `unbuyable_trains`.
//!
//! **R16, the bundle order**: `emergency_issuable_bundles` sorts by price
//! with `sort_by!` — unstable in MRI. Bundles of equal price keep their
//! `bundles_for_corporation` order here (Opal's stable sort, which made the
//! records); the corpus checks it (the port log).

use std::collections::HashMap;

use crate::actions::{Action, GameError};
use crate::entities::{EntityId, Train};
use crate::game::BaseGame;

use super::corp::Bundle;
use super::{err, Ent, Step};

/// A train's Ruby `sym` (the id's name part: "4-2" → "4", also for a 3/5).
pub(crate) fn train_sym(t: &Train) -> String {
    t.id.rsplit_once('-').map_or_else(|| t.id.clone(), |(s, _)| s.to_string())
}

/// Where a train is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TrainAt {
    /// `@upcoming`.
    Upcoming,
    /// `@discarded`.
    Discarded,
    /// A corporation or minor (closed ones included).
    Corp(String),
}

impl BaseGame {
    pub(crate) fn g1846_train_obsolete(&self, id: &str) -> bool {
        self.g46().obsolete_trains.iter().any(|t| t == id)
    }

    /// `Train#buyable` (not unbuyable, not obsolete: ALLOW_OBSOLETE_TRAIN_BUY
    /// false).
    pub(crate) fn g1846_train_buyable(&self, id: &str) -> bool {
        !self.g46().unbuyable_trains.iter().any(|t| t == id) && !self.g1846_train_obsolete(id)
    }

    /// `Phase#train_limit` (the same for minors and corporations).
    pub(crate) fn g1846_train_limit(&self) -> u32 {
        self.phase.train_limit as u32
    }

    /// `num_corp_trains` (OBSOLETE_TRAINS_COUNT_FOR_LIMIT false: the trains
    /// not obsolete).
    pub(crate) fn g1846_num_corp_trains(&self, corp: &str) -> u32 {
        let ci = self.g1846_ci(corp);
        self.corporations[ci].trains.iter().filter(|t| !self.g1846_train_obsolete(&t.id)).count() as u32
    }

    /// `crowded_corps`: `(minors + corporations)` over the limit.
    pub(crate) fn g1846_crowded_corps(&self) -> Vec<String> {
        let limit = self.g1846_train_limit();
        let st = self.g46();
        st.minors
            .iter()
            .chain(st.corporations.iter())
            .filter(|c| self.g1846_num_corp_trains(c) > limit)
            .cloned()
            .collect()
    }

    /// The (pay, visit) of a train's variant, or its plain distance.
    pub(crate) fn g1846_train_distance(&self, t: &Train) -> (u32, u32) {
        self.fam46().variant_distance(&t.name).unwrap_or((t.distance, t.distance))
    }

    /// `train.variants` as (name, price), the primary first.
    pub(crate) fn g1846_train_variants(&self, t: &Train) -> Vec<(&'static str, i32)> {
        self.fam46().variants_of(&train_sym(t))
    }

    /// Set a train's variant (Ruby `Train#variant=`): its name, price and
    /// plain distance.
    pub(crate) fn g1846_apply_variant(&self, t: &mut Train, variant: &str) -> bool {
        let sym = train_sym(t);
        let Some(&(name, price)) = self.fam46().variants_of(&sym).iter().find(|(n, _)| *n == variant) else {
            return false;
        };
        t.name = name.to_string();
        t.price = price;
        if let Some(td) = (self.fam46().trains)().into_iter().find(|d| d.name == name) {
            t.distance = td.distance;
        }
        true
    }

    // -- the depot -----------------------------------------------------------

    /// Depot#depot_trains: the next train (no 1846 train has `available_on`)
    /// and the discards, one per name (the first of each).
    pub(crate) fn g1846_depot_trains(&self) -> Vec<Train> {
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

    /// Depot#min_depot_train (`min_by(&:price)`: the first cheapest).
    pub(crate) fn g1846_min_depot_train(&self) -> Option<Train> {
        let mut best: Option<Train> = None;
        for t in self.g1846_depot_trains() {
            if best.as_ref().map_or(true, |b| t.price < b.price) {
                best = Some(t);
            }
        }
        best
    }

    /// Depot#min_depot_price: the cheapest variant of the cheapest train.
    pub(crate) fn g1846_min_depot_price(&self) -> i32 {
        self.g1846_min_depot_train().map_or(0, |t| self.g1846_train_variants(&t).iter().map(|v| v.1).min().unwrap_or(t.price))
    }

    /// Depot#max_depot_price: the dearest variant of the dearest train
    /// (`max_by(&:price)`: the first dearest).
    pub(crate) fn g1846_max_depot_price(&self) -> i32 {
        let mut best: Option<Train> = None;
        for t in self.g1846_depot_trains() {
            if best.as_ref().map_or(true, |b| t.price > b.price) {
                best = Some(t);
            }
        }
        best.map_or(0, |t| self.g1846_train_variants(&t).iter().map(|v| v.1).max().unwrap_or(t.price))
    }

    /// Ruby `@depot.trains` in play, in creation order (TRAINS order, then
    /// index): the upcoming, the discards, every corporation's and minor's.
    pub(crate) fn g1846_all_trains(&self) -> Vec<(TrainAt, Train)> {
        let mut v: Vec<(TrainAt, Train)> = Vec::new();
        for t in &self.depot.trains {
            v.push((TrainAt::Upcoming, t.clone()));
        }
        for t in &self.depot.discarded {
            v.push((TrainAt::Discarded, t.clone()));
        }
        for c in &self.corporations {
            for t in &c.trains {
                v.push((TrainAt::Corp(c.sym.clone()), t.clone()));
            }
        }
        let defs = (self.fam46().trains)();
        v.sort_by_key(|(_, t)| {
            let sym = train_sym(t);
            let ti = defs.iter().position(|d| d.name == sym).unwrap_or(usize::MAX);
            let idx: u32 = t.id.rsplit_once('-').and_then(|(_, i)| i.parse().ok()).unwrap_or(0);
            (ti, idx)
        });
        v
    }

    /// Where train `id` is.
    pub(crate) fn g1846_find_train(&self, id: &str) -> Option<(TrainAt, Train)> {
        if let Some(t) = self.depot.trains.iter().find(|t| t.id == id) {
            return Some((TrainAt::Upcoming, t.clone()));
        }
        if let Some(t) = self.depot.discarded.iter().find(|t| t.id == id) {
            return Some((TrainAt::Discarded, t.clone()));
        }
        for c in &self.corporations {
            if let Some(t) = c.trains.iter().find(|t| t.id == id) {
                return Some((TrainAt::Corp(c.sym.clone()), t.clone()));
            }
        }
        None
    }

    /// Depot#other_trains(corporation): every buyable train another
    /// corporation holds (ALLOW_TRAIN_BUY_FROM_OTHER_PLAYERS: any owner).
    pub(crate) fn g1846_other_trains(&self, corp: &str) -> Vec<(String, Train)> {
        self.g1846_all_trains()
            .into_iter()
            .filter_map(|(at, t)| match at {
                TrainAt::Corp(o) if o != corp && self.g1846_train_buyable(&t.id) => Some((o, t)),
                _ => None,
            })
            .collect()
    }

    /// Depot#available(corporation).
    fn g1846_depot_available(&self, corp: &str, id: &str) -> bool {
        self.g1846_depot_trains().iter().any(|t| t.id == id) || self.g1846_other_trains(corp).iter().any(|(_, t)| t.id == id)
    }

    /// Depot#min_price(corporation): another corporation's train costs at
    /// least 1, a depot train its cheapest variant.
    fn g1846_depot_min_price(&self, corp: &str) -> Option<i32> {
        let mut min: Option<i32> = None;
        for t in self.g1846_depot_trains() {
            let p = self.g1846_train_variants(&t).iter().map(|v| v.1).min().unwrap_or(t.price);
            min = Some(min.map_or(p, |m| m.min(p)));
        }
        if !self.g1846_other_trains(corp).is_empty() {
            min = Some(min.map_or(1, |m| m.min(1)));
        }
        min
    }

    // -- the step's predicates -----------------------------------------------

    /// `must_buy_train?` (MUST_BUY_TRAIN :always): no train, and the depot
    /// has one.
    pub(crate) fn g1846_must_buy_train(&self, corp: &str) -> bool {
        self.corporations[self.g1846_ci(corp)].trains.is_empty() && !self.g1846_depot_trains().is_empty()
    }

    /// Train#room? (num_corp_trains below the limit).
    pub(crate) fn g1846_train_room(&self, corp: &str) -> bool {
        self.g1846_num_corp_trains(corp) < self.g1846_train_limit()
    }

    /// Train#can_buy_train? (room, and train_buying_power reaches the
    /// cheapest available).
    pub(crate) fn g1846_can_buy_train(&self, corp: &str) -> bool {
        if !self.g1846_train_room(corp) {
            return false;
        }
        match self.g1846_depot_min_price(corp) {
            Some(m) => self.g1846_train_buying_power(corp) >= m,
            None => false,
        }
    }

    /// Train#must_issue_before_ebuy? (MUST_EMERGENCY_ISSUE_BEFORE_EBUY).
    pub(crate) fn g1846_must_issue_before_ebuy(&self, corp: &str) -> bool {
        self.or46().last_share_issued_price.is_none() && !self.g1846_emergency_issuable_bundles(corp).is_empty()
    }

    /// Train#ebuy_president_can_contribute?.
    fn g1846_ebuy_president_can_contribute(&self, corp: &str) -> bool {
        let cash = self.corporations[self.g1846_ci(corp)].cash;
        cash < self.g1846_min_depot_price() && !self.g1846_must_issue_before_ebuy(corp)
    }

    /// G1846 BuyTrain#president_may_contribute?.
    pub(crate) fn g1846_president_may_contribute(&self, corp: &str) -> bool {
        self.g1846_must_buy_train(corp) && self.g1846_ebuy_president_can_contribute(corp)
    }

    /// G1846 BuyTrain#can_issue?.
    pub(crate) fn g1846_can_issue(&self, corp: &str) -> bool {
        if self.or46().emergency_issued || self.g1846_is_minor(corp) {
            return false;
        }
        !self.g1846_emergency_issuable_bundles(corp).is_empty()
    }

    /// G1846#emergency_issuable_bundles (see the module docs, R16).
    pub(crate) fn g1846_emergency_issuable_bundles(&self, corp: &str) -> Vec<Bundle> {
        if self.g1846_is_minor(corp) || !self.g46().corporations.iter().any(|c| c == corp) {
            return Vec::new();
        }
        let ci = self.g1846_ci(corp);
        if !self.corporations[ci].trains.is_empty() || self.or46().emergency_issued {
            return Vec::new();
        }
        let Some(train) = self.g1846_min_depot_train() else { return Vec::new() };
        let prices: Vec<i32> = self.g1846_train_variants(&train).iter().map(|v| v.1).collect();
        let (min_train, max_train) = (*prices.iter().min().unwrap_or(&train.price), *prices.iter().max().unwrap_or(&train.price));
        let cash = self.corporations[ci].cash;
        if cash >= max_train {
            return Vec::new();
        }
        let Some(at) = self.g1846_at(corp) else { return Vec::new() };
        let num_issuable = self.g1846_num_player_shares(corp) - self.g46().shares.num_market_shares(corp);
        let me = EntityId::corporation(corp);
        let mut bundles: Vec<Bundle> = self
            .g1846_bundles_for_corporation(&me, corp)
            .into_iter()
            .filter(|b| self.g1846_bundle_num_shares(b) <= num_issuable)
            .map(|mut b| {
                let mut p = at;
                for _ in 0..(1 + self.g1846_bundle_num_shares(&b)) {
                    p = self.g46().market.left(p);
                }
                b.share_price = Some(self.g46().market.cell(p).map_or(0, |c| c.price));
                b
            })
            .filter(|b| self.g1846_bundle_price_b(b) != 0)
            .collect();
        // sort_by!(&:price) (stable: Opal's)
        bundles.sort_by_key(|b| self.g1846_bundle_price_b(b));
        let train_buying: Vec<Bundle> =
            bundles.iter().filter(|b| cash + self.g1846_bundle_price_b(b) >= min_train).cloned().collect();
        if !train_buying.is_empty() {
            if let Some(idx) = train_buying.iter().position(|b| cash + self.g1846_bundle_price_b(b) >= max_train) {
                return train_buying.into_iter().take(idx + 1).collect();
            }
            return train_buying;
        }
        // max_by(&:num_shares): the first of the most shares
        let mut best: Option<Bundle> = None;
        for b in bundles {
            if best.as_ref().map_or(true, |x| self.g1846_bundle_num_shares(&b) > self.g1846_bundle_num_shares(x)) {
                best = Some(b);
            }
        }
        best.into_iter().collect()
    }

    /// Train#buyable_trains with G1846's filters.
    pub(crate) fn g1846_buyable_trains(&self, corp: &str) -> Vec<(Option<String>, Train)> {
        let depot = self.g1846_depot_trains();
        let mut others = self.g1846_other_trains(corp);
        let cash = self.corporations[self.g1846_ci(corp)].cash;
        if cash < self.g1846_min_depot_price() && self.or46().last_share_sold_price.is_some() {
            // EBUY_FROM_OTHERS :never
            others.clear();
        }
        if cash == 0 {
            others.clear();
        }
        let mut out: Vec<(Option<String>, Train)> = depot.into_iter().map(|t| (None, t)).collect();
        out.extend(others.into_iter().map(|(o, t)| (Some(o), t)));
        let issued = self.or46().last_share_issued_price.is_some();
        out.retain(|(o, _)| match o {
            None => true,
            Some(o) => !issued && !self.g1846_receivership(o),
        });
        out
    }

    /// The variant names allowed: G1846 BuyTrain#buyable_train_variants
    /// ([`Self::g1846_ruby_train_variants`]), except in Ruby's dead end after
    /// an emergency sale or issue ([`Self::g1846_ebuy_stuck`]), where the
    /// printed rules let the corporation buy a depot train its money reaches:
    /// the `must_spend` rule is lifted.
    pub(crate) fn g1846_buyable_train_variants(&self, t: &Train, owner: &Option<String>, corp: &str) -> Vec<&'static str> {
        let v = self.g1846_ruby_train_variants(t, owner, corp, true);
        if owner.is_some() || !self.g1846_ebuy_stuck(corp) {
            return v;
        }
        self.g1846_ruby_train_variants(t, owner, corp, false)
    }

    /// Ruby's dead end after a president's emergency sale (or an emergency
    /// issue): the corporation must buy a train, and Ruby's rules leave it
    /// no move — no variant of a buyable train its money reaches (Ruby's
    /// `must_spend`, `buyable_train_variants`: the cash before the last
    /// share raised, plus one, rules out the trains the money reaches), no
    /// emergency issue, no further sale by the president, no bankruptcy
    /// (`can_go_bankrupt?` counts the money, so "Cannot go bankrupt"), no
    /// pass. Three ways in, all Ruby-accepted sales: a partial president's
    /// certificate when the cash already sufficed (`selling_minimum_shares?`
    /// reads `bundle.price - min(share price)`, negative for it); a whole 20%
    /// president's certificate (`@last_share_sold_price` credits one share's
    /// price for a sale that raised two); a sale toward the dearest depot
    /// train (Ruby's `needed_cash`) that cannot reach it, after which the
    /// cheaper train the money did reach is below `must_spend`. The printed
    /// rules: the corporation buys a train its money reaches (the way on is
    /// such a depot variant with `must_spend` lifted).
    pub(crate) fn g1846_ebuy_stuck(&self, corp: &str) -> bool {
        let o = self.or46();
        if o.last_share_sold_price.is_none() && o.last_share_issued_price.is_none() {
            return false;
        }
        if !self.g1846_must_buy_train(corp) || self.g1846_ebuy_way_on(corp) {
            return false;
        }
        let bp = self.g1846_train_buying_power(corp) + self.g1846_ebuy_pres_cash(corp);
        self.g1846_buyable_trains(corp).iter().any(|(ow, t)| {
            ow.is_none() && self.g1846_ruby_train_variants(t, ow, corp, false).iter().any(|v| self.g1846_variant_price(t, v) <= bp)
        })
    }

    /// Whether Ruby's rules give the corporation (it must buy a train, in
    /// BuyTrain) a way on: a buyable train its money reaches (a depot
    /// variant within its buying power and the president's contribution;
    /// another corporation's train at $1 .. buying power), an emergency
    /// issue, the bankruptcy, or any further sale Ruby takes by the
    /// president. [`Self::g1846_ebuy_stuck`] is its negation (Ruby's dead
    /// end); the generator's question, any number of sales deep, is
    /// [`Self::g1846_ebuy_way_on_full`].
    pub(crate) fn g1846_ebuy_way_on(&self, corp: &str) -> bool {
        if self.g1846_ebuy_way_on_now(corp) {
            return true;
        }
        let Some(p) = self.g1846_corp_owner(corp).player_id() else { return false };
        let me = EntityId::player(p);
        self.g46()
            .corporations
            .iter()
            .any(|c| self.g1846_bundles_for_corporation(&me, c).iter().any(|b| self.g1846_ebuy_can_sell(p, b)))
    }

    /// The ways on that are not a sale: a buyable train the money reaches
    /// (Ruby's variant rules), an emergency issue, the bankruptcy.
    pub(crate) fn g1846_ebuy_way_on_now(&self, corp: &str) -> bool {
        let bp = self.g1846_train_buying_power(corp);
        let money = bp + self.g1846_ebuy_pres_cash(corp);
        for (ow, t) in self.g1846_buyable_trains(corp) {
            let vs = self.g1846_ruby_train_variants(&t, &ow, corp, true);
            let ok = match ow {
                None => vs.iter().any(|v| self.g1846_variant_price(&t, v) <= money),
                Some(_) => !vs.is_empty() && bp >= 1,
            };
            if ok {
                return true;
            }
        }
        if self.g1846_can_issue(corp) {
            return true;
        }
        match self.g1846_corp_owner(corp).player_id() {
            Some(p) => self.g1846_can_go_bankrupt(p, corp),
            None => false,
        }
    }

    /// The corporation is in an emergency: it operates, BuyTrain blocks and
    /// it must buy a train.
    pub(crate) fn g1846_ebuy_pending(&self, corp: &str) -> bool {
        self.g1846_or_entity().as_deref() == Some(corp)
            && self.g1846_active_step_fresh().map_or(false, |i| self.r46().steps[i] == Step::BuyTrain)
            && self.g1846_must_buy_train(corp)
    }

    /// The generator's question for a corporation in an emergency
    /// ([`Self::g1846_ebuy_pending`]): whether its walk has a way on that no
    /// Ruby dead end ends — a way on that is not a sale
    /// ([`Self::g1846_ebuy_way_on_now`]), or a sale the generator offers (by
    /// Ruby's check and the printed rules': [`Self::g1846_ebuy_can_sell`],
    /// [`Self::g1846_ebuy_sale_printed`]; not a receivership corporation's
    /// shares, which Ruby's menu lacks) after which the engine records no
    /// dead end and either the emergency is over or there is such a way on
    /// again, any number of sales deep (each corporation's shares are sold
    /// once a turn, so the chain ends). `memo` holds the answers by the
    /// state the sales so far left ([`Self::g1846_ebuy_key`]), for one
    /// position.
    pub(crate) fn g1846_ebuy_way_on_full(&self, corp: &str, memo: &mut HashMap<String, bool>) -> bool {
        if self.g1846_ebuy_way_on_now(corp) {
            return true;
        }
        let Some(p) = self.g1846_corp_owner(corp).player_id() else { return false };
        let me = EntityId::player(p);
        for c in self.g46().corporations.clone() {
            if self.g1846_receivership(&c) {
                // (off Ruby's menu: the generator holds it back)
                continue;
            }
            for b in self.g1846_bundles_for_corporation(&me, &c) {
                if !self.g1846_ebuy_can_sell(p, &b) || !self.g1846_ebuy_sale_printed(p, &b) {
                    continue;
                }
                let mut g = self.clone_for_search_without_log();
                let m = self.g1846_share_move(&p.to_string(), &b, true);
                if g.g1846_apply_move(&m).is_err() || g.g46().ruby_dead_ends > self.g46().ruby_dead_ends {
                    continue;
                }
                if !g.g1846_ebuy_pending(corp) {
                    return true;
                }
                let key = g.g1846_ebuy_key(corp, p);
                let ok = match memo.get(&key) {
                    Some(&v) => v,
                    None => {
                        let v = g.g1846_ebuy_way_on_full(corp, memo);
                        memo.insert(key, v);
                        v
                    }
                };
                if ok {
                    return true;
                }
            }
        }
        false
    }

    /// What a chain of the president's sales from one position leaves that
    /// the rest of the emergency reads: the money (the president's, the
    /// corporation's), Ruby's `@last_share_sold_price`, the corporations
    /// sold this turn with their prices and the president's certificates.
    fn g1846_ebuy_key(&self, corp: &str, pid: u32) -> String {
        let o = self.or46();
        let mut sold = o.corporations_sold.clone();
        sold.sort();
        let me = EntityId::player(pid);
        let mut k = format!(
            "{}|{}|{:?}|{:?}",
            self.g1846_player_cash(pid),
            self.corporations[self.g1846_ci(corp)].cash,
            o.last_share_sold_price,
            o.last_share_issued_price
        );
        for c in &sold {
            let mut held: Vec<u32> =
                self.g46().shares.all.iter().filter(|s| &s.corp == c && s.owner == me).map(|s| s.index).collect();
            held.sort();
            k.push_str(&format!("|{c}:{:?}:{held:?}", self.g1846_price(c)));
        }
        k
    }

    /// The president's contribution to a depot train (`president_may_contribute?`).
    fn g1846_ebuy_pres_cash(&self, corp: &str) -> i32 {
        match self.g1846_corp_owner(corp).player_id() {
            Some(p) if self.g1846_president_may_contribute(corp) => self.g1846_player_cash(p),
            _ => 0,
        }
    }

    fn g1846_variant_price(&self, t: &Train, v: &str) -> i32 {
        self.g1846_train_variants(t).iter().find(|x| x.0 == v).map_or(t.price, |x| x.1)
    }

    /// G1846 BuyTrain#buyable_train_variants (Train#train_variant_helper,
    /// then the variant rules): the variant names Ruby allows (with
    /// `must_spend` = false, all but the `must_spend` rule).
    fn g1846_ruby_train_variants(&self, t: &Train, owner: &Option<String>, corp: &str, must_spend: bool) -> Vec<&'static str> {
        if self.g1846_buyable_trains(corp).is_empty() {
            return Vec::new();
        }
        let mut variants = self.g1846_train_variants(t);
        let owned_by_corp = owner.as_deref().map_or(false, |o| !self.g1846_is_minor(o));
        let cash = self.corporations[self.g1846_ci(corp)].cash;
        if !owned_by_corp && self.g1846_must_issue_before_ebuy(corp) {
            variants.retain(|v| cash >= v.1);
        }
        if variants.len() < 2 || owned_by_corp {
            return variants.into_iter().map(|v| v.0).collect();
        }
        let mut sorted = variants.clone();
        sorted.sort_by_key(|v| v.1);
        let (min, max) = (sorted[0], sorted[sorted.len() - 1]);
        let pres_cash = if self.g1846_president_may_contribute(corp) {
            self.g1846_corp_owner(corp).player_id().map_or(0, |p| self.g1846_player_cash(p))
        } else {
            0
        };
        if (min.1 <= cash + pres_cash && cash + pres_cash < max.1) || self.g1846_receivership(corp) {
            return vec![min.0];
        }
        let o = self.or46();
        if let Some(raised) = o.last_share_sold_price.or(o.last_share_issued_price).filter(|_| must_spend) {
            let mut must_spend = cash - raised + 1;
            if o.last_share_sold_price.is_some() {
                must_spend += self.g1846_corp_owner(corp).player_id().map_or(0, |p| self.g1846_player_cash(p));
            }
            variants.retain(|v| v.1 >= must_spend);
        }
        variants.into_iter().map(|v| v.0).collect()
    }

    // -- BuyTrain ------------------------------------------------------------

    /// G1846 BuyTrain#actions.
    pub(crate) fn g1846_buy_train_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Some(op) = self.g1846_or_entity() else { return vec![] };
        match ent {
            Ent::Player(p) => {
                // `entity == current_entity.owner`
                if self.g1846_operator_owner(&op) == EntityId::player(*p) {
                    if self.g1846_can_issue(&op) {
                        vec![]
                    } else {
                        vec!["sell_shares"]
                    }
                } else {
                    vec![]
                }
            }
            Ent::Corp(c) => {
                if self.g1846_is_minor(c) || self.g1846_receivership(c) || self.g1846_closed(c) {
                    return vec![];
                }
                if self.g1846_must_buy_train(c) {
                    let mut v = vec!["buy_train"];
                    if self.g1846_can_issue(c) {
                        v.push("sell_shares");
                    }
                    v
                } else if self.g1846_can_buy_train(c) {
                    vec!["buy_train", "pass"]
                } else {
                    vec![]
                }
            }
            Ent::Company(_) => vec![],
        }
    }

    pub(crate) fn g1846_buy_train_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        match (ent, action) {
            (Ent::Corp(c), Action::BuyTrain { .. }) => {
                let c = c.clone();
                self.g1846_process_buy_train(i, &c, action)
            }
            (Ent::Corp(c), Action::SellShares { corporation_sym, share_indices, .. }) => {
                let c = c.clone();
                self.g1846_process_issue_shares(&c, corporation_sym, share_indices)
            }
            (Ent::Player(p), Action::SellShares { corporation_sym, share_indices, .. }) => {
                let p = *p;
                self.g1846_ebuy_sell_shares(p, corporation_sym, share_indices)
            }
            _ => err(format!("BuyTrain cannot process {}", action.action_type())),
        }
    }

    /// BuyTrain#process_buy_train: `check_spend`, `buy_train_action`, the
    /// step passes once nothing more can be bought.
    pub(crate) fn g1846_process_buy_train(&mut self, i: usize, corp: &str, action: &Action) -> Result<(), GameError> {
        let Action::BuyTrain { train_name, price, variant, exchange, .. } = action else {
            return err("BuyTrain: not a buy_train");
        };
        let price = *price;
        if exchange.is_some() {
            return err("1846 has no train exchanges");
        }
        let Some((at, mut train)) = self.g1846_find_train(train_name) else {
            return err(format!("Not a buyable train: {train_name}"));
        };
        let owner_corp = match &at {
            TrainAt::Corp(o) => Some(o.clone()),
            _ => None,
        };
        let owned_by_corp = owner_corp.as_deref().map_or(false, |o| !self.g1846_is_minor(o));
        // check_spend (EBUY_FROM_OTHERS :never: 1 .. buying power; only
        // another corporation's train is bounded)
        let bp = self.g1846_train_buying_power(corp);
        if !(1..=bp).contains(&price) && owned_by_corp {
            if bp == 0 {
                return err(format!("{corp} may not buy a train from another corporation."));
            }
            return err(format!(
                "{corp} may not spend {price} on {}'s {} train; may only spend between 1 and {bp}.",
                owner_corp.as_deref().unwrap_or(""),
                train.name
            ));
        }
        // buy_train_action: `train.variant = action.variant`
        if let Some(v) = variant {
            if !self.g1846_apply_variant(&mut train, v) {
                return err(format!("Not a buyable train: {train_name}"));
            }
        }
        let allowed = self.g1846_buyable_train_variants(&train, &owner_corp, corp);
        let listed = self.g1846_depot_available(corp, &train.id)
            || self.g1846_buyable_trains(corp).iter().any(|(_, t)| t.id == train.id);
        if !allowed.contains(&train.name.as_str()) || !listed {
            return err(format!("Not a buyable train: {train_name}"));
        }
        if owner_corp.as_deref() == Some(corp) {
            return err("An entity cannot buy a train from itself");
        }
        let remaining = price - bp;
        if remaining > 0 && self.g1846_president_may_contribute(corp) {
            if price > train.price && !owned_by_corp {
                return err("Cannot buy for more than cost");
            }
            let Some(pid) = self.g1846_corp_owner(corp).player_id() else {
                return err(format!("{corp} has no president to contribute"));
            };
            self.g1846_spend(&EntityId::player(pid), remaining, &EntityId::corporation(corp))?;
        }
        // Game#buy_train: the operator pays the owner (the bank for the depot)
        let to = match &owner_corp {
            Some(o) => EntityId::corporation(o),
            None => EntityId::bank(),
        };
        self.g1846_spend(&EntityId::corporation(corp), price, &to)?;
        self.g1846_remove_train(&train.id);
        if at == TrainAt::Upcoming {
            self.g1846_restock_unlimited(&train);
        }
        train.owner = EntityId::corporation(corp);
        let ci = self.g1846_ci(corp);
        self.corporations[ci].trains.push(train.clone());
        self.g1846_phase_buying_train(&train);
        if !self.g1846_can_buy_train(corp) {
            self.g1846_step_pass(i);
        }
        Ok(())
    }

    /// Rules 6.84 (Caleb's decision, 2026-12-01): "The number of trains available for purchase in each game phase
    /// is also limited, except for Phase IV trains, which are unlimited" (NOTE: "If Phase IV train certificates ever
    /// do run out, use Phase I train certificates to represent the extra needed trains"). When a phase IV train (the
    /// last train type, "6") leaves the depot's upcoming list and none is left there, another is added
    /// (`<name>-<n>`, the next index). Ruby's depot has `num_trains('6')` = 9 and then none.
    pub(crate) fn g1846_restock_unlimited(&mut self, bought: &Train) {
        let defs = (self.fam46().trains)();
        let Some(last) = defs.last() else { return };
        let sym = train_sym(bought);
        if sym != last.name || self.depot.trains.iter().any(|t| train_sym(t) == sym) {
            return;
        }
        let n = self
            .g1846_all_trains()
            .iter()
            .filter(|(_, t)| train_sym(t) == sym)
            .filter_map(|(_, t)| t.id.rsplit_once('-').and_then(|(_, i)| i.parse::<u32>().ok()))
            .max()
            .map_or(0, |m| m + 1)
            .max(bought.id.rsplit_once('-').and_then(|(_, i)| i.parse::<u32>().ok()).map_or(0, |i| i + 1));
        let mut t = Train::new(last.name.to_string(), last.distance, last.price);
        t.id = format!("{}-{n}", last.name);
        self.depot.trains.push(t);
    }

    /// Game#buy_train(entity, train, :free) (a minor's train to its buyer).
    pub(crate) fn g1846_buy_train_free(&mut self, corp: &str, t: &Train) {
        self.g1846_remove_train(&t.id);
        let mut t = t.clone();
        t.owner = EntityId::corporation(corp);
        let ci = self.g1846_ci(corp);
        self.corporations[ci].trains.push(t);
    }

    /// G1846 BuyTrain#process_issue_shares: the action's bundle must be one
    /// of the emergency bundles (same certificates, percent and price); its
    /// price less the next cheaper bundle's is `@last_share_issued_price`;
    /// the pool buys it and the price moves left once per share.
    pub(crate) fn g1846_process_issue_shares(&mut self, corp: &str, corporation_sym: &str, idx: &[usize]) -> Result<(), GameError> {
        let b = self.g1846_action_bundle_raw(corporation_sym, idx)?;
        let issuable = self.g1846_emergency_issuable_bundles(corp);
        let pos = issuable.iter().position(|x| x.shares == b.shares && x.percent == b.percent && x.share_price == b.share_price);
        let (true, Some(pos)) = (self.g1846_can_issue(corp), pos) else {
            return err(format!("{corp} cannot issue share bundle: {:?}", b.shares));
        };
        let price = self.g1846_bundle_price_b(&b);
        let issued = if pos == 0 { price } else { price - self.g1846_bundle_price_b(&issuable[pos - 1]) };
        self.or46m().last_share_issued_price = Some(issued);
        self.g1846_pool_sell_shares(&b, true)?;
        for _ in 0..self.g1846_bundle_num_shares(&b) {
            self.g1846_move_left(corp);
        }
        self.or46m().emergency_issued = true;
        Ok(())
    }

    /// G1846 BuyTrain#process_sell_shares for the president: refused while
    /// the corporation can issue; then Train's / EmergencyMoney's
    /// (`can_sell?`, the sale and its price move, `recalculate_order`).
    fn g1846_ebuy_sell_shares(&mut self, pid: u32, corp: &str, idx: &[usize]) -> Result<(), GameError> {
        let op = self.g1846_or_entity().unwrap_or_default();
        if self.g1846_can_issue(&op) {
            return err("President may not sell shares while corporation can issues shares.");
        }
        let b = self.g1846_action_bundle_raw(corp, idx)?;
        if self.g1846_receivership(corp) {
            return err(Self::g1846_receivership_sale_words(corp));
        }
        let is_current = false;
        if !is_current {
            self.or46m().last_share_sold_price = Some(self.g1846_bundle_price_per_share(&b));
        }
        if !self.g1846_ebuy_can_sell(pid, &b) {
            return err(format!("Cannot sell shares of {corp}"));
        }
        self.g1846_sell_shares_and_change_price(&b)?;
        self.g1846_or_recalculate_order();
        if !self.or46().corporations_sold.iter().any(|c| c == corp) {
            self.or46m().corporations_sold.push(corp.to_string());
        }
        Ok(())
    }

    /// Whether the printed rules allow a president's sale in BuyTrain (the
    /// generator offers only these; replay takes every sale Ruby takes): an
    /// emergency — the operating corporation must buy a train, and its and
    /// the president's cash fall short of the dearest depot train (Ruby's
    /// `needed_cash`) — and only the shares needed: the bundle less one
    /// share would not do. Ruby's check (`can_sell?`, which the sale must
    /// pass too) also takes a sale while the corporation holds trains
    /// (G1846's `actions` gives the president `sell_shares` whenever the
    /// corporation cannot issue), a partial president's certificate when
    /// nothing is needed (`selling_minimum_shares?` reads `bundle.price -
    /// min(share price)`, negative for it), and a whole 20% president's
    /// certificate when its 10% part would do — the last two leave Ruby with
    /// no train to buy ([`Self::g1846_ebuy_stuck`]).
    pub(crate) fn g1846_ebuy_sale_printed(&self, pid: u32, b: &Bundle) -> bool {
        let Some(op) = self.g1846_or_entity() else { return false };
        if !self.g1846_must_buy_train(&op) {
            return false;
        }
        let money = self.g1846_player_cash(pid) + self.corporations[self.g1846_ci(&op)].cash;
        let need = self.g1846_max_depot_price() - money;
        need > 0 && self.g1846_bundle_price_b(b) - self.g1846_bundle_price_per_share(b) < need
    }

    /// `ShareBundle#price_per_share`.
    pub(crate) fn g1846_bundle_price_per_share(&self, b: &Bundle) -> i32 {
        b.share_price.unwrap_or_else(|| self.g1846_price(&b.corp).unwrap_or(0))
    }

    /// Train#can_sell? (MUST_SELL_IN_BLOCKS: one sale per corporation; not
    /// while the corporation must issue first) and EmergencyMoney#can_sell?
    /// (the owner's bundle, sale timing, G1846's `sellable_bundle?`, the
    /// pool's room, no presidency swap of the corporation buying, only the
    /// minimum needed — the dearest depot train less the president's and the
    /// corporation's cash).
    pub(crate) fn g1846_ebuy_can_sell(&self, pid: u32, b: &Bundle) -> bool {
        let me = EntityId::player(pid);
        let Some(op) = self.g1846_or_entity() else { return false };
        if self.or46().corporations_sold.iter().any(|c| c == &b.corp) {
            return false;
        }
        if self.g1846_must_issue_before_ebuy(&op) {
            return false;
        }
        if self.g1846_bundle_owner(b) != me {
            return false;
        }
        // check_sale_timing (:p_any_operate)
        let operated = self.g46().corps.get(&b.corp).map_or(false, |c| c.operated);
        if !operated && self.g1846_corp_owner(&b.corp) != me {
            return false;
        }
        // G1846 sellable_bundle?: not the buying corporation's own shares at $10
        if b.corp == op && self.g1846_price(&b.corp) == Some(10) {
            return false;
        }
        if !self.g1846_can_dump(&me, b) || !self.g1846_fit_in_bank(b) {
            return false;
        }
        if self.g1846_corp_owner(&b.corp) == me && b.corp == op {
            // causes_president_swap?
            let holders = self.g46().shares.player_share_holders(&b.corp);
            let mine = holders.iter().find(|(p, _)| *p == pid).map_or(0, |x| x.1);
            let next = holders.iter().filter(|(p, _)| *p != pid).map(|x| x.1).max().unwrap_or(0);
            if mine - b.percent < next {
                return false;
            }
        }
        // selling_minimum_shares?
        let op_cash = self.corporations[self.g1846_ci(&op)].cash;
        let need = self.g1846_max_depot_price() - (self.g1846_player_cash(pid) + op_cash);
        let min_share = b
            .shares
            .iter()
            .filter_map(|&i| self.g1846_share(&b.corp, i))
            .map(|s| self.g1846_bundle_price(&b.corp, s.percent))
            .min()
            .unwrap_or(0);
        self.g1846_bundle_price_b(b) - min_share < need
    }

    // -- Game#buy_train's helpers --------------------------------------------

    /// Game::Base#remove_train / Depot#remove_train: out of the depot (the
    /// upcoming or the discards) or its owner.
    pub(crate) fn g1846_remove_train(&mut self, id: &str) {
        if let Some(pos) = self.depot.trains.iter().position(|t| t.id == id) {
            self.depot.trains.remove(pos);
            return;
        }
        if let Some(pos) = self.depot.discarded.iter().position(|t| t.id == id) {
            self.depot.discarded.remove(pos);
            return;
        }
        for c in &mut self.corporations {
            if let Some(pos) = c.trains.iter().position(|t| t.id == id) {
                c.trains.remove(pos);
                return;
            }
        }
    }

    /// Phase#buying_train!(entity, train, source): the phases the train
    /// opens (each phase's `remove:` abilities), `rust_trains!`, the
    /// train's events (only the first of its kind carries them, once).
    pub(crate) fn g1846_phase_buying_train(&mut self, train: &Train) {
        let sym = train_sym(train);
        loop {
            let defs = (self.fam46().phases)();
            let idx = defs.iter().position(|p| p.name == self.phase.name).unwrap_or(0);
            let Some(next) = defs.get(idx + 1) else { break };
            if next.on != Some(train.id.as_str()) && next.on != Some(sym.as_str()) {
                break;
            }
            self.phase = crate::core::Phase::new(
                next.name.to_string(),
                next.operating_rounds,
                next.train_limit,
                next.tiles.iter().map(|s| s.to_string()).collect(),
            );
            let name = next.name;
            self.g1846_phase_trigger_events(name);
        }
        self.g1846_rust_trains(&sym);
        let key = format!("1846:{}:events", train.id);
        let idx0 = train.id.ends_with("-0");
        if idx0 && !self.events_fired.contains(&key) {
            self.events_fired.push(key);
            let events = (self.fam46().trains)().into_iter().find(|t| t.name == sym).map(|t| t.events).unwrap_or(&[]);
            for e in events {
                match *e {
                    "close_companies" => self.g1846_event_close_companies(),
                    "remove_bonuses" => self.g1846_event_remove_bonuses(),
                    // descriptions only (G1846#event_remove_reservations!)
                    "remove_reservations" => {}
                    _ => {}
                }
            }
        }
    }

    /// Game::Base#rust_trains!: the trains `sym` makes obsolete, then the
    /// ones it rusts (and the obsolete ones in the discard pile).
    fn g1846_rust_trains(&mut self, sym: &str) {
        let defs = (self.fam46().trains)();
        let rule = |t: &Train| {
            let s = train_sym(t);
            defs.iter().find(|d| d.name == s).map(|d| (d.rusts_on, d.obsolete_on)).unwrap_or((None, None))
        };
        let all = self.g1846_all_trains();
        for (_, t) in &all {
            if self.g1846_train_obsolete(&t.id) {
                continue;
            }
            if rule(t).1 == Some(sym) {
                self.g46m().obsolete_trains.push(t.id.clone());
            }
        }
        for (at, t) in all {
            let (rusts_on, obsolete_on) = rule(&t);
            let rusts = rusts_on == Some(sym) || (obsolete_on == Some(sym) && at == TrainAt::Discarded);
            if rusts {
                self.g1846_rust(&t.id);
            }
        }
    }

    /// Game::Base#rust: the train leaves play.
    pub(crate) fn g1846_rust(&mut self, id: &str) {
        self.g1846_remove_train(id);
        self.g46m().obsolete_trains.retain(|x| x != id);
        self.g46m().unbuyable_trains.retain(|x| x != id);
    }

    /// Dividend#rust_obsolete_trains!: the corporation's obsolete trains
    /// rust once it has run.
    pub(crate) fn g1846_rust_obsolete_trains(&mut self, corp: &str) {
        let ci = self.g1846_ci(corp);
        let obs: Vec<String> =
            self.corporations[ci].trains.iter().filter(|t| self.g1846_train_obsolete(&t.id)).map(|t| t.id.clone()).collect();
        for id in obs {
            self.g1846_rust(&id);
        }
    }

    // -- DiscardTrain ----------------------------------------------------------

    pub(crate) fn g1846_discard_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match ent {
            Ent::Corp(c) if self.g1846_crowded_corps().contains(c) => vec!["discard_train"],
            _ => vec![],
        }
    }

    /// DiscardTrain#process_discard_train: Depot#reclaim_train of the train
    /// named (Ruby checks no owner): to the discard pile unless obsolete;
    /// the card keeps its variant and `operated` flag.
    pub(crate) fn g1846_discard_process(&mut self, action: &Action) -> Result<(), GameError> {
        let Action::DiscardTrain { train_name, .. } = action else {
            return err(format!("DiscardTrain cannot process {}", action.action_type()));
        };
        let Some((at, t)) = self.g1846_find_train(train_name) else {
            return err(format!("No train {train_name}"));
        };
        self.g1846_reclaim_train(at, t);
        Ok(())
    }

    /// Depot#reclaim_train (a depot train named goes to the discard pile's
    /// end, as Ruby's `remove_train` then `@discarded <<` does).
    pub(crate) fn g1846_reclaim_train(&mut self, _at: TrainAt, t: Train) {
        self.g1846_remove_train(&t.id);
        if !self.g1846_train_obsolete(&t.id) {
            let mut t = t;
            t.owner = EntityId::none();
            self.depot.discarded.push(t);
        }
    }
}
