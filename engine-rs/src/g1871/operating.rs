//! The operating round (mechanisms B): `Engine::Round::Operating` with
//! G1871's step list — HunsletPurchaseTrain, Bankrupt, Exchange,
//! SpecialTrack, BuyCompany, Track, Token, Route, G1871's Dividend,
//! DiscardTrain, G1871's BuyTrain, BuyCompany (`blocks: true`) — and the
//! steps whose rules are the round's own here (the Hunslet's train purchase,
//! the bankruptcy, the Hunslet's sale, the run, the dividends);
//! docs/RUST_PORT_1817_1871_1846.md §13. Track and tokens (`track.rs`,
//! `tokens.rs`), trains and the emergency money (`trains.rs`) and routes
//! (`route.rs`) are in their own files.
//!
//! **The round** (Ruby `Round::Operating`): its entities are the operating
//! order at its creation (`G1871#operating_order`: the floated corporations
//! not closed by `Corporation#<=>`, the PEIR last); `setup` pays the
//! privates (`payout_companies`: the King's Mail to the PEIR, the Hunslet to
//! its owner), makes every operator's trains fresh and starts the first
//! operator; `start_operating` asks `finished?` before `skip_steps` (its log
//! line), which memoizes the active step (`@active_step ||=`) as Ruby's does;
//! `after_process` ends a turn when no step blocks; `recalculate_order`
//! after an emergency sale and a bankruptcy re-sorts the operators still to
//! come.
//!
//! **The Union Bank** presiding a corporation: its owner acts for it
//! (`acting_for_entity`); the Union Bank is a player for `owner.player?`.

use serde::{Deserialize, Serialize};

use crate::actions::{Action, DividendKind, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::shares::ub_id;
use super::split::HSE;
use super::stock::Pending;
use super::{err, Ent, RoundKind, RoundSt, Step, KM, PEIR};

/// One route of the Route step's `@round.routes` as the Dividend step reads
/// it (its revenue: the recorded one, or Ruby's price of it).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunRoute {
    pub train_id: String,
    pub revenue: i32,
}

/// The operating round's state: `Round::Operating`'s ivars and the round
/// state its steps declare (Tracker, Tokener, Route, Dividend, BuyTrain's
/// ivars and G1871's `bought_trains`, BuyCompany's).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OperSt {
    /// `@current_operator` (nil before the first `start_operating` and once
    /// the round is finished).
    pub current_operator: Option<String>,
    pub current_operator_acted: bool,
    // -- Tracker --
    pub num_laid_track: u32,
    pub upgraded_track: bool,
    pub num_upgraded_track: u32,
    pub laid_hexes: Vec<String>,
    // -- Tokener --
    pub tokened: bool,
    // -- Route / Dividend --
    pub routes: Vec<RunRoute>,
    pub extra_revenue: i32,
    // -- BuyTrain (Engine::Step::Train's ivars, G1871's round state) --
    pub last_share_sold_price: Option<i32>,
    pub last_share_issued_price: Option<i32>,
    pub corporations_sold: Vec<String>,
    /// `pdf_ub_emr_order`: the corporations the Union Bank sold this turn
    /// (the code shares `corporations_sold` between it and its owner).
    #[serde(default)]
    pub ub_corporations_sold: Vec<String>,
    /// G1871 BuyTrain `@round.bought_trains` (the operators that bought a
    /// depot train this round: the PEIR's one-train rule).
    pub bought_trains: Vec<String>,
    // -- BuyCompany --
    pub just_sold_company: Option<String>,
}

impl BaseGame {
    pub(crate) fn or71(&self) -> &OperSt {
        &self.r71().oper
    }
    pub(crate) fn or71m(&mut self) -> &mut OperSt {
        &mut self.r71m().oper
    }

    /// `@entities[@entity_index]` of the operating round.
    pub(crate) fn g1871_or_entity(&self) -> Option<String> {
        let r = self.r71();
        if r.kind != RoundKind::Operating {
            return None;
        }
        r.or_entities.get(r.entity_index).cloned()
    }

    pub(crate) fn g1871_corp_closed(&self, sym: &str) -> bool {
        self.corp_idx.get(sym).map_or(true, |&i| self.corporations[i].closed)
    }

    /// `acting_for_entity(corp)`: the player acting for a corporation (its
    /// president; the Union Bank's owner when the Union Bank presides).
    pub(crate) fn g1871_corp_player(&self, corp: &str) -> Option<u32> {
        let owner = self.g71().corps.get(corp)?.owner.clone();
        self.g1871_acting_for(&owner)
    }

    // -----------------------------------------------------------------------
    // The round
    // -----------------------------------------------------------------------

    /// G1871#operating_order: the floated corporations (`floated?` is sticky:
    /// asking sets it) not closed, by `Corporation#<=>`, the PEIR last.
    pub(crate) fn g1871_operating_order(&mut self) -> Vec<String> {
        let all = self.g71().corporations.clone();
        let mut v = Vec::new();
        for c in all {
            if self.corporations[self.g1871_ci(&c)].closed {
                continue;
            }
            if self.g1871_floated(&c) {
                v.push(c);
            }
        }
        v.sort_by(|a, b| match (a == PEIR, b == PEIR) {
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            _ => self.g1871_operating_cmp(a, b),
        });
        v
    }

    /// `new_operating_round(round_num)`: `@round_counter += 1` and
    /// `Round::Operating.new` (the entities, the steps and their setup).
    pub(crate) fn g1871_new_operating_round(&mut self, round_num: u8) {
        self.g71m().round_counter += 1;
        let order = self.g1871_operating_order();
        let mut r = RoundSt::new(RoundKind::Operating, round_num, Vec::new());
        r.or_entities = order;
        self.g71m().round = r;
    }

    /// Each step's `setup` (the round's constructor and `next_entity!`):
    /// Tracker's and Tokener's round state, BuyTrain's ivars.
    pub(crate) fn g1871_or_steps_setup(&mut self) {
        let o = self.or71m();
        o.num_laid_track = 0;
        o.num_upgraded_track = 0;
        o.upgraded_track = false;
        o.laid_hexes.clear();
        o.tokened = false;
        o.last_share_sold_price = None;
        o.last_share_issued_price = None;
        o.corporations_sold.clear();
        o.ub_corporations_sold.clear();
    }

    /// `finalize_round_setup` for the operating round: `at_start`, then
    /// Round::Operating#setup: the privates pay, every operator's trains are
    /// fresh, the first operator starts if any can act.
    pub(crate) fn g1871_operating_setup(&mut self) {
        self.r71m().at_start = true;
        self.or71m().current_operator = None;
        self.g1871_payout_companies(&[]);
        let ents = self.r71().or_entities.clone();
        for e in ents {
            let ci = self.g1871_ci(&e);
            for t in &mut self.corporations[ci].trains {
                t.operated = false;
            }
        }
        self.g1871_or_steps_setup();
        if self.g1871_or_any_to_act() {
            self.g1871_or_start_operating();
        }
    }

    /// `any_to_act?`.
    pub(crate) fn g1871_or_any_to_act(&self) -> bool {
        self.r71().or_entities.iter().any(|e| !self.g1871_corp_closed(e))
    }

    /// Round::Operating#start_operating: a closed entity is skipped; the
    /// operator is set, `finished?` asked (its log line: the memo), the
    /// steps skipped, and the turn ends at once if nothing blocks.
    pub(crate) fn g1871_or_start_operating(&mut self) {
        for _ in 0..64 {
            let Some(e) = self.g1871_or_entity() else { break };
            if self.g1871_corp_closed(&e) {
                if !self.g1871_or_advance() {
                    break;
                }
                continue;
            }
            self.or71m().current_operator = Some(e.clone());
            self.or71m().current_operator_acted = false;
            let _ = self.g1871_or_finished_mut();
            self.g1871_skip_steps();
            if !self.g1871_or_finished_mut() {
                break;
            }
            if !self.g1871_or_advance() {
                break;
            }
        }
    }

    /// `next_entity!` up to `start_operating`: false at the last entity; the
    /// closed entities are skipped; the steps unpass and set up.
    fn g1871_or_advance(&mut self) -> bool {
        loop {
            let r = self.r71();
            if r.entity_index + 1 >= r.or_entities.len() {
                return false;
            }
            self.r71m().entity_index += 1;
            let e = self.g1871_or_entity().unwrap_or_default();
            if !self.g1871_corp_closed(&e) {
                break;
            }
        }
        let n = self.r71().steps.len();
        for i in 0..n {
            let r = self.r71m();
            r.passed[i] = false;
            r.acted[i] = false;
        }
        self.g1871_or_steps_setup();
        true
    }

    /// `next_entity!` (Round::Operating).
    pub(crate) fn g1871_or_next_entity(&mut self) {
        if self.g1871_or_advance() {
            self.g1871_or_start_operating();
        }
    }

    /// Round::Operating#finished? (`!active_step || !any_to_act?`, the
    /// memoized active step).
    pub(crate) fn g1871_or_finished(&self) -> bool {
        self.g1871_active_step().is_none() || !self.g1871_or_any_to_act()
    }

    /// `finished?` with its side effect (`@current_operator = nil`).
    pub(crate) fn g1871_or_finished_mut(&mut self) -> bool {
        let f = self.g1871_or_finished();
        if f {
            self.or71m().current_operator = None;
        }
        f
    }

    /// Round::Operating#after_process.
    pub(crate) fn g1871_or_after_process(&mut self, action: &Action) -> Result<(), GameError> {
        let acting_corp = match self.g1871_entity(action.entity_id()) {
            Ent::Corp(c) => Some(c),
            Ent::Company(co) => self.g1871_co_idx(&co).and_then(|i| self.companies[i].owner.corp_sym().map(str::to_string)),
            _ => None,
        };
        if acting_corp.is_some() && acting_corp == self.or71().current_operator {
            self.or71m().current_operator_acted = true;
        }
        if self.g1871_active_step().is_some() {
            let Some(entity) = self.g1871_or_entity() else { return Ok(()) };
            let owner = self.g71().corps.get(&entity).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
            if owner.is_player() || owner.is_market() {
                return Ok(());
            }
        }
        if !self.finished {
            self.g1871_or_next_entity();
        }
        Ok(())
    }

    /// `recalculate_order`: the operators after the current one re-sorted by
    /// the operating order.
    pub(crate) fn g1871_or_recalculate_order(&mut self) {
        let idx = self.r71().entity_index;
        let ents = self.r71().or_entities.clone();
        if idx + 1 >= ents.len() {
            return;
        }
        let rest: Vec<String> = ents[idx + 1..].to_vec();
        let order = self.g1871_operating_order();
        let mut v: Vec<String> = ents[..=idx].to_vec();
        v.extend(order.into_iter().filter(|c| rest.contains(c)));
        self.r71m().or_entities = v;
    }

    /// Game::Base#close_companies_on_event!(entity, event): the companies
    /// whose `close` ability has that `when` and names the entity close (the
    /// concessions on their corporation's first operation).
    pub(crate) fn g1871_close_companies_on_event(&mut self, corp: &str, event: &str) {
        if event != "operated" {
            return;
        }
        let ml = self.g1871_mainline();
        let sl = self.g1871_shortline();
        for (co, c) in [("ML", ml), ("SL", sl)] {
            if c != corp {
                continue;
            }
            if self.g1871_co_idx(co).map_or(false, |i| !self.companies[i].closed) {
                self.g1871_close_company(co);
            }
        }
    }

    // -----------------------------------------------------------------------
    // The steps' dispatch
    // -----------------------------------------------------------------------

    /// The operating round's steps' `actions(entity)`.
    pub(crate) fn g1871_or_step_actions(&self, step: Step, ent: &Ent) -> Vec<&'static str> {
        match step {
            Step::HunsletPurchaseTrain => self.g1871_hunslet_actions(ent),
            Step::Bankrupt => match (ent, self.g1871_or_entity()) {
                (Ent::Corp(c), Some(e)) if *c == e => vec!["bankrupt"],
                _ => vec![],
            },
            Step::OrExchange | Step::SpecialTrack => vec![],
            Step::BuyCompany => self.g1871_buy_company_actions(ent, false),
            Step::BuyCompanyBlocks => self.g1871_buy_company_actions(ent, true),
            Step::Track => self.g1871_track_actions(ent),
            Step::Token => self.g1871_token_actions(ent),
            Step::Route => self.g1871_route_actions(ent),
            Step::Dividend => self.g1871_dividend_actions(ent),
            Step::DiscardTrain => match ent {
                Ent::Corp(c) if self.g1871_crowded_corps().contains(c) => vec!["discard_train"],
                _ => vec![],
            },
            Step::BuyTrain => self.g1871_buy_train_actions(ent),
            _ => vec![],
        }
    }

    /// The operating round's steps' `process_*`.
    pub(crate) fn g1871_or_step_process(&mut self, i: usize, ent: &Ent, action: &Action, pending: &Pending) -> Result<(), GameError> {
        let step = self.r71().steps[i];
        match (step, action) {
            (Step::HunsletPurchaseTrain, Action::PurchaseTrain { .. }) => self.g1871_hunslet_process(ent),
            (Step::Bankrupt, Action::Bankrupt { .. }) => self.g1871_bankrupt_process(ent),
            (Step::BuyCompany | Step::BuyCompanyBlocks, Action::BuyCompany { company_sym, price, .. }) => {
                self.g1871_buy_company_process(ent, company_sym, *price)
            }
            (_, Action::Pass { .. }) => {
                // Step::Base#process_pass
                self.g1871_step_pass(i);
                Ok(())
            }
            (Step::Track, Action::LayTile { hex_id, tile_id, rotation, .. }) => {
                self.g1871_track_process(i, ent, hex_id, tile_id, *rotation)
            }
            (Step::Token, Action::PlaceToken { hex_id, city_index, .. }) => {
                self.g1871_token_process(i, ent, hex_id, *city_index as usize)
            }
            (Step::Route, Action::RunRoutes { routes, extra_revenue, .. }) => {
                self.g1871_route_process(i, ent, routes, *extra_revenue)
            }
            (Step::Dividend, Action::Dividend { kind, .. }) => {
                let Ent::Corp(c) = ent else { return err("Dividend: not a corporation") };
                let c = c.clone();
                self.g1871_process_dividend(i, &c, kind.clone())
            }
            (Step::DiscardTrain, Action::DiscardTrain { train_name, .. }) => self.g1871_discard_process(ent, train_name),
            (Step::BuyTrain, Action::BuyTrain { .. }) => self.g1871_buy_train_process(i, ent, action),
            (Step::BuyTrain, Action::SellShares { corporation_sym, share_indices, .. }) => {
                self.g1871_ebuy_sell_process(ent, corporation_sym, share_indices, pending)
            }
            _ => err(format!("1871: {} cannot process {}", step.ruby_name(), action.action_type())),
        }
    }

    // -----------------------------------------------------------------------
    // G1871::Step::HunsletPurchaseTrain
    // -----------------------------------------------------------------------

    /// HunsletPurchaseTrain#can_purchase?(corp): the depot's first train, room
    /// (`trains.size`: obsolete trains count here), its price in cash.
    pub(crate) fn g1871_hunslet_can_purchase(&self, corp: &str) -> bool {
        let Some(t) = self.g1871_depot_trains().into_iter().next() else { return false };
        let c = &self.corporations[self.g1871_ci(corp)];
        (c.trains.len() as u32) < self.g1871_train_limit() && c.cash >= t.price
    }

    fn g1871_hunslet_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Company(co) = ent else { return vec![] };
        if co != HSE {
            return vec![];
        }
        let Some(cur) = self.g1871_or_entity() else { return vec![] };
        let Some(i) = self.g1871_co_idx(HSE) else { return vec![] };
        if self.companies[i].owner != EntityId::corporation(&cur) {
            return vec![];
        }
        if !self.g1871_hunslet_can_purchase(&cur) {
            return vec![];
        }
        vec!["purchase_train"]
    }

    /// HunsletPurchaseTrain#process_purchase_train: the Hunslet closes and its
    /// corporation buys the depot's first train at its price.
    fn g1871_hunslet_process(&mut self, ent: &Ent) -> Result<(), GameError> {
        let Ent::Company(co) = ent else { return err("1871: purchase_train needs the Hunslet") };
        let Some(i) = self.g1871_co_idx(co) else { return err(format!("1871: no company {co}")) };
        let Some(corp) = self.companies[i].owner.corp_sym().map(str::to_string) else {
            return err("1871: the Hunslet has no corporation");
        };
        if !self.g1871_hunslet_can_purchase(&corp) {
            return err(format!("{corp} can't purchase a train"));
        }
        let t = self.g1871_depot_trains().into_iter().next().unwrap();
        self.g1871_close_company(co);
        self.g1871_buy_train_from(&corp, &t.id, t.price, None)
    }

    // -----------------------------------------------------------------------
    // Engine::Step::Bankrupt
    // -----------------------------------------------------------------------

    /// Engine::Step::Bankrupt#process_bankrupt: `can_go_bankrupt?` (G1871's:
    /// never the Union Bank; a corporation the Union Bank presides counts
    /// its owner's and the Union Bank's buying power), the player's shares
    /// sold (`sell_bankrupt_shares`: each corporation in `Corporation#<=>`
    /// order, its largest sellable bundle by the memoized active step's
    /// `can_sell?` until none is), the order recalculated, the player's cash
    /// to the bank, `declare_bankrupt` (the game ends at once:
    /// GAME_END_CHECK `bankrupt: :immediate`).
    fn g1871_bankrupt_process(&mut self, ent: &Ent) -> Result<(), GameError> {
        let Ent::Corp(corp) = ent else { return err("Bankrupt: not a corporation") };
        let corp = corp.clone();
        let owner = self.g71().corps[&corp].owner.clone();
        let Some(pid) = self.g1871_acting_for(&owner) else { return err(format!("{corp} has no president")) };
        if self.g1871_emr_treasury_due(&corp) {
            // `pdf_emr_treasury_first` (7.6.4): bankrupt only once the
            // treasury's sale and the president's money fall short
            return err(format!("Cannot go bankrupt. {corp} must first sell its treasury shares (pdf_emr_treasury_first)."));
        }
        if !self.g1871_can_go_bankrupt(pid, &corp) {
            // Ruby's dead end (upstream #8831): the printed rules' money test
            if self.g1871_ub_bankrupt_once(pid, &corp) && self.g1871_emr_dead_end() {
                self.g71m().ruby_dead_ends.push(format!(
                    "{corp}: a forced train buy the Union Bank's owner can't pay, bankrupt by the printed rules' money \
                     test (Ruby's counts {corp}'s cash twice)"
                ));
            } else if self.g1871_bankrupt_raisable(pid, &corp) && self.g1871_ruby_stuck(true) {
                // Ruby's dead end, the treasury form (`trains.rs`
                // `g1871_treasury_sale_relief`) where even the treasury's
                // sale can't be made: what can be raised is short
                self.g71m().ruby_dead_ends.push(format!(
                    "{corp}: a forced train buy that can't be paid, bankrupt by the printed rules' money test (what \
                     can be raised; Ruby's counts an emergency issue its can_sell? refuses)"
                ));
            } else {
                return err(format!(
                "Cannot go bankrupt. {corp}'s cash plus the player's cash and sellable shares total {}, and the \
                 cheapest train in the Depot costs {}.",
                self.g1871_total_emr_buying_power(&EntityId::player(pid), &corp),
                self.g1871_min_depot_price()
                ));
            }
        }
        let me = EntityId::player(pid);
        for c in self.g1871_holder_corps_sorted(&me) {
            if self.g71().corps.get(&c).and_then(|x| x.price).is_none() {
                continue;
            }
            for _ in 0..100 {
                let best = self.g1871_sellable_bundles(&me, &c).into_iter().max_by_key(|b| self.g1871_bundle_price(b));
                let Some(b) = best else { break };
                self.g1871_sell_and_change_price(&b)?;
            }
        }
        self.g1871_or_recalculate_order();
        let cash = self.g1871_player_cash(pid);
        if cash != 0 {
            self.g1871_player_mut(pid).cash = 0;
            self.bank.cash += cash;
        }
        if self.players.iter().any(|p| p.id == pid && p.bankrupt) {
            return err("already bankrupt, cannot declare bankruptcy again");
        }
        self.g1871_player_mut(pid).bankrupt = true;
        Ok(())
    }

    /// `holder.shares_by_corporation(sorted: true)`'s corporations: the ones
    /// the holder holds certificates of, by `Corporation#<=>`.
    pub(crate) fn g1871_holder_corps_sorted(&self, holder: &EntityId) -> Vec<String> {
        let mut held: Vec<String> = Vec::new();
        for s in self.g71().shares.owned_by(holder) {
            if !held.contains(&s.corp) {
                held.push(s.corp.clone());
            }
        }
        held.sort_by(|a, b| self.g1871_operating_cmp(a, b));
        held
    }

    // -----------------------------------------------------------------------
    // Engine::Step::BuyCompany (the Hunslet)
    // -----------------------------------------------------------------------

    /// `purchasable_companies(entity)` (G1871: none for the PEIR): the
    /// player-owned companies without `no_buy` — the Hunslet.
    pub(crate) fn g1871_purchasable_companies(&self, corp: &str) -> Vec<String> {
        if corp == PEIR {
            return Vec::new();
        }
        let mut v = Vec::new();
        for co in &self.g71().companies {
            let Some(i) = self.g1871_co_idx(co) else { continue };
            let c = &self.companies[i];
            if c.closed || c.no_buy || co == KM || co.starts_with('P') {
                continue;
            }
            if c.owner.player_id().is_some() && co == HSE {
                v.push(co.clone());
            }
        }
        v
    }

    /// The phase's status (`@phase.status`).
    pub(crate) fn g1871_phase_status(&self, s: &str) -> bool {
        crate::title::g1871_data::phases().get(self.g71().phase_index).map_or(false, |p| p.status.contains(&s))
    }

    /// BuyCompany#can_buy_company?.
    pub(crate) fn g1871_can_buy_company(&self, corp: &str) -> bool {
        if self.g1871_or_entity().as_deref() != Some(corp) || !self.g1871_phase_status("can_buy_companies") {
            return false;
        }
        let comps = self.g1871_purchasable_companies(corp);
        if comps.is_empty() {
            return false;
        }
        let cash = self.corporations[self.g1871_ci(corp)].cash;
        comps.iter().any(|co| self.g1871_company_min_price(co) <= cash)
    }

    /// The company's `min_price` / `max_price` (the Hunslet: $1 .. $200).
    pub(crate) fn g1871_company_min_price(&self, co: &str) -> i32 {
        crate::title::g1871_data::COMPANY_EXTRA.iter().find(|c| c.0 == co).and_then(|c| c.2).unwrap_or(1)
    }
    pub(crate) fn g1871_company_max_price(&self, co: &str) -> i32 {
        crate::title::g1871_data::COMPANY_EXTRA
            .iter()
            .find(|c| c.0 == co)
            .and_then(|c| c.3)
            .unwrap_or_else(|| self.g1871_company_value(co))
    }

    /// `@game.abilities(corp, passive_ok: false)` while the corporation
    /// operates: the Hunslet's `purchase_train` (`owning_corp_or_turn`) when
    /// it owns the open Hunslet (the owner's companies' exchanges are
    /// `owning_player_sr_turn`, never now).
    fn g1871_corp_has_active_ability(&self, corp: &str) -> bool {
        self.or71().current_operator.as_deref() == Some(corp)
            && self.g1871_corp_owns_company(corp, HSE)
            && self.g1871_co_idx(HSE).map_or(false, |i| !self.companies[i].closed)
    }

    /// BuyCompany#actions (`blocks`: the second, blocking one).
    fn g1871_buy_company_actions(&self, ent: &Ent, blocks: bool) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1871_can_buy_company(c) {
            return if blocks { vec!["buy_company", "pass"] } else { vec!["buy_company"] };
        }
        if blocks && self.g1871_corp_has_active_ability(c) {
            return vec!["pass"];
        }
        vec![]
    }

    /// BuyCompany#process_buy_company: the company must be the player's
    /// (`company_sellable`), the price within $1 .. its max; it moves to the
    /// corporation, which pays its owner.
    fn g1871_buy_company_process(&mut self, ent: &Ent, co: &str, price: i32) -> Result<(), GameError> {
        let Ent::Corp(corp) = ent else { return err("BuyCompany: not a corporation") };
        let corp = corp.clone();
        if !self.g1871_purchasable_companies(&corp).iter().any(|c| c == co) {
            // (Ruby would sell any company a player owns, no_buy or not)
            return err(format!("1871: {co} cannot be bought"));
        }
        let Some(i) = self.g1871_co_idx(co) else { return err(format!("1871: no company {co}")) };
        let owner = self.companies[i].owner.clone();
        if owner.is_corporation() {
            return err(format!("Cannot buy {co} from {}", owner.0));
        }
        let (min, max) = (self.g1871_company_min_price(co), self.g1871_company_max_price(co));
        if price < min || price > max {
            return err(format!("Price must be between ${min} and ${max}"));
        }
        self.companies[i].owner = EntityId::corporation(&corp);
        if let Some(p) = owner.player_id() {
            if let Some(v) = self.g71m().player_companies.get_mut(&p) {
                v.retain(|c| c != co);
            }
        }
        self.or71m().just_sold_company = Some(co.to_string());
        self.g71m().corp_companies.entry(corp.clone()).or_default().push(co.to_string());
        self.g1871_spend(&EntityId::corporation(&corp), &owner, price, None)
    }

    // -----------------------------------------------------------------------
    // Engine::Step::Route
    // -----------------------------------------------------------------------

    /// `route_trains` (`runnable_trains`: the trains not yet run).
    pub(crate) fn g1871_route_trains(&self, corp: &str) -> Vec<crate::entities::Train> {
        self.corporations[self.g1871_ci(corp)].trains.iter().filter(|t| !t.operated).cloned().collect()
    }

    fn g1871_route_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1871_or_entity().as_deref() != Some(c.as_str()) {
            return vec![];
        }
        if self.g1871_route_trains(c).is_empty() || !self.g1871_route_available(c) {
            return vec![];
        }
        vec!["run_routes"]
    }

    /// Route#process_run_routes: each train the corporation's, once, not yet
    /// run; the recorded revenue (Ruby keeps it), or Ruby's price of a route
    /// stored without one (`route.rs`).
    fn g1871_route_process(
        &mut self,
        i: usize,
        ent: &Ent,
        routes: &[crate::actions::RouteData],
        extra_revenue: i32,
    ) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Route: not a corporation") };
        let c = c.clone();
        let priced = if routes.iter().any(|r| r.revenue.is_none()) {
            Some(super::route::price_recorded(self, &c, routes)?)
        } else {
            None
        };
        let ci = self.g1871_ci(&c);
        let mut seen: Vec<String> = Vec::new();
        let mut run = Vec::new();
        for (ri, r) in routes.iter().enumerate() {
            let Some(t) = self.corporations[ci].trains.iter().find(|t| t.id == r.train_name) else {
                return err(format!("Cannot run another corporation's train {}. refresh", r.train_name));
            };
            if seen.contains(&t.id) {
                return err("Cannot run train twice");
            }
            if t.operated {
                return err("Cannot run train that operated");
            }
            seen.push(t.id.clone());
            let revenue = match (&priced, r.revenue) {
                (Some(p), _) => p[ri],
                (None, Some(v)) => v,
                (None, None) => 0,
            };
            run.push(RunRoute { train_id: t.id.clone(), revenue });
        }
        self.or71m().routes = run;
        self.or71m().extra_revenue = extra_revenue;
        self.r71m().passed[i] = true;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // G1871::Step::Dividend (Engine's with HalfPay)
    // -----------------------------------------------------------------------

    /// `total_revenue`.
    pub(crate) fn g1871_total_revenue(&self) -> i32 {
        self.or71().routes.iter().map(|r| r.revenue).sum::<i32>() + self.or71().extra_revenue
    }

    fn g1871_dividend_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1871_or_entity().as_deref() != Some(c.as_str()) || self.g1871_total_revenue() == 0 {
            return vec![];
        }
        vec!["dividend"]
    }

    /// The dividend kinds a corporation may choose (the PEIR's three).
    pub(crate) fn g1871_dividend_types(&self, corp: &str) -> Vec<DividendKind> {
        if corp == PEIR {
            vec![DividendKind::Payout, DividendKind::Half, DividendKind::Withhold]
        } else {
            vec![DividendKind::Payout, DividendKind::Withhold]
        }
    }

    /// Dividend#skip!: a withhold.
    pub(crate) fn g1871_dividend_skip(&mut self, i: usize) -> Result<(), GameError> {
        let Some(c) = self.g1871_or_entity() else {
            self.r71m().passed[i] = true;
            return Ok(());
        };
        self.g1871_process_dividend(i, &c, DividendKind::Withhold)
    }

    /// Dividend#pass!: on the corporation's first operation its concession
    /// closes (`close_companies_on_event!(entity, 'operated')`).
    pub(crate) fn g1871_dividend_pass(&mut self, i: usize) {
        if let Some(c) = self.g1871_or_entity() {
            if self.g71().corps.get(&c).map_or(false, |cs| cs.op_history.len() == 1) {
                self.g1871_close_companies_on_event(&c, "operated");
            }
        }
        self.r71m().passed[i] = true;
    }

    /// `payout_per_share` (the PEIR rounds up over its shares left; the
    /// others pay revenue / total shares, a float).
    fn g1871_payout_per_share(&self, corp: &str, revenue: i32) -> f64 {
        if corp == PEIR {
            let n = self.g71().peir_shares.len().max(1) as f64;
            return (revenue as f64 / n).ceil();
        }
        let ts = self.g71().shares.total_shares(corp).max(1);
        revenue as f64 / ts as f64
    }

    /// G1871 Dividend#process_dividend.
    pub(crate) fn g1871_process_dividend(&mut self, i: usize, corp: &str, kind: DividendKind) -> Result<(), GameError> {
        if !self.g1871_dividend_types(corp).contains(&kind) {
            return err(format!("{corp} cannot pay {}", kind.as_str()));
        }
        let revenue = self.g1871_total_revenue();
        let routes_revenue: i32 = self.or71().routes.iter().map(|r| r.revenue).sum();
        let (to_corp, per_share) = match kind {
            DividendKind::Withhold => (revenue, 0.0),
            DividendKind::Payout => (0, self.g1871_payout_per_share(corp, revenue)),
            DividendKind::Half => {
                let w = (revenue as f64 / 2.0).ceil() as i32;
                (w, self.g1871_payout_per_share(corp, revenue - w))
            }
        };
        // operating_history[[turn, round]]
        let key = (self.turn, self.r71().round_num);
        {
            let cs = self.g71m().corps.get_mut(corp).unwrap();
            if !cs.op_history.contains(&key) {
                cs.op_history.push(key);
            }
            cs.operated = true;
        }
        let ci = self.g1871_ci(corp);
        let ids: Vec<String> = self.corporations[ci].trains.iter().map(|t| t.id.clone()).collect();
        for t in &mut self.corporations[ci].trains {
            t.operated = true;
        }
        for id in ids {
            self.g1871_mark_ever_operated(&id);
        }
        self.g1871_rust_obsolete_trains(corp);
        self.or71m().routes.clear();
        self.or71m().extra_revenue = 0;
        if to_corp > 0 {
            self.g1871_spend(&EntityId::bank(), &EntityId::corporation(corp), to_corp, None)?;
        }
        if per_share > 0.0 {
            self.g1871_payout_shares(corp, revenue - to_corp)?;
        }
        // share_price_change(entity, revenue - payout[:corporation])
        let paid = revenue - to_corp;
        if self.g71().corps[corp].price.is_some() {
            if paid == 0 {
                self.g1871_move_left(corp);
            } else if paid == routes_revenue {
                self.g1871_move_right(corp);
            }
        }
        self.g1871_dividend_pass(i);
        Ok(())
    }

    /// G1871 Dividend#payout_shares: at $400 every share pays $40 more; each
    /// player (the Union Bank among them) gets `(buyable shares' percent /
    /// share percent) × per share` rounded up, and the corporation its
    /// treasury's and the market's.
    fn g1871_payout_shares(&mut self, corp: &str, revenue: i32) -> Result<(), GameError> {
        let mut revenue = revenue;
        if self.g1871_price(corp) == Some(400) {
            revenue += 40 * self.g71().shares.total_shares(corp);
        }
        let per_share = self.g1871_payout_per_share(corp, revenue);
        let sp = self.g1871_share_percent(corp);
        if sp == 0 {
            return Ok(());
        }
        let num_of = |g: &BaseGame, holder: &EntityId| -> i32 {
            let pct: i32 = g
                .g71()
                .shares
                .shares_of(holder, corp)
                .iter()
                .filter(|&&i| g.g71().shares.all[i].buyable)
                .map(|&i| g.g71().shares.all[i].percent)
                .sum();
            pct / sp
        };
        let mut payees: Vec<EntityId> = self.players.iter().map(|p| EntityId::player(p.id)).collect();
        payees.push(ub_id());
        payees.extend(self.g71().corporations.iter().map(|c| EntityId::corporation(c)));
        for h in payees {
            let n = if h == EntityId::corporation(corp) {
                num_of(self, &h) as f64 * per_share
            } else if h.is_corporation() {
                0.0
            } else {
                num_of(self, &h) as f64 * per_share
            };
            let mut amount = n.ceil() as i32;
            if h == EntityId::corporation(corp) {
                // corporation_dividends: its treasury's and the market's
                amount += (num_of(self, &EntityId::market()) as f64 * per_share).ceil() as i32;
            }
            if amount != 0 {
                self.g1871_spend(&EntityId::bank(), &h, amount, None)?;
            }
        }
        Ok(())
    }

    /// The market's move left (`TwoDimensionalMovement#left`).
    pub(crate) fn g1871_move_left(&mut self, corp: &str) {
        if let Some(at) = self.g71().corps.get(corp).and_then(|c| c.price) {
            let to = self.g1871_left(at);
            self.g1871_market_move(corp, to);
        }
    }

    /// The market's move right (`TwoDimensionalMovement#right`).
    pub(crate) fn g1871_move_right(&mut self, corp: &str) {
        if let Some(at) = self.g71().corps.get(corp).and_then(|c| c.price) {
            let to = self.g1871_right(at);
            self.g1871_market_move(corp, to);
        }
    }
}
