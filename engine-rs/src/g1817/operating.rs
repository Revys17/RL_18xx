//! The operating round: a port of `G1817::Round::Operating` (on
//! `Engine::Round::Operating`) and of the steps whose rules are the round's
//! own — `G1817::Step::Loan`, `Engine::Step::Route`, `G1817::Step::Dividend`
//! (on Engine's Dividend and HalfPay) — plus the interest
//! (`InterestOnLoans#pay_interest!` as `G1817::Round::Operating#pay_interest!`
//! drives it), `payout_companies` and the export at each operating round's
//! end (docs/RUST_PORT_1817_1871_1846.md §1.2 mechanisms 3, 6, 7, 8).
//! Track, tokens, trains and the cash crisis are in their own files.
//!
//! Round order (Ruby): `setup` pays the companies, marks every train
//! unoperated and starts the first corporation; a corporation's turn ends
//! when no step blocks (`after_process` → `next_entity!`), its steps then
//! unpass and set up for the next one. After EVERY action of the turn
//! `after_process` sets the cash-crisis player to the operator's president,
//! pays the operator's interest once its BuyTrain step has passed (taking
//! loans automatically while short; a corporation that still can't pay
//! liquidates and its president pays, possibly into a cash crisis), and
//! liquidates an operator left with no train when nothing blocks.

use serde::{Deserialize, Serialize};

use crate::actions::{Action, DividendKind, GameError, RouteData};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::{err, Ent, RoundKind, Step};

/// One route of the Route step's `@round.routes` as the Dividend step
/// reads it.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunRoute {
    pub train_id: String,
    pub revenue: i32,
}

/// The operating round's state: `G1817::Round::Operating`'s ivars and the
/// round state its steps share (Tracker, Tokener, Route, Dividend), and the
/// steps' own ivars (Loan, BuyTrain, CashCrisis).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OperSt {
    /// `@current_operator` (nil once the round is finished).
    pub current_operator: Option<String>,
    pub current_operator_acted: bool,
    /// `@cash_crisis_player`.
    pub cash_crisis_player: Option<u32>,
    /// `@paid_loans` (the corporations whose interest this round paid).
    pub paid_loans: Vec<String>,
    // -- Tracker round state --
    pub num_laid_track: u32,
    pub upgraded_track: bool,
    pub num_upgraded_track: u32,
    pub laid_hexes: Vec<String>,
    // -- Tokener --
    pub tokened: bool,
    // -- Route / Dividend --
    pub routes: Vec<RunRoute>,
    pub extra_revenue: i32,
    // -- Loan step --
    pub after_payoff_loan: bool,
    // -- BuyTrain (Engine::Step::Train) --
    pub last_share_sold_price: Option<i32>,
    pub corporations_sold: Vec<String>,
    // -- CashCrisis --
    pub crisis_active: Option<u32>,
}

impl BaseGame {
    pub(crate) fn or17(&self) -> &OperSt {
        &self.r17().oper
    }
    pub(crate) fn or17m(&mut self) -> &mut OperSt {
        &mut self.r17m().oper
    }

    /// `@entities[@entity_index]` of the operating round.
    pub(crate) fn g1817_or_entity(&self) -> Option<String> {
        let r = self.r17();
        if r.kind != RoundKind::Operating {
            return None;
        }
        r.entities.get(r.entity_index).cloned()
    }

    /// Ruby `Corporation#player` (the president when a player presides).
    pub(crate) fn g1817_corp_player(&self, corp: &str) -> Option<u32> {
        self.g1817_corp_owner(corp).player_id()
    }

    // -----------------------------------------------------------------------
    // Round::Operating
    // -----------------------------------------------------------------------

    /// game.rb `operating_round` (after `@interest_fixed`): each company
    /// with a `revenue_change` (`when: 'has_train'`) owned by a corporation
    /// pays its revenue only while that corporation has a train.
    pub(crate) fn g1817_or_revenue_change(&mut self) {
        let fam = self.fam17();
        let order = self.g17().companies.clone();
        for sym in order {
            let Some(i) = self.g1817_co_idx(&sym) else { continue };
            if self.companies[i].closed || self.companies[i].owner.is_none() {
                continue;
            }
            let Some(corp) = self.companies[i].owner.corp_sym().map(str::to_string) else { continue };
            for a in super::abilities::abilities_of(fam.company_abilities, &sym) {
                if a.kind != "revenue_change" || a.when != "has_train" {
                    continue;
                }
                let has_train = !self.corporations[self.g1817_ci(&corp)].trains.is_empty();
                self.companies[i].revenue = if has_train { a.revenue } else { 0 };
            }
        }
    }

    /// `G1817::Round::Operating#setup`: `@paid_loans = {}`; payout_companies;
    /// every operator's trains unoperated; `after_setup` (start operating if
    /// any corporation is to act).
    pub(crate) fn g1817_or_setup(&mut self) {
        self.or17m().paid_loans.clear();
        self.g1817_payout_companies();
        let ents = self.r17().entities.clone();
        for c in &ents {
            let ci = self.g1817_ci(c);
            for t in &mut self.corporations[ci].trains {
                t.operated = false;
            }
        }
        // Round::Base#initialize ran each step's setup (Tracker, Tokener,
        // Loan, Train).
        self.g1817_or_steps_setup();
        if self.g1817_or_any_to_act() {
            self.g1817_or_start_operating();
        }
    }

    /// Game::Base#payout_companies (`companies_to_payout`: owned, revenue
    /// positive; the bank pays each owner).
    pub(crate) fn g1817_payout_companies(&mut self) {
        let order = self.g17().companies.clone();
        for sym in order {
            let Some(i) = self.g1817_co_idx(&sym) else { continue };
            let c = &self.companies[i];
            // (a bankrupt player's private in the open market pays nobody: rules 7.4)
            if c.closed || c.owner.is_none() || c.owner.is_market() || c.revenue <= 0 {
                continue;
            }
            let (owner, rev) = (c.owner.clone(), c.revenue);
            self.g1817_spend(&EntityId::bank(), rev, &owner);
        }
    }

    /// `any_to_act?` (no 1817 corporation closes).
    fn g1817_or_any_to_act(&self) -> bool {
        self.r17().entities.iter().any(|c| !self.corporations[self.g1817_ci(c)].closed)
    }

    /// Each step's `setup` (Tracker, Tokener, Loan, Train), as Round::Base's
    /// constructor and `next_entity!` call them.
    fn g1817_or_steps_setup(&mut self) {
        let o = self.or17m();
        o.num_laid_track = 0;
        o.num_upgraded_track = 0;
        o.upgraded_track = false;
        o.laid_hexes.clear();
        o.tokened = false;
        o.after_payoff_loan = false;
        o.last_share_sold_price = None;
        o.corporations_sold.clear();
    }

    /// `G1817::Round::Operating#start_operating`: a corporation in the
    /// liquidation cell is skipped (bankruptcy put it there), else the base:
    /// the operator set, `skip_steps`, and its turn ends at once if nothing
    /// blocks.
    pub(crate) fn g1817_or_start_operating(&mut self) {
        for _ in 0..256 {
            let Some(c) = self.g1817_or_entity() else { return };
            if self.g1817_cell(&c).map_or(false, |x| x.liquidation()) {
                if !self.g1817_or_advance() {
                    return;
                }
                continue;
            }
            if self.corporations[self.g1817_ci(&c)].closed {
                if !self.g1817_or_advance() {
                    return;
                }
                continue;
            }
            self.or17m().current_operator = Some(c.clone());
            self.or17m().current_operator_acted = false;
            self.g1817_skip_steps();
            if !self.g1817_or_finished_peek() {
                return;
            }
            // after_end_of_turn (a no-op) ; next_entity!
            if !self.g1817_or_advance() {
                return;
            }
        }
    }

    /// `next_entity!` up to `start_operating`: false at the last entity
    /// (the round is then over). The steps unpass and set up.
    fn g1817_or_advance(&mut self) -> bool {
        let r = self.r17();
        if r.entity_index + 1 >= r.entities.len() {
            return false;
        }
        self.r17m().entity_index += 1;
        let n = self.r17().steps.len();
        for i in 0..n {
            let r = self.r17m();
            r.passed[i] = false;
            r.acted[i] = false;
        }
        self.g1817_or_steps_setup();
        true
    }

    /// `next_entity!` (from `after_process`).
    pub(crate) fn g1817_or_next_entity(&mut self) {
        if self.g1817_or_advance() {
            self.g1817_or_start_operating();
        }
    }

    /// `Round::Operating#finished?` without its side effect.
    fn g1817_or_finished_peek(&self) -> bool {
        self.g1817_active_step().is_none() || !self.g1817_or_any_to_act()
    }

    /// `Round::Operating#finished?` (clears `@current_operator` when true).
    pub(crate) fn g1817_or_finished(&self) -> bool {
        self.g1817_or_finished_peek()
    }

    /// `G1817::Round::Operating#after_process` + `Round::Operating#after_process`.
    pub(crate) fn g1817_or_after_process(&mut self, action: &Action) -> Result<(), GameError> {
        let Some(entity) = self.g1817_or_entity() else { return Ok(()) };
        self.or17m().cash_crisis_player = self.g1817_corp_player(&entity);
        self.g1817_pay_interest(&entity)?;
        let current = self.or17().current_operator.clone();
        if self.g1817_active_step().is_none()
            && current.as_deref() == Some(entity.as_str())
            && self.corporations[self.g1817_ci(&entity)].trains.is_empty()
        {
            self.g1817_liquidate(&entity);
        }
        // Round::Operating#after_process
        let acting_corp = match self.g1817_entity(action.entity_id()) {
            Ent::Corp(c) => Some(c),
            Ent::Company(co) => self.g1817_co_idx(&co).and_then(|i| self.companies[i].owner.corp_sym().map(str::to_string)),
            Ent::Player(_) => None,
        };
        if acting_corp.is_some() && acting_corp == self.or17().current_operator {
            self.or17m().current_operator_acted = true;
        }
        if self.g1817_active_step().is_some() {
            // `return if entity.owner&.player? || entity.receivership?`
            let owner = self.g1817_corp_owner(&entity);
            if owner.is_player() || owner.is_market() {
                return Ok(());
            }
        }
        if !self.finished {
            self.g1817_or_next_entity();
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Interest (InterestOnLoans, G1817)
    // -----------------------------------------------------------------------

    /// G1817#interest_owed: the fixed rate on the corporation's loans, + $10
    /// for the Loan Shark.
    pub(crate) fn g1817_interest_owed(&self, corp: &str) -> i32 {
        let n = self.g17().corps.get(corp).map_or(0, |c| c.loans.len()) as i32;
        let mut owed = self.g1817_interest_rate() * n * self.fam17().loan_value / 100;
        if self.g1817_owns_company(corp, "P12") && self.g1817_volatility() {
            owed += 10;
        }
        owed
    }

    /// Whether corporation `corp` owns the open company `sym`.
    pub(crate) fn g1817_owns_company(&self, corp: &str, sym: &str) -> bool {
        self.g1817_co_idx(sym).map_or(false, |i| {
            !self.companies[i].closed && self.companies[i].owner == EntityId::corporation(corp)
        })
    }

    /// `G1817::Round::Operating#pay_interest!`: once per corporation and
    /// round, after its BuyTrain step passed. InterestOnLoans#pay_interest!
    /// takes the bank's loans while the corporation is short (up to its
    /// maximum); a corporation that still can't pay liquidates, gives its
    /// cash to its president, and the president pays the interest
    /// (`check_cash: false`: possibly into a cash crisis).
    pub(crate) fn g1817_pay_interest(&mut self, corp: &str) -> Result<(), GameError> {
        if self.or17().paid_loans.iter().any(|c| c == corp) {
            return Ok(());
        }
        let Some(bt) = self.r17().step_index(Step::BuyTrain) else { return Ok(()) };
        if !self.r17().passed[bt] {
            return Ok(());
        }
        self.or17m().paid_loans.push(corp.to_string());
        if self.g1817_interest_owed(corp) == 0 {
            return Ok(());
        }
        // InterestOnLoans#pay_interest!
        let mut owed = self.g1817_interest_owed(corp);
        loop {
            let cash = self.corporations[self.g1817_ci(corp)].cash;
            let n = self.g17().corps.get(corp).map_or(0, |c| c.loans.len());
            if owed > cash && !self.g17().loans.is_empty() && n < self.g1817_maximum_loans(corp) {
                self.g1817_take_loan(corp)?;
                owed = self.g1817_interest_owed(corp);
            } else {
                break;
            }
        }
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        if owed <= cash {
            if owed > 0 {
                self.g1817_spend(&EntityId::corporation(corp), owed, &EntityId::bank());
            }
            return Ok(());
        }
        // cannot pay: liquidation, the cash to the president, who pays
        let owner = self.g1817_corp_owner(corp);
        self.g1817_liquidate(corp);
        let cash = self.corporations[self.g1817_ci(corp)].cash;
        if cash > 0 {
            self.g1817_spend(&EntityId::corporation(corp), cash, &owner);
        }
        self.g1817_spend(&owner, owed, &EntityId::bank());
        Ok(())
    }

    // -----------------------------------------------------------------------
    // G1817::Step::Loan
    // -----------------------------------------------------------------------

    fn g1817_loan_can_payoff(&self, corp: &str) -> bool {
        self.or17().paid_loans.iter().any(|c| c == corp)
            && self.g17().corps.get(corp).map_or(false, |c| !c.loans.is_empty())
            && self.corporations[self.g1817_ci(corp)].cash >= self.fam17().loan_value
            && !self.or17().after_payoff_loan
    }

    /// Loan#blocks?: a payoff possible, or (interest paid) a loan to take.
    pub(crate) fn g1817_loan_blocks(&self) -> bool {
        let Some(c) = self.g1817_or_entity() else { return false };
        self.g1817_loan_can_payoff(&c) || (self.or17().paid_loans.contains(&c) && self.g1817_can_take_loan(&c))
    }

    pub(crate) fn g1817_loan_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1817_or_entity().as_deref() != Some(c.as_str()) {
            return vec![];
        }
        let mut a = Vec::new();
        if self.g1817_loan_can_payoff(c) {
            a.push("payoff_loan");
        }
        if self.g1817_can_take_loan(c) {
            a.push("take_loan");
        }
        if self.g1817_loan_blocks() {
            a.push("pass");
        }
        a
    }

    pub(crate) fn g1817_loan_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Loan: not a corporation") };
        let c = c.clone();
        match action {
            Action::TakeLoan { .. } => {
                if self.or17().paid_loans.contains(&c) {
                    self.or17m().after_payoff_loan = true;
                }
                self.g1817_take_loan(&c)
            }
            Action::PayoffLoan { .. } => self.g1817_payoff_loan(&c, true),
            Action::Pass { .. } => {
                self.r17m().passed[i] = true;
                Ok(())
            }
            _ => err(format!("Loan cannot process {}", action.action_type())),
        }
    }

    // -----------------------------------------------------------------------
    // Engine::Step::Route
    // -----------------------------------------------------------------------

    /// `route_trains` (`runnable_trains`: the trains not yet run).
    pub(crate) fn g1817_route_trains(&self, corp: &str) -> Vec<crate::entities::Train> {
        self.corporations[self.g1817_ci(corp)].trains.iter().filter(|t| !t.operated).cloned().collect()
    }

    pub(crate) fn g1817_route_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1817_or_entity().as_deref() != Some(c.as_str()) {
            return vec![];
        }
        if self.g1817_route_trains(c).is_empty() || !self.g1817_route_available(c) {
            return vec![];
        }
        vec!["run_routes"]
    }

    pub(crate) fn g1817_route_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Route: not a corporation") };
        let Action::RunRoutes { routes, extra_revenue, .. } = action else {
            return err(format!("Route cannot process {}", action.action_type()));
        };
        let c = c.clone();
        let priced = if routes.iter().any(|r| r.revenue.is_none()) {
            Some(self.g1817_price_recorded_routes(&c, routes)?)
        } else {
            None
        };
        let ci = self.g1817_ci(&c);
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
        self.or17m().routes = run;
        self.or17m().extra_revenue = *extra_revenue;
        self.r17m().passed[i] = true;
        Ok(())
    }

    /// The recorded routes of a `run_routes` without revenue, priced as Ruby
    /// prices them (`Route#revenue`; see `route.rs`).
    fn g1817_price_recorded_routes(&self, corp: &str, routes: &[RouteData]) -> Result<Vec<i32>, GameError> {
        super::route::price_recorded(self, corp, routes)
    }

    // -----------------------------------------------------------------------
    // G1817::Step::Dividend (Engine::Step::Dividend + HalfPay)
    // -----------------------------------------------------------------------

    /// `total_revenue` (routes + extra revenue).
    pub(crate) fn g1817_total_revenue(&self) -> i32 {
        self.or17().routes.iter().map(|r| r.revenue).sum::<i32>() + self.or17().extra_revenue
    }

    pub(crate) fn g1817_dividend_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1817_or_entity().as_deref() != Some(c.as_str()) || self.g1817_total_revenue() == 0 {
            return vec![];
        }
        vec!["dividend"]
    }

    pub(crate) fn g1817_dividend_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Dividend: not a corporation") };
        let Action::Dividend { kind, .. } = action else {
            return err(format!("Dividend cannot process {}", action.action_type()));
        };
        let c = c.clone();
        self.g1817_process_dividend(i, &c, kind.clone())
    }

    /// Dividend#skip!: a withhold.
    pub(crate) fn g1817_dividend_skip(&mut self, i: usize) {
        if let Some(c) = self.g1817_or_entity() {
            let _ = self.g1817_process_dividend(i, &c, DividendKind::Withhold);
        } else {
            self.r17m().passed[i] = true;
        }
    }

    /// (withheld, per share) of a dividend kind; the withheld part is a
    /// float for a 2-share corporation's half pay (`revenue / 2.0`).
    fn g1817_payout_of(&self, corp: &str, kind: &DividendKind, revenue: i32) -> (f64, f64) {
        let total = self.g17().shares.total_shares(corp).max(1);
        match kind {
            DividendKind::Payout => (0.0, revenue as f64 / total as f64),
            DividendKind::Withhold => (revenue as f64, 0.0),
            DividendKind::Half => {
                let w = if total == 2 { revenue as f64 / 2.0 } else { (super::shares::ruby_div(super::shares::ruby_div(revenue, 2), total) * total) as f64 };
                (w, (revenue as f64 - w) / total as f64)
            }
        }
    }

    /// Dividend#process_dividend.
    pub(crate) fn g1817_process_dividend(&mut self, i: usize, corp: &str, kind: DividendKind) -> Result<(), GameError> {
        let revenue = self.g1817_total_revenue();
        let (withheld, per_share) = self.g1817_payout_of(corp, &kind, revenue);
        // operating_history (operated?), the trains operated
        if let Some(cs) = self.g17m().corps.get_mut(corp) {
            cs.operated = true;
        }
        let ci = self.g1817_ci(corp);
        for t in &mut self.corporations[ci].trains {
            t.operated = true;
        }
        // rust_obsolete_trains!
        self.g1817_rust_obsolete_trains(corp);
        self.or17m().routes.clear();
        self.or17m().extra_revenue = 0;
        // payout_corporation (Spender#spend truncates: `cash.to_i`)
        let to_corp = withheld as i32;
        if withheld > 0.0 {
            self.g1817_spend(&EntityId::bank(), to_corp, &EntityId::corporation(corp));
        }
        let distributed = revenue as f64 - withheld;
        if per_share > 0.0 {
            self.g1817_payout_shares(corp, per_share);
        }
        self.g1817_dividend_price_change(corp, distributed);
        self.r17m().passed[i] = true;
        Ok(())
    }

    /// Dividend#payout_shares: every player and corporation is paid
    /// `(num_shares_of(ceil: false) * per_share).ceil` (a short pays it); a
    /// corporation's treasury shares pay the corporation (incremental). The
    /// pool is paid nothing.
    fn g1817_payout_shares(&mut self, corp: &str, per_share: f64) {
        let sp = self.g17().shares.share_percent(corp);
        if sp == 0 {
            return;
        }
        let mut payees: Vec<EntityId> = self.players.iter().map(|p| EntityId::player(p.id)).collect();
        payees.extend(self.corporations.iter().map(|c| EntityId::corporation(&c.sym)));
        for h in payees {
            let pct = self.g1817_percent_of(&h, corp);
            if pct == 0 {
                continue;
            }
            let amount = ((pct as f64 / sp as f64) * per_share).ceil() as i32;
            if amount != 0 {
                self.g1817_spend(&EntityId::bank(), amount, &h);
            }
        }
    }

    /// G1817 Dividend#share_price_change + Dividend#change_share_price: no
    /// distribution moves left; at least the price (the acquisition cells
    /// count as $40) right once, at least twice the price right twice.
    fn g1817_dividend_price_change(&mut self, corp: &str, distributed: f64) {
        let Some(cell) = self.g1817_cell(corp).cloned() else { return };
        let price = if cell.acquisition() { 40 } else { cell.price };
        if distributed <= 0.0 {
            self.g1817_move_left(corp);
            return;
        }
        let mut times = 0;
        if distributed >= price as f64 {
            times = 1;
        }
        if distributed >= (price * 2) as f64 {
            times = 2;
        }
        for _ in 0..times {
            self.g1817_move_right(corp);
        }
    }

    // -----------------------------------------------------------------------
    // The operating round's end
    // -----------------------------------------------------------------------

    /// G1817#or_round_finished: while 2s are the depot's next train all of
    /// them are exported, otherwise one train (each as if bought). An
    /// exported train stays the depot's until it rusts (`exported_trains`).
    pub(crate) fn g1817_or_round_finished(&mut self) {
        let Some(first) = self.depot.trains.first().cloned() else { return };
        if first.name == "2" {
            while self.depot.trains.first().map_or(false, |t| t.name == "2") {
                let t = self.depot.trains[0].clone();
                self.g1817_export_train(&t);
            }
        } else {
            self.g1817_export_train(&first);
        }
    }

    /// Depot#export!'s one train: `remove_train` (the Inventor), kept as
    /// the depot's, then `buying_train!`.
    fn g1817_export_train(&mut self, t: &crate::entities::Train) {
        self.g1817_remove_train(t);
        let mut kept = t.clone();
        kept.owner = EntityId::none();
        self.g17m().exported_trains.push(kept);
        self.g1817_phase_buying_train(t);
    }
}
