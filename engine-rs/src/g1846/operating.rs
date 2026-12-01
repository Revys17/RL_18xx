//! The operating round: `G1846::Round::Operating` (on `Engine::Round::Operating`)
//! and the steps whose rules are the round's own — G1846's Assign (the
//! Steamboat's OR-start hold; Engine's Assign for MPC, BT and a
//! corporation's Steamboat), BuyCompany (privates and the minors with their
//! cash, train and token), IssueShares (issue one step left / redeem one
//! step right), Engine's Route, G1846's Dividend (payout / half / withhold,
//! the minors' half pay, the receivership `skip!`), G1846's Bankrupt — and
//! G1846's game hooks around every action (`preprocess_action`: the forfeit
//! of a paired company lay, Little Miami's checks; `action_processed`), the
//! phase events (`close_companies`, `remove_bonuses`, `remove_reservations`)
//! — docs/RUST_PORT_1817_1871_1846.md §8.2 mechanisms 2, 3 and 5.
//! Track, tokens and trains are in their own files.
//!
//! **Receivership** (R15): Ruby's round does two things for a receivership
//! corporation that are not in the action log, and so does the engine:
//! after its `run_routes` the round processes a withhold dividend itself,
//! and after a bankruptcy (and when its BuyTrain step is skipped) it buys
//! the cheapest variant of the cheapest depot train when it has no train
//! and the cash. Its Dividend `skip!` moves a trainless one left a second
//! time.

use serde::{Deserialize, Serialize};

use crate::actions::{Action, DividendKind, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::corp::Bundle;
use super::{err, Ent, RoundKind, Step};

/// One route of the Route step's `@round.routes` as the Dividend step
/// reads it (its revenue: the recorded one, or Ruby's price of it).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RunRoute {
    pub train_id: String,
    pub revenue: i32,
}

/// The operating round's state: `G1846::Round::Operating`'s ivars, the round
/// state its steps declare (Tracker, Tokener, Route, Dividend, BuyCompany),
/// and the steps' own ivars (TrackAndToken's `@tokened`, BuyTrain's,
/// SpecialTrack's `@company`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct OperSt {
    /// `@current_operator` (nil before the first `start_operating` and once
    /// the round is finished).
    pub current_operator: Option<String>,
    pub current_operator_acted: bool,
    /// G1846 `@emergency_issued`.
    pub emergency_issued: bool,
    // -- Tracker --
    pub num_laid_track: u32,
    pub upgraded_track: bool,
    pub num_upgraded_track: u32,
    pub laid_hexes: Vec<String>,
    // -- Tokener (round state) and TrackAndToken's own `@tokened` --
    pub tokened: bool,
    pub tt_tokened: bool,
    // -- Route / Dividend --
    pub routes: Vec<RunRoute>,
    pub extra_revenue: i32,
    // -- BuyTrain (Engine::Step::Train) --
    pub last_share_sold_price: Option<i32>,
    pub last_share_issued_price: Option<i32>,
    pub corporations_sold: Vec<String>,
    /// The emergency-sale dead end was recorded this turn
    /// (`g1846_or_flag_ebuy_stuck`: once a turn; not Ruby's).
    #[serde(default)]
    pub ebuy_stuck_recorded: bool,
    // -- SpecialTrack --
    /// `@company` (a company in the middle of its paired lays).
    pub st_company: Option<String>,
    // -- BuyCompany --
    pub just_sold_company: Option<String>,
    /// Rules 6.2 (Caleb's decision, 2026-12-01): the operator has begun step B or a later step this turn -- its own
    /// lay, station or track-step pass, or its run -- so its issue or redemption (step A) is over. Ruby keeps
    /// IssueShares open until Dividend; that timing is the `issue_until_dividends` optional rule. The engine only
    /// records it here: the generator (and the site, which checks a posted move against it) leaves the issue and
    /// redemption out, while a recorded game's issue after a lay replays as Ruby took it (a replay-only decision).
    #[serde(default)]
    pub issue_closed: bool,
}

/// `@last_action` (G1846): what the forfeit rule reads of the previous
/// action.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LastAction {
    pub entity: String,
    pub lay_tile: bool,
}

/// G1846's Little Miami ivars (game-level, never reset).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LmSt {
    /// `@little_miami_hexes_laid` (nil until LM first acts).
    pub hexes_laid: Option<Vec<String>>,
    /// `@little_miami_before_exits` / `@little_miami_new_exits` per hex.
    pub before_exits: Vec<(String, Vec<u8>)>,
    pub new_exits: Vec<(String, Vec<u8>)>,
}

/// The raw fields of a buy / sell action the shared `Action` does not keep
/// (`share_price`, and whether `percent` was given), set by the caller just
/// before the action is processed.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Pending {
    pub share_price: Option<i32>,
    pub percent: Option<i32>,
}

pub const MAIL: &str = "MAIL";
pub const MPC: &str = "MPC";
pub const BOOMTOWN: &str = "BT";
pub const LSL: &str = "LSL";
pub const MC: &str = "MC";
pub const OI: &str = "O&I";
pub const LM: &str = "LM";
pub const CWI: &str = "C&WI";

impl BaseGame {
    /// The raw `share_price` / `percent` of the next action (game.rs's
    /// PyO3 entry and the generator set them; the action clears them).
    pub(crate) fn g1846_set_pending(&mut self, share_price: Option<i32>, percent: Option<i32>) {
        if self.g1846.is_some() {
            self.g46m().pending = Some(Pending { share_price, percent });
        }
    }

    pub(crate) fn or46(&self) -> &OperSt {
        &self.r46().oper
    }
    pub(crate) fn or46m(&mut self) -> &mut OperSt {
        &mut self.r46m().oper
    }

    /// `@entities[@entity_index]` of the operating round.
    pub(crate) fn g1846_or_entity(&self) -> Option<String> {
        let r = self.r46();
        if r.kind != RoundKind::Operating {
            return None;
        }
        r.entities.get(r.entity_index).cloned()
    }

    pub(crate) fn g1846_is_minor(&self, sym: &str) -> bool {
        self.fam46().minors.contains(&sym)
    }

    /// `entity.closed?` for a corporation or minor.
    pub(crate) fn g1846_closed(&self, sym: &str) -> bool {
        self.corp_idx.get(sym).map_or(true, |&i| self.corporations[i].closed)
    }

    /// An operator's owner (a minor's player; a corporation's president or
    /// the pool).
    pub(crate) fn g1846_operator_owner(&self, sym: &str) -> EntityId {
        if self.g1846_is_minor(sym) {
            self.corporations[self.g1846_ci(sym)].owner_id.clone()
        } else {
            self.g1846_corp_owner(sym)
        }
    }

    // -----------------------------------------------------------------------
    // Round::Operating
    // -----------------------------------------------------------------------

    /// Each step's `setup` (Round::Base's constructor and `next_entity!`):
    /// Tracker and Tokener round state, TrackAndToken's `@tokened`,
    /// BuyTrain's ivars. (SpecialTrack's `@company`, the routes and the
    /// emergency issue are not set up.)
    pub(crate) fn g1846_or_steps_setup(&mut self) {
        let o = self.or46m();
        o.num_laid_track = 0;
        o.num_upgraded_track = 0;
        o.upgraded_track = false;
        o.laid_hexes.clear();
        o.tokened = false;
        o.tt_tokened = false;
        o.last_share_sold_price = None;
        o.last_share_issued_price = None;
        o.corporations_sold.clear();
        o.ebuy_stuck_recorded = false;
        o.issue_closed = false;
    }

    /// Round::Operating#setup with G1846's `after_setup`: the privates pay,
    /// every operator's trains are fresh, the abilities' per-OR counts reset;
    /// unless a player-owned Steamboat holds the round's start, the first
    /// operator starts.
    pub(crate) fn g1846_operating_setup(&mut self) {
        self.or46m().current_operator = None;
        self.g1846_payout_companies();
        let ents = self.r46().entities.clone();
        for e in ents {
            let ci = self.g1846_ci(&e);
            for t in &mut self.corporations[ci].trains {
                t.operated = false;
            }
        }
        self.g1846_reset_ability_count_this_or();
        self.g1846_or_steps_setup();
        if !self.g1846_block_for_steamboat() && self.g1846_or_any_to_act() {
            self.g1846_or_start_operating();
        }
    }

    /// `any_to_act?`.
    pub(crate) fn g1846_or_any_to_act(&self) -> bool {
        self.r46().entities.iter().any(|e| !self.g1846_closed(e))
    }

    /// G1846 Round::Operating#start_operating (Engine's, then
    /// `@emergency_issued = false`): a closed entity is skipped; the
    /// operator is set, `skip_steps`, and its turn ends at once if nothing
    /// blocks.
    pub(crate) fn g1846_or_start_operating(&mut self) {
        for _ in 0..64 {
            let Some(e) = self.g1846_or_entity() else { break };
            if self.g1846_closed(&e) {
                if !self.g1846_or_advance() {
                    break;
                }
                continue;
            }
            self.or46m().current_operator = Some(e.clone());
            self.or46m().current_operator_acted = false;
            // `@log << "... operates ..." unless finished?`: memoizes the
            // active step BEFORE skip_steps (and a round with nothing to do
            // forgets its operator)
            let _ = self.g1846_or_finished_mut();
            self.g1846_skip_steps();
            if !self.g1846_or_finished_mut() {
                break;
            }
            // after_end_of_turn (nothing) ; next_entity!
            if !self.g1846_or_advance() {
                break;
            }
        }
        self.or46m().emergency_issued = false;
    }

    /// `next_entity!` up to `start_operating`: false at the last entity.
    /// The closed entities are skipped; the steps unpass and set up.
    fn g1846_or_advance(&mut self) -> bool {
        loop {
            let r = self.r46();
            if r.entity_index + 1 >= r.entities.len() {
                return false;
            }
            self.r46m().entity_index += 1;
            let e = self.g1846_or_entity().unwrap_or_default();
            if !self.g1846_closed(&e) {
                break;
            }
        }
        let n = self.r46().steps.len();
        for i in 0..n {
            let r = self.r46m();
            r.passed[i] = false;
            r.acted[i] = false;
        }
        self.g1846_or_steps_setup();
        true
    }

    /// Ruby's dead end (§12.22), checked after every action: the operating
    /// round's LAST corporation closed on its turn's first action (on the
    /// close cell, after its president sold its share in the previous
    /// corporation's BuyTrain: the sale ended that turn, the round moved on
    /// to it, and `action_processed` closed it). `next_entity!` returns at
    /// the last index, the close skips its steps, and the round's memoized
    /// active step (`@active_step ||=`) is left on its BuyTrain, which no
    /// longer blocks and has no move for anyone; `finished?` reads the memo,
    /// so Ruby's round never ends and the game stops. The printed rules: a
    /// closed corporation does not operate, and the round ends. Every step
    /// passes and the memo is cleared, so the round is finished and the next
    /// round follows as usual, and the case is recorded.
    pub(crate) fn g1846_or_closed_last_entity(&mut self) {
        let r = self.r46();
        if r.kind != RoundKind::Operating || r.entities.is_empty() || r.entity_index + 1 != r.entities.len() {
            return;
        }
        let Some(e) = self.g1846_or_entity() else { return };
        if !self.g1846_closed(&e) {
            return;
        }
        let Some(bi) = self.g1846_active_step() else { return };
        if !self.g1846_step_actions(bi, &Ent::Corp(e.clone())).is_empty() {
            return;
        }
        let what = format!(
            "move {}: the operating round's last corporation, {e}, closed and Ruby's round was left on it with \
             no move; the round ended by the printed rules",
            self.move_number + 1
        );
        self.g1846_record_ruby_dead_end(what);
        let n = self.r46().steps.len();
        for i in 0..n {
            self.r46m().passed[i] = true;
        }
        self.or46m().current_operator = None;
        self.g1846_clear_cache();
    }

    /// Ruby's dead end on a stale memo (§12.31 finding 1), checked after
    /// every action and after the round transitions: the operating round's
    /// memoized active step (`@active_step ||=`) holds a step that no longer
    /// blocks, and no step blocks now. Two ways in: `start_operating` asks
    /// `finished?` BEFORE `skip_steps` (its log line), and skipping an earlier
    /// step takes the memoized one's moves away (IssueShares passed takes
    /// the issuable shares out of the buying power, a Dividend skip moves the
    /// price); or `action_processed` changes the operator's moves after the
    /// round memoized its step (another corporation closing on the close
    /// cell takes its trains out of the operator's BuyTrain). `finished?`
    /// reads the memo, so the round never ends: every action is "No step
    /// found", `bankrupt` raises (`@game.active_step` is nil) and so does the
    /// president's BuyTrain sale (`can_issue?(@round.current_entity)`, nil).
    /// The printed rules (and Ruby's own `after_process`, which ends a turn
    /// when no step blocks): the operator's turn is over. The memo is
    /// cleared and the round moves on (`next_entity!`; at the last operator
    /// the round is finished), and the case is recorded. Returns whether it
    /// acted.
    pub(crate) fn g1846_or_stale_memo(&mut self) -> bool {
        if self.finished || self.r46().kind != RoundKind::Operating {
            return false;
        }
        let Some(memo) = self.r46().memo.get() else { return false };
        if self.g1846_active_step_fresh().is_some() || !self.g1846_or_any_to_act() {
            return false;
        }
        let e = self.g1846_or_entity().unwrap_or_default();
        let r = self.r46();
        let what = format!(
            "move {}: the operating round's memoized step ({}) no longer blocks {e}'s turn (operator {} of {}) and \
             no step does; Ruby's round was left with no move; the turn ended by the printed rules",
            self.move_number + 1,
            r.steps[memo].ruby_name(),
            r.entity_index + 1,
            r.entities.len()
        );
        self.g1846_record_ruby_dead_end(what);
        self.g1846_clear_cache();
        self.g1846_or_next_entity();
        let _ = self.g1846_or_finished_mut();
        true
    }

    /// Ruby's dead end after an emergency sale or issue
    /// ([`Self::g1846_ebuy_stuck`]), recorded after the action that leads to
    /// it (the engine then lifts the variant rule).
    pub(crate) fn g1846_or_flag_ebuy_stuck(&mut self) {
        if self.finished || self.r46().kind != RoundKind::Operating || self.or46().ebuy_stuck_recorded {
            return;
        }
        let Some(bi) = self.g1846_active_step_fresh() else { return };
        if self.r46().steps[bi] != Step::BuyTrain {
            return;
        }
        let Some(e) = self.g1846_or_entity() else { return };
        if !self.g1846_ebuy_stuck(&e) {
            return;
        }
        let what = format!(
            "move {}: after the emergency sale Ruby's variant rule (must_spend) leaves {e} no train its money \
             reaches, and no issue, further sale, bankruptcy or pass; the printed rules let it buy a depot train its \
             money reaches",
            self.move_number + 1
        );
        self.or46m().ebuy_stuck_recorded = true;
        self.g1846_record_ruby_dead_end(what);
    }

    /// `next_entity!` (Round::Operating).
    pub(crate) fn g1846_or_next_entity(&mut self) {
        if self.g1846_or_advance() {
            self.g1846_or_start_operating();
        }
    }

    /// `force_next_entity!`: every step passes, `next_entity!`, the cache
    /// cleared.
    pub(crate) fn g1846_or_force_next_entity(&mut self) {
        let n = self.r46().steps.len();
        for i in 0..n {
            self.g1846_step_pass(i);
        }
        self.g1846_or_next_entity();
        self.g1846_clear_cache();
    }

    /// Round::Operating#finished? (`!active_step || !any_to_act?`, the
    /// memoized active step).
    pub(crate) fn g1846_or_finished(&self) -> bool {
        self.g1846_active_step().is_none() || !self.g1846_or_any_to_act()
    }

    /// `finished?` with its side effect (`@current_operator = nil if
    /// finished`).
    pub(crate) fn g1846_or_finished_mut(&mut self) -> bool {
        let f = self.g1846_or_finished();
        if f {
            self.or46m().current_operator = None;
        }
        f
    }

    /// G1846 Round::Operating#after_process (the receivership's synthetic
    /// actions) then Engine's.
    pub(crate) fn g1846_or_after_process(&mut self, action: &Action) -> Result<(), GameError> {
        if let Some(entity) = self.g1846_or_entity() {
            if !self.g1846_is_minor(&entity) && self.g1846_receivership(&entity) {
                match action {
                    Action::Bankrupt { .. } => {
                        if !self.g1846_bankruptcy_limit_reached() {
                            self.g1846_receivership_train_buy(false)?;
                        }
                    }
                    Action::RunRoutes { routes, .. } => {
                        let a = Action::Dividend { entity_id: entity.clone(), kind: DividendKind::Withhold };
                        let dividend = self.r46().step_index(Step::Dividend);
                        let can = dividend.map_or(false, |i| {
                            self.g1846_step_active(i) && self.g1846_step_actions(i, &Ent::Corp(entity.clone())).contains(&"dividend")
                        });
                        if routes.is_empty() && !can {
                            // Ruby's dead end: a receivership corporation whose
                            // graph has a route available (so Route blocks) but
                            // no valid route — Ruby's own path walk finds none —
                            // runs nothing; skip_steps has already skipped its
                            // Dividend (the no-run withhold) and Ruby's round
                            // then raises "No step found" on its own withhold, so
                            // the empty run is refused and the corporation has no
                            // move. The printed rules: a corporation that cannot
                            // run earns nothing and withholds (done by the skip).
                            let what = format!(
                                "move {}: the receivership corporation {entity} has no valid route though Route blocks; \
                                 Ruby refuses its empty run (its round's withhold finds no step); the run ended by the \
                                 printed rules (nothing earned, the withhold done by the Dividend's skip)",
                                self.move_number + 1
                            );
                            self.g1846_record_ruby_dead_end(what);
                        } else {
                            self.g1846_round_process(&a)?;
                        }
                    }
                    _ => {}
                }
            }
        }
        // Round::Operating#after_process
        let acting_corp = match self.g1846_entity(action.entity_id()) {
            Ent::Corp(c) => Some(c),
            Ent::Company(co) => self.g1846_co_idx(&co).and_then(|i| self.companies[i].owner.corp_sym().map(str::to_string)),
            Ent::Player(_) => None,
        };
        if acting_corp.is_some() && acting_corp == self.or46().current_operator {
            self.or46m().current_operator_acted = true;
        }
        if self.g1846_active_step().is_some() {
            let Some(entity) = self.g1846_or_entity() else { return Ok(()) };
            let owner = self.g1846_operator_owner(&entity);
            if owner.is_player() || owner.is_market() {
                return Ok(());
            }
        }
        if !self.finished {
            self.g1846_or_next_entity();
        }
        Ok(())
    }

    /// G1846 Round::Operating#receivership_train_buy: a receivership
    /// corporation with no train buys the cheapest variant of the depot's
    /// cheapest train if its cash allows. `via_step` = BuyTrain's `skip!`
    /// (the step's `process_buy_train`), else the round's `process_action`.
    pub(crate) fn g1846_receivership_train_buy(&mut self, via_step: bool) -> Result<(), GameError> {
        let Some(entity) = self.g1846_or_entity() else { return Ok(()) };
        if self.g1846_is_minor(&entity) || !self.g1846_receivership(&entity) {
            return Ok(());
        }
        if !self.corporations[self.g1846_ci(&entity)].trains.is_empty() {
            return Ok(());
        }
        let Some(train) = self.g1846_min_depot_train() else { return Ok(()) };
        // train.variants.min_by { price } (the first of the cheapest)
        let variants = self.fam46().variants_of(&super::trains::train_sym(&train));
        let Some(&(name, price)) = variants.iter().min_by_key(|(_, p)| *p) else { return Ok(()) };
        if self.corporations[self.g1846_ci(&entity)].cash < price {
            return Ok(());
        }
        let a = Action::BuyTrain {
            entity_id: entity.clone(),
            train_name: train.id.clone(),
            price,
            from: "depot".to_string(),
            variant: Some(name.to_string()),
            exchange: None,
        };
        if via_step {
            let i = self.r46().step_index(Step::BuyTrain).expect("BuyTrain");
            self.g1846_process_buy_train(i, &entity, &a)
        } else {
            self.g1846_round_process(&a)
        }
    }

    /// `bankruptcy_limit_reached?` (:all_but_one).
    pub(crate) fn g1846_bankruptcy_limit_reached(&self) -> bool {
        self.players.iter().filter(|p| !p.bankrupt).count() == 1
    }

    /// Round::Operating#recalculate_order: the entities after the current
    /// one re-sorted by `operating_order`.
    pub(crate) fn g1846_or_recalculate_order(&mut self) {
        if self.r46().kind != RoundKind::Operating {
            return;
        }
        let idx = self.r46().entity_index;
        let rest: Vec<String> = self.r46().entities[idx + 1..].to_vec();
        let order = self.g1846_operating_order_for(self.r46().round_num);
        let r = self.r46m();
        r.entities.truncate(idx + 1);
        r.entities.extend(order.into_iter().filter(|e| rest.contains(e)));
    }

    // -----------------------------------------------------------------------
    // Assign (G1846::Step::Assign on Engine::Step::Assign)
    // -----------------------------------------------------------------------

    /// Whether `target` (a hex, or a corporation / minor) carries company
    /// `co`'s assignment.
    pub(crate) fn g1846_assigned(&self, target: &str, co: &str) -> bool {
        let st = self.g46();
        st.hex_assign.get(target).map_or(false, |v| v.iter().any(|x| x == co))
            || st.corp_assign.get(target).map_or(false, |v| v.iter().any(|x| x == co))
    }

    pub(crate) fn g1846_hex_assigned(&self, hex: &str, co: &str) -> bool {
        self.g46().hex_assign.get(hex).map_or(false, |v| v.iter().any(|x| x == co))
    }

    pub(crate) fn g1846_corp_assigned(&self, corp: &str, co: &str) -> bool {
        self.g46().corp_assign.get(corp).map_or(false, |v| v.iter().any(|x| x == co))
    }

    fn g1846_assign_hex(&mut self, hex: &str, co: &str) {
        let v = self.g46m().hex_assign.entry(hex.to_string()).or_default();
        if !v.iter().any(|x| x == co) {
            v.push(co.to_string());
        }
    }

    fn g1846_assign_corp(&mut self, corp: &str, co: &str) {
        let v = self.g46m().corp_assign.entry(corp.to_string()).or_default();
        if !v.iter().any(|x| x == co) {
            v.push(co.to_string());
        }
    }

    pub(crate) fn g1846_unassign_hex(&mut self, hex: &str, co: &str) {
        if let Some(v) = self.g46m().hex_assign.get_mut(hex) {
            v.retain(|x| x != co);
        }
        self.g46m().hex_assign.retain(|_, v| !v.is_empty());
    }

    pub(crate) fn g1846_unassign_corp(&mut self, corp: &str, co: &str) {
        if let Some(v) = self.g46m().corp_assign.get_mut(corp) {
            v.retain(|x| x != co);
        }
        self.g46m().corp_assign.retain(|_, v| !v.is_empty());
    }

    /// G1846 Assign#assignable_corporations(company): the floated minors
    /// then the floated corporations, those carrying `company` left out (no
    /// company: all of them).
    pub(crate) fn g1846_assignable_corporations(&self, company: Option<&str>) -> Vec<String> {
        let st = self.g46();
        let mut out = Vec::new();
        for m in &st.minors {
            if self.corporations[self.g1846_ci(m)].floated && company.map_or(true, |c| !self.g1846_corp_assigned(m, c)) {
                out.push(m.clone());
            }
        }
        for c in &st.corporations {
            if self.corporations[self.g1846_ci(c)].floated && company.map_or(true, |co| !self.g1846_corp_assigned(c, co)) {
                out.push(c.clone());
            }
        }
        out
    }

    fn g1846_sc_or_start(&self, kind: &str) -> Option<super::abil::AbilRef> {
        // abilities(@steamboat, kind, time: 'or_start', strict_time: false)
        self.g1846_abilities_ex(
            &Ent::Company(super::stock::STEAMBOAT.to_string()),
            Some(kind),
            &["or_start"],
            None,
            true,
            false,
        )
        .into_iter()
        .next()
    }

    fn g1846_steamboat_assignable_to_corp(&self) -> bool {
        self.g1846_sc_or_start("assign_corporation").is_some()
            && !self.g1846_assignable_corporations(Some(super::stock::STEAMBOAT)).is_empty()
    }

    fn g1846_steamboat_assigned_corp(&self) -> bool {
        self.g1846_assignable_corporations(None).iter().any(|c| self.g1846_corp_assigned(c, super::stock::STEAMBOAT))
    }

    fn g1846_steamboat_assignable_to_hex(&self) -> bool {
        if self.g1846_sc_or_start("assign_hexes").is_none() {
            return false;
        }
        self.g1846_steamboat_assigned_corp() || self.g1846_steamboat_assignable_to_corp()
    }

    /// G1846 Assign#blocking_for_steamboat?.
    pub(crate) fn g1846_blocking_for_steamboat(&self) -> bool {
        if self.r46().kind != RoundKind::Operating || !self.g1846_block_for_steamboat() {
            return false;
        }
        self.g1846_steamboat_assignable_to_corp() || self.g1846_steamboat_assignable_to_hex()
    }

    /// G1846 Assign#actions (Engine's for a company with an assign ability
    /// now).
    pub(crate) fn g1846_assign_actions(&self, ent: &Ent) -> Vec<&'static str> {
        if self.g1846_blocking_for_steamboat() {
            return vec!["assign", "pass"];
        }
        let Ent::Company(co) = ent else { return vec![] };
        if !self.g1846_abilities(ent, "assign_hexes").is_empty()
            || !self.g1846_abilities(&Ent::Company(co.clone()), "assign_corporation").is_empty()
        {
            vec!["assign"]
        } else {
            vec![]
        }
    }

    pub(crate) fn g1846_assign_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        match action {
            Action::Assign { target, target_type, .. } => {
                let Ent::Company(co) = ent else { return err("Assign: not a company") };
                let co = co.clone();
                self.g1846_process_assign(&co, target, target_type)?;
                // G1846: the Steamboat's OR-start assignments done
                if co == super::stock::STEAMBOAT && self.g1846_block_for_steamboat() && !self.g1846_blocking_for_steamboat() {
                    self.g1846_or_start_operating();
                }
                Ok(())
            }
            Action::Pass { .. } => {
                if ent != &Ent::Company(super::stock::STEAMBOAT.to_string()) {
                    return err(format!("Not {}'s turn", ent.id()));
                }
                for kind in ["assign_hexes", "assign_corporation"] {
                    if let Some(a) = self.g1846_sc_or_start(kind) {
                        self.g1846_use_ability(&a);
                    }
                }
                // G1846 Assign#pass!: `@round.start_operating`
                self.g1846_or_start_operating();
                Ok(())
            }
            _ => err(format!("Assign cannot process {}", action.action_type())),
        }
    }

    /// Engine::Step::Assign#process_assign.
    fn g1846_process_assign(&mut self, co: &str, target: &str, target_type: &str) -> Result<(), GameError> {
        if self.g1846_assigned(target, co) {
            return err(format!("{co} is already assigned to {target}"));
        }
        let ent = Ent::Company(co.to_string());
        let is_hex = target_type == "hex" || (target_type.is_empty() && self.hex_idx.contains_key(target));
        if is_hex {
            if !self.hex_idx.contains_key(target) {
                return err(format!("Invalid target {target}"));
            }
            let Some(a) = self.g1846_abilities(&ent, "assign_hexes").into_iter().next() else {
                return err(format!("Could not assign {co} to {target}; :assign_hexes ability not found"));
            };
            let hexes: Vec<String> = a.def.hexes.iter().filter(|h| self.hex_idx.contains_key(**h)).map(|h| h.to_string()).collect();
            for h in hexes {
                if self.g1846_hex_assigned(&h, co) {
                    self.g1846_unassign_hex(&h, co);
                }
            }
            self.g1846_assign_hex(target, co);
            self.g1846_use_ability(&a);
        } else {
            if !self.corp_idx.contains_key(target) {
                return err(format!("Invalid target {target} for assigning company {co}"));
            }
            let ok = self.g1846_assignable_corporations(Some(co)).iter().any(|c| c == target);
            let a = self.g1846_abilities(&ent, "assign_corporation").into_iter().next();
            let (true, Some(a)) = (ok, a) else {
                return err(format!("Could not assign {co} to {target}; no assignable corporations found"));
            };
            for c in self.g1846_assignable_corporations(None) {
                if self.g1846_corp_assigned(&c, co) {
                    self.g1846_unassign_corp(&c, co);
                }
            }
            self.g1846_assign_corp(target, co);
            self.g1846_use_ability(&a);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // BuyCompany (G1846::Step::BuyCompany on Engine's)
    // -----------------------------------------------------------------------

    /// G1846#purchasable_companies(entity): the player-owned companies (not
    /// the entity's own), none for a minor.
    pub(crate) fn g1846_purchasable_companies(&self, entity: &str) -> Vec<String> {
        if self.g1846_is_minor(entity) {
            return Vec::new();
        }
        self.g46()
            .companies
            .iter()
            .filter(|c| {
                self.g1846_co_idx(c).map_or(false, |i| {
                    let co = &self.companies[i];
                    !co.closed && co.owner.is_player()
                })
            })
            .cloned()
            .collect()
    }

    /// G1846 BuyCompany#can_buy_company? (Engine's, and after an emergency
    /// issue only with a train that is not obsolete).
    pub(crate) fn g1846_can_buy_company(&self, entity: &str) -> bool {
        if self.g1846_or_entity().as_deref() != Some(entity) {
            return false;
        }
        if !self.g1846_phase_status("can_buy_companies") {
            return false;
        }
        let comps = self.g1846_purchasable_companies(entity);
        if comps.is_empty() {
            return false;
        }
        // min_price: 1 (setup_company_price_up_to_face)
        if 1 > self.g1846_buying_power(entity) {
            return false;
        }
        if self.or46().emergency_issued {
            let ci = self.g1846_ci(entity);
            return self.corporations[ci].trains.iter().any(|t| !self.g1846_train_obsolete(&t.id));
        }
        true
    }

    pub(crate) fn g1846_buy_company_actions(&self, ent: &Ent, blocks: bool) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1846_is_minor(c) || self.g1846_receivership(c) {
            return vec![];
        }
        if self.g1846_can_buy_company(c) {
            return if blocks { vec!["buy_company", "pass"] } else { vec!["buy_company"] };
        }
        // `PASS if blocks? && entity.corporation? && abilities(entity, passive_ok: false)`
        if blocks && !self.g1846_abilities_ex(ent, None, &[], None, false, true).is_empty() {
            return vec!["pass"];
        }
        vec![]
    }

    /// The phase's `status` list holds `s`.
    pub(crate) fn g1846_phase_status(&self, s: &str) -> bool {
        (self.fam46().phases)().iter().find(|p| p.name == self.phase.name).map_or(false, |p| p.status.contains(&s))
    }

    /// G1846 BuyCompany#process_buy_company.
    pub(crate) fn g1846_buy_company_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(entity) = ent else { return err("BuyCompany: not a corporation") };
        let entity = entity.clone();
        let Action::BuyCompany { company_sym, price, .. } = action else {
            return err(format!("BuyCompany cannot process {}", action.action_type()));
        };
        let co = company_sym.clone();
        let Some(i) = self.g1846_co_idx(&co) else { return err(format!("No company {co}")) };
        if self.g1846_inert_company(&co) {
            return err(format!(
                "{} belongs to the bank, inert until phase III (a bankrupt player's private: the designer's ruling); \
                 privates are bought from players (1846 rules 6.91)",
                self.g1846_company_name(&co)
            ));
        }
        let owner = self.companies[i].owner.clone();
        // company_sellable: not owned by a corporation
        if owner.is_corporation() {
            return err(format!("Cannot buy {co} from {}", owner.0));
        }
        let max = self.companies[i].value;
        if *price < 1 || *price > max {
            return err(format!("Price must be between $1 and ${max}"));
        }
        // company.owner = entity; owner.companies.delete
        if let Some(pid) = owner.player_id() {
            if let Some(v) = self.g46m().player_companies.get_mut(&pid) {
                v.retain(|c| c != &co);
            }
        }
        self.companies[i].owner = EntityId::corporation(&entity);
        // the assign_corporation ability at `sold`: off every corporation and
        // minor, onto the buyer
        let cent = Ent::Company(co.clone());
        if let Some(a) = self.g1846_abilities_ex(&cent, Some("assign_corporation"), &["sold"], None, true, true).into_iter().next() {
            let all: Vec<String> = self.g46().corporations.iter().chain(self.g46().minors.iter()).cloned().collect();
            for c in all {
                if self.g1846_corp_assigned(&c, &co) {
                    self.g1846_unassign_corp(&c, &co);
                }
            }
            self.g1846_assign_corp(&entity, &co);
            self.g1846_use_ability(&a);
        }
        self.g1846_remove_ability_when(&co, true, "sold");
        self.or46m().just_sold_company = Some(co.clone());
        self.g46m().corp_companies.entry(entity.clone()).or_default().push(co.clone());
        let to = if owner.is_none() { EntityId::bank() } else { owner.clone() };
        self.g1846_spend(&EntityId::corporation(&entity), *price, &to)?;
        // G1846: a minor's company brings the minor's cash, train and token
        let is_live_minor = self.g46().minors.iter().any(|m| m == &co);
        if !is_live_minor {
            return Ok(());
        }
        let minor = co.clone();
        if !self.g1846_room(&entity) {
            return err("Cannot buy minor because train tight");
        }
        let mi = self.g1846_ci(&minor);
        let cash = self.corporations[mi].cash;
        if cash > 0 {
            self.g1846_spend(&EntityId::corporation(&minor), cash, &EntityId::corporation(&entity))?;
        }
        if let Some(mut t) = self.corporations[mi].trains.first().cloned() {
            self.g46m().unbuyable_trains.retain(|x| x != &t.id);
            // rules 6.93 (Caleb's decision, 2026-12-01): "An Independent Railroad's train cannot be run by its owning
            // corporation in the round it is purchased" -- it counts as run this round (Ruby keeps the minor's own
            // flag: a train the minor did not run could run again)
            t.operated = true;
            self.g1846_buy_train_free(&entity, &t);
        }
        self.g1846_minor_token_to(&minor, &entity);
        self.g46m().minors.retain(|m| m != &minor);
        self.g1846_graph_clear();
        Ok(())
    }

    /// G1846 BuyCompany#room? (the non-obsolete trains below the limit).
    pub(crate) fn g1846_room(&self, entity: &str) -> bool {
        (self.g1846_num_corp_trains(entity) as i64) < self.g1846_train_limit() as i64
    }

    // -----------------------------------------------------------------------
    // Buying power
    // -----------------------------------------------------------------------

    /// IssueShares is active (not passed) in the live round.
    fn g1846_issue_step_active(&self) -> bool {
        let r = self.r46();
        match r.step_index(Step::IssueShares) {
            Some(i) => !r.passed[i],
            None => false,
        }
    }

    /// G1846#issuable_shares(entity): while IssueShares is active, the
    /// treasury's bundles (no more shares than the players and the pool
    /// don't already hold), each priced one step left.
    pub(crate) fn g1846_issuable_shares(&self, corp: &str) -> Vec<Bundle> {
        if self.g1846_is_minor(corp) || !self.g1846_issue_step_active() {
            return Vec::new();
        }
        let num = self.g1846_num_player_shares(corp) - self.g46().shares.num_market_shares(corp);
        let Some(at) = self.g1846_at(corp) else { return Vec::new() };
        let price = self.g46().market.cell(self.g46().market.left(at)).map_or(0, |c| c.price);
        let me = EntityId::corporation(corp);
        self.g1846_bundles_for_corporation(&me, corp)
            .into_iter()
            .map(|mut b| {
                b.share_price = Some(price);
                b
            })
            .filter(|b| self.g1846_bundle_num_shares(b) <= num)
            .collect()
    }

    /// G1846#redeemable_shares(entity): while IssueShares is active, the
    /// pool's bundles priced one step right that the corporation can pay.
    /// At the market's last column ($550) a share costs $600 (rules 6.32,
    /// 2021: "If its price is $550, pay $600."; Caleb's decision,
    /// 2026-12-01): Ruby's `find_share_price(:right)` stays at $550.
    pub(crate) fn g1846_redeemable_shares(&self, corp: &str) -> Vec<Bundle> {
        if self.g1846_is_minor(corp) || !self.g1846_issue_step_active() {
            return Vec::new();
        }
        let Some(at) = self.g1846_at(corp) else { return Vec::new() };
        let right = self.g46().market.right(at);
        let mut price = self.g46().market.cell(right).map_or(0, |c| c.price);
        if right == at && price == 550 {
            price = 600;
        }
        let cash = self.corporations[self.g1846_ci(corp)].cash;
        self.g1846_bundles_for_corporation(&EntityId::market(), corp)
            .into_iter()
            .map(|mut b| {
                b.share_price = Some(price);
                b
            })
            .filter(|b| cash >= self.g1846_bundle_price_b(b))
            .collect()
    }

    /// `Corporation#num_player_shares` (the hash's players / share percent).
    pub(crate) fn g1846_num_player_shares(&self, corp: &str) -> i32 {
        let sp = self.g46().shares.share_percent(corp);
        if sp == 0 {
            return 0;
        }
        self.g46().shares.player_share_holders(corp).iter().map(|x| x.1).sum::<i32>() / sp
    }

    /// `ShareBundle#num_shares` (ceil).
    pub(crate) fn g1846_bundle_num_shares(&self, b: &Bundle) -> i32 {
        let sp = self.g46().shares.share_percent(&b.corp);
        if sp == 0 {
            return 0;
        }
        (b.percent as f64 / sp as f64).ceil() as i32
    }

    /// G1846#buying_power: cash + the dearest issuable bundle.
    pub(crate) fn g1846_buying_power(&self, entity: &str) -> i32 {
        let cash = self.corporations[self.g1846_ci(entity)].cash;
        cash + self.g1846_issuable_shares(entity).iter().map(|b| self.g1846_bundle_price_b(b)).max().unwrap_or(0)
    }

    /// G1846#potential_minor_cash: a corporation with cash and a train count
    /// in `allowed` counts each player-owned minor's cash less $1.
    pub(crate) fn g1846_potential_minor_cash(&self, entity: &str, allowed: std::ops::RangeInclusive<usize>) -> i32 {
        if self.g1846_is_minor(entity) {
            return 0;
        }
        let c = &self.corporations[self.g1846_ci(entity)];
        if c.cash <= 0 || !allowed.contains(&c.trains.len()) {
            return 0;
        }
        self.g46()
            .minors
            .iter()
            .map(|m| &self.corporations[self.g1846_ci(m)])
            .filter(|m| m.owner_id.is_player() && m.cash > 0)
            .map(|m| m.cash - 1)
            .sum()
    }

    /// G1846#track_buying_power.
    pub(crate) fn g1846_track_buying_power(&self, entity: &str) -> i32 {
        self.g1846_buying_power(entity) + self.g1846_potential_minor_cash(entity, 0..=3)
    }

    /// G1846#train_buying_power.
    pub(crate) fn g1846_train_buying_power(&self, entity: &str) -> i32 {
        self.g1846_buying_power(entity) + self.g1846_potential_minor_cash(entity, 1..=2)
    }

    // -----------------------------------------------------------------------
    // IssueShares (G1846::Step::IssueShares on Engine's)
    // -----------------------------------------------------------------------

    pub(crate) fn g1846_issue_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1846_is_minor(c) || self.g1846_receivership(c) || self.g1846_or_entity().as_deref() != Some(c.as_str()) {
            return vec![];
        }
        let mut a = Vec::new();
        if !self.g1846_redeemable_shares(c).is_empty() {
            a.push("buy_shares");
        }
        if !self.g1846_issuable_shares(c).is_empty() {
            a.push("sell_shares");
        }
        a
    }

    /// IssueShares#process_sell_shares / process_buy_shares: the pool sells
    /// or buys the action's bundle (at the action's `share_price`), then the
    /// step passes.
    pub(crate) fn g1846_issue_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("IssueShares: not a corporation") };
        let c = c.clone();
        match action {
            Action::SellShares { corporation_sym, share_indices, .. } => {
                let b = self.g1846_action_bundle_raw(corporation_sym, share_indices)?;
                self.g1846_pool_sell_shares(&b, true)?;
                self.r46m().passed[i] = true;
                Ok(())
            }
            Action::BuyShares { corporation_sym, share_indices, .. } => {
                let b = self.g1846_action_bundle_raw(corporation_sym, share_indices)?;
                if self.g1846_bundle_owner(&b) == EntityId::corporation(&c) {
                    return err("Cannot buy own shares");
                }
                self.g1846_pool_buy_shares(&EntityId::corporation(&c), &b)?;
                self.r46m().passed[i] = true;
                Ok(())
            }
            _ => err(format!("IssueShares cannot process {}", action.action_type())),
        }
    }

    /// The bundle a buy / sell action names, with the raw `share_price` and
    /// `percent` (Ruby's `ShareBundle.new(shares, percent)` and
    /// `bundle.share_price = share_price`).
    pub(crate) fn g1846_action_bundle_raw(&self, corp: &str, indices: &[usize]) -> Result<Bundle, GameError> {
        let pend = self.g46().pending.clone().unwrap_or_default();
        let mut b = self.g1846_action_bundle(corp, indices, pend.percent)?;
        b.share_price = pend.share_price;
        Ok(b)
    }

    // -----------------------------------------------------------------------
    // Engine::Step::Route
    // -----------------------------------------------------------------------

    /// `route_trains` (`runnable_trains`: the trains not yet run).
    pub(crate) fn g1846_route_trains(&self, corp: &str) -> Vec<crate::entities::Train> {
        self.corporations[self.g1846_ci(corp)].trains.iter().filter(|t| !t.operated).cloned().collect()
    }

    pub(crate) fn g1846_route_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1846_or_entity().as_deref() != Some(c.as_str()) {
            return vec![];
        }
        if self.g1846_route_trains(c).is_empty() || !self.g1846_route_available(c) {
            return vec![];
        }
        vec!["run_routes"]
    }

    pub(crate) fn g1846_route_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Route: not a corporation") };
        let Action::RunRoutes { routes, extra_revenue, .. } = action else {
            return err(format!("Route cannot process {}", action.action_type()));
        };
        let c = c.clone();
        let priced = if routes.iter().any(|r| r.revenue.is_none()) {
            Some(super::route::price_recorded(self, &c, routes)?)
        } else {
            None
        };
        let ci = self.g1846_ci(&c);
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
        self.or46m().routes = run;
        self.or46m().extra_revenue = *extra_revenue;
        self.r46m().passed[i] = true;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // G1846::Step::Dividend (Engine's, HalfPay, MinorHalfPay)
    // -----------------------------------------------------------------------

    /// `total_revenue`.
    pub(crate) fn g1846_total_revenue(&self) -> i32 {
        self.or46().routes.iter().map(|r| r.revenue).sum::<i32>() + self.or46().extra_revenue
    }

    pub(crate) fn g1846_dividend_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1846_is_minor(c) {
            return vec![];
        }
        if self.g1846_or_entity().as_deref() != Some(c.as_str()) || self.g1846_total_revenue() == 0 {
            return vec![];
        }
        vec!["dividend"]
    }

    pub(crate) fn g1846_dividend_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Dividend: not a corporation") };
        let Action::Dividend { kind, .. } = action else {
            return err(format!("Dividend cannot process {}", action.action_type()));
        };
        let c = c.clone();
        self.g1846_process_dividend(i, &c, kind.clone())
    }

    /// G1846 Dividend#skip!: MinorHalfPay's (a minor pays out what it ran,
    /// else withholds) or Engine's (a withhold); then a receivership
    /// corporation without a train moves left once more.
    pub(crate) fn g1846_dividend_skip(&mut self, i: usize) -> Result<(), GameError> {
        let Some(c) = self.g1846_or_entity() else {
            self.r46m().passed[i] = true;
            return Ok(());
        };
        if self.g1846_is_minor(&c) {
            let rev: i32 = self.or46().routes.iter().map(|r| r.revenue).sum();
            let kind = if rev > 0 { DividendKind::Payout } else { DividendKind::Withhold };
            return self.g1846_process_dividend(i, &c, kind);
        }
        self.g1846_process_dividend(i, &c, DividendKind::Withhold)?;
        if !self.g1846_receivership(&c) {
            return Ok(());
        }
        if !self.corporations[self.g1846_ci(&c)].trains.is_empty() {
            return Ok(());
        }
        if self.g1846_price(&c).map_or(true, |p| p == 0) {
            return Ok(());
        }
        // change_share_price(withhold): revenue 0 < price / 2 → left
        self.g1846_move_left(&c);
        Ok(())
    }

    /// Dividend#pass! (G1846's: IssueShares passes too).
    pub(crate) fn g1846_dividend_pass(&mut self, i: usize) {
        self.r46m().passed[i] = true;
        if let Some(j) = self.r46().step_index(Step::IssueShares) {
            self.r46m().passed[j] = true;
        }
    }

    /// Dividend#process_dividend.
    pub(crate) fn g1846_process_dividend(&mut self, i: usize, corp: &str, kind: DividendKind) -> Result<(), GameError> {
        let revenue = self.g1846_total_revenue();
        let minor = self.g1846_is_minor(corp);
        let total_shares = if minor { 1 } else { self.g46().shares.total_shares(corp).max(1) };
        // (corporation part, per share)
        let (to_corp, per_share): (i32, f64) = match kind {
            DividendKind::Withhold => (revenue, 0.0),
            DividendKind::Payout if minor => {
                let amount = revenue / 2;
                (amount, amount as f64)
            }
            DividendKind::Payout => (0, revenue as f64 / total_shares as f64),
            DividendKind::Half => {
                let w = (revenue / 2 / total_shares) * total_shares;
                (w, (revenue - w) as f64 / total_shares as f64)
            }
        };
        // operating_history: operated?
        if !minor {
            if let Some(cs) = self.g46m().corps.get_mut(corp) {
                cs.operated = true;
            }
        }
        let ci = self.g1846_ci(corp);
        for t in &mut self.corporations[ci].trains {
            t.operated = true;
        }
        self.g1846_rust_obsolete_trains(corp);
        self.or46m().routes.clear();
        self.or46m().extra_revenue = 0;
        if to_corp > 0 {
            self.g1846_spend(&EntityId::bank(), to_corp, &EntityId::corporation(corp))?;
        }
        if per_share > 0.0 {
            if minor {
                let owner = self.corporations[ci].owner_id.clone();
                self.g1846_spend(&EntityId::bank(), revenue - to_corp, &owner)?;
            } else {
                self.g1846_payout_shares(corp, per_share)?;
            }
        }
        if !minor {
            let distributed = revenue - to_corp;
            self.g1846_dividend_price_change(corp, distributed);
        }
        self.g1846_dividend_pass(i);
        Ok(())
    }

    /// Dividend#payout_shares: every player, then every corporation (its
    /// treasury shares pay it: CAPITALIZATION :incremental), is paid
    /// `(num_shares_of(ceil: false) * per_share).ceil`; the pool nothing.
    fn g1846_payout_shares(&mut self, corp: &str, per_share: f64) -> Result<(), GameError> {
        let sp = self.g46().shares.share_percent(corp);
        if sp == 0 {
            return Ok(());
        }
        let mut payees: Vec<EntityId> = self.players.iter().map(|p| EntityId::player(p.id)).collect();
        payees.extend(self.g46().corporations.iter().map(|c| EntityId::corporation(c)));
        for h in payees {
            let pct = self.g1846_percent_of(&h, corp);
            if pct == 0 {
                continue;
            }
            let amount = ((pct as f64 / sp as f64) * per_share).ceil() as i32;
            if amount != 0 {
                self.g1846_spend(&EntityId::bank(), amount, &h)?;
            }
        }
        Ok(())
    }

    /// G1846 Dividend#share_price_change on the amount paid out: below half
    /// the price left once; at least the price right once, twice the price
    /// right twice, three times (at $165 or more) right three times.
    fn g1846_dividend_price_change(&mut self, corp: &str, revenue: i32) {
        let Some(price) = self.g1846_price(corp) else { return };
        if revenue < price / 2 {
            self.g1846_move_left(corp);
            return;
        }
        let mut times = 0;
        if revenue >= price {
            times = 1;
        }
        if revenue >= price * 2 {
            times = 2;
        }
        if revenue >= price * 3 && price >= 165 {
            times = 3;
        }
        for _ in 0..times {
            self.g1846_move_right(corp);
        }
    }

    // -----------------------------------------------------------------------
    // G1846::Step::Bankrupt
    // -----------------------------------------------------------------------

    pub(crate) fn g1846_bankrupt_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1846_or_entity().as_deref() != Some(c.as_str()) {
            return vec![];
        }
        vec!["bankrupt"]
    }

    /// G1846 Bankrupt#process_bankrupt.
    pub(crate) fn g1846_bankrupt_process(&mut self, ent: &Ent) -> Result<(), GameError> {
        let Ent::Corp(corp) = ent else { return err("Bankrupt: not a corporation") };
        let corp = corp.clone();
        let Some(pid) = self.g1846_operator_owner(&corp).player_id() else {
            return err(format!("{corp} has no president"));
        };
        // `@game.active_step.last_share_issued_price = nil` (below): only
        // BuyTrain has it, so Ruby raises (NoMethodError) for a bankruptcy
        // declared while another step blocks — the printed rules' "cannot
        // buy its train" too; refused up front (the state Ruby leaves is
        // never kept: its exception rejects the action)
        if self.g1846_active_step().map(|i| self.r46().steps[i]) != Some(Step::BuyTrain) {
            return err(format!("{corp} cannot go bankrupt before it must buy a train"));
        }
        // the corporation issues as many shares as it can
        if let Some(b) = self.g1846_emergency_issuable_bundles(&corp).into_iter().max_by_key(|b| self.g1846_bundle_num_shares(b)) {
            self.g1846_pool_sell_shares(&b, true)?;
            for _ in 0..self.g1846_bundle_num_shares(&b) {
                self.g1846_move_left(&corp);
            }
            self.or46m().emergency_issued = true;
        }
        if !self.g1846_can_go_bankrupt(pid, &corp) {
            return err(format!(
                "Cannot go bankrupt. {corp}'s cash plus the president's cash and sellable shares total {}, and the \
                 cheapest train in the Depot costs {}.",
                self.g1846_total_emr_buying_power(pid, &corp),
                self.g1846_min_depot_price()
            ));
        }
        // the president sells all normally allowed shares (the largest
        // sellable bundle of each corporation, `shares_by_corporation(sorted:
        // true)` order)
        let me = EntityId::player(pid);
        for c in self.g1846_player_corps_sorted(pid) {
            if self.g1846_at(&c).is_none() {
                continue;
            }
            let best = self.g1846_sellable_bundles(pid, &c).into_iter().max_by_key(|b| self.g1846_bundle_price_b(b));
            if let Some(b) = best {
                self.g1846_sell_shares_and_change_price(&b)?;
            }
        }
        // then everything else, regardless of the 50% and the presidency, no
        // price moves; a corporation left with no president (price above 0)
        // goes into receivership
        for c in self.g1846_player_corps_sorted(pid) {
            if self.g1846_at(&c).is_none() {
                continue;
            }
            let held = self.g1846_shares_of(&me, &c);
            if held.is_empty() {
                continue;
            }
            let mut b = Bundle { corp: c.clone(), shares: held, percent: 0, share_price: None };
            b.percent = self.g1846_bundle_sum(&b);
            self.g1846_pool_sell_shares(&b, true)?;
            if self.g1846_corp_owner(&c) == me && self.g1846_price(&c).map_or(false, |p| p > 0) {
                if let Some(cs) = self.g46m().corps.get_mut(&c) {
                    cs.owner = EntityId::market();
                }
            }
        }
        self.or46m().last_share_issued_price = None;
        self.or46m().last_share_sold_price = None;
        // the player's minors close, then the player's companies
        let minors: Vec<String> =
            self.g46().minors.iter().filter(|m| self.corporations[self.g1846_ci(m)].owner_id == me).cloned().collect();
        for m in minors {
            self.g1846_close_corporation(&m);
        }
        // the player's private companies: the bank's, inert until phase III (the designer's ruling; Ruby closes
        // them); the minors' own company cards close with their minors, as Ruby's
        let comps = self.g46().player_companies.get(&pid).cloned().unwrap_or_default();
        for co in comps {
            if self.g1846_is_minor(&co) {
                self.g1846_close_company(&co);
            } else {
                self.g1846_company_to_bank_inert(&co);
            }
        }
        let cash = self.g1846_player_cash(pid);
        if cash > 0 {
            self.g1846_spend(&me, cash, &EntityId::corporation(&corp))?;
        }
        let closing: Vec<String> =
            self.g46().corporations.iter().filter(|c| self.g1846_cell(c).map_or(false, |x| x.close())).cloned().collect();
        for c in closing {
            self.g1846_close_corporation(&c);
        }
        // rules 4.31 / 6.88 NOTE: the bankruptcy's sales may alter the order of the corporations still to operate
        // this round; the rest of the round is re-sorted (base Ruby's Step::Bankrupt `recalculate_order`; G1846's
        // override doesn't)
        self.g1846_or_recalculate_order();
        // declare_bankrupt
        if self.players.iter().any(|p| p.id == pid && p.bankrupt) {
            return err("already bankrupt");
        }
        self.g1846_player_mut(pid).bankrupt = true;
        Ok(())
    }

    /// `player.shares_by_corporation(sorted: true)`: the corporations the
    /// player holds certificates of (an empty entry counts), sorted by
    /// `Corporation#<=>`.
    pub(crate) fn g1846_player_corps_sorted(&self, pid: u32) -> Vec<String> {
        let me = EntityId::player(pid);
        let held: Vec<String> = self.g46().shares.all.iter().filter(|s| s.owner == me).map(|s| s.corp.clone()).collect();
        let mut v: Vec<String> = self.g1846_corporations_sorted(false).into_iter().filter(|c| held.contains(c)).collect();
        for c in held {
            if !v.contains(&c) {
                v.push(c);
            }
        }
        v
    }

    /// `can_go_bankrupt?`: the corporation, its emergency issue and its
    /// president's cash and sellable shares together can't buy the
    /// cheapest depot train.
    pub(crate) fn g1846_can_go_bankrupt(&self, pid: u32, corp: &str) -> bool {
        self.g1846_total_emr_buying_power(pid, corp) < self.g1846_min_depot_price()
    }

    /// G1846#total_emr_buying_power.
    pub(crate) fn g1846_total_emr_buying_power(&self, pid: u32, corp: &str) -> i32 {
        let issuable = self.g1846_emergency_issuable_cash(corp);
        let emergency = issuable == 0;
        self.corporations[self.g1846_ci(corp)].cash + issuable + self.g1846_liquidity(pid, emergency)
    }

    /// `emergency_issuable_cash` (the largest emergency bundle's price).
    pub(crate) fn g1846_emergency_issuable_cash(&self, corp: &str) -> i32 {
        self.g1846_emergency_issuable_bundles(corp)
            .into_iter()
            .max_by_key(|b| self.g1846_bundle_num_shares(b))
            .map_or(0, |b| self.g1846_bundle_price_b(&b))
    }

    /// Game::Base#liquidity(player, emergency:).
    pub(crate) fn g1846_liquidity(&self, pid: u32, emergency: bool) -> i32 {
        let mut value = self.g1846_player_cash(pid);
        let me = EntityId::player(pid);
        let held: Vec<String> = {
            let mut v: Vec<String> = Vec::new();
            for s in self.g46().shares.all.iter().filter(|s| s.owner == me) {
                if !v.contains(&s.corp) {
                    v.push(s.corp.clone());
                }
            }
            v
        };
        if emergency {
            for c in held {
                value += self.g1846_sellable_bundles(pid, &c).iter().map(|b| self.g1846_bundle_price_b(b)).max().unwrap_or(0);
            }
        } else {
            for c in held {
                let operated = self.g46().corps.get(&c).map_or(false, |x| x.operated);
                if !operated && self.g1846_corp_owner(&c) != me {
                    continue;
                }
                // value_for_dumpable
                let best = self
                    .g1846_bundles_for_corporation(&me, &c)
                    .into_iter()
                    .filter(|b| self.g1846_can_dump(&me, b) && self.g1846_fit_in_bank(b))
                    .map(|b| self.g1846_bundle_price_b(&b))
                    .max()
                    .unwrap_or(0);
                value += best;
            }
        }
        value
    }

    /// `SharePool#fit_in_bank?`.
    pub(crate) fn g1846_fit_in_bank(&self, b: &Bundle) -> bool {
        b.percent + self.g1846_percent_of(&EntityId::market(), &b.corp) <= self.fam46().market_share_limit
    }

    /// Game::Base#sellable_bundles (G1846: none of a receivership
    /// corporation): the bundles the memoized active step's `can_sell?`
    /// allows (only BuyTrain and BuySellParShares answer it).
    pub(crate) fn g1846_sellable_bundles(&self, pid: u32, corp: &str) -> Vec<Bundle> {
        if self.g1846_receivership(corp) {
            return Vec::new();
        }
        let Some(ai) = self.g1846_active_step() else { return Vec::new() };
        let me = EntityId::player(pid);
        match self.r46().steps[ai] {
            Step::BuyTrain => self
                .g1846_bundles_for_corporation(&me, corp)
                .into_iter()
                .filter(|b| self.g1846_ebuy_can_sell(pid, b))
                .collect(),
            Step::BuySellParShares => self
                .g1846_bundles_for_corporation(&me, corp)
                .into_iter()
                .filter(|b| self.g1846_can_sell(pid, b))
                .collect(),
            _ => Vec::new(),
        }
    }

    // -----------------------------------------------------------------------
    // The game hooks
    // -----------------------------------------------------------------------

    /// G1846#special_tile_lay? of the last action (a LayTile by MC, O&I or
    /// Little Miami).
    fn g1846_special_tile_lay_last(&self) -> Option<String> {
        let la = self.g46().last_action.as_ref()?;
        if la.lay_tile && [MC, OI, LM].contains(&la.entity.as_str()) {
            Some(la.entity.clone())
        } else {
            None
        }
    }

    /// G1846#check_special_tile_lay: after a paired company lay, any action
    /// by another entity forfeits the company's second lay.
    fn g1846_check_special_tile_lay(&mut self, action: &Action) {
        let Some(co) = self.g1846_special_tile_lay_last() else { return };
        let Some(a) = self.g1846_company_ability(&co, "tile_lay") else { return };
        if action.entity_id() == co {
            return;
        }
        self.g1846_remove_ability(&a);
    }

    /// G1846#psuedo_special_tile_lay?: a LayTile by the owner of MC, O&I or
    /// Little Miami.
    fn g1846_pseudo_special_tile_lay(&self, action: &Action) -> bool {
        if !matches!(action, Action::LayTile { .. }) {
            return false;
        }
        let e = action.entity_id();
        [MC, OI, LM].iter().any(|c| {
            self.g1846_co_idx(c).map_or(false, |i| self.companies[i].owner.corp_sym() == Some(e))
        })
    }

    fn g1846_little_miami_action(&self, action: &Action) -> bool {
        action.entity_id() == LM && matches!(action, Action::LayTile { .. } | Action::Pass { .. })
    }

    /// G1846#preprocess_action: Little Miami's check before its first lay,
    /// then the forfeit (not for a corporation's own lay).
    pub(crate) fn g1846_preprocess_action(&mut self, action: &Action) -> Result<(), GameError> {
        if self.g1846_little_miami_action(action) {
            if self.g46().lm.hexes_laid.is_none() {
                self.g46m().lm.hexes_laid = Some(Vec::new());
            }
            if self.g46().lm.hexes_laid.as_ref().map_or(false, |v| v.is_empty()) && self.g1846_lm_connected() {
                return err("H12 and G13 are already connected, cannot use Little Miami");
            }
            if let Action::LayTile { hex_id, .. } = action {
                let exits = self.hex_idx.get(hex_id.as_str()).map(|&hi| self.g1846_tile_exits(hi)).unwrap_or_default();
                let lm = &mut self.g46m().lm;
                lm.before_exits.retain(|(h, _)| h != hex_id);
                lm.before_exits.push((hex_id.clone(), exits));
            }
        }
        if !self.g1846_pseudo_special_tile_lay(action) {
            self.g1846_check_special_tile_lay(action);
        }
        Ok(())
    }

    /// G1846#action_processed: IC's par subsidy, the forfeit, Little
    /// Miami's checks after it, then Game::Base's (the close cell), then
    /// `@last_action`.
    pub(crate) fn g1846_action_processed_full(&mut self, action: &Action) -> Result<(), GameError> {
        self.g1846_ic_par_subsidy(action);
        self.g1846_check_special_tile_lay(action);
        self.g1846_postprocess_little_miami(action)?;
        self.g1846_base_action_processed();
        self.g46m().last_action =
            Some(super::operating::LastAction { entity: action.entity_id().to_string(), lay_tile: matches!(action, Action::LayTile { .. }) });
        Ok(())
    }

    fn g1846_postprocess_little_miami(&mut self, action: &Action) -> Result<(), GameError> {
        if !self.g1846_little_miami_action(action) {
            return Ok(());
        }
        if let Action::LayTile { hex_id, .. } = action {
            let after = self.hex_idx.get(hex_id.as_str()).map(|&hi| self.g1846_tile_exits(hi)).unwrap_or_default();
            let before = self.g46().lm.before_exits.iter().find(|(h, _)| h == hex_id).map(|x| x.1.clone()).unwrap_or_default();
            let new: Vec<u8> = after.into_iter().filter(|e| !before.contains(e)).collect();
            let lm = &mut self.g46m().lm;
            lm.new_exits.retain(|(h, _)| h != hex_id);
            lm.new_exits.push((hex_id.clone(), new));
            if lm.hexes_laid.as_deref() == Some(&[hex_id.clone()][..]) {
                return err("Cannot lay and upgrade a tile in the same hex with Little Miami");
            }
            lm.hexes_laid.get_or_insert_with(Vec::new).push(hex_id.clone());
        }
        if self.g1846_company_ability(LM, "tile_lay").is_some() {
            return Ok(());
        }
        self.g1846_check_little_miami_after()?;
        let fam = self.fam46();
        self.g1846_remove_icons(fam.little_miami_hexes, fam.ability_icon(LM));
        Ok(())
    }

    /// Game::Base#action_processed: the corporations on the close cell
    /// close; if that leaves the (memoized) active step nothing for the
    /// current entity, the round skips its steps and moves on.
    fn g1846_base_action_processed(&mut self) {
        if !self.g1846_close_corporations_in_close_cell() {
            return;
        }
        // `active_step&.actions(current_entity)&.empty?`: the memo (set by
        // after_process, kept unless the closing forced the next entity)
        let Some(bi) = self.g1846_active_step() else { return };
        let Some(ent) = self.g1846_game_current_entity() else { return };
        if !self.g1846_step_actions(bi, &ent).is_empty() {
            return;
        }
        self.g1846_skip_steps();
        match self.r46().kind {
            RoundKind::Stock => self.g1846_stock_next_entity_after_close(),
            RoundKind::Operating => self.g1846_or_next_entity(),
            RoundKind::Draft => {}
        }
    }

    /// `Game#current_entity` (`@round.active_step&.current_entity`, the
    /// memoized step).
    pub(crate) fn g1846_game_current_entity(&self) -> Option<Ent> {
        let i = self.g1846_active_step()?;
        self.g1846_step_current_entity(i)
    }

    // -----------------------------------------------------------------------
    // Phase events
    // -----------------------------------------------------------------------

    /// G1846#event_close_companies!: the minors close, the LSL and Little
    /// Miami icons go, a Steamboat no corporation owns loses its bonuses,
    /// then every company closes but a corporation's Mail Contract.
    pub(crate) fn g1846_event_close_companies(&mut self) {
        let minors = self.g46().minors.clone();
        for m in minors {
            self.g1846_close_corporation(&m);
        }
        let fam = self.fam46();
        self.g1846_remove_icons(fam.lsl_hexes, fam.ability_icon(LSL));
        self.g1846_remove_icons(fam.little_miami_hexes, fam.ability_icon(LM));
        let sc = super::stock::STEAMBOAT;
        let sc_corp_owned = self.g1846_co_idx(sc).map_or(false, |i| self.companies[i].owner.is_corporation());
        if self.g1846_co_idx(sc).is_some() && !sc_corp_owned {
            self.g1846_remove_steamboat_bonuses();
        }
        // Game::Base#event_close_companies!
        let comps = self.g46().companies.clone();
        for co in comps {
            let Some(i) = self.g1846_co_idx(&co) else { continue };
            if self.companies[i].closed {
                continue;
            }
            let keep = self
                .g1846_abilities_ex(&Ent::Company(co.clone()), Some("close"), &[], Some("any"), true, true)
                .iter()
                .any(|a| a.def.on_phase == "never");
            if keep {
                continue;
            }
            self.g1846_close_company(&co);
        }
    }

    /// G1846#remove_steamboat_bonuses!.
    fn g1846_remove_steamboat_bonuses(&mut self) {
        let sc = super::stock::STEAMBOAT;
        let fam = self.fam46();
        for h in fam.steamboat_hexes {
            if self.g1846_hex_assigned(h, sc) {
                self.g1846_unassign_hex(h, sc);
            }
        }
        let corps = self.g46().corporations.clone();
        for c in corps {
            if self.g1846_corp_assigned(&c, sc) {
                self.g1846_unassign_corp(&c, sc);
            }
        }
        self.g1846_remove_icons(fam.steamboat_hexes, Some("port"));
    }

    /// G1846#event_remove_bonuses!: every assignment goes (corporations',
    /// then hexes'), and the Boomtown, Steamboat and Meat Packing icons.
    pub(crate) fn g1846_event_remove_bonuses(&mut self) {
        let corps = self.g46().corporations.clone();
        for c in corps {
            self.g46m().corp_assign.remove(&c);
        }
        self.g46m().hex_assign.clear();
        let fam = self.fam46();
        self.g1846_remove_icons(fam.boomtown_hexes, fam.ability_icon("BT"));
        self.g1846_remove_icons(fam.steamboat_hexes, fam.ability_icon("SC"));
        self.g1846_remove_icons(fam.meat_hexes, fam.ability_icon("MPC"));
    }

    /// The phase's `trigger_events!` (Phase#setup_phase!): the companies'
    /// `close` abilities on this phase (none in 1846), then every company's
    /// and corporation's abilities with `remove:` this phase.
    pub(crate) fn g1846_phase_trigger_events(&mut self, name: &str) {
        let comps = self.g46().companies.clone();
        for co in comps {
            self.g1846_remove_ability_when(&co, true, name);
        }
        let corps = self.g46().corporations.clone();
        for c in corps {
            self.g1846_remove_ability_when(&c, false, name);
        }
    }
}
