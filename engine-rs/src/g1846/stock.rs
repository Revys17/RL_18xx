//! The stock round: a port of `Engine::Round::Stock` and
//! `G1846::Step::BuySellParShares` (on Engine::Step::BuySellParShares and
//! `ShareBuying`), with the game hooks the round runs into
//! (`G1846#action_processed`'s IC subsidy, `Game::Base#action_processed`'s
//! close cell) — docs/RUST_PORT_1817_1871_1846.md §8.2 mechanisms 3 and 4.
//!
//! A turn: sales first (SELL_BUY_ORDER :sell_buy), each corporation's
//! shares sold in ONE block a turn (MUST_SELL_IN_BLOCKS), then one purchase
//! (a par, or one share from the treasury at market — CAPITALIZATION
//! :incremental, the corporation is paid — or from the pool). A president
//! may sell before the corporation has operated (SELL_AFTER
//! :p_any_operate); a sale by the president moves the price one step left
//! (SELL_MOVEMENT :left_block_pres); nothing sold this round can be bought
//! back. At the round's end a sold-out corporation moves right and one with
//! shares in the pool moves left once (POOL_SHARE_DROP :down_block).
//!
//! **R17, the receivership certificate buy** (G1846's override, kept as
//! Ruby has it): a receivership corporation's president's certificate in
//! the pool can be bought only by a player already holding a share, and is
//! bought as a 10% bundle — priced as one share, counted against the cap at
//! its 20%. `SharePool#transfer_shares` then moves `share_holders` by 10%
//! while the 20% certificate moves, and the presidency swap that follows
//! takes the new president's first two certificates to the pool: with one
//! share held before, the buyer ends with the president's certificate
//! alone and the hash agrees (+10%); with two or more, the buyer's hash
//! entry is 10% above the certificates held. The engine reproduces the
//! certificates and the hash both, and every later read of the hash
//! (presidency, `sold_out?`, the pool count) reads it as Ruby does.
//!
//! The operating round that follows starts as Ruby's does: the privates
//! pay their owners (`payout_companies`), the operating order is the
//! floated minors then the floated corporations (ascending by price in OR
//! 1.1), and the round waits on a player-owned Steamboat (G1846's Assign)
//! or the first operator's TrackAndToken. Its steps are the operating
//! round's stage.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::corp::Bundle;
use super::{err, Ent, RoundKind, Step};

/// What `@round.current_actions` holds, as the step reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Cur {
    Par,
    BuyShares,
    SellShares,
}

impl Cur {
    /// `PURCHASE_ACTIONS` (BuyCompany, BuyShares, Par).
    fn purchase(self) -> bool {
        matches!(self, Cur::Par | Cur::BuyShares)
    }
}

/// `@round.players_sold[player][corporation]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sold {
    Now,
    Prev,
}

/// BuySellParShares' round state (`round_state`): fresh each stock round.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StockSt {
    pub players_sold: BTreeMap<u32, BTreeMap<String, Sold>>,
    pub players_bought: BTreeMap<u32, BTreeMap<String, i32>>,
    pub current_actions: Vec<Cur>,
    pub bought_from_ipo: bool,
}

/// G1846#illinois_central (`corporation_by_id('IC')`).
pub const IC: &str = "IC";
/// G1846#steamboat (`company_by_id('SC')`).
pub const STEAMBOAT: &str = "SC";

impl BaseGame {
    pub(crate) fn sr46(&self) -> &StockSt {
        &self.r46().stock
    }
    pub(crate) fn sr46m(&mut self) -> &mut StockSt {
        &mut self.r46m().stock
    }

    fn g1846_bsps_index(&self) -> Option<usize> {
        self.r46().step_index(Step::BuySellParShares)
    }

    /// BuySellParShares' current entity: the player whose turn it is.
    pub(crate) fn g1846_bsps_current_player(&self) -> Option<u32> {
        match self.g1846_round_entity()? {
            Ent::Player(p) => Some(p),
            _ => None,
        }
    }

    /// `bought?`.
    pub(crate) fn g1846_bought(&self) -> bool {
        self.sr46().current_actions.iter().any(|c| c.purchase())
    }

    fn g1846_sold_flag(&self, pid: u32, corp: &str) -> Option<Sold> {
        self.sr46().players_sold.get(&pid).and_then(|m| m.get(corp)).copied()
    }

    pub(crate) fn g1846_pass_player(&mut self, pid: u32) {
        if !self.g46().passed_players.contains(&pid) {
            self.g46m().passed_players.push(pid);
        }
    }

    // -----------------------------------------------------------------------
    // Selling
    // -----------------------------------------------------------------------

    /// Engine `can_sell?(entity, bundle)` as 1846 sets it.
    pub(crate) fn g1846_can_sell(&self, pid: u32, b: &Bundle) -> bool {
        let me = EntityId::player(pid);
        if self.g1846_bundle_owner(b) != me {
            return false;
        }
        // check_sale_timing (SELL_AFTER :p_any_operate)
        let operated = self.g46().corps.get(&b.corp).map_or(false, |c| c.operated);
        let timing = operated || self.g1846_corp_owner(&b.corp) == me;
        // no TURN_SELL_LIMIT; MUST_SELL_IN_BLOCKS; can_sell_order? (:sell_buy)
        // = !bought?; fit_in_bank? (the pool's certificates + the bundle
        // within MARKET_SHARE_LIMIT); can_dump?
        let pool_pct = self.g1846_percent_of(&EntityId::market(), &b.corp);
        timing
            && self.g1846_sold_flag(pid, &b.corp) != Some(Sold::Now)
            && !self.g1846_bought()
            && b.percent + pool_pct <= self.fam46().market_share_limit
            && self.g1846_can_dump(&me, b)
    }

    pub(crate) fn g1846_can_sell_any_bundles(&self, pid: u32, corp: &str) -> bool {
        self.g1846_bundles_for_corporation(&EntityId::player(pid), corp).iter().any(|b| self.g1846_can_sell(pid, b))
    }

    pub(crate) fn g1846_can_sell_any(&self, pid: u32) -> bool {
        self.g46().corporations.iter().any(|c| self.g1846_can_sell_any_bundles(pid, c))
    }

    /// `must_sell?(entity)`: over the cert limit, or over a corporation's
    /// holding cap, with something sellable.
    pub(crate) fn g1846_must_sell(&self, pid: u32) -> bool {
        if !self.g1846_can_sell_any(pid) {
            return false;
        }
        if self.g1846_num_certs(pid) > self.g1846_cert_limit() {
            return true;
        }
        let me = EntityId::player(pid);
        self.g46()
            .corporations
            .iter()
            .any(|c| !self.g1846_holding_ok(&me, c, 0) && self.g1846_can_sell_any_bundles(pid, c))
    }

    // -----------------------------------------------------------------------
    // Buying
    // -----------------------------------------------------------------------

    /// ShareBuying#can_gain? (no share from a player: BUY_SHARE_FROM_OTHER_PLAYER
    /// false). The cap reads the certificates' percent (`common_percent`),
    /// which for the receivership buy is the 20% certificate's.
    pub(crate) fn g1846_can_gain(&self, pid: u32, b: &Bundle) -> bool {
        if self.g1846_bundle_owner(b).is_player() {
            return false;
        }
        let me = EntityId::player(pid);
        self.g1846_holding_ok(&me, &b.corp, self.g1846_bundle_sum(b))
            && self.g1846_num_certs(pid) < self.g1846_cert_limit()
    }

    /// G1846 `can_buy?(entity, bundle)`: the receivership override, then
    /// Engine's (one purchase a turn: no 1846 cell is `multiple_buy`).
    pub(crate) fn g1846_can_buy(&self, pid: u32, b: &Bundle) -> bool {
        let me = EntityId::player(pid);
        let mut b = b.clone();
        if self.g1846_receivership(&b.corp) && self.g1846_bundle_presidents_share(&b).is_some() {
            if self.g1846_num_shares_of(&me, &b.corp) == 0 {
                return false;
            }
            b.percent = 10;
        }
        if !self.g1846_bundle_buyable(&b) || self.g1846_bundle_owner(&b) == me {
            return false;
        }
        self.g1846_player_cash(pid) >= self.g1846_bundle_price(&b.corp, b.percent)
            && self.g1846_sold_flag(pid, &b.corp).is_none()
            && !self.g1846_bought()
            && self.g1846_can_gain(pid, &b)
    }

    /// `can_buy_shares?(entity, shares)` over one holder's certificates of a
    /// corporation: the smallest buyable one must be affordable and
    /// gainable.
    fn g1846_can_buy_shares(&self, pid: u32, holder: &EntityId, corp: &str) -> bool {
        let shares = self.g1846_shares_of(holder, corp);
        if shares.is_empty() {
            return false;
        }
        if self.g1846_sold_flag(pid, corp).is_some() || self.g1846_bought() {
            return false;
        }
        let mut min: Option<(u32, i32)> = None;
        for i in shares {
            let Some(s) = self.g1846_share(corp, i) else { continue };
            if !s.buyable {
                continue;
            }
            if min.map_or(true, |(_, p)| s.percent < p) {
                min = Some((i, s.percent));
            }
        }
        let Some((i, pct)) = min else { return false };
        let b = Bundle { corp: corp.to_string(), shares: vec![i], percent: pct };
        self.g1846_player_cash(pid) >= self.g1846_bundle_price(corp, pct) && self.g1846_can_gain(pid, &b)
    }

    /// `can_buy_any?`: from the pool, or from an ipoed corporation's
    /// treasury.
    pub(crate) fn g1846_can_buy_any(&self, pid: u32) -> bool {
        let corps = self.g46().corporations.clone();
        let pool = EntityId::market();
        if corps.iter().any(|c| self.g1846_can_buy_shares(pid, &pool, c)) {
            return true;
        }
        corps.iter().any(|c| {
            self.g46().corps.get(c).map_or(false, |s| s.ipoed)
                && self.g1846_can_buy_shares(pid, &EntityId::corporation(c), c)
        })
    }

    /// `@game.can_par?`: not yet ipoed (no 1846 corporation pars via an
    /// exchange, needs a token or is unparrable).
    pub(crate) fn g1846_can_par(&self, corp: &str) -> bool {
        !self.g46().corps.get(corp).map_or(true, |c| c.ipoed)
    }

    /// The corporation's first treasury certificate (`corporation.shares.first`,
    /// `ipo_shares.first`).
    pub(crate) fn g1846_first_treasury_share(&self, corp: &str) -> Option<Bundle> {
        let i = *self.g1846_shares_of(&EntityId::corporation(corp), corp).first()?;
        let pct = self.g1846_share(corp, i)?.percent;
        Some(Bundle { corp: corp.to_string(), shares: vec![i], percent: pct })
    }

    /// `can_ipo_any?`: nothing bought this turn, and a corporation in play
    /// can be parred with its first certificate affordable (priced at the
    /// lowest par before the par: `min_price`).
    pub(crate) fn g1846_can_ipo_any(&self, pid: u32) -> bool {
        !self.g1846_bought()
            && self.g46().corporations.iter().any(|c| {
                self.g1846_can_par(c) && self.g1846_first_treasury_share(c).map_or(false, |b| self.g1846_can_buy(pid, &b))
            })
    }

    /// BuySellParShares#actions(entity).
    pub(crate) fn g1846_bsps_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Player(pid) = *ent else { return Vec::new() };
        if self.g1846_bsps_current_player() != Some(pid) {
            return Vec::new();
        }
        if self.g1846_must_sell(pid) {
            return vec!["sell_shares"];
        }
        let mut out = Vec::new();
        if self.g1846_can_buy_any(pid) {
            out.push("buy_shares");
        }
        if self.g1846_can_ipo_any(pid) {
            out.push("par");
        }
        // buy_company: no 1846 phase has can_buy_companies_from_other_players,
        // and no company is ever the bank's (`buyable_bank_owned_companies`)
        if self.g1846_can_sell_any(pid) {
            out.push("sell_shares");
        }
        if !out.is_empty() {
            out.push("pass");
        }
        out
    }

    // -----------------------------------------------------------------------
    // Processing
    // -----------------------------------------------------------------------

    pub(crate) fn g1846_bsps_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(pid) = *ent else {
            return err("1846: only a player acts in the stock round");
        };
        match action {
            Action::Par { corporation_sym, share_price, .. } => self.g1846_sr_par(pid, corporation_sym, *share_price),
            Action::BuyShares { corporation_sym, percent, share_indices, .. } => {
                let b = self.g1846_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                self.g1846_sr_buy(pid, b)
            }
            Action::SellShares { corporation_sym, percent, share_indices, .. } => {
                let b = self.g1846_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                self.g1846_sr_sell(pid, &b)
            }
            Action::Pass { .. } => {
                self.g1846_bsps_pass();
                Ok(())
            }
            _ => err(format!("1846: BuySellParShares cannot process {}", action.action_type())),
        }
    }

    /// `track_action`: the player acted last; the action joins the turn's.
    fn g1846_track_action(&mut self, pid: u32, cur: Cur) {
        self.r46m().last_to_act = Some(pid);
        self.sr46m().current_actions.push(cur);
    }

    /// Engine BuySellParShares#process_par. The par price must be a par
    /// cell of a corporation in play (Ruby resolves any cell by its id and
    /// any corporation, removed ones too; the printed rules allow neither,
    /// the site never sends either, and no recorded game has one).
    fn g1846_sr_par(&mut self, pid: u32, corp: &str, price: i32) -> Result<(), GameError> {
        if !self.g46().corporations.iter().any(|c| c == corp) {
            return err(format!("{corp} is not in the game"));
        }
        let Some(at) = self.g46().market.find_price(price) else {
            return err(format!("1846: no share price {price}"));
        };
        if !self.g46().market.cell(at).map_or(false, |c| c.can_par()) {
            return err(format!("1846: {price} is not a par price"));
        }
        if !self.g1846_can_par(corp) {
            return err(format!("{corp} cannot be parred"));
        }
        // par_corporation (STOCK_MARKET_TOKEN_TIMING :par: on the market at par)
        self.g1846_move_to(corp, at);
        let Some(b) = self.g1846_first_treasury_share(corp) else {
            return err(format!("{corp} has no share to par"));
        };
        *self.sr46m().players_bought.entry(pid).or_default().entry(corp.to_string()).or_default() += b.percent;
        self.g1846_share_buying_buy(pid, &b)?;
        // after_par: no 1846 company carries a :shares ability
        self.g1846_track_action(pid, Cur::Par);
        Ok(())
    }

    /// G1846 BuySellParShares#process_buy_shares: the receivership
    /// president's certificate is bought as a 10% bundle (R17); then
    /// Engine's. A certificate of a corporation not yet parred is refused
    /// (the printed rules: a corporation is started by its par; Ruby's
    /// `can_buy?` would sell its treasury certificates at the lowest par
    /// price whenever the player may buy some other share — the president's
    /// certificate so bought leaves a floated corporation with no price,
    /// on which Ruby's operating order raises; the site never offers it and
    /// no recorded game has one).
    fn g1846_sr_buy(&mut self, pid: u32, mut b: Bundle) -> Result<(), GameError> {
        if self.g1846_bundle_owner(&b).is_corporation() && !self.g46().corps.get(&b.corp).map_or(false, |c| c.ipoed) {
            return err(format!("{} has not been parred", b.corp));
        }
        if self.g1846_receivership(&b.corp) && self.g1846_bundle_presidents_share(&b).is_some() {
            b.percent = 10;
        }
        *self.sr46m().players_bought.entry(pid).or_default().entry(b.corp.clone()).or_default() += b.percent;
        if self.g1846_bundle_owner(&b).is_corporation() {
            self.sr46m().bought_from_ipo = true;
        }
        self.g1846_share_buying_buy(pid, &b)?;
        self.g1846_track_action(pid, Cur::BuyShares);
        Ok(())
    }

    /// ShareBuying#buy_shares: `check_legal_buy` (`can_buy?`), the pool's
    /// buy, then the home token once floated (HOME_TOKEN_TIMING :float).
    fn g1846_share_buying_buy(&mut self, pid: u32, b: &Bundle) -> Result<(), GameError> {
        if !self.g1846_can_buy(pid, b) {
            return err(format!("Cannot buy a share of {}", b.corp));
        }
        self.g1846_pool_buy_shares(&EntityId::player(pid), b)?;
        let ci = self.g1846_ci(&b.corp);
        if self.corporations[ci].floated {
            self.g1846_place_home_token(&b.corp);
        }
        Ok(())
    }

    /// Engine BuySellParShares#process_sell_shares.
    fn g1846_sr_sell(&mut self, pid: u32, b: &Bundle) -> Result<(), GameError> {
        if !self.g1846_can_sell(pid, b) {
            return err(format!("Cannot sell shares of {}", b.corp));
        }
        self.sr46m().players_sold.entry(pid).or_default().insert(b.corp.clone(), Sold::Now);
        self.g1846_sell_shares_and_change_price(b)?;
        self.g1846_track_action(pid, Cur::SellShares);
        Ok(())
    }

    /// BuySellParShares#pass! (also its `skip!`): the step passes; a turn
    /// that did something unpasses the player, an empty one passes them.
    pub(crate) fn g1846_bsps_pass(&mut self) {
        if let Some(i) = self.g1846_bsps_index() {
            self.r46m().passed[i] = true;
        }
        let Some(p) = self.g1846_bsps_current_player() else { return };
        if !self.sr46().current_actions.is_empty() {
            self.r46m().pass_order.retain(|&x| x != p);
            self.g1846_unpass_player(p);
        } else {
            if !self.r46().pass_order.contains(&p) {
                self.r46m().pass_order.push(p);
            }
            self.g1846_pass_player(p);
        }
    }

    /// BuySellParShares#setup (each turn's start): the sales of earlier
    /// turns become `:prev`; the turn's actions cleared.
    pub(crate) fn g1846_bsps_setup(&mut self) {
        let st = self.sr46m();
        for m in st.players_sold.values_mut() {
            for v in m.values_mut() {
                *v = Sold::Prev;
            }
        }
        st.current_actions.clear();
        st.bought_from_ipo = false;
    }

    // -----------------------------------------------------------------------
    // The game's hooks
    // -----------------------------------------------------------------------

    /// G1846#action_processed (then Game::Base's): IC's par subsidy (its
    /// `remove: 'par'` ability goes, the bank pays it its par price), then
    /// the corporations on the close cell close; if that leaves the acting
    /// entity nothing to do, the round moves on. (The forfeit of a paired
    /// company lay and Little Miami's checks are the operating round's.)
    ///
    /// Ruby asks the round's MEMOIZED `active_step` there (`@active_step
    /// ||=`, set by `after_process` and kept until the next action clears
    /// it): the step that was blocking before the corporations closed, even
    /// if the closing left it nothing (the next player could buy the
    /// closing corporation's pool shares at $0 until it closed). So the step
    /// is taken before the closing and asked after it. The memo also cuts
    /// the round's `next_entity!` there to ONE step (`start_entity`'s
    /// `next_entity! unless active_step` reads the stale memo), with two
    /// consequences, both checked against Ruby on the wire fuzz:
    /// - if that step's player has nothing to do and passes and so every
    ///   player has passed, the round ends WITHOUT `finish_round` (no
    ///   sold-out or pool moves at that stock round's end) — the engine does
    ///   the same;
    /// - if a player who has not passed is left, Ruby's round has no active
    ///   step and stops (any action: "No step found"): a Ruby dead end, where
    ///   the engine follows the printed rules and goes on to the next player
    ///   who can act (`g1846_stock_next_entity`).
    pub(crate) fn g1846_action_processed(&mut self, action: &Action) {
        let memo = self.g1846_active_step();
        if let Action::Par { corporation_sym, share_price, .. } = action {
            if corporation_sym == IC {
                let abil = self.fam46().corporation_abilities_of(IC);
                for (i, a) in abil.iter().enumerate() {
                    if a.remove == "par" && !self.g46().removed_abilities.iter().any(|(e, j)| e == IC && *j == i) {
                        self.g46m().removed_abilities.push((IC.to_string(), i));
                    }
                }
                let _ = self.g1846_spend(&EntityId::bank(), *share_price, &EntityId::corporation(IC));
            }
        }
        if self.g1846_close_corporations_in_close_cell() {
            let Some(bi) = memo else { return };
            let Some(ent) = self.g1846_step_current_entity(bi) else { return };
            if self.g1846_step_actions(bi, &ent).is_empty() {
                self.g1846_skip_steps();
                // @round.next_entity! under the stale memo
                if self.r46().kind == RoundKind::Stock {
                    self.g1846_stock_next_entity_once();
                    if !self.g1846_stock_finished() && self.g1846_active_step().is_none() {
                        // Ruby's dead end (above): the printed rules' turn order
                        let what = format!(
                            "move {}: a corporation closed in the stock round and Ruby's round was left with no \
                             active step; the turn passed on by the printed rules",
                            self.move_number + 1
                        );
                        self.g46m().ruby_dead_end.get_or_insert(what);
                        self.g1846_stock_next_entity();
                    }
                }
            }
        }
    }

    /// One step of Round::Stock#next_entity! (`start_entity` not repeated:
    /// the memoized active step answers `next_entity! unless active_step`).
    fn g1846_stock_next_entity_once(&mut self) {
        let n = self.r46().entities.len().max(1);
        let finished = self.g1846_stock_finished();
        let r = self.r46m();
        r.entity_index = (r.entity_index + 1) % n;
        if finished {
            self.g1846_stock_finish_round();
            return;
        }
        self.g1846_stock_start_entity();
    }

    /// Round::Stock#start_entity without its `next_entity!`: the steps
    /// unpassed and set up, skip_steps.
    fn g1846_stock_start_entity(&mut self) {
        let k = self.r46().steps.len();
        for i in 0..k {
            let r = self.r46m();
            r.passed[i] = false;
            r.acted[i] = false;
        }
        self.g1846_bsps_setup();
        self.g1846_skip_steps();
    }

    // -----------------------------------------------------------------------
    // Round::Stock
    // -----------------------------------------------------------------------

    /// Round::Stock#finished?: every player passed.
    pub(crate) fn g1846_stock_finished(&self) -> bool {
        self.finished
            || self.r46().entities.iter().all(|e| e.parse::<u32>().map_or(false, |p| self.g1846_player_passed(p)))
    }

    /// Round::Stock#next_entity! (and start_entity, iteratively).
    pub(crate) fn g1846_stock_next_entity(&mut self) {
        for _ in 0..4096 {
            let n = self.r46().entities.len().max(1);
            if self.g1846_stock_finished() {
                // once more round, back to the priority deal player
                let r = self.r46m();
                r.entity_index = (r.entity_index + 1) % n;
                self.g1846_stock_finish_round();
                return;
            }
            let r = self.r46m();
            r.entity_index = (r.entity_index + 1) % n;
            self.g1846_stock_start_entity();
            if self.g1846_active_step().is_some() {
                return;
            }
        }
    }

    /// Round::Stock#finish_round: the floated corporations in operating
    /// order (`sort`), each: sold out moves right (SOLD_OUT_INCREASE), then
    /// shares in the pool move it left once (POOL_SHARE_DROP :down_block).
    pub(crate) fn g1846_stock_finish_round(&mut self) {
        for corp in self.g1846_corporations_sorted(true) {
            if self.g1846_at(&corp).is_none() {
                continue;
            }
            if self.g1846_sold_out(&corp) {
                self.g1846_move_right(&corp);
            }
            if self.g46().shares.num_market_shares(&corp) > 0 {
                self.g1846_move_left(&corp);
            }
        }
    }

    /// The corporations in play (floated ones only if `floated`) sorted by
    /// `Corporation#<=>`: price descending, then further right, then the
    /// row, then the arrival on the cell, then the name.
    pub(crate) fn g1846_corporations_sorted(&self, floated: bool) -> Vec<String> {
        let mut v: Vec<(i32, i64, i64, usize, String)> = Vec::new();
        for c in &self.g46().corporations {
            let ci = self.g1846_ci(c);
            if floated && !self.corporations[ci].floated {
                continue;
            }
            let Some(at) = self.g1846_at(c) else { continue };
            let price = self.g46().market.cell(at).map_or(0, |x| x.price);
            let idx = self.g46().market.arrival_index(c, at);
            v.push((-price, -(at.1 as i64), at.0 as i64, idx, c.clone()));
        }
        v.sort();
        v.into_iter().map(|x| x.4).collect()
    }

    // -----------------------------------------------------------------------
    // The operating round's start
    // -----------------------------------------------------------------------

    /// G1846#operating_order: the floated minors, then the floated
    /// corporations — in OR 1.1 by price ascending (then the arrival on the
    /// cell), else in `Corporation#<=>` order.
    pub(crate) fn g1846_operating_order_for(&self, round_num: u8) -> Vec<String> {
        let mut out: Vec<String> =
            self.g46().minors.iter().filter(|m| self.corporations[self.g1846_ci(m)].floated).cloned().collect();
        if self.turn == 1 && round_num == 1 {
            let mut v: Vec<(i32, usize, String)> = Vec::new();
            for c in &self.g46().corporations {
                if !self.corporations[self.g1846_ci(c)].floated {
                    continue;
                }
                let Some(at) = self.g1846_at(c) else { continue };
                let price = self.g46().market.cell(at).map_or(0, |x| x.price);
                v.push((price, self.g46().market.arrival_index(c, at), c.clone()));
            }
            v.sort();
            out.extend(v.into_iter().map(|x| x.2));
        } else {
            out.extend(self.g1846_corporations_sorted(true));
        }
        out
    }

    /// Game::Base#payout_companies: every owned company with a revenue pays
    /// its owner from the bank.
    pub(crate) fn g1846_payout_companies(&mut self) {
        let comps = self.g46().companies.clone();
        for sym in comps {
            let Some(i) = self.g1846_co_idx(&sym) else { continue };
            let (owner, revenue, closed) = {
                let c = &self.companies[i];
                (c.owner.clone(), c.revenue, c.closed)
            };
            if closed || owner.is_none() || revenue <= 0 {
                continue;
            }
            let _ = self.g1846_spend(&EntityId::bank(), revenue, &owner);
        }
    }

    /// G1846#block_for_steamboat? (`steamboat.owned_by_player?`).
    pub(crate) fn g1846_block_for_steamboat(&self) -> bool {
        self.g1846_co_idx(STEAMBOAT).map_or(false, |i| !self.companies[i].closed && self.companies[i].owner.is_player())
    }

    /// G1846::Step::Assign#blocking_for_steamboat?: in an operating round, a
    /// player-owned Steamboat whose OR-start assignment is still open while
    /// a floated minor or corporation can take it. (The assignments
    /// themselves are the operating round's stage; until then every floated
    /// entity is assignable.)
    pub(crate) fn g1846_blocking_for_steamboat(&self) -> bool {
        if self.r46().kind != RoundKind::Operating || !self.g1846_block_for_steamboat() || self.r46().steamboat_done {
            return false;
        }
        let st = self.g46();
        st.minors.iter().chain(st.corporations.iter()).any(|c| self.corporations[self.g1846_ci(c)].floated)
    }

    /// Round::Operating#setup with G1846's `after_setup`: the privates pay,
    /// the trains are fresh, and unless a player-owned Steamboat holds the
    /// round's start, the first operator starts.
    pub(crate) fn g1846_operating_setup(&mut self) {
        self.g1846_payout_companies();
        let ents = self.r46().entities.clone();
        for e in ents {
            let ci = self.g1846_ci(&e);
            for t in &mut self.corporations[ci].trains {
                t.operated = false;
            }
        }
        if !self.g1846_block_for_steamboat() {
            // start_operating (the operating round's stage ports the rest:
            // a closed entity skipped, the turn's steps)
            self.g1846_skip_steps();
        }
    }
}
