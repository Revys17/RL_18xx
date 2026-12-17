//! G1871::Round::Stock and its steps: Exchange (not blocking),
//! SplitCorporation (active only during a split: a later stage), and
//! BuySellParSplitShares (`Engine::Step::BuySellParShares` as G1871 changes
//! it).
//!
//! **The round** (Round::Stock with G1871's `select_entities`: the players,
//! never the Union Bank): a player's turn is sell, then one purchase (a buy,
//! a par or a split), with exchanges of MC / VR / SB / IB any time in it;
//! `next_entity!` goes round the table, `start_entity` unpasses the steps
//! and runs their `setup` (`players_sold` :now -> :prev, `current_actions`
//! emptied), `skip_steps` passes a player with nothing to do. The round ends
//! when every player has passed (`finished?`); `finish_round` moves each
//! floated corporation's price up one row when it is sold out
//! (G1871's `sold_out?`: the players' and the Union Bank's holdings plus the
//! Shortline's reserved exchange shares make 100%), in the operating order.
//! NEXT_SR_PLAYER_ORDER `:first_to_pass`: the next order is `pass_order`.
//!
//! **BuySellParSplitShares**:
//! - `buy_shares`: one certificate of an ipoed company from the market or a
//!   treasury (a split parent's), at the market price (`can_buy?`: the cash,
//!   not sold this round, one purchase a turn, `can_gain?`: at most 60% after
//!   it and under the cert limit). For the Union Bank (`purchase_for: -1`,
//!   `borrow_from: <owner>`): once per round (`@bank_bought`), the Union
//!   Bank's cash first, its owner's for the rest; the Union Bank's own 60%
//!   and cert limit.
//! - `par`: an un-started town company (not the PEIR, not a branch) when the
//!   tranches have a free slot (`tranch_available?`): the company's market
//!   price set to a column-1 cell (80 / 74 / 65 / 58 while each lasts), its
//!   president's certificate (20%) bought from the market at twice that, the
//!   company put in the tranche slot (`after_par`). With the Union Bank's
//!   help as a buy.
//! - `sell_shares`: after the company has operated (SELL_AFTER :operate), in
//!   blocks (one sale per company per turn: MUST_SELL_IN_BLOCKS), at most 30%
//!   of a company per turn (TURN_SELL_LIMIT), before any purchase
//!   (SELL_BUY_ORDER :sell_buy), into a market holding at most 80%
//!   (MARKET_SHARE_LIMIT; `pdf_unlimited_pool`: no limit), the price one row
//!   down per sale (SELL_MOVEMENT :down_block); the president's certificate
//!   only when another holder has 20% (never under
//!   `pdf_no_presidents_certificate_sale`).
//! - `pass`; `must_sell?` (over the cert limit with something to sell)
//!   leaves only `sell_shares`. Holding above 60% is allowed
//!   (`can_hold_above_corp_limit?`).
//!
//! **Exchange** (Engine::Step::Exchange as G1871 changes it): MC, VR and SB
//! (and IB at 4 players, added by G1871#setup) are exchanged during their
//! owner's stock-round turn (`owning_player_sr_turn`) for a share (the
//! Shortline's reserved exchange shares; for IB a market share of an ipoed
//! company other than the Mainline, the Shortline and the PEIR); free; the
//! company closes; the share becomes buyable; a non-purchase entry in
//! `current_actions` (the player may still buy, and a pass afterwards is no
//! pass for the order). G1871 means it to set `last_to_act` to the owner,
//! but reads the company's player after the company closed: nil (Ruby's
//! priority deal then reads as nobody having acted).
//!
//! **Ruby's leniencies taken and noted** (`g1871_leniencies`; no record of
//! the corpus has them unless the port log says so): an exchange for a
//! certificate outside its ability's (Ruby's `can_gain?` with `exchange:
//! true` accepts any bundle); a purchase for the Union Bank by a player who
//! does not own it, or a second one in a round (`process_buy_shares` and
//! `process_par` check neither); a buy of a share of a company not yet
//! started (Ruby's `can_buy?` does not ask `ipoed`); a par at a cell that is
//! not a par price (Ruby takes any cell). Refused: a purchase for another
//! player (Ruby buys with that player's money).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::pool::Bundle;
use super::shares::ub_id;
use super::{err, Ent, RoundKind, Step, PEIR, UB_COMPANY};

/// What the acting player did this turn (Ruby `@round.current_actions`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnAct {
    /// Action::BuyShares (a PURCHASE_ACTION).
    Buy { corp: String },
    /// Action::SellShares.
    Sell { corp: String, percent: i32 },
    /// Action::Par (a PURCHASE_ACTION).
    Par { corp: String },
    /// G1871::Step::Exchange's `Engine::Action::Base` placeholder (no
    /// purchase).
    Exchange,
    /// Action::Split.
    Split { corp: String },
}

impl TurnAct {
    /// `PURCHASE_ACTIONS.include?(x.class)` (BuyCompany, BuyShares, Par).
    fn is_purchase(&self) -> bool {
        matches!(self, TurnAct::Buy { .. } | TurnAct::Par { .. })
    }
}

/// Ruby `@round.players_sold[holder][corporation]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Sold {
    /// Sold this turn.
    Now,
    /// Sold earlier this round.
    Prev,
}

/// The stock round's state (BuySellParShares' `round_state`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StockSt {
    /// `@round.current_actions`.
    pub current_actions: Vec<TurnAct>,
    /// `@round.players_sold`: holder id -> corporation -> when.
    pub players_sold: BTreeMap<String, BTreeMap<String, Sold>>,
}

/// The fields of a recorded 1871 action the shared `Action` has no room for
/// (the PyO3 entry reads them from the action dict, `game.rs`
/// `process_action`; the generator's moves set them): Ruby's `purchase_for`
/// and `borrow_from` (player ids, -1 the Union Bank), the entity's type
/// (the company SB, Shipbuilding, against the corporation SB, the Stratford
/// Branch), a par's `share_price` id ("price,row,column"), and the action's
/// `percent` when it names one.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pending {
    pub purchase_for: Option<i64>,
    pub borrow_from: Option<i64>,
    pub entity_type: Option<String>,
    pub share_price_id: Option<String>,
    pub percent: Option<i32>,
}

#[cfg(feature = "python")]
impl Pending {
    /// The fields from an action dict (`purchase_for` / `borrow_from` only
    /// when their `*_type` is "player" or absent).
    pub fn from_py_dict(d: &pyo3::Bound<'_, pyo3::types::PyDict>) -> Pending {
        use pyo3::types::{PyAnyMethods, PyDictMethods};
        let int = |k: &str| -> Option<i64> {
            let ty: Option<String> = d.get_item(format!("{k}_type")).ok().flatten().and_then(|v| v.extract().ok());
            if ty.as_deref().map_or(false, |t| t != "player") {
                return None;
            }
            d.get_item(k).ok().flatten().and_then(|v| v.extract::<i64>().ok())
        };
        let s = |k: &str| -> Option<String> { d.get_item(k).ok().flatten().and_then(|v| v.extract::<String>().ok()) };
        Pending {
            purchase_for: int("purchase_for"),
            borrow_from: int("borrow_from"),
            entity_type: s("entity_type"),
            share_price_id: s("share_price"),
            percent: d.get_item("percent").ok().flatten().and_then(|v| v.extract::<i32>().ok()),
        }
    }
}

/// A player id of a `purchase_for` / `borrow_from` as a holder.
fn holder_of(id: i64) -> EntityId {
    if id == -1 {
        ub_id()
    } else {
        EntityId::player(id as u32)
    }
}

impl BaseGame {
    /// Set the next action's extra fields (see [`Pending`]).
    pub fn g1871_set_pending(&mut self, p: Pending) {
        if let Some(st) = self.g1871.as_deref_mut() {
            st.pending = Some(p);
        }
    }

    fn sr71(&self) -> &StockSt {
        &self.r71().stock
    }
    fn sr71m(&mut self) -> &mut StockSt {
        &mut self.r71m().stock
    }

    // -- the step's state -------------------------------------------------------

    /// `bought?`.
    pub(crate) fn g1871_bought(&self) -> bool {
        self.sr71().current_actions.iter().any(TurnAct::is_purchase)
    }

    /// `@round.players_sold[holder][corp]`.
    pub(crate) fn g1871_sold(&self, holder: &EntityId, corp: &str) -> Option<Sold> {
        self.sr71().players_sold.get(&holder.0).and_then(|m| m.get(corp)).copied()
    }

    /// `sold_this_turn(corp)`.
    fn g1871_sold_this_turn(&self, corp: &str) -> i32 {
        self.sr71()
            .current_actions
            .iter()
            .map(|a| match a {
                TurnAct::Sell { corp: c, percent } if c == corp => *percent,
                _ => 0,
            })
            .sum()
    }

    /// BuySellParShares#setup (at the round's start and each turn's).
    pub(crate) fn g1871_bsps_setup(&mut self) {
        let st = self.sr71m();
        for m in st.players_sold.values_mut() {
            for v in m.values_mut() {
                *v = Sold::Prev;
            }
        }
        st.current_actions.clear();
    }

    // -- holdings and limits ----------------------------------------------------

    /// `game.num_certs(entity)`: the certificates (every 1871 corporation
    /// counts for the limit) plus the companies other than the P companies
    /// (G1871#num_certs).
    pub(crate) fn g1871_num_certs(&self, holder: &EntityId) -> i32 {
        let st = self.g71();
        let shares = st.shares.owned_by(holder).filter(|s| s.counts_for_limit).count() as i32;
        let companies = match holder.player_id() {
            Some(pid) => st
                .player_companies
                .get(&pid)
                .map_or(0, |v| v.iter().filter(|c| !st.peir_companies.contains(c)).count() as i32),
            None => 0,
        };
        shares + companies
    }

    /// Ruby `@cert_limit` (CERT_LIMIT by the player count at the game's
    /// construction: 20 at 3 players, 16 at 4). Ruby recomputes it only in
    /// `close_corporation` (and on a bankruptcy with
    /// CERT_LIMIT_CHANGE_ON_BANKRUPTCY, false for 1871), and then counts the
    /// Union Bank among `@players` ([`Self::g1871_init_cert_limit`]); 1871's
    /// code closes no corporation that way before the game ends.
    pub(crate) fn g1871_cert_limit(&self) -> i32 {
        self.g71().cert_limit.unwrap_or_else(|| data::cert_limit(self.players.len() as u8) as i32)
    }

    /// Ruby `init_cert_limit` after the setup: CERT_LIMIT for `@players.size`,
    /// which counts the Union Bank (3 players read the 4-player 16; 4
    /// players find no 5-player entry and keep the limit they had).
    #[allow(dead_code)]
    pub(crate) fn g1871_init_cert_limit(&self) -> i32 {
        let n = self.players.len() + 1;
        match n {
            3 | 4 => data::cert_limit(n as u8) as i32,
            _ => self.g1871_cert_limit(),
        }
    }

    /// ShareBuying#can_gain?(entity, bundle): `holding_ok?` (at most the
    /// corporation's max ownership after it; the corporation itself always)
    /// and the cert limit.
    pub(crate) fn g1871_can_gain(&self, holder: &EntityId, b: &Bundle) -> bool {
        let owner = self.g1871_bundle_owner(b);
        if owner.is_player() {
            // can_gain_from_player? (BUY_SHARE_FROM_OTHER_PLAYER false)
            return false;
        }
        let st = self.g71();
        let holding_ok = *holder == EntityId::corporation(&b.corp)
            || st.shares.percent_of(holder, &b.corp) + b.percent
                <= st.corps.get(&b.corp).map_or(60, |c| c.max_ownership_percent);
        holding_ok && self.g1871_num_certs(holder) < self.g1871_cert_limit()
    }

    /// Whether the player owns the Union Bank company.
    pub(crate) fn g1871_owns_ub(&self, pid: u32) -> bool {
        self.g1871_ub_owner() == Some(pid)
    }

    /// The Union Bank company's owner.
    pub(crate) fn g1871_ub_owner(&self) -> Option<u32> {
        self.g1871_co_idx(UB_COMPANY).and_then(|i| self.companies[i].owner.player_id())
    }

    /// `ub_owner_can_help?(entity)`: the Union Bank's owner, before its
    /// purchase this round.
    pub(crate) fn g1871_ub_owner_can_help(&self, pid: u32) -> bool {
        self.g1871_owns_ub(pid) && !self.r71().bank_bought
    }

    // -- buying -------------------------------------------------------------------

    /// G1871 BuySellParSplitShares#can_buy?(entity, bundle): buyable, the
    /// buyer's cash (the Union Bank's with its owner's) covers the price, not
    /// sold this round, one purchase a turn, `can_gain?`.
    pub(crate) fn g1871_can_buy(&self, buyer: &EntityId, b: &Bundle) -> bool {
        if b.shares.is_empty() || !self.g1871_bundle_buyable(b) {
            return false;
        }
        let mut cash = self.g1871_cash_of(buyer);
        if *buyer == ub_id() {
            if let Some(o) = self.g1871_ub_owner() {
                cash += self.g1871_player_cash(o);
            }
        }
        cash >= self.g1871_bundle_price(b)
            && self.g1871_sold(buyer, &b.corp).is_none()
            && !self.g1871_bought()
            && self.g1871_can_gain(buyer, b)
    }

    /// G1871's `can_buy_shares?(entity, shares)` for one owner's shares of a
    /// corporation: not sold this round, no purchase yet this turn, the
    /// smallest buyable certificate; the player's cash (with the Union
    /// Bank's for its owner, whether or not it already bought this round)
    /// covers its price; the player or (for its owner) the Union Bank can
    /// gain it.
    fn g1871_can_buy_shares(&self, pid: u32, corp: &str, owner: &EntityId) -> bool {
        let me = EntityId::player(pid);
        let st = self.g71();
        let shares = st.shares.shares_of(owner, corp);
        if shares.is_empty() {
            return false;
        }
        if self.g1871_sold(&me, corp).is_some() || self.g1871_bought() {
            return false;
        }
        let mut min: Option<usize> = None;
        for i in shares {
            if !st.shares.all[i].buyable {
                continue;
            }
            if min.map_or(true, |m| st.shares.all[i].percent < st.shares.all[m].percent) {
                min = Some(i);
            }
        }
        let Some(m) = min else { return false };
        let b = Bundle { corp: corp.to_string(), shares: vec![m], percent: st.shares.all[m].percent };
        let owns_ub = self.g1871_owns_ub(pid);
        let cash = self.g1871_player_cash(pid) + if owns_ub { st.ub_cash } else { 0 };
        let player_gain = self.g1871_can_gain(&me, &b);
        let bank_gain = owns_ub && self.g1871_can_gain(&ub_id(), &b);
        cash >= self.g1871_bundle_price(&b) && (player_gain || bank_gain)
    }

    /// BuySellParShares#can_buy_any? (G1871's `can_buy_any_from_market?`
    /// skips companies not ipoed; `can_buy_any_from_ipo?` reads the ipoed
    /// companies' treasuries; no purchase from players).
    fn g1871_can_buy_any(&self, pid: u32) -> bool {
        let st = self.g71();
        for corp in &st.corporations {
            if !st.corps[corp].ipoed {
                continue;
            }
            if self.g1871_can_buy_shares(pid, corp, &EntityId::market())
                || self.g1871_can_buy_shares(pid, corp, &EntityId::corporation(corp))
            {
                return true;
            }
        }
        false
    }

    /// G1871 BuySellParSplitShares#can_exchange_any?: MC, VR or SB held, or
    /// the Ice Boats with a market share of an ipoed company other than the
    /// Mainline, the Shortline and the PEIR. It keeps the player on turn
    /// (`actions` gives them a `pass`), never a `buy_shares`: the exchange is
    /// the company's own action (the Exchange step), upstream c6f8bd434.
    fn g1871_can_exchange_any(&self, pid: u32) -> bool {
        let st = self.g71();
        let Some(companies) = st.player_companies.get(&pid) else { return false };
        for c in companies {
            if matches!(c.as_str(), "MC" | "VR" | "SB") {
                return true;
            }
            if c == "IB" && !self.g1871_ib_corporations().iter().all(|corp| st.shares.shares_of(&EntityId::market(), corp).is_empty()) {
                return true;
            }
        }
        false
    }

    /// The Ice Boats' `exchange_corporations` ('ipoed'): the ipoed companies
    /// other than the Mainline, the Shortline and the PEIR, not closed.
    fn g1871_ib_corporations(&self) -> Vec<String> {
        let (ml, sl) = (self.g1871_mainline(), self.g1871_shortline());
        let st = self.g71();
        st.corporations
            .iter()
            .filter(|c| {
                st.corps[*c].ipoed && **c != ml && **c != sl && *c != PEIR && !self.corporations[self.g1871_ci(c)].closed
            })
            .cloned()
            .collect()
    }

    /// Tranches#tranch_available?: the current tranche has an open slot and
    /// every company of the tranche before it has operated or sold out (no
    /// share in its treasury or the market).
    pub(crate) fn g1871_tranch_available(&self) -> bool {
        let st = self.g71();
        let Some(cur) = st.tranches.get(st.current_tranch_index) else { return false };
        if !cur.iter().any(Option::is_none) {
            return false;
        }
        if st.current_tranch_index == 0 {
            return true;
        }
        st.tranches[st.current_tranch_index - 1].iter().all(|c| match c {
            None => false,
            Some(c) => {
                st.corps.get(c).map_or(false, |cs| cs.operated)
                    || (st.shares.shares_of(&EntityId::corporation(c), c).is_empty()
                        && st.shares.shares_of(&EntityId::market(), c).is_empty())
            }
        })
    }

    /// Tranches#add_corporation_to_tranches.
    pub(crate) fn g1871_add_to_tranches(&mut self, corp: &str) {
        let st = self.g71m();
        let idx = st.current_tranch_index;
        let Some(row) = st.tranches.get_mut(idx) else { return };
        if let Some(slot) = row.iter().position(Option::is_none) {
            row[slot] = Some(corp.to_string());
        }
        if !row.iter().any(Option::is_none) {
            st.current_tranch_index += 1;
        }
    }

    /// G1871#can_par?: a free tranche slot; not a branch, not the PEIR, not
    /// ipoed.
    pub(crate) fn g1871_can_par(&self, corp: &str) -> bool {
        if !self.g1871_tranch_available() || corp == PEIR {
            return false;
        }
        let Some(cs) = self.g71().corps.get(corp) else { return false };
        !cs.full_name.contains("Branch") && !cs.ipoed
    }

    /// The president's certificate of a corporation ("<sym>_0") where it is,
    /// as a bundle.
    pub(crate) fn g1871_presidents_bundle(&self, corp: &str) -> Option<Bundle> {
        let i = self.g71().shares.find(corp, 0)?;
        let s = &self.g71().shares.all[i];
        if s.deleted {
            return None;
        }
        Some(Bundle { corp: corp.to_string(), shares: vec![i], percent: s.percent })
    }

    /// G1871 `can_ipo_any?`: no purchase yet; a company that can par whose
    /// president's certificate the player can buy as it is priced now
    /// (`min_price` x 2 before a par: $116), or the Union Bank can with its
    /// owner's help.
    fn g1871_can_ipo_any(&self, pid: u32) -> bool {
        if self.g1871_bought() {
            return false;
        }
        let me = EntityId::player(pid);
        let help = self.g1871_ub_owner_can_help(pid);
        self.g71().corporations.iter().any(|c| {
            if !self.g1871_can_par(c) {
                return false;
            }
            let Some(b) = self.g1871_presidents_bundle(c) else { return false };
            self.g1871_can_buy(&me, &b) || (help && self.g1871_can_buy(&ub_id(), &b))
        })
    }

    /// Whether the player acts for an entity (G1871#acting_for_entity: the
    /// owner, the Union Bank's owner for the Union Bank).
    pub(crate) fn g1871_acting_for(&self, owner: &EntityId) -> Option<u32> {
        if *owner == ub_id() {
            self.g1871_ub_owner()
        } else {
            owner.player_id()
        }
    }

    /// G1871#can_split?(corporation, splitter): a free tranche slot; an
    /// ipoed company other than the PEIR that the player controls (the Union
    /// Bank's owner for a company the Union Bank presides: aa398538), whose
    /// president holds at least 40%, with two tokens placed.
    pub(crate) fn g1871_can_split(&self, corp: &str, pid: u32) -> bool {
        if !self.g1871_tranch_available() || corp == PEIR {
            return false;
        }
        let st = self.g71();
        let Some(cs) = st.corps.get(corp) else { return false };
        if !cs.ipoed || self.g1871_acting_for(&cs.owner) != Some(pid) {
            return false;
        }
        let placed = self.corporations[self.g1871_ci(corp)].tokens.iter().filter(|t| t.used).count();
        st.shares.percent_of(&cs.owner, corp) >= 40 && placed >= 2
    }

    /// `can_split_any?`.
    fn g1871_can_split_any(&self, pid: u32) -> bool {
        !self.g1871_bought() && self.g71().corporations.iter().any(|c| self.g1871_can_split(c, pid))
    }

    // -- selling --------------------------------------------------------------------

    /// BuySellParShares#can_sell?(entity, bundle) as 1871 configures it.
    pub(crate) fn g1871_can_sell(&self, seller: &EntityId, b: &Bundle) -> bool {
        if b.shares.is_empty() || self.g1871_bundle_owner(b) != *seller {
            return false;
        }
        if self.g1871_pdf("no_presidents_certificate_sale") && self.g1871_bundle_pres(b).is_some() {
            return false;
        }
        let operated = self.g71().corps.get(&b.corp).map_or(false, |c| c.operated);
        operated
            && b.percent + self.g1871_sold_this_turn(&b.corp) <= data::TURN_SELL_LIMIT
            && self.g1871_sold(seller, &b.corp) != Some(Sold::Now)
            && !self.g1871_bought()
            && self.g1871_fit_in_bank(b)
            && self.g1871_can_dump(seller, b)
    }

    /// `can_sell_any?`.
    fn g1871_can_sell_any(&self, pid: u32) -> bool {
        let me = EntityId::player(pid);
        self.g71().corporations.iter().any(|c| {
            self.g1871_bundles_for_corporation(&me, c).iter().any(|b| self.g1871_can_sell(&me, b))
        })
    }

    /// `must_sell?`: something to sell and over the cert limit
    /// (`can_hold_above_corp_limit?` is true: above 60% is allowed).
    fn g1871_must_sell(&self, pid: u32) -> bool {
        self.g1871_can_sell_any(pid) && self.g1871_num_certs(&EntityId::player(pid)) > self.g1871_cert_limit()
    }

    // -- the step's actions -----------------------------------------------------------

    /// G1871::Step::BuySellParSplitShares#actions(entity). Since upstream
    /// c6f8bd434 ("[1871] Add support for auto-floating from market",
    /// 2026-12-14, PR #12583) a player who could only exchange (MC, VR, SB,
    /// the Ice Boats) gets `pass` alone, no longer `buy_shares` with it: a
    /// player's `buy_shares` is taken only when they can buy, and a buy
    /// program after this turn's purchase passes instead of being disabled.
    pub(crate) fn g1871_bsps_actions(&self, ent: &Ent) -> Vec<&'static str> {
        if Some(ent.clone()) != self.g1871_round_entity() {
            return Vec::new();
        }
        let Ent::Player(pid) = *ent else { return Vec::new() };
        if self.g1871_must_sell(pid) {
            return vec!["sell_shares"];
        }
        let mut out = Vec::new();
        if self.g1871_can_buy_any(pid) {
            out.push("buy_shares");
        }
        if self.g1871_can_ipo_any(pid) {
            out.push("par");
        }
        if self.g1871_can_split_any(pid) {
            out.push("split");
        }
        if self.g1871_can_sell_any(pid) {
            out.push("sell_shares");
        }
        if !out.is_empty() || self.g1871_can_exchange_any(pid) {
            out.push("pass");
        }
        out
    }

    /// The bundle a recorded buy / sell names: its certificates (Ruby
    /// `share_by_id`), all of one owner (`ShareBundle.new` raises
    /// otherwise), its percent (the action's, else their sum).
    pub(crate) fn g1871_action_bundle(&self, corp: &str, indices: &[usize], percent: Option<i32>) -> Result<Bundle, GameError> {
        let corp = if corp == "mainline" {
            self.g1871_mainline()
        } else if corp == "shortline" {
            self.g1871_shortline()
        } else {
            corp.to_string()
        };
        let mut shares = Vec::new();
        for &ix in indices {
            let Some(i) = self.g71().shares.find(&corp, ix as u32) else {
                return err(format!("1871: no share {corp}_{ix}"));
            };
            shares.push(i);
        }
        if shares.is_empty() {
            return err("A share bundle must contain at least one share");
        }
        let owner = self.g71().shares.all[shares[0]].owner.clone();
        if shares.iter().any(|&i| self.g71().shares.all[i].owner != owner || self.g71().shares.all[i].deleted) {
            return err("All shares must be owned by the same owner");
        }
        let sum: i32 = shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
        Ok(Bundle { corp, shares, percent: percent.unwrap_or(sum) })
    }

    /// `track_action`: `last_to_act`, `current_actions`.
    fn g1871_track(&mut self, pid: u32, act: TurnAct) {
        self.r71m().last_to_act = Some(pid);
        self.sr71m().current_actions.push(act);
    }

    /// The buyer of a purchase (`purchase_for || entity`) and the lender
    /// (`borrow_from`), with the leniencies noted.
    fn g1871_purchase_parties(&mut self, pid: u32, pending: &Pending) -> Result<(EntityId, Option<EntityId>), GameError> {
        let buyer = match pending.purchase_for {
            None => EntityId::player(pid),
            Some(-1) => {
                if !self.g1871_owns_ub(pid) {
                    self.g1871_record_leniency(format!("a purchase for the Union Bank by player {pid}, not its owner"));
                } else if self.r71().bank_bought {
                    self.g1871_record_leniency("a second purchase for the Union Bank this round".to_string());
                }
                ub_id()
            }
            Some(x) if x == pid as i64 => EntityId::player(pid),
            Some(x) => return err(format!("1871: a purchase for player {x} (only for the Union Bank)")),
        };
        let lender = pending.borrow_from.map(holder_of);
        if let Some(l) = &lender {
            if l.player_id().map_or(true, |p| !self.players.iter().any(|x| x.id == p)) && *l != ub_id() {
                return err(format!("1871: borrow_from names no player ({})", l.0));
            }
            if *l != EntityId::player(pid) {
                self.g1871_record_leniency(format!("a purchase borrowing from {}", l.0));
            }
        }
        Ok((buyer, lender))
    }

    /// BuySellParShares#process_buy_shares (G1871's: the Union Bank's
    /// purchase marks `@bank_bought`).
    fn g1871_process_buy(&mut self, pid: u32, corp: &str, indices: &[usize], pending: &Pending) -> Result<(), GameError> {
        let b = self.g1871_action_bundle(corp, indices, pending.percent)?;
        let (buyer, lender) = self.g1871_purchase_parties(pid, pending)?;
        if !self.g71().corps.get(&b.corp).map_or(false, |c| c.ipoed) {
            self.g1871_record_leniency(format!("a buy of {} before it started", b.corp));
        }
        // check_legal_buy
        if !self.g1871_can_buy(&buyer, &b) {
            return err(format!("Cannot buy a share of {}", b.corp));
        }
        self.g1871_pool_buy(&buyer, &b, false, lender.as_ref(), true)?;
        self.g1871_maybe_place_home_token(&b.corp)?;
        self.g1871_track(pid, TurnAct::Buy { corp: b.corp.clone() });
        if buyer == ub_id() {
            self.r71m().bank_bought = true;
        }
        Ok(())
    }

    /// BuySellParShares#process_sell_shares / `sell_shares`.
    fn g1871_process_sell(&mut self, pid: u32, corp: &str, indices: &[usize], pending: &Pending) -> Result<(), GameError> {
        let b = self.g1871_action_bundle(corp, indices, pending.percent)?;
        let me = EntityId::player(pid);
        if !self.g1871_can_sell(&me, &b) {
            return err(format!("Cannot sell shares of {}", b.corp));
        }
        let owner = self.g1871_bundle_owner(&b);
        self.sr71m().players_sold.entry(owner.0.clone()).or_default().insert(b.corp.clone(), Sold::Now);
        self.g1871_sell_and_change_price(&b)?;
        self.g1871_track(pid, TurnAct::Sell { corp: b.corp.clone(), percent: b.percent });
        Ok(())
    }

    /// The market cell a par names: the `share_price` id's row and column
    /// (Ruby `share_price_by_id`), else the par price with that price.
    fn g1871_par_cell(&self, price: i32, pending: &Pending) -> Result<(usize, usize), GameError> {
        if let Some(id) = &pending.share_price_id {
            if let Some(at) = self.g71().market.by_id(id) {
                return Ok(at);
            }
            if id.contains(',') {
                return err(format!("1871: no market cell {id}"));
            }
        }
        let m = &self.g71().market;
        if let Some(&at) = m.par_prices.iter().find(|&&at| m.cell(at).map(|c| c.price) == Some(price)) {
            return Ok(at);
        }
        err(format!("1871: no par price {price}"))
    }

    /// G1871 BuySellParSplitShares#process_par: `can_par?`, the price set
    /// (`par_corporation`), the president's certificate bought from the
    /// market (for the Union Bank with `purchase_for`), `after_par` (the
    /// tranche slot).
    fn g1871_process_par(&mut self, pid: u32, corp: &str, price: i32, pending: &Pending) -> Result<(), GameError> {
        if !self.g71().corps.contains_key(corp) || !self.g1871_can_par(corp) {
            return err(format!("{corp} cannot be parred"));
        }
        let at = self.g1871_par_cell(price, pending)?;
        if !self.g71().market.cell(at).map_or(false, |c| c.can_par()) {
            self.g1871_record_leniency(format!("a par of {corp} at a cell that is no par price ({:?})", at));
        }
        let (buyer, lender) = self.g1871_purchase_parties(pid, pending)?;
        // par_corporation (STOCK_MARKET_TOKEN_TIMING :par: on the market at once)
        {
            let st = self.g71m();
            st.market.arrive(corp, at);
            let cs = st.corps.get_mut(corp).unwrap();
            cs.price = Some(at);
            cs.par = Some(at);
        }
        let Some(b) = self.g1871_presidents_bundle(corp) else {
            return err(format!("1871: {corp} has no president's certificate"));
        };
        if !self.g1871_can_buy(&buyer, &b) {
            return err(format!("Cannot buy a share of {corp}"));
        }
        self.g1871_pool_buy(&buyer, &b, false, lender.as_ref(), true)?;
        self.g1871_maybe_place_home_token(corp)?;
        self.g1871_add_to_tranches(corp);
        self.g1871_track(pid, TurnAct::Par { corp: corp.to_string() });
        if buyer == ub_id() {
            self.r71m().bank_bought = true;
        }
        Ok(())
    }

    /// The BuySellParSplitShares step's `process_*`.
    pub(crate) fn g1871_bsps_process(&mut self, ent: &Ent, action: &Action, pending: &Pending) -> Result<(), GameError> {
        let Ent::Player(pid) = *ent else {
            return err("1871: only a player acts in the stock round");
        };
        match action {
            Action::BuyShares { corporation_sym, share_indices, .. } => {
                self.g1871_process_buy(pid, corporation_sym, share_indices, pending)
            }
            Action::SellShares { corporation_sym, share_indices, .. } => {
                self.g1871_process_sell(pid, corporation_sym, share_indices, pending)
            }
            Action::Par { corporation_sym, share_price, .. } => {
                self.g1871_process_par(pid, corporation_sym, *share_price, pending)
            }
            Action::Pass { .. } => {
                // process_pass: pass! (BuySellParShares#pass!)
                let i = self.r71().step_index(Step::BuySellParSplitShares).unwrap();
                self.g1871_step_pass(i);
                Ok(())
            }
            Action::Split { corporation_sym, .. } => self.g1871_process_split(pid, corporation_sym),
            _ => err(format!("1871: BuySellParSplitShares cannot process {}", action.action_type())),
        }
    }

    // -- the exchange ---------------------------------------------------------------

    /// The exchange ability of a company (MC / VR / SB: the Shortline's
    /// reserved shares; IB at 4 players: market shares of the ipoed
    /// companies but the Mainline, the Shortline and the PEIR), if it has
    /// one: (corporations, from reserved?).
    fn g1871_exchange_ability(&self, company: &str) -> Option<(Vec<String>, bool)> {
        let i = self.g1871_co_idx(company)?;
        if self.companies[i].closed || !self.g71().companies.iter().any(|c| c == company) {
            return None;
        }
        match company {
            "MC" | "VR" | "SB" => {
                let sl = self.g1871_shortline();
                let open = !self.corporations[self.g1871_ci(&sl)].closed;
                Some((if open { vec![sl] } else { Vec::new() }, true))
            }
            "IB" => Some((self.g1871_ib_corporations(), false)),
            _ => None,
        }
    }

    /// The certificates the company's ability offers: each corporation's
    /// first reserved share, or its first market share.
    pub(crate) fn g1871_exchange_candidates(&self, company: &str) -> Vec<usize> {
        let Some((corps, reserved)) = self.g1871_exchange_ability(company) else { return Vec::new() };
        let st = self.g71();
        corps
            .iter()
            .filter_map(|c| {
                if reserved {
                    st.shares.shares_of(&EntityId::corporation(c), c).into_iter().find(|&i| !st.shares.all[i].buyable)
                } else {
                    st.shares.shares_of(&EntityId::market(), c).into_iter().next()
                }
            })
            .collect()
    }

    /// Whether a certificate is one the company's ability names (any of the
    /// eligible corporations' reserved shares, or market shares: the site
    /// offers each, as interchangeable as Ruby's `first` it checks for).
    fn g1871_exchange_eligible(&self, company: &str, i: usize) -> bool {
        let Some((corps, reserved)) = self.g1871_exchange_ability(company) else { return false };
        let s = &self.g71().shares.all[i];
        if s.deleted || !corps.contains(&s.corp) {
            return false;
        }
        if reserved {
            s.owner == EntityId::corporation(&s.corp) && !s.buyable
        } else {
            s.owner.is_market()
        }
    }

    /// Engine::Step::Exchange#can_exchange?(company): an exchange ability
    /// usable now (`owning_player_sr_turn`: the round's current player owns
    /// the company) with a certificate to take.
    pub(crate) fn g1871_can_exchange(&self, company: &str) -> bool {
        if self.r71().kind != RoundKind::Stock {
            return false;
        }
        let Some(i) = self.g1871_co_idx(company) else { return false };
        let Some(owner) = self.companies[i].owner.player_id() else { return false };
        if self.g1871_round_entity() != Some(Ent::Player(owner)) {
            return false;
        }
        !self.g1871_exchange_candidates(company).is_empty()
    }

    /// The Exchange step's `actions(entity)`.
    pub(crate) fn g1871_exchange_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match ent {
            Ent::Company(c) if self.g1871_can_exchange(c) => vec!["buy_shares"],
            _ => Vec::new(),
        }
    }

    /// G1871::Step::Exchange#process_buy_shares: the certificate to the
    /// company's owner for free, the company closed, the certificate
    /// buyable, the owner the last to act, a non-purchase entry in
    /// `current_actions`.
    pub(crate) fn g1871_exchange_process(&mut self, ent: &Ent, action: &Action, pending: &Pending) -> Result<(), GameError> {
        let (Ent::Company(company), Action::BuyShares { corporation_sym, share_indices, .. }) = (ent, action) else {
            return err("1871: the exchange takes a company's buy_shares");
        };
        let b = self.g1871_action_bundle(corporation_sym, share_indices, pending.percent)?;
        if !self.g1871_can_exchange(company) {
            return err(format!("Cannot exchange {company} for {}", b.corp));
        }
        if !(b.shares.len() == 1 && self.g1871_exchange_eligible(company, b.shares[0])) {
            let ids: Vec<String> = b.shares.iter().map(|&i| self.g71().shares.all[i].id()).collect();
            self.g1871_record_leniency(format!("{company} exchanged for {ids:?}, outside its ability's shares"));
        }
        let i = self.g1871_co_idx(company).unwrap();
        let owner = self.companies[i].owner.clone();
        let pid = owner.player_id().unwrap_or_default();
        self.g1871_pool_buy(&owner, &b, true, None, true)?;
        self.g1871_maybe_place_home_token(&b.corp)?;
        self.g1871_close_company(company);
        for &s in &b.shares {
            self.g71m().shares.all[s].buyable = true;
        }
        // `@round.last_to_act = action.entity.player`: the company's player,
        // read after Engine::Step::Exchange closed it (no owner): nil. (The
        // priority deal then reads as nobody having acted: the first player.)
        let _ = pid;
        self.r71m().last_to_act = None;
        self.sr71m().current_actions.push(TurnAct::Exchange);
        Ok(())
    }

    // -- the round ------------------------------------------------------------------------

    /// BuySellParShares#pass!: a player who did something this turn is out
    /// of `pass_order` and unpassed; one who did nothing joins it and is
    /// passed.
    pub(crate) fn g1871_bsps_pass(&mut self) {
        let Some(Ent::Player(p)) = self.g1871_round_entity() else { return };
        if self.sr71().current_actions.is_empty() {
            if !self.r71().pass_order.contains(&p) {
                self.r71m().pass_order.push(p);
            }
            self.g1871_pass_player(p);
        } else {
            self.r71m().pass_order.retain(|&x| x != p);
            self.g1871_unpass_player(p);
        }
    }

    /// Round::Stock#setup (G1871's: `@bank_bought = false`, then
    /// `skip_steps`; `next_entity!` unless a step blocks).
    pub(crate) fn g1871_stock_setup(&mut self) -> Result<(), GameError> {
        self.r71m().at_start = true;
        self.r71m().bank_bought = false;
        self.g1871_bsps_setup();
        self.g1871_skip_steps();
        if self.g1871_active_step().is_none() {
            self.g1871_stock_next_entity()?;
        }
        Ok(())
    }

    /// Round::Stock#next_entity!: when every player has passed, once more
    /// round the table and `finish_round`; else the next player's turn
    /// (`start_entity`: the steps unpassed and set up, `skip_steps`), past
    /// every player with nothing to do.
    pub(crate) fn g1871_stock_next_entity(&mut self) -> Result<(), GameError> {
        for _ in 0..256 {
            let n = self.r71().entities.len();
            if self.r71().entities.iter().all(|&p| self.g1871_player_passed(p)) {
                let r = self.r71m();
                r.entity_index = (r.entity_index + 1) % n;
                self.g1871_finish_stock_round();
                return Ok(());
            }
            let r = self.r71m();
            r.entity_index = (r.entity_index + 1) % n;
            for p in r.passed.iter_mut() {
                *p = false;
            }
            for a in r.acted.iter_mut() {
                *a = false;
            }
            self.g1871_bsps_setup();
            self.g1871_skip_steps();
            if self.g1871_active_step().is_some() {
                return Ok(());
            }
        }
        err("1871: the stock round's next_entity! did not settle")
    }

    /// Round::Stock#finish_round: each floated corporation with a price
    /// (`corporations_to_move_price.sort`: the operating order) one row up
    /// when sold out (G1871's `sold_out?`; SOLD_OUT_INCREASE; no pool drop).
    fn g1871_finish_stock_round(&mut self) {
        let all = self.g71().corporations.clone();
        let mut corps: Vec<String> = Vec::new();
        for c in all {
            // (`floated?` is sticky: asking sets it, as Ruby's does)
            if self.g1871_floated(&c) && !self.corporations[self.g1871_ci(&c)].closed {
                corps.push(c);
            }
        }
        corps.sort_by(|a, b| self.g1871_operating_cmp(a, b));
        for c in corps {
            if self.g71().corps[&c].price.is_none() {
                continue;
            }
            if self.g1871_sold_out(&c) {
                self.g1871_move_up(&c);
            }
        }
    }

    /// G1871::Round::Stock#sold_out?: the players' (and the Union Bank's)
    /// holdings plus the reserved shares make 100%.
    pub(crate) fn g1871_sold_out(&self, corp: &str) -> bool {
        let st = self.g71();
        let players: i32 = st.shares.player_share_holders(corp).iter().map(|(_, p)| *p).sum();
        let me = EntityId::corporation(corp);
        let reserved: i32 =
            st.shares.shares_of(&me, corp).iter().filter(|&&i| !st.shares.all[i].buyable).map(|&i| st.shares.all[i].percent).sum();
        players + reserved == 100
    }

    /// Ruby `Corporation#<=>` (`sort_order_key`: the higher price, the
    /// further right, the higher row, the earlier on its cell, the name; a
    /// corporation with no price after every one with one).
    pub(crate) fn g1871_operating_cmp(&self, a: &str, b: &str) -> std::cmp::Ordering {
        let key = |c: &str| -> Option<(i32, i64, i64, usize, String)> {
            let st = self.g71();
            let at = st.corps.get(c)?.price?;
            let cell = st.market.cell(at)?;
            Some((-cell.price, -(at.1 as i64), at.0 as i64, st.market.arrival_index(c, at).unwrap_or(0), c.to_string()))
        };
        match (key(a), key(b)) {
            (None, _) => std::cmp::Ordering::Less,
            (_, None) => std::cmp::Ordering::Greater,
            (Some(x), Some(y)) => x.cmp(&y),
        }
    }

    /// G1871#priority_deal_player: in a round of players, the one after the
    /// last to act (the first before anyone acted); else the first.
    pub(crate) fn g1871_priority_deal_player(&self) -> Option<u32> {
        let players: Vec<u32> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
        if players.is_empty() {
            return None;
        }
        let in_player_round = matches!(self.r71().kind, RoundKind::Auction | RoundKind::Stock);
        if in_player_round && self.g1871_active_step().is_some() {
            let idx = match self.r71().last_to_act.and_then(|p| players.iter().position(|&x| x == p)) {
                Some(i) => (i + 1) % players.len(),
                None => 0,
            };
            return Some(players[idx]);
        }
        Some(players[0])
    }

    /// The stock round's end (`next_round!` from Round::Stock):
    /// `@operating_rounds` from the phase, G1871#reorder_players (the order
    /// is `pass_order`, the first to pass first), `new_operating_round`
    /// (`@round_counter`, the operating order) and its setup. With
    /// `park_at_or` (the stock-round checks' hook) it stops at an operating
    /// round with no step instead.
    pub(crate) fn g1871_end_stock_round(&mut self) -> Result<(), GameError> {
        self.g71m().operating_rounds = self.phase.operating_rounds;
        let order = self.r71().pass_order.clone();
        if !order.is_empty() {
            let mut players = std::mem::take(&mut self.players);
            let mut out = Vec::new();
            for pid in &order {
                if let Some(k) = players.iter().position(|p| p.id == *pid) {
                    out.push(players.remove(k));
                }
            }
            out.extend(players);
            self.players = out;
            self.player_order = self.players.iter().map(|p| p.id).collect();
        }
        self.priority_deal_player = self.players[0].id;
        if self.g71().park_at_or {
            self.g71m().round_counter += 1;
            self.g71m().round = super::RoundSt::new(RoundKind::Operating, 1, Vec::new());
            return Ok(());
        }
        self.g1871_new_operating_round(1);
        self.g1871_operating_setup();
        Ok(())
    }
}
