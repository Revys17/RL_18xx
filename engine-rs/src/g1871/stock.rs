//! G1871::Round::Stock and its steps (Exchange, SplitCorporation,
//! BuySellParSplitShares): the foundation stage ports the round's start only.
//!
//! Ruby's `Round::Stock#setup` runs `skip_steps` and then `next_entity!`
//! until a step blocks: a player whose BuySellParSplitShares offers nothing
//! (`actions` empty: no buy, no exchange, no par, no split, no sale) is
//! skipped, and `skip!` = `pass!` puts them in `pass_order` and passes them
//! (BuySellParShares#pass! with no action this turn). Who acts first in the
//! first stock round, and who is passed before anyone moves, are therefore
//! Ruby's, which the setup check and `ruby_diff` compare at the auction's end.
//!
//! The availability tests below are the parts of G1871's
//! BuySellParSplitShares#actions that can answer at a stock round's start:
//! `can_buy_any?` (from the market and the treasury, ipoed companies only;
//! G1871's `can_buy_shares?` adds the Union Bank's cash for its owner and lets
//! a purchase for the Union Bank count), `can_exchange_any?`, `can_ipo_any?`
//! and `can_split_any?` (both need a free tranche slot: `tranch_available?`),
//! and `can_sell_any?` (a later stage: nothing can be sold before a company
//! operates). Processing any stock-round action is refused until the stock
//! round's stage.

use crate::actions::GameError;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::shares::ub_id;
use super::{err, Ent, PEIR, UB_COMPANY};

impl BaseGame {
    /// G1871::Step::BuySellParSplitShares#actions(entity) at a turn's start.
    pub(crate) fn g1871_bsps_actions(&self, ent: &Ent) -> Vec<&'static str> {
        if Some(ent.clone()) != self.g1871_round_entity() {
            return Vec::new();
        }
        let Ent::Player(pid) = *ent else { return Vec::new() };
        let mut out = Vec::new();
        if self.g1871_can_buy_any(pid) || self.g1871_can_exchange_any(pid) {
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
        if !out.is_empty() {
            out.push("pass");
        }
        out
    }

    /// `game.num_certs(entity)`: the certificates that count (every 1871
    /// market cell counts for the limit), plus the companies other than the P
    /// companies (G1871#num_certs).
    pub(crate) fn g1871_num_certs(&self, holder: &EntityId) -> i32 {
        let st = self.g71();
        let shares = st.shares.all.iter().filter(|s| &s.owner == holder && s.counts_for_limit).count() as i32;
        let companies = match holder.player_id() {
            Some(pid) => st
                .player_companies
                .get(&pid)
                .map_or(0, |v| v.iter().filter(|c| !st.peir_companies.contains(c)).count() as i32),
            None => 0,
        };
        shares + companies
    }

    /// ShareBuying#can_gain?: `holding_ok?` (no more than the corporation's
    /// max ownership after the buy) and the cert limit.
    fn g1871_can_gain(&self, holder: &EntityId, corp: &str, percent: i32) -> bool {
        let st = self.g71();
        let max = st.corps.get(corp).map_or(60, |c| c.max_ownership_percent);
        st.shares.percent_of(holder, corp) + percent <= max
            && self.g1871_num_certs(holder) < data::cert_limit(self.players.len() as u8) as i32
    }

    /// Whether the player owns the Union Bank company.
    pub(crate) fn g1871_owns_ub(&self, pid: u32) -> bool {
        self.g1871_co_idx(UB_COMPANY).map_or(false, |i| self.companies[i].owner == EntityId::player(pid))
    }

    /// G1871's `can_buy_shares?(entity, shares)` for one owner's shares of a
    /// corporation, at a turn's start (nothing sold or bought yet): the
    /// smallest buyable certificate; the player's cash (with the Union Bank's
    /// for its owner) covers its price; the player or (for its owner) the
    /// Union Bank can gain it.
    fn g1871_can_buy_shares(&self, pid: u32, corp: &str, owner: &EntityId) -> bool {
        let st = self.g71();
        let mut min: Option<usize> = None;
        for i in st.shares.shares_of(owner, corp) {
            if !st.shares.all[i].buyable {
                continue;
            }
            if min.map_or(true, |m| st.shares.all[i].percent < st.shares.all[m].percent) {
                min = Some(i);
            }
        }
        let Some(m) = min else { return false };
        let Some(price) = self.g1871_price(corp) else { return false };
        let pct = st.shares.all[m].percent;
        let sp = st.shares.share_percent_forced(corp, st.corps.get(corp).and_then(|c| c.forced_share_percent));
        let bundle_price = if sp == 0 { 0 } else { (price as f64 * (pct as f64 / sp as f64)).ceil() as i32 };
        let owns_ub = self.g1871_owns_ub(pid);
        let cash = self.g1871_player_cash(pid) + if owns_ub { st.ub_cash } else { 0 };
        let player_gain = self.g1871_can_gain(&EntityId::player(pid), corp, pct);
        let bank_gain = owns_ub && self.g1871_can_gain(&ub_id(), corp, pct);
        cash >= bundle_price && (player_gain || bank_gain)
    }

    /// BuySellParShares#can_buy_any? (G1871's `can_buy_any_from_market?`
    /// skips companies not ipoed; `can_buy_any_from_ipo?` the ipoed ones'
    /// treasuries; no purchase from players).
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
    /// Mainline, the Shortline and the PEIR.
    fn g1871_can_exchange_any(&self, pid: u32) -> bool {
        let st = self.g71();
        let Some(companies) = st.player_companies.get(&pid) else { return false };
        for c in companies {
            if matches!(c.as_str(), "MC" | "VR" | "SB") {
                return true;
            }
            if c == "IB" {
                let ml = self.g1871_mainline();
                let sl = self.g1871_shortline();
                for corp in &st.corporations {
                    if !st.corps[corp].ipoed || *corp == ml || *corp == sl || corp == PEIR {
                        continue;
                    }
                    if !st.shares.shares_of(&EntityId::market(), corp).is_empty() {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Tranches#tranch_available?: the current tranche has an open slot and
    /// every company of the tranche before it has operated or sold out.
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

    /// G1871 `can_ipo_any?`: a free tranche slot, a company that can par (not
    /// a branch, not the PEIR, not ipoed) whose president's certificate the
    /// player (or the Union Bank with its owner's help) can buy at the
    /// cheapest par. (Only the tranche matters at the first stock round.)
    fn g1871_can_ipo_any(&self, pid: u32) -> bool {
        if !self.g1871_tranch_available() {
            return false;
        }
        let st = self.g71();
        let min_par = st.market.par_prices.iter().filter_map(|&at| st.market.cell(at)).map(|c| c.price).min();
        let Some(min_par) = min_par else { return false };
        let cash = self.g1871_player_cash(pid) + if self.g1871_owns_ub(pid) { st.ub_cash } else { 0 };
        st.corporations.iter().any(|c| {
            let cs = &st.corps[c];
            !cs.ipoed && c != PEIR && !cs.full_name.contains("Branch") && cash >= 2 * min_par
        })
    }

    /// G1871#can_split? over the companies (a free tranche slot, an ipoed
    /// company other than the PEIR, controlled by the player, whose president
    /// holds 40%, with two tokens out).
    fn g1871_can_split_any(&self, pid: u32) -> bool {
        if !self.g1871_tranch_available() {
            return false;
        }
        let st = self.g71();
        st.corporations.iter().any(|c| {
            let cs = &st.corps[c];
            if c == PEIR || !cs.ipoed {
                return false;
            }
            let acting = if cs.owner == ub_id() {
                self.g1871_co_idx(UB_COMPANY).and_then(|i| self.companies[i].owner.player_id())
            } else {
                cs.owner.player_id()
            };
            let placed = self.corporations[self.g1871_ci(c)].tokens.iter().filter(|t| t.used).count();
            acting == Some(pid) && st.shares.percent_of(&cs.owner, c) >= 40 && placed >= 2
        })
    }

    /// BuySellParShares#can_sell_any? (SELL_AFTER :operate): nothing before a
    /// company has operated; after that, the stock round's stage.
    fn g1871_can_sell_any(&self, pid: u32) -> bool {
        let st = self.g71();
        let me = EntityId::player(pid);
        st.corporations.iter().any(|c| st.corps[c].operated && st.shares.percent_of(&me, c) > 0)
    }

    /// Round::Stock#setup (G1871's: `@bank_bought = false`, then
    /// `skip_steps`; `next_entity!` unless a step blocks).
    pub(crate) fn g1871_stock_setup(&mut self) -> Result<(), GameError> {
        self.r71m().at_start = true;
        self.r71m().bank_bought = false;
        self.g1871_skip_steps();
        if self.g1871_active_step().is_none() {
            self.g1871_stock_next_entity()?;
        }
        Ok(())
    }

    /// Round::Stock#next_entity!: past every player with nothing to do (each
    /// passed by `skip_steps`), to the next one whose turn blocks.
    pub(crate) fn g1871_stock_next_entity(&mut self) -> Result<(), GameError> {
        for _ in 0..64 {
            if self.r71().entities.iter().all(|&p| self.g1871_player_passed(p)) {
                return err("1871: the stock round ended at its start; its finish is not ported yet");
            }
            let n = self.r71().entities.len();
            let r = self.r71m();
            r.entity_index = (r.entity_index + 1) % n;
            // start_entity: the steps unpassed and set up, skip_steps
            for p in r.passed.iter_mut() {
                *p = false;
            }
            self.g1871_skip_steps();
            if self.g1871_active_step().is_some() {
                return Ok(());
            }
        }
        err("1871: the stock round's next_entity! did not settle")
    }
}
