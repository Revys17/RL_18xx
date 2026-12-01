//! The cash crisis and bankruptcy: `G1817::Step::CashCrisis` (on
//! EmergencyMoney) and `G1817::Step::Bankrupt` (on Engine's Bankrupt), as the
//! operating round runs them (and, from its stage, the acquisition round) —
//! docs/RUST_PORT_1817_1871_1846.md §1.2 mechanism 8.
//!
//! A player is in a cash crisis while their cash is negative (a president
//! paying a liquidated corporation's interest, a short's dividend). The
//! first such player in seat order from `@round.cash_crisis_player` must
//! sell, only what the debt needs (`selling_minimum_shares?`), never shares
//! of a corporation in either zone, never so that a presidency changes — or
//! go bankrupt: the largest sellable bundles go first, then everything left
//! to the pool, the player's corporations liquidate and the pool presides,
//! the debt is forgiven, the cert limit follows the players left.
//!
//! Ruby quirks kept: `process_bankrupt` does not check `can_go_bankrupt?`
//! (a recorded bankruptcy with shares to sell replays; the generator offers
//! it only once no sale can cover the debt: rules 7.4, Caleb's decision,
//! 2026-12-01), and its transfer of the player's cash to the
//! interest-defaulting corporation reads a step ivar nothing sets (a dead
//! branch: never paid). Rules 7.4 (the same decision): the player's
//! leftover shares, short shares and privates are placed in the open market
//! without raising cash for anyone.

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::corp::Bundle;
use super::{err, Ent};

impl BaseGame {
    /// CashCrisis / Bankrupt#active_entities: the first player (seat order
    /// from the round's cash-crisis player) with negative cash.
    pub(crate) fn g1817_crisis_player(&self) -> Option<u32> {
        let start = self.g1817_cash_crisis_player()?;
        let at = self.players.iter().position(|p| p.id == start)?;
        let n = self.players.len();
        (0..n).map(|k| &self.players[(at + k) % n]).find(|p| p.cash < 0).map(|p| p.id)
    }

    /// `@round.cash_crisis_player` of the live round.
    pub(crate) fn g1817_cash_crisis_player(&self) -> Option<u32> {
        match self.r17().kind {
            super::RoundKind::Operating | super::RoundKind::Acquisition => self.or17().cash_crisis_player,
            _ => None,
        }
    }

    pub(crate) fn g1817_crisis_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match ent {
            Ent::Player(p) if Some(*p) == self.g1817_crisis_player() => vec!["sell_shares"],
            _ => vec![],
        }
    }

    pub(crate) fn g1817_bankrupt_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match ent {
            Ent::Player(p) if Some(*p) == self.g1817_crisis_player() => vec!["bankrupt"],
            _ => vec![],
        }
    }

    /// CashCrisis#can_sell?: EmergencyMoney's (the minimum the debt needs)
    /// and neither zone.
    pub(crate) fn g1817_crisis_can_sell(&self, pid: u32, b: &Bundle) -> bool {
        if self.g1817_in_zone(&b.corp) {
            return false;
        }
        let need = -self.g1817_player_cash(pid);
        self.g1817_emr_can_sell(pid, b, need, false)
    }

    /// Rules 7.4: whether the player's cash and every sale the crisis allows (each corporation's largest sellable
    /// bundle at its price now: no shares of a corporation in either zone, none that moves a presidency) together
    /// cover the debt -- then the player must sell and may not go bankrupt ("If the player has sold all the shares
    /// possible, and still can't make payment, he is bankrupt").
    pub(crate) fn g1817_crisis_sales_cover(&self, pid: u32) -> bool {
        let me = EntityId::player(pid);
        let mut money = self.g1817_player_cash(pid) as i64;
        let corps: Vec<String> = self.corporations.iter().map(|c| c.sym.clone()).collect();
        for corp in corps {
            if self.g1817_in_zone(&corp) {
                continue;
            }
            let best = self
                .g1817_bundles_for_corporation(&me, &corp)
                .into_iter()
                .filter(|b| self.g1817_emr_can_sell(pid, b, i32::MAX, false))
                .map(|b| self.g1817_bundle_price(&corp, b.percent))
                .max()
                .unwrap_or(0);
            money += best as i64;
        }
        money >= 0
    }

    /// The refusal of a bankruptcy while sales could cover the debt (rules 7.4).
    pub(crate) fn g1817_bankrupt_too_soon_words(&self, pid: u32) -> String {
        let owed = -self.g1817_player_cash(pid);
        let name = self.players.iter().find(|p| p.id == pid).map_or_else(|| pid.to_string(), |p| p.name.clone());
        format!(
            "{name} can still cover the ${owed} owed by selling shares: a player goes bankrupt only after selling all \
             the shares possible (1817 rules 7.4)"
        )
    }

    /// CashCrisis#process_sell_shares.
    pub(crate) fn g1817_crisis_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(p) = ent else { return err("CashCrisis: not a player") };
        let Action::SellShares { corporation_sym, share_indices, percent, .. } = action else {
            return err(format!("CashCrisis cannot process {}", action.action_type()));
        };
        let p = *p;
        let b = self.g1817_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
        if !self.g1817_crisis_can_sell(p, &b) {
            return err(format!("Cannot sell shares of {corporation_sym}"));
        }
        self.g1817_sell_shares_and_change_price(&b, true);
        self.g1817_recalculate_order();
        Ok(())
    }

    /// Round::Operating#recalculate_order: the corporations after the
    /// current one re-sorted (and those in the liquidation cell dropped).
    pub(crate) fn g1817_recalculate_order(&mut self) {
        if self.r17().kind != super::RoundKind::Operating {
            return;
        }
        let idx = self.r17().entity_index;
        let rest: Vec<String> = self.r17().entities.iter().skip(idx + 1).cloned().collect();
        let order: Vec<String> = self.g1817_operating_order().into_iter().filter(|c| rest.contains(c)).collect();
        let r = self.r17m();
        r.entities.truncate(idx + 1);
        r.entities.extend(order);
    }

    /// `Corporation#sort_order_key` (price descending, further right, then
    /// the earlier arrival, then the name); None without a price.
    pub(crate) fn g1817_sort_key(&self, corp: &str) -> Option<(i32, i64, usize, usize, String)> {
        let at = self.g1817_at(corp)?;
        let price = self.g17().market.cell(at).map_or(0, |x| x.price);
        Some((-price, -(at.1 as i64), at.0, self.g17().market.arrival_index(corp, at), corp.to_string()))
    }

    /// The corporations a player holds certificates of, as
    /// `shares_by_corporation(sorted: true)` orders them.
    fn g1817_holdings_sorted(&self, pid: u32) -> Vec<String> {
        let me = EntityId::player(pid);
        let mut corps: Vec<String> = Vec::new();
        for s in &self.g17().shares.all {
            if s.owner == me && !corps.contains(&s.corp) {
                corps.push(s.corp.clone());
            }
        }
        corps.sort_by(|a, b| match (self.g1817_sort_key(a), self.g1817_sort_key(b)) {
            (None, _) => std::cmp::Ordering::Less,
            (_, None) => std::cmp::Ordering::Greater,
            (Some(x), Some(y)) => x.cmp(&y),
        });
        corps
    }

    /// G1817 Bankrupt#process_bankrupt.
    pub(crate) fn g1817_bankrupt_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(pid) = ent else { return err("Bankrupt: not a player") };
        if !matches!(action, Action::Bankrupt { .. }) {
            return err(format!("Bankrupt cannot process {}", action.action_type()));
        }
        let pid = *pid;
        let me = EntityId::player(pid);
        // the largest sellable bundle of each corporation (CashCrisis#can_sell?)
        for corp in self.g1817_holdings_sorted(pid) {
            if self.g1817_at(&corp).is_none() {
                continue;
            }
            let mut best: Option<Bundle> = None;
            let mut best_price = i32::MIN;
            for b in self.g1817_bundles_for_corporation(&me, &corp) {
                if !self.g1817_crisis_can_sell(pid, &b) {
                    continue;
                }
                let price = self.g1817_bundle_price(&corp, b.percent);
                if price > best_price {
                    best_price = price;
                    best = Some(b);
                }
            }
            if let Some(b) = best {
                self.g1817_sell_shares_and_change_price(&b, true);
            }
        }
        // everything left to the pool, no presidency change; the player's
        // corporations liquidate and the pool presides. Rules 7.4 (Caleb's
        // decision, 2026-12-01): "Place all the player's stock shares, short
        // shares, and private companies in the open market" -- placed, no
        // cash raised for anyone (Ruby sells the long shares for cash)
        for corp in self.g1817_holdings_sorted(pid) {
            let shares = self.g1817_shares_of(&me, &corp);
            if shares.is_empty() {
                continue;
            }
            let percent: i32 = shares.iter().filter_map(|&i| self.g1817_share(&corp, i)).map(|s| s.percent).sum();
            let b = Bundle { corp: corp.clone(), shares, percent };
            self.g1817_transfer_shares(&b, &EntityId::market(), None, false, false);
            self.g1817_close_market_shorts();
            if self.g1817_corp_owner(&corp) != me {
                continue;
            }
            self.g1817_liquidate(&corp);
            if let Some(c) = self.g17m().corps.get_mut(&corp) {
                c.owner = EntityId::market();
            }
        }
        // the player's private companies into the open market (7.4): the
        // market's, inert -- they pay nothing (Ruby leaves them with the
        // bankrupt player, still paid each operating round) and count for
        // nobody
        let comps: Vec<usize> =
            (0..self.companies.len()).filter(|&i| !self.companies[i].closed && self.companies[i].owner == me).collect();
        for i in comps {
            self.companies[i].owner = EntityId::market();
        }
        self.g1817_recalculate_order();
        // the debt forgiven, any cash to the bank
        let cash = self.g1817_player_cash(pid);
        if cash != 0 {
            self.g1817_spend(&me, cash, &EntityId::bank());
        }
        // declare_bankrupt (CERT_LIMIT_CHANGE_ON_BANKRUPTCY)
        self.g1817_player_mut(pid).bankrupt = true;
        let live = self.players.iter().filter(|p| !p.bankrupt).count() as u8;
        let fam = self.fam17();
        if (fam.player_range.0..=fam.player_range.1).contains(&live) {
            self.cert_limit = (fam.cert_limit)(live);
        }
        self.g1817_close_market_shorts();
        Ok(())
    }
}
