//! The merger and conversion round: `G1817::Round::Merger` and its steps
//! `G1817::Step::Conversion`, `PostConversion`, `PostConversionLoans` and
//! `ReduceTokens` (docs/RUST_PORT_1817_1871_1846.md §1.2 mechanism 5).
//!
//! Each floated corporation outside the zones (operating order) may convert
//! (2 → 5, 5 → 10 shares: new treasury shares, tokens to buy) or merge with
//! a corporation of its size (2 + 2: the prices' sum, a 5-share company, the
//! other president paid a share; 5 + 5: the average, `migrate_shares`), or
//! pass. After a conversion or merger the players, from the president on,
//! may buy its treasury shares (a non-president once; the president while
//! able), or sell; then the corporation may take loans; then it buys the
//! tokens the conversion needs or liquidates.
//!
//! Ruby quirks kept: PostConversion#process_sell_shares checks no bundle (any
//! sale by a non-president holding shares of the converted corporation);
//! Conversion does not check the phase's sizes.

use crate::actions::{Action, GameError};
use crate::entities::{EntityId, Token};
use crate::game::BaseGame;

use super::corp::Bundle;
use super::{err, Ent};

impl BaseGame {
    /// The merger round's `entities` (the players while a corporation just
    /// converted or merged, else its corporations).
    pub(crate) fn g1817_mr_entities(&self) -> Vec<Ent> {
        if self.ma17().converted.is_some() {
            self.players.iter().map(|p| Ent::Player(p.id)).collect()
        } else {
            self.r17().entities.iter().map(|c| Ent::Corp(c.clone())).collect()
        }
    }

    /// Conversion's current entity (`entities[entity_index]`).
    pub(crate) fn g1817_conversion_current(&self) -> Option<Ent> {
        self.g1817_mr_entities().get(self.r17().entity_index).cloned()
    }

    /// G1817::Round::Merger#setup: skip_steps, `next_entity!` if finished.
    pub(crate) fn g1817_mr_setup(&mut self) {
        self.g1817_skip_steps();
        if self.g1817_active_step().is_none() {
            self.g1817_mr_next_entity();
        }
    }

    /// G1817::Round::Merger#next_entity!.
    pub(crate) fn g1817_mr_next_entity(&mut self) {
        for _ in 0..4096 {
            let n = self.r17().entities.len();
            if n > 0 {
                let r = self.r17m();
                r.entity_index = (r.entity_index + 1) % n;
            }
            if self.r17().entity_index == 0 {
                return;
            }
            let k = self.r17().steps.len();
            for i in 0..k {
                let r = self.r17m();
                r.passed[i] = false;
                r.acted[i] = false;
            }
            self.g1817_skip_steps();
            if self.g1817_active_step().is_some() {
                return;
            }
        }
    }

    /// G1817::Round::Merger#after_process.
    pub(crate) fn g1817_mr_after_process(&mut self) {
        if self.g1817_active_step().is_some() {
            return;
        }
        if self.ma17().tokens_needed.is_some() {
            if let Some(c) = self.ma17().converted.clone() {
                self.g1817_mr_purchase_tokens(&c);
                if self.ma17().tokens_needed.is_some() {
                    // liquidate!: it cannot buy the tokens
                    self.g1817_liquidate(&c);
                    self.ma17m().tokens_needed = None;
                }
            }
        }
        self.ma17m().converted = None;
        let ids: Vec<u32> = self.players.iter().map(|p| p.id).collect();
        for p in ids {
            self.g1817_unpass_player(p);
        }
        self.g1817_mr_next_entity();
    }

    /// The tokens' cost ($50 each, the Station Subsidy's $50 off).
    fn g1817_mr_token_cost(&self, corp: &str) -> i32 {
        let mut cost = self.ma17().tokens_needed.unwrap_or(0) * 50;
        if self.g1817_volatility() && self.g1817_owns_company(corp, "P21") {
            cost -= 50;
        }
        cost
    }

    /// G1817::Round::Merger#purchase_tokens.
    fn g1817_mr_purchase_tokens(&mut self, corp: &str) {
        let Some(n) = self.ma17().tokens_needed else { return };
        if n == 0 {
            self.ma17m().tokens_needed = None;
            return;
        }
        let cost = self.g1817_mr_token_cost(corp);
        if cost > self.corporations[self.g1817_ci(corp)].cash {
            return;
        }
        let ci = self.g1817_ci(corp);
        for _ in 0..n {
            self.corporations[ci].tokens.push(Token::new(corp.to_string(), 0));
        }
        if cost > 0 {
            self.g1817_spend(&EntityId::corporation(corp), cost, &EntityId::bank());
        }
        self.ma17m().tokens_needed = None;
    }

    // -----------------------------------------------------------------------
    // Conversion
    // -----------------------------------------------------------------------

    pub(crate) fn g1817_conversion_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.g1817_conversion_current().as_ref() != Some(ent) {
            return vec![];
        }
        let mut a = Vec::new();
        let total = self.g17().shares.total_shares(c);
        if total == 2 || total == 5 {
            a.push("convert");
        }
        if !self.g1817_mergeable(c).is_empty() {
            a.push("merge");
        }
        if !a.is_empty() {
            a.push("pass");
        }
        a
    }

    /// Conversion#mergeable: floated corporations of the same size (not 10),
    /// outside the zones, not converted this round; a 5 + 5 needs a player
    /// with 40% between them; a 2 + 2 of two presidents needs the
    /// survivor's president to afford the new price.
    pub(crate) fn g1817_mergeable(&self, corp: &str) -> Vec<String> {
        let ci = self.g1817_ci(corp);
        if !self.corporations[ci].floated || !self.g1817_cell(corp).map_or(false, |c| c.normal_movement()) {
            return vec![];
        }
        let total = self.g17().shares.total_shares(corp);
        let mut out = Vec::new();
        for t in &self.corporations {
            let ts = &t.sym;
            if !t.floated || ts == corp || self.ma17().converts.contains(ts) {
                continue;
            }
            let Some(cell) = self.g1817_cell(ts) else { continue };
            if !cell.normal_movement() || cell.acquisition() {
                continue;
            }
            let tt = self.g17().shares.total_shares(ts);
            if tt == 10 || tt != total {
                continue;
            }
            if tt == 5 && self.g1817_merged_max_share_holder(corp, ts) < 40 {
                continue;
            }
            if tt == 2 && self.g1817_corp_owner(corp) != self.g1817_corp_owner(ts) {
                let price = self.g1817_new_merge_price(corp, ts).map_or(i32::MAX, |at| self.g17().market.cell(at).map_or(0, |c| c.price));
                let pres_cash = self.g1817_corp_player(corp).map_or(0, |p| self.g1817_player_cash(p));
                if pres_cash < price {
                    continue;
                }
            }
            out.push(ts.clone());
        }
        out
    }

    fn g1817_merged_max_share_holder(&self, a: &str, b: &str) -> i32 {
        let mut m: Vec<(u32, i32)> = self.g17().shares.player_share_holders(a);
        for (p, v) in self.g17().shares.player_share_holders(b) {
            match m.iter_mut().find(|x| x.0 == p) {
                Some(x) => x.1 += v,
                None => m.push((p, v)),
            }
        }
        m.iter().map(|x| x.1).max().unwrap_or(0)
    }

    /// Conversion#new_share_price: 2 + 2 the sum, 5 + 5 the average, the
    /// cell at or below.
    fn g1817_new_merge_price(&self, corp: &str, target: &str) -> Option<(usize, usize)> {
        let a = self.g1817_price(corp)?;
        let b = self.g1817_price(target)?;
        let p = if self.g17().shares.total_shares(corp) == 2 { a + b } else { (a + b) / 2 };
        self.g1817_find_share_price(p)
    }

    pub(crate) fn g1817_conversion_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("Conversion: not a corporation") };
        let c = c.clone();
        match action {
            Action::Convert { .. } => {
                self.g1817_convert(&c)?;
                let after = self.g17().shares.total_shares(&c);
                let tokens = self.corporations[self.g1817_ci(&c)].tokens.len() as i32;
                let needed = match after {
                    5 => {
                        if tokens < 8 {
                            1
                        } else {
                            0
                        }
                    }
                    10 => (8 - tokens).max(0).min(2),
                    _ => 0,
                };
                let at = self.g1817_at(&c);
                let ma = self.ma17m();
                ma.tokens_needed = Some(needed);
                ma.converts.push(c.clone());
                ma.converted_price = at;
                ma.converted = Some(c);
                Ok(())
            }
            Action::Merge { corporation_sym, .. } => self.g1817_process_merge(&c, corporation_sym),
            Action::Pass { .. } => {
                self.r17m().passed[i] = true;
                Ok(())
            }
            _ => err(format!("Conversion cannot process {}", action.action_type())),
        }
    }

    /// Conversion#process_merge.
    fn g1817_process_merge(&mut self, corp: &str, target: &str) -> Result<(), GameError> {
        if !self.g1817_mergeable(corp).iter().any(|t| t == target) {
            return err(format!("Choose a corporation to merge with {corp}"));
        }
        let (ci, ti) = (self.g1817_ci(corp), self.g1817_ci(target));
        // the target's cash, companies, loans, trains
        let cash = self.corporations[ti].cash;
        if cash > 0 {
            self.g1817_spend(&EntityId::corporation(target), cash, &EntityId::corporation(corp));
        }
        self.g1817_transfer_companies(target, corp);
        let loans = std::mem::take(&mut self.g17m().corps.get_mut(target).expect("corp").loans);
        self.g17m().corps.get_mut(corp).expect("corp").loans.extend(loans);
        let trains = std::mem::take(&mut self.corporations[ti].trains);
        for mut t in trains {
            t.owner = EntityId::corporation(corp);
            self.corporations[ci].trains.push(t);
        }
        // tokens
        let others = vec![target.to_string()];
        self.g1817_remove_duplicate_tokens(corp, &others);
        if self.g1817_tokens_above_limits(corp, &others) {
            self.ma17m().removing_tokens = Some((corp.to_string(), others.clone()));
        } else {
            self.g1817_move_tokens_to_surviving(corp, &others)?;
        }
        let initial = self.g17().shares.total_shares(corp);
        let at = self.g1817_new_merge_price(corp, target).ok_or_else(|| GameError::new("no merged price"))?;
        let price = self.g17().market.cell(at).map_or(0, |c| c.price);
        self.g1817_move_to(corp, at, false);
        let owner = self.g1817_corp_owner(corp);
        let target_owner = self.g1817_corp_owner(target);
        if initial == 2 {
            self.g1817_convert(corp)?;
            if owner != target_owner {
                // the survivor's president buys a share; the target's gets
                // the first treasury share free
                self.g1817_spend(&owner, price, &EntityId::corporation(corp));
                let me = EntityId::corporation(corp);
                if let Some(&first) = self.g1817_shares_of(&me, corp).first() {
                    let pct = self.g1817_share(corp, first).map_or(0, |s| s.percent);
                    let b = Bundle { corp: corp.to_string(), shares: vec![first], percent: pct };
                    self.g1817_transfer_shares(&b, &target_owner, None, true, false);
                    self.g1817_update_floated(corp);
                }
            }
        } else {
            self.g1817_migrate_shares(corp, target)?;
        }
        self.g1817_reset_corporation(target);
        // @round.entities.delete(target); goto_entity!(corporation)
        self.r17m().entities.retain(|e| e != target);
        if let Some(pos) = self.r17().entities.iter().position(|e| e == corp) {
            self.r17m().entity_index = pos;
        }
        let at = self.g1817_at(corp);
        let ma = self.ma17m();
        ma.converted = Some(corp.to_string());
        ma.converted_price = at;
        ma.converts.push(corp.to_string());
        Ok(())
    }

    /// `@game.transfer(:companies, from, to)`.
    pub(crate) fn g1817_transfer_companies(&mut self, from: &str, to: &str) {
        let from_e = EntityId::corporation(from);
        for c in self.companies.iter_mut() {
            if !c.closed && c.owner == from_e {
                c.owner = EntityId::corporation(to);
            }
        }
    }

    // -----------------------------------------------------------------------
    // PostConversion
    // -----------------------------------------------------------------------

    /// The converted corporation's first treasury share as a bundle.
    fn g1817_pc_first_treasury(&self, corp: &str) -> Option<Bundle> {
        let me = EntityId::corporation(corp);
        let first = *self.g1817_shares_of(&me, corp).first()?;
        let pct = self.g1817_share(corp, first)?.percent;
        Some(Bundle { corp: corp.to_string(), shares: vec![first], percent: pct })
    }

    /// PostConversion#can_buy? (ShareBuyingWithShorts#can_gain?).
    fn g1817_pc_can_buy(&self, pid: u32, b: &Bundle) -> bool {
        let Some(conv) = self.ma17().converted.as_deref() else { return false };
        if b.corp != conv || self.g1817_bundle_owner(b).is_market() || self.g1817_bundle_owner(b).is_player() {
            return false;
        }
        if self.g1817_player_cash(pid) < self.g1817_bundle_price(&b.corp, b.percent) {
            return false;
        }
        if self.g1817_in_zone(&b.corp) {
            return false;
        }
        let me = EntityId::player(pid);
        !self.g1817_entity_shorts(&me, &b.corp).is_empty()
            || (self.g1817_holding_ok(&me, &b.corp, b.percent) && self.g1817_num_certs(pid) < self.g1817_cert_limit())
    }

    fn g1817_pc_can_buy_any(&self, pid: u32) -> bool {
        let Some(conv) = self.ma17().converted.clone() else { return false };
        self.g1817_pc_first_treasury(&conv).map_or(false, |b| self.g1817_pc_can_buy(pid, &b))
    }

    fn g1817_pc_can_sell(&self, pid: u32) -> bool {
        let Some(conv) = self.ma17().converted.as_deref() else { return false };
        let me = EntityId::player(pid);
        self.g1817_corp_owner(conv) != me
            && self.g1817_shares_of(&me, conv).iter().any(|&i| self.g1817_share(conv, i).map_or(false, |s| s.percent > 0))
    }

    /// PostConversion#active_entities: from the president on, the first
    /// player not passed who can buy or sell — while the price is the one
    /// the conversion left (a loan ends the buying).
    pub(crate) fn g1817_pc_current(&self) -> Option<u32> {
        let conv = self.ma17().converted.clone()?;
        if self.g1817_at(&conv) != self.ma17().converted_price {
            return None;
        }
        let owner = self.g1817_corp_player(&conv)?;
        let at = self.players.iter().position(|p| p.id == owner)?;
        let n = self.players.len();
        (0..n)
            .map(|k| self.players[(at + k) % n].id)
            .find(|&p| !self.g1817_player_passed(p) && (self.g1817_pc_can_buy_any(p) || self.g1817_pc_can_sell(p)))
    }

    pub(crate) fn g1817_pc_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Player(p) = *ent else { return vec![] };
        if self.ma17().converted.is_none() {
            return vec![];
        }
        let mut a = Vec::new();
        if self.g1817_pc_can_buy_any(p) {
            a.push("buy_shares");
        }
        if self.g1817_pc_can_sell(p) {
            a.push("sell_shares");
        }
        if !a.is_empty() {
            a.push("pass");
        }
        a
    }

    pub(crate) fn g1817_pc_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(p) = *ent else { return err("PostConversion: not a player") };
        let conv = self.ma17().converted.clone().ok_or_else(|| GameError::new("no converted corporation"))?;
        match action {
            Action::BuyShares { corporation_sym, share_indices, percent, .. } => {
                let b = self.g1817_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                let me = EntityId::player(p);
                let unshort = self.g1817_percent_of(&me, &conv) < 0;
                if !self.g1817_pc_can_buy(p, &b) {
                    return err(format!("Cannot buy a share of {corporation_sym}"));
                }
                self.g1817_pool_buy_shares(&me, &b)?;
                if unshort {
                    if let Some(&first) = b.shares.first() {
                        self.g1817_unshort(&me, &b.corp, first);
                    }
                }
                if self.g1817_corp_owner(&conv) != me || !self.g1817_pc_can_buy_any(p) {
                    self.g1817_pass_player(p);
                }
                Ok(())
            }
            Action::SellShares { corporation_sym, share_indices, percent, .. } => {
                let b = self.g1817_action_bundle(corporation_sym, share_indices, Some(*percent as i32))?;
                self.g1817_sell_shares_and_change_price(&b, true);
                self.g1817_pass_player(p);
                Ok(())
            }
            Action::Pass { .. } => {
                self.g1817_pass_player(p);
                Ok(())
            }
            _ => err(format!("PostConversion cannot process {}", action.action_type())),
        }
    }

    // -----------------------------------------------------------------------
    // PostConversionLoans
    // -----------------------------------------------------------------------

    pub(crate) fn g1817_pcl_current(&self) -> Option<String> {
        let conv = self.ma17().converted.clone()?;
        self.g1817_can_take_loan(&conv).then_some(conv)
    }

    pub(crate) fn g1817_pcl_actions(&self, ent: &Ent) -> Vec<&'static str> {
        let Ent::Corp(c) = ent else { return vec![] };
        if self.ma17().converted.as_deref() != Some(c.as_str()) {
            return vec![];
        }
        if self.g1817_can_take_loan(c) {
            vec!["take_loan", "pass"]
        } else {
            vec![]
        }
    }

    pub(crate) fn g1817_pcl_process(&mut self, i: usize, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("PostConversionLoans: not a corporation") };
        let c = c.clone();
        match action {
            Action::TakeLoan { .. } => self.g1817_take_loan(&c),
            Action::Pass { .. } => {
                self.r17m().passed[i] = true;
                Ok(())
            }
            _ => err(format!("PostConversionLoans cannot process {}", action.action_type())),
        }
    }

    // -----------------------------------------------------------------------
    // ReduceTokens
    // -----------------------------------------------------------------------

    pub(crate) fn g1817_reduce_current(&self) -> Option<String> {
        self.ma17().removing_tokens.as_ref().map(|(s, _)| s.clone())
    }

    /// ReduceTokens#available_hex: a hex with a token of the surviving or
    /// the others (both, while they share a hex).
    pub(crate) fn g1817_reduce_available_hex(&self, entity: &str, hex: &str) -> bool {
        let Some((surviving, others)) = self.ma17().removing_tokens.clone() else { return false };
        if entity != surviving {
            return false;
        }
        let s_tok = self.g1817_token_city(&surviving, hex).is_some();
        let o_tok = others.iter().any(|o| self.g1817_token_city(o, hex).is_some());
        if self.g1817_tokens_in_same_hex(&surviving, &others) {
            s_tok && o_tok
        } else {
            s_tok || o_tok
        }
    }

    pub(crate) fn g1817_reduce_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Corp(c) = ent else { return err("ReduceTokens: not a corporation") };
        let Action::RemoveToken { hex_id, city_index, slot, .. } = action else {
            return err(format!("ReduceTokens cannot process {}", action.action_type()));
        };
        let c = c.clone();
        let hex = self.g1817_resolve_hex(hex_id)?;
        let hi = self.hex_idx[&hex];
        let ci = *city_index as usize;
        let Some(city) = self.hexes[hi].tile.cities.get(ci) else { return err(format!("{hex} has no city {ci}")) };
        let Some(Some(tok)) = city.tokens.get(*slot as usize).cloned() else {
            return err(format!("No token in {hex} slot {slot}"));
        };
        if !self.g1817_reduce_available_hex(&c, &hex) {
            return err(format!("Cannot remove {} token", tok.corporation_id));
        }
        self.g1817_remove_token(&tok.corporation_id, &hex);
        let (surviving, others) = self.ma17().removing_tokens.clone().expect("reduction");
        if self.g1817_tokens_above_limits(&surviving, &others) {
            return Ok(());
        }
        self.g1817_move_tokens_to_surviving(&surviving, &others)?;
        self.ma17m().removing_tokens = None;
        Ok(())
    }
}
