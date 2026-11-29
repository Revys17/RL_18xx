//! `G1817::Game`'s share, loan and market operations, and the shared Ruby
//! they run on (`SharePool#buy_shares` / `sell_shares` / `transfer_shares`
//! / `change_president`, `ShareBundle`, `Game::Base#bundles_for_corporation`,
//! `#num_certs`, `Corporation#holding_ok?` / `#floated?`), over the family's
//! own share pool (docs/RUST_PORT_1817_1871_1846.md §1.2 mechanisms 2, 3, 4
//! and 6).
//!
//! What Ruby keeps apart, this keeps apart too: `Corporation#share_holders`
//! (`SharePool::holders`) is updated by a bundle's percent when a bundle is
//! transferred, by each share's percent when one share is (`Share#transfer`,
//! `add_new_share`, `remove_share`), and NOT when `move_share` moves a share
//! inside a presidency swap — so the hash can drift from the certificates
//! exactly as Ruby's does. `Corporation#owner` (the president, `CorpSt::
//! owner`) is a field of its own that `transfer_shares` sets.

use crate::entities::EntityId;
use crate::game::BaseGame;

use super::shares::Share;

/// A Ruby `ShareBundle`: certificates of one corporation, one owner, and the
/// bundle's percent (below the certificates' sum for a partial president's
/// certificate).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub corp: String,
    /// The certificates' indices (Ruby id `"<corp>_<index>"`).
    pub shares: Vec<u32>,
    pub percent: i32,
}

/// The token every 1817 corporation buys on sizing / conversion
/// (`G1817::Step::BuySellParShares::TOKEN_COST`).
pub const TOKEN_COST: i32 = 50;

impl BaseGame {
    pub(crate) fn g1817_ci(&self, corp: &str) -> usize {
        *self.corp_idx.get(corp).unwrap_or_else(|| panic!("1817: unknown corporation {corp}"))
    }

    // -- cash ------------------------------------------------------------------

    /// The cash of a holder (a player, a corporation; the bank; the share pool
    /// has none: Ruby `SharePool#cash` is 0).
    pub(crate) fn g1817_cash_of(&self, who: &EntityId) -> i32 {
        if let Some(p) = who.player_id() {
            return self.g1817_player_cash(p);
        }
        if let Some(c) = who.corp_sym() {
            return self.corporations[self.g1817_ci(c)].cash;
        }
        if who.0 == "bank" {
            return self.bank.cash;
        }
        0
    }

    fn g1817_add_cash(&mut self, who: &EntityId, delta: i32) {
        if let Some(p) = who.player_id() {
            self.g1817_player_mut(p).cash += delta;
        } else if let Some(c) = who.corp_sym() {
            let ci = self.g1817_ci(c);
            self.corporations[ci].cash += delta;
        } else {
            // the bank (BANK_CASH = :unlimited; the share pool spends the bank's)
            self.bank.cash += delta;
        }
    }

    /// Ruby `from.spend(amount, to)` (`check_cash` is the caller's).
    pub(crate) fn g1817_spend(&mut self, from: &EntityId, amount: i32, to: &EntityId) {
        self.g1817_add_cash(from, -amount);
        self.g1817_add_cash(to, amount);
    }

    // -- the market ------------------------------------------------------------

    /// The corporation's market cell (Ruby `share_price`), None before its start.
    pub(crate) fn g1817_at(&self, corp: &str) -> Option<(usize, usize)> {
        self.g17().corps.get(corp)?.price
    }

    pub(crate) fn g1817_cell(&self, corp: &str) -> Option<&super::market::Cell> {
        let at = self.g1817_at(corp)?;
        self.g17().market.cell(at)
    }

    /// Ruby `stock_market.move(corporation, to, force:)`.
    pub(crate) fn g1817_move_to(&mut self, corp: &str, to: (usize, usize), force: bool) {
        let from = self.g1817_at(corp);
        let st = self.g17m();
        let now = st.market.move_corp(corp, from, to, force);
        if let Some(c) = st.corps.get_mut(corp) {
            c.price = now;
        }
    }

    /// `move_left` (OneDimensionalMovement; `move_down` is the same).
    pub(crate) fn g1817_move_left(&mut self, corp: &str) {
        if let Some(at) = self.g1817_at(corp) {
            let to = self.g17().market.left(at);
            self.g1817_move_to(corp, to, false);
        }
    }

    /// `move_right` (`move_up` is the same).
    pub(crate) fn g1817_move_right(&mut self, corp: &str) {
        if let Some(at) = self.g1817_at(corp) {
            let to = self.g17().market.right(at);
            self.g1817_move_to(corp, to, false);
        }
    }

    /// `share_price.acquisition? || share_price.liquidation?`.
    pub(crate) fn g1817_in_zone(&self, corp: &str) -> bool {
        self.g1817_cell(corp).map_or(false, |c| c.acquisition() || c.liquidation())
    }

    // -- certificates ------------------------------------------------------------

    /// `owner.shares_of(corp)`: the indices, in the owner's list order.
    pub(crate) fn g1817_shares_of(&self, owner: &EntityId, corp: &str) -> Vec<u32> {
        let sp = &self.g17().shares;
        sp.shares_of(owner, corp).into_iter().map(|i| sp.all[i].index).collect()
    }

    pub(crate) fn g1817_share(&self, corp: &str, index: u32) -> Option<&Share> {
        let sp = &self.g17().shares;
        sp.find(corp, index).map(|i| &sp.all[i])
    }

    /// `owner.percent_of(corp)` (shorts negative).
    pub(crate) fn g1817_percent_of(&self, owner: &EntityId, corp: &str) -> i32 {
        self.g17().shares.percent_of(owner, corp)
    }

    /// `owner.num_shares_of(corp)` (ceil of percent / share percent).
    pub(crate) fn g1817_num_shares_of(&self, owner: &EntityId, corp: &str) -> i32 {
        let sp = self.g17().shares.share_percent(corp);
        if sp == 0 {
            return 0;
        }
        (self.g1817_percent_of(owner, corp) as f64 / sp as f64).ceil() as i32
    }

    /// `Corporation#owner` (the president), none before its start.
    pub(crate) fn g1817_corp_owner(&self, corp: &str) -> EntityId {
        self.g17().corps.get(corp).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none)
    }

    /// Ruby `ShareBundle#price` (`price_per_share * num_shares(ceil: false)`,
    /// ceiled): the market price for every certificate (the corporations are
    /// `always_market_price`; `price_multiplier` is 1).
    pub(crate) fn g1817_bundle_price(&self, corp: &str, percent: i32) -> i32 {
        let price = self.g1817_price(corp).unwrap_or(0);
        let sp = self.g17().shares.share_percent(corp);
        if sp == 0 {
            return 0;
        }
        (price as f64 * (percent as f64 / sp as f64)).ceil() as i32
    }

    pub(crate) fn g1817_bundle_owner(&self, b: &Bundle) -> EntityId {
        b.shares.first().and_then(|&i| self.g1817_share(&b.corp, i)).map_or_else(EntityId::none, |s| s.owner.clone())
    }

    fn g1817_bundle_presidents_share(&self, b: &Bundle) -> Option<u32> {
        b.shares.iter().copied().find(|&i| self.g1817_share(&b.corp, i).map_or(false, |s| s.president))
    }

    fn g1817_bundle_sum(&self, b: &Bundle) -> i32 {
        b.shares.iter().filter_map(|&i| self.g1817_share(&b.corp, i)).map(|s| s.percent).sum()
    }

    /// `ShareBundle#buyable`.
    pub(crate) fn g1817_bundle_buyable(&self, b: &Bundle) -> bool {
        b.shares.iter().all(|&i| self.g1817_share(&b.corp, i).map_or(false, |s| s.buyable))
    }

    /// The bundle an action names (its share ids and percent; Ruby
    /// `ShareBundle.new(shares, percent)` — every share must exist and have
    /// one owner).
    pub(crate) fn g1817_action_bundle(
        &self,
        corp: &str,
        indices: &[usize],
        percent: Option<i32>,
    ) -> Result<Bundle, crate::actions::GameError> {
        if indices.is_empty() {
            return super::err("A share bundle must contain at least one share");
        }
        let mut owner: Option<EntityId> = None;
        let mut shares = Vec::new();
        for &i in indices {
            let Some(s) = self.g1817_share(corp, i as u32) else {
                return super::err(format!("1817: no share {corp}_{i}"));
            };
            if owner.as_ref().map_or(false, |o| o != &s.owner) {
                return super::err("All shares must be owned by the same owner");
            }
            owner = Some(s.owner.clone());
            shares.push(i as u32);
        }
        let mut b = Bundle { corp: corp.to_string(), shares, percent: 0 };
        b.percent = percent.unwrap_or_else(|| self.g1817_bundle_sum(&b));
        Ok(b)
    }

    /// `Game::Base#num_certs`: certificates that count for the limit
    /// (shorts do not; privates do not, CERT_LIMIT_INCLUDES_PRIVATES false).
    pub(crate) fn g1817_num_certs(&self, pid: u32) -> i32 {
        let me = EntityId::player(pid);
        self.g17().shares.all.iter().filter(|s| s.owner == me && s.counts_for_limit).count() as i32
    }

    /// `@game.cert_limit`.
    pub(crate) fn g1817_cert_limit(&self) -> i32 {
        self.cert_limit as i32
    }

    /// The player's open companies (Ruby `player.companies`).
    pub(crate) fn g1817_companies_of(&self, owner: &EntityId) -> Vec<String> {
        self.companies.iter().filter(|c| !c.closed && &c.owner == owner).map(|c| c.sym.clone()).collect()
    }

    /// G1817#bidding_power: cash + the face value of the player's companies.
    pub(crate) fn g1817_bidding_power(&self, pid: u32) -> i32 {
        let me = EntityId::player(pid);
        self.g1817_player_cash(pid)
            + self.companies.iter().filter(|c| !c.closed && c.owner == me).map(|c| c.value).sum::<i32>()
    }

    /// `Corporation#holding_ok?(holder, extra)` (no share price type in 1817
    /// lifts the cap).
    pub(crate) fn g1817_holding_ok(&self, holder: &EntityId, corp: &str, extra: i32) -> bool {
        if holder == &EntityId::corporation(corp) {
            return true;
        }
        let max = self.g17().corps.get(corp).map_or(100, |c| c.max_ownership_percent);
        self.g1817_percent_of(holder, corp) + extra <= max
    }

    /// G1817#bundles_for_corporation: the holder's POSITIVE shares, Ruby's
    /// `all_bundles_for_corporation` (sorted non-president first by percent,
    /// cumulative, plus the president's partial bundles, by percent).
    pub(crate) fn g1817_bundles_for_corporation(&self, holder: &EntityId, corp: &str) -> Vec<Bundle> {
        if !self.g17().corps.get(corp).map_or(false, |c| c.ipoed) {
            return Vec::new();
        }
        let mut shares: Vec<(bool, i32, usize, u32)> = Vec::new();
        for (pos, i) in self.g1817_shares_of(holder, corp).into_iter().enumerate() {
            let s = self.g1817_share(corp, i).expect("share");
            if s.percent > 0 {
                shares.push((s.president, s.percent, pos, i));
            }
        }
        if shares.is_empty() {
            return Vec::new();
        }
        // sort_by { [president ? 1 : 0, percent] } (Ruby's sort_by is not
        // stable; equal keys keep list order here — the bundles' percents,
        // which is what every caller compares, are the same either way)
        shares.sort_by_key(|&(p, pct, pos, _)| (p as u8, pct, pos));
        let mut out: Vec<Bundle> = Vec::new();
        let mut acc: Vec<u32> = Vec::new();
        let mut percent = 0;
        for &(_, pct, _, i) in &shares {
            acc.push(i);
            percent += pct;
            out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent });
        }
        if shares.last().map_or(false, |s| s.0) {
            // partial_bundles_for_presidents_share
            let normal = self.g17().shares.share_percent(corp);
            let difference = self.g17().shares.presidents_percent(corp) - normal;
            if normal > 0 {
                for n in 1..=(difference / normal) {
                    out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent: percent - normal * n });
                }
            }
        }
        // sort_by(&:percent)
        out.sort_by_key(|b| b.percent);
        out
    }

    /// `ShareBundle#can_dump?(entity)`: no president's certificate, or
    /// another holder (players and other corporations) holds at least its
    /// percent.
    pub(crate) fn g1817_can_dump(&self, entity: &EntityId, b: &Bundle) -> bool {
        let Some(pi) = self.g1817_bundle_presidents_share(b) else { return true };
        let pres_pct = self.g1817_share(&b.corp, pi).map_or(0, |s| s.percent);
        let me = EntityId::corporation(&b.corp);
        let best = self
            .g17()
            .shares
            .holders
            .get(&b.corp)
            .map(|h| {
                h.iter()
                    .filter(|(o, _)| o != entity && (o.is_player() || (o.is_corporation() && o != &me)))
                    .map(|(_, p)| *p)
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        best >= pres_pct
    }

    /// SharePool#distance: seats from `a` to `b` in the non-bankrupt players'
    /// order (0 when either is missing).
    fn g1817_distance(&self, a: Option<u32>, b: u32) -> i64 {
        let Some(a) = a else { return 0 };
        let live: Vec<u32> = self.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
        let (Some(ai), Some(bi)) = (live.iter().position(|&p| p == a), live.iter().position(|&p| p == b)) else {
            return 0;
        };
        let (ai, bi, n) = (ai as i64, bi as i64, live.len() as i64);
        if ai < bi {
            bi - ai
        } else {
            bi - (ai - n)
        }
    }

    /// SharePool#move_share (the owner's lists; `share_holders` untouched).
    fn g1817_move_share(&mut self, corp: &str, index: u32, to: &EntityId) {
        let sp = &mut self.g17m().shares;
        if let Some(i) = sp.find(corp, index) {
            sp.move_share(i, to);
        }
    }

    /// SharePool#transfer_shares (no swap, no escrow).
    pub(crate) fn g1817_transfer_shares(
        &mut self,
        b: &Bundle,
        to: &EntityId,
        money: Option<(EntityId, EntityId, i32)>,
        allow_president_change: bool,
        corporate_transfer: bool,
    ) {
        let corp = b.corp.clone();
        let owner = self.g1817_bundle_owner(b);
        let previous_president = self.g1817_corp_owner(&corp);
        {
            let sp = &mut self.g17m().shares;
            sp.holders_add(&corp, &owner, -b.percent);
            sp.holders_add(&corp, to, b.percent);
        }
        if let Some((spender, receiver, price)) = money {
            if price > 0 {
                self.g1817_spend(&spender, price, &receiver);
            }
        }
        for &i in &b.shares {
            self.g1817_move_share(&corp, i, to);
        }
        if !allow_president_change {
            return;
        }
        let holders = self.g17().shares.player_share_holders(&corp);
        let max = holders.iter().map(|x| x.1).max().unwrap_or(0);
        let majority: Vec<u32> = holders.iter().filter(|x| x.1 == max).map(|x| x.0).collect();
        let prev_pid = previous_president.player_id();
        if majority.iter().any(|&p| Some(p) == prev_pid) && prev_pid.is_some() {
            return;
        }
        let pres_owner = self.g17().shares.presidents_share(&corp).map(|s| s.owner.clone());
        let mut president: Option<u32> = None;
        if previous_president.is_none() {
            president = majority.iter().copied().find(|&p| Some(EntityId::player(p)) == pres_owner);
        }
        if president.is_none() {
            let pres_pct = self.g17().shares.presidents_percent(&corp);
            president = majority
                .iter()
                .copied()
                .filter(|&p| self.g1817_percent_of(&EntityId::player(p), &corp) >= pres_pct)
                .min_by_key(|&p| if previous_president.is_market() { 0 } else { self.g1817_distance(prev_pid, p) });
        }
        let Some(president) = president else { return };
        let president_e = EntityId::player(president);
        if let Some(c) = self.g17m().corps.get_mut(&corp) {
            c.owner = president_e.clone();
        }
        let bundle_pres = self.g1817_bundle_presidents_share(b);
        let partial = b.percent != self.g1817_bundle_sum(b);
        if to == &president_e && previous_president == owner && bundle_pres.is_some() && !partial {
            return;
        }
        let mut prev = previous_president.clone();
        let corp_e = EntityId::corporation(&corp);
        if owner == corp_e && bundle_pres.is_none() && prev.is_none() {
            prev = corp_e.clone();
        }
        if owner == president_e || prev.is_none() {
            return;
        }
        let pres_share = bundle_pres.or_else(|| {
            self.g1817_shares_of(&prev, &corp)
                .into_iter()
                .find(|&i| self.g1817_share(&corp, i).map_or(false, |s| s.president))
        });
        let Some(pres_share) = pres_share else { return };
        let pool = EntityId::market();
        let (transfer_to, swap_to) = if ((owner.is_player() && to.is_player()) || corporate_transfer) && bundle_pres.is_some() {
            (to.clone(), to.clone())
        } else {
            let pres_pct = self.g1817_share(&corp, pres_share).map_or(0, |s| s.percent);
            let swap_to = if self.g1817_percent_of(&prev, &corp) >= pres_pct { prev.clone() } else { pool.clone() };
            (pool, swap_to)
        };
        self.g1817_change_president(&corp, pres_share, &swap_to, &president_e);
        if partial {
            // handle_partial(bundle, transfer_to, owner)
            let difference = self.g1817_bundle_sum(b) - b.percent;
            let sp = self.g17().shares.share_percent(&corp);
            for _ in 0..(if sp > 0 { difference / sp } else { 0 }) {
                if let Some(&first) = self.g1817_shares_of(&transfer_to, &corp).first() {
                    self.g1817_move_share(&corp, first, &owner);
                }
            }
        }
    }

    /// SharePool#change_president: the new president's first shares (as
    /// many as the president's certificate is worth) go to `swap_to`, the
    /// president's certificate to the new president.
    pub(crate) fn g1817_change_president(&mut self, corp: &str, pres_share: u32, swap_to: &EntityId, president: &EntityId) {
        let pct = self.g1817_share(corp, pres_share).map_or(0, |s| s.percent);
        let sp = self.g17().shares.share_percent(corp);
        let n = if sp > 0 { (pct / sp) as usize } else { 0 };
        let take: Vec<u32> = self.g1817_shares_of(president, corp).into_iter().take(n).collect();
        for i in take {
            self.g1817_move_share(corp, i, swap_to);
        }
        self.g1817_move_share(corp, pres_share, president);
    }

    /// `Corporation#floated?` (memoized once true): the treasury holds at
    /// most 100 − float percent (20). Returns whether it floated just now.
    pub(crate) fn g1817_update_floated(&mut self, corp: &str) -> bool {
        let ci = self.g1817_ci(corp);
        if self.corporations[ci].floated {
            return false;
        }
        let me = EntityId::corporation(corp);
        if self.g1817_percent_of(&me, corp) <= 100 - 20 {
            self.corporations[ci].floated = true;
            return true;
        }
        false
    }

    /// SharePool#buy_shares (no exchange, swap, borrowing or discount): the
    /// buyer pays the market price to the treasury (incremental
    /// capitalization) or to the bank (a share from the pool); the
    /// corporation floats when its treasury falls to 80%.
    pub(crate) fn g1817_pool_buy_shares(&mut self, buyer: &EntityId, b: &Bundle) -> Result<(), crate::actions::GameError> {
        let owner = self.g1817_bundle_owner(b);
        if owner.is_player() {
            return super::err("Cannot buy share from player");
        }
        let corp = b.corp.clone();
        if self.g1817_bundle_presidents_share(b).is_some() || self.g1817_corp_owner(&corp).is_player() {
            if let Some(c) = self.g17m().corps.get_mut(&corp) {
                c.ipoed = true;
            }
        }
        let price = self.g1817_bundle_price(&corp, b.percent);
        let receiver = if owner.is_corporation() { owner.clone() } else { EntityId::bank() };
        let spender = if buyer.is_market() { EntityId::bank() } else { buyer.clone() };
        let money = if price == 0 { None } else { Some((spender, receiver, price)) };
        self.g1817_transfer_shares(b, buyer, money, true, false);
        // float_corporation (incremental: no cash; STOCK_MARKET_TOKEN_TIMING
        // :par put the corporation on the market at par)
        self.g1817_update_floated(&corp);
        Ok(())
    }

    /// SharePool#sell_shares: the bank pays the seller; the shares go to the
    /// pool (SOLD_SHARES_DESTINATION :bank).
    pub(crate) fn g1817_pool_sell_shares(&mut self, b: &Bundle, allow_president_change: bool) {
        let seller = self.g1817_bundle_owner(b);
        let price = self.g1817_bundle_price(&b.corp, b.percent);
        self.g1817_transfer_shares(b, &EntityId::market(), Some((EntityId::bank(), seller, price)), allow_president_change, false);
    }

    /// G1817#sell_shares_and_change_price: SELL_MOVEMENT :none, then the
    /// market closes the shorts it can.
    pub(crate) fn g1817_sell_shares_and_change_price(&mut self, b: &Bundle, allow_president_change: bool) {
        self.g1817_pool_sell_shares(b, allow_president_change);
        self.g1817_close_market_shorts();
    }

    // -- tokens ------------------------------------------------------------------

    /// G1817#tokens_needed: the size's tokens (2 → 1, 5 → 2, 10 → 4) less
    /// those held, +1 with the Train Station.
    pub(crate) fn g1817_tokens_needed(&self, corp: &str) -> i32 {
        let fam = self.fam17();
        let total = self.g17().shares.total_shares(corp) as u32;
        let mut n = fam.tokens_for_size(total) as i32 - self.corporations[self.g1817_ci(corp)].tokens.len() as i32;
        let ts = EntityId::corporation(corp);
        if self.companies.iter().any(|c| !c.closed && c.owner == ts && c.sym == fam.train_station_private) {
            n += 1;
        }
        n
    }

    /// `entity.tokens << Engine::Token.new(entity)` × n.
    pub(crate) fn g1817_add_tokens(&mut self, corp: &str, n: i32) {
        let ci = self.g1817_ci(corp);
        for _ in 0..n.max(0) {
            self.corporations[ci].tokens.push(crate::entities::Token::new(corp.to_string(), 0));
        }
    }

    /// BuySellParShares#try_buy_tokens: an unoperated corporation buys the
    /// tokens its size needs at $50, if it can afford them all.
    pub(crate) fn g1817_try_buy_tokens(&mut self, corp: &str) {
        if self.g17().corps.get(corp).map_or(false, |c| c.operated) {
            return;
        }
        let tokens = self.g1817_tokens_needed(corp);
        if tokens <= 0 {
            return;
        }
        let cost = tokens * TOKEN_COST;
        if cost > self.corporations[self.g1817_ci(corp)].cash {
            return;
        }
        self.g1817_spend(&EntityId::corporation(corp), cost, &EntityId::bank());
        self.g1817_add_tokens(corp, tokens);
    }

    // -- sizes ---------------------------------------------------------------------

    /// G1817#size_corporation: a 2-share corporation becomes 5 shares (the
    /// president's certificate 40% plus 3 × 20%) or 10 (20% plus 8 × 10%),
    /// in place; the new certificates are the treasury's.
    pub(crate) fn g1817_size_corporation(&mut self, corp: &str, size: u32) -> Result<(), crate::actions::GameError> {
        if self.g17().shares.total_shares(corp) != 2 {
            return super::err("Can only convert 2 share corporation");
        }
        let (pres, pct, n) = match size {
            5 => (40, 20, 3),
            10 => (20, 10, 8),
            _ => return Ok(()),
        };
        let sp = &mut self.g17m().shares;
        let original = sp.of_corp(corp);
        sp.all[original[0]].percent = pres;
        // share_holders.clear; original_shares.each { += percent }
        sp.holders.insert(corp.to_string(), Vec::new());
        for &i in &original {
            let (o, p) = (sp.all[i].owner.clone(), sp.all[i].percent);
            sp.holders_add(corp, &o, p);
        }
        if let Some(c) = self.g17m().corps.get_mut(corp) {
            c.max_ownership_percent = 60;
        }
        for k in 0..n {
            self.g1817_add_new_share(corp, k + 1, pct, EntityId::corporation(corp), true);
        }
        Ok(())
    }

    /// G1817#convert: 2 → 5 shares (as sizing), or 5 → 10 (every
    /// certificate 10%, shorts −10%, the president's 20%, plus 5 × 10%
    /// numbered 4..8); returns the new certificates' indices.
    pub(crate) fn g1817_convert(&mut self, corp: &str) -> Result<Vec<u32>, crate::actions::GameError> {
        let total = self.g17().shares.total_shares(corp);
        let sp = &mut self.g17m().shares;
        let shares = sp.of_corp(corp);
        let (pct, first_index, n) = match total {
            2 => {
                sp.all[shares[0]].percent = 40;
                (20, 1, 3)
            }
            5 => {
                for &i in &shares {
                    sp.all[i].percent = if sp.all[i].percent > 0 { 10 } else { -10 };
                }
                sp.all[shares[0]].percent = 20;
                (10, 4, 5)
            }
            _ => return super::err("Cannot convert 10 share corporation"),
        };
        sp.holders.insert(corp.to_string(), Vec::new());
        for &i in &shares {
            let (o, p) = (sp.all[i].owner.clone(), sp.all[i].percent);
            sp.holders_add(corp, &o, p);
        }
        if let Some(c) = self.g17m().corps.get_mut(corp) {
            c.max_ownership_percent = 60;
        }
        let mut out = Vec::new();
        for k in 0..n {
            let idx = first_index + k;
            self.g1817_add_new_share(corp, idx, pct, EntityId::corporation(corp), true);
            out.push(idx);
        }
        Ok(out)
    }

    /// G1817#add_new_share (a long share; `buyable` and `counts_for_limit`
    /// both false for a short).
    pub(crate) fn g1817_add_new_share(&mut self, corp: &str, index: u32, percent: i32, owner: EntityId, long: bool) {
        self.g17m().shares.add_new_share(Share {
            corp: corp.to_string(),
            index,
            percent,
            president: false,
            owner,
            buyable: long,
            counts_for_limit: long,
            seq: 0,
        });
    }

    // -- shorts ----------------------------------------------------------------------

    /// G1817#shorts: the corporation's negative certificates (`@_shares` order).
    pub(crate) fn g1817_shorts(&self, corp: &str) -> Vec<u32> {
        let sp = &self.g17().shares;
        sp.of_corp(corp).into_iter().filter(|&i| sp.all[i].percent < 0).map(|i| sp.all[i].index).collect()
    }

    /// G1817#entity_shorts: the owner's negative certificates (its list order).
    pub(crate) fn g1817_entity_shorts(&self, owner: &EntityId, corp: &str) -> Vec<u32> {
        self.g1817_shares_of(owner, corp)
            .into_iter()
            .filter(|&i| self.g1817_share(corp, i).map_or(false, |s| s.percent < 0))
            .collect()
    }

    /// G1817#short: a new share in the pool (index `max(top, 9) + 1`) and
    /// its negative twin for the player (index + 2); the bank pays the
    /// player the market price.
    pub(crate) fn g1817_short(&mut self, pid: u32, corp: &str) {
        let price = self.g1817_price(corp).unwrap_or(0);
        let percent = self.g17().shares.share_percent(corp);
        let highest = self.g17().shares.max_index(corp).unwrap_or(0).max(9);
        let player = EntityId::player(pid);
        self.g1817_spend(&EntityId::bank(), price, &player);
        self.g1817_add_new_share(corp, highest + 2, -percent, player, false);
        self.g1817_add_new_share(corp, highest + 1, percent, EntityId::market(), true);
    }

    /// G1817#unshort: the owner's share `index` (bought to cancel a short)
    /// and the owner's first short of the same size leave the game.
    pub(crate) fn g1817_unshort(&mut self, owner: &EntityId, corp: &str, index: u32) {
        let Some(pct) = self.g1817_share(corp, index).map(|s| s.percent) else { return };
        let list = self.g1817_shares_of(owner, corp);
        {
            let sp = &mut self.g17m().shares;
            if let Some(i) = sp.find(corp, index) {
                sp.remove_share(i);
            }
        }
        let short = list.into_iter().filter(|&i| i != index).find(|&i| self.g1817_share(corp, i).map_or(false, |s| s.percent == -pct));
        if let Some(si) = short {
            let sp = &mut self.g17m().shares;
            if let Some(i) = sp.find(corp, si) {
                sp.remove_share(i);
            }
        }
    }

    /// G1817#close_market_shorts: the pool cancels its shorts (a bankrupt
    /// player's) against its own long non-president shares.
    pub(crate) fn g1817_close_market_shorts(&mut self) {
        let pool = EntityId::market();
        let corps: Vec<String> = self.corporations.iter().map(|c| c.sym.clone()).collect();
        for corp in corps {
            loop {
                if self.g1817_entity_shorts(&pool, &corp).is_empty() {
                    break;
                }
                let long = self.g1817_shares_of(&pool, &corp).into_iter().find(|&i| {
                    self.g1817_share(&corp, i).map_or(false, |s| s.percent > 0 && !s.president)
                });
                let Some(i) = long else { break };
                self.g1817_unshort(&pool, &corp, i);
            }
        }
    }

    /// G1817#close_bank_shorts (each stock round's start): the pool buys
    /// treasury shares (the bank pays the corporation) to cancel its shorts.
    pub(crate) fn g1817_close_bank_shorts(&mut self) {
        let pool = EntityId::market();
        let corps: Vec<String> = self.corporations.iter().map(|c| c.sym.clone()).collect();
        for corp in corps {
            if self.g1817_cell(&corp).is_none() || self.g1817_in_zone(&corp) {
                continue;
            }
            let me = EntityId::corporation(&corp);
            loop {
                if self.g1817_entity_shorts(&pool, &corp).is_empty() {
                    break;
                }
                let Some(&first) = self.g1817_shares_of(&me, &corp).first() else { break };
                let pct = self.g1817_share(&corp, first).map_or(0, |s| s.percent);
                let b = Bundle { corp: corp.clone(), shares: vec![first], percent: pct };
                let _ = self.g1817_pool_buy_shares(&pool, &b);
                self.g1817_unshort(&pool, &corp, first);
            }
        }
    }

    // -- loans -----------------------------------------------------------------------

    /// G1817#maximum_loans: as many as the corporation has shares.
    pub(crate) fn g1817_maximum_loans(&self, corp: &str) -> usize {
        self.g17().shares.total_shares(corp).max(0) as usize
    }

    /// G1817#can_take_loan?.
    pub(crate) fn g1817_can_take_loan(&self, corp: &str) -> bool {
        let n = self.g17().corps.get(corp).map_or(0, |c| c.loans.len());
        n < self.g1817_maximum_loans(corp) && !self.g17().loans.is_empty()
    }

    /// G1817#take_loan: the bank's last loan; the bank pays $100; the price
    /// moves left.
    pub(crate) fn g1817_take_loan(&mut self, corp: &str) -> Result<(), crate::actions::GameError> {
        if !self.g1817_can_take_loan(corp) {
            return super::err(format!("Cannot take more than {} loans", self.g1817_maximum_loans(corp)));
        }
        let loan = self.g17m().loans.pop().expect("a loan");
        let value = self.fam17().loan_value;
        self.g1817_spend(&EntityId::bank(), value, &EntityId::corporation(corp));
        self.g1817_move_left(corp);
        if let Some(c) = self.g17m().corps.get_mut(corp) {
            c.loans.push(loan);
        }
        self.loans_remaining = self.g17().loans.len() as u32;
        Ok(())
    }

    /// G1817#payoff_loan: the corporation's last loan back to the bank; the
    /// price moves right unless `adjust_share_price` is false.
    pub(crate) fn g1817_payoff_loan(&mut self, corp: &str, adjust_share_price: bool) -> Result<(), crate::actions::GameError> {
        let Some(loan) = self.g17m().corps.get_mut(corp).and_then(|c| c.loans.pop()) else {
            return super::err(format!("{corp} does not have any loans"));
        };
        let value = self.fam17().loan_value;
        self.g1817_spend(&EntityId::corporation(corp), value, &EntityId::bank());
        self.g17m().loans.push(loan);
        self.loans_remaining = self.g17().loans.len() as u32;
        if adjust_share_price {
            self.g1817_move_right(corp);
        }
        Ok(())
    }

    /// G1817#liquidate!: unless the pool presides, the price is forced to the
    /// liquidation cell and the president remembered.
    pub(crate) fn g1817_liquidate(&mut self, corp: &str) {
        let owner = self.g1817_corp_owner(corp);
        if owner.is_market() {
            return;
        }
        self.g17m().owner_when_liquidated.insert(corp.to_string(), owner);
        self.g1817_move_to(corp, (0, 0), true);
    }
}
