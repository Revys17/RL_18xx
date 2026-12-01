//! `G1846::Game`'s share and market operations, and the shared Ruby they run
//! on (`SharePool#buy_shares` / `sell_shares` / `transfer_shares` /
//! `change_president`, `ShareBundle`, `Game::Base#bundles_for_corporation`,
//! `#num_certs`, `#sell_shares_and_change_price`, `#close_corporation`,
//! `Corporation#holding_ok?` / `#floated?`), over the family's own share
//! pool (docs/RUST_PORT_1817_1871_1846.md §8.2 mechanisms 3 and 4; adapted
//! from `g1817::corp`, without 1817's shorts, sizes and loans).
//!
//! What Ruby keeps apart, this keeps apart too: `Corporation#share_holders`
//! (`SharePool::holders`) moves by a BUNDLE's percent when a bundle is
//! transferred (`transfer_shares`) and is NOT touched when `move_share`
//! moves a certificate inside a presidency swap — so the hash can drift from
//! the certificates exactly as Ruby's does. 1846 reaches that drift through
//! its receivership override (R17: a receivership company's president's
//! certificate bought from the pool as a 10% bundle, `stock.rs`), and every
//! later read (presidency, `sold_out?`, the pool's share count) reads the
//! hash as Ruby does. `Corporation#owner` (the president; the share pool in
//! receivership) is `CorpSt::owner`, set where Ruby sets it.

use crate::actions::GameError;
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::err;
use super::shares::Share;

/// A Ruby `ShareBundle`: certificates of one corporation, one owner, and the
/// bundle's percent (below the certificates' sum for a partial president's
/// certificate, or for 1846's receivership buy).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub corp: String,
    /// The certificates' indices (Ruby id `"<corp>_<index>"`).
    pub shares: Vec<u32>,
    pub percent: i32,
    /// Ruby `bundle.share_price` (an issue's or a redemption's price per
    /// share; None: the market price).
    pub share_price: Option<i32>,
}

impl BaseGame {
    // -- cash ------------------------------------------------------------------

    fn g1846_add_cash(&mut self, who: &EntityId, delta: i32) {
        if let Some(p) = who.player_id() {
            self.g1846_player_mut(p).cash += delta;
        } else if let Some(c) = who.corp_sym() {
            let ci = self.g1846_ci(c);
            self.corporations[ci].cash += delta;
        } else {
            self.bank.cash += delta;
        }
    }

    fn g1846_cash_of(&self, who: &EntityId) -> i32 {
        if let Some(p) = who.player_id() {
            self.g1846_player_cash(p)
        } else if let Some(c) = who.corp_sym() {
            self.corporations[self.g1846_ci(c)].cash
        } else {
            self.bank.cash
        }
    }

    /// Ruby `from.spend(amount, to)` with `check_cash`: a player or a
    /// corporation that cannot pay raises ("... cannot spend ..."); the bank
    /// pays anyway and breaks (`Bank#check_cash`).
    pub(crate) fn g1846_spend(&mut self, from: &EntityId, amount: i32, to: &EntityId) -> Result<(), GameError> {
        let is_bank = !from.is_player() && from.corp_sym().is_none();
        if self.g1846_cash_of(from) - amount < 0 {
            if is_bank {
                self.bank_broken = true;
            } else {
                return err(format!("{} has {} and cannot spend {}", from.0, self.g1846_cash_of(from), amount));
            }
        }
        self.g1846_add_cash(from, -amount);
        self.g1846_add_cash(to, amount);
        Ok(())
    }

    // -- the market ------------------------------------------------------------

    /// The corporation's market cell (Ruby `share_price`), None before its par.
    pub(crate) fn g1846_at(&self, corp: &str) -> Option<(usize, usize)> {
        self.g46().corps.get(corp)?.price
    }

    pub(crate) fn g1846_cell(&self, corp: &str) -> Option<&super::market::Cell> {
        let at = self.g1846_at(corp)?;
        self.g46().market.cell(at)
    }

    /// Ruby `stock_market.move(corporation, to)`.
    pub(crate) fn g1846_move_to(&mut self, corp: &str, to: (usize, usize)) {
        let from = self.g1846_at(corp);
        let st = self.g46m();
        let now = st.market.move_corp(corp, from, to, false);
        if let Some(c) = st.corps.get_mut(corp) {
            c.price = now;
        }
    }

    /// `move_left` (OneDimensionalMovement; `move_down` is the same).
    pub(crate) fn g1846_move_left(&mut self, corp: &str) {
        if let Some(at) = self.g1846_at(corp) {
            let to = self.g46().market.left(at);
            self.g1846_move_to(corp, to);
        }
    }

    /// `move_right` (`move_up` is the same).
    pub(crate) fn g1846_move_right(&mut self, corp: &str) {
        if let Some(at) = self.g1846_at(corp) {
            let to = self.g46().market.right(at);
            self.g1846_move_to(corp, to);
        }
    }

    // -- certificates ------------------------------------------------------------

    /// `owner.shares_of(corp)`: the indices, in the owner's list order.
    pub(crate) fn g1846_shares_of(&self, owner: &EntityId, corp: &str) -> Vec<u32> {
        let sp = &self.g46().shares;
        sp.shares_of(owner, corp).into_iter().map(|i| sp.all[i].index).collect()
    }

    pub(crate) fn g1846_share(&self, corp: &str, index: u32) -> Option<&Share> {
        let sp = &self.g46().shares;
        sp.find(corp, index).map(|i| &sp.all[i])
    }

    /// `owner.percent_of(corp)` (the certificates held).
    pub(crate) fn g1846_percent_of(&self, owner: &EntityId, corp: &str) -> i32 {
        self.g46().shares.percent_of(owner, corp)
    }

    /// `owner.num_shares_of(corp)` (ceil of percent / share percent).
    pub(crate) fn g1846_num_shares_of(&self, owner: &EntityId, corp: &str) -> i32 {
        let sp = self.g46().shares.share_percent(corp);
        if sp == 0 {
            return 0;
        }
        (self.g1846_percent_of(owner, corp) as f64 / sp as f64).ceil() as i32
    }

    /// `Corporation#owner` (the president; the share pool in receivership;
    /// none before its par).
    pub(crate) fn g1846_corp_owner(&self, corp: &str) -> EntityId {
        self.g46().corps.get(corp).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none)
    }

    /// `Corporation#receivership?` (`owner&.share_pool?`).
    pub(crate) fn g1846_receivership(&self, corp: &str) -> bool {
        self.g1846_corp_owner(corp).is_market()
    }

    /// Ruby `Share#price_per_share` for a 1846 corporation: the market price
    /// (`always_market_price`: the par price is the share price), else
    /// `min_price` (the lowest par price, $40) before the par.
    pub(crate) fn g1846_price_per_share(&self, corp: &str) -> i32 {
        match self.g1846_price(corp) {
            Some(p) => p,
            None => self.g1846_min_par_price(),
        }
    }

    /// `stock_market.par_prices.map(&:price).min` (Corporation#min_price).
    pub(crate) fn g1846_min_par_price(&self) -> i32 {
        let m = &self.g46().market;
        m.par_prices.iter().filter_map(|&at| m.cell(at).map(|c| c.price)).min().unwrap_or(0)
    }

    /// Ruby `ShareBundle#price` (`price_per_share * num_shares(ceil: false)`,
    /// ceiled).
    pub(crate) fn g1846_bundle_price(&self, corp: &str, percent: i32) -> i32 {
        let price = self.g1846_price_per_share(corp);
        let sp = self.g46().shares.share_percent(corp);
        if sp == 0 {
            return 0;
        }
        (price as f64 * (percent as f64 / sp as f64)).ceil() as i32
    }

    /// Ruby `ShareBundle#price` with the bundle's own `share_price`.
    pub(crate) fn g1846_bundle_price_b(&self, b: &Bundle) -> i32 {
        let Some(sp_price) = b.share_price else { return self.g1846_bundle_price(&b.corp, b.percent) };
        let sp = self.g46().shares.share_percent(&b.corp);
        if sp == 0 {
            return 0;
        }
        (sp_price as f64 * (b.percent as f64 / sp as f64)).ceil() as i32
    }

    pub(crate) fn g1846_bundle_owner(&self, b: &Bundle) -> EntityId {
        b.shares.first().and_then(|&i| self.g1846_share(&b.corp, i)).map_or_else(EntityId::none, |s| s.owner.clone())
    }

    pub(crate) fn g1846_bundle_presidents_share(&self, b: &Bundle) -> Option<u32> {
        b.shares.iter().copied().find(|&i| self.g1846_share(&b.corp, i).map_or(false, |s| s.president))
    }

    pub(crate) fn g1846_bundle_sum(&self, b: &Bundle) -> i32 {
        b.shares.iter().filter_map(|&i| self.g1846_share(&b.corp, i)).map(|s| s.percent).sum()
    }

    /// `ShareBundle#buyable`.
    pub(crate) fn g1846_bundle_buyable(&self, b: &Bundle) -> bool {
        b.shares.iter().all(|&i| self.g1846_share(&b.corp, i).map_or(false, |s| s.buyable))
    }

    /// The bundle an action names (its share ids and percent; Ruby
    /// `ShareBundle.new(shares, percent)` — every share must exist and have
    /// one owner).
    pub(crate) fn g1846_action_bundle(&self, corp: &str, indices: &[usize], percent: Option<i32>) -> Result<Bundle, GameError> {
        if indices.is_empty() {
            return err("A share bundle must contain at least one share");
        }
        let mut owner: Option<EntityId> = None;
        let mut shares = Vec::new();
        for &i in indices {
            let Some(s) = self.g1846_share(corp, i as u32) else {
                return err(format!("1846: no share {corp}_{i}"));
            };
            if owner.as_ref().map_or(false, |o| o != &s.owner) {
                return err("All shares must be owned by the same owner");
            }
            owner = Some(s.owner.clone());
            shares.push(i as u32);
        }
        let mut b = Bundle { corp: corp.to_string(), shares, percent: 0, share_price: None };
        b.percent = percent.unwrap_or_else(|| self.g1846_bundle_sum(&b));
        Ok(b)
    }

    /// `Game::Base#num_certs`: the player's certificates (every 1846 cell
    /// counts for the limit) plus their companies (CERT_LIMIT_INCLUDES_PRIVATES:
    /// the minors' companies MS and BIG4 too).
    pub(crate) fn g1846_num_certs(&self, pid: u32) -> i32 {
        let me = EntityId::player(pid);
        let certs = self.g46().shares.all.iter().filter(|s| s.owner == me && s.counts_for_limit).count() as i32;
        certs + self.g46().player_companies.get(&pid).map_or(0, |v| v.len() as i32)
    }

    /// `@game.cert_limit`.
    pub(crate) fn g1846_cert_limit(&self) -> i32 {
        self.cert_limit as i32
    }

    /// `Corporation#holding_ok?(holder, extra)` (no 1846 cell lifts the cap).
    pub(crate) fn g1846_holding_ok(&self, holder: &EntityId, corp: &str, extra: i32) -> bool {
        if holder == &EntityId::corporation(corp) {
            return true;
        }
        self.g1846_percent_of(holder, corp) + extra <= self.fam46().max_ownership_percent
    }

    /// Game::Base#bundles_for_corporation (`all_bundles_for_corporation`):
    /// the holder's certificates sorted non-president first by percent,
    /// cumulative, plus the president's partial bundles, by percent. None
    /// before the par (`corporation.ipoed`).
    pub(crate) fn g1846_bundles_for_corporation(&self, holder: &EntityId, corp: &str) -> Vec<Bundle> {
        if !self.g46().corps.get(corp).map_or(false, |c| c.ipoed) {
            return Vec::new();
        }
        let mut shares: Vec<(bool, i32, usize, u32)> = Vec::new();
        for (pos, i) in self.g1846_shares_of(holder, corp).into_iter().enumerate() {
            let s = self.g1846_share(corp, i).expect("share");
            shares.push((s.president, s.percent, pos, i));
        }
        if shares.is_empty() {
            return Vec::new();
        }
        // sort_by { [president ? 1 : 0, percent] } (MRI's sort_by is not
        // stable; every 1846 certificate but the president's is 10%, so equal
        // keys are interchangeable 10% shares: the list order is kept)
        shares.sort_by_key(|&(p, pct, pos, _)| (p as u8, pct, pos));
        let mut out: Vec<Bundle> = Vec::new();
        let mut acc: Vec<u32> = Vec::new();
        let mut percent = 0;
        for &(_, pct, _, i) in &shares {
            acc.push(i);
            percent += pct;
            out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent, share_price: None });
        }
        if shares.last().map_or(false, |s| s.0) {
            // partial_bundles_for_presidents_share
            let normal = self.g46().shares.share_percent(corp);
            let difference = self.g46().shares.presidents_percent(corp) - normal;
            if normal > 0 {
                for n in 1..=(difference / normal) {
                    out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent: percent - normal * n, share_price: None });
                }
            }
        }
        // sort_by(&:percent) (the partial bundle and the bundle before it
        // share a percent; Ruby's order between them is the cumulative
        // order, kept by the stable sort)
        out.sort_by_key(|b| b.percent);
        out
    }

    /// `ShareBundle#can_dump?(entity)`: no president's certificate, or
    /// another holder (players and other corporations, `share_holders`)
    /// holds at least its percent.
    pub(crate) fn g1846_can_dump(&self, entity: &EntityId, b: &Bundle) -> bool {
        let Some(pi) = self.g1846_bundle_presidents_share(b) else { return true };
        let pres_pct = self.g1846_share(&b.corp, pi).map_or(0, |s| s.percent);
        let me = EntityId::corporation(&b.corp);
        let best = self
            .g46()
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

    /// SharePool#distance: seats from `a` to `b` in `possible_presidents`
    /// (the non-bankrupt players; 0 when either is missing).
    pub(crate) fn g1846_distance(&self, a: Option<u32>, b: u32) -> i64 {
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

    /// Rules 7.13 NOTE, the receivership president's certificate bought as a "virtual 10%" (Caleb's decision,
    /// 2026-12-01, port risk R17): "if only the President certificate is in the Stock Market, a player holding a 10%
    /// share in that corporation may purchase a virtual 10% share, swapping certificates appropriately". The buyer
    /// pays one share's price to the bank, puts one of their 10% certificates into the Stock Market and takes the 20%
    /// President certificate: +10% net, the certificates and `share_holders` agree, and the buyer presides (7.13:
    /// "If, after buying a share, a player owns 20% ... that player becomes President"). Ruby moves the hash by 10%
    /// while the 20% certificate moves, then its presidency swap sends the buyer's first two certificates to the pool:
    /// with two or more shares held the buyer's hash is 10% above their certificates. (Who may buy is Ruby's
    /// `can_buy?` with the 10% bundle, checked by the caller.)
    pub(crate) fn g1846_virtual_10_buy(&mut self, pid: u32, b: &Bundle) -> Result<(), GameError> {
        let corp = b.corp.clone();
        let me = EntityId::player(pid);
        let market = EntityId::market();
        let give = self
            .g1846_shares_of(&me, &corp)
            .into_iter()
            .find(|&i| self.g1846_share(&corp, i).is_some_and(|s| !s.president && s.percent == 10))
            .ok_or_else(|| GameError::new(format!("{corp}: the virtual 10% needs a 10% share of the buyer's")))?;
        let price = self.g1846_bundle_price(&corp, 10);
        self.g1846_spend(&me, price, &EntityId::bank())?;
        {
            let sp = &mut self.g46m().shares;
            sp.holders_add(&corp, &me, -10);
            sp.holders_add(&corp, &market, 10);
        }
        self.g1846_move_share(&corp, give, &market);
        let mut whole = b.clone();
        whole.percent = self.g1846_bundle_sum(&whole);
        self.g1846_transfer_shares(&whole, &me, None, false)?;
        if let Some(c) = self.g46m().corps.get_mut(&corp) {
            c.owner = me;
        }
        Ok(())
    }

    /// SharePool#move_share (the owners' lists; `share_holders` untouched).
    fn g1846_move_share(&mut self, corp: &str, index: u32, to: &EntityId) {
        let sp = &mut self.g46m().shares;
        if let Some(i) = sp.find(corp, index) {
            sp.move_share(i, to);
        }
    }

    /// SharePool#transfer_shares (no swap, no escrow; PRESIDENT_SALES_TO_MARKET
    /// false, so the pool never presides through a sale, and a receivership
    /// company — the pool presiding after a bankruptcy — is left by the
    /// general presidency check with the pool as `previous_president`).
    pub(crate) fn g1846_transfer_shares(
        &mut self,
        b: &Bundle,
        to: &EntityId,
        money: Option<(EntityId, EntityId, i32)>,
        allow_president_change: bool,
    ) -> Result<(), GameError> {
        let corp = b.corp.clone();
        let owner = self.g1846_bundle_owner(b);
        // bundle.president: corporation.owner
        let previous_president = self.g1846_corp_owner(&corp);
        {
            let sp = &mut self.g46m().shares;
            sp.holders_add(&corp, &owner, -b.percent);
            sp.holders_add(&corp, to, b.percent);
        }
        if let Some((spender, receiver, price)) = money {
            if price > 0 {
                self.g1846_spend(&spender, price, &receiver)?;
            }
        }
        for &i in &b.shares {
            self.g1846_move_share(&corp, i, to);
        }
        if !allow_president_change {
            return Ok(());
        }
        // presidency_check_shares: player_share_holders (the hash)
        let holders = self.g46().shares.player_share_holders(&corp);
        let max = holders.iter().map(|x| x.1).max().unwrap_or(0);
        let majority: Vec<u32> = holders.iter().filter(|x| x.1 == max).map(|x| x.0).collect();
        let prev_pid = previous_president.player_id();
        if prev_pid.is_some() && majority.iter().any(|&p| Some(p) == prev_pid) {
            return Ok(());
        }
        let pres_owner = self.g46().shares.presidents_share(&corp).map(|s| s.owner.clone());
        let mut president: Option<u32> = None;
        if previous_president.is_none() {
            president = majority.iter().copied().find(|&p| Some(EntityId::player(p)) == pres_owner);
        }
        if president.is_none() {
            let pres_pct = self.g46().shares.presidents_percent(&corp);
            // (min_by: the first of the closest, `share_holders`' order; the
            // pool as previous president makes every distance 0)
            president = majority
                .iter()
                .copied()
                .filter(|&p| self.g1846_percent_of(&EntityId::player(p), &corp) >= pres_pct)
                .min_by_key(|&p| if previous_president.is_market() { 0 } else { self.g1846_distance(prev_pid, p) });
        }
        let Some(president) = president else { return Ok(()) };
        let president_e = EntityId::player(president);
        if let Some(c) = self.g46m().corps.get_mut(&corp) {
            c.owner = president_e.clone();
        }
        let bundle_pres = self.g1846_bundle_presidents_share(b);
        let partial = b.percent != self.g1846_bundle_sum(b);
        if to == &president_e && previous_president == owner && bundle_pres.is_some() && !partial {
            return Ok(());
        }
        let mut prev = previous_president.clone();
        let corp_e = EntityId::corporation(&corp);
        // can_swap_for_presidents_share_directly_from_corporation? (true)
        if owner == corp_e && bundle_pres.is_none() && prev.is_none() {
            prev = corp_e.clone();
        }
        if owner == president_e || prev.is_none() {
            return Ok(());
        }
        let pres_share = bundle_pres.or_else(|| {
            self.g1846_shares_of(&prev, &corp).into_iter().find(|&i| self.g1846_share(&corp, i).map_or(false, |s| s.president))
        });
        let Some(pres_share) = pres_share else { return Ok(()) };
        let pool = EntityId::market();
        let (transfer_to, swap_to) = if owner.is_player() && to.is_player() && bundle_pres.is_some() {
            (to.clone(), to.clone())
        } else {
            // SOLD_SHARES_DESTINATION :bank
            let pres_pct = self.g1846_share(&corp, pres_share).map_or(0, |s| s.percent);
            let swap_to = if self.g1846_percent_of(&prev, &corp) >= pres_pct { prev.clone() } else { pool.clone() };
            (pool, swap_to)
        };
        self.g1846_change_president(&corp, pres_share, &swap_to, &president_e);
        if partial {
            // handle_partial(bundle, transfer_to, owner)
            let difference = self.g1846_bundle_sum(b) - b.percent;
            let sp = self.g46().shares.share_percent(&corp);
            for _ in 0..(if sp > 0 { difference / sp } else { 0 }) {
                if let Some(&first) = self.g1846_shares_of(&transfer_to, &corp).first() {
                    self.g1846_move_share(&corp, first, &owner);
                }
            }
        }
        Ok(())
    }

    /// SharePool#change_president: the new president's first shares (as
    /// many as the president's certificate is worth, `shares_for_presidency_swap`
    /// = `take`) go to `swap_to`, the president's certificate to the new
    /// president.
    pub(crate) fn g1846_change_president(&mut self, corp: &str, pres_share: u32, swap_to: &EntityId, president: &EntityId) {
        let pct = self.g1846_share(corp, pres_share).map_or(0, |s| s.percent);
        let sp = self.g46().shares.share_percent(corp);
        let n = if sp > 0 { (pct / sp) as usize } else { 0 };
        let take: Vec<u32> = self.g1846_shares_of(president, corp).into_iter().take(n).collect();
        for i in take {
            self.g1846_move_share(corp, i, swap_to);
        }
        self.g1846_move_share(corp, pres_share, president);
    }

    /// `Corporation#floated?` (memoized once true): the treasury holds at
    /// most 100 − float percent (20). Returns whether it floated just now.
    pub(crate) fn g1846_update_floated(&mut self, corp: &str) -> bool {
        let ci = self.g1846_ci(corp);
        if self.corporations[ci].floated {
            return false;
        }
        let me = EntityId::corporation(corp);
        if self.g1846_percent_of(&me, corp) <= 100 - self.fam46().float_percent {
            self.corporations[ci].floated = true;
            return true;
        }
        false
    }

    /// SharePool#buy_shares (no exchange, swap, borrowing or discount): the
    /// buyer pays the bundle's price to the treasury (CAPITALIZATION
    /// :incremental: a corporation's own certificate pays the corporation)
    /// or to the bank (a share from the pool); the corporation floats when
    /// its treasury falls to 80% (float_corporation: STOCK_MARKET_TOKEN_TIMING
    /// :par and :incremental, so no move and no cash).
    pub(crate) fn g1846_pool_buy_shares(&mut self, buyer: &EntityId, b: &Bundle) -> Result<(), GameError> {
        let owner = self.g1846_bundle_owner(b);
        if owner.is_player() {
            return err("Cannot buy share from player");
        }
        let corp = b.corp.clone();
        if self.g1846_bundle_presidents_share(b).is_some() || self.g1846_corp_owner(&corp).is_player() {
            if let Some(c) = self.g46m().corps.get_mut(&corp) {
                c.ipoed = true;
            }
        }
        let price = self.g1846_bundle_price_b(b);
        let receiver = if owner.is_corporation() { owner.clone() } else { EntityId::bank() };
        let spender = if buyer.is_market() { EntityId::bank() } else { buyer.clone() };
        let money = if price == 0 { None } else { Some((spender, receiver, price)) };
        self.g1846_transfer_shares(b, buyer, money, true)?;
        self.g1846_update_floated(&corp);
        Ok(())
    }

    /// SharePool#sell_shares: the bank pays the seller the bundle's price;
    /// the shares go to the pool (SOLD_SHARES_DESTINATION :bank).
    pub(crate) fn g1846_pool_sell_shares(&mut self, b: &Bundle, allow_president_change: bool) -> Result<(), GameError> {
        let seller = self.g1846_bundle_owner(b);
        let price = self.g1846_bundle_price_b(b);
        self.g1846_transfer_shares(b, &EntityId::market(), Some((EntityId::bank(), seller, price)), allow_president_change)
    }

    /// Game::Base#sell_shares_and_change_price with SELL_MOVEMENT
    /// :left_block_pres: one step left for the sale, only when the seller
    /// was the president.
    pub(crate) fn g1846_sell_shares_and_change_price(&mut self, b: &Bundle) -> Result<(), GameError> {
        let corp = b.corp.clone();
        let was_president = self.g1846_corp_owner(&corp) == self.g1846_bundle_owner(b);
        self.g1846_pool_sell_shares(b, true)?;
        if was_president {
            self.g1846_move_left(&corp);
        }
        Ok(())
    }

    /// `Game::Base#sold_out?`: players hold 100% (the `share_holders` hash).
    pub(crate) fn g1846_sold_out(&self, corp: &str) -> bool {
        self.g46().shares.player_share_holders(corp).iter().map(|x| x.1).sum::<i32>() == 100
    }

    // -- closing ---------------------------------------------------------------

    /// Base#init_cert_limit over CERT_LIMIT (by player count — every player,
    /// CERT_LIMIT_CHANGE_ON_BANKRUPTCY false — then the corporations in play).
    pub(crate) fn g1846_init_cert_limit(&self) -> u8 {
        self.fam46().cert_limit(self.players.len() as u8, self.g46().corporations.len())
    }

    /// Game::Base#close_corporations_in_close_cell!: every corporation in
    /// play on the `0c` cell closes. Returns whether any closed.
    pub(crate) fn g1846_close_corporations_in_close_cell(&mut self) -> bool {
        if self.g46().closing {
            return false;
        }
        self.g46m().closing = true;
        let mut any = false;
        loop {
            let next = self.g46().corporations.iter().find(|c| self.g1846_cell(c).map_or(false, |cell| cell.close())).cloned();
            let Some(corp) = next else { break };
            self.g1846_close_corporation(&corp);
            any = true;
        }
        self.g46m().closing = false;
        any
    }

    /// Game::Base#close_corporation for a corporation or a minor: its tokens
    /// leave the map (CLOSED_CORP_TOKENS_REMOVED) and its reservations go
    /// (`reservations.delete`: the slot's entry is removed, the later ones
    /// move up), its cash goes to the bank, its trains stay with it unbuyable
    /// (CLOSED_CORP_TRAINS_REMOVED), its companies close, its certificates
    /// leave their holders, it leaves the market and `@corporations` (or
    /// `@minors`), and the cert limit is recomputed.
    pub(crate) fn g1846_close_corporation(&mut self, corp: &str) {
        let ci = self.g1846_ci(corp);
        // the tokens on the map
        for h in &mut self.hexes {
            for city in &mut h.tile.cities {
                for slot in city.tokens.iter_mut() {
                    if slot.as_ref().map_or(false, |t| t.corporation_id == corp) {
                        *slot = None;
                    }
                }
            }
        }
        for t in &mut self.corporations[ci].tokens {
            t.used = false;
            t.city_hex_id.clear();
        }
        {
            let st = self.g46m();
            for v in st.city_reservations.values_mut() {
                v.retain(|r| r.as_deref() != Some(corp));
            }
            for v in st.tile_reservations.values_mut() {
                v.retain(|r| r != corp);
            }
        }
        // set_cash(0, @bank)
        let cash = self.corporations[ci].cash;
        self.corporations[ci].cash = 0;
        self.bank.cash += cash;
        let ids: Vec<String> = self.corporations[ci].trains.iter().map(|t| t.id.clone()).collect();
        for id in ids {
            if !self.g46().unbuyable_trains.contains(&id) {
                self.g46m().unbuyable_trains.push(id);
            }
        }
        let owned: Vec<String> = self
            .companies
            .iter()
            .filter(|c| !c.closed && c.owner == EntityId::corporation(corp))
            .map(|c| c.sym.clone())
            .collect();
        for c in owned {
            self.g1846_close_company(&c);
        }
        self.g46m().corp_companies.remove(corp);
        // `@round.force_next_entity! if @round.current_entity == corporation`
        if self.r46().kind == super::RoundKind::Operating
            && self.g1846_game_current_entity() == Some(super::Ent::Corp(corp.to_string()))
        {
            self.g1846_or_force_next_entity();
        }
        let is_minor = self.g46().minors.iter().any(|m| m == corp);
        if !is_minor {
            // share_holders.keys.each { shares_by_corporation.delete }: the
            // certificates leave every holder (they stay in @_shares)
            let st = self.g46m();
            for s in st.shares.all.iter_mut().filter(|s| s.corp == corp) {
                s.owner = EntityId::none();
            }
            if let Some(at) = st.corps.get(corp).and_then(|c| c.price) {
                st.market.remove_corp(corp, at);
            }
            st.corporations.retain(|c| c != corp);
        } else {
            self.g46m().minors.retain(|m| m != corp);
        }
        // Corporation#close!
        let c = &mut self.corporations[ci];
        c.closed = true;
        c.floated = false;
        c.owner_id = EntityId::none();
        if let Some(cs) = self.g46m().corps.get_mut(corp) {
            cs.ipoed = false;
            cs.owner = EntityId::none();
            cs.price = None;
        }
        self.cert_limit = self.g1846_init_cert_limit();
        self.clear_graph_cache();
        // (no Graph#clear: Ruby's close_corporation removes the tokens without
        // one, so every corporation's kept compute and `can_token?` answer
        // stay as they were until the next lay, token or minor purchase —
        // found by the wire fuzz: a lay and a token Ruby refused)
        // close_corporations_in_close_cell! (re-entrant: the outer loop
        // closes the rest)
        if !self.g46().closing {
            self.g1846_close_corporations_in_close_cell();
        }
    }
}
