//! The 1871 share pool's operations with money: Ruby's `SharePool#buy_shares`
//! / `#sell_shares` / `#transfer_shares` (with the presidency swap,
//! `change_president` and `handle_partial`), `Spender#spend` with
//! `borrow_from`, `Game::Base#sell_shares_and_change_price` (SELL_MOVEMENT
//! `:down_block`), `bundles_for_corporation`, `ShareBundle#price` /
//! `#can_dump?`, `fit_in_bank?`, and the market's moves
//! (`TwoDimensionalMovement`).
//!
//! **Money**: a buy from the market pays the bank (1871's town companies are
//! `:full` capitalization: the bank pays them ten shares at their price when
//! they float); a buy of a split parent's treasury share (`:incremental`)
//! pays the company; a sale is paid by the bank. The bank is unlimited (its
//! cash goes negative, never broken). `borrow_from` (the Union Bank's
//! owner, when a share is bought for the Union Bank) pays what the buyer's
//! cash does not cover (`Spender#spend`).
//!
//! **Prices**: `Share#price_per_share` is the corporation's `par_price` for a
//! share in its own treasury, else its `share_price`; 1871's town companies
//! and branches have `always_market_price` (their `par_price` IS their
//! `share_price`), the PEIR has neither. A corporation with no price yet
//! (not parred) prices its shares at `min_price` (Ruby's `init_corporations`:
//! the lowest par price at construction, $58), which is what Ruby's
//! `can_ipo_any?` reads for the president's certificate of a company not yet
//! started ($116).

use crate::actions::GameError;
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::shares::{ruby_div, ub_id};
use super::{err, PEIR};

/// A share bundle (Ruby `ShareBundle`): certificates of one corporation with
/// one owner, in the bundle's order, and its percent (a bundle with the
/// president's certificate sold in part names less than the certificates'
/// sum: `partial?`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bundle {
    pub corp: String,
    /// Positions in `SharePool::all`.
    pub shares: Vec<usize>,
    pub percent: i32,
}

/// Ruby's `min_price` of every 1871 corporation: the lowest par price of the
/// market at construction ($58).
pub fn min_price() -> i32 {
    static MIN: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        let m = super::market::Market::new(crate::title::g1871_data::MARKET);
        m.par_prices.iter().filter_map(|&at| m.cell(at)).map(|c| c.price).min().unwrap_or(0)
    })
}

impl BaseGame {
    // -- prices ---------------------------------------------------------------

    /// Ruby `Corporation#par_price`: `always_market_price` (every town company
    /// and branch) reads the share price; the PEIR its par (none).
    pub(crate) fn g1871_par_price_cell(&self, corp: &str) -> Option<(usize, usize)> {
        let cs = self.g71().corps.get(corp)?;
        if corp == PEIR {
            cs.par
        } else {
            cs.price
        }
    }

    /// The price of a market cell.
    pub(crate) fn g1871_cell_price(&self, at: Option<(usize, usize)>) -> Option<i32> {
        at.and_then(|at| self.g71().market.cell(at)).map(|c| c.price)
    }

    /// Ruby `Share#price_per_share` of the share at `i` where it is now.
    pub(crate) fn g1871_price_per_share(&self, i: usize) -> i32 {
        let s = &self.g71().shares.all[i];
        let at = if s.owner == EntityId::corporation(&s.corp) {
            self.g1871_par_price_cell(&s.corp)
        } else {
            self.g71().corps.get(&s.corp).and_then(|c| c.price)
        };
        self.g1871_cell_price(at).unwrap_or_else(min_price)
    }

    /// The corporation's `share_percent` (the PEIR's `forced_share_percent`).
    pub(crate) fn g1871_share_percent(&self, corp: &str) -> i32 {
        let st = self.g71();
        st.shares.share_percent_forced(corp, st.corps.get(corp).and_then(|c| c.forced_share_percent))
    }

    /// Ruby `ShareBundle#price`: `(price_per_share * percent / share_percent)
    /// .ceil`, the price per share of the bundle's first certificate.
    pub(crate) fn g1871_bundle_price(&self, b: &Bundle) -> i32 {
        let Some(&first) = b.shares.first() else { return 0 };
        let pps = self.g1871_price_per_share(first);
        let sp = self.g1871_share_percent(&b.corp);
        if sp == 0 {
            return 0;
        }
        (pps as f64 * (b.percent as f64 / sp as f64)).ceil() as i32
    }

    /// The bundle's owner (its first certificate's).
    pub(crate) fn g1871_bundle_owner(&self, b: &Bundle) -> EntityId {
        b.shares.first().map_or_else(EntityId::none, |&i| self.g71().shares.all[i].owner.clone())
    }

    /// Ruby `ShareBundle#presidents_share` (its position).
    pub(crate) fn g1871_bundle_pres(&self, b: &Bundle) -> Option<usize> {
        b.shares.iter().copied().find(|&i| self.g71().shares.all[i].president)
    }

    /// Ruby `ShareBundle#partial?`.
    pub(crate) fn g1871_bundle_partial(&self, b: &Bundle) -> bool {
        let sum: i32 = b.shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
        sum != b.percent
    }

    /// Ruby `ShareBundle#buyable` (every certificate).
    pub(crate) fn g1871_bundle_buyable(&self, b: &Bundle) -> bool {
        b.shares.iter().all(|&i| self.g71().shares.all[i].buyable)
    }

    // -- cash -------------------------------------------------------------------

    /// An entity's cash: a player, the Union Bank, a corporation, the bank.
    pub(crate) fn g1871_cash_of(&self, e: &EntityId) -> i32 {
        if *e == ub_id() {
            return self.g71().ub_cash;
        }
        if let Some(p) = e.player_id() {
            return self.g1871_player_cash(p);
        }
        if let Some(c) = e.corp_sym() {
            return self.corporations[self.g1871_ci(c)].cash;
        }
        if e.0 == "bank" {
            return self.bank.cash;
        }
        0
    }

    fn g1871_add_cash(&mut self, e: &EntityId, delta: i32) {
        if *e == ub_id() {
            self.g71m().ub_cash += delta;
        } else if let Some(p) = e.player_id() {
            self.g1871_player_mut(p).cash += delta;
        } else if let Some(c) = e.corp_sym() {
            let ci = self.g1871_ci(c);
            self.corporations[ci].cash += delta;
        } else {
            self.bank.cash += delta;
        }
    }

    /// The entity's name as Ruby's messages give it.
    pub(crate) fn g1871_entity_name(&self, e: &EntityId) -> String {
        if *e == ub_id() {
            return "Union Bank".to_string();
        }
        if let Some(p) = e.player_id() {
            return self.players.iter().find(|x| x.id == p).map_or_else(|| p.to_string(), |x| x.name.clone());
        }
        e.corp_sym().map_or_else(|| e.0.clone(), str::to_string)
    }

    /// Ruby `Spender#spend(cash, receiver, borrow_from:)`: the spender's cash
    /// (with the lender's) must cover it (the unlimited bank always does);
    /// what the spender's own cash does not cover is the lender's.
    pub(crate) fn g1871_spend(
        &mut self,
        from: &EntityId,
        to: &EntityId,
        amount: i32,
        borrow_from: Option<&EntityId>,
    ) -> Result<(), GameError> {
        if from == to {
            return err(format!("Cash spender and receiver must be different entities: {}", self.g1871_entity_name(from)));
        }
        if amount <= 0 {
            return err(format!("Cannot spend zero or negative money in Spender.spend({amount})"));
        }
        let is_bank = from.0 == "bank";
        let own = self.g1871_cash_of(from);
        let lend = borrow_from.map_or(0, |b| self.g1871_cash_of(b));
        if !is_bank && own + lend - amount < 0 {
            return err(format!("{} has {own} and cannot spend {amount}", self.g1871_entity_name(from)));
        }
        match borrow_from {
            Some(b) if !is_bank && amount > own => {
                self.g1871_add_cash(from, -own);
                self.g1871_add_cash(b, -(amount - own));
            }
            _ => self.g1871_add_cash(from, -amount),
        }
        self.g1871_add_cash(to, amount);
        Ok(())
    }

    // -- the market's moves (TwoDimensionalMovement) -----------------------------

    #[allow(dead_code)] // (the operating round's dividends)
    fn g1871_cell_exists(&self, r: i64, c: i64) -> bool {
        r >= 0 && c >= 0 && self.g71().market.cell((r as usize, c as usize)).is_some()
    }

    /// `TwoDimensionalMovement#down`: one row down while a row exists (the
    /// move itself is dropped when no cell is there: `StockMarket#move`).
    pub(crate) fn g1871_down(&self, at: (usize, usize)) -> (usize, usize) {
        let (r, c) = at;
        if r + 1 < self.g71().market.rows.len() {
            (r + 1, c)
        } else {
            (r, c)
        }
    }

    /// `TwoDimensionalMovement#up`.
    pub(crate) fn g1871_up(&self, at: (usize, usize)) -> (usize, usize) {
        let (r, c) = at;
        if r >= 1 {
            (r - 1, c)
        } else {
            (r, c)
        }
    }

    /// `TwoDimensionalMovement#right`: at the row's end, up.
    #[allow(dead_code)] // (the operating round's dividends)
    pub(crate) fn g1871_right(&self, at: (usize, usize)) -> (usize, usize) {
        let (r, c) = at;
        if c + 1 >= self.g71().market.rows[r].len() {
            self.g1871_up(at)
        } else {
            (r, c + 1)
        }
    }

    /// `TwoDimensionalMovement#left`: at column 0 (or no cell to the left),
    /// down.
    #[allow(dead_code)] // (the operating round's dividends)
    pub(crate) fn g1871_left(&self, at: (usize, usize)) -> (usize, usize) {
        let (r, c) = at;
        if c >= 1 && self.g1871_cell_exists(r as i64, c as i64 - 1) {
            (r, c - 1)
        } else {
            self.g1871_down(at)
        }
    }

    /// `StockMarket#move(corporation, coordinates)`: no move to a missing cell
    /// or to the same one; else out of the old cell's stack, onto the new
    /// one's.
    pub(crate) fn g1871_market_move(&mut self, corp: &str, to: (usize, usize)) {
        let Some(from) = self.g71().corps.get(corp).and_then(|c| c.price) else { return };
        if self.g71().market.cell(to).is_none() || to == from {
            return;
        }
        let st = self.g71m();
        st.market.leave(corp, from);
        st.market.arrive(corp, to);
        st.corps.get_mut(corp).unwrap().price = Some(to);
    }

    pub(crate) fn g1871_move_down(&mut self, corp: &str) {
        if let Some(at) = self.g71().corps.get(corp).and_then(|c| c.price) {
            let to = self.g1871_down(at);
            self.g1871_market_move(corp, to);
        }
    }

    pub(crate) fn g1871_move_up(&mut self, corp: &str) {
        if let Some(at) = self.g71().corps.get(corp).and_then(|c| c.price) {
            let to = self.g1871_up(at);
            self.g1871_market_move(corp, to);
        }
    }

    // -- bundles ----------------------------------------------------------------

    /// Ruby `all_bundles_for_corporation(holder, corp)`: nothing unless the
    /// corporation is ipoed; the holder's certificates sorted by
    /// `[president ? 1 : 0, percent]`, every prefix a bundle, plus the partial
    /// bundles of a president's certificate when it is the last; by percent
    /// (a stable sort, as Ruby's `sort_by` is for these).
    pub(crate) fn g1871_bundles_for_corporation(&self, holder: &EntityId, corp: &str) -> Vec<Bundle> {
        let st = self.g71();
        if !st.corps.get(corp).map_or(false, |c| c.ipoed) {
            return Vec::new();
        }
        let mut shares = st.shares.shares_of(holder, corp);
        if shares.is_empty() {
            return Vec::new();
        }
        // (a stable sort: Ruby's sort_by need not be, but equal keys are
        // interchangeable plain shares, and a recorded sale names its own
        // certificates; only the generator's choice of ids reads this order)
        shares.sort_by_key(|&i| (st.shares.all[i].president as i32, st.shares.all[i].percent));
        let mut out = Vec::new();
        let mut acc = Vec::new();
        let mut percent = 0;
        for &i in &shares {
            acc.push(i);
            percent += st.shares.all[i].percent;
            out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent });
        }
        if st.shares.all[*shares.last().unwrap()].president {
            let normal = self.g1871_share_percent(corp);
            let difference = st.shares.presidents_percent(corp) - normal;
            let n = if normal == 0 { 0 } else { ruby_div(difference, normal) };
            for k in 1..=n {
                out.push(Bundle { corp: corp.to_string(), shares: acc.clone(), percent: percent - normal * k });
            }
        }
        out.sort_by_key(|b| b.percent);
        out
    }

    /// Ruby `ShareBundle#can_dump?(entity)`: no president's certificate in
    /// it, or another holder (players, the Union Bank; corporate holders but
    /// the corporation itself) holds at least that certificate's percent.
    pub(crate) fn g1871_can_dump(&self, entity: &EntityId, b: &Bundle) -> bool {
        let Some(p) = self.g1871_bundle_pres(b) else { return true };
        let pct = self.g71().shares.all[p].percent;
        let me = EntityId::corporation(&b.corp);
        let max = self
            .g71()
            .shares
            .holders
            .get(&b.corp)
            .map(|h| {
                h.iter()
                    .filter(|(o, _)| (o.is_player() || (o.is_corporation() && *o != me)) && o != entity)
                    .map(|(_, v)| *v)
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        max >= pct
    }

    /// Ruby `SharePool#fit_in_bank?`: the market holds at most
    /// MARKET_SHARE_LIMIT (80%) of a corporation after the sale; under
    /// `pdf_unlimited_pool` (the printed cheat sheet: "No limit to bank
    /// pool") always.
    pub(crate) fn g1871_fit_in_bank(&self, b: &Bundle) -> bool {
        if self.g1871_pdf("unlimited_pool") {
            return true;
        }
        b.percent + self.g71().shares.percent_of(&EntityId::market(), &b.corp) <= crate::title::g1871_data::MARKET_SHARE_LIMIT
    }

    // -- transfers ----------------------------------------------------------------

    /// Ruby `SharePool#transfer_shares(bundle, to, spender:, receiver:, price:,
    /// borrow_from:, allow_president_change:)` (1871: no president's sale to
    /// the pool, no swap share, no corporate transfer): `share_holders` by the
    /// bundle's percent, the money, the certificates, then the presidency
    /// (the majority of the players' and the Union Bank's holdings, the Union
    /// Bank losing ties: `player_distance_for_president`), the president's
    /// certificate swapped for two shares (`change_president`) and a partial
    /// bundle's difference handed back (`handle_partial`).
    pub(crate) fn g1871_transfer(
        &mut self,
        b: &Bundle,
        to: &EntityId,
        pay: Option<(EntityId, EntityId, i32)>,
        borrow_from: Option<&EntityId>,
        allow_president_change: bool,
    ) -> Result<(), GameError> {
        if b.shares.is_empty() {
            return Ok(());
        }
        let corp = b.corp.clone();
        let owner = self.g1871_bundle_owner(b);
        let previous_president = self.g71().corps.get(&corp).map(|c| c.owner.clone()).unwrap_or_else(EntityId::none);
        {
            let st = self.g71m();
            st.shares.holders_add(&corp, &owner, -b.percent);
            st.shares.holders_add(&corp, to, b.percent);
        }
        if let Some((spender, receiver, price)) = pay {
            if price > 0 {
                self.g1871_spend(&spender, &receiver, price, borrow_from)?;
            }
        }
        for &i in &b.shares {
            self.g71m().shares.move_share(i, to);
        }
        if !allow_president_change {
            return Ok(());
        }

        let st = self.g71();
        let holders = st.shares.player_share_holders(&corp);
        let max_shares = holders.iter().map(|(_, p)| *p).max().unwrap_or(0);
        let majority: Vec<EntityId> = holders.iter().filter(|(_, p)| *p == max_shares).map(|(o, _)| o.clone()).collect();
        if majority.iter().any(|p| *p == previous_president) {
            return Ok(());
        }
        let pres_share_owner = st.shares.presidents_share(&corp).map(|s| s.owner.clone());
        let mut president = if previous_president.is_none() {
            majority.iter().find(|p| Some(*p) == pres_share_owner.as_ref()).cloned()
        } else {
            None
        };
        if president.is_none() {
            let ppct = st.shares.presidents_percent(&corp);
            let eligible: Vec<EntityId> =
                majority.iter().filter(|p| st.shares.percent_of(p, &corp) >= ppct).cloned().collect();
            // Ruby's min_by: the first of the least distance
            let mut best: Option<(i64, EntityId)> = None;
            let in_turn_order = self.g1871_pdf("presidency_ties_in_turn_order");
            for p in eligible {
                let d = if previous_president.is_market() {
                    0
                } else if in_turn_order {
                    // the first in turn order (the Union Bank never wins a tie)
                    self.g1871_turn_order_rank(&p)
                } else {
                    self.g1871_player_distance_for_president(&previous_president, &p)
                };
                if best.as_ref().map_or(true, |(bd, _)| d < *bd) {
                    best = Some((d, p));
                }
            }
            president = best.map(|(_, p)| p);
        }
        let Some(president) = president else { return Ok(()) };
        self.g71m().corps.get_mut(&corp).unwrap().owner = president.clone();

        let bundle_pres = self.g1871_bundle_pres(b);
        let partial = self.g1871_bundle_partial(b);
        if *to == president && previous_president == owner && bundle_pres.is_some() && !partial {
            return Ok(());
        }
        // can_swap_for_presidents_share_directly_from_corporation? (true)
        let mut previous_president = previous_president;
        if owner == EntityId::corporation(&corp) && bundle_pres.is_none() && previous_president.is_none() {
            previous_president = owner.clone();
        }
        if owner == president || previous_president.is_none() {
            return Ok(());
        }
        let presidents_share = bundle_pres.or_else(|| {
            let st = self.g71();
            st.shares.shares_of(&previous_president, &corp).into_iter().find(|&i| st.shares.all[i].president)
        });
        let Some(presidents_share) = presidents_share else { return Ok(()) };
        let (transfer_to, swap_to) = if owner.is_player() && to.is_player() && bundle_pres.is_some() {
            (to.clone(), to.clone())
        } else {
            let transfer_to = EntityId::market();
            let pct = self.g71().shares.all[presidents_share].percent;
            let swap_to = if self.g71().shares.percent_of(&previous_president, &corp) >= pct {
                previous_president.clone()
            } else {
                transfer_to.clone()
            };
            (transfer_to, swap_to)
        };
        // change_president: the new president's first two shares
        // (shares_for_presidency_swap: take(num_shares)) to `swap_to`, the
        // president's certificate to the president
        let sp = self.g1871_share_percent(&corp);
        let num = if sp == 0 { 0 } else { ruby_div(self.g71().shares.all[presidents_share].percent, sp) };
        let swap: Vec<usize> = self.g71().shares.shares_of(&president, &corp).into_iter().take(num.max(0) as usize).collect();
        for i in swap {
            self.g71m().shares.move_share(i, &swap_to);
        }
        self.g71m().shares.move_share(presidents_share, &president);
        if !partial {
            return Ok(());
        }
        // handle_partial(bundle, transfer_to, owner)
        let sum: i32 = b.shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
        let n = if sp == 0 { 0 } else { ruby_div(sum - b.percent, sp) };
        for _ in 0..n.max(0) {
            let Some(first) = self.g71().shares.shares_of(&transfer_to, &corp).into_iter().next() else { break };
            self.g71m().shares.move_share(first, &owner);
        }
        Ok(())
    }

    /// A holder's place in turn order (`@players`, the Union Bank after every
    /// player) for `pdf_presidency_ties_in_turn_order`.
    fn g1871_turn_order_rank(&self, p: &EntityId) -> i64 {
        if *p == ub_id() {
            return self.g1871_ruby_players().len() as i64 + 1;
        }
        let pid = p.player_id();
        self.players.iter().position(|x| Some(x.id) == pid).map_or(i64::MAX, |i| i as i64)
    }

    /// Ruby `SharePool#buy_shares(entity, bundle, exchange:, borrow_from:,
    /// allow_president_change:)`: `ipoed` when the bundle holds the
    /// president's certificate or the corporation has a player president
    /// (the Union Bank counts); an exchange or a free share moves at no price;
    /// else the buyer pays the bank (a market share, or a `:full` company's
    /// treasury share) or the company (an `:incremental` company's treasury
    /// share); then the float (`float_corporation` when `floated?` changed).
    pub(crate) fn g1871_pool_buy(
        &mut self,
        entity: &EntityId,
        b: &Bundle,
        free: bool,
        borrow_from: Option<&EntityId>,
        allow_president_change: bool,
    ) -> Result<(), GameError> {
        if b.shares.is_empty() {
            return err("A share bundle must contain at least one share");
        }
        let corp = b.corp.clone();
        let owner = self.g1871_bundle_owner(b);
        if owner.is_player() {
            // (can_gain_from_player? is false for 1871: BUY_SHARE_FROM_OTHER_PLAYER)
            return err("Cannot buy share from player");
        }
        let floated = self.g1871_floated(&corp);
        let has_pres = self.g1871_bundle_pres(b).is_some();
        {
            let cs = self.g71m().corps.get_mut(&corp).unwrap();
            if has_pres || cs.owner.is_player() {
                cs.ipoed = true;
            }
        }
        let price = if free { 0 } else { self.g1871_bundle_price(b) };
        if price == 0 {
            self.g1871_transfer(b, entity, None, None, allow_president_change)?;
        } else {
            let cap = self.g71().corps[&corp].capitalization.clone();
            let receiver = if owner.is_corporation() && (cap == "incremental" || cap == "escrow") {
                owner.clone()
            } else if owner.is_corporation() && owner != EntityId::corporation(&corp) {
                owner.clone()
            } else {
                EntityId::bank()
            };
            let spender = if entity.is_market() { EntityId::bank() } else { entity.clone() };
            self.g1871_transfer(b, entity, Some((spender, receiver, price)), borrow_from, allow_president_change)?;
        }
        if floated != self.g1871_floated(&corp) {
            self.g1871_float_corporation(&corp);
        }
        Ok(())
    }

    /// Ruby `Game::Base#sell_shares_and_change_price(bundle)`:
    /// `SharePool#sell_shares` (the bank pays the seller the bundle's price;
    /// the certificates to the market, with the presidency check), then
    /// SELL_MOVEMENT `:down_block`: one row down.
    pub(crate) fn g1871_sell_and_change_price(&mut self, b: &Bundle) -> Result<(), GameError> {
        let seller = self.g1871_bundle_owner(b);
        let price = self.g1871_bundle_price(b);
        self.g1871_transfer(b, &EntityId::market(), Some((EntityId::bank(), seller, price)), None, true)?;
        self.g1871_move_down(&b.corp);
        Ok(())
    }

    /// Ruby `place_home_token` as 1871 reaches it (HOME_TOKEN_TIMING :float,
    /// `maybe_place_home_token` after a buy): nothing once the first token
    /// is placed (the Mainline's and the Shortline's from the setup, a PEIR
    /// company's from its float). A town company's home city always has its
    /// first token by then; anything else is a later stage's.
    pub(crate) fn g1871_maybe_place_home_token(&mut self, corp: &str) -> Result<(), GameError> {
        if !self.g1871_floated(corp) {
            return Ok(());
        }
        let ci = self.g1871_ci(corp);
        match self.corporations[ci].tokens.first() {
            None => Ok(()),
            Some(t) if t.used => Ok(()),
            Some(_) => err(format!("1871: {corp}'s home token outside its float is not ported yet")),
        }
    }
}
