//! The PEIR (Prince Edward Island Railway) as a stock round meets it:
//! G1871#float_corporation's hand-off and `readjust_peir`.
//!
//! When one of the five PEIR-homed town companies floats (`float_corporation`,
//! after Game::Base's: the bank pays it ten shares at its price):
//! - the PEIR's token in its home city is destroyed (out of the city and out
//!   of the PEIR's tokens) and the company's first token takes the city's
//!   free slot (`exchange_token`);
//! - its P company closes; the P company's owner loses the matching PEIR
//!   share (out of their holdings and out of `@peir_shares`; the certificate
//!   object stays in `@_shares`) and gets the company's first market share
//!   for free, with the presidency check (which may make them president, or
//!   put them above 60%);
//! - `readjust_peir`: the PEIR's remaining shares are re-sized to `100 / n`%
//!   (`forced_share_percent`), its `share_holders` rebuilt from them, and its
//!   president recomputed (the most PEIR, then the lowest-numbered share);
//!   with no share left the King's Mail closes, the PEIR's cash goes to the
//!   bank, its trains leave the game and it closes.

use crate::actions::GameError;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::g1871_data as data;

use super::pool::Bundle;
use super::{KM, PEIR};

impl BaseGame {
    /// Ruby `Company#close!`: closed, its abilities removed (`teardown`: the
    /// Vernon River Bridge's block on N18 lifted), out of its owner's
    /// companies, no owner.
    pub(crate) fn g1871_close_company(&mut self, sym: &str) {
        let Some(i) = self.g1871_co_idx(sym) else { return };
        let owner = self.companies[i].owner.clone();
        self.companies[i].closed = true;
        self.companies[i].owner = EntityId::none();
        let st = self.g71m();
        for v in st.blockers.values_mut() {
            v.retain(|c| c != sym);
        }
        st.blockers.retain(|_, v| !v.is_empty());
        if let Some(p) = owner.player_id() {
            if let Some(v) = st.player_companies.get_mut(&p) {
                v.retain(|c| c != sym);
            }
        } else if let Some(c) = owner.corp_sym() {
            if let Some(v) = st.corp_companies.get_mut(c) {
                v.retain(|x| x != sym);
            }
        }
    }

    /// The PEIR company of a town company ("P<number>"), if any is in the
    /// game (the Mainline's and the Shortline's never are).
    pub(crate) fn g1871_p_company_of(&self, corp: &str) -> Option<String> {
        let n = data::NUMBERS.iter().find(|(s, _)| *s == corp).map(|(_, n)| *n)?;
        let p = format!("P{n}");
        self.g1871_co_idx(&p).map(|_| p)
    }

    /// The PEIR hand-off of G1871#float_corporation (after the
    /// capitalisation), for a company with a P company.
    pub(crate) fn g1871_peir_handoff(&mut self, corp: &str) -> Result<(), GameError> {
        let Some(p) = self.g1871_p_company_of(corp) else { return Ok(()) };
        let home = self.g1871_home(corp);
        // the PEIR's token in the home city destroyed (Token#destroy!: out of
        // the PEIR's tokens, out of the city)
        if let Some(&hi) = self.hex_idx.get(home) {
            if let Some(city) = self.hexes[hi].tile.cities.first_mut() {
                if let Some(slot) = city.tokens.iter_mut().find(|t| t.as_ref().map_or(false, |t| t.corporation_id == PEIR)) {
                    *slot = None;
                }
            }
        }
        let pi = self.g1871_ci(PEIR);
        if let Some(k) = self.corporations[pi].tokens.iter().position(|t| t.used && t.city_hex_id == home) {
            self.corporations[pi].tokens.remove(k);
        }
        // the company's first token into the city (exchange_token)
        self.g1871_place_first_token(corp, home);

        let owner = self.g1871_co_idx(&p).map(|i| self.companies[i].owner.clone()).unwrap_or_else(EntityId::none);
        self.g1871_close_company(&p);
        // the owner's PEIR share out of their holdings and @peir_shares
        let share_id = self.g71().peir_corporation_shares.iter().find(|(c, _)| c == corp).map(|(_, s)| s.clone());
        if let Some(sid) = share_id {
            if let Some(i) = self.g1871_share_by_id(&sid) {
                self.g71m().shares.all[i].deleted = true;
            }
            self.g71m().peir_shares.retain(|s| *s != sid);
        }
        // the company's first market share to the owner, free
        if let Some(&first) = self.g71().shares.shares_of(&EntityId::market(), corp).first() {
            let pct = self.g71().shares.all[first].percent;
            let b = Bundle { corp: corp.to_string(), shares: vec![first], percent: pct };
            if !owner.is_none() {
                self.g1871_transfer(&b, &owner, None, None, true)?;
            }
        } else {
            return super::err(format!("1871: {corp} floats with no market share for the PEIR's holder"));
        }
        self.g1871_readjust_peir();
        Ok(())
    }

    /// The company's first token placed on its home city (`exchange_token`:
    /// the reservation's slot, else the first slot with neither a token nor
    /// a reservation).
    fn g1871_place_first_token(&mut self, corp: &str, home: &str) {
        let Some(&hi) = self.hex_idx.get(home) else { return };
        if self.hexes[hi].tile.cities.is_empty() {
            return;
        }
        let Some(slot) = self.g1871_get_slot(hi, 0, corp) else { return };
        let ci = self.g1871_ci(corp);
        if self.corporations[ci].tokens.is_empty() {
            return;
        }
        self.corporations[ci].tokens[0].used = true;
        self.corporations[ci].tokens[0].city_hex_id = home.to_string();
        let tok = self.corporations[ci].tokens[0].clone();
        let city = &mut self.hexes[hi].tile.cities[0];
        while city.tokens.len() <= slot {
            city.tokens.push(None);
        }
        city.tokens[slot] = Some(tok);
    }

    /// G1871#readjust_peir.
    pub(crate) fn g1871_readjust_peir(&mut self) {
        let remaining = self.g71().peir_shares.clone();
        if remaining.is_empty() {
            // the King's Mail closes; the PEIR's cash to the bank
            // (set_cash(0, @bank)); its trains leave the game; it closes
            self.g1871_close_company(KM);
            let pi = self.g1871_ci(PEIR);
            let cash = self.corporations[pi].cash;
            self.corporations[pi].cash = 0;
            self.bank.cash += cash;
            // (`remove_train`: out of the PEIR's list, the PEIR still their
            // owner — Depot#other_trains offers them)
            self.g1871_ghost_trains_of(PEIR);
            self.corporations[pi].closed = true;
            self.corporations[pi].floated = false;
            let st = self.g71m();
            let cs = st.corps.get_mut(PEIR).unwrap();
            if let Some(at) = cs.price {
                st.market.leave(PEIR, at);
            }
            let cs = st.corps.get_mut(PEIR).unwrap();
            cs.ipoed = false;
            cs.owner = EntityId::none();
            return;
        }
        let n = remaining.len() as i32;
        let pct = 100 / n;
        let ids: Vec<usize> = remaining.iter().filter_map(|s| self.g1871_share_by_id(s)).collect();
        let st = self.g71m();
        st.corps.get_mut(PEIR).unwrap().forced_share_percent = Some(pct);
        let mut holders: Vec<(EntityId, i32)> = Vec::new();
        for i in ids {
            st.shares.all[i].percent = pct;
            let o = st.shares.all[i].owner.clone();
            match holders.iter_mut().find(|(h, _)| *h == o) {
                Some((_, v)) => *v += pct,
                None => holders.push((o, pct)),
            }
        }
        st.shares.holders.insert(PEIR.to_string(), holders);
        let owner = self.g1871_peir_owner();
        self.g71m().corps.get_mut(PEIR).unwrap().owner = owner;
    }
}
