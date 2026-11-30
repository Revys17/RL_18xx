//! The 1871 share pool: Ruby's share objects as 1871 uses them (adapted from
//! `g1846::shares`). 1871's town companies and branches are 10-share
//! companies (a 20% president's certificate and 8 x 10%); the PEIR has five
//! 20% shares whose percent shrinks as PEIR companies float
//! (`forced_share_percent`). **There is no IPO**: at setup every buyable
//! certificate moves to the market (the Shortline's last three stay in its
//! treasury, reserved for the exchanges), and a split later places parent
//! shares in the parent's treasury. Holders are players, **the Union Bank**
//! (a pseudo-player, Ruby `Player.new(-1, 'Union Bank')`: [`ub_id`]),
//! companies' treasuries and the market, so a 1871 game keeps every
//! certificate here, with Ruby's ids and orders, and the shared
//! `Corporation::shares` of a 1871 corporation stays empty (an own share pool,
//! as the 1822, 1817 and 1846 families have).
//!
//! What Ruby orders, this keeps in the same order, because later actions
//! and tie-breaks depend on it:
//! - `@_shares` (Game#shares_for_corporation): the global insertion order. That is `all`.
//! - `ShareHolder#shares_by_corporation[corp]` (`shares_of`, `corporation
//!   .shares`): per owner, the order the shares reached it (`Share#transfer`
//!   deletes and appends). That is `seq`.
//! - `Corporation#share_holders` (owner -> percent, a Hash with default 0):
//!   insertion order of first touch, zero entries kept. That is `holders`.
//!
//! Ruby's share ids are `"#{corporation.id}_#{index}"`, which recorded
//! actions name — so `index` is kept exactly as Ruby assigns it.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::entities::EntityId;

/// One certificate (Ruby `Share`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Share {
    pub corp: String,
    pub index: u32,
    /// The certificate's percent (20 for the president's, 10 otherwise).
    pub percent: i32,
    pub president: bool,
    /// `player:<id>`, `player:-1` (the Union Bank), `corp:<sym>` (a treasury —
    /// the corporation itself, its own `ipo_owner`), or `market` (the share
    /// pool).
    pub owner: EntityId,
    /// `buyable`.
    pub buyable: bool,
    /// `counts_for_limit`.
    pub counts_for_limit: bool,
    /// The share's place in its owner's `shares_by_corporation[corp]` list.
    pub seq: u64,
    /// Out of its owner's list (Ruby's `owner.shares_by_corporation[peir]
    /// .delete(share)` when a PEIR company floats): the certificate stays in
    /// `@_shares` (`shares_for_corporation` lists it, with its last owner and
    /// percent) but no holder has it.
    #[serde(default)]
    pub deleted: bool,
}

impl Share {
    /// Ruby `Share#id`.
    pub fn id(&self) -> String {
        format!("{}_{}", self.corp, self.index)
    }
}

/// Every certificate of a 1871 game, and each corporation's `share_holders`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SharePool {
    /// `@_shares` order.
    pub all: Vec<Share>,
    /// The next `seq`.
    pub next_seq: u64,
    /// `Corporation#share_holders` per corporation: (owner, percent) in
    /// insertion order.
    pub holders: BTreeMap<String, Vec<(EntityId, i32)>>,
}

impl SharePool {
    /// Ruby `Corporation.new(..., shares: percents)`: the certificates, owned
    /// by the corporation (its own `ipo_owner`), president first, appended
    /// to `@_shares` (as `cache_objects` lists `@corporations.flat_map(&:shares)`).
    pub fn add_corporation(&mut self, corp: &str, percents: &[u8]) {
        let owner = EntityId::corporation(corp);
        for (i, &p) in percents.iter().enumerate() {
            let seq = self.bump();
            self.all.push(Share {
                corp: corp.to_string(),
                index: i as u32,
                percent: p as i32,
                president: i == 0,
                owner: owner.clone(),
                buyable: true,
                counts_for_limit: true,
                seq,
                deleted: false,
            });
        }
        let total: i32 = percents.iter().map(|&p| p as i32).sum();
        self.holders.insert(corp.to_string(), vec![(owner, total)]);
    }

    fn bump(&mut self) -> u64 {
        let s = self.next_seq;
        self.next_seq += 1;
        s
    }

    /// Ruby `shares_for_corporation(corp)`: positions in `all`.
    pub fn of_corp(&self, corp: &str) -> Vec<usize> {
        (0..self.all.len()).filter(|&i| self.all[i].corp == corp).collect()
    }

    /// Ruby `owner.shares_of(corp)`: positions in `all`, in the owner's list
    /// order.
    pub fn shares_of(&self, owner: &EntityId, corp: &str) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.all.len())
            .filter(|&i| self.all[i].corp == corp && &self.all[i].owner == owner && !self.all[i].deleted)
            .collect();
        v.sort_by_key(|&i| self.all[i].seq);
        v
    }

    /// Ruby `owner.percent_of(corp)`.
    pub fn percent_of(&self, owner: &EntityId, corp: &str) -> i32 {
        self.all.iter().filter(|s| s.corp == corp && &s.owner == owner && !s.deleted).map(|s| s.percent).sum()
    }

    /// Ruby `holder.shares` (every corporation's, in `@_shares` order; a
    /// deleted certificate is no holder's).
    pub fn owned_by<'a>(&'a self, holder: &'a EntityId) -> impl Iterator<Item = &'a Share> + 'a {
        self.all.iter().filter(move |s| &s.owner == holder && !s.deleted)
    }

    /// The position of the share with Ruby id `"<corp>_<index>"`.
    pub fn find(&self, corp: &str, index: u32) -> Option<usize> {
        self.all.iter().position(|s| s.corp == corp && s.index == index)
    }

    /// The president's certificate (`@presidents_share`: index 0).
    pub fn presidents_share(&self, corp: &str) -> Option<&Share> {
        self.all.iter().find(|s| s.corp == corp && s.president)
    }

    /// Ruby `presidents_percent`.
    pub fn presidents_percent(&self, corp: &str) -> i32 {
        self.presidents_share(corp).map_or(0, |s| s.percent)
    }

    /// Ruby `share_percent`: `@forced_share_percent || @second_share.percent
    /// || presidents_percent / 2` (the PEIR's forced percent is the caller's:
    /// `forced`).
    pub fn share_percent_forced(&self, corp: &str, forced: Option<i32>) -> i32 {
        if let Some(f) = forced {
            return f;
        }
        match self.all.iter().find(|s| s.corp == corp && s.index == 1) {
            Some(s) => s.percent,
            None => self.presidents_percent(corp) / 2,
        }
    }

    /// `share_percent` without a forced percent.
    pub fn share_percent(&self, corp: &str) -> i32 {
        self.share_percent_forced(corp, None)
    }

    /// Ruby `total_shares` (`100 / share_percent`): 10.
    pub fn total_shares(&self, corp: &str) -> i32 {
        let sp = self.share_percent(corp);
        if sp == 0 {
            0
        } else {
            100 / sp
        }
    }

    /// `corporation.share_holders[owner] += delta` (a new key goes last).
    pub fn holders_add(&mut self, corp: &str, owner: &EntityId, delta: i32) {
        let h = self.holders.entry(corp.to_string()).or_default();
        match h.iter_mut().find(|(o, _)| o == owner) {
            Some((_, p)) => *p += delta,
            None => h.push((owner.clone(), delta)),
        }
    }

    /// Ruby `Share#transfer(new_owner)`.
    pub fn transfer(&mut self, i: usize, to: &EntityId) {
        let (corp, from, pct) = {
            let s = &self.all[i];
            (s.corp.clone(), s.owner.clone(), s.percent)
        };
        self.holders_add(&corp, &from, -pct);
        let seq = self.bump();
        let s = &mut self.all[i];
        s.owner = to.clone();
        s.seq = seq;
        self.holders_add(&corp, to, pct);
    }

    /// SharePool#move_share: the share changes owner (appended to the new
    /// owner's list); `share_holders` is NOT touched (the caller's bundle
    /// transfer, or a presidency swap that nets to zero, accounts for it).
    pub fn move_share(&mut self, i: usize, to: &EntityId) {
        let seq = self.bump();
        let s = &mut self.all[i];
        s.owner = to.clone();
        s.seq = seq;
    }

    /// Ruby `add_new_share(share)`: appended to `@_shares` and its owner's
    /// list.
    pub fn add_new_share(&mut self, mut share: Share) -> usize {
        share.seq = self.bump();
        let (corp, owner, pct) = (share.corp.clone(), share.owner.clone(), share.percent);
        self.holders_add(&corp, &owner, pct);
        self.all.push(share);
        self.all.len() - 1
    }

    /// Ruby `remove_share(share)`.
    pub fn remove_share(&mut self, i: usize) -> Share {
        let s = self.all.remove(i);
        self.holders_add(&s.corp, &s.owner, -s.percent);
        s
    }

    /// The highest index of the corporation's shares (Ruby
    /// `shares.map(&:index).max`).
    pub fn max_index(&self, corp: &str) -> Option<u32> {
        self.all.iter().filter(|s| s.corp == corp).map(|s| s.index).max()
    }

    /// Ruby `corporation.player_share_holders` (`s_h.player?`: the players
    /// and the Union Bank), in `share_holders` order.
    pub fn player_share_holders(&self, corp: &str) -> Vec<(EntityId, i32)> {
        self.holders
            .get(corp)
            .map(|h| h.iter().filter(|(o, _)| o.is_player()).map(|(o, p)| (o.clone(), *p)).collect())
            .unwrap_or_default()
    }

    /// Ruby `corporation.num_market_shares` (the pool's `share_holders`
    /// percent / share percent; Ruby's integer division floors).
    pub fn num_market_shares(&self, corp: &str) -> i32 {
        let sp = self.share_percent(corp);
        if sp == 0 {
            return 0;
        }
        let pct: i32 = self
            .holders
            .get(corp)
            .map(|h| h.iter().filter(|(o, _)| o.is_market()).map(|(_, p)| *p).sum())
            .unwrap_or(0);
        ruby_div(pct, sp)
    }
}

/// The Union Bank's holder id (Ruby `Player.new(-1, 'Union Bank')`): a
/// player for `player?` (`EntityId::is_player`), with no seat
/// (`EntityId::player_id` is None).
pub const UB: &str = "player:-1";

/// [`UB`] as an `EntityId`.
pub fn ub_id() -> EntityId {
    EntityId(UB.to_string())
}

/// Ruby's Integer#/ : floor division (Rust's `/` truncates toward zero, which
/// differs for a negative dividend).
pub fn ruby_div(a: i32, b: i32) -> i32 {
    a.div_euclid(b) - if b < 0 && a.rem_euclid(b) != 0 { 1 } else { 0 }
}
