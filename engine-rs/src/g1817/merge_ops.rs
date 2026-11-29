//! The operations the merger and acquisition rounds share: Ruby's
//! `TokenMerger` (duplicate tokens, the 8-token limit, the tokens moved to
//! the surviving corporation), `Game::Base#reset_corporation` (a merged or
//! acquired corporation is rebuilt as a fresh, unstarted one),
//! `G1817#migrate_shares` (a 5 + 5 merger's shares as 10%s) and
//! `find_share_price` (docs/RUST_PORT_1817_1871_1846.md §1.2 mechanism 5).
//!
//! Token identity: Ruby's `reset_corporation` builds a NEW corporation
//! object, so tokens the old one still has on the map while a token
//! reduction is pending are not the new one's. Those map tokens are renamed
//! `<sym>@old` at the reset and the old object's token list kept
//! (`MaSt::old_tokens`) until `ReduceTokens` moves them.

use serde::{Deserialize, Serialize};

use crate::actions::GameError;
use crate::entities::{EntityId, Token};
use crate::game::BaseGame;

use super::err;

/// The merger and acquisition rounds' state: the rounds' round state and
/// the Acquire step's ivars.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct MaSt {
    // -- Conversion's round state --
    pub converted: Option<String>,
    pub converted_price: Option<(usize, usize)>,
    pub tokens_needed: Option<i32>,
    pub converts: Vec<String>,
    // -- TokenMerger's round state: the surviving corporation and the
    //    others (ids; `<sym>@old` once reset) --
    pub removing_tokens: Option<(String, Vec<String>)>,
    /// The reset corporations' token lists while their tokens wait.
    pub old_tokens: Vec<Token>,
    // -- the acquisition round --
    pub acquired: Vec<String>,
    pub offer: Option<String>,
    pub auctioning: Option<String>,
    /// `@bids[@auctioning]`: (player, price), placement order.
    pub bids: Vec<(u32, i32)>,
    pub active_bidders: Vec<u32>,
    /// `@mode`: acquisition, liquidate, offered.
    pub mode: Option<String>,
    /// `@winner`: (player, corporation, price).
    pub winner: Option<(u32, String, i32)>,
    pub buyer: Option<String>,
    pub liquidation_cash: i32,
    pub liquidation_loans: Vec<u32>,
    pub shareholder_cash: i32,
    pub unpaid_loans: i32,
    pub passed_take_loans: bool,
    pub passed_payoff_loans: bool,
}

/// A token of a corporation as TokenMerger sees it: its owner id (`<sym>`
/// or `<sym>@old`) and where it stands.
#[derive(Clone, Debug)]
struct Placed {
    id: String,
    hex: Option<String>,
}

impl BaseGame {
    pub(crate) fn ma17(&self) -> &MaSt {
        &self.r17().ma
    }
    pub(crate) fn ma17m(&mut self) -> &mut MaSt {
        &mut self.r17m().ma
    }

    /// `find_share_price(price)`: the rightmost cell of the market's row at
    /// or below the price.
    pub(crate) fn g1817_find_share_price(&self, price: i32) -> Option<(usize, usize)> {
        self.g17().market.rows[0].iter().rev().flatten().find(|c| c.price <= price).map(|c| (c.row, c.column))
    }

    // -- tokens --------------------------------------------------------------

    /// The tokens of `id` (a live corporation, or `<sym>@old`).
    fn g1817_tokens_of(&self, id: &str) -> Vec<Placed> {
        if id.ends_with("@old") {
            return self
                .ma17()
                .old_tokens
                .iter()
                .filter(|t| t.corporation_id == id)
                .map(|t| Placed { id: id.to_string(), hex: (t.used && !t.city_hex_id.is_empty()).then(|| t.city_hex_id.clone()) })
                .collect();
        }
        let ci = self.g1817_ci(id);
        self.corporations[ci]
            .tokens
            .iter()
            .map(|t| Placed { id: id.to_string(), hex: (t.used && !t.city_hex_id.is_empty()).then(|| t.city_hex_id.clone()) })
            .collect()
    }

    /// The city (hex index, city index) holding `id`'s token on `hex`.
    pub(crate) fn g1817_token_city(&self, id: &str, hex: &str) -> Option<(usize, usize)> {
        let hi = *self.hex_idx.get(hex)?;
        let ci = self.hexes[hi].tile.cities.iter().position(|c| c.tokens.iter().flatten().any(|t| t.corporation_id == id))?;
        Some((hi, ci))
    }

    /// `Token#remove!` of `id`'s token on `hex`.
    pub(crate) fn g1817_remove_token(&mut self, id: &str, hex: &str) {
        if let Some((hi, ci)) = self.g1817_token_city(id, hex) {
            for t in self.hexes[hi].tile.cities[ci].tokens.iter_mut() {
                if t.as_ref().map_or(false, |x| x.corporation_id == id) {
                    *t = None;
                }
            }
        }
        if id.ends_with("@old") {
            for t in self.ma17m().old_tokens.iter_mut().filter(|t| t.corporation_id == id && t.city_hex_id == hex) {
                t.used = false;
                t.city_hex_id.clear();
            }
        } else if let Some(&ci) = self.corp_idx.get(id) {
            for t in self.corporations[ci].tokens.iter_mut().filter(|t| t.city_hex_id == hex) {
                t.used = false;
                t.city_hex_id.clear();
            }
        }
        self.clear_graph_cache();
    }

    /// TokenMerger#tokens_in_same_hex: the surviving and the others have
    /// tokens on one hex.
    pub(crate) fn g1817_tokens_in_same_hex(&self, surviving: &str, others: &[String]) -> bool {
        let mine: Vec<String> = self.g1817_tokens_of(surviving).into_iter().filter_map(|t| t.hex).collect();
        others.iter().flat_map(|o| self.g1817_tokens_of(o)).filter_map(|t| t.hex).any(|h| mine.contains(&h))
    }

    /// TokenMerger#tokens_above_limits?.
    pub(crate) fn g1817_tokens_above_limits(&self, surviving: &str, others: &[String]) -> bool {
        let mine: Vec<String> = self.g1817_tokens_of(surviving).into_iter().filter_map(|t| t.hex).collect();
        let mut uniq = mine.clone();
        uniq.sort();
        uniq.dedup();
        let used = mine.len() + others.iter().flat_map(|o| self.g1817_tokens_of(o)).filter(|t| t.hex.is_some()).count();
        uniq.len() != mine.len()
            || self.g1817_tokens_in_same_hex(surviving, others)
            || used > self.fam17().limit_tokens_after_merger as usize
    }

    /// TokenMerger#remove_duplicate_tokens: the surviving's tokens in a city
    /// one of the others holds are removed (back to its charter).
    pub(crate) fn g1817_remove_duplicate_tokens(&mut self, surviving: &str, others: &[String]) {
        let mut cities: Vec<(usize, usize)> = Vec::new();
        for o in others {
            for t in self.g1817_tokens_of(o) {
                if let Some(h) = t.hex {
                    if let Some(c) = self.g1817_token_city(&t.id, &h) {
                        cities.push(c);
                    }
                }
            }
        }
        for t in self.g1817_tokens_of(surviving) {
            let Some(h) = t.hex else { continue };
            if let Some(c) = self.g1817_token_city(surviving, &h) {
                if cities.contains(&c) {
                    self.g1817_remove_token(surviving, &h);
                }
            }
        }
    }

    /// TokenMerger#move_tokens_to_surviving: each of the others' tokens
    /// becomes a new token of the surviving corporation (a placed one swapped
    /// into its city when the surviving may token it there), the surviving's
    /// placed tokens first, at most LIMIT_TOKENS_AFTER_MERGER kept. Returns
    /// the moved tokens' hexes.
    pub(crate) fn g1817_move_tokens_to_surviving(&mut self, surviving: &str, others: &[String]) -> Result<Vec<Option<String>>, GameError> {
        let si = self.g1817_ci(surviving);
        let (mut used, mut unused): (Vec<Token>, Vec<Token>) = self.corporations[si].tokens.iter().cloned().partition(|t| t.used);
        let mut out = Vec::new();
        for o in others {
            for t in self.g1817_tokens_of(o) {
                let mut new = Token::new(surviving.to_string(), 0);
                match &t.hex {
                    Some(h) => {
                        // Token#swap!: the old token leaves its city; the new
                        // one goes in if the surviving may token the city
                        let city = self.g1817_token_city(&t.id, h);
                        self.g1817_remove_token(&t.id, h);
                        if let Some((hi, ci)) = city {
                            let other_city_tokened = self.hexes[hi].tile.cities.iter().any(|c| c.tokened_by(surviving));
                            let slot = self.g1817_city_open_slot(hi, ci);
                            if let (false, Some(slot)) = (other_city_tokened, slot) {
                                new.used = true;
                                new.city_hex_id = h.clone();
                                let city = &mut self.hexes[hi].tile.cities[ci];
                                while city.tokens.len() <= slot {
                                    city.tokens.push(None);
                                }
                                city.tokens[slot] = Some(new.clone());
                            }
                        }
                        used.push(new);
                        out.push(Some(h.clone()));
                    }
                    None => {
                        unused.push(new);
                        out.push(None);
                    }
                }
            }
        }
        let limit = self.fam17().limit_tokens_after_merger as usize;
        if used.len() > limit {
            return err("Used token above limit");
        }
        let mut all = used;
        all.extend(unused);
        all.truncate(limit);
        self.corporations[si].tokens = all;
        // @game.graph.clear_graph_for(surviving)
        self.g1817_ruby_graph_clear(Some(surviving));
        // a reset corporation's old token list is spent
        for o in others {
            if o.ends_with("@old") {
                self.ma17m().old_tokens.retain(|t| &t.corporation_id != o);
            }
        }
        self.clear_graph_cache();
        Ok(out)
    }

    // -- reset_corporation ---------------------------------------------------

    /// Game::Base#reset_corporation: the corporation's certificates leave
    /// play, its companies close, it leaves the market, and a fresh
    /// unstarted corporation takes its place (a 100% certificate in its
    /// treasury, appended to `@_shares`; one free token; no cash, trains or
    /// loans).
    pub(crate) fn g1817_reset_corporation(&mut self, corp: &str) {
        // tokens still waiting for a reduction keep the old object's name
        let pending = self.ma17().removing_tokens.as_ref().map_or(false, |(_, o)| o.iter().any(|x| x == corp));
        let ci = self.g1817_ci(corp);
        if pending {
            let old = format!("{corp}@old");
            for h in &mut self.hexes {
                for c in &mut h.tile.cities {
                    for t in c.tokens.iter_mut().flatten() {
                        if t.corporation_id == corp {
                            t.corporation_id = old.clone();
                        }
                    }
                }
            }
            let mut toks: Vec<Token> = self.corporations[ci].tokens.clone();
            for t in &mut toks {
                t.corporation_id = old.clone();
            }
            self.ma17m().old_tokens.extend(toks);
            if let Some((_, others)) = self.ma17m().removing_tokens.as_mut() {
                for x in others.iter_mut() {
                    if x == corp {
                        *x = old.clone();
                    }
                }
            }
        } else {
            for h in &mut self.hexes {
                for c in &mut h.tile.cities {
                    for t in c.tokens.iter_mut() {
                        if t.as_ref().map_or(false, |x| x.corporation_id == corp) {
                            *t = None;
                        }
                    }
                }
            }
        }
        // certificates
        {
            let sp = &mut self.g17m().shares;
            sp.all.retain(|s| s.corp != corp);
            sp.holders.remove(corp);
        }
        // companies close
        for co in self.g1817_corp_companies(corp) {
            self.g1817_close_company(&co);
        }
        // off the market
        if let Some(at) = self.g1817_at(corp) {
            self.g17m().market.remove_corp(corp, at);
        }
        // the fresh corporation
        let def = self.title_def().corporations().into_iter().find(|c| c.sym == corp).expect("1817 corporation");
        self.g17m().shares.add_corporation(corp, def.shares);
        self.g17m().corps.insert(
            corp.to_string(),
            super::CorpSt { max_ownership_percent: def.max_ownership_percent as i32, ..super::CorpSt::default() },
        );
        // trains still held (the bank's liquidation) stay with the old object
        let old = format!("{corp}@old");
        let left: Vec<crate::entities::Train> = std::mem::take(&mut self.corporations[ci].trains)
            .into_iter()
            .map(|mut t| {
                t.owner = EntityId::corporation(&old);
                t
            })
            .collect();
        self.g17m().ghost_trains.extend(left);
        let c = &mut self.corporations[ci];
        c.cash = 0;
        c.floated = false;
        c.closed = false;
        c.tokens = def.token_prices.iter().map(|&p| Token::new(corp.to_string(), p)).collect();
        // a new corporation object: no cached graph answers of its own
        self.g17().rb_tokens.remove(corp);
        self.g17().rb_routes.remove(corp);
        self.g17().rb_graphs.remove(corp);
        self.clear_graph_cache();
    }

    // -- migrate_shares --------------------------------------------------------

    /// G1817#migrate_shares (a 5 + 5 merger): the survivor converts to 10
    /// shares; each 20% (or −20%) of the other becomes two 10%s (shorts
    /// −10%) of the survivor, its normal certificates first, then new ones
    /// above index 9; the largest holder presides (ties: the survivor's
    /// president, else the nearest seat); shorts cancel against their
    /// holder's 10% shares.
    pub(crate) fn g1817_migrate_shares(&mut self, corp: &str, other: &str) -> Result<(), GameError> {
        let mut new_shares: Vec<u32> = self.g1817_convert(corp)?;
        let sp = &self.g17().shares;
        let shares: Vec<(i32, EntityId)> =
            sp.of_corp(other).into_iter().map(|i| (sp.all[i].percent, sp.all[i].owner.clone())).collect();
        let mut highest = sp.max_index(corp).unwrap_or(0).max(9);
        let me_other = EntityId::corporation(other);
        let me = EntityId::corporation(corp);
        for (pct, owner) in shares {
            let entity = if owner == me_other { me.clone() } else { owner };
            for _ in 0..(pct / 20).abs() {
                if pct > 0 {
                    if !new_shares.is_empty() {
                        let idx = new_shares.remove(0);
                        let i = self.g17().shares.find(corp, idx).expect("new share");
                        self.g17m().shares.transfer(i, &entity);
                    } else {
                        highest += 1;
                        self.g1817_add_new_share(corp, highest, 10, entity.clone(), true);
                    }
                } else {
                    highest += 1;
                    self.g1817_add_new_share(corp, highest, -10, entity.clone(), false);
                }
            }
        }
        let holders = self.g17().shares.player_share_holders(corp);
        let max = holders.iter().map(|x| x.1).max().unwrap_or(0);
        if max < 20 {
            return err("At least one player must have more than 20% to allow a merge");
        }
        let majority: Vec<u32> = holders.iter().filter(|x| x.1 == max).map(|x| x.0).collect();
        let previous = self.g1817_corp_owner(corp);
        if !majority.iter().any(|&p| EntityId::player(p) == previous) {
            let pres_pct = self.g17().shares.presidents_percent(corp);
            let prev_pid = previous.player_id();
            let president = majority
                .iter()
                .copied()
                .filter(|&p| self.g1817_percent_of(&EntityId::player(p), corp) >= pres_pct)
                .min_by_key(|&p| self.g1817_distance(prev_pid, p));
            if let Some(p) = president {
                let pe = EntityId::player(p);
                if let Some(c) = self.g17m().corps.get_mut(corp) {
                    c.owner = pe.clone();
                }
                let pres_share = self
                    .g1817_shares_of(&previous, corp)
                    .into_iter()
                    .find(|&i| self.g1817_share(corp, i).map_or(false, |s| s.president));
                if let Some(ps) = pres_share {
                    self.g1817_change_president(corp, ps, &previous, &pe);
                }
            }
        }
        // consolidate shorts with their holder's 10% shares (the pool too)
        let mut owners: Vec<EntityId> = Vec::new();
        for i in self.g17().shares.of_corp(corp) {
            let o = self.g17().shares.all[i].owner.clone();
            if !owners.contains(&o) {
                owners.push(o);
            }
        }
        for owner in owners {
            loop {
                let list = self.g1817_shares_of(&owner, corp);
                let has_short = list.iter().any(|&i| self.g1817_share(corp, i).map_or(false, |s| s.percent < 0));
                let ten = list.iter().copied().find(|&i| self.g1817_share(corp, i).map_or(false, |s| s.percent == 10));
                match (has_short, ten) {
                    (true, Some(t)) => self.g1817_unshort(&owner, corp, t),
                    _ => break,
                }
            }
        }
        Ok(())
    }
}
