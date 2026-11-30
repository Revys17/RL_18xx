//! The ability system at run time (Ruby `Engine::Ability::Base` and its
//! subclasses' state, `Game::Base#abilities` with `ability_right_type?`,
//! `ability_right_owner?`, `ability_usable_this_or?`,
//! `ability_right_time?`, `ability_usable?`, `ability_blocking_step`, and
//! `Corporation#all_abilities`), over the family's ability tables
//! (`abilities.rs`). docs/RUST_PORT_1817_1871_1846.md §8.2 mechanism 2.
//!
//! An ability is named by its owner (a company or a corporation sym) and its
//! index in the owner's table ([`AbilRef`]). What Ruby keeps on the ability
//! object (`count`, `count_this_or`, `used?`, a tile lay's `laid_hexes`) is
//! [`AbilRt`] in `G1846State::abil`; a removed ability (`remove_ability`,
//! a closed company's `close!`) is gone for good (`removed_abilities`).

use serde::{Deserialize, Serialize};

use crate::entities::EntityId;
use crate::game::BaseGame;

use super::abilities::AbilityDef;
use super::{RoundKind, Step};

/// One ability: its owner (a company or a corporation sym) and its index in
/// the owner's table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AbilRef {
    pub owner: String,
    pub company: bool,
    pub idx: usize,
    pub def: &'static AbilityDef,
}

/// Ruby's per-ability state.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AbilRt {
    /// `@count` (None: no count); starts at the def's count.
    pub count: Option<i32>,
    pub count_this_or: u32,
    pub used: bool,
    /// TileLay#laid_hexes.
    pub laid_hexes: Vec<String>,
}

pub(crate) fn abil_key(owner: &str, idx: usize) -> String {
    format!("{owner}#{idx}")
}

/// `Ability#passive` (`passive.nil? ? @when.empty? : passive`).
pub(crate) fn passive(a: &AbilityDef) -> bool {
    a.passive || a.when.is_empty()
}

impl BaseGame {
    /// The abilities of one owner still held (`@abilities`).
    pub(crate) fn g1846_own_abilities(&self, owner: &str, company: bool) -> Vec<AbilRef> {
        let fam = self.fam46();
        if company {
            if let Some(i) = self.g1846_co_idx(owner) {
                if self.companies[i].closed {
                    return Vec::new();
                }
            }
        }
        let table = if company { fam.company_abilities_of(owner) } else { fam.corporation_abilities_of(owner) };
        let st = self.g46();
        table
            .iter()
            .enumerate()
            .filter(|(i, _)| !st.removed_abilities.iter().any(|(e, j)| e == owner && j == i))
            .map(|(idx, def)| AbilRef { owner: owner.to_string(), company, idx, def })
            .collect()
    }

    /// `entity.all_abilities`: a company's own; a corporation's companies'
    /// (in the order it bought them) then its own (no 1846 company has an
    /// `owning_player` ability, so the president's companies add none).
    pub(crate) fn g1846_all_abilities(&self, ent: &super::Ent) -> Vec<AbilRef> {
        match ent {
            super::Ent::Company(c) => self.g1846_own_abilities(c, true),
            super::Ent::Corp(c) => {
                let mut v = Vec::new();
                for co in self.g1846_corp_companies(c) {
                    v.extend(self.g1846_own_abilities(&co, true));
                }
                if !self.g46().minors.iter().any(|m| m == c) {
                    v.extend(self.g1846_own_abilities(c, false));
                }
                v
            }
            super::Ent::Player(_) => Vec::new(),
        }
    }

    /// `Corporation#companies` (the companies it owns, in purchase order).
    pub(crate) fn g1846_corp_companies(&self, corp: &str) -> Vec<String> {
        self.g46().corp_companies.get(corp).cloned().unwrap_or_default()
    }

    pub(crate) fn g1846_abil_rt(&self, a: &AbilRef) -> AbilRt {
        self.g46()
            .abil
            .get(&abil_key(&a.owner, a.idx))
            .cloned()
            .unwrap_or_else(|| AbilRt { count: a.def.count.map(|c| c as i32), ..AbilRt::default() })
    }

    fn g1846_abil_rt_mut(&mut self, a: &AbilRef) -> &mut AbilRt {
        let def_count = a.def.count.map(|c| c as i32);
        self.g46m()
            .abil
            .entry(abil_key(&a.owner, a.idx))
            .or_insert_with(|| AbilRt { count: def_count, ..AbilRt::default() })
    }

    /// The ability's `@count` now.
    pub(crate) fn g1846_abil_count(&self, a: &AbilRef) -> Option<i32> {
        self.g1846_abil_rt(a).count
    }

    /// The ability owner's owner (a company's owner; a corporation's
    /// president, the share pool in receivership).
    fn g1846_abil_owner_owner(&self, a: &AbilRef) -> EntityId {
        if a.company {
            self.g1846_co_idx(&a.owner).map_or_else(EntityId::none, |i| self.companies[i].owner.clone())
        } else {
            self.g1846_corp_owner(&a.owner)
        }
    }

    /// `ability.corporation` (Ownable): the owning corporation, or the
    /// corporation itself.
    pub(crate) fn g1846_abil_corporation(&self, a: &AbilRef) -> Option<String> {
        if a.company {
            self.g1846_abil_owner_owner(a).corp_sym().map(str::to_string)
        } else {
            Some(a.owner.clone())
        }
    }

    /// `ability.player`.
    fn g1846_abil_player(&self, a: &AbilRef) -> Option<u32> {
        let o = self.g1846_abil_owner_owner(a);
        if let Some(p) = o.player_id() {
            return Some(p);
        }
        // a corporation's player (its president)
        o.corp_sym().and_then(|c| self.g1846_corp_owner(c).player_id())
    }

    /// `ability_right_owner?(ability.owner, ability)`.
    fn g1846_abil_right_owner(&self, a: &AbilRef) -> bool {
        let oo = self.g1846_abil_owner_owner(a);
        match a.def.owner_type {
            "player" => oo.is_none() || oo.is_player(),
            "corporation" => oo.is_corporation() && !self.g46().minors.iter().any(|m| Some(m.as_str()) == oo.corp_sym()),
            _ => true,
        }
    }

    /// `ability_usable_this_or?`.
    fn g1846_abil_usable_this_or(&self, a: &AbilRef) -> bool {
        match a.def.count_per_or {
            None => true,
            Some(n) => self.g1846_abil_rt(a).count_this_or < n,
        }
    }

    /// `ability_usable?`: a token ability is usable while one of its hexes
    /// holds no token of its corporation.
    fn g1846_abil_usable(&self, a: &AbilRef) -> bool {
        if a.def.kind != "token" || a.def.hexes.is_empty() {
            return true;
        }
        let Some(corp) = self.g1846_abil_corporation(a) else { return true };
        let ci = self.g1846_ci(&corp);
        let tokened: Vec<&str> =
            self.corporations[ci].tokens.iter().filter(|t| t.used).map(|t| t.city_hex_id.as_str()).collect();
        a.def.hexes.iter().any(|h| !tokened.contains(h))
    }

    /// Ruby `step.type` of a step class.
    pub(crate) fn g1846_step_type(s: Step) -> &'static str {
        match s {
            Step::DraftDistribution => "draft_distribution",
            Step::DiscardTrain => "discard_train",
            Step::Assign => "assign",
            Step::BuySellParShares => "buy_sell_par_shares",
            Step::Bankrupt => "bankrupt",
            Step::SpecialToken => "special_token",
            Step::SpecialTrack => "special_track",
            Step::BuyCompany | Step::BuyCompanyBlocks => "buy_company",
            Step::IssueShares => "issue_shares",
            Step::TrackAndToken => "track_and_token",
            Step::Route => "route",
            Step::Dividend => "dividend",
            Step::BuyTrain => "buy_train",
        }
    }

    /// `ability_blocking_step`: the first step that is a Tracker
    /// (TrackAndToken, SpecialTrack), Route, Dividend or BuyTrain, not
    /// passed, active and `blocks?`.
    pub(crate) fn g1846_ability_blocking_step(&self) -> Option<Step> {
        let r = self.r46();
        for (i, s) in r.steps.iter().enumerate() {
            if !matches!(s, Step::TrackAndToken | Step::SpecialTrack | Step::Route | Step::Dividend | Step::BuyTrain) {
                continue;
            }
            if r.passed[i] || !self.g1846_step_active(i) || !self.g1846_step_blocks(i) {
                continue;
            }
            return Some(*s);
        }
        None
    }

    /// G1846#ability_time_is_or_start?: `active_step.is_a?(G1846::Step::Assign)`
    /// (the memoized active step) or the operating round's start.
    pub(crate) fn g1846_or_start_time(&self) -> bool {
        if let Some(i) = self.g1846_active_step() {
            if self.r46().steps[i] == Step::Assign {
                return true;
            }
        }
        self.r46().kind == RoundKind::Operating && self.r46().at_start
    }

    /// `ability_right_time?(ability, time, on_phase, passive_ok, strict_time)`.
    fn g1846_abil_right_time(
        &self,
        a: &AbilRef,
        time: &[&str],
        on_phase: Option<&str>,
        passive_ok: bool,
        strict_time: bool,
    ) -> bool {
        if !a.def.on_phase.is_empty() && !matches!(on_phase, Some(p) if p == "any" || p == a.def.on_phase) {
            return false;
        }
        if time.contains(&"any") || a.def.when.contains(&"any") {
            return true;
        }
        let passive = passive(a.def);
        if passive && !passive_ok {
            return false;
        }
        if passive && a.def.when.is_empty() {
            return true;
        }
        let current_step = self.g1846_ability_blocking_step();
        let current_step_name = current_step.map(BaseGame::g1846_step_type);
        let times: Vec<&str> =
            time.iter().map(|t| if *t == "%current_step%" { current_step_name.unwrap_or("") } else { *t }).collect();
        let (to_check, default): (Vec<&str>, bool) = if times.is_empty() {
            (a.def.when.to_vec(), false)
        } else {
            let v: Vec<&str> = a.def.when.iter().copied().filter(|w| times.contains(w)).collect();
            if !v.is_empty() && !strict_time {
                return true;
            }
            (v, true)
        };
        let r = self.r46();
        let operating = r.kind == RoundKind::Operating;
        let stock = r.kind == RoundKind::Stock;
        let current_operator = if operating { r.oper.current_operator.clone() } else { None };
        to_check.iter().any(|w| {
            if Some(*w) == current_step_name {
                let corp = self.g1846_abil_corporation(a);
                return (operating && current_operator.is_some() && current_operator == corp)
                    || (stock && self.g1846_stock_current_player().is_some()
                        && self.g1846_stock_current_player() == self.g1846_abil_player(a));
            }
            match *w {
                "owning_corp_or_turn" => {
                    operating
                        && self.g1846_abil_corporation_owned(a)
                        && current_operator.is_some()
                        && current_operator == self.g1846_abil_corporation(a)
                }
                "owning_player_or_turn" | "owning_player_track" | "owning_player_token" | "owning_player_sr_turn" => {
                    // no 1846 ability has these times
                    false
                }
                "or_between_turns" => operating && !r.oper.current_operator_acted,
                "or_start" => self.g1846_or_start_time(),
                "stock_round" => stock,
                _ => default,
            }
        })
    }

    /// `corporation_owned_ability?`.
    fn g1846_abil_corporation_owned(&self, a: &AbilRef) -> bool {
        if !a.company {
            return !self.g46().minors.iter().any(|m| m == &a.owner);
        }
        let oo = self.g1846_abil_owner_owner(a);
        oo.is_corporation() && !self.g46().minors.iter().any(|m| Some(m.as_str()) == oo.corp_sym())
    }

    /// The stock round's current player (`@round.current_entity`).
    fn g1846_stock_current_player(&self) -> Option<u32> {
        let i = self.g1846_active_step()?;
        match self.g1846_step_current_entity(i)? {
            super::Ent::Player(p) => Some(p),
            _ => None,
        }
    }

    /// `Game::Base#abilities(entity, type, time:, on_phase:, passive_ok:,
    /// strict_time:)` as a list (Ruby answers nil / one / a list).
    pub(crate) fn g1846_abilities_ex(
        &self,
        ent: &super::Ent,
        kind: Option<&str>,
        time: &[&str],
        on_phase: Option<&str>,
        passive_ok: bool,
        strict_time: bool,
    ) -> Vec<AbilRef> {
        self.g1846_all_abilities(ent)
            .into_iter()
            .filter(|a| kind.map_or(true, |k| a.def.kind == k))
            .filter(|a| self.g1846_abil_right_owner(a))
            .filter(|a| self.g1846_abil_usable_this_or(a))
            .filter(|a| self.g1846_abil_right_time(a, time, on_phase, passive_ok, strict_time))
            .filter(|a| self.g1846_abil_usable(a))
            .collect()
    }

    /// `abilities(entity, type)` with the defaults (no time, passive ok,
    /// strict time).
    pub(crate) fn g1846_abilities(&self, ent: &super::Ent, kind: &str) -> Vec<AbilRef> {
        self.g1846_abilities_ex(ent, Some(kind), &[], None, true, true)
    }

    /// `abilities(entity, type)&.first` for a company.
    pub(crate) fn g1846_company_ability(&self, co: &str, kind: &str) -> Option<AbilRef> {
        self.g1846_abilities(&super::Ent::Company(co.to_string()), kind).into_iter().next()
    }

    /// `owner.remove_ability(ability)` (with its teardown).
    pub(crate) fn g1846_remove_ability(&mut self, a: &AbilRef) {
        if self.g46().removed_abilities.iter().any(|(e, j)| e == &a.owner && *j == a.idx) {
            return;
        }
        self.g46m().removed_abilities.push((a.owner.clone(), a.idx));
        if a.def.kind == "reservation" {
            // Reservation#teardown: the reservation's city on the hex's
            // current tile forgets its owner (the slot becomes nil)
            self.g1846_teardown_reservation(&a.owner, a.def);
        }
        // BlocksHexes#teardown: the tile's blocker (no state here)
    }

    /// `ability.use!` (TileLay#use! returns early once its count is 0): used,
    /// one more this OR (`count_per_or`), the count down and the ability
    /// removed at zero (`remove_when_used_up`).
    pub(crate) fn g1846_use_ability(&mut self, a: &AbilRef) {
        let rt = self.g1846_abil_rt(a);
        if a.def.kind == "tile_lay" && rt.count.map_or(false, |c| c <= 0) {
            return;
        }
        let per_or = a.def.count_per_or.is_some();
        let remove = {
            let m = self.g1846_abil_rt_mut(a);
            m.used = true;
            if per_or {
                m.count_this_or += 1;
            }
            match m.count.as_mut() {
                Some(c) => {
                    *c -= 1;
                    *c <= 0
                }
                None => false,
            }
        };
        if remove {
            self.g1846_remove_ability(a);
        }
    }

    /// `remove_ability_when(time)` of an entity: every ability whose
    /// `remove` is `time` goes.
    pub(crate) fn g1846_remove_ability_when(&mut self, owner: &str, company: bool, time: &str) {
        for a in self.g1846_own_abilities(owner, company) {
            if a.def.remove == time {
                self.g1846_remove_ability(&a);
            }
        }
    }

    /// `reset_ability_count_this_or!` of every corporation, minor and
    /// company (no 1846 ability has `use_across_ors: false`).
    pub(crate) fn g1846_reset_ability_count_this_or(&mut self) {
        for rt in self.g46m().abil.values_mut() {
            rt.count_this_or = 0;
        }
    }
}
