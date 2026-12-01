//! The split (mechanisms B): G1871::Round::Stock's split state machine, the
//! SplitCorporation step, BuySellParSplitShares#process_split and
//! G1871#exchange_split_shares — docs/RUST_PORT_1817_1871_1846.md §13.
//!
//! A player who controls an ipoed town company (or branch) with 40% in its
//! president's hands and two tokens on the map may `split` it in their stock
//! round turn (`can_split?`, the Union Bank's owner for a company the Union
//! Bank presides: aa398538). The round then runs six choices (`choose`),
//! each the acting player's (`split_active_entities`):
//!
//! 1. **branch**: one of the branches not yet started (`available_splits`);
//!    with exactly one token to swap the swap is made at once (Ruby's
//!    nested `process_action(Choose)`: the engine's, never a record's);
//! 2. **tokens**: one of the parent's placed tokens off its home hex
//!    (`split_token_choices`, by its index in the parent's tokens) is
//!    replaced by the branch's next token (`Token#swap!`, then the parent's
//!    token destroyed); "done" once the branch has a token; with no token
//!    left to swap the step moves on, and with one par price left it is
//!    picked at once (nested, the engine's);
//! 3. **par** (a market cell id): the branch parred, into the tranches,
//!    the shares exchanged (`exchange_split_shares`: the parent becomes
//!    `:incremental`; its president's first two plain shares go to its
//!    treasury for the branch's president's certificate; every holder in
//!    `@players` order, the Union Bank last, and then the market, gives up
//!    half (rounded down) of its plain shares' count for as many branch
//!    shares; the branch gets its par times the branch shares left in the
//!    market), the branch ipoed;
//! 4. **trains**: the parent's trains one by one ("done" ends; the last
//!    train ends it);
//! 5. **money**: an amount 0 .. the parent's cash;
//! 6. **Hunslet**: "yes" / "no" when the parent owns the Hunslet (else
//!    skipped).
//!
//! The split ends the player's turn (`next_entity!`). Ruby's leniencies the
//! site never sends are refused here, with Ruby's reading noted: a branch
//! that is not available (Ruby would start any corporation), a token that is
//! not one of the choices or not placed, a train that is not the parent's
//! (Ruby would take any train in the game from its owner without removing
//! it there), a par cell that is not a par price (taken, noted, as `par`).

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::pool::Bundle;
use super::shares::ub_id;
use super::stock::TurnAct;
use super::{err, Ent, PEIR};

/// Ruby's split states (G1871::Round::Stock SPLIT_*).
pub const SPLIT_NONE: u8 = 0;
pub const SPLIT_PICK_BRANCH: u8 = 1;
pub const SPLIT_PICK_TOKENS: u8 = 2;
pub const SPLIT_PICK_PAR: u8 = 3;
pub const SPLIT_PICK_TRAINS: u8 = 4;
pub const SPLIT_PICK_MONEY: u8 = 5;
pub const SPLIT_PICK_HUNSLET: u8 = 6;

/// The Hunslet Steam Engine.
pub const HSE: &str = "HSE";

impl BaseGame {
    /// `@round.split_active?`.
    pub(crate) fn g1871_split_active(&self) -> bool {
        self.r71().split > SPLIT_NONE
    }

    /// `split_active_entities[0]`: the player acting for the split
    /// corporation (`acting_for_entity`).
    pub(crate) fn g1871_split_player(&self) -> Option<u32> {
        let corp = self.r71().split_corporation.as_ref()?;
        let owner = self.g71().corps.get(corp)?.owner.clone();
        self.g1871_acting_for(&owner)
    }

    /// G1871#available_splits: the branches not started (by `@corporations`
    /// order).
    pub(crate) fn g1871_available_splits(&self) -> Vec<String> {
        let st = self.g71();
        st.corporations
            .iter()
            .filter(|c| st.corps.get(*c).map_or(false, |cs| !cs.ipoed && cs.full_name.contains("Branch")))
            .cloned()
            .collect()
    }

    /// G1871#split_token_choices: none with fewer than two tokens placed;
    /// else the placed tokens off the home hex, as indices into the
    /// corporation's tokens.
    pub(crate) fn g1871_split_token_choices(&self, corp: &str) -> Vec<usize> {
        let c = &self.corporations[self.g1871_ci(corp)];
        let placed: Vec<usize> = (0..c.tokens.len()).filter(|&i| c.tokens[i].used && !c.tokens[i].city_hex_id.is_empty()).collect();
        if placed.len() < 2 {
            return Vec::new();
        }
        let home = self.g1871_home(corp);
        placed.into_iter().filter(|&i| home.is_empty() || c.tokens[i].city_hex_id != home).collect()
    }

    /// The SplitCorporation step's `actions(entity)`.
    pub(crate) fn g1871_split_step_actions(&self, ent: &Ent) -> Vec<&'static str> {
        match self.g1871_split_player() {
            Some(p) if *ent == Ent::Player(p) => vec!["choose"],
            _ => Vec::new(),
        }
    }

    /// BuySellParSplitShares#process_split.
    pub(crate) fn g1871_process_split(&mut self, pid: u32, corp: &str) -> Result<(), GameError> {
        let corp = if corp == "mainline" {
            self.g1871_mainline()
        } else if corp == "shortline" {
            self.g1871_shortline()
        } else {
            corp.to_string()
        };
        if !self.g71().corps.contains_key(&corp) || !self.g1871_can_split(&corp, pid) {
            return err(format!("{corp} cannot be split"));
        }
        self.r71m().pass_order.retain(|&p| p != pid);
        self.g1871_unpass_player(pid);
        // split_start
        {
            let r = self.r71m();
            r.split_corporation = Some(corp.clone());
            r.split_branch = None;
        }
        self.g1871_split_next()?;
        // track_action
        self.r71m().last_to_act = Some(pid);
        self.r71m().stock.current_actions.push(TurnAct::Split { corp });
        Ok(())
    }

    /// `split_next`: the next state; past the Hunslet the split is done and
    /// the round moves on (`next_entity!`).
    fn g1871_split_next(&mut self) -> Result<(), GameError> {
        self.r71m().split += 1;
        if self.r71().split <= SPLIT_PICK_HUNSLET {
            return Ok(());
        }
        self.r71m().split = SPLIT_NONE;
        self.g1871_stock_next_entity()
    }

    /// A nested `@round.process_action(Choose(current_entity, choice))`.
    fn g1871_split_auto_choose(&mut self, choice: String) -> Result<(), GameError> {
        let Some(pid) = self.g1871_split_player() else { return err("1871: the split has no player") };
        let a = Action::Choose { entity_id: pid.to_string(), choice };
        self.g1871_round_process(&a)
    }

    /// SplitCorporation#process_choose (`split_process_choose`).
    pub(crate) fn g1871_split_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Action::Choose { choice, .. } = action else {
            return err(format!("SplitCorporation cannot process {}", action.action_type()));
        };
        if self.g1871_split_player().map(Ent::Player) != Some(ent.clone()) {
            return err("1871: not the splitting player");
        }
        let parent = self.r71().split_corporation.clone().unwrap_or_default();
        match self.r71().split {
            SPLIT_PICK_BRANCH => {
                if !self.g1871_available_splits().contains(choice) {
                    // (Ruby would start any corporation the id names)
                    return err(format!("1871: {choice} is not an available branch"));
                }
                self.g1871_split_pick_branch(&parent, choice)
            }
            SPLIT_PICK_TOKENS => {
                if choice == "done" {
                    let branch = self.r71().split_branch.clone().unwrap_or_default();
                    let used = self.corporations[self.g1871_ci(&branch)].tokens.first().map_or(false, |t| t.used);
                    if !used {
                        return err(format!("{branch} must swap at least one token"));
                    }
                    return self.g1871_split_next();
                }
                let idx: usize = choice.parse().map_err(|_| GameError::new(format!("1871: bad token choice {choice}")))?;
                if !self.g1871_split_token_choices(&parent).contains(&idx) {
                    // (Ruby would swap any token of the parent's the index names)
                    return err(format!("1871: token {idx} of {parent} is not a split choice"));
                }
                self.g1871_split_pick_tokens(&parent, idx)
            }
            SPLIT_PICK_PAR => {
                let Some(at) = self.g71().market.by_id(choice) else {
                    return err(format!("1871: no market cell {choice}"));
                };
                if !self.g71().market.cell(at).map_or(false, |c| c.can_par()) {
                    self.g1871_record_leniency(format!("the split's branch parred at a cell that is no par price ({choice})"));
                }
                self.g1871_split_pick_par(&parent, at)
            }
            SPLIT_PICK_TRAINS => {
                if choice == "done" {
                    return self.g1871_split_next();
                }
                let pi = self.g1871_ci(&parent);
                let Some(k) = self.corporations[pi].trains.iter().position(|t| t.id == *choice) else {
                    // (Ruby would take any train in the game)
                    return err(format!("1871: {choice} is not one of {parent}'s trains"));
                };
                let branch = self.r71().split_branch.clone().unwrap_or_default();
                let mut t = self.corporations[pi].trains.remove(k);
                t.owner = EntityId::corporation(&branch);
                let bi = self.g1871_ci(&branch);
                self.corporations[bi].trains.push(t);
                if self.corporations[pi].trains.is_empty() {
                    self.g1871_split_next()?;
                }
                Ok(())
            }
            SPLIT_PICK_MONEY => {
                let amount: i64 = choice.trim().parse().map_err(|_| GameError::new(format!("1871: bad amount {choice}")))?;
                let pi = self.g1871_ci(&parent);
                if amount < 0 || amount > self.corporations[pi].cash as i64 {
                    return err(format!("{} does not have ${amount} in cash", parent));
                }
                let branch = self.r71().split_branch.clone().unwrap_or_default();
                if amount != 0 {
                    self.g1871_spend(&EntityId::corporation(&parent), &EntityId::corporation(&branch), amount as i32, None)?;
                }
                if !self.g1871_corp_owns_company(&parent, HSE) {
                    self.g1871_split_next()?;
                }
                self.g1871_split_next()
            }
            SPLIT_PICK_HUNSLET => {
                if choice == "yes" {
                    let branch = self.r71().split_branch.clone().unwrap_or_default();
                    if let Some(i) = self.g1871_co_idx(HSE) {
                        self.companies[i].owner = EntityId::corporation(&branch);
                    }
                    let st = self.g71m();
                    if let Some(v) = st.corp_companies.get_mut(&parent) {
                        v.retain(|c| c != HSE);
                    }
                    st.corp_companies.entry(branch).or_default().push(HSE.to_string());
                }
                self.g1871_split_next()
            }
            s => err(format!("1871: no split choice in state {s}")),
        }
    }

    /// Whether a corporation owns a company (`Corporation#companies`).
    pub(crate) fn g1871_corp_owns_company(&self, corp: &str, co: &str) -> bool {
        self.g71().corp_companies.get(corp).map_or(false, |v| v.iter().any(|c| c == co))
    }

    /// `split_pick_branch`, then the single token's swap at once.
    fn g1871_split_pick_branch(&mut self, parent: &str, branch: &str) -> Result<(), GameError> {
        self.r71m().split_branch = Some(branch.to_string());
        self.g1871_split_next()?;
        let choices = self.g1871_split_token_choices(parent);
        if choices.len() == 1 {
            self.g1871_split_auto_choose(choices[0].to_string())?;
        }
        Ok(())
    }

    /// `split_pick_tokens(token)`: the parent's token swapped for the
    /// branch's next token (`Token#swap!`: off the city, then the branch's
    /// placed in `get_slot` when the city is tokenable for it), the parent's
    /// destroyed; with no choice left, the par (picked at once when one par
    /// price is left).
    fn g1871_split_pick_tokens(&mut self, parent: &str, idx: usize) -> Result<(), GameError> {
        let branch = self.r71().split_branch.clone().unwrap_or_default();
        let pi = self.g1871_ci(parent);
        let hex = self.corporations[pi].tokens[idx].city_hex_id.clone();
        let Some(&hi) = self.hex_idx.get(hex.as_str()) else { return err(format!("1871: no hex {hex}")) };
        // remove! (the parent's token out of its city)
        let mut ci_found = None;
        for (ci, city) in self.hexes[hi].tile.cities.iter_mut().enumerate() {
            if let Some(slot) = city.tokens.iter_mut().find(|t| t.as_ref().map_or(false, |t| t.corporation_id == parent)) {
                *slot = None;
                ci_found = Some(ci);
                break;
            }
        }
        // the branch's next token, placed if the city is tokenable for it
        let bi = self.g1871_ci(&branch);
        if let (Some(ci), Some(k)) = (ci_found, self.corporations[bi].tokens.iter().position(|t| !t.used)) {
            if self.g1871_city_tokenable(&branch, hi, ci, true) {
                let slot = self.g1871_get_slot(hi, ci, &branch).unwrap_or(0);
                self.corporations[bi].tokens[k].used = true;
                self.corporations[bi].tokens[k].city_hex_id = hex.clone();
                let tok = self.corporations[bi].tokens[k].clone();
                let city = &mut self.hexes[hi].tile.cities[ci];
                while city.tokens.len() <= slot {
                    city.tokens.push(None);
                }
                city.tokens[slot] = Some(tok);
            }
        }
        // destroy! (out of the parent's tokens)
        self.corporations[pi].tokens.remove(idx);
        if !self.g1871_split_token_choices(parent).is_empty() {
            return Ok(());
        }
        self.g1871_split_next()?;
        let pars = self.g71().market.par_prices.clone();
        if pars.len() == 1 {
            let id = self.g71().market.cell(pars[0]).map(|c| c.id()).unwrap_or_default();
            self.g1871_split_auto_choose(id)?;
        }
        Ok(())
    }

    /// `split_pick_par(share_price)`: `par_corporation` (on the market at
    /// once), `after_par` (the tranches), `exchange_split_shares`, ipoed.
    fn g1871_split_pick_par(&mut self, parent: &str, at: (usize, usize)) -> Result<(), GameError> {
        let branch = self.r71().split_branch.clone().unwrap_or_default();
        {
            let st = self.g71m();
            st.market.arrive(&branch, at);
            let cs = st.corps.get_mut(&branch).unwrap();
            cs.price = Some(at);
            cs.par = Some(at);
        }
        self.g1871_add_to_tranches(&branch);
        self.g1871_exchange_split_shares(parent, &branch)?;
        self.g71m().corps.get_mut(&branch).unwrap().ipoed = true;
        self.g1871_split_next()
    }

    /// G1871#exchange_split_shares(corporation, branch).
    pub(crate) fn g1871_exchange_split_shares(&mut self, parent: &str, branch: &str) -> Result<(), GameError> {
        if parent == PEIR {
            return err("1871: the PEIR cannot split");
        }
        self.g71m().corps.get_mut(parent).unwrap().capitalization = "incremental".to_string();
        let treasury = EntityId::corporation(parent);
        let owner = self.g71().corps[parent].owner.clone();
        // the president's first two plain shares for the branch's president's
        // certificate
        let plain = |g: &BaseGame, holder: &EntityId| -> Vec<usize> {
            g.g71().shares.shares_of(holder, parent).into_iter().filter(|&i| !g.g71().shares.all[i].president).collect()
        };
        for i in plain(self, &owner).into_iter().take(2) {
            self.g71m().shares.transfer(i, &treasury);
        }
        let market = EntityId::market();
        let bpres = self.g71().shares.shares_of(&market, branch).into_iter().find(|&i| self.g71().shares.all[i].president);
        let Some(bpres) = bpres else { return err(format!("1871: {branch}'s president's certificate is not in the market")) };
        self.g71m().shares.transfer(bpres, &owner);
        self.g71m().corps.get_mut(branch).unwrap().owner = owner.clone();
        // every holder in @players (the Union Bank last), then the market
        let mut holders: Vec<EntityId> = self.players.iter().map(|p| EntityId::player(p.id)).collect();
        holders.push(ub_id());
        for h in holders {
            let shares = plain(self, &h);
            let pct: i32 = shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
            let n = (pct / 10 / 2) as usize;
            if n == 0 {
                continue;
            }
            for &i in shares.iter().take(n) {
                self.g71m().shares.transfer(i, &treasury);
            }
            let bs: Vec<usize> = self.g71().shares.shares_of(&market, branch).into_iter().take(n).collect();
            for i in bs {
                self.g71m().shares.transfer(i, &h);
            }
        }
        let shares = self.g71().shares.shares_of(&market, parent);
        let pct: i32 = shares.iter().map(|&i| self.g71().shares.all[i].percent).sum();
        let n = (pct / 10 / 2) as usize;
        if n > 0 {
            for &i in shares.iter().take(n) {
                self.g71m().shares.transfer(i, &treasury);
            }
            let bs: Vec<usize> = self.g71().shares.shares_of(&market, branch).into_iter().take(n).collect();
            for i in bs {
                self.g71m().shares.transfer(i, &market);
            }
        }
        // the branch's partial capital: its par times the branch shares left in
        // the market
        let left = self.g71().shares.shares_of(&market, branch).len() as i32;
        let par = self.g1871_cell_price(self.g71().corps[branch].par).unwrap_or(0);
        let amount = par * left;
        if amount > 0 {
            self.g1871_spend(&EntityId::bank(), &EntityId::corporation(branch), amount, None)?;
        }
        Ok(())
    }

    /// The split's choices now (`@round.split_choices`), as the action's
    /// `choice` strings; the money state's is the range's ends.
    pub(crate) fn g1871_split_choices(&self) -> Vec<String> {
        let parent = self.r71().split_corporation.clone().unwrap_or_default();
        match self.r71().split {
            SPLIT_PICK_BRANCH => self.g1871_available_splits(),
            SPLIT_PICK_TOKENS => {
                let mut v: Vec<String> = self.g1871_split_token_choices(&parent).into_iter().map(|i| i.to_string()).collect();
                let branch = self.r71().split_branch.clone().unwrap_or_default();
                if self.corporations[self.g1871_ci(&branch)].tokens.first().map_or(false, |t| t.used) {
                    v.push("done".to_string());
                }
                v
            }
            SPLIT_PICK_PAR => {
                let m = &self.g71().market;
                m.par_prices.iter().filter_map(|&at| m.cell(at).map(|c| c.id())).collect()
            }
            SPLIT_PICK_TRAINS => {
                let mut v: Vec<String> = self.corporations[self.g1871_ci(&parent)].trains.iter().map(|t| t.id.clone()).collect();
                v.push("done".to_string());
                v
            }
            SPLIT_PICK_MONEY => vec!["0".to_string(), self.corporations[self.g1871_ci(&parent)].cash.to_string()],
            SPLIT_PICK_HUNSLET => vec!["yes".to_string(), "no".to_string()],
            _ => Vec::new(),
        }
    }
}

#[allow(dead_code)]
fn _bundle_unused(_: Bundle) {}
