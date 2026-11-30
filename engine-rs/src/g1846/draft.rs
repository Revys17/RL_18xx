//! The draft: G1846::Step::DraftDistribution on Engine::Round::Draft
//! (reverse order), as Ruby plays it.
//!
//! - **The deck** (`setup`): `@game.companies.sort_by { @game.rand }` — one
//!   draw per company of `@companies` (the Pass cards too) in its order,
//!   made BEFORE `Game#setup` removes companies (which then leave the deck,
//!   keeping its order). `@draw_size` = players + 2.
//! - **A pick** (`bid {company}`, its price ignored): the chooser takes one
//!   of the top `@draw_size` cards (`available`). The rest of those cards are
//!   shuffled (`available.sort_by { rand }`, a draw per offered card, the
//!   chosen one included) and go to the bottom without the chosen one. The
//!   pick is blind (the log says "chooses a company") yet `company.owner` is
//!   set at once.
//! - **The last company** (`only_one_company?`: the deck holds one card and
//!   it is not a Pass card): `pass` lowers its price by $10 (`discount +=
//!   10`); when the price reaches `min_auction_price` (the minors' $80 / $60,
//!   $0 for the others) the NEXT player in turn order takes it.
//! - **The end** (`all_blank?`: fewer cards than `@draw_size`, all Pass
//!   cards; or the deck empty): each player's picks in order (the `@choices`
//!   hash's insertion order: players by their first pick) — a Pass card is
//!   dropped (no owner), a company is paid at its price (`min_bid`, if
//!   positive) to the bank and joins the player's companies, and a minor's
//!   company floats the minor with its treasury from the bank.
//!
//! Ruby's `spend` raises when a player's picks cost more than their cash
//! (only at the draft's end): such a final action is refused here as Ruby
//! refuses it (no recorded game reaches it; the port log lists it).

use serde::{Deserialize, Serialize};

use crate::actions::{Action, GameError};
use crate::entities::EntityId;
use crate::game::BaseGame;

use super::{err, Ent};

/// DraftDistribution's state (Ruby `@companies`, `@choices`, `@draw_size`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DraftSt {
    /// The deck, top first (Ruby step `@companies`).
    pub companies: Vec<String>,
    /// `@choices`: (player id, the companies chosen in order), in the
    /// Hash's insertion order.
    pub choices: Vec<(u32, Vec<String>)>,
    /// `@draw_size` (players + 2).
    pub draw_size: usize,
}

impl BaseGame {
    /// DraftDistribution#setup.
    pub(crate) fn g1846_draft_setup(&mut self) {
        let comps = self.g46().companies.clone();
        let draw_size = self.r46().entities.len() + 2;
        let st = self.g46m();
        let mut keyed: Vec<(u64, usize, String)> =
            comps.into_iter().enumerate().map(|(i, c)| (st.rng.next(), i, c)).collect();
        keyed.sort_by_key(|(r, i, _)| (*r, *i));
        st.round.draft = super::DraftSt {
            companies: keyed.into_iter().map(|(_, _, c)| c).collect(),
            choices: Vec::new(),
            draw_size,
        };
    }

    /// `blank?(company)`: a Pass card (`company.name.include?('Pass')`).
    pub(crate) fn g1846_draft_blank(&self, sym: &str) -> bool {
        self.g1846_company_name(sym).contains("Pass")
    }

    /// `available`: the top `@draw_size` cards.
    pub(crate) fn g1846_draft_available(&self) -> Vec<String> {
        let d = &self.r46().draft;
        d.companies.iter().take(d.draw_size).cloned().collect()
    }

    /// `all_blank?`.
    fn g1846_draft_all_blank(&self) -> bool {
        let d = &self.r46().draft;
        d.companies.len() < d.draw_size && self.g1846_draft_available().iter().all(|c| self.g1846_draft_blank(c))
    }

    /// `only_one_company?`.
    pub(crate) fn g1846_draft_only_one(&self) -> bool {
        let d = &self.r46().draft;
        d.companies.len() == 1 && !self.g1846_draft_blank(&d.companies[0])
    }

    /// `finished?`.
    pub(crate) fn g1846_draft_finished(&self) -> bool {
        self.g1846_draft_all_blank() || self.r46().draft.companies.is_empty()
    }

    /// `actions(entity)`: `bid` for the current player, `bid` and `pass`
    /// when one company is left.
    pub(crate) fn g1846_draft_actions(&self, ent: &Ent) -> Vec<&'static str> {
        if self.g1846_draft_finished() {
            return Vec::new();
        }
        if self.g1846_round_entity().as_ref() != Some(ent) {
            return Vec::new();
        }
        if self.g1846_draft_only_one() {
            vec!["bid", "pass"]
        } else {
            vec!["bid"]
        }
    }

    pub(crate) fn g1846_draft_process(&mut self, ent: &Ent, action: &Action) -> Result<(), GameError> {
        let Ent::Player(pid) = *ent else {
            return err("1846: only a player drafts");
        };
        match action {
            // process_bid: choose_company, next_entity_index!,
            // action_finalized (the bid's price is ignored)
            Action::Bid { company_sym, .. } => {
                self.g1846_draft_choose(pid, company_sym)?;
                self.g1846_next_entity_index();
                self.g1846_draft_finalized()
            }
            Action::Pass { .. } => self.g1846_draft_pass(),
            _ => err(format!("1846: DraftDistribution cannot process {}", action.action_type())),
        }
    }

    /// process_pass: the last company's price drops $10; at its floor the
    /// next player is forced to take it.
    fn g1846_draft_pass(&mut self) -> Result<(), GameError> {
        if !self.g1846_draft_only_one() {
            return err("Cannot pass");
        }
        let company = self.r46().draft.companies[0].clone();
        let i = self.g1846_co_idx(&company).ok_or_else(|| GameError::new(format!("1846: no company {company}")))?;
        self.companies[i].discount += 10;
        let new_price = self.g1846_min_bid(&company);
        self.g1846_next_entity_index();
        if new_price != self.g1846_min_auction_price(&company) {
            return Ok(());
        }
        let Some(Ent::Player(next)) = self.g1846_round_entity() else {
            return err("1846: no player to take the last company");
        };
        self.g1846_draft_choose(next, &company)?;
        self.g1846_draft_finalized()
    }

    /// choose_company(player, company).
    fn g1846_draft_choose(&mut self, pid: u32, company: &str) -> Result<(), GameError> {
        let available = self.g1846_draft_available();
        if !available.iter().any(|c| c == company) {
            return err(format!("Cannot choose {}", self.g1846_company_name(company)));
        }
        let only_one = self.g1846_draft_only_one();
        let st = self.g46m();
        let d = &mut st.round.draft;
        match d.choices.iter_mut().find(|(p, _)| *p == pid) {
            Some((_, v)) => v.push(company.to_string()),
            None => d.choices.push((pid, vec![company.to_string()])),
        }
        if only_one {
            d.companies.clear();
        } else {
            // @companies -= available; the offered cards sort_by { rand }
            // (a draw each, the chosen one included), the chosen one out,
            // the rest to the bottom.
            d.companies.retain(|c| !available.contains(c));
            let mut keyed: Vec<(u64, usize, String)> =
                available.into_iter().enumerate().map(|(i, c)| (st.rng.next(), i, c)).collect();
            keyed.sort_by_key(|(r, i, _)| (*r, *i));
            let d = &mut st.round.draft;
            d.companies.extend(keyed.into_iter().map(|(_, _, c)| c).filter(|c| c != company));
        }
        if let Some(i) = self.g1846_co_idx(company) {
            self.companies[i].owner = EntityId::player(pid);
        }
        Ok(())
    }

    /// action_finalized: once the draft is finished, every pick is settled.
    fn g1846_draft_finalized(&mut self) -> Result<(), GameError> {
        if !self.g1846_draft_finished() {
            return Ok(());
        }
        // @round.reset_entity_index!
        self.r46m().entity_index = 0;
        let choices = self.r46().draft.choices.clone();
        for (pid, comps) in choices {
            for c in comps {
                let Some(i) = self.g1846_co_idx(&c) else { continue };
                if self.g1846_draft_blank(&c) {
                    self.companies[i].owner = EntityId::none();
                    continue;
                }
                self.companies[i].owner = EntityId::player(pid);
                self.g46m().player_companies.entry(pid).or_default().push(c.clone());
                let price = self.g1846_min_bid(&c);
                if price > 0 {
                    // player.spend(price, @game.bank): Spender#check_cash
                    let cash = self.g1846_player_cash(pid);
                    if cash - price < 0 {
                        return err(format!("Player {pid} has {cash} and cannot spend {price}"));
                    }
                    self.g1846_player_mut(pid).cash -= price;
                    self.bank.cash += price;
                }
                self.g1846_float_minor(&c, pid);
            }
        }
        Ok(())
    }

    /// float_minor(company): the minor of the company's id gets an owner,
    /// its treasury from the bank, and floats.
    fn g1846_float_minor(&mut self, company: &str, pid: u32) {
        if !self.g46().minors.iter().any(|m| m == company) {
            return;
        }
        let treasury = self.g1846_company_treasury(company);
        let ci = self.g1846_ci(company);
        self.g1846_bank_spend(treasury);
        let c = &mut self.corporations[ci];
        c.cash += treasury;
        c.floated = true;
        c.owner_id = EntityId::player(pid);
        self.g46m().corps.entry(company.to_string()).or_default().owner = EntityId::player(pid);
    }

    /// `@bank.spend(amount, ...)`: the bank breaks (`check_cash`) when it
    /// cannot pay; the payment is made either way.
    pub(crate) fn g1846_bank_spend(&mut self, amount: i32) {
        if self.bank.cash - amount < 0 {
            self.bank_broken = true;
        }
        self.bank.cash -= amount;
    }

    /// Round::Base#next_entity_index!.
    pub(crate) fn g1846_next_entity_index(&mut self) {
        let r = self.r46m();
        if !r.entities.is_empty() {
            r.entity_index = (r.entity_index + 1) % r.entities.len();
        }
    }
}
