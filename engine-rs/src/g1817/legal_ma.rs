//! The merger and acquisition rounds' legal moves (the generic action-dict
//! shape of `legal.rs`).
//!
//! * Conversion: convert, merge (each mergeable corporation of the same
//!   president, under every policy: rules 7.1, both presidents must agree,
//!   and the site has no consent step -- Caleb's decision, 2026-12-01;
//!   before, only RESTRICTED left the others out), pass.
//! * PostConversion: buy the first treasury share, sell (the converted
//!   corporation's bundles), pass. PostConversionLoans: take_loan, pass.
//! * ReduceTokens: remove each token Ruby lets go.
//! * Acquire: offer (assign) or decline; a bid over the open range from the
//!   minimum to the bidder's maximum on the $10 grid, pass; the winner's
//!   `merge` into each corporation that can pay; the buyer's loans.
//! * The cash crisis and DiscardTrain as in the operating round.

use crate::actions::Action;
use crate::entities::EntityId;
use crate::game::BaseGame;
use crate::title::CrossPlayerPolicy;

use super::legal::{Move, PriceRange};
use super::{Ent, Step};

impl BaseGame {
    pub(crate) fn g1817_gen_ma(&self, bi: usize, ent: &Ent, policy: CrossPlayerPolicy, out: &mut Vec<Move>) {
        for i in 0..=bi {
            if !self.g1817_step_active(i) {
                continue;
            }
            let acts = self.g1817_step_actions(i, ent);
            if acts.is_empty() {
                continue;
            }
            let eid = ent.id();
            match self.r17().steps[i] {
                Step::ReduceTokens => {
                    let Some((surviving, others)) = self.ma17().removing_tokens.clone() else { continue };
                    for (hi, h) in self.hexes.iter().enumerate() {
                        if !self.g1817_reduce_available_hex(&surviving, &h.id) {
                            continue;
                        }
                        for (ci, c) in h.tile.cities.iter().enumerate() {
                            for (slot, t) in c.tokens.iter().enumerate() {
                                let Some(t) = t else { continue };
                                if t.corporation_id != surviving && !others.contains(&t.corporation_id) {
                                    continue;
                                }
                                out.push(Move::plain(Action::RemoveToken {
                                    entity_id: eid.clone(),
                                    hex_id: self.hexes[hi].id.clone(),
                                    city_index: ci as u8,
                                    slot: slot as u8,
                                }));
                            }
                        }
                    }
                }
                Step::DiscardTrain => {
                    let ci = self.g1817_ci(&eid);
                    for t in &self.corporations[ci].trains {
                        out.push(Move::plain(Action::DiscardTrain { entity_id: eid.clone(), train_name: t.id.clone() }));
                    }
                }
                Step::PostConversion => {
                    let Ent::Player(pid) = *ent else { continue };
                    let Some(conv) = self.ma17().converted.clone() else { continue };
                    if acts.contains(&"buy_shares") {
                        let me = EntityId::corporation(&conv);
                        if let Some(&first) = self.g1817_shares_of(&me, &conv).first() {
                            let pct = self.g1817_share(&conv, first).map_or(0, |s| s.percent);
                            let b = super::corp::Bundle { corp: conv.clone(), shares: vec![first], percent: pct };
                            out.push(self.g1817_share_move(&eid, &b, false));
                        }
                    }
                    if acts.contains(&"sell_shares") {
                        let me = EntityId::player(pid);
                        for b in self.g1817_bundles_for_corporation(&me, &conv) {
                            out.push(self.g1817_share_move(&eid, &b, true));
                        }
                    }
                    out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                }
                Step::PostConversionLoans => {
                    let loan = self.g17().loans.last().copied();
                    out.push(Move::plain(Action::TakeLoan { entity_id: eid.clone(), loan }));
                    out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                }
                Step::Conversion => {
                    if acts.contains(&"convert") {
                        out.push(Move::plain(Action::Convert { entity_id: eid.clone() }));
                    }
                    if acts.contains(&"merge") {
                        let pres = self.g1817_corp_owner(&eid);
                        for t in self.g1817_mergeable(&eid) {
                            // rules 7.1 (Caleb's decision, 2026-12-01): "The presidents of both companies in a
                            // merger must agree to the merger" -- the site has no consent step, so under every
                            // policy only a corporation of the same president (Ruby merges any; replay takes it)
                            if self.g1817_corp_owner(&t) != pres {
                                continue;
                            }
                            out.push(Move::plain(Action::Merge { entity_id: eid.clone(), corporation_sym: t }));
                        }
                    }
                    out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
                }
                Step::Acquire => self.g1817_gen_acquire(ent, &acts, out),
                Step::CashCrisis | Step::Bankrupt => {
                    let mut tmp = Vec::new();
                    self.g1817_gen_or(i, ent, policy, &mut tmp);
                    for m in tmp {
                        let t = m.action.action_type();
                        if (self.r17().steps[i] == Step::CashCrisis && t == "sell_shares")
                            || (self.r17().steps[i] == Step::Bankrupt && t == "bankrupt")
                        {
                            out.push(m);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn g1817_gen_acquire(&self, ent: &Ent, acts: &[&str], out: &mut Vec<Move>) {
        let eid = ent.id();
        let ma = self.ma17();
        if acts.contains(&"assign") {
            if let Some(o) = &ma.offer {
                out.push(Move::plain(Action::Assign { entity_id: eid.clone(), target: o.clone(), target_type: "corporation".into() }));
            }
            out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
            return;
        }
        if acts.contains(&"bid") {
            if let (Some(corp), Ent::Player(pid)) = (ma.auctioning.clone(), ent) {
                let min = self.g1817_acq_min_bid(&corp);
                let max = self.g1817_acq_max_bid(*pid, &corp);
                let hi = min + ((max - min).max(0) / 10) * 10;
                if max >= min {
                    out.push(Move {
                        action: Action::CorporationBid { entity_id: eid.clone(), corporation_sym: corp, price: min },
                        price: Some(PriceRange { lo: min, hi, step: 10 }),
                        shares: Vec::new(),
                    });
                }
            }
            out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
            return;
        }
        if acts.contains(&"take_loan") {
            let loan = self.g17().loans.last().copied();
            out.push(Move::plain(Action::TakeLoan { entity_id: eid.clone(), loan }));
            out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
            return;
        }
        if acts.contains(&"payoff_loan") {
            let loan = self.g17().corps.get(&eid).and_then(|c| c.loans.last().copied());
            out.push(Move::plain(Action::PayoffLoan { entity_id: eid.clone(), loan }));
            out.push(Move::plain(Action::Pass { entity_id: eid.clone() }));
            return;
        }
        if acts.contains(&"merge") {
            for c in self.g1817_acq_mergeable() {
                out.push(Move::plain(Action::Merge { entity_id: eid.clone(), corporation_sym: c }));
            }
        }
    }
}
