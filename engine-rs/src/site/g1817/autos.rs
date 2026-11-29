//! Ruby's auto actions in 1817 (docs/SITE_ENGINE_RS_1817.md): after every move Ruby's `process_action` runs
//! `round.auto_actions` (the active step's `auto_actions(current_entity)`) until there are none. G1817 has no step
//! auto actions of its own, only the Programmer's (`available_programmed_actions`: ProgramMergerPass,
//! ProgramBuyShares, ProgramSharePass):
//!
//! | Ruby | Here |
//! |---|---|
//! | `BuySellParShares` (Engine::Step::Programmer): `activate_program_share_pass`, `activate_program_buy_shares`, with G1817's `normal_pass?` (no auction, no winning bid), `action_is_shenanigan?` ('Short bought') and `corporation_secure_percent` 60 | `stock_programs` |
//! | `Conversion` and `Acquire` (Engine::Step::ProgrammerMergerPass): `activate_program_merger_pass` -- 'disable_others' once another corporation has converted / been acquired (`others_acted?`), then a pass for the step's `merger_auto_pass_entity` when the program's `corporations_by_round[MR / AR]` names it | `merger_pass` |
//!
//! Reasons are Ruby's strings word for word (they are stored). `created_at` of every auto action is the time the move
//! was made.

use super::super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1817::{Ent, RoundKind, Step};
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Value};

fn pass(entity: Value, entity_type: &str, now: i64) -> Value {
    json!({"type": "pass", "entity": entity, "entity_type": entity_type, "created_at": now})
}

fn disable(pid: u32, reason: &str, now: i64) -> Value {
    json!({"type": "program_disable", "entity": pid, "entity_type": "player", "created_at": now, "reason": reason})
}

/// Ruby's `round.auto_actions` now (empty: none).
pub fn auto_actions(g: &mut SiteGame, now: i64) -> Vec<Value> {
    let Some((_, step, ent)) = super::active(&g.game) else { return Vec::new() };
    match (step, &ent) {
        (Step::BuySellParShares, Ent::Player(p)) => {
            let site = g.site_id(*p);
            stock_programs(g, site, now)
        }
        (Step::Conversion, Ent::Corp(c)) => {
            let c = c.clone();
            merger_pass(g, &ent, Some(c), RoundKind::Merger, now)
        }
        (Step::Acquire, _) => {
            let offer = g.game.ma17().offer.clone();
            merger_pass(g, &ent, offer, RoundKind::Acquisition, now)
        }
        _ => Vec::new(),
    }
}

/// ProgrammerMergerPass#activate_program_merger_pass for the step's current entity (its player's programs): the
/// program is disabled when 'disable_others' is set and another corporation has converted (Conversion: the round's
/// `converts`) or been acquired (Acquire: `acquired`) since, unless the program is the game's last action; else a pass
/// for the step's `merger_auto_pass_entity` (Conversion: the corporation; Acquire: the corporation offered) when the
/// program names it for the round.
fn merger_pass(g: &mut SiteGame, ent: &Ent, pass_entity: Option<String>, kind: RoundKind, now: i64) -> Vec<Value> {
    let Some(seat) = super::acting_for(&g.game, ent) else { return Vec::new() };
    let pid = g.site_id(seat);
    let Some(list) = g.programs.get(&pid).cloned() else { return Vec::new() };
    let meta = g.program_meta.get(&pid).cloned().unwrap_or((None, 0));
    let ma = g.game.ma17();
    let others_acted = match kind {
        RoundKind::Merger => !ma.converts.is_empty(),
        _ => !ma.acquired.is_empty(),
    };
    let short = super::short_of(kind);
    let mut out = Vec::new();
    for prog in list {
        if prog.get("type").and_then(Value::as_str) != Some("program_merger_pass") {
            continue;
        }
        let disable_others = prog.get("options").and_then(Value::as_array).is_some_and(|o| o.iter().any(|x| x.as_str() == Some("disable_others")));
        // (`@game.actions.last != program`: the program itself is the last action while its own auto actions run)
        let just_enabled = meta.0.is_some() && meta.0 == Some(g.current_action_id);
        if !just_enabled && disable_others && others_acted {
            out.push(disable(pid, "Other players have acted and requested to stop", now));
            continue;
        }
        let Some(pe) = pass_entity.as_deref() else { continue };
        let names = prog.pointer(&format!("/corporations_by_round/{short}")).and_then(Value::as_array).cloned().unwrap_or_default();
        if names.iter().any(|x| x.as_str() == Some(pe)) {
            // Action::Pass.new(entity): the step's current entity (Conversion: the corporation; Acquire: the offer's owner)
            match ent {
                Ent::Player(p) => out.push(pass(json!(g.site_id(*p)), "player", now)),
                Ent::Corp(c) => out.push(pass(json!(c), "corporation", now)),
                Ent::Company(c) => out.push(pass(json!(c), "company", now)),
            }
        }
    }
    out
}

/// The current player's program's auto actions in the stock round (BuySellParShares' Programmer, G1817's).
fn stock_programs(g: &mut SiteGame, pid: u32, now: i64) -> Vec<Value> {
    let Some(list) = g.programs.get(&pid).cloned() else { return Vec::new() };
    let seat = g.seat(pid);
    let acts = super::ruby_actions(&g.game);
    // G1817 normal_pass?: no corporation auction and no winning bid waiting for its size or subsidiaries
    let normal_pass = {
        let st = &g.game.r17().stock;
        st.auctioning.is_none() && st.winning_bid.is_none()
    };
    let mut out = Vec::new();
    for prog in list {
        match prog.get("type").and_then(Value::as_str) {
            Some("program_share_pass") => {
                if !acts.iter().any(|t| t == "pass") || !normal_pass {
                    continue;
                }
                let unconditional = prog.get("unconditional").and_then(Value::as_bool).unwrap_or(false);
                let reason = if unconditional { None } else { super::super::programs::should_stop_1817(g, pid, None) };
                match reason {
                    Some(r) => out.push(disable(pid, &r, now)),
                    None => out.push(pass(json!(pid), "player", now)),
                }
            }
            Some("program_buy_shares") => {
                let corp = prog.get("corporation").and_then(Value::as_str).unwrap_or("").to_string();
                let Some(&ci) = g.game.corp_idx.get(corp.as_str()) else { continue };
                let until = prog.get("until_condition").cloned().unwrap_or(Value::Null);
                let floated = g.game.corporations[ci].floated;
                let finished = if until.as_str() == Some("float") {
                    floated.then(|| format!("{corp} is floated"))
                } else {
                    let n = until.as_f64().or_else(|| until.as_str().and_then(|x| x.parse().ok())).unwrap_or(f64::MAX);
                    let sp = g.game.g17().shares.share_percent(&corp);
                    let mine = if sp == 0 { 0.0 } else { g.game.g1817_percent_of(&EntityId::player(seat), &corp) as f64 / sp as f64 };
                    let us = match &until {
                        Value::String(x) => x.clone(),
                        o => o.to_string(),
                    };
                    (mine >= n).then(|| format!("{us} share(s) bought in {corp}, end condition met"))
                };
                if let Some(r) = finished {
                    out.push(disable(pid, &r, now));
                    if prog.get("auto_pass_after").and_then(Value::as_bool).unwrap_or(false) {
                        out.push(json!({"type": "program_share_pass", "entity": pid, "entity_type": "player", "created_at": now,
                                        "unconditional": false, "indefinite": false}));
                    }
                    continue;
                }
                if acts.iter().any(|t| t == "buy_shares") {
                    let from_market = prog.get("from_market").and_then(Value::as_bool).unwrap_or(false);
                    let source = if from_market { "market" } else { "Treasury" };
                    let cands = buy_candidates(g, seat, &corp, from_market);
                    if cands.is_empty() {
                        out.push(disable(pid, &format!("Cannot buy {corp} from {source}"), now));
                        continue;
                    }
                    let mut pcts: Vec<u32> = cands.iter().map(|x| x.1).collect();
                    pcts.sort();
                    pcts.dedup();
                    if pcts.len() != 1 {
                        out.push(disable(pid, &format!("Shares of different sizes exist, cannot auto buy {corp} from {source}"), now));
                        continue;
                    }
                    let share = cands[0].clone();
                    if let Some(r) = super::super::programs::should_stop_1817(g, pid, Some(&share)) {
                        out.push(disable(pid, &r, now));
                        continue;
                    }
                    out.push(json!({"type": "buy_shares", "entity": pid, "entity_type": "player", "created_at": now,
                                    "shares": [share.0], "percent": share.1}));
                } else if g.game.g1817_bought() && acts.iter().any(|t| t == "pass") {
                    if until.as_str() == Some("float") && floated {
                        continue;
                    }
                    out.push(pass(json!(pid), "player", now));
                }
            }
            _ => {}
        }
    }
    out
}

/// The shares a buy program may take (Ruby: the treasury's or the market's shares the player can buy, by percent):
/// the generator's buys of that corporation from that source.
fn buy_candidates(g: &mut SiteGame, seat: u32, corp: &str, from_market: bool) -> Vec<(String, u32)> {
    let moves = g.game.g1817_legal_moves_with(CrossPlayerPolicy::RULES);
    let mut out: Vec<(String, u32)> = Vec::new();
    for mv in &moves {
        let crate::actions::Action::BuyShares { corporation_sym, entity_id, percent, .. } = &mv.action else { continue };
        if corporation_sym != corp || entity_id != &seat.to_string() {
            continue;
        }
        let Some(id) = mv.shares.first() else { continue };
        let idx = id.rsplit_once('_').and_then(|(_, i)| i.parse::<u32>().ok());
        let in_market = idx.and_then(|i| g.game.g1817_share(corp, i)).is_some_and(|s| s.owner.is_market());
        if in_market == from_market && !out.iter().any(|x| x.0 == *id) {
            out.push((id.clone(), *percent as u32));
        }
    }
    out
}
