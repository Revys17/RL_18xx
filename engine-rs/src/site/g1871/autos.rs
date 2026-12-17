//! The auto actions of a 1871 game (docs/SITE_ENGINE_RS_1871.md): after every move Ruby's `process_action` runs
//! `round.auto_actions` (the active step's `auto_actions(current_entity)`) until there are none. G1871 has no step
//! auto actions of its own (the auction's auto-pass and auto-offer and the split's auto-choices are made inside the
//! steps, by the engine, never stored), only the Programmer's, in the stock round's BuySellParSplitShares:
//!
//! | Ruby | Here |
//! |---|---|
//! | `activate_program_share_pass` (Base `normal_pass?`: always; `should_stop_applying_program` unless unconditional) | `stock_programs` |
//! | `activate_program_buy_shares` (G1871: `program.from_market = true` -- every share is bought from the market; a company not started disables the program at once, "<corp> has not been started yet", upstream c6f8bd434; `can_buy?` the player's; `floated?` or `percent_to_float` zero ends a "float" program) | `stock_programs` |
//!
//! Reasons are Ruby's strings word for word (they are stored). `created_at` of every auto action is the time the move
//! was made.

use super::super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1871::{Ent, Step};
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
        (Step::BuySellParSplitShares, Ent::Player(p)) => {
            let site = g.site_id(*p);
            stock_programs(g, site, now)
        }
        _ => Vec::new(),
    }
}

/// Ruby `entity.num_shares_of(corporation, ceil: false)` for a player.
fn shares_held(g: &SiteGame, seat: u32, corp: &str) -> f64 {
    let st = g.game.g71();
    let forced = st.corps.get(corp).and_then(|c| c.forced_share_percent);
    let sp = st.shares.share_percent_forced(corp, forced);
    if sp == 0 {
        return 0.0;
    }
    st.shares.percent_of(&EntityId::player(seat), corp) as f64 / sp as f64
}

/// The current player's program's auto actions in the stock round (BuySellParSplitShares' Programmer).
fn stock_programs(g: &mut SiteGame, pid: u32, now: i64) -> Vec<Value> {
    let Some(list) = g.programs.get(&pid).cloned() else { return Vec::new() };
    let seat = g.seat(pid);
    let acts = super::ruby_actions(&g.game);
    let mut out = Vec::new();
    for prog in list {
        match prog.get("type").and_then(Value::as_str) {
            Some("program_share_pass") => {
                // (Base normal_pass?: always)
                if !acts.iter().any(|t| t == "pass") {
                    continue;
                }
                let unconditional = prog.get("unconditional").and_then(Value::as_bool).unwrap_or(false);
                let reason = if unconditional { None } else { super::super::programs::should_stop_1871(g, pid, None, now) };
                match reason {
                    Some(r) => out.push(disable(pid, &r, now)),
                    None => out.push(pass(json!(pid), "player", now)),
                }
            }
            Some("program_buy_shares") => {
                let corp = prog.get("corporation").and_then(Value::as_str).unwrap_or("").to_string();
                if !g.game.corp_idx.contains_key(corp.as_str()) {
                    continue;
                }
                // (G1871#activate_program_buy_shares, upstream c6f8bd434 "[1871] Add support for auto-floating from
                // market", 2026-12-14: a company not started can't be bought from the market, so its program is
                // disabled before Base's end condition is looked at)
                if !g.game.g71().corps.get(&corp).map_or(false, |c| c.ipoed) {
                    out.push(disable(pid, &format!("{corp} has not been started yet"), now));
                    continue;
                }
                let until = prog.get("until_condition").cloned().unwrap_or(Value::Null);
                // (`floated?` or `percent_to_float.zero?`: the float condition now)
                let floated = g.game.g1871_floated_now(&corp);
                let finished = if until.as_str() == Some("float") {
                    floated.then(|| format!("{corp} is floated"))
                } else {
                    let n = until.as_f64().or_else(|| until.as_str().and_then(|x| x.parse().ok())).unwrap_or(f64::MAX);
                    let us = match &until {
                        Value::String(x) => x.clone(),
                        o => o.to_string(),
                    };
                    (shares_held(g, seat, &corp) >= n).then(|| format!("{us} share(s) bought in {corp}, end condition met"))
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
                    // (G1871#activate_program_buy_shares: from the market, always)
                    let cands = buy_candidates(g, seat, &corp);
                    if cands.is_empty() {
                        out.push(disable(pid, &format!("Cannot buy {corp} from market"), now));
                        continue;
                    }
                    let mut pcts: Vec<u32> = cands.iter().map(|x| x.1).collect();
                    pcts.sort();
                    pcts.dedup();
                    if pcts.len() != 1 {
                        out.push(disable(pid, &format!("Shares of different sizes exist, cannot auto buy {corp} from market"), now));
                        continue;
                    }
                    let share = cands[0].clone();
                    if let Some(r) = super::super::programs::should_stop_1871(g, pid, Some(&share), now) {
                        out.push(disable(pid, &r, now));
                        continue;
                    }
                    out.push(json!({"type": "buy_shares", "entity": pid, "entity_type": "player", "created_at": now,
                                    "shares": [share.0], "percent": share.1}));
                } else if g.game.g1871_bought() && acts.iter().any(|t| t == "pass") {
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

/// The shares a buy program may take: `@game.share_pool.shares_by_corporation[corporation]` (the market's
/// certificates of the corporation, in the pool's order) that the player `can_buy?` (`share.to_bundle`: one
/// certificate), with their percents.
fn buy_candidates(g: &mut SiteGame, seat: u32, corp: &str) -> Vec<(String, u32)> {
    let game = &g.game;
    let st = game.g71();
    let me = EntityId::player(seat);
    let mut out: Vec<(String, u32)> = Vec::new();
    for i in st.shares.shares_of(&EntityId::market(), corp) {
        let s = &st.shares.all[i];
        let b = crate::g1871::pool::Bundle { corp: corp.to_string(), shares: vec![i], percent: s.percent };
        if game.g1871_can_buy(&me, &b) {
            out.push((s.id(), s.percent as u32));
        }
    }
    out
}
