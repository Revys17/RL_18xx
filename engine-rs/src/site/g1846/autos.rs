//! The auto actions of a 1846 game (docs/SITE_ENGINE_RS_1846.md): after every move Ruby's `process_action` runs
//! `round.auto_actions` (the active step's `auto_actions(current_entity)`) until there are none. G1846 has no step
//! auto actions of its own, only the Programmer's; the site adds one of its own, the receivership's run:
//!
//! | Ruby / the site | Here |
//! |---|---|
//! | `BuySellParShares` (Engine::Step::Programmer): `activate_program_share_pass`, `activate_program_buy_shares` (Base `normal_pass?`, `action_is_shenanigan?`, `corporation_secure_percent` 50) | `stock_programs` |
//! | **The site's**: a corporation in receivership at its Route step runs the router's best run (Caleb's decision: no player is asked; Ruby lets any player post it) | `receivership_run`: the run as `act` stores it (`act::router_action`): Ruby's fields, `revenue_str`, `extra_revenue` / `subsidy` 0; entity the corporation |
//!
//! The withhold that follows a receivership's run (G1846 `Round::Operating#after_process`), its cheapest train
//! (`receivership_train_buy`), the minors' half pay and `Dividend#skip!`'s withholds are processed by the engine
//! inside the step, as Ruby's are: not auto actions. Reasons are Ruby's strings word for word (they are stored).
//! `created_at` of every auto action is the time the move was made.

use super::super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1846::{Ent, Step};
use serde_json::{json, Value};

fn pass(entity: Value, entity_type: &str, now: i64) -> Value {
    json!({"type": "pass", "entity": entity, "entity_type": entity_type, "created_at": now})
}

fn disable(pid: u32, reason: &str, now: i64) -> Value {
    json!({"type": "program_disable", "entity": pid, "entity_type": "player", "created_at": now, "reason": reason})
}

/// Ruby's `round.auto_actions` now, and the site's receivership run (empty: none).
pub fn auto_actions(g: &mut SiteGame, now: i64) -> Vec<Value> {
    if let Some(corp) = super::receivership_run(&g.game) {
        let mut a = super::act::router_action(g, &corp);
        if let Some(m) = a.as_object_mut() {
            m.remove("user");
            m.insert("created_at".into(), json!(now));
        }
        return vec![a];
    }
    let Some((_, step, ent)) = super::active(&g.game) else { return Vec::new() };
    match (step, &ent) {
        (Step::BuySellParShares, Ent::Player(p)) => {
            let site = g.site_id(*p);
            stock_programs(g, site, now)
        }
        _ => Vec::new(),
    }
}

/// Ruby `entity.num_shares_of(corporation, ceil: false)` for a player.
fn shares_held(g: &SiteGame, seat: u32, corp: &str) -> f64 {
    let sp = g.game.g46().shares.share_percent(corp);
    if sp == 0 {
        return 0.0;
    }
    g.game.g1846_percent_of(&EntityId::player(seat), corp) as f64 / sp as f64
}

/// The current player's program's auto actions in the stock round (BuySellParShares' Programmer).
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
                let reason = if unconditional { None } else { super::super::programs::should_stop_1846(g, pid, None, now) };
                match reason {
                    Some(r) => out.push(disable(pid, &r, now)),
                    None => out.push(pass(json!(pid), "player", now)),
                }
            }
            Some("program_buy_shares") => {
                let corp = prog.get("corporation").and_then(Value::as_str).unwrap_or("").to_string();
                let Some(&ci) = g.game.corp_idx.get(corp.as_str()) else { continue };
                let until = prog.get("until_condition").cloned().unwrap_or(Value::Null);
                // (1846: a parred corporation floats at once; `percent_to_float` is 0 once it has)
                let floated = g.game.corporations[ci].floated;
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
                    let from_market = prog.get("from_market").and_then(Value::as_bool).unwrap_or(false);
                    // (G1846#ipo_name: 'Treasury')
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
                    if let Some(r) = super::super::programs::should_stop_1846(g, pid, Some(&share), now) {
                        out.push(disable(pid, &r, now));
                        continue;
                    }
                    out.push(json!({"type": "buy_shares", "entity": pid, "entity_type": "player", "created_at": now,
                                    "shares": [share.0], "percent": share.1}));
                } else if g.game.g1846_bought() && acts.iter().any(|t| t == "pass") {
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
/// the generator's buys of that corporation from that source (its first certificate of each).
fn buy_candidates(g: &mut SiteGame, seat: u32, corp: &str, from_market: bool) -> Vec<(String, u32)> {
    let moves = g.game.g1846_legal_moves_with(crate::title::CrossPlayerPolicy::RULES);
    let mut out: Vec<(String, u32)> = Vec::new();
    for mv in &moves {
        let crate::actions::Action::BuyShares { corporation_sym, entity_id, percent, .. } = &mv.action else { continue };
        if corporation_sym != corp || entity_id != &seat.to_string() {
            continue;
        }
        let Some(id) = mv.shares.first() else { continue };
        let idx = id.rsplit_once('_').and_then(|(_, i)| i.parse::<u32>().ok());
        let share = idx.and_then(|i| g.game.g1846_share(corp, i));
        let in_market = share.is_some_and(|s| s.owner.is_market());
        // (the receivership's president's certificate is no program's buy)
        if share.is_some_and(|s| s.president) {
            continue;
        }
        if in_market == from_market && !out.iter().any(|x| x.0 == *id) {
            out.push((id.clone(), *percent as u32));
        }
    }
    out
}
