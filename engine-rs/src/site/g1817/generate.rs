//! Generated 1817 games (docs/SITE_ENGINE_RS_1817.md): walks through the site layer as players at the site's ids,
//! every move taken from the site's own menus (`CrossPlayerPolicy::RESTRICTED`, what a Rust page offers, and the moves
//! out of turn a player may interject) or from Ruby's whole set (`RULES`: cross-player deals a bot or an Opal page
//! could post), posted the way a Rust page posts it (`SiteGame::act`: the authority's check, the router's run, the
//! programs' auto actions made here) and written as site JSON, for the site's Ruby to judge move by move and for the
//! replay check: the written game must replay to the same key.

use super::super::game::SiteGame;
use crate::title::CrossPlayerPolicy;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

/// The optional-rule combinations of 1817 (every subset of the four).
pub fn rule_sets() -> Vec<Vec<&'static str>> {
    let all = ["short_squeeze", "five_shorts", "modern_trains", "volatility"];
    (0..16u32).map(|m| all.iter().enumerate().filter(|(i, _)| m & (1 << i) != 0).map(|(_, r)| *r).collect()).collect()
}

/// One generated game: `players` (3-6), `rules`, `seed`; at most `max_moves` moves; `busy` the share of picks that
/// aren't a pass; `rules_policy`: pick from Ruby's set (else the site's menus); `interject` the chance a move out of
/// turn is played where one is offered.
pub fn generate(players: usize, rules: &[&str], seed: u64, max_moves: usize, busy: f64, rules_policy: bool, interject: f64) -> Value {
    generate_with(players, rules, seed, max_moves, busy, rules_policy, interject, false)
}

/// `generate` with `steady` picks: a corporation without a train buys one when it can, a pass that liquidates is
/// avoided when another move is open, and a dividend is paid out (longer games: every round, mergers and
/// acquisitions, the late phases).
#[allow(clippy::too_many_arguments)]
pub fn generate_with(players: usize, rules: &[&str], seed: u64, max_moves: usize, busy: f64, rules_policy: bool, interject: f64, steady: bool) -> Value {
    let mut rng = StdRng::seed_from_u64(seed);
    let ps: Vec<Value> = (1..=players).map(|i| json!({"id": i, "name": format!("Player {i}")})).collect();
    let base = json!({"id": format!("gen-{seed}"), "title": "1817", "description": "generated (engine-rs)", "status": "active",
        "players": ps, "settings": {"optional_rules": rules, "seed": seed}, "actions": []});
    let mut g = SiteGame::load(&base).expect("the 1817 game loads");
    g.site_log = false;
    let mut refused: Vec<Value> = Vec::new();
    let mut dead_end: Option<String> = None;
    let mut moves_made = 0usize;
    let (mut cross, mut oot_played) = (0usize, 0usize);
    let mut now = 1_700_000_000i64;
    while moves_made < max_moves && !g.finished() {
        let acting: Vec<u32> = super::menu_player(&g).into_iter().collect();
        // (action, range, cross-player, out of turn, the poster)
        let mut offered: Vec<(Value, Option<(i32, i32, i32)>, bool, bool, Option<u32>)> = Vec::new();
        let rng_range = |r: &Value| -> Option<(i32, i32, i32)> {
            r.get("min").map(|_| (r["min"].as_i64().unwrap_or(0) as i32, r["max"].as_i64().unwrap_or(0) as i32, r["step"].as_i64().unwrap_or(1) as i32))
        };
        if rules_policy {
            let own = super::menu::offers(&mut g, CrossPlayerPolicy::RESTRICTED);
            let all = super::menu::offers(&mut g, CrossPlayerPolicy::RULES);
            for o in all {
                let is_cross = !own.iter().any(|x| x.action == o.action);
                offered.push((o.action.clone(), o.m.price.map(|r| (r.lo, r.hi, r.step)), is_cross, false, acting.first().copied()));
            }
        } else {
            for pid in &acting {
                let m = super::menu::menu(&mut g, *pid);
                for x in m.get("moves").and_then(Value::as_array).cloned().unwrap_or_default() {
                    if x.get("outOfTurn").and_then(Value::as_bool) == Some(true) {
                        continue;
                    }
                    offered.push((x["action"].clone(), rng_range(&x["range"]), false, false, Some(*pid)));
                }
            }
        }
        // moves out of turn, sometimes
        if interject > 0.0 && rng.gen_bool(interject) {
            let oot = if rules_policy { super::act::out_of_turn(&mut g, CrossPlayerPolicy::RULES) } else { super::act::out_of_turn_offered(&mut g) };
            if !oot.is_empty() {
                offered.clear();
                for (p, m, w) in oot {
                    offered.push((w, m.price.map(|r| (r.lo, r.hi, r.step)), false, true, Some(p)));
                }
            }
        }
        if offered.is_empty() {
            let rules_left = !super::menu::offers(&mut g, CrossPlayerPolicy::RULES).is_empty();
            dead_end = Some(super::act::dead_end(&mut g, rules_left));
            break;
        }
        let non_pass: Vec<usize> = (0..offered.len()).filter(|&i| offered[i].0["type"] != "pass").collect();
        let mut order: Vec<usize> = if !non_pass.is_empty() && rng.gen_bool(busy) { non_pass.clone() } else { (0..offered.len()).collect() };
        if steady {
            if let Some(i) = steady_pick(&mut g, &offered, &mut rng) {
                order = vec![i];
            }
        }
        let mut done = false;
        for _ in 0..order.len().min(8) {
            let k = rng.gen_range(0..order.len());
            let i = order.swap_remove(k);
            let (mut a, range, is_cross, is_oot, poster) = offered[i].clone();
            if a["type"] == "run_routes" {
                a = super::menu::auto_route(&mut g)["action"].clone();
                if a.is_null() {
                    continue;
                }
            }
            if let Some((lo, hi, step)) = range {
                let steps = ((hi - lo) / step.max(1)).max(0);
                let k = if rng.gen_bool(0.85) { rng.gen_range(0..=steps.min(4)) } else { rng.gen_range(0..=steps) };
                a["price"] = json!(lo + k * step.max(1));
            }
            now += 7;
            a["created_at"] = json!(now);
            match g.act(&a) {
                Ok((mut posted, _)) => {
                    if let Some(p) = poster {
                        posted["user"] = json!(p);
                    }
                    if let Some(last) = g.raw.last_mut() {
                        *last = posted;
                    }
                    cross += is_cross as usize;
                    oot_played += is_oot as usize;
                    done = true;
                    break;
                }
                Err(e) => {
                    if refused.len() < 20 {
                        refused.push(json!({"at": g.current_action_id, "action": a, "error": e}));
                    }
                }
            }
        }
        if !done {
            break;
        }
        moves_made += 1;
    }
    let mut out = g.meta.clone();
    out["actions"] = json!(g.raw);
    out["status"] = json!(if g.finished() { "finished" } else { "active" });
    out["generated"] = json!({"title": "1817", "seed": seed, "players": players, "rules": rules, "policy": if rules_policy { "rules" } else { "restricted" },
        "moves": moves_made, "cross": cross, "outOfTurn": oot_played, "finished": g.finished(), "phase": g.game.phase.name, "refused": refused,
        "deadEnd": dead_end, "endReason": g.end_reason(), "stopped": g.stopped.as_ref().map(|s| s.message.clone()),
        "key": super::super::shadow::key_now(&mut g)});
    out
}

/// A generated game replayed from its JSON: whether it ends where the walk ended (the same key).
pub fn replays(game: &Value) -> Result<(), String> {
    let mut g = SiteGame::load(game)?;
    g.site_log = false;
    g.run_to(None);
    if let Some(s) = &g.stopped {
        return Err(format!("stopped at {}: {}", s.action_id, s.message));
    }
    let key = super::super::shadow::key_now(&mut g);
    if key != game["generated"]["key"] {
        return Err("the replayed key differs from the walk's".into());
    }
    Ok(())
}

/// The steady pick (scripts/g1817_fuzz.py `pick_steady`, simplified): companies kept alive so that walks reach the
/// late game and the merger and acquisition rounds' decisions come up: trains bought when a corporation has none, few
/// shorts and sales, routes run and mostly paid out, the rounds' decisions at fixed odds. None: any move.
fn steady_pick(g: &mut SiteGame, offered: &[(Value, Option<(i32, i32, i32)>, bool, bool, Option<u32>)], rng: &mut StdRng) -> Option<usize> {
    use crate::g1817::{RoundKind, Step};
    let idx = |t: &str| -> Vec<usize> { (0..offered.len()).filter(|&i| offered[i].0["type"] == t).collect() };
    let mut chance = |kind: &str, p: f64, rng: &mut StdRng| -> Option<usize> {
        let xs = idx(kind);
        (!xs.is_empty() && rng.gen_bool(p)).then(|| xs[rng.gen_range(0..xs.len())])
    };
    let pass = idx("pass").first().copied();
    let (_, step, ent) = super::active(&g.game)?;
    let kind = g.game.r17().kind;
    match kind {
        RoundKind::Auction => chance("bid", 0.45, rng).or(pass),
        RoundKind::Stock => {
            for k in ["choose", "place_token"] {
                if let Some(i) = chance(k, 1.0, rng) {
                    return Some(i);
                }
            }
            if let Some(i) = chance("assign", 0.6, rng) {
                return Some(i);
            }
            for (k, p) in [("bid", 0.35), ("buy_shares", 0.45), ("short", 0.03), ("sell_shares", 0.04), ("take_loan", 0.04), ("payoff_loan", 0.35)] {
                if let Some(i) = chance(k, p, rng) {
                    return Some(i);
                }
            }
            pass
        }
        RoundKind::Operating => {
            if let Some(i) = chance("run_routes", 1.0, rng) {
                return Some(i);
            }
            let divs = idx("dividend");
            if !divs.is_empty() {
                let want = if rng.gen_bool(0.7) { "payout" } else if rng.gen_bool(0.5) { "half" } else { "withhold" };
                return divs.iter().copied().find(|&i| offered[i].0["kind"] == want).or(divs.first().copied());
            }
            if let Some(i) = chance("discard_train", 1.0, rng) {
                return Some(i);
            }
            if step == Step::CashCrisis {
                return chance("sell_shares", 1.0, rng).or(chance("bankrupt", 1.0, rng));
            }
            let trainless = match &ent {
                crate::g1817::Ent::Corp(c) => g.game.corp_idx.get(c.as_str()).is_some_and(|&ci| g.game.corporations[ci].trains.is_empty()),
                _ => false,
            };
            let trains = idx("buy_train");
            if !trains.is_empty() && (trainless || rng.gen_bool(0.3)) {
                // the cheapest train on offer
                return trains.iter().copied().min_by_key(|&i| offered[i].1.map(|r| r.0).or(offered[i].0["price"].as_i64().map(|x| x as i32)).unwrap_or(0));
            }
            if trainless && trains.is_empty() {
                if let Some(i) = chance("take_loan", 1.0, rng) {
                    return Some(i);
                }
            }
            for (k, p) in [("lay_tile", 0.7), ("place_token", 0.6), ("assign", 0.3), ("payoff_loan", 0.35)] {
                if let Some(i) = chance(k, p, rng) {
                    return Some(i);
                }
            }
            pass
        }
        RoundKind::Merger => {
            for (k, p) in [("remove_token", 1.0), ("discard_train", 1.0), ("convert", 0.35), ("merge", 0.3), ("buy_shares", 0.5), ("sell_shares", 0.04), ("take_loan", 0.5)] {
                if let Some(i) = chance(k, p, rng) {
                    return Some(i);
                }
            }
            pass
        }
        RoundKind::Acquisition => {
            for (k, p) in [("remove_token", 1.0), ("discard_train", 1.0), ("merge", 1.0), ("assign", 0.3), ("bid", 0.45), ("take_loan", 0.15), ("payoff_loan", 0.6), ("sell_shares", 1.0)] {
                if let Some(i) = chance(k, p, rng) {
                    return Some(i);
                }
            }
            pass.or_else(|| chance("bankrupt", 1.0, rng))
        }
    }
}
