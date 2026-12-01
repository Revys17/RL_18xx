//! Generated 1846 games (docs/SITE_ENGINE_RS_1846.md §8.4): walks through the site layer as players at the site's ids,
//! every move taken from the site's own menus (what a Rust page offers) or from Ruby's whole set (`RULES`:
//! cross-player deals a bot or an Opal page could post), posted the way a Rust page posts it (`SiteGame::act`: the
//! authority's check, the router's run, the programs' auto actions and the receivership's automatic run made here)
//! and written as site JSON, for the site's Ruby to judge move by move and for the replay check: the written game
//! must replay to the same key.

use super::super::game::SiteGame;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

/// The optional-rule sets of 1846 (none, `first_ed`, `second_ed_co`; the two are mutually exclusive).
pub fn rule_sets() -> Vec<Vec<&'static str>> {
    vec![vec![], vec!["first_ed"], vec!["second_ed_co"]]
}

/// One generated game: `players` (3-5), `rules`, `seed`; at most `max_moves` moves; `busy` the share of picks that
/// aren't a pass; `rules_policy`: pick from Ruby's set (else the site's menus); `steady`: keep corporations running
/// (trains bought, runs paid) so walks reach the late game and its bankruptcies and receiverships.
pub fn generate_with(players: usize, rules: &[&str], seed: u64, max_moves: usize, busy: f64, rules_policy: bool, steady: bool) -> Value {
    let mut rng = StdRng::seed_from_u64(seed);
    let ps: Vec<Value> = (1..=players).map(|i| json!({"id": i, "name": format!("Player {i}")})).collect();
    let base = json!({"id": format!("gen-{seed}"), "title": "1846", "description": "generated (engine-rs)", "status": "active",
        "players": ps, "settings": {"optional_rules": rules, "seed": seed}, "actions": []});
    let mut g = SiteGame::load(&base).expect("the 1846 game loads");
    g.site_log = false;
    let mut refused: Vec<Value> = Vec::new();
    let mut dead_end: Option<String> = None;
    let mut moves_made = 0usize;
    let mut cross = 0usize;
    let mut held = 0usize;
    let mut now = 1_700_000_000i64;
    while moves_made < max_moves && !g.finished() {
        let acting: Vec<u32> = super::menu_players(&g);
        // (action, range, cross-player, held back, the poster)
        let mut offered: Vec<(Value, Option<(i32, i32, i32)>, bool, bool, Option<u32>)> = Vec::new();
        let rng_range = |r: &Value| -> Option<(i32, i32, i32)> {
            r.get("min").map(|_| (r["min"].as_i64().unwrap_or(0) as i32, r["max"].as_i64().unwrap_or(0) as i32, r["step"].as_i64().unwrap_or(1) as i32))
        };
        if rules_policy {
            let (own, left) = super::menu::offers(&mut g);
            for o in own {
                offered.push((o.action.clone(), o.m.price.map(|r| (r.lo, r.hi, r.step)), false, o.held, acting.first().copied()));
            }
            for o in left {
                offered.push((o.action.clone(), o.m.price.map(|r| (r.lo, r.hi, r.step)), true, o.held, acting.first().copied()));
            }
        } else {
            for pid in &acting {
                let m = super::menu::menu(&mut g, *pid);
                for x in m.get("moves").and_then(Value::as_array).cloned().unwrap_or_default() {
                    let h = x.get("heldBack").and_then(Value::as_bool).unwrap_or(false);
                    offered.push((x["action"].clone(), rng_range(&x["range"]), false, h, Some(*pid)));
                }
            }
        }
        if offered.is_empty() {
            if super::receivership_run(&g.game).is_some() {
                // (only a game stored before the automatic run stands here: a chat message makes it)
                now += 7;
                let _ = g.act(&json!({"type": "message", "entity": 1, "entity_type": "player", "message": "run", "created_at": now}));
                continue;
            }
            let (_, left) = super::menu::offers(&mut g);
            dead_end = Some(super::act::dead_end(!left.is_empty()));
            break;
        }
        let non_pass: Vec<usize> = (0..offered.len()).filter(|&i| offered[i].0["type"] != "pass").collect();
        let mut order: Vec<usize> = if !non_pass.is_empty() && rng.gen_bool(busy) { non_pass.clone() } else { (0..offered.len()).collect() };
        if steady {
            if let Some(i) = steady_pick(&g, &offered, &mut rng) {
                order = vec![i];
            }
        }
        let mut done = false;
        for _ in 0..order.len().min(8) {
            let k = rng.gen_range(0..order.len());
            let i = order.swap_remove(k);
            let (mut a, range, is_cross, is_held, poster) = offered[i].clone();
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
                    held += is_held as usize;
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
    let receivership_runs = g
        .raw
        .iter()
        .flat_map(|a| a.get("auto_actions").and_then(Value::as_array).cloned().unwrap_or_default())
        .filter(|x| x.get("type").and_then(Value::as_str) == Some("run_routes"))
        .count();
    let mut out = g.meta.clone();
    out["actions"] = json!(g.raw);
    out["status"] = json!(if g.finished() { "finished" } else { "active" });
    out["generated"] = json!({"title": "1846", "seed": seed, "players": players, "rules": rules, "policy": if rules_policy { "rules" } else { "restricted" },
        "moves": moves_made, "cross": cross, "heldBack": held, "receivershipRuns": receivership_runs, "finished": g.finished(), "phase": g.game.phase.name,
        "refused": refused, "deadEnd": dead_end, "endReason": g.end_reason(), "stopped": g.stopped.as_ref().map(|s| s.message.clone()),
        "rubyDeadEnds": g.game.g46().ruby_dead_ends, "key": super::super::shadow::key_now(&mut g)});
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

/// The steady pick: corporations kept alive so walks reach the late game (trains bought when a corporation has none,
/// few sales, routes run and mostly paid out); None: any move.
fn steady_pick(g: &SiteGame, offered: &[(Value, Option<(i32, i32, i32)>, bool, bool, Option<u32>)], rng: &mut StdRng) -> Option<usize> {
    use crate::g1846::RoundKind;
    let idx = |t: &str| -> Vec<usize> { (0..offered.len()).filter(|&i| offered[i].0["type"] == t).collect() };
    let chance = |kind: &str, p: f64, rng: &mut StdRng| -> Option<usize> {
        let xs = idx(kind);
        (!xs.is_empty() && rng.gen_bool(p)).then(|| xs[rng.gen_range(0..xs.len())])
    };
    let pass = idx("pass").first().copied();
    let (_, _, ent) = super::active(&g.game)?;
    match g.game.r46().kind {
        RoundKind::Draft => chance("bid", 0.9, rng).or(pass),
        RoundKind::Stock => {
            for (k, p) in [("par", 0.5), ("buy_shares", 0.5), ("sell_shares", 0.05)] {
                if let Some(i) = chance(k, p, rng) {
                    return Some(i);
                }
            }
            pass
        }
        RoundKind::Operating => {
            for k in ["run_routes", "discard_train"] {
                if let Some(i) = chance(k, 1.0, rng) {
                    return Some(i);
                }
            }
            let divs = idx("dividend");
            if !divs.is_empty() {
                let want = if rng.gen_bool(0.7) { "payout" } else if rng.gen_bool(0.5) { "half" } else { "withhold" };
                return divs.iter().copied().find(|&i| offered[i].0["kind"] == want).or(divs.first().copied());
            }
            let trainless = match &ent {
                crate::g1846::Ent::Corp(c) => g.game.corp_idx.get(c.as_str()).is_some_and(|&ci| g.game.corporations[ci].trains.is_empty()),
                _ => false,
            };
            let trains = idx("buy_train");
            if !trains.is_empty() && (trainless || rng.gen_bool(0.3)) {
                return trains.iter().copied().min_by_key(|&i| offered[i].2 as i32 * 10_000 + offered[i].1.map(|r| r.0).or(offered[i].0["price"].as_i64().map(|x| x as i32)).unwrap_or(0));
            }
            for (k, p) in [("assign", 0.5), ("lay_tile", 0.7), ("place_token", 0.6), ("buy_company", 0.3), ("sell_shares", 0.1), ("buy_shares", 0.1)] {
                if let Some(i) = chance(k, p, rng) {
                    return Some(i);
                }
            }
            pass.or_else(|| chance("bankrupt", 1.0, rng))
        }
    }
}
