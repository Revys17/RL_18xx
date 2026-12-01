//! Generated 1871 games (docs/SITE_ENGINE_RS_1871.md §8.4): walks through the site layer as players at the site's ids,
//! every move taken from the site's own menus (what a Rust page offers) or from Ruby's whole set (`RULES`:
//! cross-player deals an Opal page could post), posted the way a Rust page posts it (`SiteGame::act`: the authority's
//! check, the router's run, the programs' auto actions; the Vernon River Bridge's consent confirmed first, as the menu
//! says) and written as site JSON, for the site's Ruby to judge move by move and for the replay check: the written
//! game must replay to the same key.

use super::super::game::SiteGame;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

/// The rule sets the walks cycle through: the code's readings (the default), every printed-rules switch, and
/// `pdf_emr_treasury_first` alone.
pub fn rule_sets() -> Vec<Vec<String>> {
    let all: Vec<String> = crate::g1871::rules::PDF_RULES.iter().filter(|(_, _, i)| *i).map(|(s, _, _)| format!("pdf_{s}")).collect();
    vec![vec![], all, vec!["pdf_emr_treasury_first".to_string()]]
}

type Offered = (Value, Option<(i32, i32, i32)>, bool, Option<u32>, Option<Value>);

/// One generated game: `players` (3-4), `rules`, `seed`; at most `max_moves` moves; `busy` the share of picks that
/// aren't a pass; `rules_policy`: pick from Ruby's set (else the site's menus); `steady`: keep corporations running
/// (trains bought, runs paid) so walks reach the late game.
pub fn generate_with(players: usize, rules: &[String], seed: u64, max_moves: usize, busy: f64, rules_policy: bool, steady: bool) -> Value {
    let mut rng = StdRng::seed_from_u64(seed);
    let ps: Vec<Value> = (1..=players).map(|i| json!({"id": i, "name": format!("Player {i}")})).collect();
    let base = json!({"id": format!("gen-{seed}"), "title": crate::title::g1871_data::TITLE, "description": "generated (engine-rs)", "status": "active",
        "players": ps, "settings": {"optional_rules": rules, "seed": seed}, "actions": []});
    let mut g = SiteGame::load(&base).expect("the 1871 game loads");
    g.site_log = false;
    let mut refused: Vec<Value> = Vec::new();
    let mut dead_end: Option<String> = None;
    let mut moves_made = 0usize;
    let mut cross = 0usize;
    let mut consents = 0usize;
    let mut now = 1_700_000_000i64;
    while moves_made < max_moves && !g.finished() {
        let acting: Vec<u32> = super::menu_players(&g);
        // (action, range, cross-player, the poster, the consent log to post first)
        let mut offered: Vec<Offered> = Vec::new();
        let rng_range = |r: &Value| -> Option<(i32, i32, i32)> {
            r.get("min").map(|_| (r["min"].as_i64().unwrap_or(0) as i32, r["max"].as_i64().unwrap_or(0) as i32, r["step"].as_i64().unwrap_or(1) as i32))
        };
        if rules_policy {
            let (own, left) = super::menu::offers(&mut g);
            for o in own {
                offered.push((o.action.clone(), o.m.price.map(|r| (r.lo, r.hi, r.step)), false, acting.first().copied(), None));
            }
            for o in left {
                offered.push((o.action.clone(), o.m.price.map(|r| (r.lo, r.hi, r.step)), true, acting.first().copied(), None));
            }
        } else {
            for pid in &acting {
                let m = super::menu::menu(&mut g, *pid);
                let consent: Vec<Value> = m.get("consent").and_then(Value::as_array).cloned().unwrap_or_default();
                for x in m.get("moves").and_then(Value::as_array).cloned().unwrap_or_default() {
                    let log = consent.iter().find(|c| c["hex"] == x["action"]["hex"] && x["type"] == "lay_tile").map(|c| c["log"].clone());
                    offered.push((x["action"].clone(), rng_range(&x["range"]), false, Some(*pid), log));
                }
            }
        }
        if offered.is_empty() {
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
            let (mut a, range, is_cross, poster, log) = offered[i].clone();
            if a["type"] == "run_routes" {
                a = super::menu::auto_route(&mut g)["action"].clone();
                if a.is_null() {
                    continue;
                }
            }
            if let Some((lo, hi, step)) = range {
                let steps = ((hi - lo) / step.max(1)).max(0);
                let k = if rng.gen_bool(0.85) { rng.gen_range(0..=steps.min(4)) } else { rng.gen_range(0..=steps) };
                let v = lo + k * step.max(1);
                if a["type"] == "choose" {
                    a["choice"] = json!(v);
                } else {
                    a["price"] = json!(v);
                }
            }
            if let Some(mut l) = log {
                // the honour-system consent, posted first as the site's page does
                now += 3;
                l["created_at"] = json!(now);
                if let Ok((mut posted, _)) = g.act(&l) {
                    if let Some(p) = poster {
                        posted["user"] = json!(p);
                    }
                    if let Some(last) = g.raw.last_mut() {
                        *last = posted;
                    }
                    consents += 1;
                }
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
    out["generated"] = json!({"title": crate::title::g1871_data::TITLE, "seed": seed, "players": players, "rules": rules,
        "policy": if rules_policy { "rules" } else { "restricted" }, "moves": moves_made, "cross": cross, "consents": consents,
        "finished": g.finished(), "phase": g.game.phase.name, "refused": refused, "deadEnd": dead_end, "endReason": g.end_reason(),
        "stopped": g.stopped.as_ref().map(|s| s.message.clone()), "rubyDeadEnds": g.game.g71().ruby_dead_ends,
        "leniencies": g.game.g71().leniencies, "key": super::super::shadow::key_now(&mut g)});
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

/// The steady pick (the port's legal-move walk's): routes always run; dividends payout 75%, the PEIR's half 10%,
/// withhold 15%; a forced discard and a split's choice taken; the Hunslet's train 50%; a depot train 85% where
/// offered; then offer 1.0, bid 0.5, lay 0.7, token 0.6, par 0.35, buy shares 0.4, split 0.2, buy company 0.2, a sale
/// 0.03; otherwise a pass, and `bankrupt` only when nothing else is offered. None: any move.
fn steady_pick(g: &SiteGame, offered: &[Offered], rng: &mut StdRng) -> Option<usize> {
    let idx = |t: &str| -> Vec<usize> { (0..offered.len()).filter(|&i| offered[i].0["type"] == t).collect() };
    let chance = |kind: &str, p: f64, rng: &mut StdRng| -> Option<usize> {
        let xs = idx(kind);
        (!xs.is_empty() && rng.gen_bool(p)).then(|| xs[rng.gen_range(0..xs.len())])
    };
    let pass = idx("pass").first().copied();
    for k in ["run_routes", "discard_train", "choose"] {
        if let Some(i) = chance(k, 1.0, rng) {
            return Some(i);
        }
    }
    let divs = idx("dividend");
    if !divs.is_empty() {
        let roll: f64 = rng.gen();
        let want = if roll < 0.75 { "payout" } else if roll < 0.85 { "half" } else { "withhold" };
        return divs.iter().copied().find(|&i| offered[i].0["kind"] == want).or(divs.first().copied());
    }
    if let Some(i) = chance("purchase_train", 0.5, rng) {
        return Some(i);
    }
    let trains: Vec<usize> = idx("buy_train");
    let depot: Vec<usize> = trains.iter().copied().filter(|&i| !offered[i].0.get("price").is_none() && offered[i].1.is_none()).collect();
    if !depot.is_empty() && rng.gen_bool(0.85) {
        return Some(depot[rng.gen_range(0..depot.len())]);
    }
    if !trains.is_empty() && rng.gen_bool(0.05) {
        return Some(trains[rng.gen_range(0..trains.len())]);
    }
    for (k, p) in [("offer", 1.0), ("bid", 0.5), ("lay_tile", 0.7), ("place_token", 0.6), ("par", 0.35), ("buy_shares", 0.4), ("split", 0.2), ("buy_company", 0.2), ("sell_shares", 0.03)] {
        if let Some(i) = chance(k, p, rng) {
            return Some(i);
        }
    }
    let _ = g;
    pass.or_else(|| idx("sell_shares").first().copied()).or_else(|| chance("bankrupt", 1.0, rng))
}
