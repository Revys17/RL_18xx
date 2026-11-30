//! The binding check (docs/SITE_ENGINE_RS_1817.md): at every position of a game, the site's menus (the players to act,
//! own-only, no fallback) against engine-rs's RESTRICTED legal set (`g1817_legal_moves_with`), in both directions, and
//! each other player's out-of-turn moves against `g1817_out_of_turn_moves_with(RESTRICTED)`. Also: every fact's action
//! is one of the menu's moves, every move has a fact (a lay through `tileHexes` / a company's `abilities`, a run through
//! `routes.pending`), and the key, the snapshot and the bot view build everywhere. Ruby's set (`RULES`) is counted
//! beside it: the moves only it has (cross-player deals) must be exactly the menu's `othersLeftOut`.

use super::super::game::SiteGame;
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// A move's site action as a comparable string.
pub fn canon(v: &Value) -> String {
    let mut v = v.clone();
    if let Some(o) = v.as_object_mut() {
        o.remove("created_at");
        o.remove("user");
    }
    v.to_string()
}

/// The actions every fact of a menu names (outside the flat `moves` list).
fn fact_actions(v: &Value, out: &mut BTreeSet<String>, top: bool) {
    match v {
        Value::Object(m) => {
            if let Some(a) = m.get("action").filter(|a| a.get("type").is_some()) {
                out.insert(canon(a));
            }
            for (k, x) in m {
                if top && k == "moves" {
                    continue;
                }
                if k != "action" {
                    fact_actions(x, out, false);
                }
            }
        }
        Value::Array(xs) => xs.iter().for_each(|x| fact_actions(x, out, false)),
        _ => {}
    }
}

/// The counts of one game (or several, added).
#[derive(Default, Debug)]
pub struct Report {
    pub positions: usize,
    pub equal: usize,
    pub menu_only: Vec<String>,
    pub engine_only: Vec<String>,
    pub foreign: Vec<String>,
    pub uncovered: BTreeMap<String, usize>,
    /// positions with moves out of turn; those equal to the engine's list
    pub oot_positions: usize,
    pub oot_equal: usize,
    pub oot_differ: Vec<String>,
    /// positions where Ruby's set has more (cross-player deals); `othersLeftOut` naming exactly them
    pub cross_positions: usize,
    pub cross_named: usize,
    pub cross_differ: Vec<String>,
    /// positions where the acting player has no own-only move (the menu's `deadEnd`)
    pub dead_ends: Vec<String>,
    pub moves: usize,
}

impl Report {
    pub fn json(&self) -> Value {
        json!({"positions": self.positions, "equal": self.equal, "moves": self.moves,
               "menuOnly": self.menu_only.len(), "engineOnly": self.engine_only.len(), "factsOutsideMoves": self.foreign.len(),
               "movesWithoutFact": self.uncovered,
               "outOfTurn": {"positions": self.oot_positions, "equal": self.oot_equal, "differ": self.oot_differ.len()},
               "crossPlayer": {"positions": self.cross_positions, "named": self.cross_named, "differ": self.cross_differ.len()},
               "deadEnds": self.dead_ends,
               "examples": self.menu_only.iter().chain(self.engine_only.iter()).chain(self.foreign.iter()).chain(self.oot_differ.iter())
                   .chain(self.cross_differ.iter()).take(12).collect::<Vec<_>>()})
    }
}

/// Run the check over a game's whole replay (`name` labels the examples).
pub fn check_game(name: &str, data: &Value, r: &mut Report) -> Result<(), String> {
    let mut g = SiteGame::load(data)?;
    g.site_log = false;
    loop {
        if !g.finished() && super::active(&g.game).is_some() {
            r.positions += 1;
            let at = g.current_action_id;
            let moves = g.game.g1817_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
            let engine: BTreeSet<String> = moves.iter().map(|m| canon(&super::to_site(&g, &g.game.g1817_move_wire(m)))).collect();
            r.moves += engine.len();
            let acting: Vec<u32> = super::menu_players(&g);
            let mut site: BTreeSet<String> = BTreeSet::new();
            let mut named_left_out: usize = 0;
            for pid in &acting {
                let m = super::menu::menu(&mut g, *pid);
                let listed: BTreeSet<String> = m
                    .get("moves")
                    .and_then(Value::as_array)
                    .map(|v| v.iter().filter(|x| x.get("outOfTurn") != Some(&json!(true))).map(|x| canon(&x["action"])).collect())
                    .unwrap_or_default();
                let all_listed: BTreeSet<String> =
                    m.get("moves").and_then(Value::as_array).map(|v| v.iter().map(|x| canon(&x["action"])).collect()).unwrap_or_default();
                let mut facts = BTreeSet::new();
                fact_actions(&m, &mut facts, true);
                for f in facts.difference(&all_listed) {
                    r.foreign.push(format!("{name} @{at}: {f}"));
                }
                let mut lay_hexes: BTreeSet<String> = BTreeSet::new();
                for h in m.get("tileHexes").and_then(Value::as_array).into_iter().flatten() {
                    lay_hexes.extend(h.as_str().map(str::to_string));
                }
                for a in m.get("abilities").and_then(Value::as_array).into_iter().flatten() {
                    for h in a["hexes"].as_array().into_iter().flatten() {
                        lay_hexes.extend(h.as_str().map(str::to_string));
                    }
                }
                for x in m.get("moves").and_then(Value::as_array).cloned().unwrap_or_default() {
                    let covered = match x["type"].as_str() {
                        Some("lay_tile") => x["action"]["hex"].as_str().is_some_and(|h| lay_hexes.contains(h)),
                        Some("run_routes") => m["routes"]["pending"] == json!(true),
                        _ => false,
                    };
                    if !covered && !facts.contains(&canon(&x["action"])) {
                        *r.uncovered.entry(x["type"].as_str().unwrap_or("").to_string()).or_default() += 1;
                    }
                }
                // (several players offered the same moves -- a presidentless corporation's -- name the same deals)
                named_left_out = named_left_out.max(m.get("othersLeftOut").and_then(Value::as_array).map_or(0, |v| v.len()));
                if m.get("deadEnd").is_some() {
                    r.dead_ends.push(format!("{name} @{at}: {}", m["deadEnd"]));
                }
                site.extend(listed);
            }
            if site == engine {
                r.equal += 1;
            } else {
                for x in site.difference(&engine).take(3) {
                    r.menu_only.push(format!("{name} @{at}: {x}"));
                }
                for x in engine.difference(&site).take(3) {
                    r.engine_only.push(format!("{name} @{at}: {x}"));
                }
            }
            // Ruby's set: what it has beyond the own-only set must be the menus' `othersLeftOut`
            let rules: BTreeSet<String> =
                g.game.g1817_legal_moves_with(CrossPlayerPolicy::RULES).iter().map(|m| canon(&super::to_site(&g, &g.game.g1817_move_wire(m)))).collect();
            let extra = rules.difference(&engine).count();
            if !engine.is_subset(&rules) {
                r.cross_differ.push(format!("{name} @{at}: RESTRICTED not within RULES"));
            }
            if extra > 0 || named_left_out > 0 {
                r.cross_positions += 1;
                if extra == named_left_out {
                    r.cross_named += 1;
                } else if r.cross_differ.len() < 20 {
                    r.cross_differ.push(format!("{name} @{at}: RULES-only {extra}, othersLeftOut {named_left_out}"));
                }
            }
            // the moves out of turn: each player's menu against the engine's list
            let oot = super::act::out_of_turn_offered(&mut g);
            if !oot.is_empty() {
                r.oot_positions += 1;
                let mut ok = true;
                let pids: BTreeSet<u32> = oot.iter().map(|x| x.0).collect();
                for pid in pids {
                    let want: BTreeSet<String> = oot.iter().filter(|x| x.0 == pid).map(|x| canon(&x.2)).collect();
                    let m = super::menu::menu(&mut g, pid);
                    let got: BTreeSet<String> = m
                        .get("moves")
                        .and_then(Value::as_array)
                        .map(|v| v.iter().filter(|x| x.get("outOfTurn") == Some(&json!(true))).map(|x| canon(&x["action"])).collect())
                        .unwrap_or_default();
                    if want != got {
                        ok = false;
                        if r.oot_differ.len() < 20 {
                            r.oot_differ.push(format!("{name} @{at}: player {pid} out of turn: engine {} menu {}", want.len(), got.len()));
                        }
                    }
                }
                if ok {
                    r.oot_equal += 1;
                }
            }
            let _ = super::key::key(&mut g, None);
            let _ = super::view::snapshot(&g, g.current_action_id);
            let _ = super::super::authority::bot_view(&mut g);
        }
        if g.done() {
            break;
        }
        while !g.done() && g.process_next().is_none() {}
    }
    Ok(())
}
