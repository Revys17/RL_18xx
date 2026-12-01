//! The binding check (docs/SITE_ENGINE_RS_1871.md §8.2): at every position of a game, the site's menus (the players
//! to act, own-only, no fallback) against engine-rs's RESTRICTED legal set (`g1871_legal_moves_with`), in both
//! directions. Counted apart: the positions where the engine's RESTRICTED set falls back to Ruby's (only cross-player
//! moves left: the site's menu says `deadEnd` and names them in `othersLeftOut` instead). Also: every fact's action is
//! one of the menu's moves, every move has a fact (a lay through `tileHexes`, a run through `routes.pending`), the
//! key, the snapshot and the bot view build everywhere, Ruby's set (`RULES`) has beyond the own-only set exactly the
//! menu's `othersLeftOut`, and the Union Bank never shows as a player (not in `players`, the order, `activePlayers`).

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
            for k in ["action", "passAction", "skip", "pass"] {
                if let Some(a) = m.get(k).filter(|a| a.get("type").is_some()) {
                    out.insert(canon(a));
                }
            }
            for (k, x) in m {
                if top && k == "moves" {
                    continue;
                }
                if !matches!(k.as_str(), "action" | "passAction" | "skip" | "log") {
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
    /// positions where the engine's RESTRICTED set fell back to Ruby's (only cross-player moves left)
    pub fallback: usize,
    pub fallbacks: Vec<String>,
    pub menu_only: Vec<String>,
    pub engine_only: Vec<String>,
    pub foreign: Vec<String>,
    pub uncovered: BTreeMap<String, usize>,
    /// positions where Ruby's set has more (cross-player deals); `othersLeftOut` naming exactly them
    pub cross_positions: usize,
    pub cross_named: usize,
    pub cross_differ: Vec<String>,
    /// positions where the acting player has no own-only move (the menu's `deadEnd`)
    pub dead_ends: Vec<String>,
    /// positions where the Union Bank presides the operating corporation (its owner acts)
    pub ub_turns: usize,
    /// positions where a lay on N18 needs the Vernon River Bridge owner's consent (the menu's `consent`)
    pub consent: usize,
    /// a snapshot naming the Union Bank as a player
    pub ub_leaks: Vec<String>,
    pub moves: usize,
    /// moves by type (the own-only menus')
    pub by_type: BTreeMap<String, usize>,
}

impl Report {
    pub fn json(&self) -> Value {
        json!({"positions": self.positions, "equal": self.equal, "fallback": self.fallback, "moves": self.moves,
               "menuOnly": self.menu_only.len(), "engineOnly": self.engine_only.len(), "factsOutsideMoves": self.foreign.len(),
               "movesWithoutFact": self.uncovered,
               "crossPlayer": {"positions": self.cross_positions, "named": self.cross_named, "differ": self.cross_differ.len()},
               "deadEnds": self.dead_ends.len(), "deadEndExamples": self.dead_ends.iter().take(5).collect::<Vec<_>>(),
               "unionBankTurns": self.ub_turns, "consentPositions": self.consent, "unionBankLeaks": self.ub_leaks.len(),
               "byType": self.by_type,
               "fallbacks": self.fallbacks.iter().take(5).collect::<Vec<_>>(),
               "examples": self.menu_only.iter().chain(self.engine_only.iter()).chain(self.foreign.iter())
                   .chain(self.cross_differ.iter()).chain(self.ub_leaks.iter()).take(12).collect::<Vec<_>>()})
    }

    pub fn add(&mut self, o: Report) {
        self.positions += o.positions;
        self.equal += o.equal;
        self.fallback += o.fallback;
        self.moves += o.moves;
        self.cross_positions += o.cross_positions;
        self.cross_named += o.cross_named;
        self.ub_turns += o.ub_turns;
        self.consent += o.consent;
        for (k, v) in o.uncovered {
            *self.uncovered.entry(k).or_default() += v;
        }
        for (k, v) in o.by_type {
            *self.by_type.entry(k).or_default() += v;
        }
        let cap = |a: &mut Vec<String>, b: Vec<String>| {
            for x in b {
                if a.len() < 40 {
                    a.push(x);
                }
            }
        };
        cap(&mut self.fallbacks, o.fallbacks);
        cap(&mut self.menu_only, o.menu_only);
        cap(&mut self.engine_only, o.engine_only);
        cap(&mut self.foreign, o.foreign);
        cap(&mut self.cross_differ, o.cross_differ);
        cap(&mut self.dead_ends, o.dead_ends);
        cap(&mut self.ub_leaks, o.ub_leaks);
    }
}

/// The check at the position now (`name` / `at` label the examples).
pub fn check_position(g: &mut SiteGame, name: &str, r: &mut Report) {
    if g.finished() || super::active(&g.game).is_none() {
        return;
    }
    r.positions += 1;
    let at = g.current_action_id;
    let moves = g.game.g1871_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
    let fell_back = moves.iter().any(|m| super::act::cross_player(&g.game, m));
    let engine: BTreeSet<String> = moves.iter().map(|m| canon(&g.game.g1871_move_wire(m))).collect();
    r.moves += engine.len();
    let acting: Vec<u32> = super::menu_players(g);
    let mut site: BTreeSet<String> = BTreeSet::new();
    let mut named_left_out: usize = 0;
    for pid in &acting {
        let m = super::menu::menu(g, *pid);
        let listed: BTreeSet<String> = m.get("moves").and_then(Value::as_array).map(|v| v.iter().map(|x| canon(&x["action"])).collect()).unwrap_or_default();
        for x in m.get("moves").and_then(Value::as_array).into_iter().flatten() {
            *r.by_type.entry(x["type"].as_str().unwrap_or("").to_string()).or_default() += 1;
        }
        let mut facts = BTreeSet::new();
        fact_actions(&m, &mut facts, true);
        for f in facts.difference(&listed) {
            r.foreign.push(format!("{name} @{at}: {f}"));
        }
        let lay_hexes: BTreeSet<String> = m.get("tileHexes").and_then(Value::as_array).into_iter().flatten().filter_map(|h| h.as_str().map(str::to_string)).collect();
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
        named_left_out = named_left_out.max(m.get("othersLeftOut").and_then(Value::as_array).map_or(0, |v| v.len()));
        if m.get("deadEnd").is_some() {
            r.dead_ends.push(format!("{name} @{at}: {}", m["deadEnd"]));
        }
        if m.get("consent").is_some() {
            r.consent += 1;
        }
        site.extend(listed);
    }
    if let Some((_, _, crate::g1871::Ent::Corp(c))) = super::active(&g.game) {
        if super::ub_presides(&g.game, &c) {
            r.ub_turns += 1;
        }
    }
    if fell_back {
        r.fallback += 1;
        if r.fallbacks.len() < 40 {
            r.fallbacks.push(format!("{name} @{at}: site {} moves, engine (Ruby's set) {}", site.len(), engine.len()));
        }
    } else if site == engine {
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
    let rules_list = g.game.g1871_legal_moves_with(CrossPlayerPolicy::RULES);
    let extra = rules_list.iter().filter(|m| super::act::cross_player(&g.game, m)).count();
    if extra > 0 || named_left_out > 0 {
        r.cross_positions += 1;
        if extra == named_left_out {
            r.cross_named += 1;
        } else if r.cross_differ.len() < 20 {
            r.cross_differ.push(format!("{name} @{at}: RULES-only {extra}, othersLeftOut {named_left_out}"));
        }
    }
    // the Union Bank is never a player of the snapshot
    let snap = super::view::snapshot(g, at);
    let leak = snap["players"].as_array().into_iter().flatten().any(|p| p["id"] == json!(-1))
        || snap["activePlayers"].as_array().into_iter().flatten().any(|p| p == &json!(-1))
        || snap["order"].as_array().into_iter().flatten().any(|p| p == &json!("p:-1"));
    if leak && r.ub_leaks.len() < 20 {
        r.ub_leaks.push(format!("{name} @{at}: the Union Bank in players / activePlayers / order"));
    }
    let _ = super::key::key(g, None);
    let _ = super::super::authority::bot_view(g);
}

/// Run the check over a game's whole replay (`name` labels the examples).
pub fn check_game(name: &str, data: &Value, r: &mut Report) -> Result<(), String> {
    let mut g = SiteGame::load(data)?;
    g.site_log = false;
    loop {
        check_position(&mut g, name, r);
        if g.done() {
            break;
        }
        while !g.done() && g.process_next().is_none() {}
    }
    if let Some(s) = &g.stopped {
        return Err(format!("{name}: stopped at {}: {}", s.action_id, s.message));
    }
    Ok(())
}
