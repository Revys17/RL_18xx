//! The binding check (docs/SITE_ENGINE_RS_1846.md §8.2): at every position of a game, the site's menus (the players
//! to act, own-only, no fallback) against engine-rs's RESTRICTED legal set (`g1846_legal_moves_with`), in both
//! directions. Counted apart: the positions where the engine's RESTRICTED set falls back to Ruby's (only cross-player
//! moves left: the site's menu says `deadEnd` and names them in `othersLeftOut` instead), and a corporation in
//! receivership at its Route step (the site runs it itself: no player's menu, `autoRun`). Also: every fact's action is
//! one of the menu's moves, every move has a fact (a lay through `tileHexes` / a company's `abilities`, a run through
//! `routes.pending`), the key, the snapshot and the bot view build everywhere, and Ruby's set (`RULES`) has beyond
//! the own-only set exactly the menu's `othersLeftOut`. The blind draft: no player's menu but the chooser's holds a
//! card, and the snapshot names no pick.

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
                if !matches!(k.as_str(), "action" | "passAction" | "skip") {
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
    /// a corporation in receivership at its Route step (the site's automatic run)
    pub auto_run: usize,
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
    /// draft positions; those where only the chooser's menu holds cards and the snapshot names no pick
    pub draft_positions: usize,
    pub draft_hidden: usize,
    pub draft_leaks: Vec<String>,
    /// positions where held-back moves are offered (nothing else is)
    pub held_back: usize,
    pub moves: usize,
}

impl Report {
    pub fn json(&self) -> Value {
        json!({"positions": self.positions, "equal": self.equal, "fallback": self.fallback, "autoRun": self.auto_run, "moves": self.moves,
               "menuOnly": self.menu_only.len(), "engineOnly": self.engine_only.len(), "factsOutsideMoves": self.foreign.len(),
               "movesWithoutFact": self.uncovered,
               "crossPlayer": {"positions": self.cross_positions, "named": self.cross_named, "differ": self.cross_differ.len()},
               "deadEnds": self.dead_ends.len(), "deadEndExamples": self.dead_ends.iter().take(5).collect::<Vec<_>>(),
               "draft": {"positions": self.draft_positions, "hidden": self.draft_hidden, "leaks": self.draft_leaks.len()},
               "heldBack": self.held_back,
               "fallbacks": self.fallbacks.iter().take(5).collect::<Vec<_>>(),
               "examples": self.menu_only.iter().chain(self.engine_only.iter()).chain(self.foreign.iter())
                   .chain(self.cross_differ.iter()).chain(self.draft_leaks.iter()).take(12).collect::<Vec<_>>()})
    }

    pub fn add(&mut self, o: Report) {
        self.positions += o.positions;
        self.equal += o.equal;
        self.fallback += o.fallback;
        self.auto_run += o.auto_run;
        self.moves += o.moves;
        self.cross_positions += o.cross_positions;
        self.cross_named += o.cross_named;
        self.draft_positions += o.draft_positions;
        self.draft_hidden += o.draft_hidden;
        self.held_back += o.held_back;
        for (k, v) in o.uncovered {
            *self.uncovered.entry(k).or_default() += v;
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
        cap(&mut self.draft_leaks, o.draft_leaks);
    }
}

/// The check at the position now (`name` / `at` label the examples).
pub fn check_position(g: &mut SiteGame, name: &str, r: &mut Report) {
    if g.finished() || super::active(&g.game).is_none() {
        return;
    }
    r.positions += 1;
    let at = g.current_action_id;
    if super::receivership_run(&g.game).is_some() {
        r.auto_run += 1;
        let acting = super::menu_players(g);
        if !acting.is_empty() || super::site_active_players(g) != Vec::<u32>::new() {
            r.menu_only.push(format!("{name} @{at}: a receivership's run offered to a player"));
        }
        return;
    }
    let moves = g.game.g1846_legal_moves_with(CrossPlayerPolicy::RESTRICTED);
    let fell_back = moves.iter().any(|m| super::act::cross_player(&g.game, m));
    let engine: BTreeSet<String> = moves.iter().map(|m| canon(&super::to_site(g, &g.game.g1846_move_wire(m)))).collect();
    r.moves += engine.len();
    let acting: Vec<u32> = super::menu_players(g);
    let mut site: BTreeSet<String> = BTreeSet::new();
    let mut named_left_out: usize = 0;
    let mut any_held = false;
    for pid in &acting {
        let m = super::menu::menu(g, *pid);
        let listed: BTreeSet<String> = m.get("moves").and_then(Value::as_array).map(|v| v.iter().map(|x| canon(&x["action"])).collect()).unwrap_or_default();
        any_held |= m.get("moves").and_then(Value::as_array).is_some_and(|v| v.iter().any(|x| x.get("heldBack") == Some(&json!(true))));
        let mut facts = BTreeSet::new();
        fact_actions(&m, &mut facts, true);
        for f in facts.difference(&listed) {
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
        named_left_out = named_left_out.max(m.get("othersLeftOut").and_then(Value::as_array).map_or(0, |v| v.len()));
        if m.get("deadEnd").is_some() {
            r.dead_ends.push(format!("{name} @{at}: {}", m["deadEnd"]));
        }
        site.extend(listed);
    }
    if any_held {
        r.held_back += 1;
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
    let (rules_out, rules_held) = g.game.g1846_legal_moves_split(CrossPlayerPolicy::RULES);
    let rules_list = if rules_out.iter().any(|m| !super::act::cross_player(&g.game, m)) { rules_out } else { rules_out.into_iter().chain(rules_held).collect() };
    let extra = rules_list.iter().filter(|m| super::act::cross_player(&g.game, m)).count();
    if extra > 0 || named_left_out > 0 {
        r.cross_positions += 1;
        if extra == named_left_out {
            r.cross_named += 1;
        } else if r.cross_differ.len() < 20 {
            r.cross_differ.push(format!("{name} @{at}: RULES-only {extra}, othersLeftOut {named_left_out}"));
        }
    }
    // the blind draft: only the chooser's menu holds cards; the snapshot names no pick
    if super::view::drafting(&g.game) {
        r.draft_positions += 1;
        let snap = super::view::snapshot(g, at);
        let picked: Vec<String> = g.game.r46().draft.choices.iter().flat_map(|(_, v)| v.iter().cloned()).collect();
        let leak_owner = snap["companies"].as_array().into_iter().flatten().any(|c| !c["owner"].is_null());
        let leak_players = snap["players"].as_array().into_iter().flatten().any(|p| p["companies"].as_array().is_some_and(|v| !v.is_empty()));
        let others: Vec<u32> = g.players.iter().map(|p| p.0).filter(|p| !acting.contains(p)).collect();
        let others_see = others.into_iter().any(|p| !super::menu::menu(g, p).is_null());
        let snap_text = snap.to_string();
        let deck_leak = snap_text.contains("\"deck\"") || snap_text.contains("\"choices\"");
        if leak_owner || leak_players || others_see || deck_leak {
            r.draft_leaks.push(format!("{name} @{at}: owner {leak_owner} players {leak_players} others' menu {others_see} deck {deck_leak} ({} picks)", picked.len()));
        } else {
            r.draft_hidden += 1;
        }
    }
    let _ = super::key::key(g, None);
    let _ = super::view::snapshot(g, g.current_action_id);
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
