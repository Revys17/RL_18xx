//! A posted 1817 move checked as the authority checks it (docs/SITE_ENGINE_RS_1817.md): it must match a move of the
//! legal-move generator's Ruby set (`CrossPlayerPolicy::RULES`: an Opal page or a bot may post a cross-player move
//! the site's own menus never offer, and Ruby accepts it) or of the moves Ruby takes out of turn
//! (`g1817_out_of_turn_moves_with(RULES)`, the posting player's own), compared on what decides the move (type, entity,
//! company / corporation, the bundle's holders and size, hex / tile / rotation, city and slot, train type and seller,
//! choice, kind, target), a ranged move by range and step. The stored action is the generator's own wire form with the
//! posted price: what the engine and Ruby both take (an integer `choice`, as Ruby's pages post it). A run must be the
//! router's (the same trains over the same stops), stored in a form Ruby rebuilds as the router's run.

use super::super::game::{refused, SiteGame};
use crate::g1817::legal::Move;
use crate::title::CrossPlayerPolicy;
use serde_json::{json, Map, Value};

fn atype(a: &Value) -> &str {
    a.get("type").and_then(Value::as_str).unwrap_or("")
}

pub(crate) fn sval(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(x) => x.to_string(),
    }
}

fn ival(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64)),
        Some(Value::String(s)) => s.split(',').next().and_then(|x| x.trim().parse().ok()),
        _ => None,
    }
}

/// The holder of a share certificate ("NYC_3") as the engine names it.
fn share_owner(g: &SiteGame, id: &str) -> String {
    let Some((sym, idx)) = id.rsplit_once('_') else { return String::new() };
    let Ok(idx) = idx.parse::<u32>() else { return String::new() };
    g.game.g1817_share(sym, idx).map(|s| s.owner.0.clone()).unwrap_or_default()
}

/// (name, holder) of a train id: a corporation's sym, or "depot".
pub fn train_info(g: &SiteGame, id: &str) -> (String, String) {
    for c in &g.game.corporations {
        if let Some(t) = c.trains.iter().find(|t| t.id == id) {
            return (t.name.clone(), c.sym.clone());
        }
    }
    for t in g.game.depot.trains.iter().chain(g.game.depot.discarded.iter()) {
        if t.id == id {
            return (t.name.clone(), "depot".into());
        }
    }
    (String::new(), String::new())
}

fn shares_key(g: &SiteGame, a: &Value) -> (String, Vec<String>, i64) {
    let ids: Vec<String> = a.get("shares").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let mut owners: Vec<String> = ids.iter().map(|s| share_owner(g, s)).collect();
    owners.sort();
    let corp = ids.first().and_then(|i| i.rsplit_once('_').map(|x| x.0.to_string())).unwrap_or_else(|| sval(a.get("corporation")));
    (corp, owners, ival(a.get("percent")).unwrap_or(0))
}

/// The parameters that decide an action's outcome, on the position before it.
fn key(g: &SiteGame, a: &Value) -> Value {
    match atype(a) {
        "bid" => json!([sval(a.get("company")), sval(a.get("corporation"))]),
        "buy_shares" | "sell_shares" => {
            let (c, o, p) = shares_key(g, a);
            json!([c, o, p])
        }
        "lay_tile" => {
            let tile = sval(a.get("tile"));
            let base = tile.rsplit_once('-').map_or(tile.clone(), |x| x.0.to_string());
            json!([sval(a.get("hex")), base, ival(a.get("rotation")).unwrap_or(0)])
        }
        "place_token" => json!([sval(a.get("city"))]),
        "remove_token" => json!([sval(a.get("city")), ival(a.get("slot")).unwrap_or(0)]),
        "dividend" => json!([sval(a.get("kind"))]),
        "choose" => json!([sval(a.get("choice"))]),
        "buy_train" => {
            let (name, owner) = train_info(g, &sval(a.get("train")));
            json!([name, owner])
        }
        "discard_train" => json!([train_info(g, &sval(a.get("train"))).0]),
        "merge" | "short" => json!([sval(a.get("corporation"))]),
        "assign" => json!([sval(a.get("target")), sval(a.get("target_type"))]),
        _ => json!([]),
    }
}

/// The price a posted action chose: a bid's, a train's.
fn price_of(a: &Value) -> Option<i64> {
    match atype(a) {
        "bid" | "buy_train" => ival(a.get("price")),
        _ => None,
    }
}

/// Whether the posted action is the generated move `m` (wire `w`).
fn same(g: &SiteGame, posted: &Value, w: &Value, m: &Move) -> bool {
    if atype(w) != atype(posted) || sval(w.get("entity")) != sval(posted.get("entity")) {
        return false;
    }
    if key(g, w) != key(g, posted) {
        return false;
    }
    let t = atype(posted);
    match (&m.price, price_of(posted)) {
        (Some(r), Some(p)) => {
            let p = p as i32;
            p >= r.lo && p <= r.hi && (p - r.lo) % r.step.max(1) == 0
        }
        (Some(_), None) => false,
        (None, p) => match t {
            "buy_train" | "bid" => p == ival(w.get("price")),
            _ => true,
        },
    }
}

/// The stored form of a matched move: the generator's wire (the site's ids), the posted price kept.
fn canonical(g: &SiteGame, posted: &Value, w: &Value, m: &Move) -> Value {
    let mut out = super::to_site(g, w);
    if m.price.is_some() {
        if let Some(p) = posted.get("price") {
            out["price"] = json!(ival(Some(p)).unwrap_or(0));
        }
    }
    // the posted action's own metadata keys stay (`user`, `created_at`)
    if let (Some(o), Some(p)) = (out.as_object_mut(), posted.as_object()) {
        for k in ["user", "created_at"] {
            if let Some(v) = p.get(k) {
                o.insert(k.to_string(), v.clone());
            }
        }
    }
    out
}

/// The generator's moves now under Ruby's set, each with its wire form.
pub fn rules_moves(g: &mut SiteGame) -> Vec<(Move, Value)> {
    let moves = g.game.g1817_legal_moves_with(CrossPlayerPolicy::RULES);
    moves.into_iter().map(|m| {
        let w = g.game.g1817_move_wire(&m);
        (m, w)
    }).collect()
}

/// The moves Ruby takes out of turn now (Acquire's bids and passes by the bidders, PostConversion's buys, sales and
/// passes, the operating corporation's loan and another crowded corporation's discard while DiscardTrain blocks),
/// each with its deciding player (a site id) and wire form.
pub fn out_of_turn(g: &mut SiteGame, policy: CrossPlayerPolicy) -> Vec<(u32, Move, Value)> {
    let moves = g.game.g1817_out_of_turn_moves_with(policy);
    moves
        .into_iter()
        .map(|(p, m)| {
            let w = g.game.g1817_move_wire(&m);
            (g.site_id(p), m, w)
        })
        .collect()
}

/// The moves out of turn the site's menus offer (own-only): the engine's list less the passes that do nothing while
/// an acquisition auction runs (Ruby's Acquire takes a pass from any entity: a corporation's, or a player's who isn't
/// one of the bidders, leaves no auction; the authority still takes them).
pub fn out_of_turn_offered(g: &mut SiteGame) -> Vec<(u32, Move, Value)> {
    let list = out_of_turn(g, CrossPlayerPolicy::RESTRICTED);
    let game = &g.game;
    let auction = game.r17().kind == crate::g1817::RoundKind::Acquisition && game.ma17().auctioning.is_some() && game.ma17().offer.is_none() && game.ma17().buyer.is_none();
    if !auction {
        return list;
    }
    let bidders = game.ma17().active_bidders.clone();
    list.into_iter()
        .filter(|(_, m, _)| match &m.action {
            crate::actions::Action::Pass { entity_id } => entity_id.parse::<u32>().is_ok_and(|p| bidders.contains(&p)),
            _ => true,
        })
        .collect()
}

/// Check a posted move (not a run): Ok(the action to store) or Err(refused: words).
pub fn check_move(g: &mut SiteGame, a: &Value) -> Result<Value, String> {
    let moves = rules_moves(g);
    for (m, w) in &moves {
        if same(g, a, w, m) {
            return Ok(canonical(g, a, w, m));
        }
    }
    // a move out of turn: the posting entity's player's own
    let oot = out_of_turn(g, CrossPlayerPolicy::RULES);
    for (_, m, w) in &oot {
        if same(g, a, w, m) {
            return Ok(canonical(g, a, w, m));
        }
    }
    Err(refused(why_not(g, a, &moves, &oot)))
}

/// Why a posted move matches nothing: the engine's own words where it refuses it (Ruby's dead ends: the printed rules'
/// refusals), else which part is not on offer.
/// The printed rules' refusals the engine's processing doesn't make (Caleb's decisions, 2026-12-01; §14 of
/// docs/SITE_ENGINE_RS_1817.md): a bankruptcy while selling shares could still cover the debt (rules 7.4), a merger
/// with another president's corporation (rules 7.1: both presidents must agree; the site has no consent step). Ruby
/// takes both; a recorded one replays.
fn printed_rule_refusal(g: &SiteGame, posted: &Value) -> Option<String> {
    let game = &g.game;
    match atype(posted) {
        // rules 4.2 under `capped_private_bids`: the engine's words (the menus' range stops at the face value)
        "bid" => {
            let company = sval(posted.get("company"));
            let price = posted.get("price").and_then(Value::as_i64)?;
            let face = game.g1817_private_bid_cap(&company)?;
            if price <= face as i64 || game.r17().kind != crate::g1817::RoundKind::Auction {
                return None;
            }
            let mut c = game.clone_for_search_without_log();
            let a = super::super::json::action_from_json(posted).ok()?;
            c.process_action_internal(&a).err().map(|e| e.message)
        }
        "bankrupt" => {
            let pid = sval(posted.get("entity")).parse::<u32>().ok()? + g.seat_offset;
            (game.g1817_crisis_player() == Some(pid) && game.g1817_crisis_sales_cover(pid)).then(|| {
                let owed = -game.g1817_player_cash(pid);
                let name = game.players.iter().find(|p| p.id == pid).map_or_else(|| pid.to_string(), |p| p.name.clone());
                format!(
                    "{name} can still cover the ${owed} owed by selling shares: a player goes bankrupt only after selling \
                     all the shares possible (1817 rules 7.4)"
                )
            })
        }
        "merge" => {
            let corp = sval(posted.get("entity"));
            let other = sval(posted.get("corporation"));
            if other.is_empty() || !game.corp_idx.contains_key(other.as_str()) || !game.corp_idx.contains_key(corp.as_str()) {
                return None;
            }
            (game.g1817_corp_owner(&other) != game.g1817_corp_owner(&corp)).then(|| {
                format!(
                    "{corp} may not merge with {other}: the presidents of both companies must agree to a merger (1817 \
                     rules 7.1), and this site has no step for the other president's consent; only a merger of two of \
                     your own corporations is taken"
                )
            })
        }
        _ => None,
    }
}

fn why_not(g: &mut SiteGame, posted: &Value, moves: &[(Move, Value)], oot: &[(u32, Move, Value)]) -> String {
    let t = atype(posted);
    let ent = sval(posted.get("entity"));
    let ent_site = match posted.get("entity_type").and_then(Value::as_str) {
        Some("player") => ent.parse::<u32>().map(|p| super::super::menu::player_name(g, p)).unwrap_or(ent.clone()),
        _ => ent.clone(),
    };
    if super::active(&g.game).is_none() {
        return "Nobody may act now".into();
    }
    if let Some(words) = printed_rule_refusal(g, posted) {
        return words;
    }
    // the engine's own refusal, where it refuses the move (on a copy)
    let engine_says = super::super::json::action_from_json(posted).ok().and_then(|action| {
        let mut c = g.game.clone_for_search_without_log();
        c.process_action_internal(&action).err().map(|e| e.message)
    });
    let all = || moves.iter().map(|(m, w)| (m, w)).chain(oot.iter().map(|(_, m, w)| (m, w)));
    if !all().any(|(_, w)| sval(w.get("entity")) == ent) {
        if let Some(e) = engine_says {
            return e;
        }
        return format!("{ent_site} may not act now");
    }
    let same_type: Vec<(&Move, &Value)> = all().filter(|(_, w)| atype(w) == t && sval(w.get("entity")) == ent).collect();
    if same_type.is_empty() {
        if let Some(e) = engine_says {
            return e;
        }
        return format!("{ent_site} may not {} now", t.replace('_', " "));
    }
    let k = key(g, posted);
    if let Some((m, _)) = same_type.iter().find(|(_, w)| key(g, w) == k) {
        if let (Some(r), Some(p)) = (&m.price, price_of(posted)) {
            return format!("{p} is not a price on offer ({} to {}, in steps of {})", r.lo, r.hi, r.step);
        }
        return format!("{} is not on offer at that price", t.replace('_', " "));
    }
    if let Some(e) = engine_says {
        return e;
    }
    format!("That {} is not on offer", t.replace('_', " "))
}

/// The engine's words when the acting player has no move: the own-only rule's (only deals with other players'
/// companies are left), else that nothing is open (the engine refuses Ruby's dead ends before they happen, so no
/// position is one).
pub fn dead_end(_g: &mut SiteGame, others_left_out: bool) -> String {
    if others_left_out {
        "The only moves left are deals with other players' companies, which this site doesn't offer".into()
    } else {
        "No move is open to you here".into()
    }
}

/// The router's run for the operating corporation now (cached per position: one router call serves the menu, the
/// auto-route and the check).
pub fn router_run(g: &mut SiteGame, corp: &str) -> Vec<crate::actions::RouteData> {
    if let Some((n, c, run)) = &g.g1817.route_cache {
        if *n == g.engine_count && c == corp {
            return run.clone();
        }
    }
    let run = g.game.g1817_auto_routes(corp).routes;
    g.g1817.route_cache = Some((g.engine_count, corp.to_string(), run.clone()));
    run
}

/// A posted run: it must be the router's (the same trains, each over the same stops: a route's `nodes`, or, posted
/// without them, the hexes its connections end on); stored with Ruby's fields (`hexes`, `revenue`, `revenue_str`,
/// `nodes`, `connections`) and `extra_revenue` / `subsidy` 0. Each route is stored with the posted connections where
/// Ruby rebuilds them as the router's route, else in the router's form.
pub fn checked_run(g: &mut SiteGame, a: &Value) -> Result<Value, String> {
    use super::super::g1822::act::{node_hexes, ruby_form, stop_hexes, visited, with_ruby_hexes};
    let corp = sval(a.get("entity"));
    let runs_now = matches!(super::active(&g.game), Some((_, crate::g1817::Step::Route, crate::g1817::Ent::Corp(c))) if c == corp)
        && g.game.g1817_route_actions(&crate::g1817::Ent::Corp(corp.clone())).contains(&"run_routes");
    if !runs_now {
        return Err(refused(format!("{corp} may not run trains now")));
    }
    let routes = router_run(g, &corp);
    let best = || {
        let total: i32 = routes.iter().map(|r| r.revenue.unwrap_or(0)).sum();
        refused(format!("Only the best run can be posted for {corp} in this title on this site (the auto-router's, ${total})"))
    };
    let Ok(crate::actions::Action::RunRoutes { routes: posted_routes, .. }) = super::super::json::action_from_json(a) else {
        return Err(refused("A run needs its routes"));
    };
    let mut run: Vec<crate::actions::RouteData> = Vec::new();
    let mut travel: Vec<Vec<String>> = Vec::new();
    for p in &posted_routes {
        let Some(router) = routes.iter().find(|r| r.train_name == p.train_name) else { return Err(best()) };
        let canon = with_ruby_hexes(router.clone(), &router.hexes);
        let same_stops = if p.nodes.is_empty() {
            !p.connections.is_empty() && stop_hexes(p) == node_hexes(&canon)
        } else {
            let (mut ps, mut rs) = (p.nodes.clone(), canon.nodes.clone());
            ps.sort();
            rs.sort();
            ps == rs
        };
        let (stored, stops) = match ruby_form(&p.connections, &canon) {
            Some((mut f, stops)) => {
                let posted_hexes = with_ruby_hexes(p.clone(), &f.hexes).hexes;
                if f.connections.len() == 1 && posted_hexes.iter().rev().eq(f.hexes.iter()) {
                    f.hexes = posted_hexes;
                }
                (f, stops)
            }
            None if same_stops => {
                let stops = canon.nodes.clone();
                (canon, stops)
            }
            None => return Err(best()),
        };
        if !p.nodes.is_empty() && !same_stops {
            return Err(best());
        }
        run.push(stored);
        travel.push(stops);
    }
    let (mut theirs, mut mine): (Vec<&str>, Vec<&str>) =
        (run.iter().map(|r| r.train_name.as_str()).collect(), routes.iter().map(|r| r.train_name.as_str()).collect());
    theirs.sort();
    mine.sort();
    if theirs != mine {
        return Err(best());
    }
    // (priced over the stops in turn: the engine's pricer reads its route's nodes in order, as Ruby's reads its stops)
    let in_turn: Vec<crate::actions::RouteData> =
        run.iter().zip(travel.iter()).map(|(r, t)| crate::actions::RouteData { nodes: t.clone(), revenue: None, ..r.clone() }).collect();
    let prices = crate::g1817::route::price_recorded(&g.game, &corp, &in_turn).map_err(|e| refused(e.message))?;
    let rs: Vec<Value> = run
        .iter()
        .zip(prices.iter())
        .map(|(r, p)| {
            json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "revenue": p,
                   "revenue_str": visited(r).join("-"), "nodes": r.nodes})
        })
        .collect();
    let mut out = Map::new();
    for k in ["type", "entity", "entity_type", "user", "created_at"] {
        if let Some(v) = a.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    out.insert("routes".into(), json!(rs));
    out.insert("extra_revenue".into(), json!(0));
    out.insert("subsidy".into(), json!(0));
    Ok(Value::Object(out))
}
