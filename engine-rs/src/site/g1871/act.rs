//! A posted 1871 move checked as the authority checks it (docs/SITE_ENGINE_RS_1871.md): it must match a move of the
//! legal-move generator's Ruby set (`CrossPlayerPolicy::RULES`: an Opal page may post a cross-player move the site's
//! own menus never offer -- another player's corporation's train, another player's Hunslet -- and Ruby accepts it).
//! Moves are compared on what decides them (type, entity and its type, company / corporation, the bundle's holders,
//! size and president's certificate, the Union Bank's `purchase_for` / `borrow_from`, a par's cell, the split's
//! choice, hex / tile / rotation, city, train and its seller, kind), a ranged move (a bid, another corporation's train,
//! the Hunslet's sale, the split's money) by its range and step; stored as the generator's wire with the posted price
//! (or amount). A run must be the router's (the same trains over the same stops), stored in a form Ruby rebuilds as
//! the router's run with the site's Ruby's `revenue_str` (Game::Base's over `Route#visited_hexes`, rl18xx-next
//! c57803b: the stops' hexes in the order the train reaches them; `revenue_str_of`).

use super::super::game::{refused, SiteGame};
use crate::actions::{Action, RouteData};
use crate::g1871::legal::Move;
use crate::g1871::{Ent, Step};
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

pub(crate) fn ival(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64)),
        Some(Value::String(s)) => s.split(',').next().and_then(|x| x.trim().parse().ok()),
        _ => None,
    }
}

/// (name, holder) of a train id: a corporation's sym, "depot", or "" (gone).
pub fn train_info(g: &SiteGame, id: &str) -> (String, String) {
    if let Some((owner, t)) = g.game.g1871_find_owned_train(id) {
        return (t.name, owner);
    }
    for t in g.game.depot.trains.iter().chain(g.game.depot.discarded.iter()) {
        if t.id == id {
            return (t.name.clone(), "depot".into());
        }
    }
    (id.rsplit_once('-').map_or(id, |x| x.0).to_string(), String::new())
}

/// The certificates of a posted bundle ("Gt_3", "mainline_2"): (corporation, their holders sorted, how many, the
/// president's certificate among them, the bundle's percent: the action's, else the certificates' sum).
fn shares_key(g: &SiteGame, a: &Value) -> (String, Vec<String>, usize, bool, i64) {
    let ids: Vec<String> = a.get("shares").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let st = g.game.g71();
    let mut owners = Vec::new();
    let mut pres = false;
    let mut sum = 0i64;
    let mut corp = String::new();
    for id in &ids {
        if let Some(i) = g.game.g1871_share_by_id(id) {
            let s = &st.shares.all[i];
            owners.push(s.owner.0.clone());
            pres |= s.president;
            sum += i64::from(s.percent);
            corp = s.corp.clone();
        }
    }
    owners.sort();
    if corp.is_empty() {
        corp = ids.first().and_then(|i| i.rsplit_once('_').map(|x| x.0.to_string())).unwrap_or_else(|| sval(a.get("corporation")));
    }
    let percent = ival(a.get("percent").filter(|v| !v.is_null())).unwrap_or(sum);
    (corp, owners, ids.len(), pres, percent)
}

/// A `purchase_for` / `borrow_from` player id (None when absent or not a player's).
fn player_ref(a: &Value, k: &str) -> Option<i64> {
    if a.get(format!("{k}_type")).and_then(Value::as_str).is_some_and(|t| t != "player") {
        return None;
    }
    ival(a.get(k).filter(|v| !v.is_null()))
}

/// The parameters that decide an action's outcome, on the position before it.
fn key(g: &SiteGame, a: &Value) -> Value {
    match atype(a) {
        "offer" | "bid" | "buy_company" => json!([sval(a.get("company"))]),
        "par" => {
            // the cell: its id ("74,4,1"), or its price (the par cells' prices are distinct)
            json!([sval(a.get("corporation")), ival(a.get("share_price")), player_ref(a, "purchase_for"), player_ref(a, "borrow_from")])
        }
        "buy_shares" | "sell_shares" => {
            let (c, o, n, p, pct) = shares_key(g, a);
            json!([c, o, n, p, pct, player_ref(a, "purchase_for"), player_ref(a, "borrow_from")])
        }
        "split" => json!([sval(a.get("corporation"))]),
        "lay_tile" => {
            let tile = sval(a.get("tile"));
            let base = tile.rsplit_once('-').map_or(tile.clone(), |x| x.0.to_string());
            json!([sval(a.get("hex")), base, ival(a.get("rotation")).unwrap_or(0)])
        }
        "place_token" => json!([sval(a.get("city"))]),
        "dividend" => json!([sval(a.get("kind"))]),
        "buy_train" => {
            let (name, owner) = train_info(g, &sval(a.get("train")));
            json!([name, owner])
        }
        "discard_train" => json!([sval(a.get("train"))]),
        _ => json!([]),
    }
}

/// The price a posted action chose: a bid's, a train's, a company's; the split's money amount.
fn price_of(a: &Value) -> Option<i64> {
    match atype(a) {
        "bid" | "buy_train" | "buy_company" => ival(a.get("price")),
        "choose" => ival(a.get("choice")),
        _ => None,
    }
}

/// Whether two entity types name the same kind of entity (a page may leave it out).
fn same_entity_type(w: &Value, posted: &Value) -> bool {
    match (w.get("entity_type").and_then(Value::as_str), posted.get("entity_type").and_then(Value::as_str)) {
        (Some(a), Some(b)) => a == b,
        _ => true,
    }
}

/// Whether the posted action is the generated move `m` (wire `w`).
fn same(g: &SiteGame, posted: &Value, w: &Value, m: &Move) -> bool {
    if atype(w) != atype(posted) || sval(w.get("entity")) != sval(posted.get("entity")) || !same_entity_type(w, posted) {
        return false;
    }
    if key(g, w) != key(g, posted) {
        return false;
    }
    match (&m.price, price_of(posted)) {
        (Some(r), Some(p)) => {
            let p = p as i32;
            p >= r.lo && p <= r.hi && (p - r.lo) % r.step.max(1) == 0
        }
        (Some(_), None) => false,
        (None, p) => match atype(posted) {
            "buy_train" | "buy_company" | "bid" => p == ival(w.get("price")),
            // the split's other choices: a branch, a token's index, a cell, a train, done, yes / no
            "choose" => sval(w.get("choice")) == sval(posted.get("choice")),
            _ => true,
        },
    }
}

/// The stored form of a matched move: the generator's wire, the posted price (or amount) kept.
fn canonical(posted: &Value, w: &Value, m: &Move) -> Value {
    let mut out = w.clone();
    if m.price.is_some() {
        match atype(w) {
            "choose" => {
                if let Some(p) = posted.get("choice") {
                    out["choice"] = json!(ival(Some(p)).unwrap_or(0));
                }
            }
            _ => {
                if let Some(p) = posted.get("price") {
                    out["price"] = json!(ival(Some(p)).unwrap_or(0));
                }
            }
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

/// The generator's moves now under a policy, each with its wire form (no fallback: the RESTRICTED list is Ruby's
/// set less the cross-player moves, `cross_player`).
pub fn moves(g: &mut SiteGame) -> Vec<(Move, Value)> {
    let list = g.game.g1871_legal_moves_with(CrossPlayerPolicy::RULES);
    list.into_iter()
        .map(|m| {
            let w = g.game.g1871_move_wire(&m);
            (m, w)
        })
        .collect()
}

/// Whether a move crosses players (the own-only rule, exactly the generator's RESTRICTED filter): a train from a
/// corporation another player acts for, a private another player owns (the Hunslet bought into a corporation). The
/// Union Bank's purchases are its owner's only in both sets.
pub fn cross_player(game: &crate::game::BaseGame, m: &Move) -> bool {
    match &m.action {
        Action::BuyTrain { entity_id, train_name, from, .. } => {
            if from == "depot" {
                return false;
            }
            let owner = game.g1871_find_owned_train(train_name).map(|(o, _)| o).unwrap_or_else(|| from.clone());
            if &owner == entity_id {
                return false;
            }
            game.g1871_corp_player(&owner) != game.g1871_corp_player(entity_id)
        }
        Action::BuyCompany { entity_id, company_sym, .. } => {
            let Some(i) = game.g1871_co_idx(company_sym) else { return false };
            let owner = game.companies[i].owner.player_id();
            owner != game.g1871_corp_player(entity_id)
        }
        _ => false,
    }
}

/// Check a posted move (not a run): Ok(the action to store) or Err(refused: words).
pub fn check_move(g: &mut SiteGame, a: &Value) -> Result<Value, String> {
    let all = moves(g);
    for (m, w) in &all {
        if same(g, a, w, m) {
            let mut out = canonical(a, w, m);
            if let Some(shares) = posted_certificates(g, a, w) {
                out["shares"] = shares;
            }
            return Ok(out);
        }
    }
    Err(refused(why_not(g, a, &all)))
}

/// The posted certificates of a share move that matched a generated one naming others of the same holders, size,
/// president's certificate and percent (`shares_key`), when the engine takes them as posted (on a copy, with no Ruby
/// leniency noted): they are the player's choice, and Ruby's (which takes the bundle it is given). Not always the same
/// state as the generator's: an exchange names the reserved share the player picked. (A treasury sale's bundle is
/// Ruby's own since the generator builds it from the buyable shares, `g1871_treasury_bundles`; before, the Shortline's
/// cumulative bundle could hold a reserved exchange share where the record names buyable ones: rl18xx-next's authority
/// replay, scrape 254771 @280.) None when they are the generator's, or the engine refuses them.
fn posted_certificates(g: &SiteGame, posted: &Value, w: &Value) -> Option<Value> {
    if !matches!(atype(w), "buy_shares" | "sell_shares") {
        return None;
    }
    let ids = |a: &Value| -> Vec<String> {
        let mut v: Vec<String> = a.get("shares").and_then(Value::as_array).into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect();
        v.sort();
        v
    };
    let mine = ids(posted);
    if mine.is_empty() || mine == ids(w) {
        return None;
    }
    let mut trial = w.clone();
    trial["shares"] = posted.get("shares")?.clone();
    let action = super::super::json::action_from_json(&trial).ok()?;
    let mut c = g.game.clone_for_search_without_log();
    let lenient = c.g71().leniencies.len();
    c.g1871_set_pending(super::pending_of(&trial));
    c.process_action_internal(&action).ok()?;
    (c.g71().leniencies.len() == lenient).then(|| trial["shares"].clone())
}

/// Why a posted move matches nothing: the engine's own words where it refuses it (Ruby's dead ends: the printed rules'
/// refusals), else which part is not on offer.
fn why_not(g: &mut SiteGame, posted: &Value, moves: &[(Move, Value)]) -> String {
    let t = atype(posted);
    let ent = sval(posted.get("entity"));
    let ent_site = match posted.get("entity_type").and_then(Value::as_str) {
        Some("player") if ent == "-1" => "The Union Bank".to_string(),
        Some("player") => ent.parse::<u32>().map(|p| super::super::menu::player_name(g, p)).unwrap_or(ent.clone()),
        _ => ent.clone(),
    };
    if super::active(&g.game).is_none() {
        return "Nobody may act now".into();
    }
    // the engine's own refusal, where it refuses the move (on a copy)
    let engine_says = super::super::json::action_from_json(posted).ok().and_then(|action| {
        let mut c = g.game.clone_for_search_without_log();
        c.g1871_set_pending(super::pending_of(posted));
        c.process_action_internal(&action).err().map(|e| e.message)
    });
    if !moves.iter().any(|(_, w)| sval(w.get("entity")) == ent) {
        if let Some(e) = engine_says {
            return e;
        }
        return format!("{ent_site} may not act now");
    }
    let same_type: Vec<&(Move, Value)> = moves.iter().filter(|(_, w)| atype(w) == t && sval(w.get("entity")) == ent).collect();
    if same_type.is_empty() {
        if let Some(e) = engine_says {
            return e;
        }
        return format!("{ent_site} may not {} now", t.replace('_', " "));
    }
    let k = key(g, posted);
    if let Some((m, _)) = same_type.iter().find(|(_, w)| key(g, w) == k) {
        if let (Some(r), Some(p)) = (&m.price, price_of(posted)) {
            return format!("{p} is not on offer ({} to {}, in steps of {})", r.lo, r.hi, r.step);
        }
        if let Some(e) = engine_says {
            return e;
        }
        return format!("{} is not on offer like that", t.replace('_', " "));
    }
    if let Some(e) = engine_says {
        return e;
    }
    format!("That {} is not on offer", t.replace('_', " "))
}

/// The words when the acting player has no move: the own-only rule's (only deals with other players' companies are
/// left), else that nothing is open.
pub fn dead_end(others_left_out: bool) -> String {
    if others_left_out {
        "The only moves left are deals with other players' companies, which this site doesn't offer".into()
    } else {
        "No move is open to you here".into()
    }
}

/// The router's run for the operating corporation now (cached per position: one router call serves the menu, the
/// auto-route and the check).
pub fn router_run(g: &mut SiteGame, corp: &str) -> Vec<RouteData> {
    if let Some((n, c, run)) = &g.g1871.route_cache {
        if *n == g.engine_count && c == corp {
            return run.clone();
        }
    }
    let run = g.game.g1871_auto_routes(corp).routes;
    g.g1871.route_cache = Some((g.engine_count, corp.to_string(), run.clone()));
    run
}

/// The site's Ruby's `revenue_str` of a route (G1871 keeps Game::Base's, which rl18xx-next's fork reads over
/// `Route#visited_hexes` since c57803b: the stops' hexes in the order the train reaches them, the connections' nodes in
/// turn), as the 1822 family's (`g1822::act::visited`). Not the route's `hexes` joined: a route stored with its hexes
/// the other way round (["D14", "F14"] over the chain F14-E15-D14) reads "F14-D14" in Ruby.
pub(crate) fn revenue_str_of(r: &RouteData) -> String {
    super::super::g1822::act::visited(r).join("-")
}

/// The router's run for `corp` in the form `act` stores it: each route with Ruby's fields (`hexes`, `revenue`,
/// `revenue_str`, `nodes`, `connections`), `extra_revenue` 0.
pub fn router_action(g: &mut SiteGame, corp: &str) -> Value {
    let routes = router_run(g, corp);
    let posted = json!({"type": "run_routes", "entity": corp, "entity_type": "corporation",
                        "routes": routes.iter().map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes})).collect::<Vec<_>>()});
    checked_run(g, &posted).unwrap_or(posted)
}

/// Whether the corporation runs trains now (Route is the active step and `run_routes` among its actions).
pub fn runs_now(g: &SiteGame, corp: &str) -> bool {
    match super::active(&g.game) {
        Some((bi, Step::Route, Ent::Corp(c))) if c == corp => g.game.g1871_step_actions(bi, &Ent::Corp(c.clone())).contains(&"run_routes"),
        _ => false,
    }
}

/// A posted run: it must be the router's (the same trains, each over the same stops: a route's `nodes`, or, posted
/// without them, the hexes its connections end on); stored with Ruby's fields and `extra_revenue` 0. Each route is
/// stored with the posted connections where Ruby rebuilds them as the router's route, else in the router's form.
pub fn checked_run(g: &mut SiteGame, a: &Value) -> Result<Value, String> {
    use super::super::g1822::act::{node_hexes, ruby_form, stop_hexes, with_ruby_hexes};
    let corp = sval(a.get("entity"));
    if !runs_now(g, &corp) {
        return Err(refused(format!("{corp} may not run trains now")));
    }
    let routes = router_run(g, &corp);
    let best = || {
        let total: i32 = routes.iter().map(|r| r.revenue.unwrap_or(0)).sum();
        refused(format!("Only the best run can be posted for {corp} in this title on this site (the auto-router's, ${total})"))
    };
    let Ok(Action::RunRoutes { routes: posted_routes, .. }) = super::super::json::action_from_json(a) else {
        return Err(refused("A run needs its routes"));
    };
    // each posted route against a router's route of a train of the same type (two unrun trains of a type are the
    // same train to the run: the router's own pairing first), the posted train kept
    let kind = |id: &str| g.game.g1871_find_owned_train(id).map(|(_, t)| t.name).unwrap_or_default();
    let mut used = vec![false; routes.len()];
    let mut run: Vec<RouteData> = Vec::new();
    let mut posted_ids: Vec<&str> = Vec::new();
    for p in &posted_routes {
        if posted_ids.contains(&p.train_name.as_str()) {
            return Err(refused("Cannot run train twice"));
        }
        posted_ids.push(p.train_name.as_str());
        let mut order: Vec<usize> = (0..routes.len()).filter(|&i| !used[i] && routes[i].train_name == p.train_name).collect();
        order.extend((0..routes.len()).filter(|&i| !used[i] && routes[i].train_name != p.train_name && kind(&routes[i].train_name) == kind(&p.train_name)));
        let mut found = None;
        for i in order {
            let router = &routes[i];
            let canon = with_ruby_hexes(router.clone(), &router.hexes);
            let same_stops = if p.nodes.is_empty() {
                !p.connections.is_empty() && stop_hexes(p) == node_hexes(&canon)
            } else {
                let (mut ps, mut rs) = (p.nodes.clone(), canon.nodes.clone());
                ps.sort();
                rs.sort();
                ps == rs
            };
            let stored = match ruby_form(&p.connections, &canon) {
                Some((mut f, _)) => {
                    let posted_hexes = with_ruby_hexes(p.clone(), &f.hexes).hexes;
                    if f.connections.len() == 1 && posted_hexes.iter().rev().eq(f.hexes.iter()) {
                        f.hexes = posted_hexes;
                    }
                    Some(f)
                }
                None if same_stops => Some(canon),
                None => None,
            };
            if let Some(mut f) = stored {
                if !p.nodes.is_empty() && !same_stops {
                    continue;
                }
                f.train_name = p.train_name.clone();
                found = Some((i, f));
                break;
            }
        }
        let Some((i, f)) = found else { return Err(best()) };
        used[i] = true;
        run.push(f);
    }
    if used.iter().any(|u| !u) {
        return Err(best());
    }
    // (priced over the stops in turn: the engine's pricer reads its route's connections, as Ruby's)
    let bare: Vec<RouteData> = run.iter().map(|r| RouteData { revenue: None, ..r.clone() }).collect();
    let prices = crate::g1871::route::price_recorded(&g.game, &corp, &bare).map_err(|e| refused(e.message))?;
    let rs: Vec<Value> = run
        .iter()
        .zip(prices.iter())
        .map(|(r, p)| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "revenue": p, "revenue_str": revenue_str_of(r), "nodes": r.nodes}))
        .collect();
    let mut out = Map::new();
    for k in ["type", "entity", "entity_type", "user", "created_at"] {
        if let Some(v) = a.get(k) {
            out.insert(k.into(), v.clone());
        }
    }
    out.insert("routes".into(), json!(rs));
    out.insert("extra_revenue".into(), json!(0));
    Ok(Value::Object(out))
}
