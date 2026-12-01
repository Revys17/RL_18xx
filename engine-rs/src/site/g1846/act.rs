//! A posted 1846 move checked as the authority checks it (docs/SITE_ENGINE_RS_1846.md): it must match a move of the
//! legal-move generator's Ruby set (`CrossPlayerPolicy::RULES`: an Opal page or a bot may post a cross-player move
//! the site's own menus never offer, and Ruby accepts it), or one of the moves the generator holds back only because
//! Ruby's game stops after them (a sale into the stock round's close cell, an emergency sale into Ruby's `must_spend`
//! dead end, a player's sale of a receivership corporation's shares that Ruby's menu leaves out): the printed rules
//! allow those, the engine goes on by them, so the site takes them when posted. Moves are compared on what decides
//! them (type, entity, company / corporation, the bundle's holders, size and president's certificate, hex / tile /
//! rotation, city, train and its seller and variant, kind, target), a ranged move by its range and step; stored as
//! the generator's wire with the posted price. A run must be the router's (the same trains over the same stops),
//! stored in a form Ruby rebuilds as the router's run with Ruby's `revenue_str` (G1846's: the stops paid in plain,
//! the visited ones not paid in brackets, the bonuses named).

use super::super::game::{refused, SiteGame};
use crate::actions::{Action, RouteData};
use crate::g1846::legal::Move;
use crate::g1846::{Ent, Step};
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

/// (name, holder) of a train id: a corporation's or minor's sym, or "depot".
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

/// The certificates of a posted bundle ("PRR_3"): (corporation, their holders sorted, how many, the president's
/// certificate among them, the bundle's percent). The percent is the action's (`percent`), else the certificates'
/// sum, as Ruby's `ShareBundle.new(shares, percent)`: a bundle with the president's certificate is offered whole
/// and partial (Ruby's `partial_bundles_for_presidents_share`: [PRR_0] at 20 sells the certificate into the pool, at
/// 10 swaps a share back), two different moves on the same certificates.
fn shares_key(g: &SiteGame, a: &Value) -> (String, Vec<String>, usize, bool, i64) {
    let ids: Vec<String> = a.get("shares").and_then(Value::as_array).map(|v| v.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default();
    let mut owners = Vec::new();
    let mut pres = false;
    let mut sum = 0i64;
    for id in &ids {
        let Some((sym, idx)) = id.rsplit_once('_') else { continue };
        let Ok(idx) = idx.parse::<u32>() else { continue };
        if let Some(s) = g.game.g1846_share(sym, idx) {
            owners.push(s.owner.0.clone());
            pres |= s.president;
            sum += i64::from(s.percent);
        }
    }
    owners.sort();
    let corp = ids.first().and_then(|i| i.rsplit_once('_').map(|x| x.0.to_string())).unwrap_or_else(|| sval(a.get("corporation")));
    let percent = ival(a.get("percent").filter(|v| !v.is_null())).unwrap_or(sum);
    (corp, owners, ids.len(), pres, percent)
}

/// The parameters that decide an action's outcome, on the position before it.
fn key(g: &SiteGame, a: &Value) -> Value {
    match atype(a) {
        // (the draft's pick: Ruby ignores the bid's price)
        "bid" => json!([sval(a.get("company"))]),
        "par" => json!([sval(a.get("corporation")), ival(a.get("share_price"))]),
        "buy_shares" | "sell_shares" => {
            let (c, o, n, p, pct) = shares_key(g, a);
            json!([c, o, n, p, pct])
        }
        "lay_tile" => {
            let tile = sval(a.get("tile"));
            let base = tile.rsplit_once('-').map_or(tile.clone(), |x| x.0.to_string());
            json!([sval(a.get("hex")), base, ival(a.get("rotation")).unwrap_or(0)])
        }
        "place_token" => json!([sval(a.get("city"))]),
        "dividend" => json!([sval(a.get("kind"))]),
        "buy_train" => {
            let (name, owner) = train_info(g, &sval(a.get("train")));
            let variant = a.get("variant").filter(|v| !v.is_null()).map(|v| sval(Some(v))).unwrap_or_else(|| name.clone());
            json!([name, owner, variant])
        }
        "discard_train" => json!([train_info(g, &sval(a.get("train"))).0]),
        "buy_company" => json!([sval(a.get("company"))]),
        "assign" => json!([sval(a.get("target")), a.get("target_type").filter(|v| !v.is_null()).map(|v| sval(Some(v)))]),
        _ => json!([]),
    }
}

/// The price a posted action chose: a train's, a company's.
fn price_of(a: &Value) -> Option<i64> {
    match atype(a) {
        "buy_train" | "buy_company" => ival(a.get("price")),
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
    // a company's issue or redemption: Ruby trusts the action's `share_price`; the site takes the bundle's own
    if let (Some(sp), Some(p)) = (m.share_price, posted.get("share_price").filter(|v| !v.is_null())) {
        if ival(Some(p)) != Some(sp as i64) {
            return false;
        }
    }
    match (&m.price, price_of(posted)) {
        (Some(r), Some(p)) => {
            let p = p as i32;
            p >= r.lo && p <= r.hi && (p - r.lo) % r.step.max(1) == 0
        }
        (Some(_), None) => false,
        (None, p) => match atype(posted) {
            "buy_train" | "buy_company" => p == ival(w.get("price")),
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

/// The generator's moves now under a policy, before its fallbacks: (offered, held back), each with its wire form.
pub fn split_moves(g: &mut SiteGame, policy: CrossPlayerPolicy) -> (Vec<(Move, Value)>, Vec<(Move, Value)>) {
    let (out, held) = g.game.g1846_legal_moves_split(policy);
    let wire = |g: &SiteGame, v: Vec<Move>| -> Vec<(Move, Value)> {
        v.into_iter()
            .map(|m| {
                let w = g.game.g1846_move_wire(&m);
                (m, w)
            })
            .collect()
    };
    (wire(g, out), wire(g, held))
}

/// Whether a move crosses players (the own-only rule): a train from a corporation another player presides, a private
/// or minor another player owns (Ruby's set has them; the site's menus don't).
pub fn cross_player(game: &crate::game::BaseGame, m: &Move) -> bool {
    match &m.action {
        Action::BuyTrain { entity_id, train_name, .. } => {
            let Some((at, _)) = game.g1846_find_train(train_name) else { return false };
            let from = match at {
                crate::g1846::trains::TrainAt::Corp(c) => c,
                _ => return false,
            };
            if &from == entity_id {
                return false;
            }
            super::corp_owner(game, &from) != super::corp_owner(game, entity_id)
        }
        Action::BuyCompany { entity_id, company_sym, .. } => {
            let Some(i) = game.g1846_co_idx(company_sym) else { return false };
            let owner = game.companies[i].owner.player_id();
            owner.is_some() && owner != super::corp_owner(game, entity_id)
        }
        _ => false,
    }
}

/// Check a posted move (not a run): Ok(the action to store) or Err(refused: words).
pub fn check_move(g: &mut SiteGame, a: &Value) -> Result<Value, String> {
    let (moves, held) = split_moves(g, CrossPlayerPolicy::RULES);
    for (m, w) in moves.iter().chain(held.iter()) {
        if same(g, a, w, m) {
            return Ok(canonical(g, a, w, m));
        }
    }
    let all: Vec<(Move, Value)> = moves.into_iter().chain(held).collect();
    Err(refused(why_not(g, a, &all)))
}

/// Why a posted move matches nothing: the engine's own words where it refuses it (Ruby's dead ends: the printed rules'
/// refusals), else which part is not on offer.
fn why_not(g: &mut SiteGame, posted: &Value, moves: &[(Move, Value)]) -> String {
    let t = atype(posted);
    let ent = sval(posted.get("entity"));
    let ent_site = match posted.get("entity_type").and_then(Value::as_str) {
        Some("player") => ent.parse::<u32>().map(|p| super::super::menu::player_name(g, p)).unwrap_or(ent.clone()),
        _ => ent.clone(),
    };
    if super::active(&g.game).is_none() {
        return "Nobody may act now".into();
    }
    if let Some(words) = issue_timing_refusal(g, posted) {
        return words;
    }
    // the engine's own refusal, where it refuses the move (on a copy)
    let engine_says = super::super::json::action_from_json(posted).ok().and_then(|action| {
        let mut c = g.clone();
        c.site_log = false;
        super::apply::set_pending(&mut c, posted);
        c.game.process_action_internal(&action).err().map(|e| e.message)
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
            return format!("{p} is not a price on offer ({} to {}, in steps of {})", r.lo, r.hi, r.step);
        }
        if m.share_price.is_some() {
            return format!("{} is not on offer at that share price", t.replace('_', " "));
        }
        return format!("{} is not on offer at that price", t.replace('_', " "));
    }
    if let Some(e) = engine_says {
        return e;
    }
    format!("That {} is not on offer", t.replace('_', " "))
}

/// Rules 6.2 (the default; §15 of docs/SITE_ENGINE_RS_1846.md): a corporation's issue or redemption posted after its
/// step A -- its own lay, station, track-step pass or run this turn -- which Ruby (and the optional rule
/// `issue_until_dividends`) takes until Dividend. None when the post isn't that (the emergency issue in BuyTrain is
/// another move).
pub fn issue_timing_refusal(g: &SiteGame, posted: &Value) -> Option<String> {
    let t = atype(posted);
    if !matches!(t, "sell_shares" | "buy_shares") || posted.get("entity_type").and_then(Value::as_str) != Some("corporation") {
        return None;
    }
    let game = &g.game;
    let corp = sval(posted.get("entity"));
    if game.g1846_or_entity().as_deref() != Some(corp.as_str()) || game.g1846_issue_window_open() {
        return None;
    }
    let (_, step, _) = super::active(game)?;
    if step == Step::BuyTrain {
        return None;
    }
    // Ruby's IssueShares would take it: the step open, the move one of its
    let i = game.r46().steps.iter().position(|s| *s == Step::IssueShares)?;
    if !game.g1846_step_active(i) || !game.g1846_issue_actions(&Ent::Corp(corp.clone())).contains(&t) {
        return None;
    }
    Some(issue_closed_words(&corp))
}

/// The words of the closed issue window (rules 6.2).
pub fn issue_closed_words(corp: &str) -> String {
    format!(
        "{corp} may issue or redeem shares only as the first step of its turn (1846 rules 6.2), before it lays track, \
         places a station or runs; it has begun those steps this turn. (A table may play the optional rule \
         \"Issue or redeem until dividends (18xx.games)\".)"
    )
}

/// The engine's words when the acting player has no move: the own-only rule's (only deals with other players'
/// companies are left), else that nothing is open.
pub fn dead_end(others_left_out: bool) -> String {
    if others_left_out {
        "The only moves left are deals with other players' companies, which this site doesn't offer".into()
    } else {
        "No move is open to you here".into()
    }
}

/// The router's run for the operating corporation now (cached per position: one router call serves the menu, the
/// auto-route, the check and a receivership's automatic run).
pub fn router_run(g: &mut SiteGame, corp: &str) -> Vec<RouteData> {
    if let Some((n, c, run)) = &g.g1846.route_cache {
        if *n == g.engine_count && c == corp {
            return run.clone();
        }
    }
    let run = g.game.g1846_auto_routes(corp).routes;
    g.g1846.route_cache = Some((g.engine_count, corp.to_string(), run.clone()));
    run
}

/// The engine's node of a stop signature ("D6-3": Ruby `Node#signature`, the index in `tile.nodes`: cities, towns,
/// offboards).
fn node_of(game: &crate::game::BaseGame, sig: &str) -> Option<crate::g1846::graph::Node> {
    use crate::g1846::graph::{Node, NodeKind};
    let (hex, idx) = sig.rsplit_once('-')?;
    let idx: usize = idx.parse().ok()?;
    let &hi = game.hex_idx.get(hex)?;
    let t = &game.hexes[hi].tile;
    let (c, tw) = (t.cities.len(), t.towns.len());
    let (kind, index) = if idx < c {
        (NodeKind::City, idx)
    } else if idx < c + tw {
        (NodeKind::Town, idx - c)
    } else if idx < c + tw + t.offboards.len() {
        (NodeKind::Offboard, idx - c - tw)
    } else {
        return None;
    };
    Some(Node { hex: hi, kind, index })
}

/// The stops a train pays of the stops it visits in turn (Ruby `compute_stops`: a plain train every stop; an N/M
/// train the first best N of them with a token, `visits.combination(n).max_by`).
fn paid_stops(facts: &[crate::g1846::route::StopFacts], pay: usize, visit: usize) -> Vec<bool> {
    let n = facts.len();
    if pay >= visit || n <= pay {
        return vec![true; n];
    }
    let mut best: Option<(i32, Vec<usize>)> = None;
    let mut idx: Vec<usize> = (0..pay).collect();
    loop {
        if idx.iter().any(|&i| facts[i].tokened) {
            let sel: Vec<&crate::g1846::route::StopFacts> = idx.iter().map(|&i| &facts[i]).collect();
            let r = crate::g1846::route::revenue_for_stops(&sel);
            if best.as_ref().map_or(true, |(b, _)| r > *b) {
                best = Some((r, idx.clone()));
            }
        }
        let mut i = pay;
        while i > 0 && idx[i - 1] == n - pay + (i - 1) {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        idx[i - 1] += 1;
        for j in i..pay {
            idx[j] = idx[j - 1] + 1;
        }
    }
    let mut out = vec![false; n];
    if let Some((_, sel)) = best {
        for i in sel {
            out[i] = true;
        }
    }
    out
}

/// G1846#revenue_str of each route of a run (`stops` each route's stops in turn): the route's hexes, a visited stop
/// the train doesn't pay in brackets, then " + Boomtown", " + Meat-Packing", " + Port" for an assignment the
/// corporation and a paid stop's hex share, " + E/W" when both an east and a west stop pay, " + Mail Contract" on
/// the longest route of a corporation holding the Mail Contract.
pub fn revenue_strs(g: &SiteGame, corp: &str, run: &[RouteData], stops: &[Vec<String>]) -> Vec<String> {
    let game = &g.game;
    let mail = game.g1846_has_mail(corp);
    // the longest route (max_by [visited stops, train id]: the first of the greatest)
    let longest = (0..run.len()).fold(None::<usize>, |best, i| match best {
        Some(b) if (stops[b].len(), &run[b].train_name) >= (stops[i].len(), &run[i].train_name) => Some(b),
        _ => Some(i),
    });
    let ci = game.corp_idx.get(corp).copied();
    run.iter()
        .zip(stops.iter())
        .enumerate()
        .map(|(ri, (r, st))| {
            let nodes: Vec<crate::g1846::graph::Node> = st.iter().filter_map(|s| node_of(game, s)).collect();
            let facts: Vec<crate::g1846::route::StopFacts> = nodes.iter().map(|&n| game.g1846_stop_facts(corp, n)).collect();
            let (pay, visit) = ci
                .and_then(|ci| game.corporations[ci].trains.iter().find(|t| t.id == r.train_name))
                .map(|t| game.g1846_train_distance(t))
                .unwrap_or((u32::MAX, u32::MAX));
            let paid = paid_stops(&facts, pay as usize, visit as usize);
            let paid_hexes: Vec<String> = nodes.iter().zip(paid.iter()).filter(|(_, p)| **p).map(|(n, _)| game.hexes[n.hex].id.clone()).collect();
            let mut s = r.hexes.iter().map(|h| if paid_hexes.contains(h) { h.clone() } else { format!("({h})") }).collect::<Vec<_>>().join("-");
            let paid_facts: Vec<&crate::g1846::route::StopFacts> = facts.iter().zip(paid.iter()).filter(|(_, p)| **p).map(|(f, _)| f).collect();
            for (co, desc) in [(crate::g1846::operating::BOOMTOWN, "Boomtown"), (crate::g1846::operating::MPC, "Meat-Packing"), (crate::g1846::stock::STEAMBOAT, "Port")] {
                if paid_facts.iter().any(|f| f.bonus.iter().any(|(c, _)| *c == co)) {
                    s.push_str(&format!(" + {desc}"));
                }
            }
            if paid_facts.iter().any(|f| f.east.is_some()) && paid_facts.iter().any(|f| f.west.is_some()) {
                s.push_str(" + E/W");
            }
            if mail && longest == Some(ri) {
                s.push_str(" + Mail Contract");
            }
            s
        })
        .collect()
}

/// The router's run for `corp` in the form `act` stores it: each route with Ruby's fields (`hexes`, `revenue`,
/// `revenue_str`, `nodes`, `connections`), `extra_revenue` / `subsidy` 0.
pub fn router_action(g: &mut SiteGame, corp: &str) -> Value {
    let routes = router_run(g, corp);
    let posted = json!({"type": "run_routes", "entity": corp, "entity_type": if super::is_minor(&g.game, corp) { "minor" } else { "corporation" },
                        "routes": routes.iter().map(|r| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "nodes": r.nodes})).collect::<Vec<_>>()});
    checked_run(g, &posted).unwrap_or(posted)
}

/// A posted run: it must be the router's (the same trains, each over the same stops: a route's `nodes`, or, posted
/// without them, the hexes its connections end on); stored with Ruby's fields and `extra_revenue` / `subsidy` 0. Each
/// route is stored with the posted connections where Ruby rebuilds them as the router's route, else in the router's
/// form.
pub fn checked_run(g: &mut SiteGame, a: &Value) -> Result<Value, String> {
    use super::super::g1822::act::{node_hexes, ruby_form, stop_hexes, with_ruby_hexes};
    let corp = sval(a.get("entity"));
    let runs_now = matches!(super::active(&g.game), Some((_, Step::Route, Ent::Corp(c))) if c == corp)
        && g.game.g1846_route_actions(&Ent::Corp(corp.clone())).contains(&"run_routes");
    if !runs_now {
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
    let kind = |id: &str| g.game.g1846_find_train(id).map(|(_, t)| t.name).unwrap_or_default();
    let mut used = vec![false; routes.len()];
    let mut run: Vec<RouteData> = Vec::new();
    let mut travel: Vec<Vec<String>> = Vec::new();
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
                Some((mut f, stops)) => {
                    let posted_hexes = with_ruby_hexes(p.clone(), &f.hexes).hexes;
                    if f.connections.len() == 1 && posted_hexes.iter().rev().eq(f.hexes.iter()) {
                        f.hexes = posted_hexes;
                    }
                    Some((f, stops))
                }
                None if same_stops => {
                    let stops = canon.nodes.clone();
                    Some((canon, stops))
                }
                None => None,
            };
            if let Some((mut f, stops)) = stored {
                if !p.nodes.is_empty() && !same_stops {
                    continue;
                }
                f.train_name = p.train_name.clone();
                found = Some((i, f, stops));
                break;
            }
        }
        let Some((i, f, stops)) = found else { return Err(best()) };
        used[i] = true;
        run.push(f);
        travel.push(stops);
    }
    if used.iter().any(|u| !u) {
        return Err(best());
    }
    // (priced over the stops in turn: the engine's pricer reads its route's connections, as Ruby's)
    let bare: Vec<RouteData> = run.iter().map(|r| RouteData { revenue: None, ..r.clone() }).collect();
    let prices = crate::g1846::route::price_recorded(&g.game, &corp, &bare).map_err(|e| refused(e.message))?;
    let strs = revenue_strs(g, &corp, &run, &travel);
    let rs: Vec<Value> = run
        .iter()
        .zip(prices.iter())
        .zip(strs.iter())
        .map(|((r, p), s)| json!({"train": r.train_name, "connections": r.connections, "hexes": r.hexes, "revenue": p, "revenue_str": s, "nodes": r.nodes}))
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
