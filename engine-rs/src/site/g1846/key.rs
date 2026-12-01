//! The shadow key of a 1846 position (docs/SITE_ENGINE_RS_1846.md §4.5): v2's fields in Ruby's terms (the twin of
//! rl18xx-next `lib/engine_shadow.rb` `capture`) and the fields only 1846 has. Players by their site ids. The key is
//! the server's: it holds what the views hide (the draft's deck and picks).
//!
//! | Field | Ruby |
//! |---|---|
//! | `corps` | `@game.corporations` (in play: the GREEN group's removals and the closed ones gone), v2's fields; `ipo` the treasury's percent (`ipo_shares`), `market` the pool's, `par` the market price once parred (`always_market_price`) |
//! | `corps[sym].receivership` | `corporation.receivership?` |
//! | `corps[sym].certs` | `@game.share_pool`'s certificates of the corporation as `[id, percent, holder]` sorted by index (`<sym>_<index>`); holder `p<id>`, `c<sym>`, `market` |
//! | `minors` | `@game.minors` (MS, BIG4 while open): `{owner, cash, trains, tokens}` (`minor.owner&.id`, `cash`, `trains.map(&:id)`, the station's `"<hex>-<city index>"`) |
//! | `draft` | while the draft runs: DraftDistribution's `companies` (the deck, ids, top first) and `choices` (`[[player id, [company ids]]...]` in the hash's order) |
//! | `removals` | `@removals.map(&:id)` |
//! | `cert_limit` | `@cert_limit` |
//! | `emergency_issued` | the operating round's `emergency_issued` (false outside it) |
//! | `assignments` | `{hex id => [company ids sorted]}` and `{"corp:<sym>" => [...]}` (`hex.assignments`, `corporation.assignments`, the minors' too) |
//! | `reservations` | each city's reservations with one: `{"<hex>-<city index>" => [corporation or company id or nil, ...]}` |
//! | `last_sale` | the operating round's BuyTrain step's `last_share_sold_price` and `last_share_issued_price`: `[sold, issued]` (nil outside an emergency) |
//! | `or_order` | the operating round's operators in order (`@round.entities.map(&:id)`; OR 1.1 by ascending price) |
//! | `paired_lay` | SpecialTrack's `@company` (a company between its two lays: MC, O&I, Little Miami) |
//! | `bankrupt` | the bankrupt players' ids |

use super::super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1846::RoundKind;
use serde_json::{json, Map, Value};

/// A station's place "<hex>-<city index>" (Ruby `token_place`).
fn token_places(game: &crate::game::BaseGame, sym: &str) -> Vec<String> {
    let Some(&ci) = game.corp_idx.get(sym) else { return Vec::new() };
    let mut out = Vec::new();
    let mut seen: Vec<(String, usize)> = Vec::new();
    for t in game.corporations[ci].tokens.iter().filter(|t| t.used) {
        let hex = &t.city_hex_id;
        let Some(h) = game.hex_ref(hex) else {
            out.push(format!("{hex}-?"));
            continue;
        };
        let idx = h.tile.cities.iter().enumerate().position(|(k, c)| !seen.contains(&(hex.clone(), k)) && c.tokens.iter().flatten().any(|x| x.corporation_id == sym));
        match idx {
            Some(k) => {
                seen.push((hex.clone(), k));
                out.push(format!("{hex}-{k}"));
            }
            None => out.push(format!("{hex}-?")),
        }
    }
    out
}

/// Ruby `priority_deal_player` (G1846: the first player during the draft): in a round of players (its current entity
/// a player) the one after the last to act (the first when nobody has), otherwise the first player.
pub fn priority(g: &SiteGame) -> Option<u32> {
    let game = &g.game;
    let players: Vec<u32> = game.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
    if players.is_empty() {
        return None;
    }
    if game.r46().kind == RoundKind::Draft {
        return game.players.first().map(|p| g.site_id(p.id));
    }
    let player_now = matches!(super::ruby_current_entity(game), Some(crate::g1846::Ent::Player(_)));
    let p = if player_now {
        match game.r46().last_to_act.and_then(|l| players.iter().position(|x| *x == l)) {
            Some(i) => players[(i + 1) % players.len()],
            None => players[0],
        }
    } else {
        players[0]
    };
    Some(g.site_id(p))
}

/// The shadow key of the position now, after `last` (the raw action it follows).
pub fn key(g: &mut SiteGame, last: Option<&Value>) -> Value {
    let finished = g.game.finished;
    let game = &g.game;
    let st = game.g46();
    let active = super::active(game);
    let acting: Vec<u32> = if finished { Vec::new() } else { super::active_players(g) };
    let entity = active.as_ref().map(|(_, _, e)| super::entity_site_id(g, e));
    let step = active.as_ref().map(|(_, s, _)| super::step_class(*s));
    let actions = if finished { Vec::new() } else { super::ruby_actions(game) };
    let mut players = Vec::new();
    for p in &game.players {
        let pe = EntityId::player(p.id);
        let mut shares = Map::new();
        for c in &st.corporations {
            let pct = st.shares.percent_of(&pe, c);
            if pct != 0 {
                shares.insert(c.clone(), json!(pct));
            }
        }
        let mut companies: Vec<String> = st.player_companies.get(&p.id).cloned().unwrap_or_default();
        companies.retain(|c| game.g1846_co_idx(c).is_some_and(|i| !game.companies[i].closed));
        companies.sort();
        players.push(json!({"id": g.site_id(p.id), "cash": p.cash, "shares": shares, "companies": companies, "bankrupt": p.bankrupt}));
    }
    let mut corps = Map::new();
    for sym in &st.corporations {
        let Some(&ci) = game.corp_idx.get(sym.as_str()) else { continue };
        let c = &game.corporations[ci];
        let cs = st.corps.get(sym).cloned().unwrap_or_default();
        let cell = cs.price.and_then(|at| st.market.cell(at));
        let ce = EntityId::corporation(sym);
        let pct = |h: &EntityId| -> i32 { st.shares.shares_of(h, sym).into_iter().map(|i| st.shares.all[i].percent).sum() };
        let mut companies: Vec<String> = st.corp_companies.get(sym).cloned().unwrap_or_default();
        companies.retain(|x| game.g1846_co_idx(x).is_some_and(|i| !game.companies[i].closed));
        companies.sort();
        let last_run = game
            .site
            .as_ref()
            .and_then(|r| r.op_history.get(sym))
            .and_then(|l| l.iter().max_by_key(|e| (e.turn, e.round)))
            .map_or(Value::Null, |e| json!([e.turn, e.round, e.revenue, e.kind]));
        let president = super::corp_owner(game, sym).map(|p| g.site_id(p));
        let mut certs: Vec<(u32, Value)> = st
            .shares
            .of_corp(sym)
            .into_iter()
            .map(|i| {
                let s = &st.shares.all[i];
                (s.index, json!([s.id(), s.percent, super::holder_code(g, &s.owner)]))
            })
            .collect();
        certs.sort_by_key(|x| x.0);
        corps.insert(
            sym.clone(),
            json!({
                "cash": c.cash,
                "price": cell.map(|x| x.price),
                "cell": cell.map(|x| json!([x.row, x.column])),
                "par": if cs.ipoed { cell.map(|x| x.price) } else { None },
                "floated": c.floated,
                "closed": c.closed,
                "ipo": pct(&ce),
                "market": pct(&EntityId::market()),
                "president": president,
                "trains": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                "tokens": token_places(game, sym),
                "companies": companies,
                "last_run": last_run,
                "receivership": super::receivership(game, sym),
                "certs": certs.into_iter().map(|x| x.1).collect::<Vec<_>>(),
            }),
        );
    }
    let mut companies = Map::new();
    for sym in &st.companies {
        let Some(mi) = game.g1846_co_idx(sym) else { continue };
        let m = &game.companies[mi];
        let code = if m.closed { "closed".to_string() } else { super::holder_code(g, &m.owner) };
        companies.insert(sym.clone(), json!(code));
    }
    let upcoming: Vec<String> = game.depot.trains.iter().map(|t| t.id.clone()).collect();
    let discarded: Vec<String> = game.depot.discarded.iter().map(|t| t.id.clone()).collect();
    let mut hexes = Map::new();
    for h in &game.hexes {
        if !crate::g1846::track::tile_laid(&h.tile) {
            continue;
        }
        let name = super::super::json::tile_name(&h.tile.id).map_or_else(|| h.tile.name.clone(), str::to_string);
        hexes.insert(h.id.clone(), json!(format!("{name}@{}", h.tile.rotation)));
    }
    let mut result = Map::new();
    for (id, v) in g.result() {
        result.insert(id.to_string(), json!(v));
    }
    let last_action = match last {
        None => Value::Null,
        Some(a) => {
            let t = a.get("type").and_then(Value::as_str).unwrap_or("");
            if t == "run_routes" {
                let id = a.get("id").and_then(Value::as_i64).unwrap_or(0);
                let revenues = match &g.last_run_prices {
                    Some((pid, revs)) if *pid == id => json!(revs),
                    _ => Value::Null,
                };
                json!({"revenues": revenues, "extra_revenue": a.get("extra_revenue").and_then(Value::as_i64).unwrap_or(0),
                       "subsidy": a.get("subsidy").and_then(Value::as_i64).unwrap_or(0)})
            } else {
                json!({"type": t})
            }
        }
    };
    let r = game.r46();
    let mut out = json!({
        "v": super::super::KEY_VERSION,
        "round": super::round_name(game),
        "turn": game.turn,
        "round_num": r.round_num,
        "phase": game.phase.name,
        "bank": game.bank.cash,
        "acting": acting,
        "entity": entity,
        "step": step,
        "actions": actions,
        "priority": priority(g),
        "players": players,
        "corps": corps,
        "companies": companies,
        "depot": {"upcoming": upcoming, "discarded": discarded},
        "hexes": hexes,
        "finished": finished,
        "result": result,
        "manually_ended": finished && g.manually_ended,
        "game_end_reason": g.end_reason(),
        "last_action": last_action,
    });
    if let Some(m) = out.as_object_mut() {
        family_fields(g, m);
    }
    out
}

/// 1846's own fields (the table in the module doc).
fn family_fields(g: &SiteGame, m: &mut Map<String, Value>) {
    let game = &g.game;
    let st = game.g46();
    let r = &st.round;
    let mut minors = Map::new();
    for sym in &st.minors {
        let Some(&ci) = game.corp_idx.get(sym.as_str()) else { continue };
        let c = &game.corporations[ci];
        if c.closed {
            continue;
        }
        minors.insert(
            sym.clone(),
            json!({"owner": c.owner_id.player_id().map(|p| g.site_id(p)), "cash": c.cash,
                   "trains": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(), "tokens": token_places(game, sym)}),
        );
    }
    m.insert("minors".into(), Value::Object(minors));
    if r.kind == RoundKind::Draft && !game.finished {
        m.insert(
            "draft".into(),
            json!({"deck": r.draft.companies, "choices": r.draft.choices.iter().map(|(p, v)| json!([g.site_id(*p), v])).collect::<Vec<_>>()}),
        );
    }
    m.insert("removals".into(), json!(st.removals));
    m.insert("cert_limit".into(), json!(game.cert_limit));
    let is_or = r.kind == RoundKind::Operating && !game.finished;
    m.insert("emergency_issued".into(), json!(is_or && r.oper.emergency_issued));
    let mut asg = Map::new();
    for (h, v) in st.hex_assign.iter().filter(|(_, v)| !v.is_empty()) {
        let mut v = v.clone();
        v.sort();
        asg.insert(h.clone(), json!(v));
    }
    for (c, v) in st.corp_assign.iter().filter(|(c, v)| !v.is_empty() && (st.corporations.contains(c) || st.minors.contains(c))) {
        let mut v = v.clone();
        v.sort();
        asg.insert(format!("corp:{c}"), json!(v));
    }
    m.insert("assignments".into(), Value::Object(asg));
    let mut res = Map::new();
    for (k, v) in st.city_reservations.iter().filter(|(_, v)| v.iter().any(Option::is_some)) {
        res.insert(k.replace('#', "-"), json!(v));
    }
    m.insert("reservations".into(), Value::Object(res));
    if is_or {
        m.insert("last_sale".into(), json!([r.oper.last_share_sold_price, r.oper.last_share_issued_price]));
    }
    if is_or {
        m.insert("or_order".into(), json!(r.entities));
        m.insert("paired_lay".into(), json!(r.oper.st_company));
    }
    let bankrupt: Vec<u32> = game.players.iter().filter(|p| p.bankrupt).map(|p| g.site_id(p.id)).collect();
    m.insert("bankrupt".into(), json!(bankrupt));
}
