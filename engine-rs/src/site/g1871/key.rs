//! The shadow key of a 1871 position (docs/SITE_ENGINE_RS_1871.md §4.5): v2's fields in Ruby's terms (the twin of
//! rl18xx-next `lib/engine_shadow.rb` `capture`) and the fields only 1871 has. Players by their site ids; the Union
//! Bank is "ub" as a holder and -1 as a player. Each 1871 field is one the port's Ruby rig already dumps
//! (RL_18xx `scripts/ruby_dump.rb`'s 1871 branch), so Ruby's side is a port of it.
//!
//! | Field | Ruby |
//! |---|---|
//! | `acting` | `active_players_id` (Base's `acting_for_player(entity.player)`: the Union Bank's owner at the turn of a corporation it presides; G1871#active_players rejects the Union Bank itself) |
//! | `corps` | `@game.corporations` not closed, v2's fields; `ipo` the treasury's buyable percent, `market` the pool's, `par` the par cell's price, `president` a player's id, -1 the Union Bank, null |
//! | `corps[sym].certs` | the corporation's certificates (`shares_for_corporation`) as `[id, percent, holder]` sorted by index; holder `p<id>`, `ub`, `c<sym>`, `market`; a deleted PEIR share `deleted` |
//! | `corps[sym].reserved` | the treasury's percent not buyable (the Shortline's three exchange shares) |
//! | `corps[sym].operated`, `capitalization`, `name` | `operated?`, `capitalization`, `full_name` |
//! | `union_bank` | `@union_bank`: `{owner (UB company's owner id), cash, shares {sym: percent}, value}` |
//! | `peir` | `{owner (president id, -1, null), share_percent (forced_share_percent / share_percent), shares (@peir_shares still held)}` |
//! | `tranches` | `@tranches` (syms / null) and `@current_tranch_index` |
//! | `split` | the stock round's `[@split, @split_corporation, @split_branch]` while a split runs |
//! | `piles` | each player's `unsold_companies` (the auction), `{id: [company ids]}` |
//! | `auction` | Auction step: `{auctioning, auctioneer, player1, player2, receiver, bids [[id, price]]}` (the auction round) |
//! | `stock` | Round::Stock: `{bank_bought, last_to_act, pass_order, sold {sym: percent} (current_actions' sales: the turn's sell left is 30 - it), players_sold {holder: [syms]}}` |
//! | `operating` | Round::Operating: `{order (@entities), bought_trains, last_sale [sold, issued?]}` (BuyTrain's `last_share_sold_price` and whether `last_share_issued_price` is set: G1871's step reads only that, and sets it from the bundle after the sale, the engine before it) |
//! | `hunslet` | the Hunslet's owner code (`closed` once closed) |
//! | `reservations` | each city's reservations with one: `{"<hex>-<city index>" => [sym or nil, ...]}` |
//! | `par_prices` | `@stock_market.par_prices` ids |
//! | `cert_limit` | `@cert_limit` |
//! | `bankrupt` | the bankrupt players' ids |

use super::super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1871::shares::ub_id;
use crate::g1871::RoundKind;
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

/// Ruby `priority_deal_player` (G1871's: the player after the stock round's last to act; the auction's first player).
pub fn priority(g: &SiteGame) -> Option<u32> {
    g.game.g1871_priority_deal_player().map(|p| g.site_id(p))
}

fn president_code(g: &SiteGame, sym: &str) -> Value {
    match super::corp_president(&g.game, sym) {
        Some(p) if p < 0 => json!(p),
        Some(p) => json!(g.site_id(p as u32)),
        None => Value::Null,
    }
}

/// The shadow key of the position now, after `last` (the raw action it follows).
pub fn key(g: &mut SiteGame, last: Option<&Value>) -> Value {
    let finished = g.game.finished;
    let game = &g.game;
    let st = game.g71();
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
        companies.retain(|c| game.g1871_co_idx(c).is_some_and(|i| !game.companies[i].closed));
        companies.sort();
        players.push(json!({"id": g.site_id(p.id), "cash": p.cash, "shares": shares, "companies": companies, "bankrupt": p.bankrupt}));
    }
    let mut corps = Map::new();
    for sym in &st.corporations {
        let Some(&ci) = game.corp_idx.get(sym.as_str()) else { continue };
        let c = &game.corporations[ci];
        if c.closed {
            continue;
        }
        let Some(cs) = st.corps.get(sym) else { continue };
        let cell = cs.price.and_then(|at| st.market.cell(at));
        let ce = EntityId::corporation(sym);
        let pct = |h: &EntityId, buyable: Option<bool>| -> i32 {
            st.shares.shares_of(h, sym).into_iter().filter(|&i| buyable.is_none_or(|b| st.shares.all[i].buyable == b)).map(|i| st.shares.all[i].percent).sum()
        };
        let mut companies: Vec<String> = st.corp_companies.get(sym).cloned().unwrap_or_default();
        companies.retain(|x| game.g1871_co_idx(x).is_some_and(|i| !game.companies[i].closed));
        companies.sort();
        let last_run = game
            .site
            .as_ref()
            .and_then(|r| r.op_history.get(sym))
            .and_then(|l| l.iter().max_by_key(|e| (e.turn, e.round)))
            .map_or(Value::Null, |e| json!([e.turn, e.round, e.revenue, e.kind]));
        let mut certs: Vec<(u32, Value)> = st
            .shares
            .of_corp(sym)
            .into_iter()
            .map(|i| {
                let s = &st.shares.all[i];
                let holder = if s.deleted { "deleted".to_string() } else { super::holder_code(g, &s.owner) };
                (s.index, json!([s.id(), s.percent, holder]))
            })
            .collect();
        certs.sort_by_key(|x| x.0);
        corps.insert(
            sym.clone(),
            json!({
                "cash": c.cash,
                "price": cell.map(|x| x.price),
                "cell": cell.map(|x| json!([x.row, x.column])),
                "par": cs.par.and_then(|at| st.market.cell(at)).map(|x| x.price),
                "floated": game.g1871_floated_now(sym),
                "closed": c.closed,
                "ipo": pct(&ce, Some(true)),
                "reserved": pct(&ce, Some(false)),
                "market": pct(&EntityId::market(), None),
                "president": president_code(g, sym),
                "trains": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                "tokens": token_places(game, sym),
                "companies": companies,
                "last_run": last_run,
                "certs": certs.into_iter().map(|x| x.1).collect::<Vec<_>>(),
                "operated": cs.operated,
                "ipoed": cs.ipoed,
                "capitalization": cs.capitalization,
                "name": cs.full_name,
            }),
        );
    }
    let mut companies = Map::new();
    for sym in &st.companies {
        let Some(mi) = game.g1871_co_idx(sym) else { continue };
        let m = &game.companies[mi];
        let code = if m.closed { "closed".to_string() } else { super::holder_code(g, &m.owner) };
        companies.insert(sym.clone(), json!(code));
    }
    let upcoming: Vec<String> = game.depot.trains.iter().map(|t| t.id.clone()).collect();
    let discarded: Vec<String> = game.depot.discarded.iter().map(|t| t.id.clone()).collect();
    let mut hexes = Map::new();
    for h in &game.hexes {
        if !crate::g1871::track::tile_laid(&h.tile) {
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
    let r = game.r71();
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

/// 1871's own fields (the table in the module doc).
fn family_fields(g: &SiteGame, m: &mut Map<String, Value>) {
    let game = &g.game;
    let st = game.g71();
    let r = &st.round;
    let ub = ub_id();
    let mut ub_shares = Map::new();
    for c in &st.corporations {
        let pct = st.shares.percent_of(&ub, c);
        if pct != 0 {
            ub_shares.insert(c.clone(), json!(pct));
        }
    }
    m.insert(
        "union_bank".into(),
        json!({"owner": super::ub_owner(game).map(|p| g.site_id(p)), "cash": st.ub_cash, "shares": ub_shares, "value": game.g1871_ub_value()}),
    );
    let peir = crate::g1871::PEIR;
    let forced = st.corps.get(peir).and_then(|c| c.forced_share_percent);
    let peir_shares: Vec<Value> = st
        .peir_shares
        .iter()
        .filter_map(|id| {
            let i = game.g1871_share_by_id(id)?;
            let s = &st.shares.all[i];
            (!s.deleted).then(|| json!([id, super::holder_code(g, &s.owner)]))
        })
        .collect();
    m.insert(
        "peir".into(),
        json!({"owner": president_code(g, peir), "share_percent": st.shares.share_percent_forced(peir, forced), "shares": peir_shares}),
    );
    m.insert("tranches".into(), json!({"rows": st.tranches, "current": st.current_tranch_index}));
    m.insert(
        "split".into(),
        if r.kind == RoundKind::Stock && r.split > 0 { json!([r.split, r.split_corporation, r.split_branch]) } else { Value::Null },
    );
    let piles: Map<String, Value> = st.unsold.iter().filter(|(_, v)| !v.is_empty()).map(|(p, v)| (g.site_id(*p).to_string(), json!(v))).collect();
    m.insert("piles".into(), Value::Object(piles));
    if r.kind == RoundKind::Auction && !game.finished {
        let a = &r.auction;
        m.insert(
            "auction".into(),
            json!({"auctioning": a.auctioning, "auctioneer": a.auctioneer.map(|p| g.site_id(p)), "player1": a.player1.map(|p| g.site_id(p)),
                   "player2": a.player2.map(|p| g.site_id(p)), "receiver": a.receiver.map(|p| g.site_id(p)),
                   "bids": a.auctioning.as_deref().map(|c| a.bids_on(c).iter().map(|(p, b)| json!([g.site_id(*p), b])).collect::<Vec<_>>()).unwrap_or_default()}),
        );
    }
    if r.kind == RoundKind::Stock && !game.finished {
        let mut sold = Map::new();
        for a in &r.stock.current_actions {
            if let crate::g1871::stock::TurnAct::Sell { corp, percent } = a {
                let e = sold.entry(corp.clone()).or_insert(json!(0));
                *e = json!(e.as_i64().unwrap_or(0) + i64::from(*percent));
            }
        }
        let players_sold: Map<String, Value> = r
            .stock
            .players_sold
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(h, v)| {
                let holder = if EntityId(h.clone()) == ub { "ub".to_string() } else { EntityId(h.clone()).player_id().map_or(h.clone(), |p| format!("p{}", g.site_id(p))) };
                (holder, json!(v.keys().cloned().collect::<Vec<_>>()))
            })
            .collect();
        m.insert(
            "stock".into(),
            json!({"bank_bought": r.bank_bought, "last_to_act": r.last_to_act.map(|p| g.site_id(p)),
                   "pass_order": r.pass_order.iter().map(|p| g.site_id(*p)).collect::<Vec<_>>(), "sold": sold, "players_sold": players_sold}),
        );
    }
    if r.kind == RoundKind::Operating && !game.finished {
        m.insert(
            "operating".into(),
            json!({"order": r.or_entities, "bought_trains": r.oper.bought_trains,
                   "last_sale": [r.oper.last_share_sold_price, r.oper.last_share_issued_price.is_some()]}),
        );
    }
    let hse = game.g1871_co_idx(crate::g1871::split::HSE).map(|i| {
        let c = &game.companies[i];
        if c.closed { "closed".to_string() } else { super::holder_code(g, &c.owner) }
    });
    m.insert("hunslet".into(), json!(hse));
    let mut res = Map::new();
    for (k, v) in st.city_reservations.iter().filter(|(_, v)| v.iter().any(Option::is_some)) {
        res.insert(k.replace('#', "-"), json!(v));
    }
    m.insert("reservations".into(), Value::Object(res));
    let pars: Vec<String> = st.market.par_prices.iter().filter_map(|&at| st.market.cell(at).map(|c| c.id())).collect();
    m.insert("par_prices".into(), json!(pars));
    m.insert("cert_limit".into(), json!(game.g1871_cert_limit()));
    let bankrupt: Vec<u32> = game.players.iter().filter(|p| p.bankrupt).map(|p| g.site_id(p.id)).collect();
    m.insert("bankrupt".into(), json!(bankrupt));
}
