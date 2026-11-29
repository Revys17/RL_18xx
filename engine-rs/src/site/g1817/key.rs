//! The shadow key of a 1817 position (docs/SITE_ENGINE_RS_1817.md): v2's fields in Ruby's terms (the twin of
//! rl18xx-next `lib/engine_shadow.rb` `capture`) and the fields only 1817 has. Players by their site ids.
//!
//! | Field | Ruby |
//! |---|---|
//! | `players[].shares` | `player.percent_of(corporation)` per corporation, the non-zero ones (a short is negative) |
//! | `corps[sym].size` / `loans` / `zone` | `corporation.total_shares`, `corporation.loans.size`, `corporation.share_price&.type` |
//! | `corps[sym].certs` | `@game.shares_for_corporation(corporation)` as `[id, percent, holder]` sorted by index (Ruby's share ids: `<sym>_<index>`, shorts' new ones included); holder `p<id>`, `c<sym>`, `market` |
//! | `corps[sym].started` | `corporation.ipoed` |
//! | `interest` | `{fixed: @interest_fixed, rate: interest_rate, future: future_interest_rate}` |
//! | `loans_left` | `@loans.size` |
//! | `seed_money` | SelectionAuction's `@seed_money` while the auction round runs |
//! | `pyramid` | SelectionAuction's `@tiered_companies` (volatility) while the auction round runs |
//! | `auction` | the lot and its bids: the private auction's `[company, [[player, price]...]]`, the stock round's corporation auction, the acquisition round's |
//! | `shorts` | `{player id => {corporation => count}}`: `@game.entity_shorts(player, corporation).size` |
//! | `merger` | the merger round's `converted`, `converts` (sorted), `tokens_needed`; the acquisition round's `offering`, `acquired`, `offer`, `buyer`; `stock_prices_start_merger` prices |
//! | `cash_crisis` | the cash crisis's player (Ruby `@round.cash_crisis_player`) |
//! | `bankrupt` | the bankrupt players' ids |
//! | `assignments` | `{hex => [mine / ranch / bridge]}` (`hex.assignments`) |

use super::super::game::SiteGame;
use crate::entities::EntityId;
use crate::g1817::RoundKind;
use serde_json::{json, Map, Value};

/// A station's place "<hex>-<city index>" (Ruby `token_place`).
fn token_places(g: &SiteGame, sym: &str) -> Vec<String> {
    let game = &g.game;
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

/// Ruby `priority_deal_player`: in a round of players (its current entity a player) the one after the last to act
/// (the first when nobody has), otherwise the first player. Ruby asks the round's current entity also once the game
/// is over (a game ended by hand in a stock round: the player up then), so this asks the active step's entity whether
/// or not the game is finished.
pub fn priority(g: &SiteGame) -> Option<u32> {
    let game = &g.game;
    let players: Vec<u32> = game.players.iter().filter(|p| !p.bankrupt).map(|p| p.id).collect();
    if players.is_empty() {
        return None;
    }
    let current = game.g1817_active_step().and_then(|bi| game.g1817_step_current_entity(bi));
    let player_now = matches!(current, Some(crate::g1817::Ent::Player(_)));
    let p = if player_now {
        match game.r17().last_to_act.and_then(|l| players.iter().position(|x| *x == l)) {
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
    let st = game.g17();
    let active = super::active(game);
    let acting: Vec<u32> = if finished { Vec::new() } else { super::active_players(g) };
    let entity = active.as_ref().map(|(_, _, e)| super::entity_site_id(g, e));
    let step = active.as_ref().map(|(_, s, _)| super::step_class(*s));
    let actions = if finished { Vec::new() } else { super::ruby_actions(game) };
    let mut players = Vec::new();
    for p in &game.players {
        let pe = EntityId::player(p.id);
        let mut shares = Map::new();
        for c in &game.corporations {
            let pct = st.shares.percent_of(&pe, &c.sym);
            if pct != 0 {
                shares.insert(c.sym.clone(), json!(pct));
            }
        }
        let mut companies: Vec<String> = game.companies.iter().filter(|c| c.owner == pe && !c.closed).map(|c| c.sym.clone()).collect();
        companies.sort();
        players.push(json!({"id": g.site_id(p.id), "cash": p.cash, "shares": shares, "companies": companies, "bankrupt": p.bankrupt}));
    }
    let mut corps = Map::new();
    for c in &game.corporations {
        let cs = st.corps.get(&c.sym).cloned().unwrap_or_default();
        let cell = cs.price.and_then(|at| st.market.cell(at));
        let ce = EntityId::corporation(&c.sym);
        let pct = |h: &EntityId| -> i32 { st.shares.shares_of(h, &c.sym).into_iter().map(|i| st.shares.all[i].percent).sum() };
        let mut companies: Vec<String> = game.companies.iter().filter(|m| m.owner == ce && !m.closed).map(|m| m.sym.clone()).collect();
        companies.sort();
        let last_run = game
            .site
            .as_ref()
            .and_then(|r| r.op_history.get(&c.sym))
            .and_then(|l| l.iter().max_by_key(|e| (e.turn, e.round)))
            .map_or(Value::Null, |e| json!([e.turn, e.round, e.revenue, e.kind]));
        let president = super::corp_owner(game, &c.sym).map(|p| g.site_id(p));
        let mut certs: Vec<(u32, Value)> = st
            .shares
            .of_corp(&c.sym)
            .into_iter()
            .map(|i| {
                let s = &st.shares.all[i];
                (s.index, json!([s.id(), s.percent, super::holder_code(g, &s.owner)]))
            })
            .collect();
        certs.sort_by_key(|x| x.0);
        corps.insert(
            c.sym.clone(),
            json!({
                "cash": c.cash,
                "price": cell.map(|x| x.price),
                "cell": cell.map(|x| json!([x.row, x.column])),
                "par": if cs.ipoed { cell.map(|x| x.price) } else { None },
                "floated": c.floated,
                "closed": false,
                // (Ruby `ipo_shares`: the corporation's own certificates; an unstarted one holds its 100%)
                "ipo": pct(&ce),
                "market": pct(&EntityId::market()),
                "president": president,
                "trains": c.trains.iter().map(|t| t.id.clone()).collect::<Vec<_>>(),
                "tokens": token_places(g, &c.sym),
                "companies": companies,
                "last_run": last_run,
                "started": cs.ipoed,
                "size": st.shares.total_shares(&c.sym),
                "loans": cs.loans.len(),
                "zone": super::view::zone(g, &c.sym),
                "certs": certs.into_iter().map(|x| x.1).collect::<Vec<_>>(),
            }),
        );
    }
    let mut companies = Map::new();
    for sym in &st.companies {
        let Some(&mi) = game.company_idx.get(sym.as_str()) else { continue };
        let m = &game.companies[mi];
        let code = if m.closed { "closed".to_string() } else { super::holder_code(g, &m.owner) };
        companies.insert(sym.clone(), json!(code));
    }
    let upcoming: Vec<String> = game.depot.trains.iter().map(|t| t.id.clone()).collect();
    let discarded: Vec<String> = game.depot.discarded.iter().map(|t| t.id.clone()).collect();
    let mut hexes = Map::new();
    for h in &game.hexes {
        if !crate::g1817::track::tile_laid(&h.tile) {
            continue;
        }
        if let Some(name) = super::super::json::tile_name(&h.tile.name) {
            hexes.insert(h.id.clone(), json!(format!("{name}@{}", h.tile.rotation)));
        } else {
            hexes.insert(h.id.clone(), json!(format!("{}@{}", h.tile.name, h.tile.rotation)));
        }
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
    let r = game.r17();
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

/// 1817's own fields (the table in the module doc).
fn family_fields(g: &SiteGame, m: &mut Map<String, Value>) {
    let game = &g.game;
    let st = game.g17();
    let r = &st.round;
    m.insert(
        "interest".into(),
        json!({"fixed": st.interest_fixed, "rate": game.g1817_interest_rate(), "future": game.g1817_future_interest_rate()}),
    );
    m.insert("loans_left".into(), json!(st.loans.len()));
    if !game.finished && r.kind == RoundKind::Auction {
        m.insert("seed_money".into(), json!(r.auction.seed_money));
        if game.g1817_volatility() {
            m.insert("pyramid".into(), json!(r.auction.tiered));
        }
    }
    // the lot up and its bids
    if !game.finished {
        let bids = |list: Vec<(u32, i32)>| -> Value { json!(list.into_iter().map(|(p, x)| json!([g.site_id(p), x])).collect::<Vec<_>>()) };
        let auction = match r.kind {
            RoundKind::Auction => r.auction.auctioning_with_bids().map(|c| {
                let list = r.auction.bids.get(c).map(|b| b.iter().map(|x| (x.player, x.price)).collect()).unwrap_or_default();
                json!({"lot": c, "bids": bids(list)})
            }),
            RoundKind::Stock => r.stock.auctioning.as_ref().map(|c| json!({"lot": c, "bids": bids(r.stock.bids.iter().map(|x| (x.player, x.price)).collect())})),
            RoundKind::Acquisition => r.ma.auctioning.as_ref().map(|c| json!({"lot": c, "bids": bids(r.ma.bids.clone())})),
            _ => None,
        };
        if let Some(a) = auction {
            m.insert("auction".into(), a);
        }
    }
    let mut shorts = Map::new();
    for p in &game.players {
        let me = EntityId::player(p.id);
        let mut sm = Map::new();
        for c in &game.corporations {
            let n = game.g1817_entity_shorts(&me, &c.sym).len();
            if n > 0 {
                sm.insert(c.sym.clone(), json!(n));
            }
        }
        if !sm.is_empty() {
            shorts.insert(g.site_id(p.id).to_string(), Value::Object(sm));
        }
    }
    m.insert("shorts".into(), Value::Object(shorts));
    if matches!(r.kind, RoundKind::Merger | RoundKind::Acquisition) && !game.finished {
        let ma = &r.ma;
        let mut converts = ma.converts.clone();
        converts.sort();
        let price = |at: Option<(usize, usize)>| at.and_then(|a| st.market.cell(a)).map(|c| c.price);
        let start: Map<String, Value> = st.stock_prices_start_merger.iter().filter_map(|(c, at)| price(*at).map(|p| (c.clone(), json!(p)))).collect();
        let mut acquired = ma.acquired.clone();
        acquired.sort();
        m.insert(
            "merger".into(),
            json!({"converted": ma.converted, "converts": converts, "tokens_needed": ma.tokens_needed,
                   "offering": r.offering, "acquired": acquired, "offer": ma.offer, "buyer": ma.buyer, "start_prices": start}),
        );
    }
    m.insert("cash_crisis".into(), json!(game.g1817_cash_crisis_player().map(|p| g.site_id(p))));
    let bankrupt: Vec<u32> = game.players.iter().filter(|p| p.bankrupt).map(|p| g.site_id(p.id)).collect();
    m.insert("bankrupt".into(), json!(bankrupt));
    let asg: Map<String, Value> = st
        .assignments
        .iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(h, v)| {
            let mut v = v.clone();
            v.sort();
            (h.clone(), json!(v))
        })
        .collect();
    m.insert("assignments".into(), Value::Object(asg));
}
